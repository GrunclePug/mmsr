"""Length-prefixed binary framing and JSON-RPC 2.0 envelopes.

Wire format (byte-for-byte compatible with ``spatial_plugin_protocol::framing``):
- ``u32`` big-endian payload length (at most :data:`MAX_FRAME_BYTES`, 64 MiB)
- ``u8`` frame kind (``0`` = JSON-RPC 2.0 UTF-8, ``1`` = binary attachment)
- ``payload`` bytes

Binary attachment payloads begin with a 12-byte big-endian prefix:
``u64 msg_id | u32 attachment_id``, followed by raw attachment bytes.
"""

from __future__ import annotations

import json
import struct
import threading
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Protocol, runtime_checkable

MAX_FRAME_BYTES: int = 64 * 1024 * 1024
DEFAULT_PLUGIN_MEMORY_BUDGET: int = 512 * 1024 * 1024
BINARY_ATTACHMENT_HEADER_BYTES: int = 12
FRAME_HEADER_BYTES: int = 5

_FRAME_HEADER_STRUCT = struct.Struct(">IB")
_ATTACHMENT_PREFIX_STRUCT = struct.Struct(">QI")
_ATTACHMENT_FULL_HEADER_STRUCT = struct.Struct(">IBQI")
_DRAIN_CHUNK_BYTES = 8192

_UNSET = object()


class FrameKind(IntEnum):
    """Wire frame discriminator byte."""

    JSON_RPC = 0
    BINARY_ATTACHMENT = 1

    @classmethod
    def from_byte(cls, byte: int) -> FrameKind:
        if byte == 0:
            return cls.JSON_RPC
        if byte == 1:
            return cls.BINARY_ATTACHMENT
        raise UnknownFrameKindError(byte)


class FrameError(Exception):
    """Base error raised when framing or wire decoding fails."""


class FrameEofError(FrameError):
    """Unexpected EOF while reading a frame header or payload."""


class UnknownFrameKindError(FrameError):
    """Received a frame with an unknown kind byte."""

    def __init__(self, kind: int) -> None:
        self.kind = kind
        super().__init__(f"unknown frame kind {kind}")


class FrameTooLargeError(FrameError):
    """Frame length exceeded :data:`MAX_FRAME_BYTES`."""

    def __init__(self, length: int, max_bytes: int = MAX_FRAME_BYTES) -> None:
        self.length = length
        self.max_bytes = max_bytes
        super().__init__(f"frame length {length} exceeds maximum {max_bytes} bytes")


class BudgetExceededError(FrameError):
    """Frame length exceeded the available :class:`MemoryBudget`."""

    def __init__(self, length: int, available: int) -> None:
        self.length = length
        self.available = available
        super().__init__(
            f"frame length {length} exceeds plugin memory budget ({available} bytes available)"
        )


class MalformedAttachmentError(FrameError):
    """Binary attachment payload was shorter than 12 bytes."""

    def __init__(self, length: int) -> None:
        self.length = length
        super().__init__(
            f"binary attachment frame too short ({length} bytes, "
            f"need at least {BINARY_ATTACHMENT_HEADER_BYTES})"
        )


class FrameJsonError(FrameError):
    """JSON-RPC payload failed to decode as valid UTF-8 JSON-RPC 2.0."""


class MemoryBudget:
    """Thread-safe byte budget reserved before allocating frame payloads."""

    def __init__(self, limit: int = DEFAULT_PLUGIN_MEMORY_BUDGET) -> None:
        if limit < 0:
            raise ValueError("memory budget limit must be non-negative")
        self._limit = limit
        self._used = 0
        self._lock = threading.Lock()

    @classmethod
    def default_plugin(cls) -> MemoryBudget:
        return cls(DEFAULT_PLUGIN_MEMORY_BUDGET)

    @property
    def limit(self) -> int:
        return self._limit

    @property
    def used(self) -> int:
        with self._lock:
            return self._used

    def try_reserve(self, num_bytes: int) -> MemoryReservation:
        if num_bytes < 0:
            raise ValueError("reservation size must be non-negative")
        with self._lock:
            if self._used + num_bytes > self._limit:
                available = max(0, self._limit - self._used)
                raise BudgetExceededError(num_bytes, available)
            self._used += num_bytes
        return MemoryReservation(self, num_bytes)

    def _release(self, num_bytes: int) -> None:
        with self._lock:
            self._used = max(0, self._used - num_bytes)


class MemoryReservation:
    """RAII-style byte reservation backed by a :class:`MemoryBudget`."""

    def __init__(self, budget: MemoryBudget, num_bytes: int) -> None:
        self._budget = budget
        self._bytes = num_bytes
        self._released = False
        self._lock = threading.Lock()

    @property
    def bytes(self) -> int:
        return self._bytes

    def release(self) -> None:
        with self._lock:
            if self._released:
                return
            self._released = True
        self._budget._release(self._bytes)

    def __enter__(self) -> MemoryReservation:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.release()

    def __del__(self) -> None:
        self.release()


@dataclass(frozen=True, slots=True)
class BinaryAttachmentHeader:
    """Header prefixing every ``FrameKind.BINARY_ATTACHMENT`` payload."""

    msg_id: int
    attachment_id: int


@dataclass(slots=True)
class Frame:
    """A single length-prefixed wire frame with optional memory reservation."""

    kind: FrameKind
    payload: bytes
    reservation: MemoryReservation | None = None

    def release(self) -> None:
        """Releases any held memory reservation back to its budget."""
        if self.reservation is not None:
            self.reservation.release()
            self.reservation = None

    def __enter__(self) -> Frame:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.release()

    def decode_json_rpc(self) -> RpcMessage:
        """Decodes a JSON-RPC 2.0 message from a ``JSON_RPC`` frame."""
        try:
            raw = json.loads(self.payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise FrameJsonError(f"JSON-RPC decode error: {exc}") from exc
        return parse_rpc_message(raw)

    def decode_attachment(self) -> tuple[BinaryAttachmentHeader, bytes]:
        """Splits a ``BINARY_ATTACHMENT`` frame into ``(header, raw_bytes)``."""
        if len(self.payload) < BINARY_ATTACHMENT_HEADER_BYTES:
            raise MalformedAttachmentError(len(self.payload))
        msg_id, attachment_id = _ATTACHMENT_PREFIX_STRUCT.unpack_from(self.payload, 0)
        return BinaryAttachmentHeader(msg_id=msg_id, attachment_id=attachment_id), self.payload[
            BINARY_ATTACHMENT_HEADER_BYTES:
        ]


@runtime_checkable
class ByteReader(Protocol):
    """Minimal byte-stream reader interface (file-like ``read`` or socket ``recv``)."""

    def read(self, n: int, /) -> bytes: ...


@runtime_checkable
class ByteWriter(Protocol):
    """Minimal byte-stream writer interface."""

    def write(self, data: bytes | bytearray | memoryview, /) -> int: ...
    def flush(self) -> None: ...


def _read_chunk(reader: Any, n: int) -> bytes:
    if hasattr(reader, "read"):
        data = reader.read(n)
    elif hasattr(reader, "recv"):
        data = reader.recv(n)
    else:
        raise TypeError(f"unsupported reader object: {type(reader)!r}")
    return data if data else b""


def _read_exact_or_eof(reader: Any, n: int) -> bytes | None:
    if n == 0:
        return b""
    chunks = bytearray()
    while len(chunks) < n:
        piece = _read_chunk(reader, n - len(chunks))
        if not piece:
            if not chunks:
                return None
            raise FrameEofError("unexpected EOF while reading frame")
        chunks.extend(piece)
    return bytes(chunks)


def _read_exact(reader: Any, n: int) -> bytes:
    if n == 0:
        return b""
    buf = bytearray(n)
    view = memoryview(buf)
    offset = 0
    while offset < n:
        piece = _read_chunk(reader, n - offset)
        if not piece:
            raise FrameEofError("unexpected EOF while reading frame")
        end = offset + len(piece)
        view[offset:end] = piece
        offset = end
    return bytes(buf)


def _drain_exact(reader: Any, remaining: int) -> None:
    while remaining > 0:
        piece = _read_chunk(reader, min(remaining, _DRAIN_CHUNK_BYTES))
        if not piece:
            raise FrameEofError("unexpected EOF while draining frame")
        remaining -= len(piece)


def _write_all(writer: Any, data: bytes | bytearray | memoryview) -> None:
    if hasattr(writer, "write_all"):
        writer.write_all(data)
        return
    if hasattr(writer, "sendall"):
        writer.sendall(data)
        return
    view = memoryview(data)
    total = 0
    while total < len(view):
        written = writer.write(view[total:])
        if written is None or written <= 0:
            raise OSError("short write on transport")
        total += written
    if hasattr(writer, "flush"):
        writer.flush()


def read_frame(reader: Any, budget: MemoryBudget | None = None) -> Frame | None:
    """Reads one frame from ``reader`` while enforcing frame size and memory budget.

    Oversized, unknown-kind, and over-budget frames are drained from the stream
    before raising so framing stays synchronized for subsequent messages.
    Returns ``None`` on a clean EOF at a frame boundary.
    """
    header = _read_exact_or_eof(reader, FRAME_HEADER_BYTES)
    if header is None:
        return None
    length, kind_byte = _FRAME_HEADER_STRUCT.unpack(header)

    if length > MAX_FRAME_BYTES:
        _drain_exact(reader, length)
        raise FrameTooLargeError(length, MAX_FRAME_BYTES)

    try:
        kind = FrameKind.from_byte(kind_byte)
    except UnknownFrameKindError:
        _drain_exact(reader, length)
        raise

    reservation: MemoryReservation | None = None
    if budget is not None:
        try:
            reservation = budget.try_reserve(length)
        except BudgetExceededError:
            _drain_exact(reader, length)
            raise

    try:
        payload = _read_exact(reader, length)
    except BaseException:
        if reservation is not None:
            reservation.release()
        raise

    return Frame(kind=kind, payload=payload, reservation=reservation)


def write_frame(writer: Any, kind: FrameKind, payload: bytes | bytearray | memoryview) -> None:
    """Writes one framed payload to ``writer`` and flushes."""
    length = len(payload)
    if length > MAX_FRAME_BYTES:
        raise FrameTooLargeError(length, MAX_FRAME_BYTES)
    header = _FRAME_HEADER_STRUCT.pack(length, int(kind))
    if isinstance(payload, (bytes, bytearray)):
        _write_all(writer, header + bytes(payload))
    else:
        _write_all(writer, header + payload.tobytes())


def write_json_rpc(writer: Any, message: RpcMessage | dict[str, Any]) -> None:
    """Encodes and writes a JSON-RPC 2.0 message frame."""
    body = message if isinstance(message, dict) else message.to_dict()
    text = json.dumps(body, separators=(",", ":"), ensure_ascii=False)
    try:
        payload = text.encode("utf-8")
    except UnicodeEncodeError:
        # UTF-16 combines paired surrogates and replaces unpaired ones.
        payload = (
            text.encode("utf-16", errors="surrogatepass")
            .decode("utf-16", errors="replace")
            .encode("utf-8")
        )
    write_frame(writer, FrameKind.JSON_RPC, payload)


def write_binary_attachment(
    writer: Any,
    msg_id: int,
    attachment_id: int,
    data: bytes | bytearray | memoryview,
) -> None:
    """Writes a binary attachment frame prefixed with ``(msg_id, attachment_id)``."""
    total = BINARY_ATTACHMENT_HEADER_BYTES + len(data)
    if total > MAX_FRAME_BYTES:
        raise FrameTooLargeError(total, MAX_FRAME_BYTES)
    header = _ATTACHMENT_FULL_HEADER_STRUCT.pack(
        total,
        int(FrameKind.BINARY_ATTACHMENT),
        msg_id,
        attachment_id,
    )
    raw = bytes(data) if not isinstance(data, bytes) else data
    _write_all(writer, header + raw)


# ---------------------------------------------------------------------------
# JSON-RPC 2.0 envelopes
# ---------------------------------------------------------------------------

RpcId = int | str


def rpc_id_as_u64(rpc_id: RpcId) -> int | None:
    """Converts a numeric or numeric-string RPC id to an unsigned integer."""
    if isinstance(rpc_id, bool):
        return None
    if isinstance(rpc_id, int):
        return rpc_id if rpc_id >= 0 else None
    if isinstance(rpc_id, str) and rpc_id.isdigit():
        return int(rpc_id)
    return None


PERMISSION_DENIED: int = -32001
FRAME_TOO_LARGE: int = -32002
STALE_COORD_REVISION: int = -32010
UNPROJECT_UNSUPPORTED: int = -32011
INVALID_SOURCE_PATH: int = -32013
APPROVAL_REQUIRED: int = -32014
FRAME_NOT_CACHED: int = -32015
CANCELLED: int = -32800


class RpcError(Exception):
    """JSON-RPC 2.0 error object, also raisable directly from handlers."""

    PARSE_ERROR: int = -32700
    INVALID_REQUEST: int = -32600
    METHOD_NOT_FOUND: int = -32601
    INVALID_PARAMS: int = -32602
    INTERNAL_ERROR: int = -32603
    CANCELLED: int = CANCELLED
    ACCESS_DENIED: int = PERMISSION_DENIED
    PERMISSION_DENIED: int = PERMISSION_DENIED
    FRAME_TOO_LARGE: int = FRAME_TOO_LARGE
    STALE_COORD_REVISION: int = STALE_COORD_REVISION
    UNPROJECT_UNSUPPORTED: int = UNPROJECT_UNSUPPORTED
    INVALID_SOURCE_PATH: int = INVALID_SOURCE_PATH
    APPROVAL_REQUIRED: int = APPROVAL_REQUIRED
    FRAME_NOT_CACHED: int = FRAME_NOT_CACHED

    def __init__(self, code: int, message: str, data: Any = None) -> None:
        self.code = int(code)
        self.message = str(message)
        self.data = data
        super().__init__(f"RPC error {self.code}: {self.message}")

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"code": self.code, "message": self.message}
        if self.data is not None:
            out["data"] = self.data
        return out

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> RpcError:
        code = int(raw["code"])
        message = str(raw.get("message", ""))
        data = raw.get("data")
        if code == cls.ACCESS_DENIED:
            return AccessDeniedError(message, data=data)
        return cls(code=code, message=message, data=data)


class AccessDeniedError(RpcError):
    """Host denied access to a requested item representation (code ``-32001``)."""

    def __init__(self, message: str = "access denied", data: Any = None) -> None:
        super().__init__(RpcError.ACCESS_DENIED, message, data=data)


@dataclass(slots=True)
class RpcRequest:
    """JSON-RPC 2.0 request envelope."""

    id: RpcId
    method: str
    params: Any = None
    jsonrpc: str = "2.0"

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "jsonrpc": self.jsonrpc,
            "id": self.id,
            "method": self.method,
        }
        if self.params is not None:
            out["params"] = self.params
        return out


@dataclass(slots=True)
class RpcNotification:
    """JSON-RPC 2.0 notification envelope (no ``id``)."""

    method: str
    params: Any = None
    jsonrpc: str = "2.0"

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "jsonrpc": self.jsonrpc,
            "method": self.method,
        }
        if self.params is not None:
            out["params"] = self.params
        return out


@dataclass(slots=True)
class RpcResponse:
    """JSON-RPC 2.0 response envelope."""

    id: RpcId
    result: Any = field(default=_UNSET)
    error: RpcError | None = None
    jsonrpc: str = "2.0"

    @classmethod
    def ok(cls, rpc_id: RpcId, result: Any) -> RpcResponse:
        return cls(id=rpc_id, result=result, error=None)

    @classmethod
    def err(cls, rpc_id: RpcId, error: RpcError) -> RpcResponse:
        return cls(id=rpc_id, result=_UNSET, error=error)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "jsonrpc": self.jsonrpc,
            "id": self.id,
        }
        if self.error is not None:
            out["error"] = self.error.to_dict()
        elif self.result is not _UNSET:
            out["result"] = self.result
        else:
            out["result"] = {}
        return out


RpcMessage = RpcRequest | RpcResponse | RpcNotification


def _validate_rpc_id(raw_id: Any) -> RpcId:
    if isinstance(raw_id, bool) or not isinstance(raw_id, (int, str)):
        raise FrameJsonError(f"invalid JSON-RPC id: {raw_id!r}")
    return raw_id


def parse_rpc_message(raw: Any) -> RpcMessage:
    """Parses a decoded JSON object into :class:`RpcRequest`, :class:`RpcResponse`,
    or :class:`RpcNotification`, matching ``spatial_plugin_protocol::framing``."""
    if not isinstance(raw, dict):
        raise FrameJsonError("JSON-RPC message must be a JSON object")
    jsonrpc = str(raw.get("jsonrpc", "2.0"))
    if "method" in raw:
        method = raw["method"]
        if not isinstance(method, str):
            raise FrameJsonError("JSON-RPC `method` must be a string")
        params = raw.get("params")
        raw_id = raw.get("id")
        if raw_id is not None:
            return RpcRequest(
                id=_validate_rpc_id(raw_id),
                method=method,
                params=params,
                jsonrpc=jsonrpc,
            )
        return RpcNotification(method=method, params=params, jsonrpc=jsonrpc)

    if "id" in raw and ("result" in raw or "error" in raw):
        rpc_id = _validate_rpc_id(raw["id"])
        raw_error = raw.get("error")
        if raw_error is not None:
            if not isinstance(raw_error, dict) or "code" not in raw_error:
                raise FrameJsonError("JSON-RPC `error` must be an object with `code`")
            return RpcResponse(
                id=rpc_id,
                result=_UNSET,
                error=RpcError.from_dict(raw_error),
                jsonrpc=jsonrpc,
            )
        return RpcResponse(
            id=rpc_id,
            result=raw.get("result"),
            error=None,
            jsonrpc=jsonrpc,
        )

    raise FrameJsonError("JSON-RPC message must contain `method` or an `id` with `result`/`error`")


@dataclass(frozen=True, slots=True)
class CancelParams:
    """Parameters for ``$/cancelRequest`` (canonical field: ``request_id``)."""

    request_id: RpcId

    def to_dict(self) -> dict[str, Any]:
        return {"request_id": self.request_id}

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> CancelParams:
        if "request_id" in raw:
            return cls(request_id=_validate_rpc_id(raw["request_id"]))
        if "id" in raw:
            return cls(request_id=_validate_rpc_id(raw["id"]))
        raise FrameJsonError("cancel params missing `request_id`")
