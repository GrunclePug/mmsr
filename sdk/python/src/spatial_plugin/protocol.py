"""Typed JSON-RPC payloads matching ``spatial_plugin_protocol::content`` byte-for-byte."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from .binary import MessageAttachments

PROTOCOL_VERSION: int = 1


class Methods:
    """Standard host<->plugin JSON-RPC 2.0 method names."""

    PLUGIN_AUTH = "plugin.auth"
    PLUGIN_HELLO = "plugin.hello"
    PLUGIN_CONFIGURE = "plugin.configure"
    PLUGIN_HEALTH = "plugin.health"
    PLUGIN_SHUTDOWN = "plugin.shutdown"
    PLUGIN_HEARTBEAT = "plugin.heartbeat"
    PLUGIN_ACTIVITY = "plugin.activity"
    PLUGIN_LOG = "plugin.log"
    PLUGIN_CONFIG_PANEL = "plugin.config_panel"
    PLUGIN_RESOURCE_PAUSE = "plugin.resource_pause"
    PLUGIN_RESOURCE_RESUME = "plugin.resource_resume"
    PLUGIN_RESOURCE_RECLAIM = "plugin.resource_reclaim"
    PLUGIN_CHANNEL_EVENT = "plugin.channel_event"

    SOURCE_SCHEMA = "source.schema"
    SOURCE_VALIDATE = "source.validate"
    SOURCE_INGEST = "source.ingest"
    SOURCE_ITEMS = "source.items"
    SOURCE_CREDIT = "source.credit"

    MEDIA_RESOLVE_STREAM = "media.resolve_stream"
    MEDIA_DOWNLOAD = "media.download"
    MEDIA_FETCH = "media.fetch"

    ENRICH_BATCH = "enrich.batch"
    LAYOUT_PROJECT = "layout.project"
    LAYOUT_UNPROJECT = "layout.unproject"

    REACTIVE_SESSION_OPEN = "reactive.session_open"
    REACTIVE_CONTROLS = "reactive.controls"
    REACTIVE_VIEWPORT_EVENT = "reactive.viewport_event"
    REACTIVE_TASK_CONTROL = "reactive.task_control"
    REACTIVE_SESSION_CLOSE = "reactive.session_close"

    ACTION_LIST = "action.list"
    ACTION_STATE = "action.state"
    ACTION_EXECUTE = "action.execute"
    ACTION_CANCEL = "action.cancel"

    HOST_READ_ITEM = "host.read_item"
    HOST_YIELD_ACK = "host.yield_ack"
    HOST_RESOURCE_ACQUIRE = "host.resource_acquire"
    HOST_RESOURCE_UPDATE = "host.resource_update"
    HOST_RESOURCE_RENEW = "host.resource_renew"
    HOST_RESOURCE_RELEASE = "host.resource_release"
    HOST_RESOURCE_QUERY = "host.resource_query"
    HOST_UNPROJECT = "host.unproject"
    HOST_REACTIVE_PANEL_UPDATE = "host.reactive_panel_update"
    HOST_SESSION_POINTS_UPSERT = "host.session_points_upsert"
    HOST_SESSION_POINTS_REMOVE = "host.session_points_remove"
    HOST_ENSURE_LOCAL_SOURCE = "host.ensure_local_source"
    HOST_CHANNEL_PUBLISH = "host.channel_publish"

    CANCEL_REQUEST = "$/cancelRequest"


def _normalize_str_list(value: str | Iterable[str] | None) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return [str(v) for v in value]


@dataclass(slots=True)
class Accept:
    """Ordered content representation selector declared by an enricher."""

    role: str
    mime: list[str] = field(default_factory=list)
    access: list[str] = field(default_factory=list)
    fetch: bool = False
    extensions: list[str] = field(default_factory=list)

    def __init__(
        self,
        role: str,
        mime: str | Iterable[str] = (),
        access: str | Iterable[str] = (),
        fetch: bool = False,
        extensions: str | Iterable[str] = (),
    ) -> None:
        self.role = role
        self.mime = _normalize_str_list(mime)
        self.access = _normalize_str_list(access)
        self.fetch = bool(fetch)
        self.extensions = _normalize_str_list(extensions)

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "mime": list(self.mime),
            "access": list(self.access),
            "fetch": self.fetch,
            "extensions": list(self.extensions),
        }


@dataclass(frozen=True, slots=True)
class ContentStamp:
    """Content fingerprint used for fencing and cache invalidation."""

    kind: str
    dev: int | None = None
    ino: int | None = None
    size: int | None = None
    mtime_ns: int | None = None
    version: str | None = None
    sha256: str | None = None

    @classmethod
    def file(cls, dev: int, ino: int, size: int, mtime_ns: int) -> ContentStamp:
        return cls(kind="file", dev=dev, ino=ino, size=size, mtime_ns=mtime_ns)

    @classmethod
    def stream(cls, version: str) -> ContentStamp:
        return cls(kind="stream", version=version)

    @classmethod
    def digest(cls, sha256: str) -> ContentStamp:
        return cls(kind="digest", sha256=sha256)

    def to_dict(self) -> dict[str, Any]:
        if self.kind == "file":
            return {
                "kind": "file",
                "dev": self.dev,
                "ino": self.ino,
                "size": self.size,
                "mtime_ns": self.mtime_ns,
            }
        if self.kind == "stream":
            return {"kind": "stream", "version": self.version}
        if self.kind == "digest":
            return {"kind": "digest", "sha256": self.sha256}
        raise ValueError(f"unknown ContentStamp kind: {self.kind!r}")

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ContentStamp:
        kind = str(raw["kind"])
        if kind == "file":
            return cls.file(
                dev=int(raw["dev"]),
                ino=int(raw["ino"]),
                size=int(raw["size"]),
                mtime_ns=int(raw["mtime_ns"]),
            )
        if kind == "stream":
            return cls.stream(version=str(raw["version"]))
        if kind == "digest":
            return cls.digest(sha256=str(raw["sha256"]))
        raise ValueError(f"unknown ContentStamp kind: {kind!r}")


@dataclass(frozen=True, slots=True)
class RepresentationAccess:
    """Tagged representation access descriptor."""

    kind: str
    path: str | None = None
    handle: str | None = None
    text: str | None = None

    @classmethod
    def file_path(cls, path: str) -> RepresentationAccess:
        return cls(kind="file_path", path=path)

    @classmethod
    def plugin_stream(cls, handle: str) -> RepresentationAccess:
        return cls(kind="plugin_stream", handle=handle)

    @classmethod
    def inline_text(cls, text: str) -> RepresentationAccess:
        return cls(kind="inline_text", text=text)

    def to_dict(self) -> dict[str, Any]:
        if self.kind == "file_path":
            return {"kind": "file_path", "path": self.path}
        if self.kind == "plugin_stream":
            return {"kind": "plugin_stream", "handle": self.handle}
        if self.kind == "inline_text":
            return {"kind": "inline_text", "text": self.text}
        raise ValueError(f"unknown RepresentationAccess kind: {self.kind!r}")

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> RepresentationAccess:
        kind = str(raw["kind"])
        if kind == "file_path":
            return cls.file_path(str(raw["path"]))
        if kind == "plugin_stream":
            return cls.plugin_stream(str(raw["handle"]))
        if kind == "inline_text":
            return cls.inline_text(str(raw["text"]))
        raise ValueError(f"unknown RepresentationAccess kind: {kind!r}")


@dataclass(slots=True)
class Representation:
    """A media representation attached to an item."""

    role: str
    mime: str
    access: RepresentationAccess
    stamp: ContentStamp | None = None
    width: int | None = None
    height: int | None = None
    duration_seconds: float | None = None

    @property
    def path(self) -> str | None:
        return self.access.path if self.access.kind == "file_path" else None

    @property
    def handle(self) -> str | None:
        return self.access.handle if self.access.kind == "plugin_stream" else None

    @property
    def text(self) -> str | None:
        return self.access.text if self.access.kind == "inline_text" else None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "role": self.role,
            "mime": self.mime,
            "access": self.access.to_dict(),
        }
        if self.stamp is not None:
            out["stamp"] = self.stamp.to_dict()
        if self.width is not None:
            out["width"] = self.width
        if self.height is not None:
            out["height"] = self.height
        if self.duration_seconds is not None:
            out["duration_seconds"] = self.duration_seconds
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> Representation:
        raw_stamp = raw.get("stamp")
        return cls(
            role=str(raw["role"]),
            mime=str(raw["mime"]),
            access=RepresentationAccess.from_dict(raw["access"]),
            stamp=ContentStamp.from_dict(raw_stamp) if raw_stamp is not None else None,
            width=int(raw["width"]) if raw.get("width") is not None else None,
            height=int(raw["height"]) if raw.get("height") is not None else None,
            duration_seconds=(
                float(raw["duration_seconds"]) if raw.get("duration_seconds") is not None else None
            ),
        )


@dataclass(frozen=True, slots=True)
class FacetSchema:
    """Schema metadata for a facet emitted by an enricher."""

    key: str
    display_name: str
    kind: str = "categorical"

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "display_name": self.display_name,
            "kind": self.kind,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> FacetSchema:
        return cls(
            key=str(raw["key"]),
            display_name=str(raw["display_name"]),
            kind=str(raw.get("kind", "categorical")),
        )


@dataclass(slots=True)
class FacetColumn:
    """Columnar facet payload sent from ``spatial_host`` to ``layout.project``."""

    encoding: str
    key: str
    display_name: str
    attachment_id: int | None = None
    codes_attachment_id: int | None = None
    dict_values: list[str] = field(default_factory=list)
    codes: list[int] = field(default_factory=list)
    null_code: int | None = None
    length: int = 0
    is_list: bool = False

    def to_dict(self) -> dict[str, Any]:
        if self.encoding in ("numeric_f32", "numeric_f64"):
            return {
                "encoding": self.encoding,
                "key": self.key,
                "display_name": self.display_name,
                "attachment_id": self.attachment_id,
                "len": self.length,
            }
        if self.encoding == "categorical":
            out: dict[str, Any] = {
                "encoding": "categorical",
                "key": self.key,
                "display_name": self.display_name,
                "dict": list(self.dict_values),
                "codes_attachment_id": self.codes_attachment_id,
                "null_code": self.null_code,
                "len": self.length,
            }
            if self.is_list:
                out["is_list"] = True
            return out
        if self.encoding == "categorical_inline":
            out = {
                "encoding": "categorical_inline",
                "key": self.key,
                "display_name": self.display_name,
                "dict": list(self.dict_values),
                "codes": list(self.codes),
                "null_code": self.null_code,
            }
            if self.is_list:
                out["is_list"] = True
            return out
        raise ValueError(f"unknown FacetColumn encoding: {self.encoding!r}")

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> FacetColumn:
        encoding = str(raw["encoding"])
        if encoding in ("numeric_f32", "numeric_f64"):
            return cls(
                encoding=encoding,
                key=str(raw["key"]),
                display_name=str(raw["display_name"]),
                attachment_id=int(raw["attachment_id"]),
                length=int(raw["len"]),
            )
        if encoding == "categorical":
            return cls(
                encoding=encoding,
                key=str(raw["key"]),
                display_name=str(raw["display_name"]),
                dict_values=[str(v) for v in raw.get("dict", [])],
                codes_attachment_id=int(raw["codes_attachment_id"]),
                null_code=int(raw["null_code"]),
                length=int(raw["len"]),
                is_list=bool(raw.get("is_list", False)),
            )
        if encoding == "categorical_inline":
            codes = [int(c) for c in raw.get("codes", [])]
            return cls(
                encoding=encoding,
                key=str(raw["key"]),
                display_name=str(raw["display_name"]),
                dict_values=[str(v) for v in raw.get("dict", [])],
                codes=codes,
                null_code=int(raw["null_code"]),
                length=len(codes),
                is_list=bool(raw.get("is_list", False)),
            )
        raise ValueError(f"unknown FacetColumn encoding: {encoding!r}")

    def decode_numeric(self, attachments: MessageAttachments) -> list[float]:
        if self.attachment_id is not None:
            if self.encoding == "numeric_f32":
                return attachments.decode_f32(self.attachment_id, expected_len=self.length)
            if self.encoding == "numeric_f64":
                return attachments.decode_f64(self.attachment_id, expected_len=self.length)
        raise ValueError(f"column {self.key!r} is not numeric")

    def decode_categorical(self, attachments: MessageAttachments) -> list[str | None]:
        if self.encoding == "categorical_inline":
            codes = self.codes
        elif self.encoding == "categorical" and self.codes_attachment_id is not None:
            codes = attachments.decode_u32(self.codes_attachment_id, expected_len=self.length)
        else:
            raise ValueError(f"column {self.key!r} is not categorical")
        out: list[str | None] = []
        for code in codes:
            if code == self.null_code or code >= len(self.dict_values):
                out.append(None)
            else:
                out.append(self.dict_values[code])
        return out


@dataclass(frozen=True, slots=True)
class EnricherItemState:
    """Tagged enricher item state matching ``EnricherItemState``."""

    state: str
    reason: str | None = None

    @classmethod
    def pending(cls) -> EnricherItemState:
        return cls(state="pending")

    @classmethod
    def done(cls) -> EnricherItemState:
        return cls(state="done")

    @classmethod
    def not_applicable(cls, reason: str) -> EnricherItemState:
        return cls(state="n/a", reason=reason)

    @classmethod
    def failed(cls, reason: str) -> EnricherItemState:
        return cls(state="failed", reason=reason)

    def to_dict(self) -> dict[str, Any]:
        if self.state in {"pending", "done"}:
            return {"state": self.state}
        if self.state in {"n/a", "failed"}:
            return {"state": self.state, "reason": self.reason or ""}
        raise ValueError(f"unknown EnricherItemState: {self.state!r}")

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> EnricherItemState:
        state = str(raw["state"])
        if state in {"pending", "done"}:
            return cls(state=state)
        if state in {"n/a", "failed"}:
            return cls(state=state, reason=str(raw.get("reason", "")))
        raise ValueError(f"unknown EnricherItemState: {state!r}")


# ---------------------------------------------------------------------------
# Lifecycle payloads
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class PluginHelloParams:
    protocol_version: int
    host_version: str
    plugin_id: str
    alias: str
    data_dir: str
    token: str | None = None
    host_capabilities: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "protocol_version": self.protocol_version,
            "host_version": self.host_version,
            "plugin_id": self.plugin_id,
            "alias": self.alias,
            "data_dir": self.data_dir,
        }
        if self.token is not None:
            out["token"] = self.token
        if self.host_capabilities:
            out["host_capabilities"] = list(self.host_capabilities)
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> PluginHelloParams:
        return cls(
            protocol_version=int(raw.get("protocol_version", PROTOCOL_VERSION)),
            host_version=str(raw.get("host_version", "")),
            plugin_id=str(raw.get("plugin_id", "")),
            alias=str(raw.get("alias", "")),
            data_dir=str(raw.get("data_dir", "")),
            token=str(raw["token"]) if raw.get("token") is not None else None,
            host_capabilities=[str(c) for c in raw.get("host_capabilities", [])],
        )


@dataclass(slots=True)
class PluginHelloResult:
    protocol_version: int = PROTOCOL_VERSION
    plugin_version: str = "0.1.0"
    capabilities: list[str] = field(default_factory=list)
    cache_version: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "protocol_version": self.protocol_version,
            "plugin_version": self.plugin_version,
            "capabilities": list(self.capabilities),
        }
        if self.cache_version is not None:
            out["cache_version"] = self.cache_version
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> PluginHelloResult:
        return cls(
            protocol_version=int(raw["protocol_version"]),
            plugin_version=str(raw["plugin_version"]),
            capabilities=[str(c) for c in raw.get("capabilities", [])],
            cache_version=(
                str(raw["cache_version"]) if raw.get("cache_version") is not None else None
            ),
        )


@dataclass(slots=True)
class PluginConfigureParams:
    settings: dict[str, Any] = field(default_factory=dict)
    config_rev: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {"settings": dict(self.settings), "config_rev": self.config_rev}

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> PluginConfigureParams:
        return cls(
            settings=dict(raw.get("settings", {})),
            config_rev=int(raw.get("config_rev", 0)),
        )


@dataclass(slots=True)
class PluginHealthResult:
    ok: bool = True
    message: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"ok": self.ok}
        if self.message is not None:
            out["message"] = self.message
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> PluginHealthResult:
        return cls(
            ok=bool(raw["ok"]),
            message=str(raw["message"]) if raw.get("message") is not None else None,
        )


@dataclass(slots=True)
class ResourceDemand:
    """Explicit compute/memory demand for dynamic resource leases and telemetry."""

    vram_mib: int = 0
    already_resident_vram_mib: int = 0
    ram_mib: int = 0
    cpu_slots: int = 0
    gpu_exclusive: bool = False
    gpu_index: int = 0
    device: str = "local_gpu"

    def to_dict(self) -> dict[str, Any]:
        return {
            "vram_mib": int(self.vram_mib),
            "already_resident_vram_mib": int(self.already_resident_vram_mib),
            "ram_mib": int(self.ram_mib),
            "cpu_slots": int(self.cpu_slots),
            "gpu_exclusive": bool(self.gpu_exclusive),
            "gpu_index": int(self.gpu_index),
            "device": str(self.device or "local_gpu"),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ResourceDemand:
        return cls(
            vram_mib=int(raw.get("vram_mib", 0)),
            already_resident_vram_mib=int(raw.get("already_resident_vram_mib", 0)),
            ram_mib=int(raw.get("ram_mib", 0)),
            cpu_slots=int(raw.get("cpu_slots", 0)),
            gpu_exclusive=bool(raw.get("gpu_exclusive", False)),
            gpu_index=int(raw.get("gpu_index", 0)),
            device=str(raw.get("device") or "local_gpu"),
        )


@dataclass(slots=True)
class TaskProgressDetail:
    """Per-category progress breakdown reported by a long-running plugin task."""

    label: str
    done_bytes: int = 0
    total_bytes: int = 0
    bytes_per_sec: int | None = None
    done_count: int = 0
    total_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"label": self.label}
        if self.done_bytes:
            out["done_bytes"] = int(self.done_bytes)
        if self.total_bytes:
            out["total_bytes"] = int(self.total_bytes)
        if self.bytes_per_sec is not None:
            out["bytes_per_sec"] = int(self.bytes_per_sec)
        if self.done_count:
            out["done_count"] = int(self.done_count)
        if self.total_count:
            out["total_count"] = int(self.total_count)
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> TaskProgressDetail:
        return cls(
            label=str(raw.get("label", "")),
            done_bytes=int(raw.get("done_bytes", 0)),
            total_bytes=int(raw.get("total_bytes", 0)),
            bytes_per_sec=(
                int(raw["bytes_per_sec"]) if raw.get("bytes_per_sec") is not None else None
            ),
            done_count=int(raw.get("done_count", 0)),
            total_count=int(raw.get("total_count", 0)),
        )


@dataclass(slots=True)
class PluginActivityNotice:
    busy_local_gpu: bool = False
    yield_request: int | None = None
    local_gpu_shared: bool = False
    evict_to_mib: int | None = None
    active_jobs: int = 0
    message: str | None = None
    progress: tuple[int, int] | None = None
    eta_seconds: int | None = None
    details: list[TaskProgressDetail] = field(default_factory=list)
    resource_demand: ResourceDemand | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "busy_local_gpu": self.busy_local_gpu,
            "local_gpu_shared": self.local_gpu_shared,
            "active_jobs": self.active_jobs,
        }
        if self.yield_request is not None:
            out["yield_request"] = int(self.yield_request)
        if self.evict_to_mib is not None:
            out["evict_to_mib"] = int(self.evict_to_mib)
        if self.message is not None:
            out["message"] = self.message
        if self.progress is not None:
            out["progress"] = [int(self.progress[0]), int(self.progress[1])]
        if self.eta_seconds is not None:
            out["eta_seconds"] = int(self.eta_seconds)
        if self.details:
            out["details"] = [
                d.to_dict() if isinstance(d, TaskProgressDetail) else dict(d) for d in self.details
            ]
        if self.resource_demand is not None:
            out["resource_demand"] = self.resource_demand.to_dict()
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> PluginActivityNotice:
        raw_progress = raw.get("progress")
        progress = (
            (int(raw_progress[0]), int(raw_progress[1]))
            if isinstance(raw_progress, (list, tuple)) and len(raw_progress) == 2
            else None
        )
        raw_demand = raw.get("resource_demand")
        return cls(
            busy_local_gpu=bool(raw.get("busy_local_gpu", False)),
            yield_request=(
                int(raw["yield_request"]) if raw.get("yield_request") is not None else None
            ),
            local_gpu_shared=bool(raw.get("local_gpu_shared", False)),
            evict_to_mib=(
                int(raw["evict_to_mib"]) if raw.get("evict_to_mib") is not None else None
            ),
            active_jobs=int(raw.get("active_jobs", 0)),
            message=str(raw["message"]) if raw.get("message") is not None else None,
            progress=progress,
            eta_seconds=(int(raw["eta_seconds"]) if raw.get("eta_seconds") is not None else None),
            details=[TaskProgressDetail.from_dict(d) for d in raw.get("details", [])],
            resource_demand=(
                ResourceDemand.from_dict(raw_demand) if isinstance(raw_demand, Mapping) else None
            ),
        )


# ---------------------------------------------------------------------------
# Source & media payloads
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class SourceItem:
    item_key: str
    primary_kind: str
    status: str = "ready"
    local_file: str | None = None
    face_label: str | None = None
    representations: list[Representation] = field(default_factory=list)
    facets: dict[str, Any] = field(default_factory=dict)
    caps: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "item_key": self.item_key,
            "primary_kind": self.primary_kind,
            "status": self.status,
            "representations": [
                r.to_dict() if isinstance(r, Representation) else r for r in self.representations
            ],
            "facets": dict(self.facets),
            "caps": list(self.caps),
        }
        if self.local_file is not None:
            out["local_file"] = self.local_file
        if self.face_label is not None:
            out["face_label"] = self.face_label
        return out


@dataclass(slots=True)
class SourceIngestParams:
    ingest_id: int
    entries: list[dict[str, Any]] = field(default_factory=list)
    credit_window: int = 0

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> SourceIngestParams:
        return cls(
            ingest_id=int(raw["ingest_id"]),
            entries=list(raw.get("entries", [])),
            credit_window=int(raw.get("credit_window", 0)),
        )


@dataclass(slots=True)
class SourceItemsBatchParams:
    ingest_id: int
    seq: int
    items: list[SourceItem | dict[str, Any]] = field(default_factory=list)
    removals: list[str] = field(default_factory=list)
    progress_message: str | None = None
    warnings: list[str] = field(default_factory=list)
    complete: bool = False

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "ingest_id": self.ingest_id,
            "seq": self.seq,
            "items": [
                item.to_dict() if isinstance(item, SourceItem) else item for item in self.items
            ],
            "removals": list(self.removals),
            "complete": self.complete,
        }
        if self.progress_message is not None:
            out["progress_message"] = self.progress_message
        if self.warnings:
            out["warnings"] = [str(w) for w in self.warnings]
        return out


@dataclass(slots=True)
class SourceValidateParams:
    config: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> SourceValidateParams:
        return cls(config=dict(raw.get("config", {})))


@dataclass(slots=True)
class SourceValidateResult:
    valid: bool
    normalized: dict[str, Any] | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"valid": self.valid}
        if self.normalized is not None:
            out["normalized"] = dict(self.normalized)
        if self.error is not None:
            out["error"] = self.error
        return out


@dataclass(slots=True)
class SourceSchema:
    plugin_id: str
    alias: str
    label: str
    description: str = ""
    widgets: list[dict[str, Any]] = field(default_factory=list)
    visible_when: dict[str, Any] = field(default_factory=dict)
    uses_browser_cookies: bool = False

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "plugin_id": self.plugin_id,
            "alias": self.alias,
            "label": self.label,
            "description": self.description,
            "widgets": list(self.widgets),
            "uses_browser_cookies": self.uses_browser_cookies,
        }
        if self.visible_when:
            out["visible_when"] = dict(self.visible_when)
        return out


@dataclass(slots=True)
class MediaInput:
    url: str
    http_headers: list[tuple[str, str]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "url": self.url,
            "http_headers": [[k, v] for k, v in self.http_headers],
        }


@dataclass(slots=True)
class MediaStream:
    video: MediaInput
    audio: MediaInput | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"video": self.video.to_dict()}
        if self.audio is not None:
            out["audio"] = self.audio.to_dict()
        return out


@dataclass(slots=True)
class MediaDownload:
    saved_path: str

    def to_dict(self) -> dict[str, Any]:
        return {"saved_path": self.saved_path}


@dataclass(slots=True)
class MediaResolveStreamParams:
    item_key: str
    handle: str

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> MediaResolveStreamParams:
        return cls(item_key=str(raw["item_key"]), handle=str(raw["handle"]))


@dataclass(slots=True)
class MediaDownloadParams:
    item_key: str
    handle: str
    directory: str | None = None

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> MediaDownloadParams:
        return cls(
            item_key=str(raw["item_key"]),
            handle=str(raw["handle"]),
            directory=str(raw["directory"]) if raw.get("directory") is not None else None,
        )


@dataclass(slots=True)
class MediaFetchParams:
    item_key: str
    handle: str
    role: str
    mime: str

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> MediaFetchParams:
        return cls(
            item_key=str(raw["item_key"]),
            handle=str(raw["handle"]),
            role=str(raw["role"]),
            mime=str(raw["mime"]),
        )


@dataclass(slots=True)
class MediaFetchResult:
    path: str
    mime: str
    stamp: ContentStamp | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"path": self.path, "mime": self.mime}
        if self.stamp is not None:
            out["stamp"] = self.stamp.to_dict()
        return out


# ---------------------------------------------------------------------------
# Enricher payloads
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class EnrichItemOutput:
    """Single item result returned in ``EnrichBatchResult.results``."""

    item_id: int
    request_id: int
    gen: str
    attributes: dict[str, Any] = field(default_factory=dict)
    scores: dict[str, float] = field(default_factory=dict)
    representations: list[Representation | dict[str, Any]] = field(default_factory=list)
    state: EnricherItemState | None = None
    background_pending: bool = False

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "item_id": self.item_id,
            "request_id": self.request_id,
            "gen": self.gen,
        }
        if self.attributes:
            out["attributes"] = dict(self.attributes)
        if self.scores:
            out["scores"] = {str(k): float(v) for k, v in self.scores.items()}
        if self.representations:
            out["representations"] = [
                r.to_dict() if isinstance(r, Representation) else r for r in self.representations
            ]
        if self.state is not None:
            out["state"] = self.state.to_dict()
        if self.background_pending:
            out["background_pending"] = True
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> EnrichItemOutput:
        raw_state = raw.get("state")
        return cls(
            item_id=int(raw["item_id"]),
            request_id=int(raw["request_id"]),
            gen=str(raw["gen"]),
            attributes=dict(raw.get("attributes", {})),
            scores={str(k): float(v) for k, v in raw.get("scores", {}).items()},
            representations=[Representation.from_dict(r) for r in raw.get("representations", [])],
            state=EnricherItemState.from_dict(raw_state) if raw_state is not None else None,
            background_pending=bool(raw.get("background_pending", False)),
        )


@dataclass(slots=True)
class EnrichBatchItem:
    """One item passed to an enricher handler inside ``EnrichBatch``."""

    item_id: int
    item_key: str
    item_rev: int
    gen: str
    repr: Representation
    facets: dict[str, Any] = field(default_factory=dict)
    request_id: int = 0

    def result(
        self,
        *,
        attributes: Mapping[str, Any] | None = None,
        scores: Mapping[str, float] | None = None,
        representations: Iterable[Representation | dict[str, Any]] | None = None,
        state: str | EnricherItemState | None = None,
        reason: str | None = None,
        background_pending: bool = False,
    ) -> EnrichItemOutput:
        """Builds an :class:`EnrichItemOutput` with ``item_id``, ``request_id``, and ``gen``."""
        resolved_state: EnricherItemState | None
        if state is None or state == "done":
            resolved_state = None
        elif isinstance(state, EnricherItemState):
            resolved_state = None if state.state == "done" else state
        elif state == "n/a":
            resolved_state = EnricherItemState.not_applicable(reason or "")
        elif state == "failed":
            resolved_state = EnricherItemState.failed(reason or "")
        elif state == "pending":
            resolved_state = EnricherItemState.pending()
        else:
            raise ValueError(f"unsupported enricher state: {state!r}")

        return EnrichItemOutput(
            item_id=self.item_id,
            request_id=self.request_id,
            gen=self.gen,
            attributes=dict(attributes) if attributes else {},
            scores={str(k): float(v) for k, v in scores.items()} if scores else {},
            representations=list(representations) if representations else [],
            state=resolved_state,
            background_pending=background_pending,
        )

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any], *, request_id: int = 0) -> EnrichBatchItem:
        return cls(
            item_id=int(raw["item_id"]),
            item_key=str(raw["item_key"]),
            item_rev=int(raw["item_rev"]),
            gen=str(raw["gen"]),
            repr=Representation.from_dict(raw["repr"]),
            facets=dict(raw.get("facets", {})),
            request_id=request_id,
        )


@dataclass(slots=True)
class EnrichBatch:
    """Parameters delivered to an ``@plugin.enricher(...)`` handler."""

    enricher_id: str
    request_id: int
    items: list[EnrichBatchItem] = field(default_factory=list)
    control_values: dict[str, Any] = field(default_factory=dict)
    attachments: MessageAttachments = field(default_factory=MessageAttachments)
    session: int = field(default=0, kw_only=True)
    lend_gpu: bool = field(default=False, kw_only=True)
    lend_gpu_epoch: int = field(default=0, kw_only=True)

    @classmethod
    def from_dict(
        cls,
        raw: Mapping[str, Any],
        *,
        attachments: MessageAttachments | None = None,
    ) -> EnrichBatch:
        request_id = int(raw["request_id"])
        items = [
            EnrichBatchItem.from_dict(item, request_id=request_id) for item in raw.get("items", [])
        ]
        return cls(
            enricher_id=str(raw["enricher_id"]),
            request_id=request_id,
            items=items,
            control_values=dict(raw.get("control_values", {})),
            session=int(raw.get("session", 0)),
            lend_gpu=bool(raw.get("lend_gpu", False)),
            lend_gpu_epoch=int(raw.get("lend_gpu_epoch", 0)),
            attachments=attachments if attachments is not None else MessageAttachments(),
        )


EnrichBatchParams = EnrichBatch


@dataclass(slots=True)
class EnrichBatchResult:
    results: list[EnrichItemOutput] = field(default_factory=list)
    sections: list[dict[str, Any]] = field(default_factory=list)
    facet_schemas: list[FacetSchema] = field(default_factory=list)
    resource_hint: ResourceDemand | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "results": [
                item.to_dict() if isinstance(item, EnrichItemOutput) else item
                for item in self.results
            ]
        }
        if self.sections:
            out["sections"] = list(self.sections)
        if self.facet_schemas:
            out["facet_schemas"] = [
                fs.to_dict() if isinstance(fs, FacetSchema) else fs for fs in self.facet_schemas
            ]
        if self.resource_hint is not None:
            out["resource_hint"] = self.resource_hint.to_dict()
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> EnrichBatchResult:
        raw_hint = raw.get("resource_hint")
        return cls(
            results=[EnrichItemOutput.from_dict(r) for r in raw.get("results", [])],
            sections=[dict(s) for s in raw.get("sections", [])],
            facet_schemas=[FacetSchema.from_dict(fs) for fs in raw.get("facet_schemas", [])],
            resource_hint=(
                ResourceDemand.from_dict(raw_hint) if isinstance(raw_hint, Mapping) else None
            ),
        )


# ---------------------------------------------------------------------------
# Layout payloads
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class LayoutProjectParams:
    layout_id: str
    item_ids: list[int] = field(default_factory=list)
    facet_columns: list[FacetColumn] = field(default_factory=list)
    control_values: dict[str, Any] = field(default_factory=dict)
    activated: str | None = None
    offset: int = 0
    limit: int = 0
    place_score_channel: str | None = None
    attachments: MessageAttachments = field(default_factory=MessageAttachments)

    @classmethod
    def from_dict(
        cls,
        raw: Mapping[str, Any],
        *,
        attachments: MessageAttachments | None = None,
    ) -> LayoutProjectParams:
        return cls(
            layout_id=str(raw["layout_id"]),
            item_ids=[int(i) for i in raw.get("item_ids", [])],
            facet_columns=[FacetColumn.from_dict(c) for c in raw.get("facet_columns", [])],
            control_values=dict(raw.get("control_values", {})),
            activated=str(raw["activated"]) if raw.get("activated") is not None else None,
            offset=int(raw.get("offset", 0)),
            limit=int(raw.get("limit", 0)),
            place_score_channel=(
                str(raw["place_score_channel"])
                if raw.get("place_score_channel") is not None
                else None
            ),
            attachments=attachments if attachments is not None else MessageAttachments(),
        )

    def column(self, key: str) -> FacetColumn | None:
        for col in self.facet_columns:
            if col.key == key:
                return col
        return None

    def numeric_column(self, key: str) -> list[float] | None:
        col = self.column(key)
        if col is None:
            return None
        return col.decode_numeric(self.attachments)

    def categorical_column(self, key: str) -> list[str | None] | None:
        col = self.column(key)
        if col is None:
            return None
        return col.decode_categorical(self.attachments)


@dataclass(slots=True)
class PointGroup:
    key: str
    index: tuple[int, int, int]
    offset: tuple[float, float, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "index": [int(self.index[0]), int(self.index[1]), int(self.index[2])],
            "offset": [float(self.offset[0]), float(self.offset[1]), float(self.offset[2])],
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> PointGroup:
        idx = raw["index"]
        off = raw["offset"]
        return cls(
            key=str(raw["key"]),
            index=(int(idx[0]), int(idx[1]), int(idx[2])),
            offset=(float(off[0]), float(off[1]), float(off[2])),
        )


@dataclass(frozen=True, slots=True)
class StatLine:
    """One read-only status line displayed above panel controls."""

    label: str
    value: str

    def to_dict(self) -> dict[str, str]:
        return {"label": self.label, "value": self.value}

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> StatLine:
        return cls(label=str(raw.get("label", "")), value=str(raw.get("value", "")))


@dataclass(slots=True)
class LayoutPointOutput:
    item_id: int
    position: tuple[float, float, float]
    group: PointGroup | None = None
    coordinate_labels: tuple[str | None, str | None, str | None] = (None, None, None)
    mutable_position: bool = False

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "item_id": self.item_id,
            "position": [
                float(self.position[0]),
                float(self.position[1]),
                float(self.position[2]),
            ],
            "coordinate_labels": list(self.coordinate_labels),
            "mutable_position": self.mutable_position,
        }
        if self.group is not None:
            out["group"] = self.group.to_dict()
        return out


@dataclass(slots=True)
class LayoutProjectResult:
    frame_id: str
    axis_labels: tuple[str | None, str | None, str | None] = (None, None, None)
    axis_pole_labels: (
        tuple[tuple[str, str] | None, tuple[str, str] | None, tuple[str, str] | None] | None
    ) = None
    points: list[LayoutPointOutput] = field(default_factory=list)
    synthetic_points: list[dict[str, Any]] = field(default_factory=list)
    unmapped_reasons: dict[int, str] = field(default_factory=dict)
    score_axis: str = "z_override"
    summary: str = ""
    stats: list[dict[str, str]] = field(default_factory=list)
    layout_hint: str = "standard"
    sections: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None
    clear_drafts: bool = False
    # Asks the host to project the same view again after this many
    # milliseconds, for a layout that waits on slow work. With `error`, the
    # host keeps the current layout until then.
    retry_after_ms: int | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "frame_id": self.frame_id,
            "axis_labels": list(self.axis_labels),
            "points": [p.to_dict() if isinstance(p, LayoutPointOutput) else p for p in self.points],
            "score_axis": self.score_axis,
            "summary": self.summary,
            "stats": list(self.stats),
            "layout_hint": self.layout_hint,
            "sections": list(self.sections),
            "clear_drafts": self.clear_drafts,
        }
        if self.axis_pole_labels is not None:
            out["axis_pole_labels"] = [
                list(pair) if pair is not None else None for pair in self.axis_pole_labels
            ]
        if self.synthetic_points:
            out["synthetic_points"] = list(self.synthetic_points)
        if self.unmapped_reasons:
            out["unmapped_reasons"] = {str(k): v for k, v in self.unmapped_reasons.items()}
        if self.error is not None:
            out["error"] = self.error
        if self.retry_after_ms is not None:
            out["retry_after_ms"] = int(self.retry_after_ms)
        return out


# ---------------------------------------------------------------------------
# Action payloads
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class ActionDescriptor:
    id: str
    plugin_id: str
    label: str
    section: str = ""
    kind: str = "action"
    scope: str = "single_billboard"
    when: dict[str, Any] = field(default_factory=lambda: {"op": "always"})
    effects: list[str] = field(default_factory=list)
    dynamic_state: bool = False
    value: str | None = None
    disabled: bool = False
    hidden: bool = False

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id,
            "plugin_id": self.plugin_id,
            "label": self.label,
            "section": self.section,
            "kind": self.kind,
            "scope": self.scope,
            "when": dict(self.when),
            "effects": list(self.effects),
            "dynamic_state": self.dynamic_state,
            "disabled": self.disabled,
        }
        if self.value is not None:
            out["value"] = self.value
        if self.hidden:
            out["hidden"] = True
        return out


@dataclass(slots=True)
class ActionListResult:
    actions: list[ActionDescriptor] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "actions": [a.to_dict() if isinstance(a, ActionDescriptor) else a for a in self.actions]
        }


@dataclass(slots=True)
class ActionStateParams:
    item_key: str
    session: int | None = None
    item_id: int | None = None
    active_layout_id: str | None = None
    control_values: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ActionStateParams:
        return cls(
            item_key=str(raw["item_key"]),
            session=int(raw["session"]) if raw.get("session") is not None else None,
            item_id=int(raw["item_id"]) if raw.get("item_id") is not None else None,
            active_layout_id=(
                str(raw["active_layout_id"]) if raw.get("active_layout_id") is not None else None
            ),
            control_values=dict(raw.get("control_values") or {}),
        )


@dataclass(slots=True)
class ActionJobState:
    status: str
    label: str | None = None
    detail: str | None = None
    result_path: str | None = None
    progress: float | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"status": self.status}
        if self.label is not None:
            out["label"] = self.label
        if self.detail is not None:
            out["detail"] = self.detail
        if self.result_path is not None:
            out["result_path"] = self.result_path
        if self.progress is not None:
            out["progress"] = float(self.progress)
        return out


@dataclass(slots=True)
class TypedEffect:
    """Tagged typed effect matching ``spatial_api::TypedEffect``."""

    kind: str
    fields: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def copy_text(cls, text: str) -> TypedEffect:
        return cls(kind="copy_text", fields={"text": text})

    @classmethod
    def open_url(cls, url: str) -> TypedEffect:
        return cls(kind="open_url", fields={"url": url})

    @classmethod
    def reveal_path(cls, path: str) -> TypedEffect:
        return cls(kind="reveal_path", fields={"path": path})

    @classmethod
    def open_path(cls, path: str) -> TypedEffect:
        return cls(kind="open_path", fields={"path": path})

    @classmethod
    def open_sources(
        cls,
        entries: list[dict[str, Any]],
        *,
        mode: str = "replace",
        push_history: bool = False,
    ) -> TypedEffect:
        return cls(
            kind="open_sources",
            fields={"entries": entries, "mode": mode, "push_history": push_history},
        )

    @classmethod
    def toast(cls, message: str, *, is_error: bool = False) -> TypedEffect:
        return cls(kind="toast", fields={"message": message, "is_error": is_error})

    @classmethod
    def set_action_state(cls, job_id: str, state: ActionJobState) -> TypedEffect:
        return cls(
            kind="set_action_state",
            fields={"job_id": job_id, "state": state.to_dict()},
        )

    @classmethod
    def patch_layout_controls(cls, layout_id: str, values: Mapping[str, Any]) -> TypedEffect:
        return cls(
            kind="patch_layout_controls",
            fields={"layout_id": layout_id, "values": dict(values)},
        )

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, **self.fields}


@dataclass(slots=True)
class ActionExecuteParams:
    action_id: str
    job_id: str
    item_keys: list[str] = field(default_factory=list)
    ingest_ids: list[int | None] = field(default_factory=list)
    current_entries: list[dict[str, Any]] = field(default_factory=list)
    download_directory: str | None = None
    value: Any = None
    session_id: str | None = None
    session: int | None = None
    item_ids: list[int] = field(default_factory=list)
    active_layout_id: str | None = None
    control_values: dict[str, Any] = field(default_factory=dict)
    space_position: tuple[float, float, float] | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "action_id": self.action_id,
            "job_id": self.job_id,
            "item_keys": list(self.item_keys),
            "current_entries": list(self.current_entries),
        }
        if self.ingest_ids:
            out["ingest_ids"] = [int(i) if i is not None else None for i in self.ingest_ids]
        if self.download_directory is not None:
            out["download_directory"] = self.download_directory
        if self.value is not None:
            out["value"] = self.value
        if self.session_id is not None:
            out["session_id"] = self.session_id
        if self.session is not None:
            out["session"] = int(self.session)
        if self.item_ids:
            out["item_ids"] = [int(i) for i in self.item_ids]
        if self.active_layout_id is not None:
            out["active_layout_id"] = self.active_layout_id
        if self.control_values:
            out["control_values"] = dict(self.control_values)
        if self.space_position is not None:
            out["space_position"] = [
                float(self.space_position[0]),
                float(self.space_position[1]),
                float(self.space_position[2]),
            ]
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ActionExecuteParams:
        raw_pos = raw.get("space_position")
        space_pos = (
            (float(raw_pos[0]), float(raw_pos[1]), float(raw_pos[2]))
            if isinstance(raw_pos, (list, tuple)) and len(raw_pos) == 3
            else None
        )
        return cls(
            action_id=str(raw["action_id"]),
            job_id=str(raw["job_id"]),
            item_keys=[str(k) for k in raw.get("item_keys", [])],
            ingest_ids=[int(i) if i is not None else None for i in raw.get("ingest_ids", [])],
            current_entries=list(raw.get("current_entries", [])),
            download_directory=(
                str(raw["download_directory"])
                if raw.get("download_directory") is not None
                else None
            ),
            value=raw.get("value"),
            session_id=str(raw["session_id"]) if raw.get("session_id") is not None else None,
            session=int(raw["session"]) if raw.get("session") is not None else None,
            item_ids=[int(i) for i in raw.get("item_ids", [])],
            active_layout_id=(
                str(raw["active_layout_id"]) if raw.get("active_layout_id") is not None else None
            ),
            control_values=dict(raw.get("control_values") or {}),
            space_position=space_pos,
        )


@dataclass(slots=True)
class ActionExecuteResult:
    effects: list[TypedEffect | dict[str, Any]] = field(default_factory=list)
    state: ActionJobState | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "effects": [e.to_dict() if isinstance(e, TypedEffect) else e for e in self.effects]
        }
        if self.state is not None:
            out["state"] = self.state.to_dict()
        return out


@dataclass(slots=True)
class ActionCancelParams:
    job_id: str

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ActionCancelParams:
        return cls(job_id=str(raw["job_id"]))


# ---------------------------------------------------------------------------
# Resource lease & cooperative preemption payloads
# ---------------------------------------------------------------------------


def _vec3_float(
    raw: Any, default: tuple[float, float, float] = (0.0, 0.0, 0.0)
) -> tuple[float, float, float]:
    if isinstance(raw, (list, tuple)) and len(raw) == 3:
        return (float(raw[0]), float(raw[1]), float(raw[2]))
    return default


def _opt_vec3_float(raw: Any) -> tuple[float, float, float] | None:
    if isinstance(raw, (list, tuple)) and len(raw) == 3:
        return (float(raw[0]), float(raw[1]), float(raw[2]))
    return None


def _opt_vec3_int(raw: Any) -> tuple[int, int, int] | None:
    if isinstance(raw, (list, tuple)) and len(raw) == 3:
        return (int(raw[0]), int(raw[1]), int(raw[2]))
    return None


def _vec3_opt_str(raw: Any) -> tuple[str | None, str | None, str | None]:
    if isinstance(raw, (list, tuple)) and len(raw) == 3:
        return (
            str(raw[0]) if raw[0] is not None else None,
            str(raw[1]) if raw[1] is not None else None,
            str(raw[2]) if raw[2] is not None else None,
        )
    return (None, None, None)


@dataclass(slots=True)
class ResourceAcquireParams:
    demand: ResourceDemand
    priority: str = "active"
    yieldable: bool = False
    label: str | None = None
    task_id: str | None = None
    session: int | None = None
    session_id: str | None = None
    wait_timeout_ms: int = 15_000
    ttl_ms: int = 60_000
    viewer_yield: str = "if_needed"

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "demand": self.demand.to_dict(),
            "priority": str(self.priority or "active"),
            "yieldable": bool(self.yieldable),
            "wait_timeout_ms": int(self.wait_timeout_ms),
            "ttl_ms": int(self.ttl_ms),
            "viewer_yield": str(self.viewer_yield or "if_needed"),
        }
        if self.label is not None:
            out["label"] = self.label
        if self.task_id is not None:
            out["task_id"] = self.task_id
        if self.session is not None:
            out["session"] = int(self.session)
        if self.session_id is not None:
            out["session_id"] = self.session_id
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ResourceAcquireParams:
        raw_demand = raw.get("demand")
        return cls(
            demand=(
                ResourceDemand.from_dict(raw_demand)
                if isinstance(raw_demand, Mapping)
                else ResourceDemand()
            ),
            priority=str(raw.get("priority") or "active"),
            yieldable=bool(raw.get("yieldable", False)),
            label=str(raw["label"]) if raw.get("label") is not None else None,
            task_id=str(raw["task_id"]) if raw.get("task_id") is not None else None,
            session=int(raw["session"]) if raw.get("session") is not None else None,
            session_id=str(raw["session_id"]) if raw.get("session_id") is not None else None,
            wait_timeout_ms=int(raw.get("wait_timeout_ms", 15_000)),
            ttl_ms=int(raw.get("ttl_ms", 60_000)),
            viewer_yield=str(raw.get("viewer_yield") or "if_needed"),
        )


@dataclass(slots=True)
class ActiveLeaseSummary:
    lease_id: str | None = None
    plugin_id: str = ""
    alias: str = ""
    label: str | None = None
    priority: str = "background"
    state: str = "active"
    vram_mib: int = 0
    ram_mib: int = 0
    cpu_slots: int = 0
    gpu_exclusive: bool = False
    gpu_index: int = 0
    yieldable: bool = False
    retained_vram_mib: int = 0

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "plugin_id": self.plugin_id,
            "alias": self.alias,
            "priority": self.priority,
            "state": self.state,
            "vram_mib": int(self.vram_mib),
            "ram_mib": int(self.ram_mib),
            "cpu_slots": int(self.cpu_slots),
            "gpu_exclusive": bool(self.gpu_exclusive),
            "gpu_index": int(self.gpu_index),
            "yieldable": bool(self.yieldable),
        }
        if self.lease_id is not None:
            out["lease_id"] = self.lease_id
        if self.label is not None:
            out["label"] = self.label
        if self.retained_vram_mib:
            out["retained_vram_mib"] = int(self.retained_vram_mib)
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ActiveLeaseSummary:
        return cls(
            lease_id=str(raw["lease_id"]) if raw.get("lease_id") is not None else None,
            plugin_id=str(raw.get("plugin_id", "")),
            alias=str(raw.get("alias", "")),
            label=str(raw["label"]) if raw.get("label") is not None else None,
            priority=str(raw.get("priority") or "background"),
            state=str(raw.get("state") or "active"),
            vram_mib=int(raw.get("vram_mib", 0)),
            ram_mib=int(raw.get("ram_mib", 0)),
            cpu_slots=int(raw.get("cpu_slots", 0)),
            gpu_exclusive=bool(raw.get("gpu_exclusive", False)),
            gpu_index=int(raw.get("gpu_index", 0)),
            yieldable=bool(raw.get("yieldable", False)),
            retained_vram_mib=int(raw.get("retained_vram_mib", 0)),
        )


@dataclass(slots=True)
class RetainedCacheSummary:
    plugin_id: str = ""
    alias: str = ""
    gpu_index: int = 0
    retained_vram_mib: int = 0
    retained_ram_mib: int = 0
    reclaimable: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "plugin_id": self.plugin_id,
            "alias": self.alias,
            "gpu_index": int(self.gpu_index),
            "retained_vram_mib": int(self.retained_vram_mib),
            "retained_ram_mib": int(self.retained_ram_mib),
            "reclaimable": bool(self.reclaimable),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> RetainedCacheSummary:
        return cls(
            plugin_id=str(raw.get("plugin_id", "")),
            alias=str(raw.get("alias", "")),
            gpu_index=int(raw.get("gpu_index", 0)),
            retained_vram_mib=int(raw.get("retained_vram_mib", 0)),
            retained_ram_mib=int(raw.get("retained_ram_mib", 0)),
            reclaimable=bool(raw.get("reclaimable", False)),
        )


@dataclass(slots=True)
class ResourceBudgetSnapshot:
    gpu_vram_total_mib: int | None = None
    gpu_vram_source: str = "unknown"
    gpu_headroom_mib: int = 0
    viewer_vram_mib: int = 0
    reserved_vram_mib: int = 0
    available_vram_mib: int = 0
    driver_free_vram_mib: int | None = None
    ram_total_mib: int | None = None
    ram_headroom_mib: int = 0
    reserved_ram_mib: int = 0
    available_ram_mib: int | None = None
    cpu_limit: int = 0
    reserved_cpu_slots: int = 0
    active_leases: list[ActiveLeaseSummary] = field(default_factory=list)
    retained_caches: list[RetainedCacheSummary] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "gpu_vram_source": self.gpu_vram_source,
            "gpu_headroom_mib": int(self.gpu_headroom_mib),
            "viewer_vram_mib": int(self.viewer_vram_mib),
            "reserved_vram_mib": int(self.reserved_vram_mib),
            "available_vram_mib": int(self.available_vram_mib),
            "ram_headroom_mib": int(self.ram_headroom_mib),
            "reserved_ram_mib": int(self.reserved_ram_mib),
            "cpu_limit": int(self.cpu_limit),
            "reserved_cpu_slots": int(self.reserved_cpu_slots),
            "active_leases": [lease.to_dict() for lease in self.active_leases],
            "retained_caches": [cache.to_dict() for cache in self.retained_caches],
        }
        if self.gpu_vram_total_mib is not None:
            out["gpu_vram_total_mib"] = int(self.gpu_vram_total_mib)
        if self.driver_free_vram_mib is not None:
            out["driver_free_vram_mib"] = int(self.driver_free_vram_mib)
        if self.ram_total_mib is not None:
            out["ram_total_mib"] = int(self.ram_total_mib)
        if self.available_ram_mib is not None:
            out["available_ram_mib"] = int(self.available_ram_mib)
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ResourceBudgetSnapshot:
        return cls(
            gpu_vram_total_mib=(
                int(raw["gpu_vram_total_mib"])
                if raw.get("gpu_vram_total_mib") is not None
                else None
            ),
            gpu_vram_source=str(raw.get("gpu_vram_source") or "unknown"),
            gpu_headroom_mib=int(raw.get("gpu_headroom_mib", 0)),
            viewer_vram_mib=int(raw.get("viewer_vram_mib", 0)),
            reserved_vram_mib=int(raw.get("reserved_vram_mib", 0)),
            available_vram_mib=int(raw.get("available_vram_mib", 0)),
            driver_free_vram_mib=(
                int(raw["driver_free_vram_mib"])
                if raw.get("driver_free_vram_mib") is not None
                else None
            ),
            ram_total_mib=(
                int(raw["ram_total_mib"]) if raw.get("ram_total_mib") is not None else None
            ),
            ram_headroom_mib=int(raw.get("ram_headroom_mib", 0)),
            reserved_ram_mib=int(raw.get("reserved_ram_mib", 0)),
            available_ram_mib=(
                int(raw["available_ram_mib"]) if raw.get("available_ram_mib") is not None else None
            ),
            cpu_limit=int(raw.get("cpu_limit", 0)),
            reserved_cpu_slots=int(raw.get("reserved_cpu_slots", 0)),
            active_leases=[
                ActiveLeaseSummary.from_dict(item) for item in raw.get("active_leases", [])
            ],
            retained_caches=[
                RetainedCacheSummary.from_dict(item) for item in raw.get("retained_caches", [])
            ],
        )


@dataclass(slots=True)
class ResourceAcquireResult:
    status: str
    lease_id: str | None = None
    expires_in_ms: int | None = None
    granted: ResourceDemand | None = None
    parallel_with: list[str] = field(default_factory=list)
    preempted: list[str] = field(default_factory=list)
    reclaimed: list[str] = field(default_factory=list)
    viewer_yielded: bool = False
    snapshot: ResourceBudgetSnapshot = field(default_factory=ResourceBudgetSnapshot)
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "status": self.status,
            "parallel_with": list(self.parallel_with),
            "preempted": list(self.preempted),
            "reclaimed": list(self.reclaimed),
            "viewer_yielded": bool(self.viewer_yielded),
            "snapshot": self.snapshot.to_dict(),
        }
        if self.lease_id is not None:
            out["lease_id"] = self.lease_id
        if self.expires_in_ms is not None:
            out["expires_in_ms"] = int(self.expires_in_ms)
        if self.granted is not None:
            out["granted"] = self.granted.to_dict()
        if self.reason is not None:
            out["reason"] = self.reason
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ResourceAcquireResult:
        raw_granted = raw.get("granted")
        raw_snapshot = raw.get("snapshot")
        return cls(
            status=str(raw.get("status", "busy")),
            lease_id=str(raw["lease_id"]) if raw.get("lease_id") is not None else None,
            expires_in_ms=(
                int(raw["expires_in_ms"]) if raw.get("expires_in_ms") is not None else None
            ),
            granted=(
                ResourceDemand.from_dict(raw_granted) if isinstance(raw_granted, Mapping) else None
            ),
            parallel_with=[str(p) for p in raw.get("parallel_with", [])],
            preempted=[str(p) for p in raw.get("preempted", [])],
            reclaimed=[str(p) for p in raw.get("reclaimed", [])],
            viewer_yielded=bool(raw.get("viewer_yielded", False)),
            snapshot=(
                ResourceBudgetSnapshot.from_dict(raw_snapshot)
                if isinstance(raw_snapshot, Mapping)
                else ResourceBudgetSnapshot()
            ),
            reason=str(raw["reason"]) if raw.get("reason") is not None else None,
        )


ResourceUpdateResult = ResourceAcquireResult


@dataclass(slots=True)
class ResourceUpdateParams:
    lease_id: str
    demand: ResourceDemand
    label: str | None = None
    wait_timeout_ms: int = 5_000
    ttl_ms: int = 60_000
    viewer_yield: str = "if_needed"

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "lease_id": self.lease_id,
            "demand": self.demand.to_dict(),
            "wait_timeout_ms": int(self.wait_timeout_ms),
            "ttl_ms": int(self.ttl_ms),
            "viewer_yield": str(self.viewer_yield or "if_needed"),
        }
        if self.label is not None:
            out["label"] = self.label
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ResourceUpdateParams:
        raw_demand = raw.get("demand")
        return cls(
            lease_id=str(raw["lease_id"]),
            demand=(
                ResourceDemand.from_dict(raw_demand)
                if isinstance(raw_demand, Mapping)
                else ResourceDemand()
            ),
            label=str(raw["label"]) if raw.get("label") is not None else None,
            wait_timeout_ms=int(raw.get("wait_timeout_ms", 5_000)),
            ttl_ms=int(raw.get("ttl_ms", 60_000)),
            viewer_yield=str(raw.get("viewer_yield") or "if_needed"),
        )


@dataclass(slots=True)
class ResourceRenewParams:
    lease_id: str
    ttl_ms: int = 60_000

    def to_dict(self) -> dict[str, Any]:
        return {"lease_id": self.lease_id, "ttl_ms": int(self.ttl_ms)}

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ResourceRenewParams:
        return cls(
            lease_id=str(raw["lease_id"]),
            ttl_ms=int(raw.get("ttl_ms", 60_000)),
        )


@dataclass(slots=True)
class ResourceRenewResult:
    ok: bool
    expires_in_ms: int = 0
    state: str = "expired"

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": bool(self.ok),
            "expires_in_ms": int(self.expires_in_ms),
            "state": self.state,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ResourceRenewResult:
        return cls(
            ok=bool(raw.get("ok", False)),
            expires_in_ms=int(raw.get("expires_in_ms", 0)),
            state=str(raw.get("state") or "expired"),
        )


@dataclass(slots=True)
class ResourceReleaseParams:
    lease_id: str | None = None
    retained_vram_mib: int = 0
    retained_ram_mib: int = 0
    gpu_index: int = 0

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "retained_vram_mib": int(self.retained_vram_mib),
            "retained_ram_mib": int(self.retained_ram_mib),
            "gpu_index": int(self.gpu_index),
        }
        if self.lease_id is not None:
            out["lease_id"] = self.lease_id
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ResourceReleaseParams:
        return cls(
            lease_id=str(raw["lease_id"]) if raw.get("lease_id") is not None else None,
            retained_vram_mib=int(raw.get("retained_vram_mib", 0)),
            retained_ram_mib=int(raw.get("retained_ram_mib", 0)),
            gpu_index=int(raw.get("gpu_index", 0)),
        )


@dataclass(slots=True)
class ResourceReleaseResult:
    released: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {"released": bool(self.released)}

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ResourceReleaseResult:
        return cls(released=bool(raw.get("released", False)))


@dataclass(slots=True)
class ResourceQueryParams:
    demand: ResourceDemand
    priority: str = "active"

    def to_dict(self) -> dict[str, Any]:
        return {
            "demand": self.demand.to_dict(),
            "priority": str(self.priority or "active"),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ResourceQueryParams:
        raw_demand = raw.get("demand")
        return cls(
            demand=(
                ResourceDemand.from_dict(raw_demand)
                if isinstance(raw_demand, Mapping)
                else ResourceDemand()
            ),
            priority=str(raw.get("priority") or "active"),
        )


@dataclass(slots=True)
class ResourceQueryResult:
    snapshot: ResourceBudgetSnapshot = field(default_factory=ResourceBudgetSnapshot)
    admit_now: bool = False
    admit_with_reclaim: bool = False
    admit_with_preemption: bool = False
    admit_with_viewer_yield: bool = False
    would_reclaim: list[str] = field(default_factory=list)
    would_preempt: list[str] = field(default_factory=list)
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "snapshot": self.snapshot.to_dict(),
            "admit_now": bool(self.admit_now),
            "admit_with_reclaim": bool(self.admit_with_reclaim),
            "admit_with_preemption": bool(self.admit_with_preemption),
            "admit_with_viewer_yield": bool(self.admit_with_viewer_yield),
            "would_reclaim": list(self.would_reclaim),
            "would_preempt": list(self.would_preempt),
        }
        if self.reason is not None:
            out["reason"] = self.reason
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ResourceQueryResult:
        raw_snapshot = raw.get("snapshot")
        return cls(
            snapshot=(
                ResourceBudgetSnapshot.from_dict(raw_snapshot)
                if isinstance(raw_snapshot, Mapping)
                else ResourceBudgetSnapshot()
            ),
            admit_now=bool(raw.get("admit_now", False)),
            admit_with_reclaim=bool(raw.get("admit_with_reclaim", False)),
            admit_with_preemption=bool(raw.get("admit_with_preemption", False)),
            admit_with_viewer_yield=bool(raw.get("admit_with_viewer_yield", False)),
            would_reclaim=[str(p) for p in raw.get("would_reclaim", [])],
            would_preempt=[str(p) for p in raw.get("would_preempt", [])],
            reason=str(raw["reason"]) if raw.get("reason") is not None else None,
        )


@dataclass(slots=True)
class ResourcePauseParams:
    seq: int = 0
    lease_ids: list[str] = field(default_factory=list)
    reason: str = ""
    preempted_by: str = ""
    target_vram_mib: int = 0
    deadline_ms: int = 5_000

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": int(self.seq),
            "lease_ids": list(self.lease_ids),
            "reason": self.reason,
            "preempted_by": self.preempted_by,
            "target_vram_mib": int(self.target_vram_mib),
            "deadline_ms": int(self.deadline_ms),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ResourcePauseParams:
        return cls(
            seq=int(raw.get("seq", 0)),
            lease_ids=[str(lid) for lid in raw.get("lease_ids", [])],
            reason=str(raw.get("reason", "")),
            preempted_by=str(raw.get("preempted_by", "")),
            target_vram_mib=int(raw.get("target_vram_mib", 0)),
            deadline_ms=int(raw.get("deadline_ms", 5_000)),
        )


@dataclass(slots=True)
class ResourcePauseResult:
    paused: bool = True
    retained_vram_mib: int = 0
    retained_ram_mib: int = 0
    message: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "paused": bool(self.paused),
            "retained_vram_mib": int(self.retained_vram_mib),
            "retained_ram_mib": int(self.retained_ram_mib),
        }
        if self.message is not None:
            out["message"] = self.message
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ResourcePauseResult:
        return cls(
            paused=bool(raw.get("paused", False)),
            retained_vram_mib=int(raw.get("retained_vram_mib", 0)),
            retained_ram_mib=int(raw.get("retained_ram_mib", 0)),
            message=str(raw["message"]) if raw.get("message") is not None else None,
        )


@dataclass(slots=True)
class ResourceResumeParams:
    seq: int = 0
    lease_ids: list[str] = field(default_factory=list)
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": int(self.seq),
            "lease_ids": list(self.lease_ids),
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ResourceResumeParams:
        return cls(
            seq=int(raw.get("seq", 0)),
            lease_ids=[str(lid) for lid in raw.get("lease_ids", [])],
            reason=str(raw.get("reason", "")),
        )


@dataclass(slots=True)
class ResourceReclaimParams:
    gpu_index: int = 0
    reason: str = ""
    requested_by: str = ""
    target_vram_mib: int = 0
    urgent: bool = False
    deadline_ms: int = 5_000

    def to_dict(self) -> dict[str, Any]:
        return {
            "gpu_index": int(self.gpu_index),
            "reason": self.reason,
            "requested_by": self.requested_by,
            "target_vram_mib": int(self.target_vram_mib),
            "urgent": bool(self.urgent),
            "deadline_ms": int(self.deadline_ms),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ResourceReclaimParams:
        return cls(
            gpu_index=int(raw.get("gpu_index", 0)),
            reason=str(raw.get("reason", "")),
            requested_by=str(raw.get("requested_by", "")),
            target_vram_mib=int(raw.get("target_vram_mib", 0)),
            urgent=bool(raw.get("urgent", False)),
            deadline_ms=int(raw.get("deadline_ms", 5_000)),
        )


@dataclass(slots=True)
class ResourceReclaimResult:
    released_vram_mib: int = 0
    retained_vram_mib: int = 0
    retained_ram_mib: int = 0
    retry_after_ms: int | None = None
    message: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "released_vram_mib": int(self.released_vram_mib),
            "retained_vram_mib": int(self.retained_vram_mib),
            "retained_ram_mib": int(self.retained_ram_mib),
        }
        if self.retry_after_ms is not None:
            out["retry_after_ms"] = int(self.retry_after_ms)
        if self.message is not None:
            out["message"] = self.message
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ResourceReclaimResult:
        return cls(
            released_vram_mib=int(raw.get("released_vram_mib", 0)),
            retained_vram_mib=int(raw.get("retained_vram_mib", 0)),
            retained_ram_mib=int(raw.get("retained_ram_mib", 0)),
            retry_after_ms=(
                int(raw["retry_after_ms"]) if raw.get("retry_after_ms") is not None else None
            ),
            message=str(raw["message"]) if raw.get("message") is not None else None,
        )


# ---------------------------------------------------------------------------
# Unprojection, reactive session & config panel payloads
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class UnprojectHint:
    slot: tuple[int, int, int] | None = None
    slot_fraction: tuple[float, float, float] | None = None
    anchor_point_key: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if self.slot is not None:
            out["slot"] = [int(self.slot[0]), int(self.slot[1]), int(self.slot[2])]
        if self.slot_fraction is not None:
            out["slot_fraction"] = [
                float(self.slot_fraction[0]),
                float(self.slot_fraction[1]),
                float(self.slot_fraction[2]),
            ]
        if self.anchor_point_key is not None:
            out["anchor_point_key"] = self.anchor_point_key
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> UnprojectHint:
        return cls(
            slot=_opt_vec3_int(raw.get("slot")),
            slot_fraction=_opt_vec3_float(raw.get("slot_fraction")),
            anchor_point_key=(
                str(raw["anchor_point_key"]) if raw.get("anchor_point_key") is not None else None
            ),
        )


@dataclass(slots=True)
class LayoutUnprojectParams:
    session: int = 0
    layout_id: str = ""
    frame_id: str = ""
    coord_revision: int = 0
    position_cube: tuple[float, float, float] = (0.0, 0.0, 0.0)
    hint: UnprojectHint | None = None
    k: int = 8
    neighbor_metric: str = "cube3d"
    nullspace_prior: str = "local_knn"
    include_embedding: bool = False
    include_neighbor_embeddings: bool = False

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "session": int(self.session),
            "layout_id": self.layout_id,
            "frame_id": self.frame_id,
            "coord_revision": int(self.coord_revision),
            "position_cube": [
                float(self.position_cube[0]),
                float(self.position_cube[1]),
                float(self.position_cube[2]),
            ],
            "k": int(self.k),
            "neighbor_metric": str(self.neighbor_metric or "cube3d"),
            "nullspace_prior": str(self.nullspace_prior or "local_knn"),
            "include_embedding": bool(self.include_embedding),
            "include_neighbor_embeddings": bool(self.include_neighbor_embeddings),
        }
        if self.hint is not None:
            out["hint"] = self.hint.to_dict()
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> LayoutUnprojectParams:
        raw_hint = raw.get("hint")
        return cls(
            session=int(raw.get("session", 0)),
            layout_id=str(raw.get("layout_id", "")),
            frame_id=str(raw.get("frame_id", "")),
            coord_revision=int(raw.get("coord_revision", 0)),
            position_cube=_vec3_float(raw.get("position_cube")),
            hint=UnprojectHint.from_dict(raw_hint) if isinstance(raw_hint, Mapping) else None,
            k=int(raw.get("k", 8)),
            neighbor_metric=str(raw.get("neighbor_metric") or "cube3d"),
            nullspace_prior=str(raw.get("nullspace_prior") or "local_knn"),
            include_embedding=bool(raw.get("include_embedding", False)),
            include_neighbor_embeddings=bool(raw.get("include_neighbor_embeddings", False)),
        )


@dataclass(slots=True)
class UnprojectDimensionAxis:
    facet_key: str
    axis_label: str
    kind: str
    rank: int
    rank_count: int
    in_bounds: bool
    extrapolated: bool
    is_missing_slot: bool
    value: str | None = None
    tokens: list[str] = field(default_factory=list)
    numeric_value: float | None = None
    numeric_clamped: float | None = None
    bin_bounds: tuple[float | None, float | None] | None = None
    date_value: str | None = None
    slot_fraction: float = 0.0
    prev_value: str | None = None
    next_value: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "facet_key": self.facet_key,
            "axis_label": self.axis_label,
            "kind": self.kind,
            "rank": int(self.rank),
            "rank_count": int(self.rank_count),
            "in_bounds": bool(self.in_bounds),
            "extrapolated": bool(self.extrapolated),
            "is_missing_slot": bool(self.is_missing_slot),
            "slot_fraction": float(self.slot_fraction),
        }
        if self.value is not None:
            out["value"] = self.value
        if self.tokens:
            out["tokens"] = [str(t) for t in self.tokens]
        if self.numeric_value is not None:
            out["numeric_value"] = float(self.numeric_value)
        if self.numeric_clamped is not None:
            out["numeric_clamped"] = float(self.numeric_clamped)
        if self.bin_bounds is not None:
            out["bin_bounds"] = [
                float(self.bin_bounds[0]) if self.bin_bounds[0] is not None else None,
                float(self.bin_bounds[1]) if self.bin_bounds[1] is not None else None,
            ]
        if self.date_value is not None:
            out["date_value"] = self.date_value
        if self.prev_value is not None:
            out["prev_value"] = self.prev_value
        if self.next_value is not None:
            out["next_value"] = self.next_value
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> UnprojectDimensionAxis:
        raw_bounds = raw.get("bin_bounds")
        bin_bounds: tuple[float | None, float | None] | None = None
        if isinstance(raw_bounds, (list, tuple)) and len(raw_bounds) == 2:
            bin_bounds = (
                float(raw_bounds[0]) if raw_bounds[0] is not None else None,
                float(raw_bounds[1]) if raw_bounds[1] is not None else None,
            )
        return cls(
            facet_key=str(raw.get("facet_key", "")),
            axis_label=str(raw.get("axis_label", "")),
            kind=str(raw.get("kind", "none")),
            rank=int(raw.get("rank", 0)),
            rank_count=int(raw.get("rank_count", 0)),
            in_bounds=bool(raw.get("in_bounds", False)),
            extrapolated=bool(raw.get("extrapolated", False)),
            is_missing_slot=bool(raw.get("is_missing_slot", False)),
            value=str(raw["value"]) if raw.get("value") is not None else None,
            tokens=[str(t) for t in raw.get("tokens", [])],
            numeric_value=(
                float(raw["numeric_value"]) if raw.get("numeric_value") is not None else None
            ),
            numeric_clamped=(
                float(raw["numeric_clamped"]) if raw.get("numeric_clamped") is not None else None
            ),
            bin_bounds=bin_bounds,
            date_value=str(raw["date_value"]) if raw.get("date_value") is not None else None,
            slot_fraction=float(raw.get("slot_fraction", 0.0)),
            prev_value=str(raw["prev_value"]) if raw.get("prev_value") is not None else None,
            next_value=str(raw["next_value"]) if raw.get("next_value") is not None else None,
        )


@dataclass(slots=True)
class UnprojectDimensionsResult:
    axes: tuple[UnprojectDimensionAxis, UnprojectDimensionAxis, UnprojectDimensionAxis]
    cell_center_cube: tuple[float, float, float]
    cell_ranks: tuple[int, int, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "axes": [ax.to_dict() for ax in self.axes],
            "cell_center_cube": [
                float(self.cell_center_cube[0]),
                float(self.cell_center_cube[1]),
                float(self.cell_center_cube[2]),
            ],
            "cell_ranks": [
                int(self.cell_ranks[0]),
                int(self.cell_ranks[1]),
                int(self.cell_ranks[2]),
            ],
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> UnprojectDimensionsResult:
        raw_axes = raw.get("axes", [])
        if not isinstance(raw_axes, (list, tuple)) or len(raw_axes) != 3:
            raise ValueError("UnprojectDimensionsResult.axes must have length 3")
        axes = (
            UnprojectDimensionAxis.from_dict(raw_axes[0]),
            UnprojectDimensionAxis.from_dict(raw_axes[1]),
            UnprojectDimensionAxis.from_dict(raw_axes[2]),
        )
        ranks = _opt_vec3_int(raw.get("cell_ranks")) or (0, 0, 0)
        return cls(
            axes=axes,
            cell_center_cube=_vec3_float(raw.get("cell_center_cube")),
            cell_ranks=ranks,
        )


@dataclass(slots=True)
class UnprojectAxisPole:
    axis: int
    negative: str
    positive: str
    coord_norm: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "axis": int(self.axis),
            "negative": self.negative,
            "positive": self.positive,
            "coord_norm": float(self.coord_norm),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> UnprojectAxisPole:
        return cls(
            axis=int(raw.get("axis", 0)),
            negative=str(raw.get("negative", "")),
            positive=str(raw.get("positive", "")),
            coord_norm=float(raw.get("coord_norm", 0.0)),
        )


@dataclass(slots=True)
class UnprojectEmbeddingResult:
    model_id: str
    dim: int
    projection_mode: str
    nullspace_prior_used: str = "local_knn"
    target_vector: list[float] | None = None
    raw_norm: float = 0.0
    reprojection_error_cube: float = 0.0
    confidence: float = 0.0
    out_of_hull: bool = False
    fallback_used: bool = False
    approximate_axes: bool = False
    axis_descriptions: tuple[str, str, str] = ("", "", "")
    axis_poles: list[UnprojectAxisPole] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "model_id": self.model_id,
            "dim": int(self.dim),
            "projection_mode": self.projection_mode,
            "nullspace_prior_used": str(self.nullspace_prior_used or "local_knn"),
            "raw_norm": float(self.raw_norm),
            "reprojection_error_cube": float(self.reprojection_error_cube),
            "confidence": float(self.confidence),
            "out_of_hull": bool(self.out_of_hull),
            "fallback_used": bool(self.fallback_used),
            "approximate_axes": bool(self.approximate_axes),
            "axis_descriptions": [
                str(self.axis_descriptions[0]),
                str(self.axis_descriptions[1]),
                str(self.axis_descriptions[2]),
            ],
        }
        if self.target_vector is not None:
            out["target_vector"] = [float(v) for v in self.target_vector]
        if self.axis_poles:
            out["axis_poles"] = [pole.to_dict() for pole in self.axis_poles]
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> UnprojectEmbeddingResult:
        raw_desc = raw.get("axis_descriptions")
        if isinstance(raw_desc, (list, tuple)) and len(raw_desc) == 3:
            axis_desc = (str(raw_desc[0]), str(raw_desc[1]), str(raw_desc[2]))
        else:
            axis_desc = ("", "", "")
        raw_vec = raw.get("target_vector")
        return cls(
            model_id=str(raw.get("model_id", "")),
            dim=int(raw.get("dim", 0)),
            projection_mode=str(raw.get("projection_mode", "")),
            nullspace_prior_used=str(raw.get("nullspace_prior_used") or "local_knn"),
            target_vector=[float(v) for v in raw_vec] if isinstance(raw_vec, list) else None,
            raw_norm=float(raw.get("raw_norm", 0.0)),
            reprojection_error_cube=float(raw.get("reprojection_error_cube", 0.0)),
            confidence=float(raw.get("confidence", 0.0)),
            out_of_hull=bool(raw.get("out_of_hull", False)),
            fallback_used=bool(raw.get("fallback_used", False)),
            approximate_axes=bool(raw.get("approximate_axes", False)),
            axis_descriptions=axis_desc,
            axis_poles=[UnprojectAxisPole.from_dict(p) for p in raw.get("axis_poles", [])],
        )


@dataclass(slots=True)
class UnprojectNeighbor:
    item_id: int
    item_key: str = ""
    local_file: str | None = None
    position_cube: tuple[float, float, float] = (0.0, 0.0, 0.0)
    distance_cube: float = 0.0
    cosine_similarity: float | None = None
    weight: float = 0.0
    matched_axes: tuple[bool, bool, bool] | None = None
    embedding: list[float] | None = None
    facets: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "item_id": int(self.item_id),
            "item_key": self.item_key,
            "position_cube": [
                float(self.position_cube[0]),
                float(self.position_cube[1]),
                float(self.position_cube[2]),
            ],
            "distance_cube": float(self.distance_cube),
            "weight": float(self.weight),
        }
        if self.local_file is not None:
            out["local_file"] = self.local_file
        if self.cosine_similarity is not None:
            out["cosine_similarity"] = float(self.cosine_similarity)
        if self.matched_axes is not None:
            out["matched_axes"] = [
                bool(self.matched_axes[0]),
                bool(self.matched_axes[1]),
                bool(self.matched_axes[2]),
            ]
        if self.embedding is not None:
            out["embedding"] = [float(v) for v in self.embedding]
        if self.facets:
            out["facets"] = dict(self.facets)
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> UnprojectNeighbor:
        raw_matched = raw.get("matched_axes")
        matched = (
            (bool(raw_matched[0]), bool(raw_matched[1]), bool(raw_matched[2]))
            if isinstance(raw_matched, (list, tuple)) and len(raw_matched) == 3
            else None
        )
        raw_emb = raw.get("embedding")
        return cls(
            item_id=int(raw["item_id"]),
            item_key=str(raw.get("item_key", "")),
            local_file=str(raw["local_file"]) if raw.get("local_file") is not None else None,
            position_cube=_vec3_float(raw.get("position_cube")),
            distance_cube=float(raw.get("distance_cube", 0.0)),
            cosine_similarity=(
                float(raw["cosine_similarity"])
                if raw.get("cosine_similarity") is not None
                else None
            ),
            weight=float(raw.get("weight", 0.0)),
            matched_axes=matched,
            embedding=[float(v) for v in raw_emb] if isinstance(raw_emb, list) else None,
            facets=dict(raw.get("facets", {})),
        )


@dataclass(slots=True)
class LayoutUnprojectResult:
    frame_id: str
    coord_revision: int
    layout_id: str
    dimensions: UnprojectDimensionsResult | None = None
    embedding: UnprojectEmbeddingResult | None = None
    neighbors: list[UnprojectNeighbor] = field(default_factory=list)
    suggested_group: PointGroup | None = None
    coordinate_labels: tuple[str | None, str | None, str | None] = (None, None, None)
    in_bounds: bool = False
    cell_occupied: bool = False
    cell_item_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "frame_id": self.frame_id,
            "coord_revision": int(self.coord_revision),
            "layout_id": self.layout_id,
            "neighbors": [n.to_dict() for n in self.neighbors],
            "coordinate_labels": list(self.coordinate_labels),
            "in_bounds": bool(self.in_bounds),
            "cell_occupied": bool(self.cell_occupied),
            "cell_item_count": int(self.cell_item_count),
        }
        if self.dimensions is not None:
            out["dimensions"] = self.dimensions.to_dict()
        if self.embedding is not None:
            out["embedding"] = self.embedding.to_dict()
        if self.suggested_group is not None:
            out["suggested_group"] = self.suggested_group.to_dict()
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> LayoutUnprojectResult:
        raw_dims = raw.get("dimensions")
        raw_emb = raw.get("embedding")
        raw_group = raw.get("suggested_group")
        return cls(
            frame_id=str(raw.get("frame_id", "")),
            coord_revision=int(raw.get("coord_revision", 0)),
            layout_id=str(raw.get("layout_id", "")),
            dimensions=(
                UnprojectDimensionsResult.from_dict(raw_dims)
                if isinstance(raw_dims, Mapping)
                else None
            ),
            embedding=(
                UnprojectEmbeddingResult.from_dict(raw_emb)
                if isinstance(raw_emb, Mapping)
                else None
            ),
            neighbors=[UnprojectNeighbor.from_dict(n) for n in raw.get("neighbors", [])],
            suggested_group=(
                PointGroup.from_dict(raw_group) if isinstance(raw_group, Mapping) else None
            ),
            coordinate_labels=_vec3_opt_str(raw.get("coordinate_labels")),
            in_bounds=bool(raw.get("in_bounds", False)),
            cell_occupied=bool(raw.get("cell_occupied", False)),
            cell_item_count=int(raw.get("cell_item_count", 0)),
        )


@dataclass(slots=True)
class HostUnprojectParams:
    session_id: str
    coord_revision: int
    position_cube: tuple[float, float, float]
    hint: UnprojectHint | None = None
    k: int = 8
    neighbor_metric: str = "cube3d"
    nullspace_prior: str = "local_knn"
    include_embedding: bool = False
    include_neighbor_embeddings: bool = False
    include_facets: bool = False
    facet_keys: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "session_id": self.session_id,
            "coord_revision": int(self.coord_revision),
            "position_cube": [
                float(self.position_cube[0]),
                float(self.position_cube[1]),
                float(self.position_cube[2]),
            ],
            "k": int(self.k),
            "neighbor_metric": str(self.neighbor_metric or "cube3d"),
            "nullspace_prior": str(self.nullspace_prior or "local_knn"),
            "include_embedding": bool(self.include_embedding),
            "include_neighbor_embeddings": bool(self.include_neighbor_embeddings),
            "include_facets": bool(self.include_facets),
        }
        if self.hint is not None:
            out["hint"] = self.hint.to_dict()
        if self.facet_keys:
            out["facet_keys"] = [str(k) for k in self.facet_keys]
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> HostUnprojectParams:
        raw_hint = raw.get("hint")
        return cls(
            session_id=str(raw["session_id"]),
            coord_revision=int(raw["coord_revision"]),
            position_cube=_vec3_float(raw.get("position_cube")),
            hint=UnprojectHint.from_dict(raw_hint) if isinstance(raw_hint, Mapping) else None,
            k=int(raw.get("k", 8)),
            neighbor_metric=str(raw.get("neighbor_metric") or "cube3d"),
            nullspace_prior=str(raw.get("nullspace_prior") or "local_knn"),
            include_embedding=bool(raw.get("include_embedding", False)),
            include_neighbor_embeddings=bool(raw.get("include_neighbor_embeddings", False)),
            include_facets=bool(raw.get("include_facets", False)),
            facet_keys=[str(k) for k in raw.get("facet_keys", [])],
        )


@dataclass(slots=True)
class ReactivePanelState:
    sections: list[dict[str, Any]] = field(default_factory=list)
    stats: list[StatLine | dict[str, str]] = field(default_factory=list)
    dwell_armed: bool | None = None
    dwell_ms: int | None = None
    dedup_radius_cube: float | None = None
    look_ahead_cubes: float | None = None
    error: str | None = None
    clear_drafts: bool = False

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "sections": [dict(s) for s in self.sections],
            "stats": [s.to_dict() if isinstance(s, StatLine) else dict(s) for s in self.stats],
            "clear_drafts": bool(self.clear_drafts),
        }
        if self.dwell_armed is not None:
            out["dwell_armed"] = bool(self.dwell_armed)
        if self.dwell_ms is not None:
            out["dwell_ms"] = int(self.dwell_ms)
        if self.dedup_radius_cube is not None:
            out["dedup_radius_cube"] = float(self.dedup_radius_cube)
        if self.look_ahead_cubes is not None:
            out["look_ahead_cubes"] = float(self.look_ahead_cubes)
        if self.error is not None:
            out["error"] = self.error
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ReactivePanelState:
        return cls(
            sections=[dict(s) for s in raw.get("sections", [])],
            stats=[StatLine.from_dict(s) for s in raw.get("stats", [])],
            dwell_armed=(bool(raw["dwell_armed"]) if raw.get("dwell_armed") is not None else None),
            dwell_ms=int(raw["dwell_ms"]) if raw.get("dwell_ms") is not None else None,
            dedup_radius_cube=(
                float(raw["dedup_radius_cube"])
                if raw.get("dedup_radius_cube") is not None
                else None
            ),
            look_ahead_cubes=(
                float(raw["look_ahead_cubes"]) if raw.get("look_ahead_cubes") is not None else None
            ),
            error=str(raw["error"]) if raw.get("error") is not None else None,
            clear_drafts=bool(raw.get("clear_drafts", False)),
        )


@dataclass(slots=True)
class ReactiveSessionOpenParams:
    reactive_id: str = ""
    session_id: str = ""
    layout_id: str = ""
    coord_revision: int = 0
    sources: list[dict[str, Any]] = field(default_factory=list)
    control_values: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "reactive_id": self.reactive_id,
            "session_id": self.session_id,
            "layout_id": self.layout_id,
            "coord_revision": int(self.coord_revision),
            "sources": list(self.sources),
            "control_values": dict(self.control_values),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ReactiveSessionOpenParams:
        return cls(
            reactive_id=str(raw.get("reactive_id", "")),
            session_id=str(raw.get("session_id", "")),
            layout_id=str(raw.get("layout_id", "")),
            coord_revision=int(raw.get("coord_revision", 0)),
            sources=list(raw.get("sources", [])),
            control_values=dict(raw.get("control_values", {})),
        )


@dataclass(slots=True)
class ReactiveControlsParams:
    reactive_id: str = ""
    session_id: str = ""
    layout_id: str = ""
    coord_revision: int = 0
    sources: list[dict[str, Any]] = field(default_factory=list)
    control_values: dict[str, Any] = field(default_factory=dict)
    activated: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "reactive_id": self.reactive_id,
            "session_id": self.session_id,
            "layout_id": self.layout_id,
            "coord_revision": int(self.coord_revision),
            "sources": list(self.sources),
            "control_values": dict(self.control_values),
        }
        if self.activated is not None:
            out["activated"] = self.activated
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ReactiveControlsParams:
        return cls(
            reactive_id=str(raw.get("reactive_id", "")),
            session_id=str(raw.get("session_id", "")),
            layout_id=str(raw.get("layout_id", "")),
            coord_revision=int(raw.get("coord_revision", 0)),
            sources=list(raw.get("sources", [])),
            control_values=dict(raw.get("control_values", {})),
            activated=str(raw["activated"]) if raw.get("activated") is not None else None,
        )


@dataclass(slots=True)
class ReactiveViewportEventParams:
    session_id: str
    stream_epoch: int = 0
    coord_revision: int = 0
    layout_id: str = ""
    trigger: str = "dwell"
    position_cube: tuple[float, float, float] = (0.0, 0.0, 0.0)
    forward: tuple[float, float, float] = (0.0, 0.0, -1.0)
    target_cube: tuple[float, float, float] = (0.0, 0.0, 0.0)
    speed: float = 0.0
    active: bool = True
    dwell_ms: int = 0
    nearest_point_key: str | None = None
    nearest_distance_cube: float | None = None
    unproject: LayoutUnprojectResult | None = None
    unproject_unavailable_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "session_id": self.session_id,
            "stream_epoch": int(self.stream_epoch),
            "coord_revision": int(self.coord_revision),
            "layout_id": self.layout_id,
            "trigger": str(self.trigger or "dwell"),
            "position_cube": [
                float(self.position_cube[0]),
                float(self.position_cube[1]),
                float(self.position_cube[2]),
            ],
            "forward": [
                float(self.forward[0]),
                float(self.forward[1]),
                float(self.forward[2]),
            ],
            "target_cube": [
                float(self.target_cube[0]),
                float(self.target_cube[1]),
                float(self.target_cube[2]),
            ],
            "speed": float(self.speed),
            "active": bool(self.active),
            "dwell_ms": int(self.dwell_ms),
        }
        if self.nearest_point_key is not None:
            out["nearest_point_key"] = self.nearest_point_key
        if self.nearest_distance_cube is not None:
            out["nearest_distance_cube"] = float(self.nearest_distance_cube)
        if self.unproject is not None:
            out["unproject"] = self.unproject.to_dict()
        if self.unproject_unavailable_reason is not None:
            out["unproject_unavailable_reason"] = self.unproject_unavailable_reason
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ReactiveViewportEventParams:
        raw_unproject = raw.get("unproject")
        return cls(
            session_id=str(raw["session_id"]),
            stream_epoch=int(raw.get("stream_epoch", 0)),
            coord_revision=int(raw.get("coord_revision", 0)),
            layout_id=str(raw.get("layout_id", "")),
            trigger=str(raw.get("trigger") or "dwell"),
            position_cube=_vec3_float(raw.get("position_cube")),
            forward=_vec3_float(raw.get("forward"), default=(0.0, 0.0, -1.0)),
            target_cube=_vec3_float(raw.get("target_cube")),
            speed=float(raw.get("speed", 0.0)),
            active=bool(raw.get("active", True)),
            dwell_ms=int(raw.get("dwell_ms", 0)),
            nearest_point_key=(
                str(raw["nearest_point_key"]) if raw.get("nearest_point_key") is not None else None
            ),
            nearest_distance_cube=(
                float(raw["nearest_distance_cube"])
                if raw.get("nearest_distance_cube") is not None
                else None
            ),
            unproject=(
                LayoutUnprojectResult.from_dict(raw_unproject)
                if isinstance(raw_unproject, Mapping)
                else None
            ),
            unproject_unavailable_reason=(
                str(raw["unproject_unavailable_reason"])
                if raw.get("unproject_unavailable_reason") is not None
                else None
            ),
        )


@dataclass(slots=True)
class ReactiveViewportEventAck:
    accepted: bool = True
    job_id: str | None = None
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"accepted": bool(self.accepted)}
        if self.job_id is not None:
            out["job_id"] = self.job_id
        if self.reason is not None:
            out["reason"] = self.reason
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ReactiveViewportEventAck:
        return cls(
            accepted=bool(raw.get("accepted", False)),
            job_id=str(raw["job_id"]) if raw.get("job_id") is not None else None,
            reason=str(raw["reason"]) if raw.get("reason") is not None else None,
        )


@dataclass(slots=True)
class ReactiveTaskControlParams:
    session_id: str
    task_id: str
    action: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "task_id": self.task_id,
            "action": self.action,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ReactiveTaskControlParams:
        return cls(
            session_id=str(raw["session_id"]),
            task_id=str(raw["task_id"]),
            action=str(raw["action"]),
        )


@dataclass(slots=True)
class ReactiveSessionCloseParams:
    session_id: str

    def to_dict(self) -> dict[str, Any]:
        return {"session_id": self.session_id}

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ReactiveSessionCloseParams:
        return cls(session_id=str(raw["session_id"]))


@dataclass(slots=True)
class ReactivePanelUpdateParams:
    session_id: str
    sections: list[dict[str, Any]] = field(default_factory=list)
    stats: list[StatLine | dict[str, str]] = field(default_factory=list)
    dwell_armed: bool | None = None
    dwell_ms: int | None = None
    dedup_radius_cube: float | None = None
    look_ahead_cubes: float | None = None
    error: str | None = None
    clear_drafts: bool = False

    @classmethod
    def from_panel_state(
        cls, session_id: str, state: ReactivePanelState
    ) -> ReactivePanelUpdateParams:
        return cls(
            session_id=session_id,
            sections=list(state.sections),
            stats=list(state.stats),
            dwell_armed=state.dwell_armed,
            dwell_ms=state.dwell_ms,
            dedup_radius_cube=state.dedup_radius_cube,
            look_ahead_cubes=state.look_ahead_cubes,
            error=state.error,
            clear_drafts=state.clear_drafts,
        )

    def to_panel_state(self) -> ReactivePanelState:
        return ReactivePanelState(
            sections=list(self.sections),
            stats=list(self.stats),
            dwell_armed=self.dwell_armed,
            dwell_ms=self.dwell_ms,
            dedup_radius_cube=self.dedup_radius_cube,
            look_ahead_cubes=self.look_ahead_cubes,
            error=self.error,
            clear_drafts=self.clear_drafts,
        )

    def to_dict(self) -> dict[str, Any]:
        out = self.to_panel_state().to_dict()
        out["session_id"] = self.session_id
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ReactivePanelUpdateParams:
        nested = raw.get("state") or raw.get("panel")
        source = nested if isinstance(nested, Mapping) else raw
        state = ReactivePanelState.from_dict(source)
        return cls.from_panel_state(str(raw["session_id"]), state)


@dataclass(slots=True)
class ReactivePointUpsert:
    local_id: str
    status: str
    position_cube: tuple[float, float, float] | None = None
    group: PointGroup | None = None
    coordinate_labels: tuple[str | None, str | None, str | None] | None = None
    face_label: str | None = None
    progress: float | None = None
    preview_file: str | None = None
    local_file: str | None = None
    local_files: list[str] = field(default_factory=list)
    expected_prefix: str | None = None
    output_dir: str | None = None
    facets: dict[str, Any] = field(default_factory=dict)
    pin_position: bool = False
    error_detail: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "local_id": self.local_id,
            "status": self.status,
            "pin_position": bool(self.pin_position),
        }
        if self.position_cube is not None:
            out["position_cube"] = [
                float(self.position_cube[0]),
                float(self.position_cube[1]),
                float(self.position_cube[2]),
            ]
        if self.group is not None:
            out["group"] = self.group.to_dict()
        if self.coordinate_labels is not None:
            out["coordinate_labels"] = list(self.coordinate_labels)
        if self.face_label is not None:
            out["face_label"] = self.face_label
        if self.progress is not None:
            out["progress"] = float(self.progress)
        if self.preview_file is not None:
            out["preview_file"] = self.preview_file
        if self.local_file is not None:
            out["local_file"] = self.local_file
        if self.local_files:
            out["local_files"] = [str(p) for p in self.local_files]
        if self.expected_prefix is not None:
            out["expected_prefix"] = self.expected_prefix
        if self.output_dir is not None:
            out["output_dir"] = self.output_dir
        if self.facets:
            out["facets"] = dict(self.facets)
        if self.error_detail is not None:
            out["error_detail"] = self.error_detail
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ReactivePointUpsert:
        raw_group = raw.get("group")
        raw_labels = raw.get("coordinate_labels")
        return cls(
            local_id=str(raw["local_id"]),
            status=str(raw["status"]),
            position_cube=_opt_vec3_float(raw.get("position_cube")),
            group=PointGroup.from_dict(raw_group) if isinstance(raw_group, Mapping) else None,
            coordinate_labels=(
                _vec3_opt_str(raw_labels) if isinstance(raw_labels, (list, tuple)) else None
            ),
            face_label=str(raw["face_label"]) if raw.get("face_label") is not None else None,
            progress=float(raw["progress"]) if raw.get("progress") is not None else None,
            preview_file=(
                str(raw["preview_file"]) if raw.get("preview_file") is not None else None
            ),
            local_file=str(raw["local_file"]) if raw.get("local_file") is not None else None,
            local_files=[str(p) for p in raw.get("local_files", [])],
            expected_prefix=(
                str(raw["expected_prefix"]) if raw.get("expected_prefix") is not None else None
            ),
            output_dir=str(raw["output_dir"]) if raw.get("output_dir") is not None else None,
            facets=dict(raw.get("facets", {})),
            pin_position=bool(raw.get("pin_position", False)),
            error_detail=(
                str(raw["error_detail"]) if raw.get("error_detail") is not None else None
            ),
        )


@dataclass(slots=True)
class SessionPointsUpsertParams:
    session_id: str
    coord_revision: int | None = None
    points: list[ReactivePointUpsert] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "session_id": self.session_id,
            "points": [
                p.to_dict() if isinstance(p, ReactivePointUpsert) else dict(p) for p in self.points
            ],
        }
        if self.coord_revision is not None:
            out["coord_revision"] = int(self.coord_revision)
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> SessionPointsUpsertParams:
        return cls(
            session_id=str(raw["session_id"]),
            coord_revision=(
                int(raw["coord_revision"]) if raw.get("coord_revision") is not None else None
            ),
            points=[ReactivePointUpsert.from_dict(p) for p in raw.get("points", [])],
        )


@dataclass(slots=True)
class UpsertedPointReceipt:
    local_id: str
    point_key: str
    image_id: int
    status: str
    media_rev: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "local_id": self.local_id,
            "point_key": self.point_key,
            "image_id": int(self.image_id),
            "status": self.status,
            "media_rev": int(self.media_rev),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> UpsertedPointReceipt:
        return cls(
            local_id=str(raw["local_id"]),
            point_key=str(raw["point_key"]),
            image_id=int(raw["image_id"]),
            status=str(raw["status"]),
            media_rev=int(raw["media_rev"]),
        )


@dataclass(slots=True)
class SessionPointsUpsertResult:
    accepted: list[UpsertedPointReceipt] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"accepted": [r.to_dict() for r in self.accepted]}

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> SessionPointsUpsertResult:
        return cls(accepted=[UpsertedPointReceipt.from_dict(r) for r in raw.get("accepted", [])])


@dataclass(slots=True)
class SessionPointsRemoveParams:
    session_id: str
    local_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "local_ids": [str(lid) for lid in self.local_ids],
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> SessionPointsRemoveParams:
        return cls(
            session_id=str(raw["session_id"]),
            local_ids=[str(lid) for lid in raw.get("local_ids", [])],
        )


@dataclass(slots=True)
class SessionPointsRemoveResult:
    removed: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"removed": [str(lid) for lid in self.removed]}

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> SessionPointsRemoveResult:
        raw_removed = raw.get("removed", [])
        if isinstance(raw_removed, list):
            return cls(removed=[str(lid) for lid in raw_removed])
        return cls(removed=[])


@dataclass(slots=True)
class EnsureLocalSourceParams:
    session_id: str
    path: str
    label: str | None = None
    recursive: bool = True
    watch: bool = True
    persist: bool = False

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "session_id": self.session_id,
            "path": self.path,
            "recursive": bool(self.recursive),
            "watch": bool(self.watch),
            "persist": bool(self.persist),
        }
        if self.label is not None:
            out["label"] = self.label
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> EnsureLocalSourceParams:
        return cls(
            session_id=str(raw["session_id"]),
            path=str(raw["path"]),
            label=str(raw["label"]) if raw.get("label") is not None else None,
            recursive=bool(raw.get("recursive", True)),
            watch=bool(raw.get("watch", True)),
            persist=bool(raw.get("persist", False)),
        )


@dataclass(slots=True)
class EnsureLocalSourceResult:
    entry_id: str
    canonical_path: str
    added: bool
    watching: bool
    sources: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "canonical_path": self.canonical_path,
            "added": bool(self.added),
            "watching": bool(self.watching),
            "sources": [dict(s) for s in self.sources],
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> EnsureLocalSourceResult:
        return cls(
            entry_id=str(raw.get("entry_id", "")),
            canonical_path=str(raw.get("canonical_path", "")),
            added=bool(raw.get("added", False)),
            watching=bool(raw.get("watching", False)),
            sources=[dict(s) for s in raw.get("sources", [])],
        )


@dataclass(slots=True)
class ConfigPanelParams:
    settings: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"settings": dict(self.settings)}

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ConfigPanelParams:
        return cls(settings=dict(raw.get("settings", {})))


# ---------------------------------------------------------------------------
# Plugin-namespaced channel pub/sub payloads
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class ChannelPublishParams:
    session_id: str
    channel: str
    payload: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "channel": self.channel,
            "payload": dict(self.payload),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ChannelPublishParams:
        raw_payload = raw.get("payload")
        return cls(
            session_id=str(raw["session_id"]),
            channel=str(raw["channel"]),
            payload=dict(raw_payload) if isinstance(raw_payload, Mapping) else {},
        )


@dataclass(slots=True)
class ChannelPublishResult:
    delivered: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {"delivered": int(self.delivered)}

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ChannelPublishResult:
        return cls(delivered=int(raw.get("delivered", 0)))


@dataclass(slots=True)
class ChannelEventParams:
    session_id: str
    channel: str
    publisher_plugin_id: str
    payload: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "channel": self.channel,
            "publisher_plugin_id": self.publisher_plugin_id,
            "payload": dict(self.payload),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ChannelEventParams:
        raw_payload = raw.get("payload")
        return cls(
            session_id=str(raw["session_id"]),
            channel=str(raw["channel"]),
            publisher_plugin_id=str(raw["publisher_plugin_id"]),
            payload=dict(raw_payload) if isinstance(raw_payload, Mapping) else {},
        )
