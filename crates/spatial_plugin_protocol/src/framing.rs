//! Length-prefixed binary framing and JSON-RPC 2.0 envelopes for host-plugin IPC.
//!
//! Frame layout:
//! - `u32` big-endian payload length (at most [`MAX_FRAME_BYTES`], 64 MiB)
//! - `u8` frame kind (`0` = JSON-RPC 2.0 UTF-8, `1` = binary attachment)
//! - `payload` bytes
//!
//! Kind `1` (binary attachment) begins with a 12-byte big-endian header:
//! `u64 msg_id | u32 attachment_id`, followed by raw attachment bytes so
//! interleaved heartbeats or concurrent RPCs cannot mis-assign attachments.

use std::io::{self, Read, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Maximum payload length for a single frame (64 MiB).
pub const MAX_FRAME_BYTES: usize = 64 * 1024 * 1024;

/// Bytes in a frame's header: the payload length, then the kind.
pub const FRAME_HEADER_BYTES: usize = 5;

/// Default per-plugin in-flight frame memory reservation budget (512 MiB).
pub const DEFAULT_PLUGIN_MEMORY_BUDGET: usize = 512 * 1024 * 1024;

/// Size of the `(msg_id: u64, attachment_id: u32)` prefix on binary frames.
pub const BINARY_ATTACHMENT_HEADER_BYTES: usize = 12;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum FrameKind {
    JsonRpc = 0,
    BinaryAttachment = 1,
}

impl FrameKind {
    pub fn from_byte(byte: u8) -> Result<Self, FrameError> {
        match byte {
            0 => Ok(Self::JsonRpc),
            1 => Ok(Self::BinaryAttachment),
            other => Err(FrameError::UnknownKind(other)),
        }
    }
}

#[derive(Debug, Error)]
pub enum FrameError {
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),
    #[error("unexpected EOF while reading frame")]
    Eof,
    #[error("unknown frame kind {0}")]
    UnknownKind(u8),
    #[error("frame length {len} exceeds maximum {max} bytes")]
    FrameTooLarge { len: usize, max: usize },
    #[error("frame length {len} exceeds plugin memory budget ({available} bytes available)")]
    BudgetExceeded { len: usize, available: usize },
    #[error("binary attachment frame too short ({0} bytes, need at least {BINARY_ATTACHMENT_HEADER_BYTES})")]
    MalformedAttachment(usize),
    #[error("JSON-RPC decode error: {0}")]
    Json(#[from] serde_json::Error),
}

/// Shared per-plugin byte budget reserved *before* allocating frame payloads.
#[derive(Debug, Clone)]
pub struct MemoryBudget {
    limit: usize,
    used: Arc<AtomicUsize>,
}

impl MemoryBudget {
    pub fn new(limit: usize) -> Self {
        Self {
            limit,
            used: Arc::new(AtomicUsize::new(0)),
        }
    }

    pub fn default_plugin() -> Self {
        Self::new(DEFAULT_PLUGIN_MEMORY_BUDGET)
    }

    pub fn used(&self) -> usize {
        self.used.load(Ordering::Acquire)
    }

    pub fn limit(&self) -> usize {
        self.limit
    }

    pub fn try_reserve(&self, bytes: usize) -> Result<MemoryReservation, FrameError> {
        loop {
            let current = self.used.load(Ordering::Acquire);
            let next = current.saturating_add(bytes);
            if next > self.limit {
                return Err(FrameError::BudgetExceeded {
                    len: bytes,
                    available: self.limit.saturating_sub(current),
                });
            }
            if self
                .used
                .compare_exchange_weak(current, next, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                return Ok(MemoryReservation {
                    bytes,
                    used: Arc::clone(&self.used),
                });
            }
        }
    }
}

/// RAII memory reservation released automatically when the frame is dropped.
#[derive(Debug)]
pub struct MemoryReservation {
    bytes: usize,
    used: Arc<AtomicUsize>,
}

impl MemoryReservation {
    pub fn bytes(&self) -> usize {
        self.bytes
    }
}

impl Drop for MemoryReservation {
    fn drop(&mut self) {
        self.used.fetch_sub(self.bytes, Ordering::AcqRel);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BinaryAttachmentHeader {
    pub msg_id: u64,
    pub attachment_id: u32,
}

#[derive(Debug)]
pub struct Frame {
    pub kind: FrameKind,
    pub payload: Vec<u8>,
    pub reservation: Option<MemoryReservation>,
}

impl Frame {
    /// Decodes a JSON-RPC message from a `FrameKind::JsonRpc` frame.
    pub fn decode_json_rpc(&self) -> Result<RpcMessage, FrameError> {
        Ok(serde_json::from_slice(&self.payload)?)
    }

    /// Splits a `FrameKind::BinaryAttachment` payload into its header and slice.
    pub fn decode_attachment(&self) -> Result<(BinaryAttachmentHeader, &[u8]), FrameError> {
        if self.payload.len() < BINARY_ATTACHMENT_HEADER_BYTES {
            return Err(FrameError::MalformedAttachment(self.payload.len()));
        }
        let msg_id = u64::from_be_bytes(self.payload[0..8].try_into().expect("8 bytes"));
        let attachment_id = u32::from_be_bytes(self.payload[8..12].try_into().expect("4 bytes"));
        Ok((
            BinaryAttachmentHeader {
                msg_id,
                attachment_id,
            },
            &self.payload[BINARY_ATTACHMENT_HEADER_BYTES..],
        ))
    }
}

/// Reads one frame from `reader`, checking `MAX_FRAME_BYTES` and reserving
/// `budget` *before* allocating the payload. Oversized or over-budget frames
/// are drained from the stream so framing remains synchronized.
pub fn read_frame(
    reader: &mut impl Read,
    budget: Option<&MemoryBudget>,
) -> Result<Option<Frame>, FrameError> {
    let mut header = [0u8; FRAME_HEADER_BYTES];
    if !read_exact_or_eof(reader, &mut header)? {
        return Ok(None);
    }
    let len = u32::from_be_bytes([header[0], header[1], header[2], header[3]]) as usize;
    let kind_byte = header[4];

    if len > MAX_FRAME_BYTES {
        drain_exact(reader, len)?;
        return Err(FrameError::FrameTooLarge {
            len,
            max: MAX_FRAME_BYTES,
        });
    }
    let kind = match FrameKind::from_byte(kind_byte) {
        Ok(kind) => kind,
        Err(err) => {
            drain_exact(reader, len)?;
            return Err(err);
        }
    };
    let reservation = match budget {
        Some(budget) => match budget.try_reserve(len) {
            Ok(res) => Some(res),
            Err(err) => {
                drain_exact(reader, len)?;
                return Err(err);
            }
        },
        None => None,
    };

    let mut payload = vec![0u8; len];
    reader.read_exact(&mut payload).map_err(|err| {
        if err.kind() == io::ErrorKind::UnexpectedEof {
            FrameError::Eof
        } else {
            FrameError::Io(err)
        }
    })?;
    Ok(Some(Frame {
        kind,
        payload,
        reservation,
    }))
}

/// One read, tried again when a signal interrupts it.
fn read_some(reader: &mut impl Read, buf: &mut [u8]) -> io::Result<usize> {
    loop {
        match reader.read(buf) {
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            result => return result,
        }
    }
}

fn read_exact_or_eof(reader: &mut impl Read, buf: &mut [u8]) -> Result<bool, FrameError> {
    let mut read_total = 0;
    while read_total < buf.len() {
        match read_some(reader, &mut buf[read_total..])? {
            0 if read_total == 0 => return Ok(false),
            0 => return Err(FrameError::Eof),
            n => read_total += n,
        }
    }
    Ok(true)
}

fn drain_exact(reader: &mut impl Read, mut remaining: usize) -> Result<(), FrameError> {
    let mut discard = [0u8; 8192];
    while remaining > 0 {
        let chunk = remaining.min(discard.len());
        let read = read_some(reader, &mut discard[..chunk])?;
        if read == 0 {
            return Err(FrameError::Eof);
        }
        remaining -= read;
    }
    Ok(())
}

/// Writes one framed payload to `writer` and flushes.
pub fn write_frame(
    writer: &mut impl Write,
    kind: FrameKind,
    payload: &[u8],
) -> Result<(), FrameError> {
    if payload.len() > MAX_FRAME_BYTES {
        return Err(FrameError::FrameTooLarge {
            len: payload.len(),
            max: MAX_FRAME_BYTES,
        });
    }
    let mut header = [0u8; 5];
    header[0..4].copy_from_slice(&(payload.len() as u32).to_be_bytes());
    header[4] = kind as u8;
    writer.write_all(&header)?;
    writer.write_all(payload)?;
    writer.flush()?;
    Ok(())
}

/// Encodes and writes a JSON-RPC 2.0 message frame.
pub fn write_json_rpc(writer: &mut impl Write, message: &RpcMessage) -> Result<(), FrameError> {
    let payload = serde_json::to_vec(message)?;
    write_frame(writer, FrameKind::JsonRpc, &payload)
}

/// Writes a binary attachment frame prefixed with `(msg_id, attachment_id)`.
pub fn write_binary_attachment(
    writer: &mut impl Write,
    msg_id: u64,
    attachment_id: u32,
    bytes: &[u8],
) -> Result<(), FrameError> {
    let total = BINARY_ATTACHMENT_HEADER_BYTES
        .checked_add(bytes.len())
        .ok_or(FrameError::FrameTooLarge {
            len: usize::MAX,
            max: MAX_FRAME_BYTES,
        })?;
    if total > MAX_FRAME_BYTES {
        return Err(FrameError::FrameTooLarge {
            len: total,
            max: MAX_FRAME_BYTES,
        });
    }
    let mut header = [0u8; 5 + BINARY_ATTACHMENT_HEADER_BYTES];
    header[0..4].copy_from_slice(&(total as u32).to_be_bytes());
    header[4] = FrameKind::BinaryAttachment as u8;
    header[5..13].copy_from_slice(&msg_id.to_be_bytes());
    header[13..17].copy_from_slice(&attachment_id.to_be_bytes());
    writer.write_all(&header)?;
    writer.write_all(bytes)?;
    writer.flush()?;
    Ok(())
}

// ---------------------------------------------------------------------------
// JSON-RPC 2.0 envelopes
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(untagged)]
pub enum RpcId {
    Number(u64),
    String(String),
}

impl RpcId {
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::Number(n) => Some(*n),
            Self::String(s) => s.parse().ok(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RpcError {
    pub code: i64,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data: Option<serde_json::Value>,
}

impl RpcError {
    pub const PARSE_ERROR: i64 = -32700;
    pub const INVALID_REQUEST: i64 = -32600;
    pub const METHOD_NOT_FOUND: i64 = -32601;
    pub const INVALID_PARAMS: i64 = -32602;
    pub const INTERNAL_ERROR: i64 = -32603;
    pub const CANCELLED: i64 = -32800;
    /// Caller lacks the manifest permission or runtime approval required for the RPC.
    pub const PERMISSION_DENIED: i64 = -32001;
    /// The reply would exceed [`MAX_FRAME_BYTES`]; a smaller request may fit.
    pub const FRAME_TOO_LARGE: i64 = -32002;
    /// Request carried a `coord_revision` or `frame_id` that no longer matches the active session frame.
    pub const STALE_COORD_REVISION: i64 = -32010;
    /// Active layout does not implement `layout.unproject`.
    pub const UNPROJECT_UNSUPPORTED: i64 = -32011;
    /// Dynamic local source path failed security or canonicalization validation.
    pub const INVALID_SOURCE_PATH: i64 = -32013;
    /// Dynamic local source requires explicit user approval before activation.
    pub const APPROVAL_REQUIRED: i64 = -32014;
    /// Layout plugin does not hold the requested `frame_id` in its local cache.
    pub const FRAME_NOT_CACHED: i64 = -32015;

    pub fn new(code: i64, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            data: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RpcRequest {
    pub jsonrpc: String,
    pub id: RpcId,
    pub method: String,
    #[serde(default, skip_serializing_if = "serde_json::Value::is_null")]
    pub params: serde_json::Value,
}

impl RpcRequest {
    pub fn new(id: u64, method: impl Into<String>, params: serde_json::Value) -> Self {
        Self {
            jsonrpc: "2.0".to_owned(),
            id: RpcId::Number(id),
            method: method.into(),
            params,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RpcNotification {
    pub jsonrpc: String,
    pub method: String,
    #[serde(default, skip_serializing_if = "serde_json::Value::is_null")]
    pub params: serde_json::Value,
}

impl RpcNotification {
    pub fn new(method: impl Into<String>, params: serde_json::Value) -> Self {
        Self {
            jsonrpc: "2.0".to_owned(),
            method: method.into(),
            params,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RpcResponse {
    pub jsonrpc: String,
    pub id: RpcId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<RpcError>,
}

impl RpcResponse {
    pub fn ok(id: RpcId, result: serde_json::Value) -> Self {
        Self {
            jsonrpc: "2.0".to_owned(),
            id,
            result: Some(result),
            error: None,
        }
    }

    pub fn err(id: RpcId, error: RpcError) -> Self {
        Self {
            jsonrpc: "2.0".to_owned(),
            id,
            result: None,
            error: Some(error),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(untagged)]
pub enum RpcMessage {
    Request(RpcRequest),
    Response(RpcResponse),
    Notification(RpcNotification),
}

impl<'de> Deserialize<'de> for RpcMessage {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = serde_json::Value::deserialize(deserializer)?;
        let Some(object) = value.as_object() else {
            return Err(serde::de::Error::custom(
                "JSON-RPC message must be a JSON object",
            ));
        };
        if object.contains_key("method") {
            if object.get("id").is_some_and(|id| !id.is_null()) {
                return serde_json::from_value(value)
                    .map(Self::Request)
                    .map_err(serde::de::Error::custom);
            }
            return serde_json::from_value(value)
                .map(Self::Notification)
                .map_err(serde::de::Error::custom);
        }
        if object.contains_key("id")
            && (object.contains_key("result") || object.contains_key("error"))
        {
            return serde_json::from_value(value)
                .map(Self::Response)
                .map_err(serde::de::Error::custom);
        }
        Err(serde::de::Error::custom(
            "JSON-RPC message must contain `method` or an `id` with `result`/`error`",
        ))
    }
}

/// Parameters for `$/cancelRequest`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CancelParams {
    pub request_id: RpcId,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    /// Gives one byte per read, each only after a signal interrupted one.
    struct Interrupted<'a>(&'a [u8], bool);

    impl Read for Interrupted<'_> {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            self.1 = !self.1;
            if self.1 {
                return Err(io::ErrorKind::Interrupted.into());
            }
            let count = buf.len().min(1);
            self.0.read(&mut buf[..count])
        }
    }

    #[test]
    fn a_signal_does_not_end_a_connection() {
        let mut sent = Vec::new();
        // The unknown kind makes the reader skip the first frame.
        sent.extend([0, 0, 0, 2, 0xff, 1, 2]);
        write_frame(&mut sent, FrameKind::JsonRpc, b"{}").unwrap();
        let mut reader = Interrupted(&sent, false);
        assert!(matches!(
            read_frame(&mut reader, None),
            Err(FrameError::UnknownKind(0xff))
        ));
        let frame = read_frame(&mut reader, None).unwrap().unwrap();
        assert_eq!(frame.payload, b"{}");
        assert!(read_frame(&mut reader, None).unwrap().is_none());
    }

    #[test]
    fn round_trips_interleaved_json_rpc_and_binary_attachments() {
        let mut wire = Vec::new();
        let req = RpcMessage::Request(RpcRequest::new(
            42,
            "layout.project",
            serde_json::json!({"limit": 100}),
        ));
        let hb = RpcMessage::Notification(RpcNotification::new(
            "plugin.heartbeat",
            serde_json::json!({}),
        ));
        write_json_rpc(&mut wire, &req).unwrap();
        write_json_rpc(&mut wire, &hb).unwrap();
        write_binary_attachment(&mut wire, 42, 7, &[1, 2, 3, 4, 5]).unwrap();

        let budget = MemoryBudget::new(1024);
        let mut cursor = Cursor::new(wire);

        let f1 = read_frame(&mut cursor, Some(&budget)).unwrap().unwrap();
        assert_eq!(f1.kind, FrameKind::JsonRpc);
        assert_eq!(f1.decode_json_rpc().unwrap(), req);

        let f2 = read_frame(&mut cursor, Some(&budget)).unwrap().unwrap();
        assert_eq!(f2.kind, FrameKind::JsonRpc);
        assert_eq!(f2.decode_json_rpc().unwrap(), hb);

        let f3 = read_frame(&mut cursor, Some(&budget)).unwrap().unwrap();
        assert_eq!(f3.kind, FrameKind::BinaryAttachment);
        let (hdr, bytes) = f3.decode_attachment().unwrap();
        assert_eq!(
            hdr,
            BinaryAttachmentHeader {
                msg_id: 42,
                attachment_id: 7
            }
        );
        assert_eq!(bytes, &[1, 2, 3, 4, 5]);
        assert!(budget.used() > 0);
        drop((f1, f2, f3));
        assert_eq!(budget.used(), 0);
    }

    #[test]
    fn over_budget_frame_is_drained_and_stream_stays_synchronized() {
        let mut wire = Vec::new();
        write_frame(&mut wire, FrameKind::BinaryAttachment, &[0xAB; 128]).unwrap();
        let ok_msg = RpcMessage::Notification(RpcNotification::new(
            "plugin.heartbeat",
            serde_json::json!({"ok": true}),
        ));
        write_json_rpc(&mut wire, &ok_msg).unwrap();

        let budget = MemoryBudget::new(96);
        let mut cursor = Cursor::new(wire);
        let err = read_frame(&mut cursor, Some(&budget)).unwrap_err();
        assert!(matches!(err, FrameError::BudgetExceeded { len: 128, .. }));
        assert_eq!(budget.used(), 0);

        let next = read_frame(&mut cursor, Some(&budget)).unwrap().unwrap();
        assert_eq!(next.decode_json_rpc().unwrap(), ok_msg);
    }
}
