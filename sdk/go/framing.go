package spatialplugin

import (
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"strconv"
	"sync/atomic"
)

const (
	// MaxFrameBytes is the maximum payload length for a single frame (64 MiB).
	MaxFrameBytes = 64 * 1024 * 1024
	// DefaultPluginMemoryBudget is the default per-plugin frame reservation budget (512 MiB).
	DefaultPluginMemoryBudget = 512 * 1024 * 1024
	// BinaryAttachmentHeaderBytes is the 12-byte big-endian (msg_id, attachment_id) prefix.
	BinaryAttachmentHeaderBytes = 12
	// FrameHeaderBytes is the 5-byte (u32 len | u8 kind) frame header.
	FrameHeaderBytes = 5
)

// FrameKind identifies the payload type of a length-prefixed wire frame.
type FrameKind uint8

const (
	FrameKindJSONRPC          FrameKind = 0
	FrameKindBinaryAttachment FrameKind = 1
)

// ParseFrameKind converts a raw wire kind byte into a FrameKind.
func ParseFrameKind(b byte) (FrameKind, error) {
	switch b {
	case 0:
		return FrameKindJSONRPC, nil
	case 1:
		return FrameKindBinaryAttachment, nil
	default:
		return 0, &UnknownKindError{Kind: b}
	}
}

// ErrUnexpectedEOF indicates the stream ended mid-frame.
var ErrUnexpectedEOF = errors.New("unexpected EOF while reading frame")

// UnknownKindError indicates an unrecognized frame discriminator byte.
type UnknownKindError struct {
	Kind byte
}

func (e *UnknownKindError) Error() string {
	return fmt.Sprintf("unknown frame kind %d", e.Kind)
}

// FrameTooLargeError indicates a frame exceeded MaxFrameBytes.
type FrameTooLargeError struct {
	Len uint64
	Max uint64
}

func (e *FrameTooLargeError) Error() string {
	return fmt.Sprintf("frame length %d exceeds maximum %d bytes", e.Len, e.Max)
}

// BudgetExceededError indicates a frame exceeded the remaining MemoryBudget.
type BudgetExceededError struct {
	Len       uint64
	Available uint64
}

func (e *BudgetExceededError) Error() string {
	return fmt.Sprintf("frame length %d exceeds plugin memory budget (%d bytes available)", e.Len, e.Available)
}

// MalformedAttachmentError indicates a binary attachment payload was shorter than 12 bytes.
type MalformedAttachmentError struct {
	Len int
}

func (e *MalformedAttachmentError) Error() string {
	return fmt.Sprintf("binary attachment frame too short (%d bytes, need at least %d)", e.Len, BinaryAttachmentHeaderBytes)
}

// MemoryBudget tracks in-flight frame payload bytes reserved before allocation.
type MemoryBudget struct {
	limit uint64
	used  atomic.Uint64
}

// NewMemoryBudget constructs a byte budget with the given limit.
func NewMemoryBudget(limit uint64) *MemoryBudget {
	return &MemoryBudget{limit: limit}
}

// DefaultMemoryBudget constructs a budget with DefaultPluginMemoryBudget.
func DefaultMemoryBudget() *MemoryBudget {
	return NewMemoryBudget(DefaultPluginMemoryBudget)
}

// Limit returns the configured byte limit.
func (b *MemoryBudget) Limit() uint64 {
	return b.limit
}

// Used returns the currently reserved byte count.
func (b *MemoryBudget) Used() uint64 {
	return b.used.Load()
}

// TryReserve atomically reserves n bytes before allocating a frame payload.
func (b *MemoryBudget) TryReserve(n uint64) (*MemoryReservation, error) {
	for {
		current := b.used.Load()
		if n > b.limit || current > b.limit-n {
			var avail uint64
			if b.limit > current {
				avail = b.limit - current
			}
			return nil, &BudgetExceededError{Len: n, Available: avail}
		}
		if b.used.CompareAndSwap(current, current+n) {
			return &MemoryReservation{budget: b, bytes: n}, nil
		}
	}
}

// MemoryReservation represents an active byte reservation on a MemoryBudget.
type MemoryReservation struct {
	budget   *MemoryBudget
	bytes    uint64
	released atomic.Bool
}

// Bytes returns the reserved byte count.
func (r *MemoryReservation) Bytes() uint64 {
	if r == nil {
		return 0
	}
	return r.bytes
}

// Release returns reserved bytes to the budget (safe to call multiple times).
func (r *MemoryReservation) Release() {
	if r == nil || r.budget == nil {
		return
	}
	if r.released.CompareAndSwap(false, true) {
		r.budget.used.Add(^uint64(r.bytes - 1))
	}
}

// BinaryAttachmentHeader prefixes every FrameKindBinaryAttachment payload.
type BinaryAttachmentHeader struct {
	MsgID        uint64
	AttachmentID uint32
}

// Frame holds one decoded wire frame and its optional memory reservation.
type Frame struct {
	Kind        FrameKind
	Payload     []byte
	Reservation *MemoryReservation
}

// Release releases the frame's memory reservation back to its budget.
func (f *Frame) Release() {
	if f != nil && f.Reservation != nil {
		f.Reservation.Release()
		f.Reservation = nil
	}
}

// DecodeJSONRPC decodes a FrameKindJSONRPC payload into an RPCMessage.
func (f *Frame) DecodeJSONRPC() (*RPCMessage, error) {
	var msg RPCMessage
	if err := json.Unmarshal(f.Payload, &msg); err != nil {
		return nil, fmt.Errorf("JSON-RPC decode error: %w", err)
	}
	return &msg, nil
}

// DecodeAttachment splits a FrameKindBinaryAttachment payload into header and raw bytes.
func (f *Frame) DecodeAttachment() (BinaryAttachmentHeader, []byte, error) {
	if len(f.Payload) < BinaryAttachmentHeaderBytes {
		return BinaryAttachmentHeader{}, nil, &MalformedAttachmentError{Len: len(f.Payload)}
	}
	hdr := BinaryAttachmentHeader{
		MsgID:        binary.BigEndian.Uint64(f.Payload[0:8]),
		AttachmentID: binary.BigEndian.Uint32(f.Payload[8:12]),
	}
	return hdr, f.Payload[BinaryAttachmentHeaderBytes:], nil
}

func drainExact(r io.Reader, remaining uint64) error {
	var discard [8192]byte
	for remaining > 0 {
		chunk := uint64(len(discard))
		if remaining < chunk {
			chunk = remaining
		}
		n, err := r.Read(discard[:chunk])
		if n > 0 {
			remaining -= uint64(n)
		}
		if err != nil {
			if errors.Is(err, io.EOF) {
				if remaining == 0 {
					return nil
				}
				return ErrUnexpectedEOF
			}
			return err
		}
		if n == 0 {
			return ErrUnexpectedEOF
		}
	}
	return nil
}

// ReadFrame reads one length-prefixed frame from r while enforcing MaxFrameBytes
// and an optional pre-allocation MemoryBudget. Oversized, unknown-kind, and
// over-budget frames are drained so stream framing remains synchronized.
// Returns (nil, io.EOF) on a clean EOF at a frame boundary.
func ReadFrame(r io.Reader, budget *MemoryBudget) (*Frame, error) {
	var header [FrameHeaderBytes]byte
	readTotal := 0
	for readTotal < len(header) {
		n, err := r.Read(header[readTotal:])
		readTotal += n
		if err != nil {
			if errors.Is(err, io.EOF) {
				if readTotal == 0 {
					return nil, io.EOF
				}
				return nil, ErrUnexpectedEOF
			}
			return nil, err
		}
		if n == 0 {
			if readTotal == 0 {
				return nil, io.EOF
			}
			return nil, ErrUnexpectedEOF
		}
	}

	length := uint64(binary.BigEndian.Uint32(header[0:4]))
	kindByte := header[4]

	if length > MaxFrameBytes {
		if drainErr := drainExact(r, length); drainErr != nil {
			return nil, drainErr
		}
		return nil, &FrameTooLargeError{Len: length, Max: MaxFrameBytes}
	}

	kind, err := ParseFrameKind(kindByte)
	if err != nil {
		if drainErr := drainExact(r, length); drainErr != nil {
			return nil, drainErr
		}
		return nil, err
	}

	var res *MemoryReservation
	if budget != nil {
		res, err = budget.TryReserve(length)
		if err != nil {
			if drainErr := drainExact(r, length); drainErr != nil {
				return nil, drainErr
			}
			return nil, err
		}
	}

	payload := make([]byte, length)
	if _, err := io.ReadFull(r, payload); err != nil {
		res.Release()
		if errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF) {
			return nil, ErrUnexpectedEOF
		}
		return nil, err
	}

	return &Frame{
		Kind:        kind,
		Payload:     payload,
		Reservation: res,
	}, nil
}

func writeAll(w io.Writer, buf []byte) error {
	for len(buf) > 0 {
		n, err := w.Write(buf)
		if err != nil {
			return err
		}
		if n == 0 {
			return io.ErrShortWrite
		}
		buf = buf[n:]
	}
	return nil
}

// WriteFrame writes a single framed payload to w.
func WriteFrame(w io.Writer, kind FrameKind, payload []byte) error {
	if uint64(len(payload)) > MaxFrameBytes {
		return &FrameTooLargeError{Len: uint64(len(payload)), Max: MaxFrameBytes}
	}
	var header [FrameHeaderBytes]byte
	binary.BigEndian.PutUint32(header[0:4], uint32(len(payload)))
	header[4] = byte(kind)
	if err := writeAll(w, header[:]); err != nil {
		return err
	}
	if len(payload) > 0 {
		if err := writeAll(w, payload); err != nil {
			return err
		}
	}
	return nil
}

// WriteJSONRPC marshals msg as UTF-8 JSON and writes a FrameKindJSONRPC frame.
func WriteJSONRPC(w io.Writer, msg any) error {
	payload, err := json.Marshal(msg)
	if err != nil {
		return err
	}
	return WriteFrame(w, FrameKindJSONRPC, payload)
}

// WriteBinaryAttachment writes a FrameKindBinaryAttachment frame prefixed with (msgID, attachmentID).
func WriteBinaryAttachment(w io.Writer, msgID uint64, attachmentID uint32, data []byte) error {
	total := uint64(BinaryAttachmentHeaderBytes) + uint64(len(data))
	if total > MaxFrameBytes {
		return &FrameTooLargeError{Len: total, Max: MaxFrameBytes}
	}
	var header [FrameHeaderBytes + BinaryAttachmentHeaderBytes]byte
	binary.BigEndian.PutUint32(header[0:4], uint32(total))
	header[4] = byte(FrameKindBinaryAttachment)
	binary.BigEndian.PutUint64(header[5:13], msgID)
	binary.BigEndian.PutUint32(header[13:17], attachmentID)
	if err := writeAll(w, header[:]); err != nil {
		return err
	}
	if len(data) > 0 {
		if err := writeAll(w, data); err != nil {
			return err
		}
	}
	return nil
}

// ---------------------------------------------------------------------------
// JSON-RPC 2.0 envelopes
// ---------------------------------------------------------------------------

// RPCID represents a JSON-RPC 2.0 numeric or string identifier.
type RPCID struct {
	Num   uint64
	Str   string
	IsStr bool
}

// NumberID constructs a numeric RPCID.
func NumberID(n uint64) RPCID {
	return RPCID{Num: n}
}

// StringID constructs a string RPCID.
func StringID(s string) RPCID {
	return RPCID{Str: s, IsStr: true}
}

// AsUint64 returns the numeric value of the RPCID, parsing numeric strings if needed.
func (id RPCID) AsUint64() (uint64, bool) {
	if !id.IsStr {
		return id.Num, true
	}
	v, err := strconv.ParseUint(id.Str, 10, 64)
	if err != nil {
		return 0, false
	}
	return v, true
}

// Key returns a collision-free map key for this RPCID.
func (id RPCID) Key() string {
	if id.IsStr {
		return "s:" + id.Str
	}
	return "n:" + strconv.FormatUint(id.Num, 10)
}

// MarshalJSON encodes RPCID as a bare JSON number or string.
func (id RPCID) MarshalJSON() ([]byte, error) {
	if id.IsStr {
		return json.Marshal(id.Str)
	}
	return strconv.AppendUint(nil, id.Num, 10), nil
}

// UnmarshalJSON decodes a bare JSON unsigned integer or string into RPCID.
func (id *RPCID) UnmarshalJSON(data []byte) error {
	if len(data) == 0 {
		return errors.New("empty JSON-RPC id")
	}
	if data[0] == '"' {
		var s string
		if err := json.Unmarshal(data, &s); err != nil {
			return err
		}
		id.Str = s
		id.Num = 0
		id.IsStr = true
		return nil
	}
	var n uint64
	if err := json.Unmarshal(data, &n); err != nil {
		return fmt.Errorf("invalid JSON-RPC id %s: %w", string(data), err)
	}
	id.Num = n
	id.Str = ""
	id.IsStr = false
	return nil
}

const (
	CodeParseError           int64 = -32700
	CodeInvalidRequest       int64 = -32600
	CodeMethodNotFound       int64 = -32601
	CodeInvalidParams        int64 = -32602
	CodeInternalError        int64 = -32603
	CodeCancelled            int64 = -32800
	CodeAccessDenied         int64 = -32001
	CodePermissionDenied     int64 = -32001
	CodeFrameTooLarge        int64 = -32002
	CodeStaleCoordRevision   int64 = -32010
	CodeUnprojectUnsupported int64 = -32011
	CodeInvalidSourcePath    int64 = -32013
	CodeApprovalRequired     int64 = -32014
	CodeFrameNotCached       int64 = -32015
)

// RPCError represents a JSON-RPC 2.0 error object.
type RPCError struct {
	Code    int64           `json:"code"`
	Message string          `json:"message"`
	Data    json.RawMessage `json:"data,omitempty"`
}

func (e *RPCError) Error() string {
	return fmt.Sprintf("RPC error %d: %s", e.Code, e.Message)
}

// NewRPCError constructs a new RPCError.
func NewRPCError(code int64, message string) *RPCError {
	return &RPCError{Code: code, Message: message}
}

// IsAccessDenied reports whether err is a JSON-RPC -32001 access/permission denied error.
func IsAccessDenied(err error) bool {
	var rpcErr *RPCError
	return errors.As(err, &rpcErr) && rpcErr.Code == CodeAccessDenied
}

// IsPermissionDenied reports whether err is a JSON-RPC -32001 permission denied error.
func IsPermissionDenied(err error) bool {
	return IsAccessDenied(err)
}

// RPCRequest is a JSON-RPC 2.0 request envelope.
type RPCRequest struct {
	JSONRPC string          `json:"jsonrpc"`
	ID      RPCID           `json:"id"`
	Method  string          `json:"method"`
	Params  json.RawMessage `json:"params,omitempty"`
}

// NewRPCRequest constructs a JSON-RPC 2.0 request with a numeric id.
func NewRPCRequest(id uint64, method string, params any) (*RPCRequest, error) {
	var raw json.RawMessage
	if params != nil {
		b, err := json.Marshal(params)
		if err != nil {
			return nil, err
		}
		raw = b
	}
	return &RPCRequest{
		JSONRPC: "2.0",
		ID:      NumberID(id),
		Method:  method,
		Params:  raw,
	}, nil
}

// RPCNotification is a JSON-RPC 2.0 notification envelope (no id).
type RPCNotification struct {
	JSONRPC string          `json:"jsonrpc"`
	Method  string          `json:"method"`
	Params  json.RawMessage `json:"params,omitempty"`
}

// NewRPCNotification constructs a JSON-RPC 2.0 notification.
func NewRPCNotification(method string, params any) (*RPCNotification, error) {
	var raw json.RawMessage
	if params != nil {
		b, err := json.Marshal(params)
		if err != nil {
			return nil, err
		}
		raw = b
	}
	return &RPCNotification{
		JSONRPC: "2.0",
		Method:  method,
		Params:  raw,
	}, nil
}

// RPCResponse is a JSON-RPC 2.0 response envelope.
type RPCResponse struct {
	JSONRPC string          `json:"jsonrpc"`
	ID      RPCID           `json:"id"`
	Result  json.RawMessage `json:"result,omitempty"`
	Error   *RPCError       `json:"error,omitempty"`
}

// NewRPCResponseOK builds a success response, defaulting nil result to `{}`.
func NewRPCResponseOK(id RPCID, result any) (*RPCResponse, error) {
	var raw json.RawMessage
	if result == nil {
		raw = json.RawMessage("{}")
	} else if existing, ok := result.(json.RawMessage); ok {
		raw = existing
	} else {
		b, err := json.Marshal(result)
		if err != nil {
			return nil, err
		}
		raw = b
	}
	return &RPCResponse{
		JSONRPC: "2.0",
		ID:      id,
		Result:  raw,
	}, nil
}

// NewRPCResponseErr builds an error response.
func NewRPCResponseErr(id RPCID, rpcErr *RPCError) *RPCResponse {
	return &RPCResponse{
		JSONRPC: "2.0",
		ID:      id,
		Error:   rpcErr,
	}
}

// RPCMessage holds exactly one decoded JSON-RPC Request, Response, or Notification.
type RPCMessage struct {
	Request      *RPCRequest
	Response     *RPCResponse
	Notification *RPCNotification
}

// UnmarshalJSON parses a JSON-RPC 2.0 object matching spatial_plugin_protocol::framing.
func (m *RPCMessage) UnmarshalJSON(data []byte) error {
	var probe map[string]json.RawMessage
	if err := json.Unmarshal(data, &probe); err != nil {
		return err
	}
	if _, hasMethod := probe["method"]; hasMethod {
		rawID, hasID := probe["id"]
		if hasID && string(rawID) != "null" && len(rawID) > 0 {
			var req RPCRequest
			if err := json.Unmarshal(data, &req); err != nil {
				return err
			}
			m.Request = &req
			return nil
		}
		var note RPCNotification
		if err := json.Unmarshal(data, &note); err != nil {
			return err
		}
		m.Notification = &note
		return nil
	}
	_, hasID := probe["id"]
	_, hasResult := probe["result"]
	_, hasError := probe["error"]
	if hasID && (hasResult || hasError) {
		var resp RPCResponse
		if err := json.Unmarshal(data, &resp); err != nil {
			return err
		}
		m.Response = &resp
		return nil
	}
	return errors.New("JSON-RPC message must contain `method` or an `id` with `result`/`error`")
}

// CancelParams carries the target request_id for `$/cancelRequest`.
type CancelParams struct {
	RequestID RPCID `json:"request_id"`
}

// UnmarshalJSON accepts canonical `request_id` and falls back to `id` if absent.
func (c *CancelParams) UnmarshalJSON(data []byte) error {
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(data, &raw); err != nil {
		return err
	}
	if v, ok := raw["request_id"]; ok {
		return json.Unmarshal(v, &c.RequestID)
	}
	if v, ok := raw["id"]; ok {
		return json.Unmarshal(v, &c.RequestID)
	}
	return errors.New("cancel params missing `request_id`")
}
