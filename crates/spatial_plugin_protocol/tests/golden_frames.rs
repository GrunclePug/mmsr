//! Cross-SDK golden wire fixture parity test.
//!
//! Decodes every frame in `viewer/sdk/conformance/fixtures/golden_frames.json`
//! through Rust framing and deserializes all Wave 1 additive frames into the
//! typed `spatial_plugin_protocol` structs.

use std::collections::HashMap;
use std::io::Cursor;
use std::path::PathBuf;

use serde::Deserialize;
use serde_json::Value;
use spatial_plugin_protocol::{
    read_frame, ChannelEventParams, ChannelPublishParams, ChannelPublishResult, FrameKind,
    LayoutUnprojectParams, LayoutUnprojectResult, ResourceAcquireParams, ResourceAcquireResult,
    ResourcePauseParams, ResourceReclaimParams, ResourceReclaimResult, RpcMessage,
    ViewportEventParams,
};

#[derive(Deserialize)]
struct GoldenFile {
    protocol_version: u32,
    frames: Vec<GoldenEntry>,
}

#[derive(Deserialize)]
struct GoldenEntry {
    name: String,
    kind: u8,
    #[serde(default)]
    message: Option<Value>,
    #[serde(default)]
    msg_id: Option<u64>,
    #[serde(default)]
    attachment_id: Option<u32>,
    #[serde(default)]
    payload_hex: Option<String>,
    wire_hex: String,
}

fn decode_hex(raw: &str) -> Vec<u8> {
    assert_eq!(raw.len() % 2, 0, "odd hex length");
    (0..raw.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&raw[i..i + 2], 16).expect("valid hex"))
        .collect()
}

#[test]
fn rust_protocol_decodes_all_golden_frames_and_additive_wire_types() {
    let fixture_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../sdk/conformance/fixtures/golden_frames.json");
    let text = std::fs::read_to_string(&fixture_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", fixture_path.display()));
    let golden: GoldenFile = serde_json::from_str(&text).expect("valid golden_frames.json");
    assert_eq!(golden.protocol_version, 1);
    assert!(
        golden.frames.len() >= 24,
        "expected >= 24 golden frames, got {}",
        golden.frames.len()
    );

    let mut by_name: HashMap<String, Value> = HashMap::new();
    for entry in &golden.frames {
        let wire = decode_hex(&entry.wire_hex);
        let frame = read_frame(&mut Cursor::new(&wire), None)
            .unwrap_or_else(|e| panic!("{}: read_frame failed: {e}", entry.name))
            .unwrap_or_else(|| panic!("{}: unexpected EOF", entry.name));
        assert_eq!(
            frame.kind as u8, entry.kind,
            "{}: kind mismatch",
            entry.name
        );

        match frame.kind {
            FrameKind::JsonRpc => {
                let msg = frame
                    .decode_json_rpc()
                    .unwrap_or_else(|e| panic!("{}: decode_json_rpc failed: {e}", entry.name));
                let encoded = serde_json::to_value(&msg).expect("re-serialize RpcMessage");
                let want = entry.message.clone().expect("JSON fixture has message");
                assert_eq!(encoded, want, "{}: JSON envelope mismatch", entry.name);
                match msg {
                    RpcMessage::Request(_)
                    | RpcMessage::Response(_)
                    | RpcMessage::Notification(_) => {}
                }
                by_name.insert(entry.name.clone(), want);
            }
            FrameKind::BinaryAttachment => {
                let (hdr, payload) = frame
                    .decode_attachment()
                    .unwrap_or_else(|e| panic!("{}: decode_attachment failed: {e}", entry.name));
                assert_eq!(Some(hdr.msg_id), entry.msg_id, "{}: msg_id", entry.name);
                assert_eq!(
                    Some(hdr.attachment_id),
                    entry.attachment_id,
                    "{}: attachment_id",
                    entry.name
                );
                let want_payload = decode_hex(entry.payload_hex.as_deref().unwrap_or_default());
                assert_eq!(payload, want_payload.as_slice(), "{}: payload", entry.name);
            }
        }
    }

    let field = |name: &str, key: &str| -> Value {
        by_name
            .get(name)
            .unwrap_or_else(|| panic!("missing golden frame {name}"))
            .get(key)
            .cloned()
            .unwrap_or_else(|| panic!("missing key {key} in {name}"))
    };

    let _: ResourceAcquireParams =
        serde_json::from_value(field("host_resource_acquire_request", "params")).unwrap();
    let _: ResourceAcquireResult =
        serde_json::from_value(field("host_resource_acquire_response", "result")).unwrap();
    let _: ResourcePauseParams =
        serde_json::from_value(field("plugin_resource_pause_request", "params")).unwrap();
    let _: ResourceReclaimParams =
        serde_json::from_value(field("plugin_resource_reclaim_request", "params")).unwrap();
    let _: ResourceReclaimResult =
        serde_json::from_value(field("plugin_resource_reclaim_response", "result")).unwrap();
    let _: LayoutUnprojectParams =
        serde_json::from_value(field("layout_unproject_request", "params")).unwrap();
    let _: LayoutUnprojectResult =
        serde_json::from_value(field("layout_unproject_response", "result")).unwrap();
    let _: ViewportEventParams =
        serde_json::from_value(field("reactive_viewport_event_request", "params")).unwrap();
    let _: ChannelPublishParams =
        serde_json::from_value(field("host_channel_publish_request", "params")).unwrap();
    let _: ChannelPublishResult =
        serde_json::from_value(field("host_channel_publish_response", "result")).unwrap();
    let _: ChannelEventParams =
        serde_json::from_value(field("plugin_channel_event_notification", "params")).unwrap();
}
