"""Tests for resource leases, preemption, unprojection, reactive, and lifecycle fixes."""

from __future__ import annotations

import socket
import threading
import time
from typing import Any

import pytest

from spatial_plugin import (
    APPROVAL_REQUIRED,
    CANCELLED,
    FRAME_NOT_CACHED,
    FRAME_TOO_LARGE,
    INVALID_SOURCE_PATH,
    PERMISSION_DENIED,
    STALE_COORD_REVISION,
    UNPROJECT_UNSUPPORTED,
    ActionExecuteParams,
    ActiveLeaseSummary,
    CancelledError,
    CancelToken,
    ChannelEventParams,
    ChannelPublishParams,
    ChannelPublishResult,
    ConfigPanelParams,
    EnrichBatch,
    EnrichBatchParams,
    EnrichBatchResult,
    EnsureLocalSourceParams,
    EnsureLocalSourceResult,
    FacetColumn,
    FrameKind,
    HostUnprojectParams,
    LayoutUnprojectParams,
    LayoutUnprojectResult,
    Methods,
    Plugin,
    PluginActivityNotice,
    PluginHelloParams,
    PointGroup,
    ReactiveControlsParams,
    ReactivePanelState,
    ReactivePanelUpdateParams,
    ReactivePointUpsert,
    ReactiveSessionCloseParams,
    ReactiveSessionOpenParams,
    ReactiveTaskControlParams,
    ReactiveViewportEventAck,
    ReactiveViewportEventParams,
    ResourceAcquireParams,
    ResourceAcquireResult,
    ResourceAcquisitionError,
    ResourceBudgetSnapshot,
    ResourceDemand,
    ResourcePauseParams,
    ResourcePauseResult,
    ResourceQueryParams,
    ResourceQueryResult,
    ResourceReclaimParams,
    ResourceReclaimResult,
    ResourceReleaseParams,
    ResourceReleaseResult,
    ResourceRenewParams,
    ResourceRenewResult,
    ResourceResumeParams,
    ResourceUpdateParams,
    RetainedCacheSummary,
    RpcError,
    RpcNotification,
    RpcRequest,
    RpcResponse,
    SessionPointsRemoveParams,
    SessionPointsRemoveResult,
    SessionPointsUpsertParams,
    SessionPointsUpsertResult,
    SocketTransport,
    SourceItemsBatchParams,
    StatLine,
    TaskProgressDetail,
    UnprojectAxisPole,
    UnprojectDimensionAxis,
    UnprojectDimensionsResult,
    UnprojectEmbeddingResult,
    UnprojectHint,
    UnprojectNeighbor,
    UpsertedPointReceipt,
    read_frame,
    write_json_rpc,
)


def _start_plugin_pair(plugin: Plugin) -> tuple[socket.socket, threading.Thread]:
    host_sock, plugin_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    host_sock.settimeout(5.0)
    thread = threading.Thread(
        target=plugin.run_transport,
        args=(SocketTransport(plugin_sock),),
        daemon=True,
    )
    thread.start()
    return host_sock, thread


def _read_rpc(sock: socket.socket) -> Any:
    frame = read_frame(sock)
    assert frame is not None
    assert frame.kind == FrameKind.JSON_RPC
    return frame.decode_json_rpc()


def test_error_code_constants_match_protocol_spec() -> None:
    assert PERMISSION_DENIED == -32001 == RpcError.PERMISSION_DENIED == RpcError.ACCESS_DENIED
    assert FRAME_TOO_LARGE == -32002 == RpcError.FRAME_TOO_LARGE
    assert STALE_COORD_REVISION == -32010 == RpcError.STALE_COORD_REVISION
    assert UNPROJECT_UNSUPPORTED == -32011 == RpcError.UNPROJECT_UNSUPPORTED
    assert INVALID_SOURCE_PATH == -32013 == RpcError.INVALID_SOURCE_PATH
    assert APPROVAL_REQUIRED == -32014 == RpcError.APPROVAL_REQUIRED
    assert FRAME_NOT_CACHED == -32015 == RpcError.FRAME_NOT_CACHED
    assert CANCELLED == -32800 == RpcError.CANCELLED


def test_2ccb0c3_parity_wire_schemas() -> None:
    hello = PluginHelloParams(
        protocol_version=1,
        host_version="0.2.0",
        plugin_id="path:/plugins/demo",
        alias="demo",
        data_dir="/tmp/data",
        host_capabilities=["resource_scheduler_v1", "reactive_sessions_v1"],
    )
    assert PluginHelloParams.from_dict(hello.to_dict()) == hello

    hello_min = PluginHelloParams(
        protocol_version=1,
        host_version="0.2.0",
        plugin_id="path:/plugins/demo",
        alias="demo",
        data_dir="/tmp/data",
    )
    assert "host_capabilities" not in hello_min.to_dict()

    demand = ResourceDemand(
        vram_mib=8192,
        already_resident_vram_mib=4096,
        ram_mib=2048,
        cpu_slots=2,
        gpu_exclusive=False,
        gpu_index=0,
        device="local_gpu",
    )
    detail = TaskProgressDetail(
        label="Images",
        done_bytes=1024,
        total_bytes=4096,
        bytes_per_sec=512,
        done_count=10,
        total_count=40,
    )
    notice = PluginActivityNotice(
        busy_local_gpu=True,
        yield_request=3,
        local_gpu_shared=True,
        evict_to_mib=512,
        active_jobs=2,
        message="Running job",
        progress=(10, 40),
        eta_seconds=12,
        details=[detail],
        resource_demand=demand,
    )
    notice_wire = notice.to_dict()
    assert notice_wire["progress"] == [10, 40]
    assert notice_wire["yield_request"] == 3
    assert notice_wire["eta_seconds"] == 12
    assert notice_wire["resource_demand"]["already_resident_vram_mib"] == 4096
    assert PluginActivityNotice.from_dict(notice_wire) == notice

    assert EnrichBatchParams is EnrichBatch
    batch = EnrichBatch.from_dict(
        {
            "enricher_id": "demo",
            "request_id": 9,
            "session": 42,
            "items": [],
            "control_values": {},
            "lend_gpu": True,
            "lend_gpu_epoch": 5,
        }
    )
    assert batch.session == 42
    assert batch.lend_gpu is True
    assert batch.lend_gpu_epoch == 5

    enrich_res = EnrichBatchResult(results=[], resource_hint=demand)
    assert EnrichBatchResult.from_dict(enrich_res.to_dict()).resource_hint == demand

    src_batch = SourceItemsBatchParams(
        ingest_id=1,
        seq=2,
        warnings=["skipped unreadable file"],
        complete=True,
    )
    assert src_batch.to_dict()["warnings"] == ["skipped unreadable file"]

    act = ActionExecuteParams(
        action_id="generate_here",
        job_id="job-1",
        item_keys=["file:/a.png"],
        ingest_ids=[None],
        session_id="sess-7",
        space_position=(1.5, -2.0, 3.25),
    )
    assert ActionExecuteParams.from_dict(act.to_dict()) == act

    cat_col = FacetColumn(
        encoding="categorical_inline",
        key="tags",
        display_name="Tags",
        dict_values=["a", "b"],
        codes=[0, 1],
        null_code=2,
        length=2,
        is_list=True,
    )
    assert cat_col.to_dict()["is_list"] is True
    assert FacetColumn.from_dict(cat_col.to_dict()).is_list is True


def test_resource_protocol_wire_round_trips() -> None:
    demand = ResourceDemand(
        vram_mib=10240,
        already_resident_vram_mib=6144,
        ram_mib=4096,
        cpu_slots=2,
        gpu_exclusive=False,
        gpu_index=0,
        device="remote_gpu",
    )
    assert ResourceDemand.from_dict(demand.to_dict()) == demand

    acq_params = ResourceAcquireParams(
        demand=demand,
        priority="active",
        yieldable=True,
        label="Running job",
        task_id="demo:job-1",
        session=7,
        session_id="sess-7",
        wait_timeout_ms=20000,
        ttl_ms=60000,
        viewer_yield="if_needed",
    )
    assert ResourceAcquireParams.from_dict(acq_params.to_dict()) == acq_params

    snapshot = ResourceBudgetSnapshot(
        gpu_vram_total_mib=24576,
        gpu_vram_source="nvml",
        gpu_headroom_mib=2048,
        viewer_vram_mib=6144,
        reserved_vram_mib=10240,
        available_vram_mib=6144,
        driver_free_vram_mib=12000,
        ram_total_mib=65536,
        ram_headroom_mib=4096,
        reserved_ram_mib=4096,
        available_ram_mib=57344,
        cpu_limit=14,
        reserved_cpu_slots=2,
        active_leases=[
            ActiveLeaseSummary(
                lease_id="rlease-00000001",
                plugin_id="builtin:embeddings",
                alias="embeddings",
                label="Indexing",
                priority="background",
                state="active",
                vram_mib=2048,
                ram_mib=1024,
                cpu_slots=1,
                gpu_exclusive=False,
                gpu_index=0,
                yieldable=True,
            )
        ],
        retained_caches=[
            RetainedCacheSummary(
                plugin_id="path:/plugins/runner",
                alias="runner",
                gpu_index=0,
                retained_vram_mib=6144,
                retained_ram_mib=512,
                reclaimable=True,
            )
        ],
    )
    assert ResourceBudgetSnapshot.from_dict(snapshot.to_dict()) == snapshot

    acq_res = ResourceAcquireResult(
        status="granted",
        lease_id="rlease-00000042",
        expires_in_ms=60000,
        granted=demand,
        parallel_with=["builtin:embeddings"],
        preempted=[],
        reclaimed=["path:/plugins/cache"],
        viewer_yielded=False,
        snapshot=snapshot,
        reason=None,
    )
    assert ResourceAcquireResult.from_dict(acq_res.to_dict()) == acq_res

    upd = ResourceUpdateParams(lease_id="rlease-00000042", demand=demand, label="Post-processing")
    assert ResourceUpdateParams.from_dict(upd.to_dict()) == upd

    ren_p = ResourceRenewParams(lease_id="rlease-00000042", ttl_ms=30000)
    assert ResourceRenewParams.from_dict(ren_p.to_dict()) == ren_p
    ren_r = ResourceRenewResult(ok=True, expires_in_ms=30000, state="active")
    assert ResourceRenewResult.from_dict(ren_r.to_dict()) == ren_r

    rel_p = ResourceReleaseParams(
        lease_id=None, retained_vram_mib=0, retained_ram_mib=0, gpu_index=0
    )
    assert "lease_id" not in rel_p.to_dict()
    assert ResourceReleaseParams.from_dict(rel_p.to_dict()) == rel_p
    assert ResourceReleaseResult.from_dict(ResourceReleaseResult(released=True).to_dict()).released

    qry_p = ResourceQueryParams(demand=demand, priority="interactive")
    assert ResourceQueryParams.from_dict(qry_p.to_dict()) == qry_p
    qry_r = ResourceQueryResult(
        snapshot=snapshot,
        admit_now=False,
        admit_with_reclaim=True,
        admit_with_preemption=True,
        admit_with_viewer_yield=True,
        would_reclaim=["path:/plugins/runner"],
        would_preempt=["builtin:embeddings"],
        reason="needs reclaim",
    )
    assert ResourceQueryResult.from_dict(qry_r.to_dict()) == qry_r

    pause_p = ResourcePauseParams(
        seq=7,
        lease_ids=["rlease-00000001"],
        reason="Paused for runner",
        preempted_by="runner",
        target_vram_mib=0,
        deadline_ms=5000,
    )
    assert ResourcePauseParams.from_dict(pause_p.to_dict()) == pause_p
    pause_r = ResourcePauseResult(
        paused=True, retained_vram_mib=256, retained_ram_mib=128, message="drained"
    )
    assert ResourcePauseResult.from_dict(pause_r.to_dict()) == pause_r

    resume_p = ResourceResumeParams(seq=8, lease_ids=["rlease-00000001"], reason="capacity free")
    assert ResourceResumeParams.from_dict(resume_p.to_dict()) == resume_p

    reclaim_p = ResourceReclaimParams(
        gpu_index=0,
        reason="VRAM needed",
        requested_by="embeddings",
        target_vram_mib=0,
        urgent=True,
        deadline_ms=5000,
    )
    assert ResourceReclaimParams.from_dict(reclaim_p.to_dict()) == reclaim_p
    reclaim_r = ResourceReclaimResult(
        released_vram_mib=0,
        retained_vram_mib=6144,
        retained_ram_mib=512,
        retry_after_ms=5000,
        message="busy",
    )
    assert ResourceReclaimResult.from_dict(reclaim_r.to_dict()) == reclaim_r


def test_unproject_reactive_and_config_panel_wire_round_trips() -> None:
    hint = UnprojectHint(
        slot=(1, 2, -1),
        slot_fraction=(0.25, -0.5, 0.0),
        anchor_point_key="file:/a.png",
    )
    lu_params = LayoutUnprojectParams(
        session=3,
        layout_id="dimensions",
        frame_id="dim-frame-1",
        coord_revision=4,
        position_cube=(1.0, 2.0, 3.0),
        hint=hint,
        k=8,
        neighbor_metric="hybrid",
        nullspace_prior="cohort_mean",
        include_embedding=True,
        include_neighbor_embeddings=False,
    )
    assert LayoutUnprojectParams.from_dict(lu_params.to_dict()) == lu_params

    axis_x = UnprojectDimensionAxis(
        facet_key="style",
        axis_label="Style",
        kind="categorical",
        rank=1,
        rank_count=3,
        in_bounds=True,
        extrapolated=False,
        is_missing_slot=False,
        value="watercolor / ink",
        tokens=["watercolor", "ink"],
        slot_fraction=0.1,
        prev_value="oil",
        next_value="sketch",
    )
    axis_y = UnprojectDimensionAxis(
        facet_key="std.media_length_bucket",
        axis_label="Length",
        kind="media_length",
        rank=11,
        rank_count=12,
        in_bounds=True,
        extrapolated=False,
        is_missing_slot=False,
        value=">=2h",
        numeric_value=7500.0,
        numeric_clamped=7500.0,
        bin_bounds=(7200.0, None),
        slot_fraction=0.0,
    )
    axis_z = UnprojectDimensionAxis(
        facet_key="std.created_at",
        axis_label="Created",
        kind="timestamp_day",
        rank=0,
        rank_count=1,
        in_bounds=True,
        extrapolated=False,
        is_missing_slot=False,
        date_value="2026-12-12",
        slot_fraction=0.0,
    )
    dims = UnprojectDimensionsResult(
        axes=(axis_x, axis_y, axis_z),
        cell_center_cube=(1.0, 2.0, 3.0),
        cell_ranks=(1, 11, 0),
    )
    assert dims.to_dict()["axes"][1]["bin_bounds"] == [7200.0, None]
    assert UnprojectDimensionsResult.from_dict(dims.to_dict()) == dims

    emb = UnprojectEmbeddingResult(
        model_id="clip-vit",
        dim=4,
        projection_mode="text",
        nullspace_prior_used="local_knn",
        target_vector=[0.5, 0.5, 0.5, 0.5],
        raw_norm=0.95,
        reprojection_error_cube=0.01,
        confidence=0.98,
        out_of_hull=False,
        fallback_used=False,
        approximate_axes=True,
        axis_descriptions=("dark <-> bright", "PC2", "PC3"),
        axis_poles=[UnprojectAxisPole(axis=0, negative="dark", positive="bright", coord_norm=0.4)],
    )
    assert UnprojectEmbeddingResult.from_dict(emb.to_dict()) == emb

    neighbor = UnprojectNeighbor(
        item_id=10,
        item_key="file:/a.png",
        local_file="/a.png",
        position_cube=(1.0, 2.0, 2.5),
        distance_cube=0.5,
        cosine_similarity=0.92,
        weight=1.0,
        matched_axes=(True, True, False),
        embedding=[0.5, 0.5, 0.5, 0.5],
        facets={"style": ["watercolor", "ink"]},
    )
    lu_res = LayoutUnprojectResult(
        frame_id="dim-frame-1",
        coord_revision=4,
        layout_id="dimensions",
        dimensions=dims,
        embedding=emb,
        neighbors=[neighbor],
        suggested_group=PointGroup(
            key='[["style"],["watercolor"]]', index=(1, 11, 0), offset=(0.0, 0.0, 0.0)
        ),
        coordinate_labels=("watercolor", ">=2h", "2026-12-12"),
        in_bounds=True,
        cell_occupied=False,
        cell_item_count=0,
    )
    assert LayoutUnprojectResult.from_dict(lu_res.to_dict()) == lu_res

    hu = HostUnprojectParams(
        session_id="sess-1",
        coord_revision=4,
        position_cube=(1.0, 2.0, 3.0),
        hint=hint,
        k=8,
        include_facets=True,
        facet_keys=["style"],
    )
    assert HostUnprojectParams.from_dict(hu.to_dict()) == hu

    panel = ReactivePanelState(
        sections=[{"id": "controls", "widgets": []}],
        stats=[StatLine(label="Queue", value="0")],
        dwell_armed=True,
        dwell_ms=1500,
        dedup_radius_cube=1.5,
        look_ahead_cubes=3.0,
        error=None,
        clear_drafts=False,
    )
    assert ReactivePanelState.from_dict(panel.to_dict()) == panel

    upd_panel = ReactivePanelUpdateParams.from_panel_state("sess-1", panel)
    upd_wire = upd_panel.to_dict()
    assert upd_wire["session_id"] == "sess-1"
    assert upd_wire["dwell_armed"] is True
    assert upd_wire["look_ahead_cubes"] == 3.0
    assert ReactivePanelUpdateParams.from_dict(upd_wire) == upd_panel

    open_p = ReactiveSessionOpenParams(
        reactive_id="live",
        session_id="sess-1",
        layout_id="dimensions",
        coord_revision=4,
        sources=[{"plugin_id": "core.local_fs", "entry_id": "e1", "config": {"path": "/tmp/a"}}],
        control_values={"armed": True},
    )
    assert ReactiveSessionOpenParams.from_dict(open_p.to_dict()) == open_p

    ctrl_p = ReactiveControlsParams(
        reactive_id="live",
        session_id="sess-1",
        layout_id="dimensions",
        coord_revision=4,
        sources=[],
        control_values={"armed": False},
        activated="armed",
    )
    assert ReactiveControlsParams.from_dict(ctrl_p.to_dict()) == ctrl_p

    vp_p = ReactiveViewportEventParams(
        session_id="sess-1",
        stream_epoch=2,
        coord_revision=4,
        layout_id="dimensions",
        trigger="manual",
        position_cube=(0.0, 0.0, 0.0),
        forward=(0.0, 0.0, -1.0),
        target_cube=(0.0, 0.0, -3.0),
        speed=0.05,
        active=True,
        dwell_ms=1600,
        nearest_point_key="file:/a.png",
        nearest_distance_cube=2.25,
        unproject=lu_res,
    )
    assert ReactiveViewportEventParams.from_dict(vp_p.to_dict()) == vp_p

    ack = ReactiveViewportEventAck(accepted=True, job_id="job-9")
    assert ReactiveViewportEventAck.from_dict(ack.to_dict()) == ack

    tc = ReactiveTaskControlParams(session_id="sess-1", task_id="live:job-9", action="cancel")
    assert ReactiveTaskControlParams.from_dict(tc.to_dict()) == tc

    sc = ReactiveSessionCloseParams(session_id="sess-1")
    assert ReactiveSessionCloseParams.from_dict(sc.to_dict()) == sc

    upsert_pt = ReactivePointUpsert(
        local_id="job-9",
        status="generating",
        position_cube=(1.0, 2.0, 3.0),
        group=PointGroup(key="g", index=(0, 1, 2), offset=(0.0, 0.0, 0.0)),
        coordinate_labels=("a", "b", "c"),
        face_label="Generating 50%",
        progress=0.5,
        preview_file="/tmp/prev.png",
        local_file="/tmp/out_00001_.png",
        local_files=["/tmp/out_00001_.png", "/tmp/out_00002_.png"],
        expected_prefix="spatial_live_abc12345",
        output_dir="/tmp/out",
        facets={"seed": 42},
        pin_position=True,
    )
    upsert_p = SessionPointsUpsertParams(
        session_id="sess-1",
        coord_revision=None,
        points=[upsert_pt],
    )
    assert "coord_revision" not in upsert_p.to_dict()
    assert SessionPointsUpsertParams.from_dict(upsert_p.to_dict()) == upsert_p

    upsert_r = SessionPointsUpsertResult(
        accepted=[
            UpsertedPointReceipt(
                local_id="job-9",
                point_key="reactive:demo:job-9",
                image_id=101,
                status="generating",
                media_rev=2,
            )
        ]
    )
    assert SessionPointsUpsertResult.from_dict(upsert_r.to_dict()) == upsert_r

    rem_p = SessionPointsRemoveParams(session_id="sess-1", local_ids=["job-9"])
    assert SessionPointsRemoveParams.from_dict(rem_p.to_dict()) == rem_p
    rem_r = SessionPointsRemoveResult(removed=["job-9"])
    assert SessionPointsRemoveResult.from_dict(rem_r.to_dict()) == rem_r

    ens_p = EnsureLocalSourceParams(
        session_id="sess-1",
        path="/tmp/out",
        label="Outputs",
        recursive=True,
        watch=True,
        persist=False,
    )
    assert EnsureLocalSourceParams.from_dict(ens_p.to_dict()) == ens_p
    ens_r = EnsureLocalSourceResult(
        entry_id="entry-1",
        canonical_path="/tmp/out",
        added=True,
        watching=True,
        sources=[
            {"plugin_id": "core.local_fs", "entry_id": "entry-1", "config": {"path": "/tmp/out"}}
        ],
    )
    assert EnsureLocalSourceResult.from_dict(ens_r.to_dict()) == ens_r

    cfg = ConfigPanelParams(settings={"url": "http://127.0.0.1:8080"})
    assert ConfigPanelParams.from_dict(cfg.to_dict()) == cfg


def test_cancel_token_off_cancel_prevents_callback_leaks() -> None:
    token = CancelToken()
    called: list[str] = []

    def cb1() -> None:
        called.append("cb1")

    def cb2() -> None:
        called.append("cb2")

    token.on_cancel(cb1)
    token.on_cancel(cb2)
    assert token.off_cancel(cb1) is True
    assert token.off_cancel(cb1) is False
    token.cancel()
    assert called == ["cb2"]


def test_resource_lease_lifecycle_auto_renewal_update_and_retained_release() -> None:
    plugin = Plugin(plugin_id="path:/plugins/runner", alias="runner")
    observed: dict[str, Any] = {}

    @plugin.method("run_job")
    def run_job(_params, ctx):
        assert ctx.host_supports("resource_scheduler_v1")
        with ctx.resource_lease(
            vram_mib=8192,
            already_resident_vram_mib=4096,
            ram_mib=2048,
            cpu_slots=2,
            priority="active",
            label="Running job",
            ttl_s=0.18,
            wait_timeout_s=5.0,
        ) as lease:
            observed["lease_id"] = lease.lease_id
            observed["parallel_with"] = list(lease.parallel_with)
            # Let at least one background renewal tick run (~60ms interval).
            time.sleep(0.14)
            upd = lease.update(vram_mib=4096, label="Post-processing")
            observed["updated_status"] = upd.status
            lease.set_retained(vram_mib=4096, ram_mib=512)
            # Second release after __exit__ must be idempotent.
        assert lease.release() is False
        return {"ok": True}

    @plugin.method("fail_acquire")
    def fail_acquire(_params, ctx):
        with pytest.raises(ResourceAcquisitionError) as exc_info:
            ctx.resource_lease(vram_mib=999999, wait_timeout_s=0.0)
        return {"status": exc_info.value.status, "reason": exc_info.value.reason}

    host, thread = _start_plugin_pair(plugin)
    try:
        write_json_rpc(
            host,
            RpcRequest(
                id=1,
                method=Methods.PLUGIN_HELLO,
                params={
                    "protocol_version": 1,
                    "host_version": "0.1.0",
                    "plugin_id": "path:/plugins/runner",
                    "alias": "runner",
                    "data_dir": "/tmp/data",
                    "host_capabilities": ["resource_scheduler_v1"],
                },
            ),
        )
        assert _read_rpc(host).id == 1

        write_json_rpc(host, RpcRequest(id=2, method="run_job", params={}))
        seen_methods: list[str] = []
        release_params: dict[str, Any] | None = None
        renew_count = 0

        while True:
            msg = _read_rpc(host)
            if isinstance(msg, RpcResponse) and msg.id == 2:
                assert msg.error is None
                assert msg.result == {"ok": True}
                break
            assert isinstance(msg, RpcRequest)
            seen_methods.append(msg.method)
            if msg.method == Methods.HOST_RESOURCE_ACQUIRE:
                assert msg.params["demand"]["vram_mib"] == 8192
                assert msg.params["demand"]["already_resident_vram_mib"] == 4096
                write_json_rpc(
                    host,
                    RpcResponse.ok(
                        msg.id,
                        ResourceAcquireResult(
                            status="granted",
                            lease_id="rlease-00000010",
                            expires_in_ms=180,
                            granted=ResourceDemand.from_dict(msg.params["demand"]),
                            parallel_with=["builtin:embeddings"],
                        ).to_dict(),
                    ),
                )
            elif msg.method == Methods.HOST_RESOURCE_RENEW:
                renew_count += 1
                write_json_rpc(
                    host,
                    RpcResponse.ok(
                        msg.id,
                        ResourceRenewResult(ok=True, expires_in_ms=180, state="active").to_dict(),
                    ),
                )
            elif msg.method == Methods.HOST_RESOURCE_UPDATE:
                assert msg.params["demand"]["vram_mib"] == 4096
                assert msg.params["label"] == "Post-processing"
                write_json_rpc(
                    host,
                    RpcResponse.ok(
                        msg.id,
                        ResourceAcquireResult(
                            status="granted",
                            lease_id="rlease-00000010",
                            expires_in_ms=180,
                            granted=ResourceDemand.from_dict(msg.params["demand"]),
                        ).to_dict(),
                    ),
                )
            elif msg.method == Methods.HOST_RESOURCE_RELEASE:
                release_params = msg.params
                write_json_rpc(
                    host,
                    RpcResponse.ok(msg.id, ResourceReleaseResult(released=True).to_dict()),
                )

        assert renew_count >= 1
        assert release_params is not None
        assert release_params["lease_id"] == "rlease-00000010"
        assert release_params["retained_vram_mib"] == 4096
        assert release_params["retained_ram_mib"] == 512
        assert seen_methods.count(Methods.HOST_RESOURCE_RELEASE) == 1
        assert observed == {
            "lease_id": "rlease-00000010",
            "parallel_with": ["builtin:embeddings"],
            "updated_status": "granted",
        }

        # Error status raises ResourceAcquisitionError.
        write_json_rpc(host, RpcRequest(id=3, method="fail_acquire", params={}))
        acq_req = _read_rpc(host)
        assert acq_req.method == Methods.HOST_RESOURCE_ACQUIRE
        write_json_rpc(
            host,
            RpcResponse.ok(
                acq_req.id,
                ResourceAcquireResult(status="exceeds_capacity", reason="too large").to_dict(),
            ),
        )
        fail_resp = _read_rpc(host)
        assert fail_resp.result == {"status": "exceeds_capacity", "reason": "too large"}

        write_json_rpc(host, RpcRequest(id=4, method=Methods.PLUGIN_SHUTDOWN, params={}))
        assert _read_rpc(host).result == {}
    finally:
        host.close()
        thread.join(timeout=5.0)
        assert not thread.is_alive()


def test_cancel_forwarding_and_late_grant_auto_release() -> None:
    plugin = Plugin(plugin_id="path:/plugins/late", alias="late")
    local_cancel = CancelToken()
    acquire_started = threading.Event()
    cancelled_seen = threading.Event()

    @plugin.method("cancel_acquire")
    def cancel_acquire(_params, ctx):
        acquire_started.set()
        try:
            ctx.acquire_resource(
                ResourceAcquireParams(demand=ResourceDemand(vram_mib=4096)),
                cancel=local_cancel,
            )
        except CancelledError:
            cancelled_seen.set()
            return {"cancelled": True}
        return {"cancelled": False}

    @plugin.method("timeout_acquire")
    def timeout_acquire(_params, ctx):
        try:
            ctx.acquire_resource(
                ResourceAcquireParams(demand=ResourceDemand(vram_mib=4096)),
                timeout=0.05,
            )
        except TimeoutError:
            return {"timed_out": True}
        return {"timed_out": False}

    host, thread = _start_plugin_pair(plugin)
    try:
        # 1. Local cancel during wait -> sends $/cancelRequest; late Granted auto-releases!
        write_json_rpc(host, RpcRequest(id=1, method="cancel_acquire", params={}))
        acq_req = _read_rpc(host)
        assert isinstance(acq_req, RpcRequest)
        assert acq_req.method == Methods.HOST_RESOURCE_ACQUIRE
        assert acquire_started.wait(timeout=2.0)

        local_cancel.cancel()

        got_cancel_note = False
        got_method_resp = False
        while not (got_cancel_note and got_method_resp):
            msg = _read_rpc(host)
            if isinstance(msg, RpcNotification) and msg.method == Methods.CANCEL_REQUEST:
                assert msg.params == {"request_id": acq_req.id}
                got_cancel_note = True
            elif isinstance(msg, RpcResponse) and msg.id == 1:
                assert msg.result == {"cancelled": True}
                got_method_resp = True
        assert cancelled_seen.is_set()

        # Host sends a late Granted response that raced with cancel -> plugin MUST auto-release!
        write_json_rpc(
            host,
            RpcResponse.ok(
                acq_req.id,
                ResourceAcquireResult(
                    status="granted",
                    lease_id="rlease-late-cancel",
                    expires_in_ms=60000,
                ).to_dict(),
            ),
        )
        auto_rel = _read_rpc(host)
        assert isinstance(auto_rel, RpcRequest)
        assert auto_rel.method == Methods.HOST_RESOURCE_RELEASE
        assert auto_rel.params["lease_id"] == "rlease-late-cancel"
        write_json_rpc(host, RpcResponse.ok(auto_rel.id, {"released": True}))

        # 2. Timeout during wait -> sends $/cancelRequest; late Granted auto-releases!
        write_json_rpc(host, RpcRequest(id=2, method="timeout_acquire", params={}))
        acq_req2 = _read_rpc(host)
        assert acq_req2.method == Methods.HOST_RESOURCE_ACQUIRE

        got_cancel2 = False
        got_resp2 = False
        while not (got_cancel2 and got_resp2):
            msg = _read_rpc(host)
            if isinstance(msg, RpcNotification) and msg.method == Methods.CANCEL_REQUEST:
                assert msg.params == {"request_id": acq_req2.id}
                got_cancel2 = True
            elif isinstance(msg, RpcResponse) and msg.id == 2:
                assert msg.result == {"timed_out": True}
                got_resp2 = True

        write_json_rpc(
            host,
            RpcResponse.ok(
                acq_req2.id,
                ResourceAcquireResult(
                    status="granted",
                    lease_id="rlease-late-timeout",
                    expires_in_ms=60000,
                ).to_dict(),
            ),
        )
        auto_rel2 = _read_rpc(host)
        assert isinstance(auto_rel2, RpcRequest)
        assert auto_rel2.method == Methods.HOST_RESOURCE_RELEASE
        assert auto_rel2.params["lease_id"] == "rlease-late-timeout"
        write_json_rpc(host, RpcResponse.ok(auto_rel2.id, {"released": True}))

        write_json_rpc(host, RpcRequest(id=3, method=Methods.PLUGIN_SHUTDOWN, params={}))
        assert _read_rpc(host).result == {}
    finally:
        host.close()
        thread.join(timeout=5.0)


def test_saturated_worker_pool_resource_control_serialized_and_monotonic_seq() -> None:
    plugin = Plugin(plugin_id="path:/plugins/sat", alias="sat", max_workers=2)
    workers_entered = threading.Barrier(3, timeout=3.0)
    unblock_workers = threading.Event()
    control_order: list[tuple[str, int]] = []
    control_threads: set[int] = set()

    @plugin.enricher("sat")
    def enrich(_batch, cancel):
        workers_entered.wait()
        while not unblock_workers.is_set() and not cancel.is_cancelled:
            unblock_workers.wait(timeout=0.05)
        return []

    @plugin.resource_pause
    def on_pause(params: ResourcePauseParams):
        control_threads.add(threading.get_ident())
        control_order.append(("pause", params.seq))
        return ResourcePauseResult(paused=True, retained_vram_mib=0)

    @plugin.resource_reclaim
    def on_reclaim(params: ResourceReclaimParams):
        control_threads.add(threading.get_ident())
        control_order.append(("reclaim", params.gpu_index))
        return ResourceReclaimResult(released_vram_mib=4096, retained_vram_mib=0)

    @plugin.resource_resume
    def on_resume(params: ResourceResumeParams):
        control_threads.add(threading.get_ident())
        control_order.append(("resume", params.seq))
        unblock_workers.set()

    host, thread = _start_plugin_pair(plugin)
    try:
        # Saturate 100% of self._executor (2/2 workers blocked).
        for req_id in (10, 11):
            write_json_rpc(
                host,
                RpcRequest(
                    id=req_id,
                    method=Methods.ENRICH_BATCH,
                    params={"enricher_id": "sat", "request_id": req_id, "items": []},
                ),
            )
        workers_entered.wait()

        # Pause and reclaim MUST run immediately even while executor is 100% saturated.
        write_json_rpc(
            host,
            RpcRequest(
                id=20,
                method=Methods.PLUGIN_RESOURCE_PAUSE,
                params=ResourcePauseParams(
                    seq=5, lease_ids=["rlease-1"], reason="preempt"
                ).to_dict(),
            ),
        )
        pause_resp = _read_rpc(host)
        assert pause_resp.id == 20
        assert pause_resp.result["paused"] is True

        write_json_rpc(
            host,
            RpcRequest(
                id=21,
                method=Methods.PLUGIN_RESOURCE_RECLAIM,
                params=ResourceReclaimParams(gpu_index=0, urgent=True).to_dict(),
            ),
        )
        reclaim_resp = _read_rpc(host)
        assert reclaim_resp.id == 21
        assert reclaim_resp.result["released_vram_mib"] == 4096

        # Stale resume (seq=4 < 5) MUST be ignored (workers remain blocked).
        write_json_rpc(
            host,
            RpcNotification(
                method=Methods.PLUGIN_RESOURCE_RESUME,
                params=ResourceResumeParams(
                    seq=4, lease_ids=["rlease-1"], reason="stale"
                ).to_dict(),
            ),
        )
        # Fresh resume (seq=6 >= 5) MUST execute on the same dedicated control thread & unblock.
        write_json_rpc(
            host,
            RpcNotification(
                method=Methods.PLUGIN_RESOURCE_RESUME,
                params=ResourceResumeParams(seq=6, lease_ids=["rlease-1"], reason="free").to_dict(),
            ),
        )

        finished_ids: set[int] = set()
        while len(finished_ids) < 2:
            resp = _read_rpc(host)
            assert isinstance(resp, RpcResponse)
            finished_ids.add(resp.id)
        assert finished_ids == {10, 11}
        assert control_order == [("pause", 5), ("reclaim", 0), ("resume", 6)]
        assert len(control_threads) == 1

        write_json_rpc(host, RpcRequest(id=30, method=Methods.PLUGIN_SHUTDOWN, params={}))
        assert _read_rpc(host).result == {}
    finally:
        unblock_workers.set()
        host.close()
        thread.join(timeout=5.0)


def test_shutdown_does_not_deadlock_blocked_call_host_and_eof_runs_teardown() -> None:
    plugin = Plugin(plugin_id="path:/plugins/shut", alias="shut")
    worker_blocked = threading.Event()
    worker_exited = threading.Event()
    shutdown_joined = threading.Event()
    bg_thread_box: list[threading.Thread] = []

    @plugin.method("start_bg")
    def start_bg(_params, ctx):
        def _bg() -> None:
            try:
                worker_blocked.set()
                # Blocks awaiting host reply; shutdown must fail this immediately!
                ctx.acquire_resource(
                    ResourceAcquireParams(
                        demand=ResourceDemand(vram_mib=2048),
                        wait_timeout_ms=30000,
                    )
                )
            except (RpcError, CancelledError):
                # Attempting a follow-up call_host during shutdown must also fail immediately.
                with pytest.raises(RpcError):
                    ctx.release_resource("rlease-never")
            finally:
                worker_exited.set()

        t = threading.Thread(target=_bg, daemon=True)
        bg_thread_box.append(t)
        t.start()
        return {"started": True}

    @plugin.shutdown
    def on_shutdown():
        for t in bg_thread_box:
            t.join(timeout=2.0)
            assert not t.is_alive()
        shutdown_joined.set()

    host, thread = _start_plugin_pair(plugin)
    try:
        write_json_rpc(host, RpcRequest(id=1, method="start_bg", params={}))
        seen_acquire = False
        seen_started = False
        while not (seen_acquire and seen_started):
            msg = _read_rpc(host)
            if isinstance(msg, RpcRequest) and msg.method == Methods.HOST_RESOURCE_ACQUIRE:
                seen_acquire = True
            elif isinstance(msg, RpcResponse) and msg.id == 1:
                seen_started = True
        assert worker_blocked.wait(timeout=2.0)

        t0 = time.monotonic()
        write_json_rpc(host, RpcRequest(id=2, method=Methods.PLUGIN_SHUTDOWN, params={}))
        shut_resp = _read_rpc(host)
        elapsed = time.monotonic() - t0
        assert shut_resp.id == 2
        assert shut_resp.result == {}
        assert elapsed < 2.0
        assert worker_exited.is_set()
        assert shutdown_joined.is_set()
    finally:
        host.close()
        thread.join(timeout=5.0)
        assert not thread.is_alive()

    # Abrupt transport EOF (no plugin.shutdown) MUST still invoke shutdown + teardown hooks once.
    eof_plugin = Plugin(plugin_id="path:/plugins/eof", alias="eof")
    eof_calls: list[str] = []

    @eof_plugin.shutdown
    def eof_shutdown():
        eof_calls.append("shutdown")

    @eof_plugin.teardown
    def eof_teardown():
        eof_calls.append("teardown")

    host2, thread2 = _start_plugin_pair(eof_plugin)
    write_json_rpc(host2, RpcRequest(id=1, method=Methods.PLUGIN_HEALTH, params={}))
    assert _read_rpc(host2).result == {"ok": True}
    host2.close()
    thread2.join(timeout=5.0)
    assert not thread2.is_alive()
    assert eof_calls == ["shutdown", "teardown"]


def test_reactive_unproject_config_panel_and_host_callbacks() -> None:
    plugin = Plugin(plugin_id="path:/plugins/full", alias="full")
    closed_sessions: list[str] = []

    @plugin.resource_pause
    def on_pause(_params):
        return ResourcePauseResult(paused=True)

    @plugin.resource_reclaim
    def on_reclaim(_params):
        return ResourceReclaimResult(released_vram_mib=0, retained_vram_mib=0)

    @plugin.layout("demo", label="Demo")
    def project(_params):
        return {"frame_id": "f1", "points": []}

    @plugin.layout_unproject("demo")
    def unproject(params: LayoutUnprojectParams):
        return LayoutUnprojectResult(
            frame_id=params.frame_id,
            coord_revision=params.coord_revision,
            layout_id=params.layout_id,
            in_bounds=True,
            cell_occupied=False,
        )

    @plugin.reactive_session_open
    def on_open(params: ReactiveSessionOpenParams):
        return ReactivePanelState(
            sections=[{"id": "live", "title": "Live"}],
            stats=[StatLine(label="Session", value=params.session_id)],
            dwell_armed=True,
            dwell_ms=1500,
            look_ahead_cubes=3.0,
        )

    @plugin.reactive_controls
    def on_controls(params: ReactiveControlsParams):
        return ReactivePanelState(dwell_armed=bool(params.control_values.get("armed", False)))

    @plugin.reactive_viewport_event
    def on_viewport(params: ReactiveViewportEventParams, ctx):
        unp = ctx.unproject(
            HostUnprojectParams(
                session_id=params.session_id,
                coord_revision=params.coord_revision,
                position_cube=params.target_cube,
            )
        )
        ens = ctx.ensure_local_source(
            EnsureLocalSourceParams(session_id=params.session_id, path="/tmp/out")
        )
        up = ctx.upsert_session_points(
            SessionPointsUpsertParams(
                session_id=params.session_id,
                coord_revision=params.coord_revision,
                points=[
                    ReactivePointUpsert(
                        local_id="p1", status="queued", position_cube=params.target_cube
                    )
                ],
            )
        )
        prom = ctx.promote_session_point(
            params.session_id,
            "p1",
            "/tmp/out/p1.png",
            facets={"from_layout": unp.layout_id, "entry": ens.entry_id},
        )
        rem = ctx.remove_session_points(params.session_id, ["p2"])
        ctx.update_reactive_panel(
            params.session_id,
            ReactivePanelState(stats=[StatLine(label="Promoted", value=str(len(prom.accepted)))]),
        )
        return ReactiveViewportEventAck(
            accepted=True,
            job_id=f"{up.accepted[0].local_id}:{len(rem.removed)}",
        )

    @plugin.reactive_task_control
    def on_task_control(params: ReactiveTaskControlParams):
        return {"handled": params.action}

    @plugin.reactive_session_close
    def on_close(params: ReactiveSessionCloseParams):
        closed_sessions.append(params.session_id)

    @plugin.config_panel
    def on_config_panel(params: ConfigPanelParams):
        if params.settings.get("empty"):
            return None
        return {"title": "Settings", "sections": []}

    host, thread = _start_plugin_pair(plugin)
    try:
        # 1. Capabilities advertised in plugin.hello
        write_json_rpc(
            host,
            RpcRequest(
                id=1,
                method=Methods.PLUGIN_HELLO,
                params={
                    "protocol_version": 1,
                    "host_version": "0.1.0",
                    "plugin_id": "path:/plugins/full",
                    "alias": "full",
                    "data_dir": "/tmp/data",
                },
            ),
        )
        hello = _read_rpc(host)
        caps = set(hello.result["capabilities"])
        assert {
            "layout",
            "layout_unproject",
            "resource_pause",
            "resource_reclaim",
            "reactive",
            "config_panel",
        }.issubset(caps)

        # 2. layout.unproject
        write_json_rpc(
            host,
            RpcRequest(
                id=2,
                method=Methods.LAYOUT_UNPROJECT,
                params=LayoutUnprojectParams(
                    session=1,
                    layout_id="demo",
                    frame_id="f1",
                    coord_revision=3,
                    position_cube=(1.0, 2.0, 3.0),
                ).to_dict(),
            ),
        )
        unp_resp = _read_rpc(host)
        assert unp_resp.result["frame_id"] == "f1"
        assert unp_resp.result["in_bounds"] is True

        # 3. reactive.session_open & reactive.controls & reactive.task_control
        write_json_rpc(
            host,
            RpcRequest(
                id=3,
                method=Methods.REACTIVE_SESSION_OPEN,
                params=ReactiveSessionOpenParams(reactive_id="r", session_id="s1").to_dict(),
            ),
        )
        open_resp = _read_rpc(host)
        assert open_resp.result["dwell_armed"] is True

        write_json_rpc(
            host,
            RpcRequest(
                id=4,
                method=Methods.REACTIVE_CONTROLS,
                params=ReactiveControlsParams(
                    reactive_id="r", session_id="s1", control_values={"armed": False}
                ).to_dict(),
            ),
        )
        assert _read_rpc(host).result["dwell_armed"] is False

        write_json_rpc(
            host,
            RpcRequest(
                id=5,
                method=Methods.REACTIVE_TASK_CONTROL,
                params=ReactiveTaskControlParams(
                    session_id="s1", task_id="full:1", action="cancel"
                ).to_dict(),
            ),
        )
        assert _read_rpc(host).result == {"handled": "cancel"}

        # 4. reactive.viewport_event exercising ALL host callbacks + panel_update notification
        write_json_rpc(
            host,
            RpcRequest(
                id=6,
                method=Methods.REACTIVE_VIEWPORT_EVENT,
                params=ReactiveViewportEventParams(
                    session_id="s1",
                    coord_revision=3,
                    layout_id="demo",
                    trigger="dwell",
                    target_cube=(0.0, 0.0, -3.0),
                ).to_dict(),
            ),
        )
        panel_update_seen: dict[str, Any] | None = None
        while True:
            msg = _read_rpc(host)
            if isinstance(msg, RpcResponse) and msg.id == 6:
                assert msg.error is None
                assert msg.result == {"accepted": True, "job_id": "p1:1"}
                break
            if (
                isinstance(msg, RpcNotification)
                and msg.method == Methods.HOST_REACTIVE_PANEL_UPDATE
            ):
                panel_update_seen = msg.params
                continue
            assert isinstance(msg, RpcRequest)
            if msg.method == Methods.HOST_UNPROJECT:
                write_json_rpc(
                    host,
                    RpcResponse.ok(
                        msg.id,
                        LayoutUnprojectResult(
                            frame_id="f1", coord_revision=3, layout_id="demo"
                        ).to_dict(),
                    ),
                )
            elif msg.method == Methods.HOST_ENSURE_LOCAL_SOURCE:
                write_json_rpc(
                    host,
                    RpcResponse.ok(
                        msg.id,
                        EnsureLocalSourceResult(
                            entry_id="e-out",
                            canonical_path="/tmp/out",
                            added=True,
                            watching=True,
                        ).to_dict(),
                    ),
                )
            elif msg.method == Methods.HOST_SESSION_POINTS_UPSERT:
                pt = msg.params["points"][0]
                write_json_rpc(
                    host,
                    RpcResponse.ok(
                        msg.id,
                        SessionPointsUpsertResult(
                            accepted=[
                                UpsertedPointReceipt(
                                    local_id=pt["local_id"],
                                    point_key=f"reactive:full:{pt['local_id']}",
                                    image_id=10,
                                    status=pt["status"],
                                    media_rev=1,
                                )
                            ]
                        ).to_dict(),
                    ),
                )
            elif msg.method == Methods.HOST_SESSION_POINTS_REMOVE:
                write_json_rpc(
                    host,
                    RpcResponse.ok(
                        msg.id,
                        SessionPointsRemoveResult(removed=msg.params["local_ids"]).to_dict(),
                    ),
                )
        assert panel_update_seen is not None
        assert panel_update_seen["session_id"] == "s1"

        # 5. plugin.config_panel (object and None -> null)
        write_json_rpc(
            host,
            RpcRequest(id=7, method=Methods.PLUGIN_CONFIG_PANEL, params={"settings": {}}),
        )
        assert _read_rpc(host).result == {"title": "Settings", "sections": []}

        write_json_rpc(
            host,
            RpcRequest(
                id=8, method=Methods.PLUGIN_CONFIG_PANEL, params={"settings": {"empty": True}}
            ),
        )
        assert _read_rpc(host).result is None

        # 6. reactive.session_close notification
        write_json_rpc(
            host,
            RpcNotification(
                method=Methods.REACTIVE_SESSION_CLOSE,
                params={"session_id": "s1"},
            ),
        )
        deadline = time.monotonic() + 2.0
        while not closed_sessions and time.monotonic() < deadline:
            time.sleep(0.01)
        assert closed_sessions == ["s1"]

        write_json_rpc(host, RpcRequest(id=9, method=Methods.PLUGIN_SHUTDOWN, params={}))
        assert _read_rpc(host).result == {}
    finally:
        host.close()
        thread.join(timeout=5.0)


def test_layout_unproject_unsupported_returns_canonical_error_code() -> None:
    plugin = Plugin(plugin_id="path:/plugins/plain", alias="plain")
    host, thread = _start_plugin_pair(plugin)
    try:
        write_json_rpc(
            host,
            RpcRequest(
                id=1,
                method=Methods.LAYOUT_UNPROJECT,
                params=LayoutUnprojectParams(
                    session=1, layout_id="plain", frame_id="f0", coord_revision=1
                ).to_dict(),
            ),
        )
        resp = _read_rpc(host)
        assert resp.error is not None
        assert resp.error.code == UNPROJECT_UNSUPPORTED
        write_json_rpc(host, RpcRequest(id=2, method=Methods.PLUGIN_SHUTDOWN, params={}))
        assert _read_rpc(host).result == {}
    finally:
        host.close()
        thread.join(timeout=5.0)


def test_channel_pubsub_end_to_end() -> None:
    pub_params = ChannelPublishParams(
        session_id="sess-ch",
        channel="demo.meta.v1",
        payload={"tag": "sunset", "rank": 2},
    )
    assert ChannelPublishParams.from_dict(pub_params.to_dict()) == pub_params
    pub_res = ChannelPublishResult(delivered=3)
    assert ChannelPublishResult.from_dict(pub_res.to_dict()) == pub_res
    evt_params = ChannelEventParams(
        session_id="sess-ch",
        channel="demo.meta.v1",
        publisher_plugin_id="path:/plugins/pub",
        payload={"tag": "sunset"},
    )
    assert ChannelEventParams.from_dict(evt_params.to_dict()) == evt_params

    plugin = Plugin(plugin_id="path:/plugins/ch", alias="ch")
    received: list[ChannelEventParams] = []
    received_evt = threading.Event()

    @plugin.channel_event
    def on_channel_event(event: ChannelEventParams) -> None:
        received.append(event)
        if len(received) >= 2:
            received_evt.set()

    @plugin.method("do_publish")
    def do_publish(_params, ctx):
        res = ctx.publish_channel("sess-ch", "demo.meta.v1", {"k": "v"})
        return {"delivered": res.delivered}

    assert "channels" in plugin.declared_capabilities()

    host, thread = _start_plugin_pair(plugin)
    try:
        # 1. Hello advertises "channels"
        write_json_rpc(
            host,
            RpcRequest(
                id=1,
                method=Methods.PLUGIN_HELLO,
                params={
                    "protocol_version": 1,
                    "host_version": "0.1.0",
                    "plugin_id": "path:/plugins/ch",
                    "alias": "ch",
                    "data_dir": "/tmp/ch",
                },
            ),
        )
        hello_resp = _read_rpc(host)
        assert "channels" in hello_resp.result["capabilities"]

        # 2. Outbound host.channel_publish
        write_json_rpc(host, RpcRequest(id=2, method="do_publish", params={}))
        pub_req = _read_rpc(host)
        assert isinstance(pub_req, RpcRequest)
        assert pub_req.method == Methods.HOST_CHANNEL_PUBLISH
        assert pub_req.params == {
            "session_id": "sess-ch",
            "channel": "demo.meta.v1",
            "payload": {"k": "v"},
        }
        write_json_rpc(
            host,
            RpcResponse.ok(pub_req.id, ChannelPublishResult(delivered=2).to_dict()),
        )
        pub_done = _read_rpc(host)
        assert pub_done.result == {"delivered": 2}

        # 3. Inbound plugin.channel_event as notification AND as request
        write_json_rpc(
            host,
            RpcNotification(
                method=Methods.PLUGIN_CHANNEL_EVENT,
                params={
                    "session_id": "sess-ch",
                    "channel": "demo.meta.v1",
                    "publisher_plugin_id": "path:/plugins/other",
                    "payload": {"via": "notification"},
                },
            ),
        )
        write_json_rpc(
            host,
            RpcRequest(
                id=3,
                method=Methods.PLUGIN_CHANNEL_EVENT,
                params={
                    "session_id": "sess-ch",
                    "channel": "demo.meta.v1",
                    "publisher_plugin_id": "path:/plugins/other",
                    "payload": {"via": "request"},
                },
            ),
        )
        req_ack = _read_rpc(host)
        assert req_ack.id == 3 and req_ack.error is None and req_ack.result == {}
        assert received_evt.wait(timeout=3.0)
        assert {ev.payload["via"] for ev in received} == {"notification", "request"}

        write_json_rpc(host, RpcRequest(id=4, method=Methods.PLUGIN_SHUTDOWN, params={}))
        assert _read_rpc(host).result == {}
    finally:
        host.close()
        thread.join(timeout=5.0)


def test_malformed_inbound_notifications_do_not_crash_runtime_or_resource_thread() -> None:
    plugin = Plugin(plugin_id="path:/plugins/malformed", alias="mal")
    resumed = threading.Event()
    got_seq: list[int] = []
    close_calls: list[str] = []

    @plugin.resource_resume
    def on_resume(params: ResourceResumeParams) -> None:
        got_seq.append(params.seq)
        resumed.set()

    @plugin.reactive_session_close
    def on_close(params: ReactiveSessionCloseParams) -> None:
        close_calls.append(params.session_id)

    @plugin.channel_event
    def on_channel(_params: ChannelEventParams) -> None:
        pass

    host, thread = _start_plugin_pair(plugin)
    try:
        for method, bad_params in (
            (Methods.SOURCE_CREDIT, {"ingest_id": "not-an-int", "credits": "bad"}),
            (Methods.HOST_YIELD_ACK, {"seq": "not-an-int"}),
            (Methods.PLUGIN_RESOURCE_RESUME, {"seq": "not-an-int"}),
            (Methods.REACTIVE_SESSION_CLOSE, {}),
            (Methods.PLUGIN_CHANNEL_EVENT, {"session_id": None, "channel": 123}),
        ):
            write_json_rpc(host, RpcNotification(method=method, params=bad_params))

        write_json_rpc(
            host,
            RpcNotification(method=Methods.PLUGIN_RESOURCE_RESUME, params={"seq": 7}),
        )
        assert resumed.wait(timeout=3.0)
        assert got_seq == [7]
        assert close_calls == []

        write_json_rpc(host, RpcRequest(id=10, method=Methods.PLUGIN_HEARTBEAT, params={}))
        hb = _read_rpc(host)
        assert hb.id == 10 and hb.result == {"ok": True}

        write_json_rpc(host, RpcRequest(id=11, method=Methods.PLUGIN_SHUTDOWN, params={}))
        assert _read_rpc(host).result == {}
    finally:
        host.close()
        thread.join(timeout=5.0)


def test_queued_resource_cancel_and_lease_release_cancels_hung_renew() -> None:
    plugin = Plugin(plugin_id="path:/plugins/qcancel", alias="qc")
    pause_entered = threading.Event()
    release_pause = threading.Event()
    reclaim_called = False
    release_elapsed: list[float] = []

    @plugin.resource_pause
    def on_pause(_params: ResourcePauseParams) -> ResourcePauseResult:
        pause_entered.set()
        release_pause.wait(timeout=3.0)
        return ResourcePauseResult(paused=True)

    @plugin.resource_reclaim
    def on_reclaim(_params: ResourceReclaimParams) -> ResourceReclaimResult:
        nonlocal reclaim_called
        reclaim_called = True
        return ResourceReclaimResult(released_vram_mib=1024)

    @plugin.method("run_hung_renew")
    def run_hung_renew(_params, ctx):
        lease = ctx.resource_lease(
            vram_mib=1024,
            priority="active",
            ttl_s=0.15,
        )
        time.sleep(0.09)
        t0 = time.monotonic()
        lease.release()
        release_elapsed.append(time.monotonic() - t0)
        return {"ok": True}

    host, thread = _start_plugin_pair(plugin)
    try:
        # 1. Start pause A, queue reclaim B, cancel B while A is still running.
        write_json_rpc(
            host,
            RpcRequest(id=1, method=Methods.PLUGIN_RESOURCE_PAUSE, params={"seq": 1}),
        )
        assert pause_entered.wait(timeout=3.0)
        write_json_rpc(
            host,
            RpcRequest(
                id=2,
                method=Methods.PLUGIN_RESOURCE_RECLAIM,
                params={"gpu_index": 0, "target_vram_mib": 1024},
            ),
        )
        write_json_rpc(
            host,
            RpcNotification(method=Methods.CANCEL_REQUEST, params={"request_id": 2}),
        )
        time.sleep(0.03)
        release_pause.set()

        r1 = _read_rpc(host)
        r2 = _read_rpc(host)
        by_id = {r1.id: r1, r2.id: r2}
        assert by_id[1].error is None and by_id[1].result["paused"] is True
        assert by_id[2].error is not None and by_id[2].error.code == RpcError.CANCELLED
        assert not reclaim_called

        # 2. Lease release promptly cancels an in-flight hung host.resource_renew.
        write_json_rpc(host, RpcRequest(id=3, method="run_hung_renew", params={}))
        acq = _read_rpc(host)
        assert isinstance(acq, RpcRequest) and acq.method == Methods.HOST_RESOURCE_ACQUIRE
        write_json_rpc(
            host,
            RpcResponse.ok(
                acq.id,
                ResourceAcquireResult(
                    status="granted",
                    lease_id="lease-py-hung",
                    expires_in_ms=150,
                ).to_dict(),
            ),
        )
        renew_req = _read_rpc(host)
        assert isinstance(renew_req, RpcRequest) and renew_req.method == Methods.HOST_RESOURCE_RENEW
        # Intentionally leave renew_req unanswered; lease.release() must cancel it and send release.
        saw_release = False
        while not saw_release:
            msg = _read_rpc(host)
            if isinstance(msg, RpcRequest) and msg.method == Methods.HOST_RESOURCE_RELEASE:
                saw_release = True
                write_json_rpc(
                    host,
                    RpcResponse.ok(msg.id, ResourceReleaseResult(released=True).to_dict()),
                )
        done = _read_rpc(host)
        assert done.id == 3 and done.result == {"ok": True}
        assert release_elapsed and release_elapsed[0] < 0.8

        write_json_rpc(host, RpcRequest(id=99, method=Methods.PLUGIN_SHUTDOWN, params={}))
        assert _read_rpc(host).result == {}
    finally:
        host.close()
        thread.join(timeout=5.0)
