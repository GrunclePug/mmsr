"""Out-of-process plugin runtime: decorators, concurrency, cancellation, and host callbacks."""

from __future__ import annotations

import contextlib
import inspect
import os
import queue
import sys
import threading
import tomllib
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, overload

from .binary import AttachmentMap, MessageAttachments
from .framing import (
    DEFAULT_PLUGIN_MEMORY_BUDGET,
    CancelParams,
    Frame,
    FrameError,
    FrameKind,
    MemoryBudget,
    RpcError,
    RpcId,
    RpcMessage,
    RpcNotification,
    RpcRequest,
    RpcResponse,
    read_frame,
    rpc_id_as_u64,
    write_binary_attachment,
    write_json_rpc,
)
from .protocol import (
    PROTOCOL_VERSION,
    Accept,
    ActionCancelParams,
    ActionDescriptor,
    ActionExecuteParams,
    ActionExecuteResult,
    ActionListResult,
    ActionStateParams,
    ChannelEventParams,
    ChannelPublishParams,
    ChannelPublishResult,
    ConfigPanelParams,
    EnrichBatch,
    EnrichBatchResult,
    EnrichItemOutput,
    EnsureLocalSourceParams,
    EnsureLocalSourceResult,
    HostUnprojectParams,
    LayoutProjectParams,
    LayoutProjectResult,
    LayoutUnprojectParams,
    LayoutUnprojectResult,
    MediaDownload,
    MediaDownloadParams,
    MediaFetchParams,
    MediaFetchResult,
    MediaResolveStreamParams,
    MediaStream,
    Methods,
    PluginActivityNotice,
    PluginConfigureParams,
    PluginHealthResult,
    PluginHelloParams,
    PluginHelloResult,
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
    SessionPointsRemoveParams,
    SessionPointsRemoveResult,
    SessionPointsUpsertParams,
    SessionPointsUpsertResult,
    SourceIngestParams,
    SourceItem,
    SourceItemsBatchParams,
    SourceSchema,
    SourceValidateParams,
    SourceValidateResult,
    TaskProgressDetail,
)
from .transport import (
    ENV_DATA_DIR,
    ENV_PLUGIN_ALIAS,
    ENV_PLUGIN_DIR,
    ENV_PLUGIN_ID,
    Transport,
    open_host_transport,
)


class CancelledError(Exception):
    """Raised when an in-flight RPC request is cancelled via ``$/cancelRequest``."""


class CancelToken:
    """Thread-safe cooperative cancellation token for in-flight RPC handlers."""

    def __init__(self) -> None:
        self._event = threading.Event()
        self._lock = threading.Lock()
        self._callbacks: list[Callable[[], None]] = []

    @property
    def is_cancelled(self) -> bool:
        return self._event.is_set()

    def cancel(self) -> None:
        with self._lock:
            if self._event.is_set():
                return
            self._event.set()
            callbacks = list(self._callbacks)
            self._callbacks.clear()
        for callback in callbacks:
            with contextlib.suppress(Exception):
                callback()

    def on_cancel(self, callback: Callable[[], None]) -> None:
        call_now = False
        with self._lock:
            if self._event.is_set():
                call_now = True
            else:
                self._callbacks.append(callback)
        if call_now:
            callback()

    def off_cancel(self, callback: Callable[[], None]) -> bool:
        """Unregisters a previously attached cancel callback to prevent leaks."""
        with self._lock:
            try:
                self._callbacks.remove(callback)
                return True
            except ValueError:
                return False

    def wait(self, timeout: float | None = None) -> bool:
        """Blocks until cancelled or ``timeout`` expires; returns ``True`` if cancelled."""
        return self._event.wait(timeout=timeout)

    def raise_if_cancelled(self) -> None:
        if self._event.is_set():
            raise CancelledError("request cancelled")


_MAX_ABANDONED_ACQUIRE_REQS = 1024


class ResourceAcquisitionError(Exception):
    """Raised when ``PluginContext.resource_lease`` does not receive a granted lease."""

    def __init__(self, result: ResourceAcquireResult) -> None:
        self.status: str = result.status
        self.reason: str | None = result.reason
        self.snapshot: ResourceBudgetSnapshot = result.snapshot
        self.result: ResourceAcquireResult = result
        detail = f": {result.reason}" if result.reason else ""
        super().__init__(f"resource acquisition failed ({result.status}){detail}")


class ResourceLease:
    """Managed host resource lease with background renewal and idempotent release."""

    def __init__(
        self,
        ctx: PluginContext,
        result: ResourceAcquireResult,
        demand: ResourceDemand,
        *,
        ttl_ms: int,
        retained_vram_mib: int = 0,
        retained_ram_mib: int = 0,
        auto_renew: bool = True,
    ) -> None:
        assert result.lease_id is not None
        self._ctx = ctx
        self.lease_id: str = result.lease_id
        self.demand: ResourceDemand = demand
        self.granted: ResourceDemand | None = result.granted
        self.expires_in_ms: int = (
            result.expires_in_ms if result.expires_in_ms is not None else ttl_ms
        )
        self.ttl_ms: int = max(1, int(ttl_ms))
        self.parallel_with: list[str] = list(result.parallel_with)
        self.preempted: list[str] = list(result.preempted)
        self.reclaimed: list[str] = list(result.reclaimed)
        self.viewer_yielded: bool = bool(result.viewer_yielded)
        self.snapshot: ResourceBudgetSnapshot = result.snapshot
        self.result: ResourceAcquireResult = result

        self._lock = threading.Lock()
        self._released = False
        self._retained_vram_mib: int = max(0, int(retained_vram_mib))
        self._retained_ram_mib: int = max(0, int(retained_ram_mib))
        self._gpu_index: int = int(demand.gpu_index)
        self._stop_event = threading.Event()
        self._renew_cancel = CancelToken()
        self._renew_thread: threading.Thread | None = None

        if auto_renew:
            self._renew_thread = threading.Thread(
                target=self._renew_loop,
                name=f"spatial-resource-renew-{self.lease_id}",
                daemon=True,
            )
            self._renew_thread.start()

    @property
    def released(self) -> bool:
        with self._lock:
            return self._released

    def set_retained(self, vram_mib: int = 0, *, ram_mib: int = 0) -> None:
        """Sets the idle retained memory reported when this lease is released."""
        with self._lock:
            self._retained_vram_mib = max(0, int(vram_mib))
            self._retained_ram_mib = max(0, int(ram_mib))

    def _renew_loop(self) -> None:
        while True:
            with self._lock:
                if self._released:
                    return
                interval = max(0.05, (self.ttl_ms / 1000.0) / 3.0)
            if self._stop_event.wait(timeout=interval):
                return
            with self._lock:
                if self._released:
                    return
                ttl_ms = self.ttl_ms
            if self._ctx.is_shutting_down:
                return
            try:
                res = self._ctx.renew_resource(
                    self.lease_id,
                    ttl_ms=ttl_ms,
                    timeout=min(10.0, max(1.0, ttl_ms / 1000.0)),
                    cancel=self._renew_cancel,
                )
            except Exception:
                if self._stop_event.is_set() or self._ctx.is_shutting_down:
                    return
                continue
            with self._lock:
                if not self._released:
                    self.expires_in_ms = res.expires_in_ms
            if not res.ok and res.state == "expired":
                return

    def update(
        self,
        demand: ResourceDemand | None = None,
        *,
        vram_mib: int | None = None,
        already_resident_vram_mib: int | None = None,
        ram_mib: int | None = None,
        cpu_slots: int | None = None,
        gpu_exclusive: bool | None = None,
        label: str | None = None,
        wait_timeout_s: float = 5.0,
        ttl_s: float | None = None,
        viewer_yield: str = "if_needed",
        cancel: CancelToken | None = None,
    ) -> ResourceAcquireResult:
        """Adjusts resource demand on this active lease."""
        with self._lock:
            current = self.demand
            current_ttl_ms = self.ttl_ms
        if demand is None:
            next_demand = ResourceDemand(
                vram_mib=current.vram_mib if vram_mib is None else int(vram_mib),
                already_resident_vram_mib=(
                    current.already_resident_vram_mib
                    if already_resident_vram_mib is None
                    else int(already_resident_vram_mib)
                ),
                ram_mib=current.ram_mib if ram_mib is None else int(ram_mib),
                cpu_slots=current.cpu_slots if cpu_slots is None else int(cpu_slots),
                gpu_exclusive=(
                    current.gpu_exclusive if gpu_exclusive is None else bool(gpu_exclusive)
                ),
                gpu_index=current.gpu_index,
                device=current.device,
            )
        else:
            next_demand = demand
        next_ttl_ms = current_ttl_ms if ttl_s is None else max(1, int(round(ttl_s * 1000.0)))
        params = ResourceUpdateParams(
            lease_id=self.lease_id,
            demand=next_demand,
            label=label,
            wait_timeout_ms=max(0, int(round(wait_timeout_s * 1000.0))),
            ttl_ms=next_ttl_ms,
            viewer_yield=viewer_yield,
        )
        res = self._ctx.update_resource(params, cancel=cancel)
        if res.status == "granted":
            with self._lock:
                self.demand = next_demand
                self._gpu_index = int(next_demand.gpu_index)
                self.granted = res.granted
                self.ttl_ms = next_ttl_ms
                if res.expires_in_ms is not None:
                    self.expires_in_ms = res.expires_in_ms
                self.parallel_with = list(res.parallel_with)
                self.preempted = list(res.preempted)
                self.reclaimed = list(res.reclaimed)
                self.viewer_yielded = bool(res.viewer_yielded)
                self.snapshot = res.snapshot
                self.result = res
        return res

    def renew(self, *, ttl_s: float | None = None) -> ResourceRenewResult:
        """Manually extends this lease TTL."""
        with self._lock:
            ttl_ms = self.ttl_ms if ttl_s is None else max(1, int(round(ttl_s * 1000.0)))
        res = self._ctx.renew_resource(self.lease_id, ttl_ms=ttl_ms)
        with self._lock:
            self.ttl_ms = ttl_ms
            self.expires_in_ms = res.expires_in_ms
        return res

    def release(
        self,
        *,
        retained_vram_mib: int | None = None,
        retained_ram_mib: int | None = None,
    ) -> bool:
        """Idempotently releases this lease and stops background renewal."""
        with self._lock:
            if self._released:
                return False
            self._released = True
            vram = self._retained_vram_mib if retained_vram_mib is None else int(retained_vram_mib)
            ram = self._retained_ram_mib if retained_ram_mib is None else int(retained_ram_mib)
            gpu_index = self._gpu_index
            renew_thread = self._renew_thread
        self._stop_event.set()
        self._renew_cancel.cancel()
        if renew_thread is not None and renew_thread is not threading.current_thread():
            renew_thread.join(timeout=1.0)
        if self._ctx.is_shutting_down:
            return False
        try:
            res = self._ctx.release_resource(
                self.lease_id,
                retained_vram_mib=max(0, vram),
                retained_ram_mib=max(0, ram),
                gpu_index=gpu_index,
            )
            return res.released
        except (RpcError, CancelledError, TimeoutError, OSError):
            return False

    def __enter__(self) -> ResourceLease:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.release()


@dataclass(slots=True)
class _OutboundPacket:
    message: RpcMessage
    attachments: list[tuple[int, int, bytes]] = field(default_factory=list)
    flushed: threading.Event | None = None


@dataclass(slots=True)
class _PendingCall:
    event: threading.Event
    done: bool = False
    result: Any = None
    attachments: MessageAttachments | None = None
    error: Exception | None = None


@dataclass(slots=True)
class _ResourceControlWork:
    req: RpcRequest | None
    note: RpcNotification | None
    token: CancelToken
    attachments: MessageAttachments


@dataclass(slots=True)
class _EnricherRegistration:
    id: str
    handler: Callable[..., Any]
    accepts: list[Accept]
    provides: list[str]
    requires_facets: list[str]
    priority: int
    cache_version: str | None


@dataclass(slots=True)
class _SourceRegistration:
    id: str
    label: str
    handler: Callable[..., Any]
    description: str
    uses_browser_cookies: bool


@dataclass(slots=True)
class _LayoutRegistration:
    id: str
    label: str
    handler: Callable[..., Any]
    score_axis: str


@dataclass(slots=True)
class _ActionRegistration:
    descriptor: ActionDescriptor
    handler: Callable[..., Any]


class PluginContext:
    """Host interaction handle passed into plugin handlers."""

    def __init__(self, runtime: _PluginRuntime) -> None:
        self._runtime = runtime

    @property
    def plugin_id(self) -> str:
        return self._runtime.plugin.plugin_id

    @property
    def alias(self) -> str:
        return self._runtime.plugin.alias

    @property
    def plugin_dir(self) -> Path:
        return self._runtime.plugin.plugin_dir

    @property
    def data_dir(self) -> Path:
        return self._runtime.plugin.data_dir

    @property
    def last_yield_ack(self) -> int:
        return self._runtime.last_yield_ack

    @property
    def host_capabilities(self) -> frozenset[str]:
        return self._runtime.host_capabilities

    def host_supports(self, capability: str) -> bool:
        return capability in self._runtime.host_capabilities

    @property
    def is_shutting_down(self) -> bool:
        return self._runtime.is_shutting_down

    def log(self, level: str, message: str) -> None:
        """Sends a structured ``plugin.log`` notification to the host."""
        self._runtime.send_notification(
            Methods.PLUGIN_LOG,
            {"level": str(level), "message": str(message)},
        )

    def send_activity(
        self,
        *,
        busy_local_gpu: bool = False,
        yield_request: int | None = None,
        local_gpu_shared: bool = False,
        evict_to_mib: int | None = None,
        active_jobs: int = 0,
        message: str | None = None,
        progress: tuple[int, int] | None = None,
        eta_seconds: int | None = None,
        details: Iterable[TaskProgressDetail] = (),
        resource_demand: ResourceDemand | None = None,
    ) -> None:
        """Sends a ``plugin.activity`` notification to the host."""
        notice = PluginActivityNotice(
            busy_local_gpu=busy_local_gpu,
            yield_request=yield_request,
            local_gpu_shared=local_gpu_shared,
            evict_to_mib=evict_to_mib,
            active_jobs=active_jobs,
            message=message,
            progress=progress,
            eta_seconds=eta_seconds,
            details=list(details),
            resource_demand=resource_demand,
        )
        self._runtime.send_notification(Methods.PLUGIN_ACTIVITY, notice.to_dict())

    def send_source_items(
        self,
        ingest_id: int,
        seq: int,
        *,
        items: Iterable[SourceItem | dict[str, Any]] = (),
        removals: Iterable[str] = (),
        progress_message: str | None = None,
        warnings: Iterable[str] = (),
        complete: bool = False,
        cancel: CancelToken | None = None,
    ) -> None:
        """Sends a ``source.items`` batch after acquiring credit from ``source.credit``."""
        self._runtime.acquire_source_credit(ingest_id, cancel=cancel)
        batch = SourceItemsBatchParams(
            ingest_id=ingest_id,
            seq=seq,
            items=list(items),
            removals=list(removals),
            progress_message=progress_message,
            warnings=list(warnings),
            complete=complete,
        )
        self._runtime.send_notification(Methods.SOURCE_ITEMS, batch.to_dict())

    def read_item(
        self,
        item_id: int,
        repr_index: int = 0,
        *,
        max_bytes: int | None = None,
        timeout: float | None = 30.0,
        cancel: CancelToken | None = None,
    ) -> tuple[str, bytes]:
        """Requests item bytes from the host via ``host.read_item``."""
        params: dict[str, Any] = {
            "item_id": int(item_id),
            "repr_index": int(repr_index),
            "max_bytes": int(max_bytes) if max_bytes is not None else None,
        }
        result, attachments = self._runtime.call_host(
            Methods.HOST_READ_ITEM,
            params,
            timeout=timeout,
            cancel=cancel,
        )
        try:
            if not isinstance(result, Mapping):
                raise RpcError(RpcError.INTERNAL_ERROR, "invalid host.read_item response")
            mime = str(result.get("mime", "application/octet-stream"))
            attachment_id = int(result.get("attachment_id", 0))
            payload = attachments.get(attachment_id)
            if payload is None:
                raise RpcError(
                    RpcError.INTERNAL_ERROR,
                    f"missing binary attachment {attachment_id} for host.read_item",
                )
            return mime, payload
        finally:
            attachments.release()

    def call_host(
        self,
        method: str,
        params: Any = None,
        *,
        attachments: list[tuple[int, bytes]] | None = None,
        timeout: float | None = 30.0,
        cancel: CancelToken | None = None,
    ) -> tuple[Any, MessageAttachments]:
        """Sends an arbitrary JSON-RPC request from the plugin to the host."""
        return self._runtime.call_host(
            method,
            params,
            attachments=attachments,
            timeout=timeout,
            cancel=cancel,
        )

    def acquire_resource(
        self,
        params: ResourceAcquireParams,
        *,
        cancel: CancelToken | None = None,
        timeout: float | None = None,
    ) -> ResourceAcquireResult:
        """Requests a dynamic resource lease via ``host.resource_acquire``."""
        effective_timeout = (
            timeout if timeout is not None else max((params.wait_timeout_ms / 1000.0) + 10.0, 30.0)
        )
        result, attachments = self._runtime.call_host(
            Methods.HOST_RESOURCE_ACQUIRE,
            params.to_dict(),
            timeout=effective_timeout,
            cancel=cancel,
            release_on_late_grant=True,
        )
        attachments.release()
        if not isinstance(result, Mapping):
            raise RpcError(RpcError.INTERNAL_ERROR, "invalid host.resource_acquire response")
        return ResourceAcquireResult.from_dict(result)

    def resource_lease(
        self,
        *,
        demand: ResourceDemand | None = None,
        vram_mib: int = 0,
        already_resident_vram_mib: int = 0,
        ram_mib: int = 0,
        cpu_slots: int = 0,
        gpu_exclusive: bool = False,
        gpu_index: int = 0,
        device: str = "local_gpu",
        priority: str = "active",
        yieldable: bool = False,
        label: str | None = None,
        task_id: str | None = None,
        session: int | None = None,
        session_id: str | None = None,
        wait_timeout_s: float = 15.0,
        ttl_s: float = 60.0,
        viewer_yield: str = "if_needed",
        cancel: CancelToken | None = None,
        retained_vram_mib: int = 0,
        retained_ram_mib: int = 0,
        auto_renew: bool = True,
    ) -> ResourceLease:
        """Acquires a managed :class:`ResourceLease` context manager."""
        resolved_demand = (
            demand
            if demand is not None
            else ResourceDemand(
                vram_mib=vram_mib,
                already_resident_vram_mib=already_resident_vram_mib,
                ram_mib=ram_mib,
                cpu_slots=cpu_slots,
                gpu_exclusive=gpu_exclusive,
                gpu_index=gpu_index,
                device=device,
            )
        )
        ttl_ms = max(1, int(round(ttl_s * 1000.0)))
        wait_timeout_ms = max(0, int(round(wait_timeout_s * 1000.0)))
        params = ResourceAcquireParams(
            demand=resolved_demand,
            priority=priority,
            yieldable=yieldable,
            label=label,
            task_id=task_id,
            session=session,
            session_id=session_id,
            wait_timeout_ms=wait_timeout_ms,
            ttl_ms=ttl_ms,
            viewer_yield=viewer_yield,
        )
        result = self.acquire_resource(params, cancel=cancel)
        if result.status != "granted" or not result.lease_id:
            raise ResourceAcquisitionError(result)
        return ResourceLease(
            self,
            result,
            resolved_demand,
            ttl_ms=ttl_ms,
            retained_vram_mib=retained_vram_mib,
            retained_ram_mib=retained_ram_mib,
            auto_renew=auto_renew,
        )

    def update_resource(
        self,
        params: ResourceUpdateParams,
        *,
        cancel: CancelToken | None = None,
        timeout: float | None = None,
    ) -> ResourceAcquireResult:
        """Updates demand on an existing lease via ``host.resource_update``."""
        effective_timeout = (
            timeout if timeout is not None else max((params.wait_timeout_ms / 1000.0) + 10.0, 30.0)
        )
        result, attachments = self._runtime.call_host(
            Methods.HOST_RESOURCE_UPDATE,
            params.to_dict(),
            timeout=effective_timeout,
            cancel=cancel,
        )
        attachments.release()
        if not isinstance(result, Mapping):
            raise RpcError(RpcError.INTERNAL_ERROR, "invalid host.resource_update response")
        return ResourceAcquireResult.from_dict(result)

    def renew_resource(
        self,
        lease_id: str,
        *,
        ttl_ms: int = 60_000,
        timeout: float | None = 15.0,
        cancel: CancelToken | None = None,
    ) -> ResourceRenewResult:
        """Extends a lease TTL via ``host.resource_renew``."""
        params = ResourceRenewParams(lease_id=lease_id, ttl_ms=ttl_ms)
        result, attachments = self._runtime.call_host(
            Methods.HOST_RESOURCE_RENEW,
            params.to_dict(),
            timeout=timeout,
            cancel=cancel,
        )
        attachments.release()
        if not isinstance(result, Mapping):
            raise RpcError(RpcError.INTERNAL_ERROR, "invalid host.resource_renew response")
        return ResourceRenewResult.from_dict(result)

    def release_resource(
        self,
        lease_id: str | None = None,
        *,
        retained_vram_mib: int = 0,
        retained_ram_mib: int = 0,
        gpu_index: int = 0,
        timeout: float | None = 10.0,
    ) -> ResourceReleaseResult:
        """Releases a lease or updates idle retained cache via ``host.resource_release``."""
        params = ResourceReleaseParams(
            lease_id=lease_id,
            retained_vram_mib=retained_vram_mib,
            retained_ram_mib=retained_ram_mib,
            gpu_index=gpu_index,
        )
        result, attachments = self._runtime.call_host(
            Methods.HOST_RESOURCE_RELEASE,
            params.to_dict(),
            timeout=timeout,
        )
        attachments.release()
        if not isinstance(result, Mapping):
            raise RpcError(RpcError.INTERNAL_ERROR, "invalid host.resource_release response")
        return ResourceReleaseResult.from_dict(result)

    def query_resources(
        self,
        demand: ResourceDemand | ResourceQueryParams,
        *,
        priority: str = "active",
        timeout: float | None = 15.0,
    ) -> ResourceQueryResult:
        """Queries live capacity and dry-run admission via ``host.resource_query``."""
        params = (
            demand
            if isinstance(demand, ResourceQueryParams)
            else ResourceQueryParams(demand=demand, priority=priority)
        )
        result, attachments = self._runtime.call_host(
            Methods.HOST_RESOURCE_QUERY,
            params.to_dict(),
            timeout=timeout,
        )
        attachments.release()
        if not isinstance(result, Mapping):
            raise RpcError(RpcError.INTERNAL_ERROR, "invalid host.resource_query response")
        return ResourceQueryResult.from_dict(result)

    def unproject(
        self,
        params: HostUnprojectParams,
        *,
        cancel: CancelToken | None = None,
        timeout: float | None = 30.0,
    ) -> LayoutUnprojectResult:
        """Unprojects a 3D cube coordinate through the active layout via ``host.unproject``."""
        result, attachments = self._runtime.call_host(
            Methods.HOST_UNPROJECT,
            params.to_dict(),
            timeout=timeout,
            cancel=cancel,
        )
        attachments.release()
        if not isinstance(result, Mapping):
            raise RpcError(RpcError.INTERNAL_ERROR, "invalid host.unproject response")
        return LayoutUnprojectResult.from_dict(result)

    def upsert_session_points(
        self,
        params: SessionPointsUpsertParams,
        *,
        cancel: CancelToken | None = None,
        timeout: float | None = 30.0,
    ) -> SessionPointsUpsertResult:
        """Inserts or updates reactive session points via ``host.session_points_upsert``."""
        result, attachments = self._runtime.call_host(
            Methods.HOST_SESSION_POINTS_UPSERT,
            params.to_dict(),
            timeout=timeout,
            cancel=cancel,
        )
        attachments.release()
        if not isinstance(result, Mapping):
            raise RpcError(RpcError.INTERNAL_ERROR, "invalid host.session_points_upsert response")
        return SessionPointsUpsertResult.from_dict(result)

    def promote_session_point(
        self,
        session_id: str,
        local_id: str,
        local_file: str,
        *,
        local_files: Iterable[str] = (),
        facets: Mapping[str, Any] | None = None,
        coord_revision: int | None = None,
        pin_position: bool = False,
        cancel: CancelToken | None = None,
        timeout: float | None = 30.0,
    ) -> SessionPointsUpsertResult:
        """Promotes an existing reactive placeholder to ``ready`` with its output file."""
        point = ReactivePointUpsert(
            local_id=local_id,
            status="ready",
            local_file=local_file,
            local_files=list(local_files),
            facets=dict(facets) if facets else {},
            pin_position=pin_position,
        )
        return self.upsert_session_points(
            SessionPointsUpsertParams(
                session_id=session_id,
                coord_revision=coord_revision,
                points=[point],
            ),
            cancel=cancel,
            timeout=timeout,
        )

    @overload
    def remove_session_points(
        self,
        params: SessionPointsRemoveParams,
        local_ids: None = None,
        *,
        cancel: CancelToken | None = None,
        timeout: float | None = 30.0,
    ) -> SessionPointsRemoveResult: ...

    @overload
    def remove_session_points(
        self,
        params: str,
        local_ids: Iterable[str],
        *,
        cancel: CancelToken | None = None,
        timeout: float | None = 30.0,
    ) -> SessionPointsRemoveResult: ...

    def remove_session_points(
        self,
        params: SessionPointsRemoveParams | str,
        local_ids: Iterable[str] | None = None,
        *,
        cancel: CancelToken | None = None,
        timeout: float | None = 30.0,
    ) -> SessionPointsRemoveResult:
        """Removes reactive placeholders via ``host.session_points_remove``."""
        req = (
            params
            if isinstance(params, SessionPointsRemoveParams)
            else SessionPointsRemoveParams(session_id=params, local_ids=list(local_ids or ()))
        )
        result, attachments = self._runtime.call_host(
            Methods.HOST_SESSION_POINTS_REMOVE,
            req.to_dict(),
            timeout=timeout,
            cancel=cancel,
        )
        attachments.release()
        if not isinstance(result, Mapping):
            raise RpcError(RpcError.INTERNAL_ERROR, "invalid host.session_points_remove response")
        return SessionPointsRemoveResult.from_dict(result)

    def ensure_local_source(
        self,
        params: EnsureLocalSourceParams,
        *,
        cancel: CancelToken | None = None,
        timeout: float | None = 75.0,
    ) -> EnsureLocalSourceResult:
        """Ensures a local folder is watched via ``host.ensure_local_source``."""
        result, attachments = self._runtime.call_host(
            Methods.HOST_ENSURE_LOCAL_SOURCE,
            params.to_dict(),
            timeout=timeout,
            cancel=cancel,
        )
        attachments.release()
        if not isinstance(result, Mapping):
            raise RpcError(RpcError.INTERNAL_ERROR, "invalid host.ensure_local_source response")
        return EnsureLocalSourceResult.from_dict(result)

    @overload
    def update_reactive_panel(
        self,
        params: ReactivePanelUpdateParams,
        state: None = None,
    ) -> None: ...

    @overload
    def update_reactive_panel(
        self,
        params: str,
        state: ReactivePanelState,
    ) -> None: ...

    def update_reactive_panel(
        self,
        params: ReactivePanelUpdateParams | str,
        state: ReactivePanelState | None = None,
    ) -> None:
        """Pushes an asynchronous reactive panel update via ``host.reactive_panel_update``."""
        payload = (
            params
            if isinstance(params, ReactivePanelUpdateParams)
            else ReactivePanelUpdateParams.from_panel_state(
                params, state if state is not None else ReactivePanelState()
            )
        )
        self._runtime.send_notification(Methods.HOST_REACTIVE_PANEL_UPDATE, payload.to_dict())

    def publish_channel(
        self,
        session_id: str,
        channel: str,
        payload: Mapping[str, Any],
        *,
        cancel: CancelToken | None = None,
        timeout: float | None = 30.0,
    ) -> ChannelPublishResult:
        """Publishes a plugin-namespaced metadata event via ``host.channel_publish``."""
        params = ChannelPublishParams(
            session_id=session_id,
            channel=channel,
            payload=dict(payload),
        )
        result, attachments = self._runtime.call_host(
            Methods.HOST_CHANNEL_PUBLISH,
            params.to_dict(),
            timeout=timeout,
            cancel=cancel,
        )
        attachments.release()
        if not isinstance(result, Mapping):
            raise RpcError(RpcError.INTERNAL_ERROR, "invalid host.channel_publish response")
        return ChannelPublishResult.from_dict(result)


def _invoke_handler(
    fn: Callable[..., Any],
    primary: Any,
    *,
    has_primary: bool,
    ctx: PluginContext,
    cancel: CancelToken,
    attachments: MessageAttachments,
) -> Any:
    """Invokes a handler while flexibly injecting ``ctx``, ``cancel``, and ``attachments``."""
    sig = inspect.signature(fn)
    params = list(sig.parameters.values())

    positional_args: list[Any] = []
    keyword_args: dict[str, Any] = {}
    has_var_positional = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
    has_var_keyword = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)

    known_named: dict[str, Any] = {
        "ctx": ctx,
        "context": ctx,
        "cancel": cancel,
        "cancel_token": cancel,
        "attachments": attachments,
    }

    primary_consumed = not has_primary
    positional_non_named_index = 0

    for param in params:
        if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue
        name = param.name
        if param.kind == inspect.Parameter.KEYWORD_ONLY:
            if name in known_named:
                keyword_args[name] = known_named[name]
            continue

        if name in known_named:
            positional_args.append(known_named[name])
            continue

        if not primary_consumed:
            positional_args.append(primary)
            primary_consumed = True
            positional_non_named_index += 1
        elif positional_non_named_index == 1:
            positional_args.append(ctx)
            positional_non_named_index += 1
        elif positional_non_named_index == 2:
            positional_args.append(cancel)
            positional_non_named_index += 1

    if not primary_consumed and has_var_positional:
        positional_args.append(primary)
    if has_var_keyword:
        for key in ("ctx", "cancel"):
            if key not in keyword_args:
                keyword_args[key] = known_named[key]

    return fn(*positional_args, **keyword_args)


def _load_manifest_metadata(plugin_dir: Path) -> dict[str, Any]:
    manifest_path = plugin_dir / "spatial-plugin.toml"
    if not manifest_path.is_file():
        return {}
    try:
        with manifest_path.open("rb") as fh:
            data = tomllib.load(fh)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


class Plugin:
    """Declarative out-of-process plugin host server."""

    def __init__(
        self,
        *,
        plugin_id: str | None = None,
        alias: str | None = None,
        version: str | None = None,
        plugin_dir: Path | str | None = None,
        data_dir: Path | str | None = None,
        cache_version: str | None = None,
        capabilities: Iterable[str] | None = None,
        memory_budget_bytes: int = DEFAULT_PLUGIN_MEMORY_BUDGET,
        max_workers: int = 8,
    ) -> None:
        resolved_dir = Path(
            plugin_dir
            if plugin_dir is not None
            else os.environ.get(ENV_PLUGIN_DIR, str(Path.cwd()))
        )
        manifest = _load_manifest_metadata(resolved_dir)

        env_id = os.environ.get(ENV_PLUGIN_ID, "").strip()
        env_alias = os.environ.get(ENV_PLUGIN_ALIAS, "").strip()
        env_data = os.environ.get(ENV_DATA_DIR, "").strip()

        manifest_id = str(manifest.get("id", "")).strip()
        manifest_version = str(manifest.get("version", "")).strip()
        manifest_cache = manifest.get("cache_version")

        self.plugin_dir: Path = resolved_dir
        self.data_dir: Path = (
            Path(data_dir) if data_dir is not None else Path(env_data or str(resolved_dir))
        )
        self.plugin_id: str = plugin_id or env_id or manifest_id or "plugin"
        self.alias: str = alias or env_alias or manifest_id or self.plugin_id
        self.version: str = version or manifest_version or "0.1.0"
        self.cache_version: str | None = (
            cache_version
            if cache_version is not None
            else (str(manifest_cache) if manifest_cache is not None else None)
        )
        self._extra_capabilities: list[str] = list(capabilities) if capabilities else []
        self._memory_budget_bytes = memory_budget_bytes
        self._max_workers = max(1, int(max_workers))

        self._enrichers: dict[str, _EnricherRegistration] = {}
        self._sources: dict[str, _SourceRegistration] = {}
        self._layouts: dict[str, _LayoutRegistration] = {}
        self._layout_unproject_handlers: dict[str, Callable[..., Any]] = {}
        self._default_layout_unproject_handler: Callable[..., Any] | None = None
        self._actions: dict[str, _ActionRegistration] = {}
        self._custom_methods: dict[str, Callable[..., Any]] = {}

        self._configure_handler: Callable[..., Any] | None = None
        self._health_handler: Callable[..., Any] | None = None
        self._shutdown_handler: Callable[..., Any] | None = None
        self._teardown_hooks: list[Callable[..., Any]] = []
        self._config_panel_handler: Callable[..., Any] | None = None
        self._resource_pause_handler: Callable[..., Any] | None = None
        self._resource_reclaim_handler: Callable[..., Any] | None = None
        self._resource_resume_handler: Callable[..., Any] | None = None
        self._reactive_session_open_handler: Callable[..., Any] | None = None
        self._reactive_controls_handler: Callable[..., Any] | None = None
        self._reactive_viewport_event_handler: Callable[..., Any] | None = None
        self._reactive_task_control_handler: Callable[..., Any] | None = None
        self._reactive_session_close_handler: Callable[..., Any] | None = None
        self._channel_event_handler: Callable[..., Any] | None = None
        self._source_schema_handler: Callable[..., Any] | None = None
        self._source_validate_handler: Callable[..., Any] | None = None
        self._media_resolve_stream_handler: Callable[..., Any] | None = None
        self._media_download_handler: Callable[..., Any] | None = None
        self._media_fetch_handler: Callable[..., Any] | None = None
        self._action_state_handler: Callable[..., Any] | None = None
        self._action_cancel_handler: Callable[..., Any] | None = None

    # ------------------------------------------------------------------
    # Decorators
    # ------------------------------------------------------------------

    def enricher(
        self,
        enricher_id: str,
        *,
        accepts: Iterable[Accept] = (),
        provides: Iterable[str] = (),
        requires_facets: Iterable[str] = (),
        priority: int = 0,
        cache_version: str | None = None,
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """Registers an ``enrich.batch`` handler for ``enricher_id``."""

        def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            self._enrichers[enricher_id] = _EnricherRegistration(
                id=enricher_id,
                handler=fn,
                accepts=list(accepts),
                provides=list(provides),
                requires_facets=list(requires_facets),
                priority=priority,
                cache_version=cache_version,
            )
            if cache_version is not None and self.cache_version is None:
                self.cache_version = cache_version
            return fn

        return decorator

    def source(
        self,
        source_id: str,
        *,
        label: str | None = None,
        description: str = "",
        uses_browser_cookies: bool = False,
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """Registers a ``source.ingest`` handler."""

        def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            self._sources[source_id] = _SourceRegistration(
                id=source_id,
                label=label or source_id,
                handler=fn,
                description=description,
                uses_browser_cookies=uses_browser_cookies,
            )
            return fn

        return decorator

    def source_schema(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        """Registers a ``source.schema`` handler."""
        self._source_schema_handler = fn
        return fn

    def source_validate(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        """Registers a ``source.validate`` handler."""
        self._source_validate_handler = fn
        return fn

    def layout(
        self,
        layout_id: str,
        *,
        label: str | None = None,
        score_axis: str = "z_override",
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """Registers a ``layout.project`` handler for ``layout_id``."""

        def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            self._layouts[layout_id] = _LayoutRegistration(
                id=layout_id,
                label=label or layout_id,
                handler=fn,
                score_axis=score_axis,
            )
            return fn

        return decorator

    def action(
        self,
        action_id: str,
        *,
        label: str | None = None,
        section: str = "",
        kind: str = "action",
        scope: str = "single_billboard",
        when: Mapping[str, Any] | None = None,
        effects: Iterable[str] = (),
        dynamic_state: bool = False,
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """Registers an ``action.execute`` handler and advertises it in ``action.list``."""

        def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            desc = ActionDescriptor(
                id=action_id,
                plugin_id=self.plugin_id,
                label=label or action_id,
                section=section,
                kind=kind,
                scope=scope,
                when=dict(when) if when is not None else {"op": "always"},
                effects=list(effects),
                dynamic_state=dynamic_state,
            )
            self._actions[action_id] = _ActionRegistration(descriptor=desc, handler=fn)
            return fn

        return decorator

    def action_state(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        """Registers an ``action.state`` handler."""
        self._action_state_handler = fn
        return fn

    def action_cancel(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        """Registers an ``action.cancel`` handler."""
        self._action_cancel_handler = fn
        return fn

    def configure(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        """Registers a ``plugin.configure`` handler."""
        self._configure_handler = fn
        return fn

    def health(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        """Registers a ``plugin.health`` handler."""
        self._health_handler = fn
        return fn

    def shutdown(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        """Registers a ``plugin.shutdown`` hook (also invoked once on transport EOF)."""
        self._shutdown_handler = fn
        return fn

    def teardown(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        """Registers an idempotent teardown hook run on ``plugin.shutdown`` or transport EOF."""
        self._teardown_hooks.append(fn)
        return fn

    def add_teardown_hook(self, fn: Callable[..., Any]) -> None:
        """Registers an idempotent teardown hook run on ``plugin.shutdown`` or transport EOF."""
        self._teardown_hooks.append(fn)

    def config_panel(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        """Registers a ``plugin.config_panel`` handler and advertises ``config_panel``."""
        self._config_panel_handler = fn
        return fn

    def resource_pause(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        """Registers a ``plugin.resource_pause`` handler and advertises ``resource_pause``."""
        self._resource_pause_handler = fn
        return fn

    def resource_reclaim(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        """Registers a ``plugin.resource_reclaim`` handler and advertises ``resource_reclaim``."""
        self._resource_reclaim_handler = fn
        return fn

    def resource_resume(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        """Registers a ``plugin.resource_resume`` notification handler."""
        self._resource_resume_handler = fn
        return fn

    @overload
    def layout_unproject(self, target: Callable[..., Any]) -> Callable[..., Any]: ...

    @overload
    def layout_unproject(
        self, target: str | None = None
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]: ...

    def layout_unproject(
        self, target: str | Callable[..., Any] | None = None
    ) -> Callable[..., Any]:
        """Registers a ``layout.unproject`` handler and advertises ``layout_unproject``."""
        if callable(target):
            self._default_layout_unproject_handler = target
            return target

        def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            if target is None:
                self._default_layout_unproject_handler = fn
            else:
                self._layout_unproject_handlers[target] = fn
            return fn

        return decorator

    def reactive_session_open(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        """Registers a ``reactive.session_open`` handler and advertises ``reactive``."""
        self._reactive_session_open_handler = fn
        return fn

    def reactive_controls(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        """Registers a ``reactive.controls`` handler and advertises ``reactive``."""
        self._reactive_controls_handler = fn
        return fn

    def reactive_viewport_event(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        """Registers a ``reactive.viewport_event`` handler and advertises ``reactive``."""
        self._reactive_viewport_event_handler = fn
        return fn

    def reactive_task_control(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        """Registers a ``reactive.task_control`` handler and advertises ``reactive``."""
        self._reactive_task_control_handler = fn
        return fn

    def reactive_session_close(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        """Registers a ``reactive.session_close`` handler and advertises ``reactive``."""
        self._reactive_session_close_handler = fn
        return fn

    def channel_event(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        """Registers a ``plugin.channel_event`` handler and advertises ``channels``."""
        self._channel_event_handler = fn
        return fn

    def media_resolve_stream(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        """Registers a ``media.resolve_stream`` handler."""
        self._media_resolve_stream_handler = fn
        return fn

    def media_download(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        """Registers a ``media.download`` handler."""
        self._media_download_handler = fn
        return fn

    def media_fetch(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        """Registers a ``media.fetch`` handler."""
        self._media_fetch_handler = fn
        return fn

    def method(self, name: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """Registers a custom JSON-RPC method handler (e.g. ``legacy_axes``)."""

        def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            self._custom_methods[name] = fn
            return fn

        return decorator

    # ------------------------------------------------------------------
    # Capabilities & lifecycle
    # ------------------------------------------------------------------

    def declared_capabilities(self) -> list[str]:
        caps: list[str] = []
        if self._sources or self._source_schema_handler is not None:
            caps.append("source")
        if self._enrichers:
            caps.append("enricher")
        if self._layouts:
            caps.append("layout")
        if self._actions:
            caps.append("action")
        if self._resource_pause_handler is not None:
            caps.append("resource_pause")
        if self._resource_reclaim_handler is not None:
            caps.append("resource_reclaim")
        if self._layout_unproject_handlers or self._default_layout_unproject_handler is not None:
            caps.append("layout_unproject")
        if any(
            handler is not None
            for handler in (
                self._reactive_session_open_handler,
                self._reactive_controls_handler,
                self._reactive_viewport_event_handler,
                self._reactive_task_control_handler,
                self._reactive_session_close_handler,
            )
        ):
            caps.append("reactive")
        if self._config_panel_handler is not None:
            caps.append("config_panel")
        if self._channel_event_handler is not None:
            caps.append("channels")
        for extra in self._extra_capabilities:
            if extra not in caps:
                caps.append(extra)
        return caps

    def run(self, env: Mapping[str, str] | None = None) -> None:
        """Connects to the host transport and serves RPC requests until shutdown/EOF."""
        transport = open_host_transport(env)
        try:
            self.run_transport(transport)
        finally:
            transport.close()

    def run_transport(self, transport: Transport) -> None:
        """Runs the RPC server loop over an already-opened :class:`Transport`."""
        runtime = _PluginRuntime(
            plugin=self,
            transport=transport,
            budget=MemoryBudget(self._memory_budget_bytes),
            max_workers=self._max_workers,
        )
        runtime.run()


class _PluginRuntime:
    """Internal connection state with dedicated reader, writer, and worker pool."""

    def __init__(
        self,
        *,
        plugin: Plugin,
        transport: Transport,
        budget: MemoryBudget,
        max_workers: int,
    ) -> None:
        self.plugin = plugin
        self._transport = transport
        self._budget = budget
        self._attachments = AttachmentMap()
        self._outbound: queue.Queue[_OutboundPacket | None] = queue.Queue()
        self._shutdown_event = threading.Event()

        self._lock = threading.Lock()
        self._active_cancels: dict[RpcId, CancelToken] = {}
        self._active_action_jobs: dict[str, CancelToken] = {}
        self._next_host_req_id: int = 1
        self._pending_calls: dict[int, _PendingCall] = {}
        self._abandoned_acquire_reqs: OrderedDict[int, bool] = OrderedDict()
        self._last_yield_ack: int = 0
        self._host_capabilities: frozenset[str] = frozenset()
        self._teardown_called: bool = False
        self._last_resource_seq: int = 0

        self._credit_cond = threading.Condition()
        self._credits: dict[int, int] = {}

        self._ctx = PluginContext(self)
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="spatial-plugin-worker",
        )
        self._resource_control_queue: queue.Queue[_ResourceControlWork | None] = queue.Queue()
        self._resource_control_thread = threading.Thread(
            target=self._resource_control_loop,
            name="spatial-plugin-resource-control",
            daemon=True,
        )
        self._writer_thread = threading.Thread(
            target=self._writer_loop,
            name="spatial-plugin-writer",
            daemon=True,
        )

    @property
    def last_yield_ack(self) -> int:
        with self._lock:
            return self._last_yield_ack

    @property
    def host_capabilities(self) -> frozenset[str]:
        with self._lock:
            return self._host_capabilities

    @property
    def is_shutting_down(self) -> bool:
        return self._shutdown_event.is_set()

    def run(self) -> None:
        self._writer_thread.start()
        self._resource_control_thread.start()
        try:
            while not self._shutdown_event.is_set():
                try:
                    frame = read_frame(self._transport, budget=self._budget)
                except FrameError as exc:
                    print(f"[spatial-plugin] frame error: {exc}", file=sys.stderr, flush=True)
                    break
                except OSError:
                    break

                if frame is None:
                    break

                self._handle_frame(frame)
        finally:
            with self._lock:
                self._shutdown_event.set()
            self._cancel_all_inflight()
            self._fail_all_pending_calls("transport closed")
            with self._credit_cond:
                self._credit_cond.notify_all()
            self._run_teardown_once(raise_on_shutdown_error=False)
            self._resource_control_queue.put(None)
            self._resource_control_thread.join(timeout=5.0)
            self._executor.shutdown(wait=True, cancel_futures=True)
            self._outbound.put(None)
            self._writer_thread.join(timeout=5.0)
            self._attachments.clear()

    def _run_teardown_once(self, *, raise_on_shutdown_error: bool) -> None:
        with self._lock:
            if self._teardown_called:
                return
            self._teardown_called = True
        shutdown_err: Exception | None = None
        if self.plugin._shutdown_handler is not None:
            try:
                _invoke_handler(
                    self.plugin._shutdown_handler,
                    None,
                    has_primary=False,
                    ctx=self._ctx,
                    cancel=CancelToken(),
                    attachments=MessageAttachments(),
                )
            except Exception as exc:
                shutdown_err = exc
                if not raise_on_shutdown_error:
                    print(
                        f"[spatial-plugin] shutdown hook error: {exc}", file=sys.stderr, flush=True
                    )
        for hook in list(self.plugin._teardown_hooks):
            try:
                _invoke_handler(
                    hook,
                    None,
                    has_primary=False,
                    ctx=self._ctx,
                    cancel=CancelToken(),
                    attachments=MessageAttachments(),
                )
            except Exception as exc:
                print(f"[spatial-plugin] teardown hook error: {exc}", file=sys.stderr, flush=True)
        if raise_on_shutdown_error and shutdown_err is not None:
            raise shutdown_err

    def _resource_control_loop(self) -> None:
        while True:
            work = self._resource_control_queue.get()
            if work is None:
                return
            if self._shutdown_event.is_set():
                work.attachments.release()
                if work.req is not None:
                    with self._lock:
                        self._active_cancels.pop(work.req.id, None)
                continue
            if work.token.is_cancelled:
                work.attachments.release()
                if work.req is not None:
                    with self._lock:
                        self._active_cancels.pop(work.req.id, None)
                    self._enqueue(
                        RpcResponse.err(
                            work.req.id,
                            RpcError(RpcError.CANCELLED, "request cancelled"),
                        )
                    )
                continue
            try:
                if work.req is not None:
                    self._run_resource_control_request(work.req, work.token, work.attachments)
                elif work.note is not None:
                    work.attachments.release()
                    self._run_resource_resume_notification(work.note)
            except Exception as exc:
                print(
                    f"[spatial-plugin] resource control loop error: {exc}",
                    file=sys.stderr,
                    flush=True,
                )

    def _run_resource_control_request(
        self,
        req: RpcRequest,
        token: CancelToken,
        attachments: MessageAttachments,
    ) -> None:
        raw_params = req.params if isinstance(req.params, Mapping) else {}
        try:
            if req.method == Methods.PLUGIN_RESOURCE_PAUSE:
                params = ResourcePauseParams.from_dict(raw_params)
                if params.seq > 0:
                    self._last_resource_seq = max(self._last_resource_seq, params.seq)
                if self.plugin._resource_pause_handler is None:
                    raise RpcError(
                        RpcError.METHOD_NOT_FOUND,
                        f"method not implemented: {req.method}",
                    )
                res = _invoke_handler(
                    self.plugin._resource_pause_handler,
                    params,
                    has_primary=True,
                    ctx=self._ctx,
                    cancel=token,
                    attachments=attachments,
                )
                if isinstance(res, ResourcePauseResult):
                    payload = res.to_dict()
                elif isinstance(res, dict):
                    payload = res
                else:
                    payload = ResourcePauseResult(paused=bool(res)).to_dict()
            elif req.method == Methods.PLUGIN_RESOURCE_RECLAIM:
                reclaim_params = ResourceReclaimParams.from_dict(raw_params)
                if self.plugin._resource_reclaim_handler is None:
                    raise RpcError(
                        RpcError.METHOD_NOT_FOUND,
                        f"method not implemented: {req.method}",
                    )
                res = _invoke_handler(
                    self.plugin._resource_reclaim_handler,
                    reclaim_params,
                    has_primary=True,
                    ctx=self._ctx,
                    cancel=token,
                    attachments=attachments,
                )
                if isinstance(res, ResourceReclaimResult):
                    payload = res.to_dict()
                elif isinstance(res, dict):
                    payload = res
                else:
                    payload = ResourceReclaimResult().to_dict()
            else:
                raise RpcError(RpcError.METHOD_NOT_FOUND, f"unknown method: {req.method}")

            if token.is_cancelled:
                self._enqueue(
                    RpcResponse.err(req.id, RpcError(RpcError.CANCELLED, "request cancelled"))
                )
            else:
                self._enqueue(RpcResponse.ok(req.id, payload))
        except CancelledError as exc:
            self._enqueue(
                RpcResponse.err(
                    req.id,
                    RpcError(RpcError.CANCELLED, str(exc) or "request cancelled"),
                )
            )
        except RpcError as exc:
            self._enqueue(RpcResponse.err(req.id, exc))
        except Exception as exc:
            self._enqueue(RpcResponse.err(req.id, RpcError(RpcError.INTERNAL_ERROR, str(exc))))
        finally:
            attachments.release()
            with self._lock:
                self._active_cancels.pop(req.id, None)

    def _run_resource_resume_notification(self, note: RpcNotification) -> None:
        raw_params = note.params if isinstance(note.params, Mapping) else {}
        try:
            params = ResourceResumeParams.from_dict(raw_params)
            if params.seq > 0 and params.seq < self._last_resource_seq:
                return
            if params.seq > 0:
                self._last_resource_seq = max(self._last_resource_seq, params.seq)
            if self.plugin._resource_resume_handler is None:
                return
            _invoke_handler(
                self.plugin._resource_resume_handler,
                params,
                has_primary=True,
                ctx=self._ctx,
                cancel=CancelToken(),
                attachments=MessageAttachments(),
            )
        except Exception as exc:
            print(f"[spatial-plugin] resource_resume error: {exc}", file=sys.stderr, flush=True)

    def _writer_loop(self) -> None:
        while True:
            packet = self._outbound.get()
            if packet is None:
                return
            try:
                for msg_id, attachment_id, data in packet.attachments:
                    write_binary_attachment(self._transport, msg_id, attachment_id, data)
                write_json_rpc(self._transport, packet.message)
            except OSError:
                with self._lock:
                    self._shutdown_event.set()
            finally:
                if packet.flushed is not None:
                    packet.flushed.set()

    def _enqueue(
        self,
        message: RpcMessage,
        *,
        attachments: list[tuple[int, int, bytes]] | None = None,
        wait_flush: bool = False,
    ) -> None:
        flushed = threading.Event() if wait_flush else None
        self._outbound.put(
            _OutboundPacket(
                message=message,
                attachments=attachments or [],
                flushed=flushed,
            )
        )
        if flushed is not None:
            flushed.wait(timeout=5.0)

    def send_notification(self, method: str, params: Any) -> None:
        self._enqueue(RpcNotification(method=method, params=params))

    def _fire_and_forget_release(self, lease_id: str) -> None:
        with self._lock:
            if self._shutdown_event.is_set():
                return
            req_id = self._next_host_req_id
            self._next_host_req_id += 1
        self._enqueue(
            RpcRequest(
                id=req_id,
                method=Methods.HOST_RESOURCE_RELEASE,
                params=ResourceReleaseParams(lease_id=lease_id).to_dict(),
            )
        )

    def call_host(
        self,
        method: str,
        params: Any = None,
        *,
        attachments: list[tuple[int, bytes]] | None = None,
        timeout: float | None = 30.0,
        cancel: CancelToken | None = None,
        release_on_late_grant: bool = False,
    ) -> tuple[Any, MessageAttachments]:
        if cancel is not None and cancel.is_cancelled:
            raise CancelledError("host call cancelled")

        track_late_grant = release_on_late_grant or method == Methods.HOST_RESOURCE_ACQUIRE
        with self._lock:
            if self._shutdown_event.is_set():
                raise RpcError(RpcError.INTERNAL_ERROR, "plugin shutting down")
            req_id = self._next_host_req_id
            self._next_host_req_id += 1
            pending = _PendingCall(event=threading.Event())
            self._pending_calls[req_id] = pending

        cancelled_locally = threading.Event()
        sent = False

        def _on_cancel() -> None:
            cancelled_locally.set()
            pending.event.set()

        if cancel is not None:
            cancel.on_cancel(_on_cancel)
        try:
            if not cancelled_locally.is_set():
                wire_attachments = [
                    (req_id, att_id, payload) for att_id, payload in (attachments or [])
                ]
                self._enqueue(
                    RpcRequest(id=req_id, method=method, params=params),
                    attachments=wire_attachments,
                )
                sent = True
                pending.event.wait(timeout=timeout)
        finally:
            if cancel is not None:
                cancel.off_cancel(_on_cancel)

        pending_was_done = False
        late_lease_id: str | None = None
        shutting_down = False
        with self._lock:
            if pending.done:
                pending_was_done = True
                res_val = pending.result
                res_att = pending.attachments
                res_err = pending.error
                if cancelled_locally.is_set():
                    if res_att is not None:
                        res_att.release()
                    if (
                        track_late_grant
                        and res_err is None
                        and isinstance(res_val, Mapping)
                        and res_val.get("status") == "granted"
                        and res_val.get("lease_id")
                    ):
                        late_lease_id = str(res_val["lease_id"])
                else:
                    if res_err is not None:
                        if res_att is not None:
                            res_att.release()
                        raise res_err
                    return res_val, (res_att if res_att is not None else MessageAttachments())
            else:
                self._pending_calls.pop(req_id, None)
                if sent and track_late_grant:
                    self._abandoned_acquire_reqs[req_id] = True
                    while len(self._abandoned_acquire_reqs) > _MAX_ABANDONED_ACQUIRE_REQS:
                        self._abandoned_acquire_reqs.popitem(last=False)
                shutting_down = self._shutdown_event.is_set()

        if pending_was_done:
            if late_lease_id is not None:
                self._fire_and_forget_release(late_lease_id)
            raise CancelledError("host request cancelled")

        self._attachments.discard_message(req_id)
        if sent and not shutting_down:
            self.send_notification(
                Methods.CANCEL_REQUEST,
                CancelParams(request_id=req_id).to_dict(),
            )
        if cancelled_locally.is_set():
            raise CancelledError("host request cancelled")
        raise TimeoutError(f"host request {method} timed out after {timeout}s")

    def acquire_source_credit(self, ingest_id: int, *, cancel: CancelToken | None = None) -> None:
        def _wake() -> None:
            with self._credit_cond:
                self._credit_cond.notify_all()

        if cancel is not None:
            cancel.on_cancel(_wake)

        try:
            with self._credit_cond:
                while self._credits.get(ingest_id, 0) <= 0:
                    if cancel is not None and cancel.is_cancelled:
                        raise CancelledError("source ingest cancelled while waiting for credit")
                    if self._shutdown_event.is_set():
                        raise CancelledError("plugin shutting down")
                    self._credit_cond.wait(timeout=0.5)
                self._credits[ingest_id] -= 1
        finally:
            if cancel is not None:
                cancel.off_cancel(_wake)

    def _add_source_credit(self, ingest_id: int, credits: int) -> None:
        with self._credit_cond:
            self._credits[ingest_id] = self._credits.get(ingest_id, 0) + max(0, credits)
            self._credit_cond.notify_all()

    def _init_source_credit(self, ingest_id: int, credit_window: int) -> None:
        with self._credit_cond:
            self._credits[ingest_id] = self._credits.get(ingest_id, 0) + max(0, credit_window)
            self._credit_cond.notify_all()

    def _handle_frame(self, frame: Frame) -> None:
        if frame.kind == FrameKind.BINARY_ATTACHMENT:
            try:
                header, raw = frame.decode_attachment()
            except FrameError:
                frame.release()
                return
            reservation = frame.reservation
            frame.reservation = None
            self._attachments.put(header.msg_id, header.attachment_id, raw, reservation)
            return

        try:
            msg = frame.decode_json_rpc()
        except FrameError as exc:
            print(f"[spatial-plugin] invalid JSON-RPC frame: {exc}", file=sys.stderr, flush=True)
            return
        finally:
            frame.release()

        if isinstance(msg, RpcResponse):
            self._handle_response(msg)
        elif isinstance(msg, RpcNotification):
            self._handle_notification(msg)
        elif isinstance(msg, RpcRequest):
            self._handle_request(msg)

    def _handle_response(self, resp: RpcResponse) -> None:
        numeric_id = rpc_id_as_u64(resp.id)
        attachments = (
            self._attachments.pop_message(numeric_id)
            if numeric_id is not None
            else MessageAttachments()
        )
        was_abandoned = False
        with self._lock:
            pending = self._pending_calls.pop(numeric_id, None) if numeric_id is not None else None
            if pending is not None:
                pending.done = True
                if resp.error is not None:
                    pending.error = resp.error
                else:
                    pending.result = resp.result
                    pending.attachments = attachments
                pending.event.set()
            elif numeric_id is not None:
                was_abandoned = self._abandoned_acquire_reqs.pop(numeric_id, False)

        if pending is not None:
            if resp.error is not None:
                attachments.release()
            return

        attachments.release()
        if (
            was_abandoned
            and resp.error is None
            and isinstance(resp.result, Mapping)
            and resp.result.get("status") == "granted"
            and resp.result.get("lease_id")
        ):
            self._fire_and_forget_release(str(resp.result["lease_id"]))

    def _handle_notification(self, note: RpcNotification) -> None:
        params = note.params if isinstance(note.params, Mapping) else {}
        if note.method == Methods.CANCEL_REQUEST:
            try:
                cancel_params = CancelParams.from_dict(dict(params))
            except FrameError:
                return
            self._cancel_request(cancel_params.request_id)
        elif note.method == Methods.SOURCE_CREDIT:
            try:
                ingest_id = int(params.get("ingest_id", 0))
                credits = int(params.get("credits", 0))
            except (TypeError, ValueError):
                return
            self._add_source_credit(ingest_id, credits)
        elif note.method == Methods.HOST_YIELD_ACK:
            try:
                seq = int(params.get("seq", 0))
            except (TypeError, ValueError):
                return
            with self._lock:
                self._last_yield_ack = max(self._last_yield_ack, seq)
        elif note.method == Methods.PLUGIN_RESOURCE_RESUME:
            self._resource_control_queue.put(
                _ResourceControlWork(
                    req=None,
                    note=note,
                    token=CancelToken(),
                    attachments=MessageAttachments(),
                )
            )
        elif note.method == Methods.REACTIVE_SESSION_CLOSE:
            if self.plugin._reactive_session_close_handler is not None:
                try:
                    close_params = ReactiveSessionCloseParams.from_dict(params)
                except (KeyError, TypeError, ValueError):
                    return
                self._executor.submit(
                    self._run_custom_notification,
                    self.plugin._reactive_session_close_handler,
                    close_params,
                    CancelToken(),
                )
        elif note.method == Methods.PLUGIN_CHANNEL_EVENT:
            if self.plugin._channel_event_handler is not None:
                try:
                    channel_params = ChannelEventParams.from_dict(params)
                except (KeyError, TypeError, ValueError):
                    return
                self._executor.submit(
                    self._run_custom_notification,
                    self.plugin._channel_event_handler,
                    channel_params,
                    CancelToken(),
                )
        elif note.method == Methods.PLUGIN_HEARTBEAT:
            return
        elif note.method in self.plugin._custom_methods:
            fn = self.plugin._custom_methods[note.method]
            token = CancelToken()
            self._executor.submit(
                self._run_custom_notification,
                fn,
                note.params,
                token,
            )

    def _run_custom_notification(
        self,
        fn: Callable[..., Any],
        params: Any,
        token: CancelToken,
    ) -> None:
        try:
            _invoke_handler(
                fn,
                params,
                has_primary=True,
                ctx=self._ctx,
                cancel=token,
                attachments=MessageAttachments(),
            )
        except Exception as exc:
            print(f"[spatial-plugin] notification error: {exc}", file=sys.stderr, flush=True)

    def _handle_request(self, req: RpcRequest) -> None:
        # Heartbeat is answered directly on the I/O reader thread so busy workers never delay it.
        if req.method == Methods.PLUGIN_HEARTBEAT:
            self._enqueue(RpcResponse.ok(req.id, {"ok": True}))
            return

        numeric_id = rpc_id_as_u64(req.id)
        attachments = (
            self._attachments.pop_message(numeric_id)
            if numeric_id is not None
            else MessageAttachments()
        )

        # Shutdown runs synchronously on the reader path so the response is guaranteed flushed.
        # Mark shutdown and fail all pending host calls BEFORE invoking shutdown/teardown hooks
        # so worker threads blocked in call_host wake up instead of deadlocking the reader thread.
        if req.method == Methods.PLUGIN_SHUTDOWN:
            attachments.release()
            with self._lock:
                self._shutdown_event.set()
            self._cancel_all_inflight()
            self._fail_all_pending_calls("plugin shutting down")
            with self._credit_cond:
                self._credit_cond.notify_all()
            try:
                self._run_teardown_once(raise_on_shutdown_error=True)
            except Exception as exc:
                self._enqueue(
                    RpcResponse.err(req.id, RpcError(RpcError.INTERNAL_ERROR, str(exc))),
                    wait_flush=True,
                )
                return
            self._enqueue(RpcResponse.ok(req.id, {}), wait_flush=True)
            return

        token = CancelToken()
        with self._lock:
            self._active_cancels[req.id] = token

        # Resource preemption/reclaim run on the dedicated control thread outside self._executor
        # so a 100%-saturated worker pool never deadlocks preemption.
        if req.method in (Methods.PLUGIN_RESOURCE_PAUSE, Methods.PLUGIN_RESOURCE_RECLAIM):
            self._resource_control_queue.put(
                _ResourceControlWork(
                    req=req,
                    note=None,
                    token=token,
                    attachments=attachments,
                )
            )
            return

        if req.method == Methods.SOURCE_INGEST and isinstance(req.params, Mapping):
            ingest_id = int(req.params.get("ingest_id", 0))
            credit_window = int(req.params.get("credit_window", 0))
            self._init_source_credit(ingest_id, credit_window)

        self._executor.submit(self._dispatch_worker, req, token, attachments)

    def _dispatch_worker(
        self,
        req: RpcRequest,
        token: CancelToken,
        attachments: MessageAttachments,
    ) -> None:
        job_id: str | None = None
        if req.method == Methods.ACTION_EXECUTE and isinstance(req.params, Mapping):
            raw_job = req.params.get("job_id")
            if raw_job is not None:
                job_id = str(raw_job)
                with self._lock:
                    self._active_action_jobs[job_id] = token
        try:
            result = self._dispatch(req, token, attachments)
            if token.is_cancelled:
                self._enqueue(
                    RpcResponse.err(req.id, RpcError(RpcError.CANCELLED, "request cancelled"))
                )
            else:
                self._enqueue(RpcResponse.ok(req.id, result))
        except CancelledError as exc:
            self._enqueue(
                RpcResponse.err(
                    req.id,
                    RpcError(RpcError.CANCELLED, str(exc) or "request cancelled"),
                )
            )
        except RpcError as exc:
            self._enqueue(RpcResponse.err(req.id, exc))
        except Exception as exc:
            self._enqueue(RpcResponse.err(req.id, RpcError(RpcError.INTERNAL_ERROR, str(exc))))
        finally:
            attachments.release()
            with self._lock:
                self._active_cancels.pop(req.id, None)
                if job_id is not None:
                    self._active_action_jobs.pop(job_id, None)

    def _dispatch(
        self,
        req: RpcRequest,
        token: CancelToken,
        attachments: MessageAttachments,
    ) -> Any:
        method = req.method
        raw_params = req.params if isinstance(req.params, Mapping) else {}

        if method == Methods.PLUGIN_HELLO:
            hello = PluginHelloParams.from_dict(raw_params)
            if hello.plugin_id:
                self.plugin.plugin_id = hello.plugin_id
            if hello.alias:
                self.plugin.alias = hello.alias
            if hello.data_dir:
                self.plugin.data_dir = Path(hello.data_dir)
            with self._lock:
                self._host_capabilities = frozenset(hello.host_capabilities)
            result = PluginHelloResult(
                protocol_version=PROTOCOL_VERSION,
                plugin_version=self.plugin.version,
                capabilities=self.plugin.declared_capabilities(),
                cache_version=self.plugin.cache_version,
            )
            return result.to_dict()

        if method == Methods.PLUGIN_CONFIGURE:
            cfg = PluginConfigureParams.from_dict(raw_params)
            if self.plugin._configure_handler is not None:
                res = _invoke_handler(
                    self.plugin._configure_handler,
                    cfg,
                    has_primary=True,
                    ctx=self._ctx,
                    cancel=token,
                    attachments=attachments,
                )
                return res if isinstance(res, dict) else {}
            return {}

        if method == Methods.PLUGIN_HEALTH:
            if self.plugin._health_handler is not None:
                res = _invoke_handler(
                    self.plugin._health_handler,
                    None,
                    has_primary=False,
                    ctx=self._ctx,
                    cancel=token,
                    attachments=attachments,
                )
                if isinstance(res, PluginHealthResult):
                    return res.to_dict()
                if isinstance(res, dict):
                    return res
                if isinstance(res, bool):
                    return PluginHealthResult(ok=res).to_dict()
            return PluginHealthResult(ok=True).to_dict()

        if method == Methods.ENRICH_BATCH:
            batch = EnrichBatch.from_dict(raw_params, attachments=attachments)
            reg = self.plugin._enrichers.get(batch.enricher_id)
            if reg is None and len(self.plugin._enrichers) == 1:
                reg = next(iter(self.plugin._enrichers.values()))
            if reg is None:
                raise RpcError(
                    RpcError.METHOD_NOT_FOUND,
                    f"unknown enricher_id: {batch.enricher_id}",
                )
            res = _invoke_handler(
                reg.handler,
                batch,
                has_primary=True,
                ctx=self._ctx,
                cancel=token,
                attachments=attachments,
            )
            return self._normalize_enrich_result(res, token)

        if method == Methods.LAYOUT_PROJECT:
            params = LayoutProjectParams.from_dict(raw_params, attachments=attachments)
            reg_layout = self.plugin._layouts.get(params.layout_id)
            if reg_layout is None and len(self.plugin._layouts) == 1:
                reg_layout = next(iter(self.plugin._layouts.values()))
            if reg_layout is None:
                raise RpcError(
                    RpcError.METHOD_NOT_FOUND,
                    f"unknown layout_id: {params.layout_id}",
                )
            res = _invoke_handler(
                reg_layout.handler,
                params,
                has_primary=True,
                ctx=self._ctx,
                cancel=token,
                attachments=attachments,
            )
            if isinstance(res, LayoutProjectResult):
                return res.to_dict()
            if isinstance(res, dict):
                return res
            raise RpcError(
                RpcError.INTERNAL_ERROR, "layout handler must return LayoutProjectResult"
            )

        if method == Methods.LAYOUT_UNPROJECT:
            unproject_params = LayoutUnprojectParams.from_dict(raw_params)
            handler = self.plugin._layout_unproject_handlers.get(unproject_params.layout_id)
            if handler is None:
                handler = self.plugin._default_layout_unproject_handler
            if handler is None and len(self.plugin._layout_unproject_handlers) == 1:
                handler = next(iter(self.plugin._layout_unproject_handlers.values()))
            if handler is None:
                raise RpcError(
                    RpcError.UNPROJECT_UNSUPPORTED,
                    f"layout.unproject not supported for layout_id: {unproject_params.layout_id}",
                )
            res = _invoke_handler(
                handler,
                unproject_params,
                has_primary=True,
                ctx=self._ctx,
                cancel=token,
                attachments=attachments,
            )
            if isinstance(res, LayoutUnprojectResult):
                return res.to_dict()
            if isinstance(res, dict):
                return res
            raise RpcError(
                RpcError.INTERNAL_ERROR,
                "layout_unproject handler must return LayoutUnprojectResult",
            )

        if method == Methods.REACTIVE_SESSION_OPEN:
            if self.plugin._reactive_session_open_handler is None:
                raise RpcError(RpcError.METHOD_NOT_FOUND, f"method not implemented: {method}")
            open_params = ReactiveSessionOpenParams.from_dict(raw_params)
            res = _invoke_handler(
                self.plugin._reactive_session_open_handler,
                open_params,
                has_primary=True,
                ctx=self._ctx,
                cancel=token,
                attachments=attachments,
            )
            if isinstance(res, ReactivePanelState):
                return res.to_dict()
            if isinstance(res, dict):
                return res
            return ReactivePanelState().to_dict()

        if method == Methods.REACTIVE_CONTROLS:
            if self.plugin._reactive_controls_handler is None:
                raise RpcError(RpcError.METHOD_NOT_FOUND, f"method not implemented: {method}")
            ctrl_params = ReactiveControlsParams.from_dict(raw_params)
            res = _invoke_handler(
                self.plugin._reactive_controls_handler,
                ctrl_params,
                has_primary=True,
                ctx=self._ctx,
                cancel=token,
                attachments=attachments,
            )
            if isinstance(res, ReactivePanelState):
                return res.to_dict()
            if isinstance(res, dict):
                return res
            return ReactivePanelState().to_dict()

        if method == Methods.REACTIVE_VIEWPORT_EVENT:
            if self.plugin._reactive_viewport_event_handler is None:
                raise RpcError(RpcError.METHOD_NOT_FOUND, f"method not implemented: {method}")
            vp_params = ReactiveViewportEventParams.from_dict(raw_params)
            res = _invoke_handler(
                self.plugin._reactive_viewport_event_handler,
                vp_params,
                has_primary=True,
                ctx=self._ctx,
                cancel=token,
                attachments=attachments,
            )
            if isinstance(res, ReactiveViewportEventAck):
                return res.to_dict()
            if isinstance(res, dict):
                return res
            return {}

        if method == Methods.REACTIVE_TASK_CONTROL:
            if self.plugin._reactive_task_control_handler is None:
                raise RpcError(RpcError.METHOD_NOT_FOUND, f"method not implemented: {method}")
            task_params = ReactiveTaskControlParams.from_dict(raw_params)
            res = _invoke_handler(
                self.plugin._reactive_task_control_handler,
                task_params,
                has_primary=True,
                ctx=self._ctx,
                cancel=token,
                attachments=attachments,
            )
            return res if isinstance(res, dict) else {}

        if method == Methods.REACTIVE_SESSION_CLOSE:
            if self.plugin._reactive_session_close_handler is None:
                raise RpcError(RpcError.METHOD_NOT_FOUND, f"method not implemented: {method}")
            close_params = ReactiveSessionCloseParams.from_dict(raw_params)
            res = _invoke_handler(
                self.plugin._reactive_session_close_handler,
                close_params,
                has_primary=True,
                ctx=self._ctx,
                cancel=token,
                attachments=attachments,
            )
            return res if isinstance(res, dict) else {}

        if method == Methods.PLUGIN_CONFIG_PANEL:
            if self.plugin._config_panel_handler is None:
                raise RpcError(RpcError.METHOD_NOT_FOUND, f"method not implemented: {method}")
            cfg_panel_params = ConfigPanelParams.from_dict(raw_params)
            res = _invoke_handler(
                self.plugin._config_panel_handler,
                cfg_panel_params,
                has_primary=True,
                ctx=self._ctx,
                cancel=token,
                attachments=attachments,
            )
            if res is None or isinstance(res, dict):
                return res
            raise RpcError(
                RpcError.INTERNAL_ERROR,
                "config_panel handler must return a dict or None",
            )

        if method == Methods.PLUGIN_CHANNEL_EVENT:
            if self.plugin._channel_event_handler is None:
                raise RpcError(RpcError.METHOD_NOT_FOUND, f"method not implemented: {method}")
            channel_params = ChannelEventParams.from_dict(raw_params)
            res = _invoke_handler(
                self.plugin._channel_event_handler,
                channel_params,
                has_primary=True,
                ctx=self._ctx,
                cancel=token,
                attachments=attachments,
            )
            return res if isinstance(res, dict) else {}

        if method == Methods.SOURCE_SCHEMA:
            if self.plugin._source_schema_handler is not None:
                res = _invoke_handler(
                    self.plugin._source_schema_handler,
                    None,
                    has_primary=False,
                    ctx=self._ctx,
                    cancel=token,
                    attachments=attachments,
                )
                return res.to_dict() if isinstance(res, SourceSchema) else res
            if self.plugin._sources:
                src = next(iter(self.plugin._sources.values()))
                return SourceSchema(
                    plugin_id=self.plugin.plugin_id,
                    alias=self.plugin.alias,
                    label=src.label,
                    description=src.description,
                    uses_browser_cookies=src.uses_browser_cookies,
                ).to_dict()
            raise RpcError(RpcError.METHOD_NOT_FOUND, f"method not implemented: {method}")

        if method == Methods.SOURCE_VALIDATE:
            if self.plugin._source_validate_handler is None:
                return SourceValidateResult(valid=True).to_dict()
            params = SourceValidateParams.from_dict(raw_params)
            res = _invoke_handler(
                self.plugin._source_validate_handler,
                params,
                has_primary=True,
                ctx=self._ctx,
                cancel=token,
                attachments=attachments,
            )
            return res.to_dict() if isinstance(res, SourceValidateResult) else res

        if method == Methods.SOURCE_INGEST:
            if not self.plugin._sources:
                raise RpcError(RpcError.METHOD_NOT_FOUND, f"method not implemented: {method}")
            src = next(iter(self.plugin._sources.values()))
            params = SourceIngestParams.from_dict(raw_params)
            res = _invoke_handler(
                src.handler,
                params,
                has_primary=True,
                ctx=self._ctx,
                cancel=token,
                attachments=attachments,
            )
            return res if isinstance(res, dict) else {}

        if method == Methods.MEDIA_RESOLVE_STREAM:
            if self.plugin._media_resolve_stream_handler is None:
                raise RpcError(RpcError.METHOD_NOT_FOUND, f"method not implemented: {method}")
            params = MediaResolveStreamParams.from_dict(raw_params)
            res = _invoke_handler(
                self.plugin._media_resolve_stream_handler,
                params,
                has_primary=True,
                ctx=self._ctx,
                cancel=token,
                attachments=attachments,
            )
            return res.to_dict() if isinstance(res, MediaStream) else res

        if method == Methods.MEDIA_DOWNLOAD:
            if self.plugin._media_download_handler is None:
                raise RpcError(RpcError.METHOD_NOT_FOUND, f"method not implemented: {method}")
            params = MediaDownloadParams.from_dict(raw_params)
            res = _invoke_handler(
                self.plugin._media_download_handler,
                params,
                has_primary=True,
                ctx=self._ctx,
                cancel=token,
                attachments=attachments,
            )
            return res.to_dict() if isinstance(res, MediaDownload) else res

        if method == Methods.MEDIA_FETCH:
            if self.plugin._media_fetch_handler is None:
                raise RpcError(RpcError.METHOD_NOT_FOUND, f"method not implemented: {method}")
            params = MediaFetchParams.from_dict(raw_params)
            res = _invoke_handler(
                self.plugin._media_fetch_handler,
                params,
                has_primary=True,
                ctx=self._ctx,
                cancel=token,
                attachments=attachments,
            )
            return res.to_dict() if isinstance(res, MediaFetchResult) else res

        if method == Methods.ACTION_LIST:
            descriptors = []
            for reg_act in self.plugin._actions.values():
                desc = reg_act.descriptor
                if not desc.plugin_id or desc.plugin_id == "plugin":
                    desc.plugin_id = self.plugin.plugin_id
                descriptors.append(desc)
            return ActionListResult(actions=descriptors).to_dict()

        if method == Methods.ACTION_STATE:
            if self.plugin._action_state_handler is None:
                return ActionListResult(actions=[]).to_dict()
            params = ActionStateParams.from_dict(raw_params)
            res = _invoke_handler(
                self.plugin._action_state_handler,
                params,
                has_primary=True,
                ctx=self._ctx,
                cancel=token,
                attachments=attachments,
            )
            return res.to_dict() if isinstance(res, ActionListResult) else res

        if method == Methods.ACTION_EXECUTE:
            params = ActionExecuteParams.from_dict(raw_params)
            reg_act = self.plugin._actions.get(params.action_id)
            if reg_act is None:
                raise RpcError(
                    RpcError.METHOD_NOT_FOUND,
                    f"unknown action_id: {params.action_id}",
                )
            res = _invoke_handler(
                reg_act.handler,
                params,
                has_primary=True,
                ctx=self._ctx,
                cancel=token,
                attachments=attachments,
            )
            if isinstance(res, ActionExecuteResult):
                return res.to_dict()
            if isinstance(res, dict):
                return res
            return ActionExecuteResult().to_dict()

        if method == Methods.ACTION_CANCEL:
            params = ActionCancelParams.from_dict(raw_params)
            with self._lock:
                job_token = self._active_action_jobs.get(params.job_id)
            if job_token is not None:
                job_token.cancel()
            if self.plugin._action_cancel_handler is not None:
                res = _invoke_handler(
                    self.plugin._action_cancel_handler,
                    params,
                    has_primary=True,
                    ctx=self._ctx,
                    cancel=token,
                    attachments=attachments,
                )
                return res if isinstance(res, dict) else {}
            return {}

        if method in self.plugin._custom_methods:
            fn = self.plugin._custom_methods[method]
            res = _invoke_handler(
                fn,
                req.params,
                has_primary=True,
                ctx=self._ctx,
                cancel=token,
                attachments=attachments,
            )
            return {} if res is None else res

        raise RpcError(RpcError.METHOD_NOT_FOUND, f"unknown method: {method}")

    def _normalize_enrich_result(self, res: Any, token: CancelToken) -> dict[str, Any]:
        if isinstance(res, EnrichBatchResult):
            return res.to_dict()
        if isinstance(res, dict):
            return res
        if res is None:
            return EnrichBatchResult().to_dict()
        if isinstance(res, (Iterator, Iterable)):
            items: list[EnrichItemOutput] = []
            for entry in res:
                token.raise_if_cancelled()
                if isinstance(entry, EnrichItemOutput):
                    items.append(entry)
                elif isinstance(entry, Mapping):
                    items.append(EnrichItemOutput.from_dict(entry))
                else:
                    raise RpcError(
                        RpcError.INTERNAL_ERROR,
                        f"unexpected enricher item output: {type(entry)!r}",
                    )
            return EnrichBatchResult(results=items).to_dict()
        raise RpcError(
            RpcError.INTERNAL_ERROR,
            f"unexpected enricher result type: {type(res)!r}",
        )

    def _cancel_request(self, target_id: RpcId) -> None:
        with self._lock:
            token = self._active_cancels.get(target_id)
            if token is None:
                numeric = rpc_id_as_u64(target_id)
                if numeric is not None:
                    for active_id, active_token in self._active_cancels.items():
                        if rpc_id_as_u64(active_id) == numeric:
                            token = active_token
                            break
        if token is not None:
            token.cancel()

    def _cancel_all_inflight(self) -> None:
        with self._lock:
            tokens = list(self._active_cancels.values())
        for token in tokens:
            token.cancel()

    def _fail_all_pending_calls(self, reason: str) -> None:
        err = RpcError(RpcError.INTERNAL_ERROR, reason)
        with self._lock:
            pending = list(self._pending_calls.values())
            self._pending_calls.clear()
            for call in pending:
                if not call.done:
                    call.done = True
                    call.error = err
                    call.event.set()
