//! Aggregate memory, table, instance, and Surface B resource limiters.
//!
//! Enforces both per-module ceilings (`<= 64 MiB` linear memory + tables,
//! `<= 2` memories, `<= 8` instances, `<= 8` tables, `<= 16_384` table elements)
//! and viewer-wide aggregate caps (`<= 256 MiB` Wasm memory + tables,
//! `<= 64 MiB` Surface B pixel buffers) via atomic reservations refunded
//! automatically on drop.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use anyhow::{anyhow, Result};
use wasmtime::ResourceLimiter;

/// Hard per-module Wasm linear memory + table ceiling (`64 MiB`).
pub const MAX_MODULE_MEMORY_BYTES: usize = 64 * 1024 * 1024;

/// Hard viewer-wide aggregate Wasm linear memory + table ceiling (`256 MiB`).
pub const GLOBAL_MEMORY_CAP_BYTES: usize = 256 * 1024 * 1024;

/// Hard maximum linear memories per `Store`.
pub const MAX_STORE_MEMORIES: usize = 2;

/// Hard maximum core module instances per `Store`.
pub const MAX_STORE_INSTANCES: usize = 8;

/// Hard maximum tables per `Store`.
pub const MAX_STORE_TABLES: usize = 8;

/// Hard maximum elements per table.
pub const MAX_TABLE_ELEMENTS: usize = 16_384;

/// Hard viewer-wide aggregate Surface B pixel buffer cap (`64 MiB`).
pub const GLOBAL_SURFACE_B_CAP_BYTES: usize = 64 * 1024 * 1024;

/// Hard per-frame Surface B pixel upload pacing cap (`4 MiB`).
pub const MAX_SURFACE_UPLOAD_BYTES_PER_FRAME: usize = 4 * 1024 * 1024;

/// Shared atomic accounting across all active modules inside a [`crate::SandboxEngine`].
#[derive(Debug)]
pub struct GlobalResourceTracker {
    wasm_used: Arc<AtomicUsize>,
    wasm_cap_bytes: usize,
    surface_used: Arc<AtomicUsize>,
    surface_cap_bytes: usize,
}

impl Default for GlobalResourceTracker {
    fn default() -> Self {
        Self::new(GLOBAL_MEMORY_CAP_BYTES, GLOBAL_SURFACE_B_CAP_BYTES)
    }
}

impl GlobalResourceTracker {
    pub fn new(wasm_cap_bytes: usize, surface_cap_bytes: usize) -> Self {
        Self {
            wasm_used: Arc::new(AtomicUsize::new(0)),
            wasm_cap_bytes: wasm_cap_bytes.min(GLOBAL_MEMORY_CAP_BYTES),
            surface_used: Arc::new(AtomicUsize::new(0)),
            surface_cap_bytes: surface_cap_bytes.min(GLOBAL_SURFACE_B_CAP_BYTES),
        }
    }

    pub fn wasm_bytes_used(&self) -> usize {
        self.wasm_used.load(Ordering::Acquire)
    }

    pub fn wasm_cap_bytes(&self) -> usize {
        self.wasm_cap_bytes
    }

    pub fn surface_bytes_used(&self) -> usize {
        self.surface_used.load(Ordering::Acquire)
    }

    pub fn surface_cap_bytes(&self) -> usize {
        self.surface_cap_bytes
    }

    pub fn new_wasm_limiter(&self, module_cap_bytes: usize) -> AggregateResourceLimiter {
        AggregateResourceLimiter::new(
            module_cap_bytes.min(MAX_MODULE_MEMORY_BYTES),
            Arc::clone(&self.wasm_used),
            self.wasm_cap_bytes,
        )
    }

    pub fn new_surface_lease(&self, module_cap_bytes: usize) -> SurfaceMemoryLease {
        SurfaceMemoryLease {
            module_used: 0,
            module_cap_bytes,
            global_used: Arc::clone(&self.surface_used),
            global_cap_bytes: self.surface_cap_bytes,
        }
    }
}

/// Custom [`wasmtime::ResourceLimiter`] enforcing cumulative per-module and global
/// memory + table byte limits.
#[derive(Debug)]
pub struct AggregateResourceLimiter {
    module_cap_bytes: usize,
    module_used_bytes: usize,
    global_used: Arc<AtomicUsize>,
    global_cap_bytes: usize,
    last_memory_delta: usize,
    last_table_delta: usize,
    limit_exceeded: bool,
}

impl AggregateResourceLimiter {
    pub fn new(
        module_cap_bytes: usize,
        global_used: Arc<AtomicUsize>,
        global_cap_bytes: usize,
    ) -> Self {
        Self {
            module_cap_bytes: module_cap_bytes.clamp(64 * 1024, MAX_MODULE_MEMORY_BYTES),
            module_used_bytes: 0,
            global_used,
            global_cap_bytes,
            last_memory_delta: 0,
            last_table_delta: 0,
            limit_exceeded: false,
        }
    }

    pub fn module_used_bytes(&self) -> usize {
        self.module_used_bytes
    }

    pub fn limit_exceeded(&self) -> bool {
        self.limit_exceeded
    }

    fn try_reserve(&mut self, delta: usize) -> Result<(), &'static str> {
        if delta == 0 {
            return Ok(());
        }
        let next_module = self
            .module_used_bytes
            .checked_add(delta)
            .ok_or("module memory accounting overflow")?;
        if next_module > self.module_cap_bytes {
            self.limit_exceeded = true;
            return Err("module linear memory/table limit exceeded");
        }
        let res = self
            .global_used
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |current| {
                let next = current.checked_add(delta)?;
                (next <= self.global_cap_bytes).then_some(next)
            });
        if res.is_err() {
            self.limit_exceeded = true;
            return Err("global sandbox memory limit exceeded");
        }
        self.module_used_bytes = next_module;
        Ok(())
    }

    fn refund(&mut self, delta: usize) {
        if delta == 0 {
            return;
        }
        let actual = delta.min(self.module_used_bytes);
        self.module_used_bytes -= actual;
        self.global_used.fetch_sub(actual, Ordering::AcqRel);
    }
}

impl Drop for AggregateResourceLimiter {
    fn drop(&mut self) {
        let used = self.module_used_bytes;
        self.module_used_bytes = 0;
        if used > 0 {
            self.global_used.fetch_sub(used, Ordering::AcqRel);
        }
    }
}

impl ResourceLimiter for AggregateResourceLimiter {
    fn memory_growing(
        &mut self,
        current: usize,
        desired: usize,
        maximum: Option<usize>,
    ) -> Result<bool> {
        self.last_memory_delta = 0;
        if let Some(max) = maximum {
            if desired > max {
                self.limit_exceeded = true;
                return Err(anyhow!(
                    "memory growth {desired} exceeds declared maximum {max}"
                ));
            }
        }
        let delta = desired.saturating_sub(current);
        if let Err(reason) = self.try_reserve(delta) {
            return Err(anyhow!(
                "{reason} (requested +{delta} bytes, module used {}, cap {})",
                self.module_used_bytes,
                self.module_cap_bytes
            ));
        }
        self.last_memory_delta = delta;
        Ok(true)
    }

    fn memory_grow_failed(&mut self, error: anyhow::Error) -> Result<()> {
        let delta = std::mem::take(&mut self.last_memory_delta);
        self.refund(delta);
        self.limit_exceeded = true;
        Err(error)
    }

    fn table_growing(
        &mut self,
        current: usize,
        desired: usize,
        maximum: Option<usize>,
    ) -> Result<bool> {
        self.last_table_delta = 0;
        if desired > MAX_TABLE_ELEMENTS {
            self.limit_exceeded = true;
            return Err(anyhow!(
                "table growth {desired} exceeds limit {MAX_TABLE_ELEMENTS}"
            ));
        }
        if let Some(max) = maximum {
            if desired > max {
                self.limit_exceeded = true;
                return Err(anyhow!(
                    "table growth {desired} exceeds declared maximum {max}"
                ));
            }
        }
        let elem_delta = desired.saturating_sub(current);
        let byte_delta = elem_delta
            .checked_mul(std::mem::size_of::<usize>())
            .ok_or_else(|| {
                self.limit_exceeded = true;
                anyhow!("table byte size overflow")
            })?;
        if let Err(reason) = self.try_reserve(byte_delta) {
            return Err(anyhow!(
                "{reason} (table growth +{elem_delta} elements / +{byte_delta} bytes)"
            ));
        }
        self.last_table_delta = byte_delta;
        Ok(true)
    }

    fn table_grow_failed(&mut self, error: anyhow::Error) -> Result<()> {
        let delta = std::mem::take(&mut self.last_table_delta);
        self.refund(delta);
        self.limit_exceeded = true;
        Err(error)
    }

    fn instances(&self) -> usize {
        MAX_STORE_INSTANCES
    }

    fn tables(&self) -> usize {
        MAX_STORE_TABLES
    }

    fn memories(&self) -> usize {
        MAX_STORE_MEMORIES
    }
}

/// Per-module atomic Surface B pixel buffer byte reservation against the global 64 MiB cap.
#[derive(Debug)]
pub struct SurfaceMemoryLease {
    module_used: usize,
    module_cap_bytes: usize,
    global_used: Arc<AtomicUsize>,
    global_cap_bytes: usize,
}

impl SurfaceMemoryLease {
    pub fn module_used_bytes(&self) -> usize {
        self.module_used
    }

    /// Reserves `bytes` for a newly created Surface B pixel buffer.
    pub fn try_reserve(&mut self, bytes: usize) -> Result<(), String> {
        self.try_adjust(0, bytes)
    }

    /// Adjusts an existing surface's byte footprint from `old_bytes` to `new_bytes`.
    pub fn try_adjust(&mut self, old_bytes: usize, new_bytes: usize) -> Result<(), String> {
        if new_bytes == old_bytes {
            return Ok(());
        }
        if new_bytes < old_bytes {
            let freed = old_bytes - new_bytes;
            self.release(freed);
            return Ok(());
        }
        let delta = new_bytes - old_bytes;
        let next_module = self
            .module_used
            .checked_add(delta)
            .ok_or_else(|| "surface byte accounting overflow".to_owned())?;
        if next_module > self.module_cap_bytes {
            return Err(format!(
                "surface memory limit exceeded ({next_module} > {} bytes)",
                self.module_cap_bytes
            ));
        }
        let global_res =
            self.global_used
                .fetch_update(Ordering::AcqRel, Ordering::Acquire, |current| {
                    let next = current.checked_add(delta)?;
                    (next <= self.global_cap_bytes).then_some(next)
                });
        if global_res.is_err() {
            return Err(format!(
                "global Surface B memory cap ({} bytes) exceeded",
                self.global_cap_bytes
            ));
        }
        self.module_used = next_module;
        Ok(())
    }

    /// Releases `bytes` back to both module and global Surface B budgets.
    pub fn release(&mut self, bytes: usize) {
        let actual = bytes.min(self.module_used);
        if actual > 0 {
            self.module_used -= actual;
            self.global_used.fetch_sub(actual, Ordering::AcqRel);
        }
    }
}

impl Drop for SurfaceMemoryLease {
    fn drop(&mut self) {
        let used = self.module_used;
        self.module_used = 0;
        if used > 0 {
            self.global_used.fetch_sub(used, Ordering::AcqRel);
        }
    }
}
