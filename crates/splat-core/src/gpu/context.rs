//! GPU context initialization for both browser WebGPU (`wasm32`) and native targets.

use anyhow::{Result, ensure};
use burn::cubecl::wgpu::{WgpuDevice, WgpuDeviceKind};
use burn::tensor::Device;
use serde::Serialize;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};

#[derive(Debug, Clone, Serialize)]
pub struct AdapterSummary {
    pub name: String,
    pub backend: String,
    pub device_type: String,
    pub driver: String,
    pub max_buffer_size: u64,
    pub max_storage_buffer_binding_size: u64,
    pub max_storage_buffers_per_shader_stage: u32,
    pub subgroups: bool,
}

#[derive(Clone)]
pub struct Context {
    pub device: Device,
    pub adapter: AdapterSummary,
}

pub fn preferred_device() -> WgpuDevice {
    #[cfg(target_family = "wasm")]
    {
        WgpuDevice::new(WgpuDeviceKind::DefaultDevice)
    }
    #[cfg(all(not(target_family = "wasm"), target_os = "macos"))]
    {
        use burn::cubecl::wgpu::WgpuBackend;
        WgpuDevice::new(WgpuDeviceKind::DefaultDevice).on(WgpuBackend::Metal)
    }
    #[cfg(all(not(target_family = "wasm"), not(target_os = "macos")))]
    {
        WgpuDevice::new(WgpuDeviceKind::DefaultDevice)
    }
}

/// Free buffers over 8 MiB go back to the driver once the large pool holds more than this many MiB.
static RECLAIM_MIB: AtomicU32 = AtomicU32::new(3072);

/// For devices with little memory. Has to be called before `initialize`.
pub fn reclaim_gpu_memory_at(mib: u32) {
    RECLAIM_MIB.store(mib, Ordering::Relaxed);
}

/// The large-buffer pool of the desktop app on Windows (`POSplats/src/gpu/context.rs`). Training
/// sizes most large buffers by the visible splat count, which changes every step, and exclusive
/// pages keep growing new pages over freed ones: 7.6 GB instead of 6.5 on an 8 GB card. So buffers
/// over 8 MiB get an allocation of their own, in rounded sizes that steps can reuse.
///
/// Browsers do not say how much memory the GPU has, and 8 GB is common, so the limit is below the
/// desktop's 4 GB. It is no hard limit: what is in use is never refused.
fn memory_config() -> burn_wgpu::MemoryConfiguration {
    use cubecl_runtime::memory_management::{MemoryPoolOptions, PoolType};
    if !cfg!(target_family = "wasm") {
        return burn_wgpu::MemoryConfiguration::ExclusivePages;
    }
    super::host::round_large_allocations(true);
    // Exclusive buckets 32 KiB .. 8 MiB, doubling.
    let mut pool_options: Vec<_> = (0..=8)
        .map(|i| MemoryPoolOptions {
            pool_type: PoolType::ExclusivePages {
                max_alloc_size: (32u64 << 10) << i,
            },
            dealloc_period: Some(5000),
        })
        .collect();
    pool_options.push(MemoryPoolOptions {
        pool_type: PoolType::Direct {
            reclaim_at: Some(u64::from(RECLAIM_MIB.load(Ordering::Relaxed)) << 20),
        },
        dealloc_period: None,
    });
    burn_wgpu::MemoryConfiguration::Custom { pool_options }
}

static CONTEXT: OnceLock<Context> = OnceLock::new();

/// Whether kernels may use subgroup operations. Every native backend has them; browsers
/// only when the adapter offers the `subgroups` feature.
pub(crate) fn subgroups() -> bool {
    !cfg!(target_family = "wasm") || CONTEXT.get().is_some_and(|c| c.adapter.subgroups)
}

/// Initialize the shared Burn + CubeCL + wgpu device asynchronously.
/// Safe to call multiple times; subsequent calls return the cached context.
pub async fn initialize() -> Result<Context> {
    if let Some(ctx) = CONTEXT.get() {
        return Ok(ctx.clone());
    }

    let gpu = preferred_device();
    let options = burn_wgpu::RuntimeOptions {
        tasks_max: 64,
        memory_config: memory_config(),
    };

    #[cfg(target_family = "wasm")]
    let setup = burn_wgpu::init_setup_async::<burn_wgpu::graphics::WebGpu>(&gpu, options).await;

    #[cfg(not(target_family = "wasm"))]
    let setup =
        burn_wgpu::init_setup_async::<burn_wgpu::graphics::AutoGraphicsApi>(&gpu, options).await;

    let info = setup.adapter.get_info();
    let limits = setup.adapter.limits();

    // For tests on machines without a GPU, such as with Mesa's llvmpipe. Browsers have no variables.
    let software = std::env::var("POSPLATS_SOFTWARE_GPU").as_deref() == Ok("1");
    ensure!(
        software || info.device_type != wgpu::DeviceType::Cpu,
        "Software CPU adapter is not supported for 3DGS training"
    );

    let ctx = Context {
        device: gpu.into(),
        adapter: AdapterSummary {
            name: info.name,
            backend: format!("{:?}", info.backend),
            device_type: format!("{:?}", info.device_type),
            driver: info.driver_info,
            max_buffer_size: limits.max_buffer_size,
            max_storage_buffer_binding_size: limits.max_storage_buffer_binding_size,
            max_storage_buffers_per_shader_stage: limits.max_storage_buffers_per_shader_stage,
            subgroups: setup.device.features().contains(wgpu::Features::SUBGROUP),
        },
    };
    let _ = CONTEXT.set(ctx.clone());
    Ok(ctx)
}
