//! GPU context initialization for both browser WebGPU (`wasm32`) and native targets.

use anyhow::{Result, ensure};
use burn::cubecl::wgpu::{WgpuDevice, WgpuDeviceKind};
use burn::tensor::Device;
use serde::Serialize;
use std::sync::OnceLock;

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
        memory_config: burn_wgpu::MemoryConfiguration::ExclusivePages,
    };

    #[cfg(target_family = "wasm")]
    let setup = burn_wgpu::init_setup_async::<burn_wgpu::graphics::WebGpu>(&gpu, options).await;

    #[cfg(not(target_family = "wasm"))]
    let setup =
        burn_wgpu::init_setup_async::<burn_wgpu::graphics::AutoGraphicsApi>(&gpu, options).await;

    let info = setup.adapter.get_info();
    let limits = setup.adapter.limits();

    ensure!(
        info.device_type != wgpu::DeviceType::Cpu,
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
