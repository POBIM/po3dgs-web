// SPDX-License-Identifier: Apache-2.0
// Modified by POSplats; see NOTICE.
use burn_wgpu::WgpuDevice;

/// The default GPU device for native tests; it initializes lazily.
pub async fn test_device() -> WgpuDevice {
    WgpuDevice::default()
}
