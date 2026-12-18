//! Timing hooks of the desktop engine as no-ops: a browser cannot sync the GPU mid-step.
//! Use `tools/browser-bench --profile` for per-kernel GPU times.

pub(crate) mod timing {
    pub(crate) mod host {
        use web_time::Instant;

        #[inline]
        pub(crate) fn enabled() -> bool {
            false
        }

        #[inline]
        pub(crate) fn add(_name: &str, _since: Instant) {}

        #[inline]
        pub(crate) fn mark(_device: &burn::tensor::Device, _name: &str, since: Instant) -> Instant {
            since
        }

        #[inline]
        pub(crate) fn kernel_mark<B: burn::backend::Backend>(
            _device: &B::Device,
            _name: &str,
            since: Instant,
        ) -> Instant {
            since
        }

        #[inline]
        pub(crate) fn kernel_mark_device(
            _device: &burn::tensor::Device,
            _name: &str,
            since: Instant,
        ) -> Instant {
            since
        }
    }
}
