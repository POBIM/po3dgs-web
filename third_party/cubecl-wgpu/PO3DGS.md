# Changes to cubecl-wgpu

This is `crates/cubecl-wgpu` of [CubeCL](https://github.com/tracel-ai/cubecl) at 2a3c997, without its
tests and examples. `Cargo.toml` names the versions that CubeCL's workspace gave.

Two things are different:

- In browsers, buffers that the memory pools give back are destroyed after the next submit
  (`WgpuStorage::destroy_retired`). wgpu does nothing when a web buffer is dropped, so GPU memory
  stayed taken until the garbage collector came by.
- A read that is dropped before it is done unmaps its staging buffer (`AbandonedReads`), which the
  pool would otherwise hand out still mapped.

Remove this copy once CubeCL does the same.
