//! The file in the browser's own storage that holds the training photos memory has no room for.
use js_sys::{Object, Reflect, Uint8Array};
use splat_core::dataset::PhotoFile;
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
extern "C" {
    /// `FileSystemSyncAccessHandle`, which only workers have.
    #[wasm_bindgen(typescript_type = "FileSystemSyncAccessHandle")]
    pub type SyncAccessHandle;

    #[wasm_bindgen(method, catch)]
    fn read(this: &SyncAccessHandle, into: &Uint8Array, options: &Object) -> Result<f64, JsValue>;

    #[wasm_bindgen(method, catch)]
    fn write(this: &SyncAccessHandle, bytes: &Uint8Array, options: &Object) -> Result<f64, JsValue>;
}

pub struct BrowserFile(SyncAccessHandle);

impl BrowserFile {
    pub fn new(handle: SyncAccessHandle) -> Self {
        Self(handle)
    }
}

// SAFETY: this module is built without threads, so the handle never leaves the one that made it.
#[cfg(not(target_feature = "atomics"))]
unsafe impl Send for BrowserFile {}
#[cfg(not(target_feature = "atomics"))]
unsafe impl Sync for BrowserFile {}

fn at(position: u64) -> Object {
    let options = Object::new();
    // Setting a property of a new plain object cannot fail.
    let _ = Reflect::set(&options, &"at".into(), &(position as f64).into());
    options
}

fn done(result: Result<f64, JsValue>, length: usize) -> anyhow::Result<()> {
    let bytes = result.map_err(|e| anyhow::anyhow!("{}", js_sys::Error::from(e).to_string()))?;
    anyhow::ensure!(bytes == length as f64, "{bytes} of {length} bytes");
    Ok(())
}

impl PhotoFile for BrowserFile {
    fn write(&self, position: u64, bytes: &[u8]) -> anyhow::Result<()> {
        let options = at(position);
        // SAFETY: nothing allocates, and so moves this module's memory, before `write` returns.
        let view = unsafe { Uint8Array::view(bytes) };
        done(self.0.write(&view, &options), bytes.len())
    }

    fn read(&self, position: u64, into: &mut [u8]) -> anyhow::Result<()> {
        let options = at(position);
        // SAFETY: as above; the browser fills the view before `read` returns.
        let view = unsafe { Uint8Array::view_mut_raw(into.as_mut_ptr(), into.len()) };
        done(self.0.read(&view, &options), into.len())
    }
}
