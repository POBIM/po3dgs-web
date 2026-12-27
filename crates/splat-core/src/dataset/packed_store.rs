//! Decoded photos beyond what memory may hold, one after the other in a file, as in the desktop
//! app (`POSplats/src/dataset/packed_store.rs`). The number of photos is then not a matter of memory,
//! and training sees the same pixels wherever they were.
use super::View;
use anyhow::{Context, Result};
use burn::tensor::TensorData;
use std::sync::Arc;

/// A file of the trainer's own, in the browser or on a disk.
pub trait PhotoFile: Send + Sync {
    /// Both fail when not all of the bytes were written or read.
    fn write(&self, at: u64, bytes: &[u8]) -> Result<()>;
    fn read(&self, at: u64, into: &mut [u8]) -> Result<()>;
}

/// Where a photo is in the file.
#[derive(Clone)]
pub(crate) struct DiskImage {
    file: Arc<dyn PhotoFile>,
    at: u64,
}

impl DiskImage {
    pub fn read(&self, width: u32, height: u32) -> Result<TensorData> {
        let mut words = vec![0i32; width as usize * height as usize];
        self.file.read(self.at, bytemuck::cast_slice_mut(&mut words)).context("Cannot read a training photo back from the disk")?;
        Ok(TensorData::new(words, [height as usize, width as usize]))
    }
}

/// Takes the decoded photos: the first ones stay in memory, the rest go to the file. Without a file
/// all stay in memory.
#[derive(Clone, Default)]
pub struct PhotoStore {
    file: Option<Arc<dyn PhotoFile>>,
    /// Bytes that may still stay in memory.
    memory: u64,
    written: u64,
}

impl PhotoStore {
    pub fn new(file: Arc<dyn PhotoFile>, memory: u64) -> Self {
        Self { file: Some(file), memory, written: 0 }
    }

    /// A store for what is worked out later: behind the photos in their file. `None` when there is none.
    pub(crate) fn behind<'a>(views: impl Iterator<Item = &'a View>) -> Option<Self> {
        let last = views.filter_map(|v| v.disk.as_ref().map(|d| (d, d.at + 4 * u64::from(v.width) * u64::from(v.height)))).max_by_key(|(_, end)| *end);
        last.map(|(disk, written)| Self { file: Some(disk.file.clone()), memory: 0, written })
    }

    pub(crate) fn keep(&mut self, mut view: View) -> Result<View> {
        let Some(file) = &self.file else { return Ok(view) };
        let size = 4 * u64::from(view.width) * u64::from(view.height);
        if size <= self.memory {
            self.memory -= size;
            return Ok(view);
        }
        // No later, smaller photo takes what is left: that would only make the order hard to follow.
        self.memory = 0;
        let words = view.packed.as_slice::<i32>().map_err(|e| anyhow::anyhow!("{e:?}"))?;
        file.write(self.written, bytemuck::cast_slice(words))
            .context("The disk has no room for the training photos. Free some space, or use fewer or smaller photos")?;
        view.disk = Some(DiskImage { file: file.clone(), at: self.written });
        view.packed = TensorData::new(Vec::<i32>::new(), [0, 0]);
        self.written += size;
        Ok(view)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::sync::Mutex;

    /// A file with room for `.1` bytes.
    pub(crate) struct Memory(pub Mutex<Vec<u8>>, pub usize);

    impl PhotoFile for Memory {
        fn write(&self, at: u64, bytes: &[u8]) -> Result<()> {
            let (mut file, end) = (self.0.lock().unwrap(), at as usize + bytes.len());
            anyhow::ensure!(end <= self.1, "full");
            let length = file.len().max(end);
            file.resize(length, 0);
            file[at as usize..end].copy_from_slice(bytes);
            Ok(())
        }

        fn read(&self, at: u64, into: &mut [u8]) -> Result<()> {
            let file = self.0.lock().unwrap();
            into.copy_from_slice(file.get(at as usize..at as usize + into.len()).context("short")?);
            Ok(())
        }
    }

    fn view(seed: i32, width: u32, height: u32) -> View {
        let pixels = (0..(width * height) as i32).map(|i| (i * 7919 + seed) | 0xff00_0000u32 as i32).collect();
        View::new(format!("{seed}.jpg"), Default::default(), width, height, pixels, false).unwrap()
    }

    #[test]
    fn photos_beyond_the_memory_come_back_the_same() {
        let originals = [view(1, 16, 8), view(2, 16, 8), view(3, 8, 8), view(4, 16, 16)];
        let file = Arc::new(Memory(Default::default(), 1 << 20));
        // Room for the first photo and half of the second.
        let mut store = PhotoStore::new(file.clone(), 16 * 8 * 4 * 3 / 2);
        let kept: Vec<View> = originals.iter().map(|v| store.keep(v.clone()).unwrap()).collect();
        assert_eq!(kept.iter().map(|v| v.disk.is_some()).collect::<Vec<_>>(), [false, true, true, true]);
        assert_eq!(file.0.lock().unwrap().len(), 4 * (16 * 8 + 8 * 8 + 16 * 16));
        for i in [3, 1, 0, 2, 1] {
            let (a, b) = (originals[i].packed_data().unwrap(), kept[i].packed_data().unwrap());
            assert_eq!((a.as_slice::<i32>().unwrap(), &a.shape), (b.as_slice::<i32>().unwrap(), &b.shape));
            let (a, b) = (originals[i].scaled(2).unwrap(), kept[i].scaled(2).unwrap());
            assert_eq!(a.packed.as_slice::<i32>().unwrap(), b.packed.as_slice::<i32>().unwrap());
            let (a, b) = (originals[i].patch(4, 0, 4, 8).unwrap().unwrap(), kept[i].patch(4, 0, 4, 8).unwrap().unwrap());
            assert_eq!(a.packed_data().unwrap().as_slice::<i32>().unwrap(), b.packed_data().unwrap().as_slice::<i32>().unwrap());
        }
        file.0.lock().unwrap().truncate(8);
        assert!(kept[1].packed_data().is_err());
    }

    #[test]
    fn a_full_disk_is_reported() {
        let mut store = PhotoStore::new(Arc::new(Memory(Default::default(), 600)), 0);
        store.keep(view(1, 16, 8)).unwrap();
        let problem = store.keep(view(2, 16, 8)).err().unwrap();
        assert!(format!("{problem:#}").contains("no room"), "{problem:#}");
        assert!(PhotoStore::default().keep(view(2, 16, 8)).unwrap().disk.is_none());
    }
}
