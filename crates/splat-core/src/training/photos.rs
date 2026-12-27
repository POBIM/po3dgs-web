//! Where photos stay between their visits, at the size they are trained at now.
use crate::dataset::{PhotoStore, View};
use burn::tensor::{Int, Tensor, TensorData};

/// As many as may stay on the GPU.
pub(crate) struct GpuPhotos<T = Tensor<2, Int>> {
    kept: Vec<Option<(View, T)>>,
    /// The photos are at `1/factor` of their size.
    factor: u32,
    /// Bytes they may take in all, and what is left of them.
    budget: u64,
    left: u64,
}

impl<T: Clone> GpuPhotos<T> {
    pub fn new(views: usize, budget: u64) -> Self {
        Self { kept: (0..views).map(|_| None).collect(), factor: 1, budget, left: budget }
    }

    /// A view without its pixels when it is a smaller copy: they are on the GPU.
    pub fn get(&self, index: usize, factor: u32) -> Option<&(View, T)> {
        self.kept[index].as_ref().filter(|_| factor == self.factor)
    }

    /// Whether it stays. Those of another size make room: training does not come back to it.
    pub fn keep(&mut self, index: usize, factor: u32, view: &View, photo: &T) -> bool {
        if factor != self.factor {
            self.kept.fill_with(|| None);
            (self.factor, self.left) = (factor, self.budget);
        }
        let bytes = u64::from(view.width) * u64::from(view.height) * 4;
        if bytes > self.left {
            return false;
        }
        self.left -= bytes;
        let mut view = view.clone();
        if factor > 1 {
            // The original has its pixels in memory anyway, or on the disk; a copy's would add to them.
            view.packed = TensorData::new(Vec::<i32>::new(), [0, 0]);
        }
        self.kept[index] = Some((view, photo.clone()));
        true
    }
}

/// Smaller copies of photos that wait on the disk. To read a large photo at every visit and make it
/// smaller takes longer than to train the small one.
pub(crate) struct DiskCopies {
    /// Behind the photos in their file; `None` when they are all in memory or the disk is full.
    room: Option<PhotoStore>,
    /// `room` with the copies of the size trained at now.
    store: Option<PhotoStore>,
    copies: Vec<Option<View>>,
    factor: u32,
}

impl DiskCopies {
    pub fn new<'a>(views: usize, photos: impl Iterator<Item = &'a View>) -> Self {
        Self { room: PhotoStore::behind(photos), store: None, copies: vec![None; views], factor: 1 }
    }

    /// What photo `index` at `1/factor` of its size is best made from, and how much smaller that has to get.
    pub fn source<'a>(&'a self, views: &'a [View], index: usize, factor: u32) -> (&'a View, u32) {
        match &self.copies[index] {
            Some(copy) if factor == self.factor => (copy, 1),
            _ => (&views[index], factor),
        }
    }

    /// Keeps `view`, a whole photo at `1/factor`, unless it came from here.
    pub fn keep(&mut self, index: usize, factor: u32, view: &View) {
        if factor == 1 || view.disk.is_some() || view.patch.is_some() {
            return;
        }
        if factor != self.factor {
            // The copies of the size before are not needed again; these take their place.
            self.copies.fill(None);
            (self.factor, self.store) = (factor, self.room.clone());
        }
        let Some(store) = &mut self.store else { return };
        match store.keep(view.clone()) {
            Ok(copy) => self.copies[index] = Some(copy),
            Err(e) => {
                log::info!("no smaller copies of the photos: {e:#}");
                (self.room, self.store) = (None, None);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::packed_store::tests::Memory;
    use std::sync::Arc;

    #[test]
    fn photos_of_one_size_stay_within_the_budget() {
        let original = |i: i32| View::new(format!("{i}"), Default::default(), 16, 8, vec![i | 0xff00_0000u32 as i32; 128], false).unwrap();
        let views = [original(1), original(2), original(3)];
        // Room for one of them, or for five at half the size.
        let mut photos = GpuPhotos::new(3, 5 * 8 * 4 * 4);
        for (i, view) in views.iter().enumerate() {
            photos.keep(i, 2, &view.scaled(2).unwrap(), &i);
        }
        for i in 0..3 {
            let (view, photo) = photos.get(i, 2).unwrap();
            assert_eq!((view.width, view.height, view.packed.num_elements(), *photo), (8, 4, 0, i));
            assert!(photos.get(i, 1).is_none());
        }
        for (i, view) in views.iter().enumerate() {
            photos.keep(i, 1, view, &(10 + i));
        }
        assert!((0..3).all(|i| photos.get(i, 2).is_none()));
        let (view, photo) = photos.get(0, 1).unwrap();
        assert_eq!((view.packed_data().unwrap().num_elements(), *photo), (128, 10));
        assert!(photos.get(1, 1).is_none() && photos.get(2, 1).is_none());
        let mut none = GpuPhotos::new(3, 0);
        assert!(!none.keep(0, 1, &views[0], &0));
        assert!(none.get(0, 1).is_none());
    }

    #[test]
    fn small_copies_of_photos_on_the_disk_come_from_the_disk() {
        let photo = |i: i32| {
            let pixels = (0..16 * 16).map(|p| ((p * 7919 + i) | 0xff00_0000u32 as i32)).collect();
            View::new(format!("{i}"), Default::default(), 16, 16, pixels, false).unwrap()
        };
        let pixels = |v: &View| v.packed_data().unwrap().as_slice::<i32>().unwrap().to_vec();
        // Room for both photos and copies of both at half the size.
        let file = Arc::new(Memory(Default::default(), 4 * (2 * 256 + 2 * 64)));
        let mut store = PhotoStore::new(file.clone(), 0);
        let views = [photo(1), photo(2)].map(|v| store.keep(v).unwrap());
        let originals = [photo(1), photo(2)];
        let mut copies = DiskCopies::new(2, views.iter());
        for factor in [4, 2] {
            for i in [0, 1, 0, 1] {
                let (from, shrink) = copies.source(&views, i, factor);
                let view = from.scaled(shrink).unwrap();
                assert_eq!(pixels(&view), pixels(&originals[i].scaled(factor).unwrap()));
                copies.keep(i, factor, &view);
                assert_eq!(copies.source(&views, i, factor).1, 1);
            }
        }
        assert_eq!(file.0.lock().unwrap().len(), 4 * (2 * 256 + 2 * 64));
        assert!((0..2).all(|i| pixels(copies.source(&views, i, 1).0) == pixels(&originals[i])));

        // A full disk is no reason to stop.
        let tight = Arc::new(Memory(Default::default(), 4 * (2 * 256 + 64)));
        let mut store = PhotoStore::new(tight, 0);
        let views = [photo(1), photo(2)].map(|v| store.keep(v).unwrap());
        let mut copies = DiskCopies::new(2, views.iter());
        for i in [0, 1] {
            copies.keep(i, 2, &views[i].scaled(2).unwrap());
        }
        assert_eq!([0, 1].map(|i| copies.source(&views, i, 2).1), [1, 2]);
        assert!(DiskCopies::new(2, originals.iter()).room.is_none());
    }
}
