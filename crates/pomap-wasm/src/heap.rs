// SPDX-License-Identifier: Apache-2.0
//! Memory of the build with threads.
//!
//! There the standard library takes a lock for every block, and a thread that waits for it spins. The
//! adjustments want a few small blocks for each point, so eight threads were slower than one
//! (2026-12-23). Here each thread keeps some free blocks of its own and takes the lock for many at a
//! time. What it has beyond that goes back, so the whole does not grow.
use dlmalloc::Dlmalloc;
use std::{
    alloc::{GlobalAlloc, Layout},
    cell::UnsafeCell,
    ptr::{copy_nonoverlapping, null_mut, write_bytes},
    sync::{Mutex, MutexGuard, PoisonError},
};

/// Blocks above this size and alignment are not kept.
const LARGEST: usize = 1 << 15;
const ALIGN: usize = 8;
/// 16, 32, 48 and 64 bytes, then four sizes until each double.
const CLASSES: usize = 40;
/// Bytes of one class to fetch or give back at a time.
const BATCH: usize = 1 << 14;

fn class_of(size: usize) -> usize {
    if size <= 64 {
        return size.saturating_sub(1) / 16;
    }
    let last = size - 1;
    let top = last.ilog2() as usize;
    4 + 4 * (top - 6) + (last >> (top - 2) & 3)
}

fn size_of(class: usize) -> usize {
    if class < 4 {
        return 16 * (class + 1);
    }
    let (top, quarter) = ((class - 4) / 4 + 6, (class - 4) % 4);
    (1 << top) + ((quarter + 1) << (top - 2))
}

fn batch(class: usize) -> usize {
    (BATCH / size_of(class)).clamp(2, 64)
}

fn kept(layout: Layout) -> bool {
    layout.size() <= LARGEST && layout.align() <= ALIGN
}

/// Free blocks of a thread. Each begins with the address of the next.
struct Kept {
    first: [*mut u8; CLASSES],
    count: [usize; CLASSES],
}

thread_local! {
    // Without a destructor, so it needs no memory itself. What a thread has when it ends is lost, but
    // the threads of the mapper last as long as the module.
    static KEPT: UnsafeCell<Kept> = const { UnsafeCell::new(Kept { first: [null_mut(); CLASSES], count: [0; CLASSES] }) };
}

/// wasm-bindgen starts a thread by asking this allocator for the memory of the thread's own variables.
/// Until they have it they seem to lie at the start of the memory, `KEPT` too: below this address.
const OWN: usize = 1 << 16;

/// Lets `work` have the free blocks of this thread. `None` where the thread has none yet.
fn with_kept<T>(work: impl FnOnce(&mut Kept) -> T) -> Option<T> {
    // SAFETY: only this thread sees `KEPT`, and `work` does not call back into this allocator.
    let work = |kept: &UnsafeCell<Kept>| (kept.get() as usize >= OWN).then(|| work(unsafe { &mut *kept.get() }));
    KEPT.try_with(work).ok().flatten()
}

pub struct Heap(Mutex<Dlmalloc>);

impl Heap {
    pub const fn new() -> Self {
        Self(Mutex::new(Dlmalloc::new()))
    }

    fn shared(&self) -> MutexGuard<'_, Dlmalloc> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

// SAFETY: every block comes from `Dlmalloc`, which only one thread uses at a time. A block that a
// thread keeps has the size of its class, at least that of any layout of the class, and belongs to
// that thread alone: `KEPT` is only touched in `with_kept`, from where nothing calls back into this
// allocator.
unsafe impl GlobalAlloc for Heap {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if !kept(layout) {
            return unsafe { self.shared().malloc(layout.size(), layout.align()) };
        }
        let class = class_of(layout.size());
        let own = with_kept(|kept| unsafe {
            if kept.first[class].is_null() {
                let mut shared = self.shared();
                for _ in 0..batch(class) {
                    let block = shared.malloc(size_of(class), ALIGN);
                    if block.is_null() {
                        break;
                    }
                    block.cast::<*mut u8>().write(kept.first[class]);
                    kept.first[class] = block;
                    kept.count[class] += 1;
                }
            }
            let block = kept.first[class];
            if !block.is_null() {
                kept.first[class] = block.cast::<*mut u8>().read();
                kept.count[class] -= 1;
            }
            block
        });
        own.unwrap_or_else(|| unsafe { self.shared().malloc(size_of(class), ALIGN) })
    }

    unsafe fn dealloc(&self, block: *mut u8, layout: Layout) {
        if !kept(layout) {
            return unsafe { self.shared().free(block, layout.size(), layout.align()) };
        }
        let class = class_of(layout.size());
        let own = with_kept(|kept| unsafe {
            block.cast::<*mut u8>().write(kept.first[class]);
            kept.first[class] = block;
            kept.count[class] += 1;
            if kept.count[class] > 2 * batch(class) {
                let mut shared = self.shared();
                for _ in 0..batch(class) {
                    let block = kept.first[class];
                    kept.first[class] = block.cast::<*mut u8>().read();
                    kept.count[class] -= 1;
                    shared.free(block, size_of(class), ALIGN);
                }
            }
        });
        own.unwrap_or_else(|| unsafe { self.shared().free(block, size_of(class), ALIGN) });
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if !kept(layout) {
            // Fresh memory is zero already.
            return unsafe { self.shared().calloc(layout.size(), layout.align()) };
        }
        unsafe {
            let block = self.alloc(layout);
            if !block.is_null() {
                write_bytes(block, 0, layout.size());
            }
            block
        }
    }

    unsafe fn realloc(&self, block: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        // SAFETY: the caller promises that `size` fits the alignment.
        let new = unsafe { Layout::from_size_align_unchecked(size, layout.align()) };
        match (kept(layout), kept(new)) {
            (true, true) if class_of(layout.size()) == class_of(size) => return block,
            (false, false) => return unsafe { self.shared().realloc(block, layout.size(), layout.align(), size) },
            _ => {}
        }
        unsafe {
            let moved = self.alloc(new);
            if !moved.is_null() {
                copy_nonoverlapping(block, moved, layout.size().min(size));
                self.dealloc(block, layout);
            }
            moved
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc::channel;

    #[test]
    fn a_class_holds_the_sizes_up_to_its_own() {
        assert_eq!((class_of(LARGEST), size_of(CLASSES - 1)), (CLASSES - 1, LARGEST));
        for size in 0..=LARGEST {
            let class = class_of(size);
            assert!(size <= size_of(class) && (class == 0 || size > size_of(class - 1)), "{size}");
        }
    }

    /// Every block keeps what its owner wrote, also when another thread frees it.
    #[test]
    fn blocks_do_not_overlap() {
        static HEAP: Heap = Heap::new();
        struct Block(*mut u8, Layout, u8);
        unsafe impl Send for Block {}
        impl Block {
            fn check(&self) {
                let bytes = unsafe { std::slice::from_raw_parts(self.0, self.1.size()) };
                assert!(bytes.iter().all(|&b| b == self.2), "{:?}", self.1);
            }
        }
        let (senders, receivers): (Vec<_>, Vec<_>) = (0..4).map(|_| channel::<Block>()).unzip();
        let threads: Vec<_> = receivers.into_iter().enumerate().map(|(id, inbox)| {
            let next = senders[(id + 1) % 4].clone();
            std::thread::spawn(move || {
                let mut state = id as u64 + 1;
                let mut random = move |below: usize| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    (state >> 20) as usize % below
                };
                let mut own: Vec<Block> = vec![];
                for step in 0..60_000 {
                    let mark = step as u8 ^ (id as u8) << 6;
                    match random(5) {
                        0 | 1 => {
                            let size = 1 + if random(50) == 0 { random(3 * LARGEST) } else { random(700) };
                            let layout = Layout::from_size_align(size, 1 << random(6)).unwrap();
                            let zeroed = random(4) == 0;
                            let at = unsafe { if zeroed { HEAP.alloc_zeroed(layout) } else { HEAP.alloc(layout) } };
                            assert!(!at.is_null() && at as usize % layout.align() == 0);
                            if zeroed { Block(at, layout, 0).check() }
                            unsafe { write_bytes(at, mark, size) };
                            own.push(Block(at, layout, mark));
                        }
                        2 if !own.is_empty() => {
                            let Block(at, layout, old) = own.swap_remove(random(own.len()));
                            let size = 1 + random(2 * layout.size());
                            let at = unsafe { HEAP.realloc(at, layout, size) };
                            Block(at, Layout::from_size_align(size.min(layout.size()), 1).unwrap(), old).check();
                            let layout = Layout::from_size_align(size, layout.align()).unwrap();
                            assert_eq!(at as usize % layout.align(), 0);
                            unsafe { write_bytes(at, mark, size) };
                            own.push(Block(at, layout, mark));
                        }
                        3 if !own.is_empty() => {
                            let _ = next.send(own.swap_remove(random(own.len())));
                        }
                        _ => {
                            for block in inbox.try_iter().chain(own.pop()) {
                                block.check();
                                unsafe { HEAP.dealloc(block.0, block.1) };
                            }
                        }
                    }
                }
                own.iter().for_each(Block::check);
            })
        }).collect();
        threads.into_iter().for_each(|thread| thread.join().unwrap());
    }
}
