// SPDX-License-Identifier: Apache-2.0
// Modified by POSplats; see NOTICE.
//! Speculative visible / intersection counts for the render.
//!
//! The projection pass produces the number of visible splats and of
//! tile intersections on the device, and the rest of the forward needs them to
//! size its buffers. Reading them back mid-render stalls the host until the
//! GPU has caught up, every step. Instead a training step *guesses* both from
//! earlier steps (largest seen, plus headroom), runs every kernel on buffers of
//! that capacity with the real counts read on the device, and starts an
//! asynchronous readback of the real counts. [`Token::verify`] then checks the
//! guess before the step touches any state; when a count outgrew its capacity
//! the caller discards the step and redoes it on exact sizes.
//!
//! Only a [`Token`]-armed render (the trainer's) speculates. Everything else,
//! and the first render at a resolution, keeps the exact blocking readback.
//! After a refinement the guess is that of the splats before it, in proportion:
//! starting over from the first photo made several steps run twice. `POSPLATS_SPECULATIVE_COUNTS=0` turns
//! speculation off entirely.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

/// Extra room over the largest count seen, as a fraction.
const HEADROOM: f64 = 1.25;
/// Extra room in absolute slots, so tiny counts do not thrash.
const HEADROOM_SLOTS: u32 = 64;

pub type CountFuture = Pin<Box<dyn Future<Output = Result<[u32; 4], String>> + Send>>;

/// `POSPLATS_SPECULATIVE_COUNTS=0` restores the always-blocking readback.
pub fn env_enabled() -> bool {
    #[cfg(test)]
    if TEST_OFF.with(Cell::get) {
        return false;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("POSPLATS_SPECULATIVE_COUNTS").as_deref() != Ok("0"))
}

#[derive(Clone, Copy)]
struct Caps {
    total: u32,
    /// `(visible, intersections)` from the counts seen with this many splats.
    seen: (u32, u32),
    /// What was seen with the splat count before, in proportion. Not older ones: they would add up.
    before: (u32, u32),
}

impl Caps {
    fn for_total(self, total: u32) -> Self {
        if self.total == total { return self; }
        let share = (total as f64 / self.total.max(1) as f64).max(1.);
        let scale = |n: u32| (n as f64 * share).ceil().min(u32::MAX as f64) as u32;
        Self { total, seen: (0, 0), before: (scale(self.seen.0), scale(self.seen.1)) }
    }
}

type Key = (u32, u32);

fn caps() -> &'static Mutex<HashMap<Key, Caps>> {
    static CAPS: OnceLock<Mutex<HashMap<Key, Caps>>> = OnceLock::new();
    CAPS.get_or_init(Default::default)
}

struct Pending {
    fut: CountFuture,
    key: Key,
    total: u32,
    cap_visible: u32,
    cap_intersections: u32,
}

fn pending() -> &'static Mutex<HashMap<u64, Vec<Pending>>> {
    static P: OnceLock<Mutex<HashMap<u64, Vec<Pending>>>> = OnceLock::new();
    P.get_or_init(Default::default)
}

#[derive(Clone, Copy)]
struct Current {
    id: u64,
    exact: bool,
}

thread_local! {
    #[cfg(test)]
    static TEST_OFF: Cell<bool> = const { Cell::new(false) };
    #[cfg(test)]
    static STATS: Cell<(u32, u32)> = const { Cell::new((0, 0)) };
    static CURRENT: Cell<Option<Current>> = const { Cell::new(None) };
    static CAP_OVERRIDE: RefCell<Option<(u32, u32)>> = const { RefCell::new(None) };
}

/// Claims one speculative render. Create it before the render, hold it across
/// the rest of the step, and call [`Token::verify`] before any state changes.
pub struct Token {
    id: u64,
    exact: bool,
}

/// While alive, renders on this thread belong to the token.
pub struct Entered(Option<Current>);

impl Drop for Entered {
    fn drop(&mut self) {
        CURRENT.with(|c| c.set(self.0));
    }
}

impl Token {
    /// `exact` forces the blocking path (the redo after an overflow).
    pub fn new(exact: bool) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        Self { id: NEXT.fetch_add(1, Ordering::Relaxed), exact }
    }

    pub fn enter(&self) -> Entered {
        let cur = Current { id: self.id, exact: self.exact };
        Entered(CURRENT.with(|c| c.replace(Some(cur))))
    }

    /// Wait for the guessed counts' real values. Returns `true` when every
    /// count fit its capacity (or nothing speculated), `false` when the
    /// render must be redone. The capacities are already grown either way.
    pub async fn verify(self) -> anyhow::Result<bool> {
        let list = pending().lock().unwrap().remove(&self.id).unwrap_or_default();
        let mut fits = true;
        for p in list {
            let counts = p.fut.await.map_err(|e| anyhow::anyhow!("count readback: {e}"))?;
            let (raw_v, raw_i) = (counts[2], counts[3]);
            record(p.key, p.total, raw_v, raw_i);
            if raw_v > p.cap_visible || raw_i > p.cap_intersections {
                fits = false;
                #[cfg(test)]
                STATS.with(|s| s.set((s.get().0, s.get().1 + 1)));
            }
        }
        Ok(fits)
    }
}

impl Drop for Token {
    fn drop(&mut self) {
        // A step that bailed out early must not leak its readback.
        if let Ok(mut p) = pending().lock() {
            p.remove(&self.id);
        }
    }
}

/// Capacities `(visible, intersections)` the current render should use, or
/// `None` for the exact blocking path.
pub(crate) fn plan(img: glam::UVec2, total: u32, tile_count: u32) -> Option<(u32, u32)> {
    if !env_enabled() {
        return None;
    }
    let cur = CURRENT.with(Cell::get)?;
    if cur.exact || total == 0 {
        return None;
    }
    let (v, i) = match CAP_OVERRIDE.with(|o| *o.borrow()) {
        Some(c) => c,
        None => {
            let c = caps().lock().unwrap().get(&(img.x, img.y))?.for_total(total);
            (c.seen.0.max(c.before.0), c.seen.1.max(c.before.1))
        }
    };
    let v = v.clamp(1, total);
    let i = (i.max(1) as u64).min(v as u64 * tile_count as u64).max(1) as u32;
    Some((v, i))
}

/// Remember counts seen at this resolution (grow-only while the splat count
/// is unchanged).
pub(crate) fn record(key: Key, total: u32, visible: u32, intersections: u32) {
    let grow = |n: u32| ((n as f64 * HEADROOM).ceil() as u64 + HEADROOM_SLOTS as u64).min(u32::MAX as u64) as u32;
    let mut map = caps().lock().unwrap();
    let entry = map.entry(key).or_insert(Caps { total, seen: (0, 0), before: (0, 0) });
    *entry = entry.for_total(total);
    entry.seen = (entry.seen.0.max(grow(visible)).min(total.max(1)), entry.seen.1.max(grow(intersections)));
}

/// Hand the render's in-flight count readback to the armed token.
pub(crate) fn submit(
    fut: CountFuture,
    key: Key,
    total: u32,
    cap_visible: u32,
    cap_intersections: u32,
) {
    #[cfg(test)]
    STATS.with(|s| s.set((s.get().0 + 1, s.get().1)));
    if let Some(cur) = CURRENT.with(Cell::get) {
        pending().lock().unwrap().entry(cur.id).or_default().push(Pending {
            fut,
            key,
            total,
            cap_visible,
            cap_intersections,
        });
    }
}

/// Whether a token is entered (either mode), so exact counts are recorded.
pub(crate) fn tracking() -> bool {
    env_enabled() && CURRENT.with(Cell::get).is_some()
}

/// Test hook: force these capacities for renders on this thread until the
/// guard drops.
#[cfg(test)]
pub(crate) struct CapOverride(Option<(u32, u32)>);

#[cfg(test)]
impl CapOverride {
    pub(crate) fn set(caps: (u32, u32)) -> Self {
        Self(CAP_OVERRIDE.with(|o| o.borrow_mut().replace(caps)))
    }
}

#[cfg(test)]
impl Drop for CapOverride {
    fn drop(&mut self) {
        CAP_OVERRIDE.with(|o| *o.borrow_mut() = self.0);
    }
}

/// Test hook: turn speculation off on this thread (the old blocking path)
/// until the guard drops.
#[cfg(test)]
pub(crate) struct ForceExact(bool);

#[cfg(test)]
impl ForceExact {
    pub(crate) fn new() -> Self {
        Self(TEST_OFF.with(|o| o.replace(true)))
    }
}

#[cfg(test)]
impl Drop for ForceExact {
    fn drop(&mut self) {
        TEST_OFF.with(|o| o.set(self.0));
    }
}

/// Test hook: (speculative renders, overflows) on this thread so far.
#[cfg(test)]
pub(crate) fn stats() -> (u32, u32) {
    STATS.with(Cell::get)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_new_splat_count_starts_from_the_one_before_only() {
        // Sizes no other test renders at.
        let (key, img) = ((7, 100_003), glam::UVec2::new(7, 100_003));
        let token = Token::new(false);
        let _entered = token.enter();
        let plan = |total| plan(img, total, 1 << 20);
        assert_eq!(plan(10_000), None);
        record(key, 10_000, 4_000, 100_000);
        assert_eq!(plan(10_000), Some((5_064, 125_064)));
        // Twice as many splats, before any of them was drawn.
        assert_eq!(plan(20_000), Some((10_128, 250_128)));
        record(key, 20_000, 1_000, 10_000);
        assert_eq!(plan(20_000), Some((10_128, 250_128)));
        // Fewer: what was seen last, and no longer the first counts.
        assert_eq!(plan(15_000), Some((1_314, 12_564)));
        assert_eq!(plan(1_000), Some((1_000, 12_564)));
    }
}
