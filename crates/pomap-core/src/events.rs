// SPDX-License-Identifier: Apache-2.0
//! Progress lines of the ported modules, and the model they work on, each handed to one listener on
//! the calling thread.
//!
//! Lines from worker threads are dropped: they only report rejected pose candidates.
use crate::{model::Model, scene::Scene};
use std::cell::RefCell;

type Listener = Box<dyn FnMut(&str)>;
type Watcher = Box<dyn FnMut(&Model, &Scene)>;

thread_local! {
    static LISTENER: RefCell<Option<Listener>> = const { RefCell::new(None) };
    static WATCHER: RefCell<Option<Watcher>> = const { RefCell::new(None) };
}

/// Sends every progress line on this thread to `listener` until the guard is dropped.
#[must_use = "the listener is removed when the guard is dropped"]
pub fn listen(listener: impl FnMut(&str) + 'static) -> Guard {
    Guard(LISTENER.with(|slot| slot.borrow_mut().replace(Box::new(listener))))
}

/// Puts the previous listener back when dropped.
pub struct Guard(Option<Listener>);

impl Drop for Guard {
    fn drop(&mut self) {
        let previous = self.0.take();
        LISTENER.with(|slot| *slot.borrow_mut() = previous);
    }
}

pub(crate) fn listening() -> bool {
    LISTENER.with(|slot| slot.try_borrow().is_ok_and(|l| l.is_some()))
}

pub(crate) fn emit(line: &str) {
    LISTENER.with(|slot| {
        // A listener that itself triggers a line would recurse; that line is skipped.
        if let Ok(mut slot) = slot.try_borrow_mut()
            && let Some(listener) = slot.as_mut()
        {
            listener(line);
        }
    });
}

/// Shows `watcher` the model between two steps of the mapper on this thread, many times a second,
/// until the guard is dropped.
#[must_use = "the watcher is removed when the guard is dropped"]
pub fn watch(watcher: impl FnMut(&Model, &Scene) + 'static) -> Watching {
    Watching(WATCHER.with(|slot| slot.borrow_mut().replace(Box::new(watcher))))
}

/// Puts the previous watcher back when dropped.
pub struct Watching(Option<Watcher>);

impl Drop for Watching {
    fn drop(&mut self) {
        let previous = self.0.take();
        WATCHER.with(|slot| *slot.borrow_mut() = previous);
    }
}

pub(crate) fn show(model: &Model, scene: &Scene) {
    WATCHER.with(|slot| {
        if let Ok(mut slot) = slot.try_borrow_mut()
            && let Some(watcher) = slot.as_mut()
        {
            watcher(model, scene);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::rc::Rc;

    #[test]
    fn lines_reach_the_listener_only_while_the_guard_lives() {
        let seen = Rc::new(RefCell::new(Vec::new()));
        eprintln!("before");
        {
            let sink = seen.clone();
            let _guard = listen(move |line| {
                sink.borrow_mut().push(line.to_owned());
                // Must not panic or recurse.
                eprintln!("from inside");
            });
            eprintln!("{} {}", "one", 1);
            {
                let _inner = listen(|_| {});
                eprintln!("hidden");
            }
            eprintln!("two");
        }
        eprintln!("after");
        assert_eq!(*seen.borrow(), ["one 1", "two"]);
    }
}
