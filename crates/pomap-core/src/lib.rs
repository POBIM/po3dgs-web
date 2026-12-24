// SPDX-License-Identifier: Apache-2.0
// Adapted from POMap (f4d9086); see NOTICE.
//! POMap's SfM back end as a library that also compiles for `wasm32-unknown-unknown`.
//!
//! Features and matches come in as arrays ([`session::Session`]); COLMAP binaries go out
//! ([`colmap`]). The other modules are POMap's own sources with the file and GPU parts taken out,
//! kept close to the originals so that desktop fixes can be carried over with a diff.
//! Every number that decides a result (gates, trial counts, seeds) is the desktop's.

/// The modules below print progress as JSON lines, as the desktop app reads from stderr. Here the
/// same lines go to [`events`]; nothing is formatted when nobody listens.
macro_rules! eprintln {
    ($($arg:tt)*) => {
        if $crate::events::listening() {
            $crate::events::emit(&format!($($arg)*));
        }
    };
}

pub mod events;
pub mod solver;

pub mod ba;
pub mod coarse_to_fine;
pub mod completion;
pub mod consistency;
pub mod dual_fisheye;
pub mod features;
pub mod five_point;
pub mod focal;
pub mod geometry;
pub mod guided;
pub mod mapper;
pub mod matching;
pub mod model;
pub mod orientation;
pub mod pair_graph;
pub mod projection;
pub mod retrieval;
pub mod scene;

pub mod colmap;
pub mod session;
pub mod sift;
pub mod snapshot;
pub mod undistort;

pub use session::{Capture, ImageInput, LensModel, Options, Session};

/// The desktop logs its memory footprint at these points; there is nothing to ask in a browser.
mod memory {
    pub fn log(_at: &str) {}
}
