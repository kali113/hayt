//! mac: `HAYT_FLICKER_WATCH=1` (off by default): log lines for objects
//! that go black for one frame while their shape is right.
//! Two ways a draw reads nothing for one submission are told:
//!
//! - **Heap slots read while null.** A view heap slot of a texture the title
//!   placed itself is left null when a heap sync finds it rewritten
//!   (`HostHeap::mirror`, the views "made when a draw reads them"), and a
//!   slot whose texture is given up is left null too (`HostHeap::evict`).
//!   Such a slot is made only after the submission whose shaders read it
//!   through the heap (`crate::descriptor::make_read`), so those shaders
//!   read zeros for that one submission. Each slot left null is noted here
//!   with why ([`Why`]); after a submission whose shaders read some, one line
//!   says how many, why, and how many viewed a placed texture whose host
//!   texture was made already (those needed no null frame at all), with the
//!   first few slots.
//! - **Lists past the indirect budget.** The clamps of indirect records
//!   (`indirect-clamp.hlsl`) give each host list 2^27 vertex instances (mesh
//!   groups cost 128): the first record past it and every one after it run
//!   empty. After a submission in which a list's budget word is full, one
//!   line says how many lists.
//!
//! The lines carry the presented frame, which the per-frame `copy order this
//! frame` lines also carry, so a frame in a screen recording can be matched
//! to them by counting frames. Nothing changes in what is drawn.

// The callers are the Windows build's; the native build runs the tests.
#![cfg_attr(not(windows), allow(dead_code))]

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

/// Whether the watch is on: `HAYT_FLICKER_WATCH=1`, read once.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = rule(std::env::var("HAYT_FLICKER_WATCH").ok().as_deref());
        if on {
            tracing::info!(
                "HAYT_FLICKER_WATCH=1: a line after each submission whose shaders read heap slots left null \
                 (placed textures rewritten or given up), and after each in which a list ran past the indirect budget"
            );
        }
        on
    })
}

/// `HAYT_FLICKER_WATCH`'s rule: on only for `1`.
fn rule(value: Option<&str>) -> bool {
    value.map(str::trim) == Some("1")
}

/// Why a heap slot was left null until a shader reads it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Why {
    /// A heap sync found the slot rewritten with a view of a placed texture
    /// while it held a host view (it showed something until then).
    Shown,
    /// The same, for a slot that held no host view.
    Fresh,
    /// Its texture was given up (`crate::resource::evict`).
    GivenUp,
}


/// Per slot, why it was last left null (taken when a shader reads it).
static WHY: Mutex<Option<HashMap<u32, Why>>> = Mutex::new(None);

/// Slot `slot` was left null, until a shader reads it, for `why`.
pub(crate) fn nulled(slot: u32, why: Why) {
    if on() {
        note(&WHY, slot, why);
    }
}

fn note(map: &Mutex<Option<HashMap<u32, Why>>>, slot: u32, why: Why) {
    map.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new).insert(slot, why);
}



/// Slots that kept their old view instead of a null one
/// (`HAYT_PLACED_AT_ONCE=keep`) since the last line.
static KEPT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// A slot kept its old view until a shader reads it, instead of a null one.
pub(crate) fn kept_old() {
    if on() {
        KEPT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}













#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_watch_is_off_unless_it_is_1() {
        for off in [None, Some(""), Some("0"), Some("yes"), Some("true"), Some("2")] {
            assert!(!rule(off), "{off:?}");
        }
        assert!(rule(Some("1")));
        assert!(rule(Some(" 1 ")));
    }







}
