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

    #[test]
    fn a_slot_left_null_is_told_once_with_its_last_reason() {
        let map = Mutex::new(None);
        assert_eq!(take_from(&map, 7), None, "nothing noted yet");
        note(&map, 7, Why::Fresh);
        note(&map, 7, Why::Shown);
        note(&map, 9, Why::GivenUp);
        assert_eq!(take_from(&map, 7), Some(Why::Shown), "the last reason");
        assert_eq!(take_from(&map, 7), None, "taken once");
        assert_eq!(take_from(&map, 9), Some(Why::GivenUp));
    }

    fn placed(made_already: bool) -> Option<Placed> {
        Some(Placed { address: 0x7059_0e00_00, width: 512, height: 256, mips: 10, format: 71, made_already })
    }

    #[test]
    fn a_submission_with_no_null_reads_has_no_line() {
        assert_eq!(reads_line(3, 40, &[]), None);
    }

    #[test]
    fn null_reads_are_counted_by_reason_and_the_shown_ones_named_first() {
        let reads = [
            Read { slot: 30, why: Some(Why::Fresh), placed: placed(false) },
            Read { slot: 50, why: Some(Why::Shown), placed: placed(true) },
            Read { slot: 10, why: Some(Why::GivenUp), placed: None },
            Read { slot: 20, why: None, placed: placed(true) },
            Read { slot: 40, why: Some(Why::Shown), placed: placed(false) },
        ];
        assert_eq!(
            tally(&reads),
            Tally { null: 5, shown: 2, fresh: 1, given_up: 1, untold: 1, made_already: 2 }
        );
        let line = reads_line(1413, 77, &reads).unwrap();
        assert!(line.contains("frame=1413 null=5 of 77 first reads"), "{line}");
        assert!(line.contains("rewritten while shown 2, first view 1, given up 1, untold 1"), "{line}");
        assert!(line.contains("host texture made already 2"), "{line}");
        let first = line.find("; slot 40 rewritten while shown").expect("slot 40 named");
        let second = line.find("; slot 50 rewritten while shown 0x70590e0000 512x256 mips 10 format 71 made already");
        let fresh = line.find("; slot 30 first view").expect("slot 30 named");
        assert!(second.is_some_and(|s| first < s && s < fresh), "shown slots first, by slot: {line}");
        assert!(line.contains("; slot 10 given up"), "{line}");
        assert!(!line.contains("more"), "all five named: {line}");
    }

    #[test]
    fn past_the_named_slots_the_rest_are_counted() {
        let reads: Vec<Read> = (0..NAMED as u32 + 3).map(|slot| Read { slot, why: None, placed: None }).collect();
        let line = reads_line(0, reads.len(), &reads).unwrap();
        assert_eq!(line.matches("; slot ").count(), NAMED);
        assert!(line.ends_with("; 3 more"), "{line}");
    }

    #[test]
    fn slots_that_kept_their_view_have_a_line_only_when_there_are_some() {
        assert_eq!(kept_line(4, 0), None);
        assert!(kept_line(4, 3).unwrap().ends_with("frame=4 kept=3"));
    }

    #[test]
    fn a_full_budget_word_is_a_list_past_the_budget() {
        assert!(!past_budget(0));
        assert!(!past_budget(BUDGET - 1), "spent all but one: every record fitted");
        assert!(past_budget(BUDGET), "what the clamp writes once a record does not fit");
        assert_eq!(budget_line(5, &[0, 12, BUDGET - 1]), None);
        let line = budget_line(5, &[BUDGET, 12, BUDGET, 90]).unwrap();
        assert!(line.contains("frame=5 lists=2 of 4 with a budget; most spent by another 90"), "{line}");
    }
}
