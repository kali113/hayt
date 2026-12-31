//! mac: heap slots put off while the slot builders' lock is busy
//! (`HAYT_METAL_SLOT_PUT_OFF`, on; `0` turns it off).
//!
//! A recording thread already collects the plain buffer, sampler and cleared
//! slots its draws read and makes them 64 at a time, all of them at the latest
//! at the next heap bind or the list's Close. Making them takes
//! `metal::memory::BUILDING` for reading, and a thread that came while title
//! memory was being released stood there in the middle of its draws. Now:
//!
//! - in the middle of a list the lock is only tried ([`make_free`]). Busy, the
//!   slots stay collected, and it is tried again [`AGAIN`] slots on;
//! - from [`MOST`] slots on, at a heap bind and at Close they are made as
//!   before, waiting for the lock: no list closes with a slot left to make;
//! - every batch lets the lock go about each [`PIECE`] slots ([`piece_end`]), so
//!   a release waits for one piece and not for a whole heap sync, and the
//!   threads queued behind that release wait less with it.
//!
//! Texture views are never put off: a draw needs at once which depth texture
//! or copied-back texture its slots show, and making the slot says that.
//!
//! A slot is still made whole under one hold, and what a piece's slots were
//! made from is noted before its hold ends. A release between two pieces so
//! finds the slots made from its memory, as one right after the batch does.
//!
//! Adapted from earlier GPL-3.0-or-later projects (see NOTICE).

#![cfg_attr(not(windows), allow(dead_code))]

/// Slots made under one hold of the lock (to the end of their stripe).
const PIECE: usize = 256;
/// Slots of a list collected before the lock is first tried, and between two tries.
pub(crate) const AGAIN: usize = 64;
/// Slots of a list from which on it waits for the lock.
const MOST: usize = 1024;

/// `HAYT_METAL_SLOT_PUT_OFF`: on unless it is `0`.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = rule(std::env::var("HAYT_METAL_SLOT_PUT_OFF").ok().as_deref());
        if !on {
            tracing::info!("HAYT_METAL_SLOT_PUT_OFF=0: heap slots wait for the slot builders' lock, and a batch holds it throughout");
        }
        on
    })
}

fn rule(value: Option<&str>) -> bool {
    value.is_none_or(|v| v.trim() != "0")
}

/// What to do with a list's collected slots in the middle of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Now {
    /// Too few yet, or the lock was busy a few slots ago.
    Collect,
    /// Make them if the lock is free.
    Try,
    /// Make them, waiting for the lock.
    Wait,
}

/// For `len` collected slots, of which `left` were left by the last try.
pub(crate) fn now(len: usize, left: usize, on: bool) -> Now {
    if len < AGAIN {
        Now::Collect
    } else if !on || len >= MOST {
        Now::Wait
    } else if len >= left + AGAIN {
        Now::Try
    } else {
        Now::Collect
    }
}

/// Where the piece of the ascending `slots` that starts at `from` ends: about
/// [`PIECE`] slots on, not inside a stripe of 256.
pub(crate) fn piece_end(slots: &[(u32, u64)], from: usize) -> usize {
    let mut end = (from + PIECE).min(slots.len());
    while end > from && end < slots.len() && slots[end].0 >> 8 == slots[end - 1].0 >> 8 {
        end += 1;
    }
    end
}

/// Makes `slots` piece by piece for as long as `free` gets the lock at once,
/// and leaves in `slots` those not made. Whether any was made: if not,
/// `slots` is as it was.
pub(crate) fn make_free<G>(
    slots: &mut Vec<(u32, u64)>,
    mut free: impl FnMut() -> Option<G>,
    mut make: impl FnMut(&[(u32, u64)], G),
) -> bool {
    let Some(first) = free() else { return false };
    // A slot's record is at one address, so any of a slot's entries will do.
    slots.sort_unstable_by_key(|s| s.0);
    slots.dedup_by_key(|s| s.0);
    let mut held = Some(first);
    let mut done = 0;
    while done < slots.len() {
        let Some(lock) = held.take().or_else(&mut free) else { break };
        let end = piece_end(slots, done);
        make(&slots[done..end], lock);
        done = end;
    }
    slots.drain(..done);
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::RwLock;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

    #[test]
    fn on_unless_zero() {
        assert!(rule(None) && rule(Some("1")) && rule(Some("")));
        assert!(!rule(Some("0")) && !rule(Some(" 0 ")));
    }

    #[test]
    fn tries_are_spaced_and_end_in_a_wait() {
        assert_eq!(now(63, 0, true), Now::Collect);
        assert_eq!(now(64, 0, true), Now::Try);
        // Busy at 64: not at each draw after it.
        assert_eq!(now(65, 64, true), Now::Collect);
        assert_eq!(now(128, 64, true), Now::Try);
        assert_eq!(now(1024, 1023, true), Now::Wait);
        // Off: as it was before.
        assert_eq!(now(63, 0, false), Now::Collect);
        assert_eq!(now(64, 0, false), Now::Wait);
    }

    #[test]
    fn pieces_cover_all_and_split_no_stripe() {
        let sets: [Vec<u32>; 5] = [vec![], vec![7], (0..256).collect(), (100..1700).collect(), (0..3000).map(|i| i * 37).collect()];
        for set in sets {
            let slots: Vec<(u32, u64)> = set.into_iter().map(|i| (i, 0)).collect();
            let mut from = 0;
            while from < slots.len() {
                let end = piece_end(&slots, from);
                assert!(end > from && end - from < PIECE + 256);
                assert!(end == slots.len() || slots[end].0 >> 8 != slots[end - 1].0 >> 8);
                from = end;
            }
            assert_eq!(from, slots.len());
        }
    }

    #[test]
    fn busy_leaves_every_slot_as_it_was() {
        let lock = RwLock::new(());
        let _writer = lock.write().unwrap();
        let mut slots = vec![(9, 90), (3, 30), (9, 90)];
        assert!(!make_free(&mut slots, || lock.try_read().ok(), |_, _| panic!("made under a writer")));
        assert_eq!(slots, [(9, 90), (3, 30), (9, 90)]);
    }

    #[test]
    fn busy_midway_leaves_the_rest() {
        let mut slots: Vec<(u32, u64)> = (0..600u32).rev().map(|i| (i, u64::from(i) * 32)).collect();
        slots.push((5, 160));
        let mut tries = 0;
        let mut made = Vec::new();
        let any = make_free(
            &mut slots,
            || {
                tries += 1;
                (tries <= 2).then_some(())
            },
            |piece, ()| made.extend_from_slice(piece),
        );
        assert!(any);
        assert_eq!(tries, 3);
        made.extend_from_slice(&slots);
        assert_eq!(slots[0].0, 512);
        // Each slot once, made or left.
        assert_eq!(made, (0..600u32).map(|i| (i, u64::from(i) * 32)).collect::<Vec<_>>());
    }

    /// Recorders against a writer that is always coming: the last, waiting
    /// make finds every slot still to make, none is made under the writer, and
    /// none keeps an older record than the title's last.
    #[test]
    fn nothing_is_lost_or_stale_against_a_writer() {
        const SLOTS: usize = 2048;
        let lock = RwLock::new(());
        let writing = AtomicBool::new(false);
        let stop = AtomicBool::new(false);
        std::thread::scope(|s| {
            s.spawn(|| {
                while !stop.load(Ordering::Relaxed) {
                    let _w = lock.write().unwrap();
                    writing.store(true, Ordering::SeqCst);
                    for _ in 0..2000 {
                        std::hint::spin_loop();
                    }
                    writing.store(false, Ordering::SeqCst);
                }
            });
            let recorders: Vec<_> = (0..4)
                .map(|_| {
                    s.spawn(|| {
                        let title: Vec<AtomicU64> = (0..SLOTS).map(|_| AtomicU64::new(0)).collect();
                        let ours: Vec<AtomicU64> = (0..SLOTS).map(|_| AtomicU64::new(0)).collect();
                        let make = |piece: &[(u32, u64)]| {
                            assert!(!writing.load(Ordering::SeqCst));
                            for &(i, _) in piece {
                                ours[i as usize].store(title[i as usize].load(Ordering::Relaxed), Ordering::Relaxed);
                            }
                        };
                        for list in 1..=20u64 {
                            let (mut slots, mut left) = (Vec::new(), 0);
                            for n in 0..SLOTS {
                                let i = n * 773 % SLOTS;
                                title[i].store(list << 32 | n as u64, Ordering::Relaxed);
                                slots.push((i as u32, 0));
                                match now(slots.len(), left, true) {
                                    Now::Collect => {}
                                    Now::Try => {
                                        make_free(&mut slots, || lock.try_read().ok(), |piece, _held| make(piece));
                                        left = slots.len();
                                    }
                                    Now::Wait => {
                                        let _held = lock.read().unwrap();
                                        make(&slots);
                                        slots.clear();
                                        left = 0;
                                    }
                                }
                                assert!(slots.len() < MOST);
                            }
                            // Close.
                            let held = lock.read().unwrap();
                            make(&slots);
                            drop(held);
                            for (i, slot) in ours.iter().enumerate() {
                                assert_eq!(slot.load(Ordering::Relaxed), title[i].load(Ordering::Relaxed), "slot {i} of list {list}");
                            }
                        }
                    })
                })
                .collect();
            let ended: Vec<_> = recorders.into_iter().map(|r| r.join()).collect();
            stop.store(true, Ordering::Relaxed);
            assert!(ended.iter().all(Result::is_ok));
        });
    }
}
