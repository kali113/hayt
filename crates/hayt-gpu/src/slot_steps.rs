//! mac: the lists' slot steps at submission (`Step::Slot` in
//! `crate::host`'s `HostList::run_deferred`), counted on a line every five
//! seconds, and with `HAYT_SLOT_STEPS` made with fewer census lock takes
//! and clock reads.
//!
//! A slot step brings the buffer range of the view now in a table slot that
//! a draw read up to date: the title may have written the slot again
//! between the draw and the submission (`crate::draw`'s `table_entry`
//! defers one per table slot of a list's draws, samplers aside, once per
//! list until a title copy). Each looks the slot up under the heap's census
//! lock, holds that lock while it asks for the refresh, and reads the clock
//! (`run_deferred` times every step).
//!
//! `HAYT_SLOT_STEPS`:
//!
//! - unset, `0` or `off`: as before, counted for the line.
//! - `batch`: the slot steps of a list are looked up [`CHUNK`] at a time
//!   under one take of each heap's census lock, when the loop reaches the
//!   first of them, up to the next `Step::Host` (work that may make a view
//!   again). Each step then asks for its refresh as before at its own place
//!   among the steps: the clean check and the ask are made then, not at the
//!   lookup. And a slot or refresh step that follows one of its own kind
//!   reads no clock: a step is timed from its start to the next one's, so
//!   the kinds' sums on the `serial path` line stay the same.
//! - `verify`: `batch`'s lookups, and each step looks its slot up again as
//!   before; the line counts the steps where the two differ, and the step
//!   uses the second lookup (the old answer).
//!
//! Why the earlier lookup finds what the step's own would: between the two
//! only steps run that make no view (refreshes, title copies into title
//! memory, GPU writes, textures, heap and page-table walks, and `Step::Own`,
//! whose work writes only the list's own memory and our flags), so nothing
//! on this thread changes the census; and the title may not write a slot
//! that lists it submitted read before they ran (D3D12's rule for
//! descriptors), so its threads should not either. `verify` counts it if
//! they do. A list run with a gate (`HAYT_FLIGHTS`: the submission beside
//! may be finished before any step) keeps the old way.

#![cfg_attr(not(windows), allow(dead_code))]












#[cfg(windows)]

#[cfg(windows)]
mod lookups {




}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_knows_its_values() {
        assert_eq!(mode_from(None), Some(Mode::Off));
        for off in ["", "0", "off", " off "] {
            assert_eq!(mode_from(Some(off)), Some(Mode::Off), "{off:?}");
        }
        assert_eq!(mode_from(Some("batch")), Some(Mode::Batch));
        assert_eq!(mode_from(Some("1")), Some(Mode::Batch));
        assert_eq!(mode_from(Some("verify")), Some(Mode::Verify));
        assert_eq!(mode_from(Some("fast")), None);
    }

    #[test]
    fn the_line_gives_counts_per_frame() {
        let mut n = [0u64; COUNTS];
        n[STEPS] = 1000;
        n[LISTS] = 20;
        n[BUFFERS] = 400;
        n[ASKED] = 30;
        n[TAKES] = 50;
        n[WAITS] = 5;
        n[WAIT_NS] = 3_000_000;
        n[DIFFS] = 0;
        let off = line(Mode::Off, &n, 0, 10.0);
        assert!(off.starts_with("slot steps (HAYT_SLOT_STEPS=off): 100/frame in 2 lists, 40 of them buffer views, 3 asked"), "{off}");
        assert!(off.contains("census lock takes 5/frame, 0.5 of them waited, 0.30 ms/frame"), "{off}");
        assert!(!off.contains("verify"), "{off}");
        let verify = line(Mode::Verify, &n, 7, 10.0);
        assert!(verify.ends_with("; verify: 0.0 steps/frame looked up differently (7 since the start)"), "{verify}");
    }

    #[cfg(windows)]
    mod lookups {
        use super::super::*;
        use crate::bindless::{Seen, Viewed};
        use crate::shadow::Shadow;
        use std::sync::Arc;

        /// What a slot holds: a buffer range (copy, address, bytes), a texture
        /// (copy `usize::MAX`), or nothing.
        type What = Option<(usize, u64, u64)>;
        /// A heap's slots and what each holds.
        type Heap = Vec<(u32, What)>;

        /// A constructed list's step: a slot step, another step, or our own
        /// work that writes a slot again (`Step::Host`: the end of a chunk).
        #[derive(Clone)]
        enum Step {
            Slot(usize, u32),
            Other,
            Host(usize, u32, What),
            /// A slot written again where no step may (a title thread
            /// writing a slot a submitted list reads): `verify` counts it.
            Behind(usize, u32, What),
        }

        /// `n` host copies of test memory of 4 KiB each, registered (none:
        /// no host GPU here), and what unregisters them.
        fn copies(memory: &[u8], n: u64) -> (Option<Vec<Arc<Shadow>>>, impl Fn() + use<>) {
            let at = memory.as_ptr() as u64;
            for k in 0..n {
                crate::shadow::register((at + 0x1000 * k) as usize, at + 0x1000 * k, 0x1000);
            }
            let release = move || {
                for k in 0..n {
                    crate::shadow::unregister((at + 0x1000 * k) as usize, at + 0x1000 * k);
                }
            };
            let found: Option<Vec<_>> = (0..n).map(|k| crate::shadow::find(at + 0x1000 * k, 0x1000)).collect();
            (found, release)
        }

        fn seen(copies: &[Arc<Shadow>], what: What) -> Option<Seen> {
            what.map(|(k, from, len)| match k {
                usize::MAX => Seen::Texture(from as usize),
                k => Seen::Buffer(copies[k].clone(), from, len, false),
            })
        }

        struct Rng(u64);

        impl Rng {
            fn next(&mut self) -> u64 {
                self.0 ^= self.0 << 13;
                self.0 ^= self.0 >> 7;
                self.0 ^= self.0 << 17;
                self.0
            }
        }

        /// What a slot holds at random: a buffer range of one of the copies,
        /// a texture, or nothing.
        fn any(rng: &mut Rng, at: u64, copies: usize) -> What {
            match rng.next() % 5 {
                0 => None,
                1 | 2 => Some((usize::MAX, 0x5000 + rng.next() % 64, 0)),
                _ => {
                    let k = (rng.next() % copies as u64) as usize;
                    Some((k, at + 0x1000 * k as u64 + (rng.next() % 64) * 16, 16 + rng.next() % 512))
                }
            }
        }

        /// What a run asked for, in order (copy, address, bytes), what each
        /// slot step found, and the counts.
        type Ran = (Vec<(usize, usize, usize)>, Vec<Option<(usize, usize, usize)>>, [u64; COUNTS]);

        /// Runs `steps` over heaps filled as `fill` in `mode`. `bounded`:
        /// chunks end at a `Step::Host` (as `run_deferred`'s), or not (to
        /// show the test sees it).
        fn run(
            mode: Mode,
            copies: &[Arc<Shadow>],
            fill: &[Heap],
            steps: &[Step],
            bounded: bool,
        ) -> Ran {
            let heaps: Vec<Arc<Viewed>> = fill
                .iter()
                .map(|slots| {
                    let viewed = Arc::new(Viewed::new(false));
                    for &(slot, what) in slots {
                        viewed.set_seen(slot, seen(copies, what));
                    }
                    viewed
                })
                .collect();
            let mut slots = Slots::with_mode(mode);
            let mut asked = Vec::new();
            for (at, step) in steps.iter().enumerate() {
                match *step {
                    Step::Slot(heap, index) => {
                        let rest = || {
                            steps[at..]
                                .iter()
                                .enumerate()
                                .take_while(|(_, s)| !bounded || !matches!(s, Step::Host(..)))
                                .filter_map(|(k, s)| match *s {
                                    Step::Slot(h, i) => Some((at + k, &heaps[h], i)),
                                    _ => None,
                                })
                        };
                        slots.step(at, &heaps[heap], index, rest, |s, a, l| {
                            asked.push((Arc::as_ptr(s) as usize, a, l))
                        });
                    }
                    Step::Other => {}
                    Step::Host(heap, index, what) | Step::Behind(heap, index, what) => {
                        heaps[heap].set_seen(index, seen(copies, what));
                    }
                }
            }
            (asked, slots.found().to_vec(), slots.counts())
        }

        /// A constructed submission of lists over two heaps whose slots hold
        /// buffer ranges of eight copies, textures or nothing; some slots
        /// written again by our own work between steps (`Step::Host`).
        fn constructed(at: u64, copies: usize) -> (Vec<Heap>, Vec<Step>) {
            let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
            let fill: Vec<Vec<_>> = (0..2)
                .map(|_| (0..2000u32).map(|slot| (slot, any(&mut rng, at, copies))).collect())
                .collect();
            let mut steps = Vec::new();
            for i in 0..6000u32 {
                let heap = usize::from(rng.next().is_multiple_of(4));
                match rng.next() % 50 {
                    0..=39 => steps.push(Step::Slot(heap, (rng.next() % 2100) as u32)),
                    40..=48 => steps.push(Step::Other),
                    _ => {
                        // Our own work writes a slot, then a step reads it.
                        let slot = (rng.next() % 2000) as u32;
                        steps.push(Step::Slot(heap, slot));
                        steps.push(Step::Host(heap, slot, any(&mut rng, at, copies)));
                        steps.push(Step::Slot(heap, slot));
                    }
                }
                // A slot written again often enough that a chunk passes it.
                if i.is_multiple_of(97) {
                    steps.push(Step::Host(0, (rng.next() % 2000) as u32, any(&mut rng, at, copies)));
                }
            }
            (fill, steps)
        }

        /// mac: `batch` and `verify` ask for the same ranges in the same
        /// order as the old way, over a constructed submission with slots
        /// written again by our own work between its steps, and `verify`
        /// finds no difference; fewer census lock takes.
        #[test]
        fn batched_lookups_ask_what_the_old_steps_asked() {
            let memory = vec![0u8; 0x8000];
            let (Some(copies), release) = copies(&memory, 8) else {
                return; // no host GPU here
            };
            let (fill, steps) = constructed(memory.as_ptr() as u64, copies.len());
            let (old, old_found, off) = run(Mode::Off, &copies, &fill, &steps, true);
            let (batched, batch_found, batch) = run(Mode::Batch, &copies, &fill, &steps, true);
            let (verified, verify_found, verify) = run(Mode::Verify, &copies, &fill, &steps, true);
            release();
            let slot_steps = steps.iter().filter(|s| matches!(s, Step::Slot(..))).count() as u64;
            assert_eq!(off[STEPS], slot_steps);
            assert_eq!(old_found.len() as u64, slot_steps);
            let buffers = old_found.iter().filter(|f| f.is_some()).count();
            assert!(buffers > 1000 && buffers < old_found.len() - 1000, "buffer views and others: {buffers}");
            assert_eq!(batch_found, old_found, "batch finds what the old steps found");
            assert_eq!(verify_found, old_found, "verify finds what the old steps found");
            assert_eq!(batched, old, "batch asks as the old steps did");
            assert_eq!(verified, old, "verify asks as the old steps did");
            assert_eq!(verify[DIFFS], 0, "verify finds no difference");
            for counts in [batch, verify] {
                assert_eq!(counts[STEPS], off[STEPS]);
                assert_eq!(counts[BUFFERS], off[BUFFERS]);
                assert_eq!(counts[ASKED], off[ASKED]);
            }
            assert_eq!(off[TAKES], slot_steps, "the old way: a take a step");
            assert!(batch[TAKES] * 10 < off[TAKES], "batch: {} takes against {}", batch[TAKES], off[TAKES]);
            assert_eq!(verify[TAKES], batch[TAKES] + slot_steps, "verify: batch's takes and one a step");
        }

        /// mac: the test above sees a lookup made too early: chunks that run
        /// past our own work writing a slot ask for the old range.
        #[test]
        fn lookups_past_our_own_work_would_ask_amiss() {
            let memory = vec![0u8; 0x8000];
            let (Some(copies), release) = copies(&memory, 8) else {
                return; // no host GPU here
            };
            let (fill, steps) = constructed(memory.as_ptr() as u64, copies.len());
            let (_, old, _) = run(Mode::Off, &copies, &fill, &steps, true);
            let (_, unbounded, _) = run(Mode::Batch, &copies, &fill, &steps, false);
            let (_, verified, verify) = run(Mode::Verify, &copies, &fill, &steps, false);
            release();
            let stale = unbounded.iter().zip(&old).filter(|(a, b)| a != b).count() as u64;
            assert!(stale > 10, "past a rewrite, a chunk's lookups are stale: {stale}");
            assert_eq!(verify[DIFFS], stale, "and verify counts each of them");
            assert_eq!(verified, old, "verify uses the step's own lookup");
        }

        /// mac: a slot written again behind the steps' backs (as a title
        /// thread could) after its chunk was looked up: `verify` counts it
        /// and asks for the new range, `batch` for the one it looked up.
        #[test]
        fn verify_counts_a_slot_written_behind_a_chunk() {
            let memory = vec![0u8; 0x8000];
            let (Some(copies), release) = copies(&memory, 2) else {
                return; // no host GPU here
            };
            let at = memory.as_ptr() as u64;
            let (a, b) = (Some((0, at, 64)), Some((1, at + 0x1000, 128)));
            let fill = vec![vec![(1, a), (2, a), (3, None)]];
            let steps = [Step::Slot(0, 1), Step::Behind(0, 2, b), Step::Slot(0, 2), Step::Slot(0, 3)];
            let (_, old, _) = run(Mode::Off, &copies, &fill, &steps, true);
            let (_, batched, batch) = run(Mode::Batch, &copies, &fill, &steps, true);
            let (_, verified, verify) = run(Mode::Verify, &copies, &fill, &steps, true);
            release();
            let (pa, pb) = (Arc::as_ptr(&copies[0]) as usize, Arc::as_ptr(&copies[1]) as usize);
            let (a, b) = (Some((pa, at as usize, 64)), Some((pb, at as usize + 0x1000, 128)));
            assert_eq!(old, [a, b, None]);
            assert_eq!(batched, [a, a, None], "batch: the chunk's lookup");
            assert_eq!(batch[TAKES], 1, "one take for the three steps");
            assert_eq!(verified, old, "verify finds what the old way found");
            assert_eq!(verify[DIFFS], 1);
        }

        /// mac: more slot steps than a chunk holds take the lock once a
        /// chunk per heap.
        #[test]
        fn a_chunk_holds_at_most_its_steps() {
            let memory = vec![0u8; 0x1000];
            let (Some(copies), release) = copies(&memory, 1) else {
                return; // no host GPU here
            };
            let at = memory.as_ptr() as u64;
            let fill = vec![(0..1000u32).map(|s| (s, Some((0, at + u64::from(s % 64) * 16, 16)))).collect(); 2];
            let n = 3 * CHUNK + 5;
            let steps: Vec<Step> = (0..n).map(|i| Step::Slot(i % 2, i as u32)).collect();
            let (_, old, _) = run(Mode::Off, &copies, &fill, &steps, true);
            let (_, batched, batch) = run(Mode::Batch, &copies, &fill, &steps, true);
            release();
            assert_eq!(batched, old);
            // 4 chunks (128, 128, 128, 5 steps), each over both heaps.
            assert_eq!(batch[TAKES], 8);
        }

        /// What a slot step's lookup costs, the old way against `batch`: over
        /// 2,000 slots (and, in a release build, 400,000, whose lookups miss
        /// the caches as a world heap's do), in the steps' order and at
        /// random, alone and with a thread writing other slots of the heap
        /// as title threads do (prints; asserts nothing on time).
        #[test]
        fn slot_step_lookups_cost() {
            let memory = vec![0u8; 0x8000];
            let (Some(copies), release) = copies(&memory, 8) else {
                return; // no host GPU here
            };
            let at = memory.as_ptr() as u64;
            let sizes: &[u32] = if cfg!(debug_assertions) { &[2000] } else { &[2000, 400_000] };
            for &size in sizes {
                let mut rng = Rng(7);
                let heap = Arc::new(Viewed::new(false));
                for slot in 0..size {
                    heap.set_seen(slot, seen(&copies, any(&mut rng, at, copies.len())));
                }
                let steps: Vec<Step> =
                    (0..20_000u32).map(|_| Step::Slot(0, (rng.next() % u64::from(size)) as u32)).collect();
                let time = |mode: Mode| {
                    let mut slots = Slots::with_mode(mode);
                    let began = std::time::Instant::now();
                    for (at, step) in steps.iter().enumerate() {
                        let Step::Slot(_, index) = *step else { continue };
                        // The clock read `run_deferred` makes per step the old way.
                        if mode == Mode::Off {
                            std::hint::black_box(std::time::Instant::now());
                        }
                        let rest = || {
                            steps[at..].iter().enumerate().filter_map(|(k, s)| match *s {
                                Step::Slot(_, i) => Some((at + k, &heap, i)),
                                _ => None,
                            })
                        };
                        slots.step(at, &heap, index, rest, |s, a, l| {
                            std::hint::black_box((s, a, l));
                        });
                    }
                    let ns = began.elapsed().as_nanos() as f64 / steps.len() as f64;
                    (ns, slots.counts())
                };
                for writer in [false, true] {
                    let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
                    let thread = writer.then(|| {
                        let (heap, stop, copies) = (heap.clone(), stop.clone(), copies.clone());
                        std::thread::spawn(move || {
                            let mut rng = Rng(11);
                            while !stop.load(Relaxed) {
                                let slot = size + (rng.next() % 1000) as u32;
                                heap.set_seen(slot, seen(&copies, any(&mut rng, at, copies.len())));
                                for _ in 0..200 {
                                    std::hint::spin_loop();
                                }
                            }
                        })
                    });
                    for mode in [Mode::Off, Mode::Batch, Mode::Off, Mode::Batch] {
                        let (ns, n) = time(mode);
                        println!(
                            "slot_steps: {size} slots, {} {}: {ns:.0} ns a step; takes {}, {} waited ({:.2} ms)",
                            mode.name(),
                            if writer { "with a writer" } else { "alone" },
                            n[TAKES],
                            n[WAITS],
                            n[WAIT_NS] as f64 / 1e6,
                        );
                    }
                    stop.store(true, Relaxed);
                    if let Some(thread) = thread {
                        thread.join().unwrap();
                    }
                }
            }
            release();
        }
    }
}
