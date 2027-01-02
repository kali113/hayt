//! mac: `HAYT_FLIGHTS_FOOTPRINT=fast|verify` (off by default, and only
//! with flights, `HAYT_FLIGHTS=1`): how the footprint of the submission
//! left ([`Footprint`]) is worked out, and the clocks of its parts on the
//! flights line (every flights arm).
//!
//! The walk ([`Footprint::of`], off): for every entry of the heaps its lists
//! ran with (one per list per heap, so the same heap many times), every hull
//! of that census under its lock, a set insert for each unordered one; the
//! join of those copies' whole ranges with its declared and bottom-of-pipe
//! ranges; under the guard lock, the other addresses of every page of them;
//! the kept memory.
//!
//! With `fast`: each census keeps the copies it views for unordered access
//! as they come and go (`crate::bindless::unordered_copies`: a set with a
//! generation, given anew under the census lock whenever a copy comes or
//! goes), so the heap part of a footprint is the union of its distinct
//! heaps' sets: kept whole from the last footprint while no generation and
//! no link between addresses (`crate::watch::links_made`, `links_gone`)
//! moved, with those pages' other addresses; else made again from what the
//! censuses keep (no walk of every hull). Only the declared part is worked
//! out each time, with its own other addresses. The result is the walk's:
//! the other addresses of a union of ranges are those of each range
//! together (a page's links do not depend on which range named it).
//!
//! With `verify`: both, the walk's taken (as with the switch off), and the
//! two compared part by part (title-memory programs, spans, other
//! addresses, copies); counted as not compared if a census's set or a link
//! moved between them.

use super::*;



/// How footprints are worked out.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Mode {
    /// The walk, as before (the switch off).
    Walk,
    /// From what the censuses keep.
    Fast,
    /// Both, compared; the walk's taken.
    Verify,
}

/// In the tests a difference fails the test that made it (the flights
/// tests run with `HAYT_FLIGHTS_FOOTPRINT=verify` too), but in the one
/// that makes one on purpose.
#[cfg(test)]
static DIFFERENCE_MEANT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// `HAYT_FLIGHTS_FOOTPRINT`, read once.
fn named() -> Mode {
    static NAMED: OnceLock<Mode> = OnceLock::new();
    *NAMED.get_or_init(|| {
        let value = std::env::var("HAYT_FLIGHTS_FOOTPRINT").unwrap_or_default();
        let mode = match value.trim() {
            "" | "0" | "off" | "walk" => Mode::Walk,
            v if v.eq_ignore_ascii_case("fast") => Mode::Fast,
            v if v.eq_ignore_ascii_case("verify") => Mode::Verify,
            v => {
                tracing::warn!("HAYT_FLIGHTS_FOOTPRINT={v} is not fast or verify: the footprints are walked");
                Mode::Walk
            }
        };
        if mode != Mode::Walk {
            tracing::info!(
                "HAYT_FLIGHTS_FOOTPRINT={value}: with HAYT_FLIGHTS=1, the footprint of the submission left is \
                 made from the copies each heap's census keeps for unordered access (kept whole while no census's \
                 set and no link between addresses moved), and only its declared part is worked out each time{}",
                if mode == Mode::Verify {
                    "; verify: the walk is made too and taken, and the two are compared on the flights line"
                } else {
                    ""
                }
            );
        }
        mode
    })
}

/// Whether a census made now keeps its unordered copies
/// (`crate::bindless::Viewed::with_copies`): the switch is fast or verify.
pub(crate) fn census_keeps() -> bool {
    named() != Mode::Walk
}
























/// Fast footprints, heap parts kept whole, and differences found so far
/// (tests).
#[cfg(test)]
pub(in crate::host) fn counts() -> (u64, u64, u64) {
    (FAST[F_FOOTPRINTS].load(Relaxed), FAST[F_WHOLE].load(Relaxed), DIFFERENCES.load(Relaxed))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Taken first by the tests here: they read [`LAST`] and the counts by
    /// how much their own calls moved them, and each one's links and heap
    /// parts would land in the other's (a poisoned lock still serves).
    static SERIAL: Mutex<()> = Mutex::new(());

    /// A [`Left`] that ran with `heaps`, declared `declared`, with
    /// bottom-of-pipe writes `writes` (no lists).
    fn left(heaps: Vec<std::sync::Arc<crate::bindless::Viewed>>, declared: Vec<(usize, usize)>, writes: Vec<(u64, u64)>) -> Left {
        Left {
            value: 0,
            signalled: false,
            stood: true,
            lists: Vec::new(),
            writes,
            signals: Vec::new(),
            memory: false,
            declared,
            values: Vec::new(),
            uploads: false,
            ran: Ran { gpu: Duration::ZERO, removed_in: None, batch: Default::default(), heaps, traced: false },
            marked: false,
        }
    }

    /// Whether host copies can be made here (a host GPU, under Wine).
    fn host_copies() -> bool {
        let probe = vec![0u8; 0x1000];
        let at = probe.as_ptr() as u64;
        crate::shadow::register(at as usize, at, 0x1000);
        let found = crate::shadow::find(at, 0x1000).is_some();
        crate::shadow::unregister(at as usize, at);
        found
    }

    /// The parts [`differences`] compares, as plain values.
    type Parts = (bool, Vec<(usize, usize)>, Vec<(usize, usize)>, Vec<usize>);

    fn parts(f: &Footprint) -> Parts {
        (f.landing.every, f.landing.spans.iter().collect(), f.landing.others.iter().collect(), f.written.sorted())
    }

    /// The fast footprint of constructed submissions is the walk's: heaps
    /// that keep their copies and one that does not, the same heap many
    /// times, unordered and shader views coming and going at random, views
    /// of copies far apart and next to each other, declared ranges and
    /// bottom-of-pipe words over and beside them, pages of them linked to
    /// other addresses and those links taken away; with the heap part kept
    /// whole when nothing moved. Needs host copies (Wine; skipped without).
    #[test]
    fn a_fast_footprint_is_the_walks() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        if !host_copies() {
            eprintln!("skipped: no host copies here");
            return;
        }
        let page = crate::watch::PAGE;
        // Six copies of a page each: four apart, two side by side.
        let memory = crate::watch::tests::pool(12);
        let starts: Vec<usize> = [0usize, 2, 4, 6, 9, 10].iter().map(|k| memory + k * page).collect();
        for &at in &starts {
            crate::shadow::register(at, at as u64, page as u64);
        }
        let release = || {
            for &at in &starts {
                crate::shadow::unregister(at, at as u64);
            }
        };
        let Some(copies) = starts.iter().map(|&at| crate::shadow::find(at as u64, page as u64)).collect::<Option<Vec<_>>>()
        else {
            release();
            return; // no host copies here
        };
        let heaps = [true, true, false].map(|keeps| std::sync::Arc::new(crate::bindless::Viewed::with_copies(false, false, keeps)));
        let mut rng = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        // Another address for a page of the third copy and of a declared page.
        let other = crate::watch::tests::pool(2);
        let declared_page = memory + 11 * page;
        crate::watch::title_memory_aliased(other, &[starts[2]]);
        crate::watch::title_memory_aliased(other + page, &[declared_page]);
        let (mut compared, mut whole) = (0, 0);
        // Footprints with the copy's other address, with the declared page's.
        let mut seen_others = [0; 2];
        for step in 0..3000u32 {
            let heap = &heaps[(next() % 3) as usize];
            let slot = (next() % 40) as u32;
            let seen = (next() % 5 != 0).then(|| {
                let k = (next() % 6) as usize;
                let from = (next() % 16) * 64;
                crate::bindless::Seen::Buffer(copies[k].clone(), (starts[k] as u64) + from, 64 + next() % 256, next() % 2 == 0)
            });
            heap.set_seen(slot, seen);
            // A link taken away for a while, and made again.
            if step % 500 == 250 {
                crate::watch::title_memory_remapped(other, page);
            }
            if step % 500 == 400 {
                crate::watch::title_memory_aliased(other, &[starts[2]]);
            }
            if step % 3 != 0 {
                continue;
            }
            let picks: Vec<usize> = (0..1 + next() % 6).map(|_| (next() % 3) as usize).collect();
            let all_kept = picks.iter().all(|&k| k < 2);
            let entries: Vec<_> = picks.iter().map(|&k| heaps[k].clone()).collect();
            let declared = if next() % 2 == 0 { vec![(declared_page + 0x40, declared_page + 0x80)] } else { vec![] };
            let writes = if next() % 3 == 0 { vec![(starts[1] as u64 + 0x100, 8)] } else { vec![] };
            let l = left(entries, declared, writes);
            // Tests elsewhere make links and (with the switch on) footprints.
            let (made, links_then) = (counts().0, links());
            let a = fast(&l);
            // Twice: the second one is the first's heap part kept whole
            // (nothing moved), but with a census that keeps nothing.
            let (_, before, _) = counts();
            let b = fast(&l);
            let (footprints, after, _) = counts();
            if footprints - made == 2 && links() == links_then {
                assert_eq!(after - before, u64::from(all_kept), "step {step}: kept whole only where every census keeps");
            }
            whole += after - before;
            let walked = Footprint::of(&l);
            assert_eq!(parts(&a), parts(&walked), "step {step}");
            assert_eq!(parts(&b), parts(&walked), "step {step}, kept");
            assert_eq!(differences(&walked, &a), [false; 4]);
            for &at in &starts {
                assert_eq!(walked.written.contains(at), a.written.contains(at), "step {step}");
            }
            for (k, at) in [other, other + page].into_iter().enumerate() {
                seen_others[k] += usize::from(walked.landing.others.touches(at, page));
            }
            compared += 1;
        }
        crate::watch::title_memory_remapped(other, 2 * page);
        assert!(compared >= 1000, "{compared}");
        assert!(whole > 0, "heap parts are kept whole too");
        assert!(seen_others.iter().all(|&n| n > 10), "other addresses of both parts are compared: {seen_others:?}");
        // With title-memory programs: all of it, as the walk.
        let mut l = left(heaps.to_vec(), vec![], vec![]);
        l.memory = true;
        let (a, walked) = (fast(&l), Footprint::of(&l));
        assert!(a.landing.every && walked.landing.every);
        assert_eq!(differences(&walked, &a), [false; 4]);
        drop(heaps);
        release();
    }

    /// `verify` takes the walk and counts what differs: a fast heap part
    /// made wrong on purpose (a copy left out of what was kept) is counted,
    /// a right one is not.
    #[test]
    fn verify_counts_a_footprint_that_differs() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        if !host_copies() {
            eprintln!("skipped: no host copies here");
            return;
        }
        let page = crate::watch::PAGE;
        let memory = crate::watch::tests::pool(2);
        crate::shadow::register(memory, memory as u64, page as u64);
        let Some(copy) = crate::shadow::find(memory as u64, page as u64) else {
            crate::shadow::unregister(memory, memory as u64);
            return; // no host copies here
        };
        let heap = std::sync::Arc::new(crate::bindless::Viewed::with_copies(false, false, true));
        heap.set_seen(0, Some(crate::bindless::Seen::Buffer(copy.clone(), memory as u64, 0x100, true)));
        let l = left(vec![heap.clone()], vec![], vec![]);
        let (_, _, before) = counts();
        let taken = verify(&l);
        assert_eq!(counts().2, before, "a right one");
        assert_eq!(parts(&taken), parts(&Footprint::of(&l)), "the walk's is taken");
        assert!(taken.written.contains(std::sync::Arc::as_ptr(&copy) as usize));
        // The kept heap part made wrong: no copies, at the right key. Again
        // while a test elsewhere moved a link or kept a heap part of its own
        // first (this one is then made again, right, and not counted).
        let ours = std::sync::Arc::as_ptr(&heap) as usize;
        for _ in 0..100 {
            {
                let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(part) =
                    last.as_ref().filter(|p| matches!(p.key.as_deref(), Some([(at, _)]) if *at == ours))
                {
                    *last = Some(std::sync::Arc::new(HeapPart {
                        key: part.key.clone(),
                        links: part.links,
                        copies: Vec::new(),
                        spans: Default::default(),
                        others: Default::default(),
                    }));
                }
            }
            DIFFERENCE_MEANT.store(true, Relaxed);
            let taken = verify(&l);
            DIFFERENCE_MEANT.store(false, Relaxed);
            assert!(taken.written.contains(std::sync::Arc::as_ptr(&copy) as usize), "and the walk's is still taken");
            if counts().2 > before {
                break;
            }
        }
        assert!(counts().2 > before, "a wrong one is counted");
        *LAST.lock().unwrap() = None;
        drop((l, heap, copy));
        crate::shadow::unregister(memory, memory as u64);
    }
}
