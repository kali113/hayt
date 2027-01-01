use super::MetalHeap;
use crate::descriptor::pool;
use rayon::prelude::*;
use std::sync::OnceLock;

const MAST_PAR_MIN_CHANGED: usize = 256;
const MAX_PAR_CHUNKS: usize = 8;

/// Partitions ascending `changed` slots into up to `max_chunks` (capped at 8)
/// contiguous balanced slices, never splitting consecutive entries that share
/// the same 256-slot stripe (`idx >> 8`).
fn partition_changed_by_stripes(
    changed: &[(u32, u64)],
    max_chunks: usize,
) -> ([(usize, usize); MAX_PAR_CHUNKS], usize) {
    let mut out = [(0usize, 0usize); MAX_PAR_CHUNKS];
    let n = changed.len();
    let want = max_chunks.clamp(1, MAX_PAR_CHUNKS).min(n);
    if n == 0 || want <= 1 {
        if n > 0 {
            out[0] = (0, n);
            return (out, 1);
        }
        return (out, 0);
    }
    let mut count = 0usize;
    let mut lo = 0usize;
    while lo < n && count + 1 < want {
        let rem_chunks = want - count;
        let rem_items = n - lo;
        let target = rem_items.div_ceil(rem_chunks).max(1);
        let mut hi = (lo + target).min(n);
        if hi < n {
            let prev_stripe = changed[hi - 1].0 >> 8;
            while hi < n && (changed[hi].0 >> 8) == prev_stripe {
                hi += 1;
            }
        }
        out[count] = (lo, hi);
        count += 1;
        lo = hi;
    }
    if lo < n {
        out[count] = (lo, n);
        count += 1;
    }
    (out, count)
}

impl MetalHeap {
    pub(crate) fn sync_batches(&self, ranges: &[(u32, u32)], start: u64, step: u64) {
        if let Some(pool) = pool::mast_heap_pool() {
            thread_local! {
                static PREFILTER: std::cell::RefCell<Vec<(u32, u64)>> =
                    const { std::cell::RefCell::new(Vec::new()) };
            }
            let mut changed = PREFILTER.with(|cell| match cell.try_borrow_mut() {
                Ok(mut v) => std::mem::take(&mut *v),
                Err(_) => Vec::new(),
            });
            self.collect_changed_ranges(ranges, start, step, &mut changed);
            if !changed.is_empty() {
                if changed.len() < MAST_PAR_MIN_CHANGED {
                    self.sync_changed(&changed);
                } else {
                    let (chunks, n_chunks) =
                        partition_changed_by_stripes(&changed, pool.threads() * 2);
                    if n_chunks < 2 {
                        self.sync_changed(&changed);
                    } else {
                        static LOGGED: std::sync::atomic::AtomicBool =
                            std::sync::atomic::AtomicBool::new(false);
                        if !LOGGED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                            tracing::info!(
                                changed = changed.len(),
                                n_chunks,
                                threads = pool.threads(),
                                "mast_heap_pool: parallel sync_batches active"
                            );
                        }
                        pool.run(n_chunks, &|index| {
                            let (lo, hi) = chunks[index];
                            self.sync_changed(&changed[lo..hi]);
                        });
                    }
                }
            }
            changed.clear();
            if changed.capacity() * size_of::<(u32, u64)>() <= 64 * 1024 {
                PREFILTER.with(|cell| {
                    if let Ok(mut slot) = cell.try_borrow_mut() {
                        *slot = changed;
                    }
                });
            }
            return;
        }
        static ASSIST: OnceLock<bool> = OnceLock::new();
        let assist = *ASSIST.get_or_init(|| crate::switch::on("HAYT_METAL_HEAP_ASSIST"));
        dispatch(ranges, assist, pool::get, |batch| {
            self.sync_ranges(batch, start, step)
        });
    }
}

fn dispatch<'pool>(
    ranges: &[(u32, u32)],
    assist: bool,
    helpers: impl FnOnce() -> Option<&'pool pool::Pool>,
    sync: impl Fn(&[(u32, u32)]) + Sync,
) {
    if ranges.is_empty() {
        return;
    }
    if assist {
        let slots: u64 = ranges
            .iter()
            .map(|&(first, last)| u64::from(last - first))
            .sum();
        if slots <= 4096 {
            sync(ranges);
            return;
        }
        if let Some(pool) = helpers() {
            let chunk = ranges.len().div_ceil(pool.threads() * 2);
            pool.run(ranges.len().div_ceil(chunk), &|index| {
                let first = index * chunk;
                sync(&ranges[first..(first + chunk).min(ranges.len())]);
            });
            return;
        }
    }
    let workers = rayon::current_num_threads().clamp(1, 6);
    ranges
        .par_chunks(ranges.len().div_ceil(workers))
        .for_each(&sync);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::descriptor::{View, record_entry};
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn partition_changed_by_stripes_balances_and_preserves_stripes() {
        let (empty, n_empty) = partition_changed_by_stripes(&[], 8);
        assert_eq!(n_empty, 0);
        assert_eq!(empty[0], (0, 0));

        // Entries within a single 256-slot stripe stay together.
        let single_stripe = [(10u32, 0u64), (20, 0), (100, 0), (255, 0)];
        let (chunks, n) = partition_changed_by_stripes(&single_stripe, 4);
        assert_eq!(n, 1);
        assert_eq!(chunks[0], (0, single_stripe.len()));

        // Multi-stripe input covers 0..changed.len() once in order and never splits a stripe.
        let changed = [
            (0u32, 0u64),
            (1, 0),
            (2, 0),
            (256, 0),
            (260, 0),
            (512, 0),
            (513, 0),
            (768, 0),
            (1024, 0),
            (1025, 0),
            (1280, 0),
        ];
        let (chunks, n) = partition_changed_by_stripes(&changed, 4);
        assert!(n >= 2 && n <= 4, "got {n} chunks");
        let mut cursor = 0usize;
        for i in 0..n {
            let (lo, hi) = chunks[i];
            assert_eq!(lo, cursor);
            assert!(hi > lo && hi <= changed.len());
            if i + 1 < n {
                assert_ne!(
                    changed[hi - 1].0 >> 8,
                    changed[hi].0 >> 8,
                    "chunk boundary split stripe at {hi}"
                );
            }
            cursor = hi;
        }
        assert_eq!(cursor, changed.len());
    }

    #[test]
    fn small_passes_stay_on_the_caller_without_starting_helpers() {
        let caller = std::thread::current().id();
        let ranges = [(0, 1024), (1024, 2048), (2048, 3072), (3072, 4096)];
        dispatch(&[], true, || panic!(), |_| panic!());
        let calls = AtomicUsize::new(0);
        dispatch(
            &ranges,
            true,
            || panic!(),
            |batch| {
                assert_eq!(caller, std::thread::current().id());
                assert_eq!(batch, ranges);
                calls.fetch_add(1, Ordering::Relaxed);
            },
        );
        assert_eq!(calls.into_inner(), 1);
    }

    #[test]
    fn uneven_ranges_run_once_with_or_without_helpers() {
        let ranges: Vec<_> = (0..19)
            .map(|index| (index * 512, index * 512 + 500))
            .collect();
        let pool = pool::Pool::new(4);
        for assist in [false, true] {
            for helpers in [None, Some(&pool)] {
                let seen = [const { AtomicUsize::new(0) }; 19];
                dispatch(
                    &ranges,
                    assist,
                    || helpers,
                    |batch| {
                        for &(first, last) in batch {
                            assert_eq!(last, first + 500);
                            seen[first as usize / 512].fetch_add(1, Ordering::Relaxed);
                        }
                    },
                );
                assert_eq!(seen.map(AtomicUsize::into_inner), [1; 19]);
            }
        }
    }

    fn sampler() -> [u32; 4] {
        let mut record = [0; 4];
        record_entry(
            record.as_mut_ptr() as u64,
            View::Sampler([0x15, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 13.0f32.to_bits()]),
        );
        record
    }

    #[test]
    fn metal_ranges_update_and_clear_only_selected_slots() {
        let Some(heap) = MetalHeap::new(true, 8192) else {
            crate::skipped!("SKIPPED: no Metal bridge");
            return;
        };
        let record = sampler();
        let key = u64::from(record[2]) << 32 | u64::from(record[1]);
        let mut records = vec![record; 8192];
        let ranges = [(0, 2048), (2048, 4096), (4097, 6144), (6144, 8191)];
        heap.sync_batches(&ranges, records.as_ptr() as u64, 16);
        for (index, slot) in heap.keys.iter().enumerate() {
            let expected = if index == 4096 || index == 8191 {
                0
            } else {
                key
            };
            assert_eq!(slot.load(Ordering::Acquire), expected, "slot {index}");
        }
        records.fill([0; 4]);
        heap.sync_batches(&ranges, records.as_ptr() as u64, 16);
        assert!(
            heap.keys
                .iter()
                .all(|slot| slot.load(Ordering::Acquire) == 0)
        );
    }

    #[test]
    #[ignore = "release timing with the Metal bridge and heap thread pool"]
    fn metal_heap_sync_timing() {
        use std::time::Instant;
        let pool = pool::get().expect("set HAYT_HEAP_LOCKS=1 and HAYT_HEAP_SYNC_THREADS=4");
        let heap = MetalHeap::new(true, 32768).expect("load the Metal bridge");
        let record = sampler();
        println!(
            "helpers including caller={} rayon={}",
            pool.threads(),
            rayon::current_num_threads()
        );
        for (count, stride) in [(4096, 0), (8192, 0), (32768, 0), (32768, 64), (32768, 8)] {
            let width = (count / 8).min(2048);
            let ranges: Vec<_> = (0..count)
                .step_by(width)
                .map(|first| (first as u32, (first + width) as u32))
                .collect();
            let empty = vec![[0u32; 4]; count];
            let mut written = empty.clone();
            if stride > 0 {
                for slot in written.iter_mut().step_by(stride) {
                    *slot = record;
                }
            }
            let mut samples = [Vec::new(), Vec::new()];
            let iterations = if stride == 0 { 200 } else { 20 };
            for round in 0..=12 {
                for assist in [round % 2 == 0, round % 2 != 0] {
                    let began = Instant::now();
                    for iteration in 0..iterations {
                        let records = if iteration % 2 == 0 { &written } else { &empty };
                        dispatch(
                            &ranges,
                            assist,
                            || Some(pool),
                            |batch| heap.sync_ranges(batch, records.as_ptr() as u64, 16),
                        );
                    }
                    if round != 0 {
                        samples[usize::from(assist)].push(began.elapsed().as_nanos() / iterations);
                    }
                }
            }
            println!("slots={count} stride={stride} ns/pass off/on={samples:?}");
        }
    }
}
