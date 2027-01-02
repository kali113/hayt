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
mod lookups {




}

#[cfg(test)]
mod tests {
    use super::*;



    #[cfg(windows)]
    mod lookups {
    #[allow(unused_imports)]
    use std::sync::atomic::Ordering::Relaxed;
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





    }
}
