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
#[cfg(test)]
use std::sync::atomic::Ordering::Relaxed;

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

























#[cfg(test)]
mod tests {
    #[allow(unused_imports)]
    use std::sync::atomic::Ordering::Relaxed;
    #[allow(unused_imports)]
    use std::time::Duration;
    use super::*;

    /// Taken first by the tests here: they read [`LAST`] and the counts by
    /// how much their own calls moved them, and each one's links and heap
    /// parts would land in the other's (a poisoned lock still serves).
    static SERIAL: Mutex<()> = Mutex::new(());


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



}
