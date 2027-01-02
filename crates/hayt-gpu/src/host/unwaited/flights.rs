//! mac: flights (`HAYT_FLIGHTS=1`; off by default, and nothing without
//! `HAYT_ASYNC_SUBMIT=1`): the title's next submission is prepared while
//! the one left to the host GPU still runs.
//!
//! A submission is sent and not waited for, and the next is prepared while
//! the GPU runs it; what it owes is settled only where something could see
//! it. Several flights could be in the air and settled together; here one
//! submission stays on the GPU at a time, as with the switch off, because
//! this line keeps per host copy, not per submission, what the copy-back
//! needs (snapshots, pending ranges, the mark bitmaps, the trackers' "taken"
//! pages), and
//! because our host copies are buffers the GPU reads in place: a title copy
//! the next submission makes on the CPU would change bytes the one left
//! still reads (on the console such a copy is ordered behind it on the
//! GPU). What moves is the finish ([`Host::finish_left`]): from before the
//! next submission's preparation to the first of
//!
//! - its GPU work found done (asked without waiting, before each list and
//!   every [`POLL`] steps: then it is finished at once, and its fences move);
//! - a step of the next one that could see or disturb what it owes
//!   ([`Why`]): the eviction pass when it is due; unordered views made
//!   again; the heap sync without the rounds ahead
//!   (`HAYT_ASYNC_HEAP_SYNC=1` writes heap slots while the GPU runs
//!   already); the texture uploads while its own upload list is on the GPU
//!   (one list and one staging pool, reset per submission); a title copy or
//!   move; a step of ours, but one that writes only the list's own memory
//!   or our flags (`Step::Own`) from title memory it cannot write; a
//!   declaration of what shaders write (snapshots,
//!   arming); a title-memory program's tables; a fill from title memory it
//!   may write or lands in; refreshes of a copy it may write (the prewarm's
//!   rules, [`Host::prewarm`]), or of the title memory it lands in (those
//!   of the other copies are made first);
//! - just before the next one goes to the GPU.
//!
//! Refreshes made before that are made as the prewarm makes them
//! ([`crate::shadow::Shadow::update_early`]): the title's bytes, which the
//! running lists read from pages their own preparation took (the console's
//! rule: a title does not change what a submitted list reads before it
//! knows the list ran). The heap sync writes slots the running lists may
//! read, as the rounds ahead do. A view heap made meanwhile (`Host::quiet`)
//! waits for the GPU first.
//!
//! `HAYT_FLIGHTS_WITH=alias` (E2 of `notes/overlap-stages-design.md`)
//! keeps title buffers zero-copy (`crate::alias`), where the shaders of the
//! submission left write title memory itself while the next is prepared.
//! The next one's texture uploads then use the upload list and staging the
//! one left does not (two, in turn), and finish it first when a texture's
//! memory could meet what it writes or lands ([`Host::beside_texture_reads`]);
//! a fill and a step of ours that read title memory follow the same rule.
//! With `writes` too (E3), a declaration of what shaders write in an aliased
//! copy is made beside it: such a copy keeps no snapshot, and its declared
//! range is noted for its copy-back when its own submission is finished
//! (`Host::finish`), not when it is prepared, where the finish of the one
//! left would take it.
//!
//! With `uploads` too (`HAYT_FLIGHTS_WITH=alias,uploads`, E2b), the
//! texture uploads never finish it: a texture whose memory it may write or
//! land in (in pages: its declared and landing ranges and bottom-of-pipe
//! writes, the ranges its heaps' unordered views reach, those pages' other
//! addresses; `crate::flights::UploadReach`) is kept out of the reads and
//! brought up into the same upload list as soon as it is finished, for
//! whatever reason, at the latest just before the next goes to the GPU
//! (`crate::bindless::Uploads::land_late`); the others are read beside it.
//!
//! With `uploads2` instead (`HAYT_FLIGHTS_WITH=alias,uploads2`, E2c) the
//! uploads do not finish it either, at a cost proportional to what changed:
//! nothing is asked of what it may write. A texture changed since its last
//! upload is read beside it, unless a page of it is in an aliased region
//! (written in place while it runs) or it is not tracked: those are read
//! once, after its finish. After its finish every other texture of the
//! check is brought up if its tracker was told of a change meanwhile (its
//! landing marks every tracker over what it writes back), in the same
//! upload list, with barriers from the state it had before this
//! submission (`crate::flights::Beside`). Asks for clean host copies its
//! landing may tell are set aside, and only those whose copies were told
//! are made after its finish (`crate::flights::Stash`).

use super::*;

/// mac: `HAYT_FLIGHTS_FOOTPRINT=fast|verify`: the footprint of the
/// submission left from what the heaps' censuses keep, and the clocks of
/// its parts.
pub(crate) mod footprint;

/// mac: E5's sizing counter: at each give that
/// finishes the submission left while it still runs, what the next one had
/// on it. Log only.
pub(crate) mod two;

/// Turns the switch on for the tests, with [`super::tests::FORCED`].
#[cfg(test)]
pub(in crate::host) static FORCED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether the title's next submission is prepared while the one left to
/// the host GPU still runs (`HAYT_FLIGHTS=1`, with `HAYT_ASYNC_SUBMIT=1`).
pub(crate) fn on() -> bool {
    #[cfg(test)]
    if FORCED.load(Relaxed) && super::tests::ours() {
        return super::on();
    }
    static ON: OnceLock<bool> = OnceLock::new();
    super::on()
        && *ON.get_or_init(|| {
            let on = crate::switch::on("HAYT_FLIGHTS");
            if on {
                tracing::info!(
                    "HAYT_FLIGHTS: the title's next submission is prepared while the one left to the host GPU \
                     runs, and that one is finished at the first step that could see what it owes, at the latest \
                     before the next goes to the GPU; held waits its pending writes meet count as met, and Signals \
                     go behind it"
                );
            }
            on
        })
}

/// Turns `alias` on for the tests (with [`FORCED`]).
#[cfg(test)]
pub(in crate::host) static FORCED_ALIAS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Turns `writes` on for the tests (with [`FORCED_ALIAS`]).
#[cfg(test)]
pub(in crate::host) static FORCED_WRITES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Turns `uploads` on for the tests (with [`FORCED_ALIAS`]).
#[cfg(test)]
pub(in crate::host) static FORCED_UPLOADS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Turns `uploads2` on for the tests (with [`FORCED_ALIAS`]).
#[cfg(test)]
pub(in crate::host) static FORCED_UPLOADS2: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The names of `HAYT_FLIGHTS_WITH` this build has (bits of
/// `crate::flights::WITH`): `alias`, `writes`, `uploads`, `uploads2`.
const BUILT: u32 = 0b1100_0011;

/// `uploads`' bit in `crate::flights::WITH`.
const UPLOADS_BIT: u32 = 1 << 6;

/// `uploads2`' bit in `crate::flights::WITH`.
const UPLOADS2_BIT: u32 = 1 << 7;

/// mac: `HAYT_FLIGHTS_WITH=<list>` (`notes/overlap-stages-design.md` §6),
/// read once: the overlap line's increments taken, as bits of
/// `crate::flights::WITH`. Nothing without the switch on; each name needs
/// the ones before it; one line for what is taken and one for each refusal.
/// `HAYT_AB` cannot flip it (they carry state across submissions).
fn with() -> u32 {
    static WITH: OnceLock<u32> = OnceLock::new();
    *WITH.get_or_init(|| {
        let value = std::env::var("HAYT_FLIGHTS_WITH").unwrap_or_default();
        if value.trim().is_empty() {
            return 0;
        }
        if !on() {
            tracing::warn!("HAYT_FLIGHTS_WITH={value} does nothing without HAYT_FLIGHTS=1 and HAYT_ASYNC_SUBMIT=1");
            return 0;
        }
        let (taken, refused) = crate::flights::with_names(&value, BUILT, |i| {
            (i == 0 && crate::heap_worker::on()).then_some(
                "the background heap worker (HAYT_HEAP_WORKER=1) reads texture memory at any time, where the \
                 check before the uploads cannot see it",
            )
        });
        for why in refused {
            tracing::warn!("HAYT_FLIGHTS_WITH refused {why}");
        }
        if taken & 1 != 0 {
            tracing::info!(
                "HAYT_FLIGHTS_WITH=alias: title buffers stay aliased with flights (HAYT_ALIAS_BUFFERS); the \
                 texture uploads of a submission prepared while the one before runs take an upload list and staging \
                 of their own (two, in turn), and finish that one first where a texture's memory, or the memory a \
                 fill or a step of ours reads, is in what it may write or (if it writes anything) is shown at \
                 another address too"
            );
        }
        if taken & 2 != 0 {
            tracing::info!(
                "HAYT_FLIGHTS_WITH=writes: a declaration of what shaders write in an aliased copy does not finish \
                 the submission left (no snapshot to keep, nothing to flush); its range is noted for its copy-back \
                 when its own submission is finished"
            );
        }
        if taken & UPLOADS_BIT != 0 {
            tracing::info!(
                "HAYT_FLIGHTS_WITH=uploads: the texture uploads of a submission prepared beside the one before do \
                 not finish that one; a texture whose memory it may write or land in (by page: what it declared and \
                 lands in, what its heaps' unordered views reach, those pages' other addresses; all with \
                 title-memory programs) is brought up into the same upload list as soon as it is finished, at the \
                 latest before the next goes to the GPU; the others are read beside it"
            );
        }
        if taken & UPLOADS2_BIT != 0 {
            tracing::info!(
                "HAYT_FLIGHTS_WITH=uploads2: the texture uploads of a submission prepared beside the one before do \
                 not finish that one, at a cost proportional to what changed: a texture changed since its last \
                 upload is read beside it, unless it is in an aliased region or not tracked (read once after its \
                 finish); after its finish the check's other textures whose trackers its landing told are brought \
                 up into the same upload list; asks for clean copies its landing may tell are set aside and made \
                 only where it told them"
            );
        }
        taken
    })
}




/// Whether flights take zero-copy title buffers (`HAYT_FLIGHTS_WITH=alias`).
pub(crate) fn with_alias() -> bool {
    #[cfg(test)]
    if FORCED_ALIAS.load(Relaxed) {
        return on();
    }
    on() && with() & 1 != 0
}








































/// E2c's counts so far (tests): changed at the checks, kept by
/// [`crate::flights::Kept`], read beside it, brought up as told (unchanged
/// at the check, read beside it), asks set aside and made.
#[cfg(test)]
pub(super) fn uploads2_counts() -> [u64; 8] {
    let c = |i: usize| U2[i].load(Relaxed);
    [c(U2_CHANGED), c(U2_KEPT), c(U2_KEPT + 1), c(U2_NOW), c(U2_TOLD), c(U2_TOLD + 1), c(U2_STASHED), c(U2_MADE)]
}


/// Textures kept for after the finish so far, by reason
/// (`crate::flights::MET_EVERY` to `MET_OTHER`; tests).
#[cfg(test)]
pub(super) fn kept_for(k: usize) -> u64 {
    CHECKS[KEPT_BY + k].load(Relaxed)
}

/// Kept textures brought up after a finish so far, and of them uploaded
/// (tests).
#[cfg(test)]
pub(super) fn landed() -> (u64, u64) {
    (LATE[1].load(Relaxed), LATE[2].load(Relaxed))
}

/// Finishes so far by every [`Why`] (tests; the frame line takes them).
#[cfg(test)]
pub(super) fn finished_beside() -> u64 {
    FINISHED_BY.iter().map(|n| n.load(Relaxed)).sum()
}

/// Finishes so far for `why` (tests).
#[cfg(test)]
pub(super) fn finished_for(why: Why) -> u64 {
    FINISHED_BY[why as usize].load(Relaxed)
}

