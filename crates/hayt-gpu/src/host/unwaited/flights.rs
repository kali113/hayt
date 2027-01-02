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

/// mac: whether the texture uploads beside the submission left never
/// finish it (`HAYT_FLIGHTS_WITH=alias,uploads`, E2b of
/// `notes/overlap-stages-design.md`, or `alias,uploads2`, E2c).
pub(crate) fn with_uploads() -> bool {
    #[cfg(test)]
    if FORCED_UPLOADS.load(Relaxed) || FORCED_UPLOADS2.load(Relaxed) {
        return with_alias();
    }
    on() && with() & (UPLOADS_BIT | UPLOADS2_BIT) != 0
}

/// mac: whether that is E2c's rule (`HAYT_FLIGHTS_WITH=alias,uploads2`):
/// textures read beside it only where they changed and the GPU cannot be
/// writing them, the others brought up after its finish where its landing
/// told their trackers; clean copies' asks set aside
/// (`crate::flights::Beside`, `crate::flights::Stash`).
pub(crate) fn with_uploads2() -> bool {
    #[cfg(test)]
    if FORCED_UPLOADS2.load(Relaxed) {
        return with_alias();
    }
    on() && with() & UPLOADS2_BIT != 0
}

/// E2b's rule (`uploads`, not `uploads2`): the footprint works out its
/// [`Footprint::upload`].
fn with_reach() -> bool {
    with_uploads() && !with_uploads2()
}

/// Whether flights take zero-copy title buffers (`HAYT_FLIGHTS_WITH=alias`).
pub(crate) fn with_alias() -> bool {
    #[cfg(test)]
    if FORCED_ALIAS.load(Relaxed) {
        return on();
    }
    on() && with() & 1 != 0
}

/// mac: whether a declaration of what shaders write in an aliased copy is
/// made beside the submission left and noted at its own finish
/// (`HAYT_FLIGHTS_WITH=alias,writes`, E3 of
/// `notes/overlap-stages-design.md`).
pub(crate) fn with_writes() -> bool {
    #[cfg(test)]
    if FORCED_WRITES.load(Relaxed) {
        return with_alias();
    }
    on() && with() & 2 != 0
}


/// Why the submission left was finished while the next was prepared.
#[derive(Clone, Copy)]
pub(in crate::host) enum Why {
    /// The GPU had run it.
    Done,
    /// The eviction pass was due (it gives up what the last submission used).
    Evict,
    /// Unordered views were made again.
    Remake,
    /// The heap sync, without the rounds ahead.
    Heaps,
    /// The texture uploads, with its upload list on the GPU.
    Uploads,
    /// A title copy or move.
    Copy,
    /// A step of ours.
    Host,
    /// A declaration of what shaders write.
    Write,
    /// A title-memory program's tables.
    Memory,
    /// A fill from title memory it may write.
    Fill,
    /// Refreshes of what it may write.
    Flush,
    /// The next one goes to the GPU.
    Give,
    /// A view heap was made (`Host::quiet`): it stood the GPU.
    Quiet,
}

const WHYS: usize = 13;

/// By [`Why`]: finishes, and the microseconds each waited for the GPU.
static FINISHED_BY: [AtomicU64; WHYS] = [const { AtomicU64::new(0) }; WHYS];


static FOOTPRINTS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// With `uploads2` (E2c), since the last frame line, indices below: checks
/// beside it, the textures in them; of those, changed since their last
/// upload (looked at), kept for after its finish (changed in an aliased
/// region, not tracked), read beside it; after its finish: landings of
/// checks, their trackers asked again, textures not asked as no texture
/// page was marked since the check, brought up as told (unchanged at the
/// check, read beside it), uploaded of those, kept ones uploaded, the
/// landings' microseconds; clean copies' asks set aside, made after its
/// finish, the microseconds that took, and asks lost (never made: 0).
static U2: [AtomicU64; 19] = [const { AtomicU64::new(0) }; 19];
const U2_LOST: usize = 17;






/// mac (E2c): asks set aside that were never looked at again (0 if the
/// rules hold: every path finishes the one left before its last flush).
pub(crate) fn lost(asks: usize) {
    U2[U2_LOST].fetch_add(asks as u64, Relaxed);
}


/// What the submission left may write or will write once it is finished,
/// read from it under the submission lock when first needed.
pub(in crate::host) struct Footprint {
    /// Title memory its landing may change (`crate::flights::Landing`):
    /// with programs that use title memory (they write copies at addresses
    /// they compute) every copy and all of it; else its declared ranges,
    /// the copies below whole, its read-backs and texture copy-backs, its
    /// bottom-of-pipe writes and the fences behind it; and the other
    /// addresses of those pages.
    landing: crate::flights::Landing,
    /// Copies its heaps view for unordered access (their shaders may write
    /// them with no list declaring it). mac: as the walk names them, or as
    /// the censuses keep them (`HAYT_FLIGHTS_FOOTPRINT=fast`).
    written: footprint::Written,
    /// Title memory whose copies hold shader writes kept from it
    /// (`crate::memory::kept`): a refresh there drops them.
    kept: crate::flights::Spans,
    /// mac: with `HAYT_FLIGHTS_WITH=alias,uploads` (E2b): what the
    /// texture uploads beside it may not read before it is finished, and
    /// the count of links between addresses (`crate::watch::links_made`)
    /// its other addresses were found at.
    upload: Option<Mutex<(u64, crate::flights::UploadReach)>>,
}

/// The pages that show a page of what `reach` names at another address.
fn others_of(reach: &crate::flights::UploadReach) -> crate::flights::Spans {
    let mut pages = Vec::new();
    crate::watch::shown_elsewhere(reach.declared.iter().chain(reach.heaps.iter()), &mut pages);
    let mut others = crate::flights::Spans::default();
    for page in pages {
        others.add(page, page + crate::watch::PAGE);
    }
    others.join();
    others
}

impl Footprint {
    /// E2b's [`Footprint::upload`] of `left`: the pages of its declared and
    /// landing ranges and bottom-of-pipe writes, of what its heaps' views
    /// for unordered access reach (`crate::bindless::written_ranges`), and
    /// their other addresses; everything with title-memory programs.
    fn upload_of(left: &Left) -> Mutex<(u64, crate::flights::UploadReach)> {
        let mut reach = crate::flights::UploadReach { every: left.memory, ..Default::default() };
        let links = crate::watch::links_made();
        if !left.memory {
            let page = crate::watch::PAGE;
            for &(at, end) in &left.declared {
                reach.declared.add_pages(at, end, page);
            }
            for &(at, n) in &left.writes {
                reach.declared.add_pages(at as usize, (at + n) as usize, page);
            }
            for heap in &left.ran.heaps {
                crate::bindless::written_ranges(heap, |from, to| reach.heaps.add_pages(from as usize, to as usize, page));
            }
            reach.declared.join();
            reach.heaps.join();
            reach.others = others_of(&reach);
        }
        Mutex::new((links, reach))
    }

    fn of(left: &Left) -> Footprint {
        // mac: each part timed and counted for the flights line
        // (`footprint::Walked`).
        let mut clock = footprint::Clock::start();
        let mut walked = footprint::Walked { heaps: left.ran.heaps.len(), every: left.memory, ..Default::default() };
        let mut written = std::collections::HashSet::new();
        let mut spans = crate::flights::Spans::default();
        for heap in &left.ran.heaps {
            let mut unordered = 0;
            let hulls = crate::bindless::written(heap, |copy| {
                unordered += 1;
                if written.insert(std::sync::Arc::as_ptr(copy) as usize) {
                    let (start, len) = copy.range();
                    spans.add(start as usize, (start + len) as usize);
                }
            });
            walked.hulls += hulls;
            walked.unordered += unordered;
        }
        walked.ns[footprint::HEAPS] = clock.lap();
        for &(at, end) in &left.declared {
            spans.add(at, end);
        }
        for &(at, n) in &left.writes {
            spans.add(at as usize, (at + n) as usize);
        }
        spans.join();
        walked.ns[footprint::JOIN] = clock.lap();
        let mut pages = Vec::new();
        crate::watch::shown_elsewhere(spans.iter(), &mut pages);
        walked.pages = pages.len();
        let mut others = crate::flights::Spans::default();
        for page in pages {
            others.add(page, page + crate::watch::PAGE);
        }
        others.join();
        walked.ns[footprint::OTHERS] = clock.lap();
        let kept = footprint::kept();
        walked.ns[footprint::KEPT] = clock.lap();
        // mac: E2b only; E2c asks nothing of it for the uploads.
        let upload = with_reach().then(|| Footprint::upload_of(left));
        walked.ns[footprint::UPLOAD] = clock.lap();
        (walked.copies, walked.spans) = (written.len(), spans.len());
        walked.distinct = footprint::distinct(&left.ran.heaps).len();
        footprint::walked(&walked);
        Footprint {
            landing: crate::flights::Landing { every: left.memory, spans, others },
            written: footprint::Written::Walked(written),
            kept,
            upload,
        }
    }



}

/// The footprint of the submission left, shared by the preparation beside
/// it ([`Beside`]) and that preparation's refreshes ([`landing`]); worked
/// out when first asked for, and done with once it is finished.
pub(crate) struct Shared {
    done: std::sync::atomic::AtomicBool,
    footprint: OnceLock<Footprint>,
}

impl Shared {
    fn footprint(&self) -> &Footprint {
        self.footprint.get_or_init(|| {
            // mac: timed for the uploads' part of the flights line.
            let started = Instant::now();
            let left = LEFT.lock().unwrap_or_else(|e| e.into_inner());
            footprint::left_locked(started.elapsed());
            // mac: walked, or with `HAYT_FLIGHTS_FOOTPRINT=fast` from
            // what the censuses keep (`=verify`: both, the walk's taken).
            let footprint = left.as_ref().map_or_else(
                || Footprint { landing: crate::flights::Landing { every: true, ..Default::default() }, ..Footprint::empty() },
                footprint::worked_out,
            );
            drop(left);
            FOOTPRINTS[0].fetch_add(1, Relaxed);
            FOOTPRINTS[1].fetch_add(started.elapsed().as_micros() as u64, Relaxed);
            footprint
        })
    }

    /// What its landing may change (`crate::flights::asked`).
    pub(crate) fn landing(&self) -> &crate::flights::Landing {
        &self.footprint().landing
    }
}

thread_local! {
    /// The submission left while this thread prepares the next one beside
    /// it (under the submission lock): set by [`Host::submissions_beside`],
    /// let go with its [`Beside`].
    static NOW: std::cell::RefCell<Option<std::sync::Arc<Shared>>> = const { std::cell::RefCell::new(None) };
}

/// mac: while this thread prepares a submission beside the one left and
/// that one is not finished yet: its footprint, worked out now, so that
/// asks for clean copies its landing may tell are kept for after it
/// (`crate::flights::asked`; the stale reads it ends are in
/// `notes/overlap-stages-design.md`, "E2: the run"). Asked before a heap's
/// lock is taken: working it out takes the heaps' locks.
pub(crate) fn landing() -> Option<std::sync::Arc<Shared>> {
    let now = NOW.with(|n| n.borrow().clone()).filter(|s| !s.done.load(Acquire))?;
    now.footprint();
    Some(now)
}








impl Footprint {
    fn empty() -> Footprint {
        Footprint {
            landing: Default::default(),
            written: footprint::Written::Walked(Default::default()),
            kept: Default::default(),
            upload: with_reach()
                .then(|| Mutex::new((0, crate::flights::UploadReach { every: true, ..Default::default() }))),
        }
    }
}

impl Host {





    /// [`Host::quiet`] on the thread that prepares the next submission: a
    /// view heap is to be made and filled, and the submission left may
    /// still run: the GPU is waited for first. Under
    /// the submission lock.
    pub(in crate::host) fn stand_beside(&self) {
        if VALUE.load(Acquire) != 0 {
            FINISHED_BY[Why::Quiet as usize].fetch_add(1, Relaxed);
            self.stand();
        }
    }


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

