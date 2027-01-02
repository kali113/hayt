//! mac (`HAYT_LANDER=2` with `HAYT_RELAY_UPLOADS=1`, off by
//! default): texture uploads per flight. Without it a submission's upload
//! list and staging are one list and one pool, reset by the next submission
//! that uploads, so that one waits for the landing of the last flight with
//! uploads (`relay::uploads`, "texture uploads"). With it the lists and
//! pools are several upload slots (`crate::texture::upload_slot`, as
//! flights' `alias` uses two), taken in turn by the submissions that
//! upload: a submission waits only for the last flight whose uploads took
//! the slot it takes now, and only for that flight's GPU run (its look),
//! not its landing (`notes/overlap-stages-design.md` §2 row 1 (a), "two by
//! parity", widened "Texture uploads per flight").
//!
//! Why that is enough: the list's allocator and the slot's staging (chunks
//! and buffers, `texture::recycle_in`) are used by the GPU only, until the
//! flight that ran them has run; its landing touches neither. What the
//! uploads read from title memory that a flight may still write waits as
//! before ("texture", `relay::textures`); the GPU runs the flights' lists in
//! send order on one queue, so a texture uploaded by two flights in the air
//! gets the later upload after the earlier one's readers.
//!
//! `=1` takes 4 slots, `=2` to `=4` that many.




/// Tests: the slots plus 1 (1: off; 0: the environment).
#[cfg(test)]
pub(crate) static FORCED: AtomicU64 = AtomicU64::new(0);






/// Tests: (asked, ahead of another slot's flight, ahead of its own run
/// flight, waited, taken early since the start), not taken.
#[cfg(test)]
pub(crate) fn counts() -> (u64, u64, u64, u64, u64) {
    let c = |i: usize| COUNTS[i].load(Relaxed);
    (c(ASKED), c(AHEAD_OTHER), c(AHEAD_RAN), c(WAITED), EARLY_ALL.load(Relaxed))
}

