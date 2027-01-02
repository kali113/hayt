//! mac (30 November): texture refreshes ahead of a flight. The texture gate
//! (`texture::refresh_all` -> `lander::textures` -> `relay::textures`)
//! waits for the last flight in the air that may write a texture's memory.
//! Nearly all of those waits met a flight that has the memory only through
//! the heaps' unordered views or its title-memory programs' reach, where
//! the plan is far wider than what runs write.
//!
//! This file counts, per texture refresh that meets a flight, whether it
//! could go ahead (every flight it meets has its memory only through the
//! heaps' views or the programs' reach) and, once each such flight's exact
//! write set is known, whether that set touched the refreshed range (a
//! refresh that went ahead would have to be done again: the redo rate).
//! `HAYT_LANDER=verify2` counts against the plain order's landings; `=2`
//! counts what could go ahead. Its own file and log parts, so the relay's
//! long format strings stay as other changes left them.
//!
//! The rule (`HAYT_LANDER=2` with `HAYT_RELAY_TEXTURES_AHEAD=1`, off
//! by default): such a refresh does not wait; it reads title memory as it
//! is, and its upload goes into the submission being prepared, behind the
//! flights on the GPU queue as before. The textures it met are kept (weakly:
//! an evicted or dropped one is let go) with the flights met. At each such
//! flight's landing, after its copy-back, its work for after and its
//! bottom-of-pipe writes and before the Signals behind it are told, its exact
//! write set (the look's: declared ranges, marked pages, lands; and the pages
//! its title-memory programs wrote back during the landing, which the look
//! does not have) is tested against each texture's range: where it touches,
//! the texture is made stale for that part ([`Stale`]: its tracker's pages
//! changed again, or the whole texture refreshed), so its next refresh reads
//! the landed bytes. Until then the submissions prepared meanwhile sample the
//! bytes from before (counted: "touched").






/// Tests: 1 on, 2 off; 0 the variable.
#[cfg(test)]
pub(crate) static FORCED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);


















/// Tests: refreshes that could go ahead, and ranges touched by an exact
/// write set, over the run, per mode (0 `=2`, 1 `verify2`).
#[cfg(test)]
pub(crate) fn counts(mode: usize) -> (u64, u64) {
    (COULD_ALL[mode].load(Relaxed), REDONE_ALL[mode].load(Relaxed))
}



