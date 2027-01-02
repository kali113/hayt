//! mac: E5's sizing counter (log only, with flights,
//! `HAYT_FLIGHTS=1`). At each give that finishes the submission left
//! while it still runs (`Why::Give`, "the next going to the GPU"): what the
//! next one, prepared beside it, had on it, which a second submission in the
//! air would have to keep waiting for. In this order, the first that holds:
//!
//! - [`Class::Every`]: it runs programs that use title memory (they write
//!   copies at addresses they compute: its footprint is all of it);
//! - [`Class::Uploads`]: textures were brought up into the next one's upload
//!   list after its finish (`crate::bindless::Uploads::land_late`): their
//!   bytes are what its shaders wrote or its landing told. Counted after the
//!   finish, from what was brought up, not guessed;
//! - [`Class::TwoAddress`]: a page it may write or land in is shown at
//!   another address inside an aliased copy (its footprint's other
//!   addresses): read there by the next one, on its own GPU range, it is
//!   stale until a CPU wait for the fence (`notes/tile-probe.md`, probe 8);
//! - [`Class::InPlace`]: its landing writes bytes on the CPU into aliased
//!   memory, which shaders read in place: a bottom-of-pipe write, a
//!   read-back or a texture copy-back landing there;
//! - [`Class::Free`]: none of these. What it writes, the next one can read
//!   in GPU order alone (one range per page, its host copies not touched by
//!   the next one: those finish it earlier, by a declaration or a held
//!   refresh).
//!
//! Beside the class: whether an event of the title's waits for a fence value
//! one of its Signals sets (the title is held until it lands, whatever goes
//! to the GPU); of the free ones, those whose upload list had a pass after
//! the finish that brought nothing up (a rule decided before the finish
//! cannot tell them from those that bring textures up); and the counting's
//! own time. What it cannot see is in the
//! note: reads of the next one that are not known per submission (where it
//! reads the other address, or the aliased word), the title waiting without
//! an event, and the state this line keeps once (marks, the Mark, slots).
#[cfg(test)]
use std::sync::atomic::Ordering::Relaxed;







thread_local! {
    /// Textures brought up since [`before_give`] on this thread, and
    /// whether a pass after the finish ran.
    static BROUGHT: std::cell::Cell<(u64, bool)> = const { std::cell::Cell::new((0, false)) };
}










#[cfg(test)]
mod tests {
    #[allow(unused_imports)]
    use std::time::Duration;
    use super::*;

}
