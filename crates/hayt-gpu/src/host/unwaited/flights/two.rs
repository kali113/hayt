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







thread_local! {
    /// Textures brought up since [`before_give`] on this thread, and
    /// whether a pass after the finish ran.
    static BROUGHT: std::cell::Cell<(u64, bool)> = const { std::cell::Cell::new((0, false)) };
}







/// Gives of `class` counted since the start.
#[cfg(test)]
pub(in crate::host) fn total(class: Class) -> u64 {
    TOTAL[class as usize].load(Relaxed)
}



#[cfg(test)]
mod tests {
    use super::*;

    /// Each class, from a case made for it, and the order they are tried in.
    #[test]
    fn each_class_is_counted_from_its_case() {
        // What earlier tests counted goes first.
        let _ = line(1.0);
        let free = Facts::default();
        let cases = [
            (Facts { every: true, brought: 2, two_address: true, in_place: true, ..free }, Class::Every),
            (Facts { brought: 1, two_address: true, in_place: true, ..free }, Class::Uploads),
            (Facts { two_address: true, in_place: true, ..free }, Class::TwoAddress),
            (Facts { in_place: true, ..free }, Class::InPlace),
            (Facts { title_waits: true, late_pass: true, ..free }, Class::Free),
            (Facts { brought: 1, late_pass: true, ..free }, Class::Uploads),
            (free, Class::Free),
        ];
        for (facts, class) in cases {
            assert_eq!(facts.class(), class, "{facts:?}");
            let before = total(class);
            count(&facts, Duration::from_millis(3), Duration::ZERO);
            assert_eq!(total(class), before + 1, "{class:?} counted");
        }
        // One frame: each class once (Uploads and Free twice), 3 ms each;
        // the three facts after the first as often as they held; one title
        // wait; one free give with a pass that brought nothing.
        let text = line(1.0);
        assert!(text.starts_with("two in the air: 7.0/frame gives"), "{text}");
        assert!(text.contains("(21.0 ms/frame waited for the GPU)"), "{text}");
        assert!(text.contains("[1.0, 2.0, 1.0, 1.0, 2.0] per frame, after waiting [3.0, 6.0, 3.0, 3.0, 6.0]"), "{text}");
        assert!(text.contains("whatever came first: [3.0, 3.0, 4.0] per frame"), "{text}");
        assert!(text.contains("of the free ones, 1.0/frame had a texture pass"), "{text}");
        assert!(text.contains("Signals at 1.0/frame of them (3.0 ms waited)"), "{text}");
    }
}
