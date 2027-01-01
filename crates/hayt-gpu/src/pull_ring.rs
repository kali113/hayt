//! `HAYT_METAL_MESH_PULL` (`metal::mesh_pull`): how the scratch ring is shared out among passes,
//! and when a pass's kernels may run beside the drawing before them (`HAYT_METAL_PULL_OVERLAP`,
//! on unless `0`; Metal 4 command path). Plain decisions, so their tests run everywhere.
//!
//! **Halves.** Kernels that run while the pass before still draws may not write where it reads.
//! So passes take turns in two halves of the ring, each with a header and records of its own, and
//! a pass's kernels wait for the pass that last drew from their half (`bridge/metal/pull-overlap.h`).
//! A half holds less than the whole, so the ring is used whole at first, and the GPU counts the
//! draws that end past three quarters of a half ([`Region::line`]). Only after [`SETTLE`] frames
//! without one is it halved, and the first one later makes it whole again for the rest of the run.
//!
//! **What a kernel may overlap.** It reads buffers and writes its half. Everything a compute or
//! copy command wrote is waited for in any case. What is left is drawing: a kernel that reads a
//! texture may read a target of it, and a draw that writes a buffer or a view may write what a
//! kernel reads. So kernels run ahead only if none of them reads a texture and no pass since the
//! last full wait wrote anything but its targets ([`Order`]). The order is kept by stream: streams
//! are joined at submission, and the first pulled pass of each waits for everything before it.

/// The most draws of one pass that are pulled; further ones stay mesh draws.
pub(crate) const MOST_DRAWS: usize = 8192;

/// The bytes of a header, and of a pass's records.
const HEADER: u64 = 16;
const RECORDS: u64 = MOST_DRAWS as u64 * hayt_shader::emit::PULL_RECORD_BYTES as u64;

/// Where the draws' vertices and indices start.
pub(crate) const DATA_AT: u64 = (hayt_shader::emit::PULL_RECORDS_AT as u64 + 2 * RECORDS).next_multiple_of(4096);

/// The part of the ring one pass uses, in bytes from the ring's start.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Region {
    /// The pass's claim, the draws that did not fit and the draws past the line, a word each.
    pub(crate) header: u64,
    records: u64,
    pub(crate) data: u64,
    pub(crate) size: u64,
    /// The bytes of the data past which a draw's end is counted.
    pub(crate) line: u64,
}

impl Region {
    /// The whole of a ring of `bytes`, or with `halves` its half `side` (0 or 1).
    pub(crate) fn of(bytes: u64, halves: bool, side: u32) -> Region {
        let side = u64::from(side & 1) * u64::from(halves);
        let half = ((bytes - DATA_AT) / 2) & !4095;
        Region {
            header: side * HEADER,
            records: u64::from(hayt_shader::emit::PULL_RECORDS_AT) + side * RECORDS,
            data: DATA_AT + side * half,
            size: if halves { half } else { bytes - DATA_AT },
            line: half / 4 * 3,
        }
    }

    /// The byte of the record of the pass's draw `index`.
    pub(crate) fn record(&self, index: usize) -> u64 {
        self.records + index as u64 * u64::from(hayt_shader::emit::PULL_RECORD_BYTES)
    }
}

/// The frames with pulled draws after which a ring that was never crowded is halved.
pub(crate) const SETTLE: u32 = 600;
/// The frames after a change of use in which draws recorded before it may still be counted.
const LATE: u32 = 16;

/// How the ring is used, decided once a frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Use {
    /// Whole, for now: the frames so far.
    Trying(u32),
    Halves,
    /// Whole for the rest of the run: the frames since, and the lost draws that led here.
    Whole(u32, u32),
    /// Mesh draws stay mesh draws.
    Off,
}

impl Use {
    /// The use from this frame on: `lost` draws did not fit and `crowded` ended past the line, as
    /// far as the GPU has run; `overlap`, the ring may be halved.
    pub(crate) fn next(self, lost: u32, crowded: u32, overlap: bool) -> Use {
        match self {
            Use::Off => Use::Off,
            Use::Trying(_) if lost != 0 => Use::Off,
            Use::Trying(_) if crowded != 0 || !overlap => Use::Whole(LATE, 0),
            Use::Trying(n) if n >= SETTLE => Use::Halves,
            Use::Trying(n) => Use::Trying(n + 1),
            Use::Halves if lost != 0 || crowded != 0 => Use::Whole(0, lost),
            Use::Halves => Use::Halves,
            // (Draws recorded for a half count for a few frames more.)
            Use::Whole(n, _) if n < LATE => Use::Whole(n + 1, lost),
            Use::Whole(_, known) if lost != known => Use::Off,
            whole => whole,
        }
    }
}

/// How the kernels of a pulled pass go into the stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mark {
    /// Plain barriers around them.
    None,
    /// They write half `side`; `ahead`, they need no drawing before them but what reads it.
    Half { side: u32, ahead: bool },
}

impl Mark {
    /// The flags of the barrier at the kernels' start or `end`: one of every stage and the marks of
    /// `bridge/metal/pull-overlap.h`; `None` for a plain barrier.
    pub(crate) fn flags(self, end: bool) -> Option<u64> {
        let Mark::Half { side, ahead } = self else { return None };
        let marks = if end { 1 << 14 } else { 1 << 11 | u64::from(ahead) << 12 | u64::from(side) << 13 };
        Some(0x1ff | marks)
    }
}

/// The pulled passes of one stream so far.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Order {
    /// Whether this stream's passes take turns in halves; settled by its first.
    halves: Option<bool>,
    side: u32,
    /// A pass's kernels waited for everything before them.
    waited: bool,
    /// A draw since then wrote a buffer or a view.
    wrote: bool,
}

impl Order {
    /// The part of a ring of `bytes` the next pulled pass uses, where the ring is halved now or not.
    pub(crate) fn region(&mut self, bytes: u64, halved: impl FnOnce() -> bool) -> Region {
        Region::of(bytes, *self.halves.get_or_insert_with(halved), self.side)
    }

    /// A render pass ended that `wrote` something besides its targets, with pulled draws if
    /// `textures` is given: whether one of their kernels reads a texture.
    pub(crate) fn passed(&mut self, wrote: bool, textures: Option<bool>) -> Mark {
        let mut mark = Mark::None;
        if let Some(textures) = textures {
            let halves = self.halves == Some(true);
            let ahead = halves && self.waited && !self.wrote && !textures;
            if halves {
                mark = Mark::Half { side: self.side, ahead };
                self.side ^= 1;
            }
            if !ahead {
                (self.waited, self.wrote) = (true, false);
            }
        }
        self.wrote |= wrote;
        mark
    }
}

/// `HAYT_METAL_PULL_OVERLAP` (on unless `0`), where the Metal 4 command path runs: the Metal 3
/// one keeps every pass's kernels behind the drawing before them.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn overlap() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let is = |name: &str, off: bool| std::env::var(name).map_or(!off, |v| !matches!(v.trim(), "" | "0"));
        is("HAYT_METAL_PULL_OVERLAP", false) && is("HAYT_METAL4_CMD", true)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_halves_share_nothing_and_stay_inside_the_ring() {
        for mib in [3, 256, 384, 512, 2048] {
            let bytes = mib << 20;
            let [a, b] = [0, 1].map(|side| Region::of(bytes, true, side));
            let whole = Region::of(bytes, false, 1);
            let spans = |r: &Region| [(r.header, r.header + HEADER), (r.record(0), r.record(MOST_DRAWS)), (r.data, r.data + r.size)];
            for x in spans(&a) {
                assert!(x.1 <= bytes);
                for y in spans(&b) {
                    assert!(x.1 <= y.0 || y.1 <= x.0, "{mib} MiB: {x:?} and {y:?}");
                }
            }
            assert!(spans(&b).iter().all(|s| s.1 <= bytes));
            assert_eq!(whole, Region { size: bytes - DATA_AT, ..a });
            assert!(whole.data + whole.size == bytes && a.line < a.size);
        }
    }

    #[test]
    fn the_ring_is_halved_only_when_it_was_never_crowded() {
        let mut u = Use::Trying(0);
        for _ in 0..SETTLE {
            u = u.next(0, 0, true);
            assert!(matches!(u, Use::Trying(_)));
        }
        u = u.next(0, 0, true);
        assert_eq!(u, Use::Halves);
        // Lost in a half: whole again, and the same losses, seen late, do not end the route.
        u = u.next(2, 9, true);
        for lost in [2, 3, 5] {
            u = u.next(lost, 9, true);
        }
        for _ in 0..100 {
            u = u.next(5, 40, true);
        }
        assert!(matches!(u, Use::Whole(..)));
        assert_eq!(u.next(6, 40, true), Use::Off);
        // Crowded while it is tried, or no overlap: whole for good, and a loss ends the route.
        for start in [Use::Trying(3).next(0, 1, true), Use::Trying(3).next(0, 0, false)] {
            assert_eq!(start.next(0, 1, true), start);
            assert_eq!(start.next(1, 1, true), Use::Off);
        }
        assert_eq!(Use::Trying(3).next(1, 1, true), Use::Off);
        assert_eq!(Use::Off.next(0, 0, true), Use::Off);
    }

    #[test]
    fn the_marks_are_the_librarys() {
        let header = include_str!("../../../bridge/metal/pull-overlap.h");
        for (name, bit) in [("PULL_BEGIN", 11), ("PULL_AHEAD", 12), ("PULL_SIDE", 13), ("PULL_END", 14)] {
            assert!(header.contains(&format!("    {name} = 1 << {bit},\n")), "{name}");
        }
        let flags = |side, ahead, end| Mark::Half { side, ahead }.flags(end);
        assert_eq!(flags(0, false, false), Some(0x1ff | 1 << 11));
        assert_eq!(flags(0, true, false), Some(0x1ff | 1 << 11 | 1 << 12));
        assert_eq!(flags(1, true, false), Some(0x1ff | 1 << 11 | 1 << 12 | 1 << 13));
        assert_eq!(flags(1, true, true), Some(0x1ff | 1 << 14));
        assert_eq!(Mark::None.flags(false), None);
    }

    #[test]
    fn kernels_run_ahead_only_of_drawing_they_cannot_read() {
        let half = |side, ahead| Mark::Half { side, ahead };
        let begun = || {
            let mut o = Order::default();
            o.region(64 << 20, || true);
            o
        };
        let mut o = begun();
        // The first waits, its neighbours do not, and they take turns.
        assert_eq!(o.passed(false, Some(false)), half(0, false));
        assert_eq!(o.passed(false, Some(false)), half(1, true));
        assert_eq!(o.passed(false, None), Mark::None);
        assert_eq!(o.passed(false, Some(false)), half(0, true));
        // A kernel that reads a texture waits; what comes after it need not.
        assert_eq!(o.passed(false, Some(true)), half(1, false));
        assert_eq!(o.passed(false, Some(false)), half(0, true));
        // A pass that writes a buffer, pulled or not, is waited for once.
        assert_eq!(o.passed(true, None), Mark::None);
        assert_eq!(o.passed(false, Some(false)), half(1, false));
        assert_eq!(o.passed(true, Some(false)), half(0, true));
        assert_eq!(o.passed(false, None), Mark::None);
        assert_eq!(o.passed(false, Some(false)), half(1, false));
        assert_eq!(o.passed(false, Some(false)), half(0, true));
        // A write ahead of the stream's first pulled pass is behind that one's wait.
        let mut o = begun();
        o.passed(true, None);
        assert_eq!(o.passed(false, Some(false)), half(0, false));
        assert_eq!(o.passed(false, Some(false)), half(1, true));
        // A whole ring: no turns, whatever the ring's use becomes while the stream is recorded.
        let mut o = Order::default();
        let whole = o.region(64 << 20, || false);
        for _ in 0..3 {
            assert_eq!(o.passed(false, Some(false)), Mark::None);
            assert_eq!(o.region(64 << 20, || true), whole);
        }
    }
}
