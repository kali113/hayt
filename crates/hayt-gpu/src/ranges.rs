//! Sets of byte ranges, for the memory a submission has brought up to date
//! and what it still has to (`crate::host`'s batch of refreshes).

#[cfg(any(feature = "diagnostics", test))]
use std::cmp::Reverse;
#[cfg(any(feature = "diagnostics", test))]
use std::collections::BinaryHeap;
#[cfg(any(feature = "diagnostics", test))]
use std::fmt;

/// Byte ranges `[from, to)`, in order and apart: ranges that touch or
/// overlap are one. A few per host copy, so a vector is the cheapest set.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Ranges(Vec<(usize, usize)>);



/// How many of a submission's largest refresh ranges are logged.
#[cfg(any(feature = "diagnostics", test))]
const REFRESH_TOP: usize = 8;

/// A bounded summary of the ranges a submission refreshed into host shadows.
/// The ranges are attributed only to their host copy: a batch combines
/// requests from lists, view heaps and page tables, and does not retain a
/// reliable descriptor or view owner for each range.
#[cfg(any(feature = "diagnostics", test))]
#[derive(Default)]
pub(crate) struct RefreshSummary {
    bytes: u64,
    ranges: u64,
    largest: BinaryHeap<Reverse<RefreshedRange>>,
}

/// One refreshed range, ordered largest first and then by title address.
#[cfg(any(feature = "diagnostics", test))]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct RefreshedRange {
    len: u64,
    title: u64,
    host_gpu: u64,
}

#[cfg(any(feature = "diagnostics", test))]
impl Ord for RefreshedRange {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.len
            .cmp(&other.len)
            .then_with(|| other.title.cmp(&self.title))
            .then_with(|| other.host_gpu.cmp(&self.host_gpu))
    }
}

#[cfg(any(feature = "diagnostics", test))]
impl PartialOrd for RefreshedRange {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

#[cfg(any(feature = "diagnostics", test))]
impl RefreshSummary {
    /// Counts a range of `len` title bytes and where it lands in host memory.
    pub(crate) fn record(&mut self, title: u64, len: u64, host_gpu: u64) {
        self.bytes = self.bytes.saturating_add(len);
        self.ranges = self.ranges.saturating_add(1);
        if len == 0 {
            return;
        }
        let range = RefreshedRange {
            len,
            title,
            host_gpu,
        };
        if self.largest.len() < REFRESH_TOP {
            self.largest.push(Reverse(range));
        } else if self.largest.peek().is_some_and(|worst| range > worst.0) {
            self.largest.pop();
            self.largest.push(Reverse(range));
        }
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn is_empty(&self) -> bool {
        self.ranges == 0
    }
}

#[cfg(any(feature = "diagnostics", test))]
impl fmt::Display for RefreshSummary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} ranges, {} bytes", self.ranges, self.bytes)?;
        let mut largest: Vec<_> = self.largest.iter().copied().collect();
        largest.sort_unstable();
        for Reverse(range) in largest {
            write!(
                f,
                "; title {:#x}+{:#x} host_gpu {:#x}",
                range.title, range.len, range.host_gpu
            )?;
        }
        Ok(())
    }
}

/// The small buffer ranges (constant buffers and other views of at most
/// [`SMALL_READ`] bytes) that the commands of a submission read through
/// their tables, in the order its steps name them, to tell when a title
/// copy later in the same submission writes one (`crate::host`,
/// `Batch::rewritten`; diagnostics).
#[cfg(any(feature = "diagnostics", test))]
#[derive(Default)]
pub(crate) struct SmallReads(Vec<(usize, usize)>);

/// The longest range [`SmallReads`] keeps.
#[cfg(any(feature = "diagnostics", test))]
pub(crate) const SMALL_READ: usize = 256;

#[cfg(any(feature = "diagnostics", test))]
impl SmallReads {
    /// A command reads `[at, at + len)`.
    pub(crate) fn read(&mut self, at: usize, len: usize) {
        let range = (at, at.saturating_add(len));
        // Kept short: a world submission names tens of thousands, most of
        // them the ranges just named.
        if len == 0 || len > SMALL_READ || self.0.len() >= 16384 || self.0.iter().rev().take(64).any(|r| *r == range) {
            return;
        }
        self.0.push(range);
    }

    /// What a copy into `[at, at + len)` writes of the ranges read so far:
    /// each part as (from, to), and how many of the ranges hold it.
    pub(crate) fn written(&self, at: usize, len: usize) -> Vec<(usize, usize, usize)> {
        let end = at.saturating_add(len);
        let mut out: Vec<(usize, usize, usize)> = Vec::new();
        for &(from, to) in &self.0 {
            let (a, b) = (from.max(at), to.min(end));
            if a >= b {
                continue;
            }
            match out.iter_mut().find(|o| (o.0, o.1) == (a, b)) {
                Some(o) => o.2 += 1,
                None => out.push((a, b, 1)),
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::{REFRESH_TOP, Ranges, RefreshSummary, SMALL_READ, SmallReads};



    /// A copy writes the small ranges read before it where they overlap,
    /// counted per range; long ranges and ranges read after it are not its.
    #[test]
    fn a_copy_writes_the_small_ranges_read_before_it() {
        let mut reads = SmallReads::default();
        assert!(reads.written(0x1000, 0x100).is_empty());
        reads.read(0x1fe0, 32);
        reads.read(0x1fe0, 32);
        reads.read(0x1cd0, 48);
        reads.read(0x1fe0, 32);
        reads.read(0x4000, SMALL_READ + 1);
        reads.read(0x5000, 0);
        // The same range named three times is kept once.
        assert_eq!(reads.written(0x1fe0, 32), vec![(0x1fe0, 0x2000, 1)]);
        assert_eq!(reads.written(0x1ff0, 0x100), vec![(0x1ff0, 0x2000, 1)]);
        assert_eq!(
            reads.written(0x1000, 0x1000),
            vec![(0x1fe0, 0x2000, 1), (0x1cd0, 0x1d00, 1)]
        );
        assert!(reads.written(0x2000, 0x1000).is_empty());
        assert!(reads.written(0x4000, 0x200).is_empty());
        // Two views of different lengths at one address are two ranges.
        reads.read(0x1fe0, 16);
        assert_eq!(
            reads.written(0x1fe0, 16),
            vec![(0x1fe0, 0x1ff0, 2)]
        );
    }

    /// Synthetic ranges arrive out of order: totals cover all of them, while
    /// the formatted largest are bounded and ties have a stable order.
    #[test]
    fn refresh_summary_orders_caps_and_formats_ranges() {
        let ranges = [
            (0x1000, 0x20, 0x2000),
            (0x5000, 0x100, 0x9000),
            (0x3000, 0x40, 0x5000),
            (0x8000, 0xc0, 0xd000),
            (0x2000, 0x100, 0x4000),
            (0x6000, 0x10, 0xa000),
            (0x7000, 0x200, 0xb000),
            (0x9000, 0x60, 0xe000),
            (0x4000, 0x80, 0x6000),
            (0xa000, 0x8, 0xf000),
        ];
        let mut summary = RefreshSummary::default();
        for &(title, len, host_gpu) in &ranges {
            summary.record(title, len, host_gpu);
        }
        assert_eq!(summary.ranges, ranges.len() as u64);
        assert_eq!(summary.bytes, ranges.iter().map(|r| r.1).sum());
        assert_eq!(
            summary.to_string(),
            concat!(
                "10 ranges, 1560 bytes",
                "; title 0x7000+0x200 host_gpu 0xb000",
                "; title 0x2000+0x100 host_gpu 0x4000",
                "; title 0x5000+0x100 host_gpu 0x9000",
                "; title 0x8000+0xc0 host_gpu 0xd000",
                "; title 0x4000+0x80 host_gpu 0x6000",
                "; title 0x9000+0x60 host_gpu 0xe000",
                "; title 0x3000+0x40 host_gpu 0x5000",
                "; title 0x1000+0x20 host_gpu 0x2000",
            ),
            "only the top {REFRESH_TOP} are logged, largest first"
        );
        assert!(!summary.to_string().contains("0x6000+0x10"));
        assert!(!summary.to_string().contains("0xa000+0x8"));
    }







}
