//! Title memory shaders reach only through pointers gets copies
//! (`HAYT_POINTER_PAGES=1`, off by default,
//! section 7).
//!
//! The page table names the host copies that draws and dispatches made
//! through views (`crate::shadow`). Memory reached only by an address a
//! shader computes, such as the nodes of the ray-tracing structures, which
//! the builder and the tracers follow by pointer, has no copy: it reads 0
//! and takes no writes. Every ray then finds nothing. And as each such
//! read is a miss, every frame withholds what shaders wrote
//! (`super::withholding`). In the runs of 27 November with the builder on,
//! 5 to 11 pages and one or two whole 256 MiB regions a frame missed.
//!
//! Here each missed page that is committed title memory gets a copy
//! ([`crate::shadow::find`]: the title buffer holding it, else a loose
//! window), so the next submission's page table names it. A region with
//! no block is known by its number only (the shader marks the region
//! where it has no page entries): the first committed memory in it gets a
//! copy, so the region has a block, and later misses in it name their
//! pages. A page that is not committed (a stale or garbage pointer) stays
//! missing, as before.
//!
//! The idea: copies shaders reached through pointers, from fault notes.
//! A bound on such pages (2,048, say) is met within a minute of ray
//! tracing: there is none here.

use std::sync::atomic::{AtomicU64, Ordering};





/// Whether a list's miss check let a null-page read pass since the last
/// [`take_spared`] (checks run one submission at a time).
static SPARED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Bytes of views that went back into title memory since the last
/// [`take_null`] that would have been kept without [`null_page_free`].
static SPARED_BYTES: AtomicU64 = AtomicU64::new(0);



/// Whether a miss check let a null-page read pass since the last call.
pub(crate) fn take_spared() -> bool {
    SPARED.swap(false, Ordering::Relaxed)
}

/// `bytes` of views went back into title memory that the frame would have
/// kept without [`null_page_free`] (`crate::host`).
pub(crate) fn note_spared(bytes: u64) {
    SPARED_BYTES.fetch_add(bytes, Ordering::Relaxed);
}



/// Tests: [`unallocated_free`] whatever the variable says.
#[cfg(test)]
pub(crate) static UNALLOCATED_FREE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);








#[cfg(test)]
thread_local! {
    /// [`null_page_free`] holds on this thread ([`NullFreeHere`]).
    static NULL_FREE_HERE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };

    /// Whether a miss check of this thread let a null-page read pass since
    /// its last [`take_spared_here`].
    static SPARED_HERE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Tests: while it lives, [`null_page_free`] holds on this thread, whatever
/// the variables say (other threads' tests keep the default).
#[cfg(test)]
pub(crate) struct NullFreeHere;

#[cfg(test)]
impl NullFreeHere {
    pub(crate) fn new() -> Self {
        NULL_FREE_HERE.with(|on| on.set(true));
        NullFreeHere
    }
}

#[cfg(test)]
impl Drop for NullFreeHere {
    fn drop(&mut self) {
        NULL_FREE_HERE.with(|on| on.set(false));
    }
}

/// Tests: whether a miss check of this thread let a null-page read pass
/// since its last call. [`take_spared`] tells of every thread's checks, and
/// other tests' submissions call it at any time (`super::note_submission`).
#[cfg(test)]
pub(crate) fn take_spared_here() -> bool {
    SPARED_HERE.with(std::cell::Cell::take)
}

/// Tests: [`on`] whatever the variable says.
#[cfg(test)]
pub(crate) static FORCED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
















#[cfg(test)]
mod tests {
    use super::*;

    /// A missed page is copied at its page; one in the null page is not; a
    /// region is copied at its first committed byte, looked for from the
    /// region's start (past the null page in region 0) to its end.
    #[test]
    fn missed_pages_and_regions_name_what_to_copy() {
        let none = |_: u64, _: u64| None;
        assert_eq!(target(Missed::Page(0x9b2c4_1234), none), Some(0x9b2c4_0000));
        assert_eq!(target(Missed::Page(0x8000), none), None, "the null page");
        assert_eq!(target(Missed::Page(0), none), None);
        let asked = std::cell::Cell::new((0, 0));
        let at = |s: u64, e: u64| {
            asked.set((s, e));
            Some(s + 0x40_0000)
        };
        assert_eq!(target(Missed::Region(0x71_5000_0000), at), Some(0x71_5040_0000));
        assert_eq!(asked.get(), (0x71_5000_0000, 0x71_6000_0000));
        assert_eq!(target(Missed::Region(0), at), Some(0x10000 + 0x40_0000));
        assert_eq!(asked.get(), (0x10000, 0x1000_0000));
        assert_eq!(target(Missed::Region(0x71_5000_0000), none), None, "nothing committed");
    }

    /// The null page is region 0's first page, in a block of its own; not
    /// block 0 (regions with no block), nor another page or region.
    #[test]
    fn the_null_page_is_region_0s_first_page() {
        let blocks = [usize::MAX, 0, 7];
        let n = 4096;
        assert!(is_null_page(&blocks, n, n));
        assert!(!is_null_page(&blocks, n + 1, n), "the second page");
        assert!(!is_null_page(&blocks, 2 * n, n), "region 7");
        assert!(!is_null_page(&blocks, 0, n), "block 0");
        assert!(!is_null_page(&blocks, 3 * n, n), "past the blocks");
    }

    /// The budget admits new copies until they would pass it; one counted
    /// before is free; the count is the copies' bytes.
    #[test]
    fn the_budget_admits_copies_until_it_is_full() {
        let mut held = Default::default();
        assert!(admit(&mut held, 0x1000_0000, 4 << 20, 10 << 20));
        assert!(admit(&mut held, 0x2000_0000, 4 << 20, 10 << 20));
        assert!(admit(&mut held, 0x1000_0000, 4 << 20, 10 << 20), "counted before");
        assert!(!admit(&mut held, 0x3000_0000, 4 << 20, 10 << 20), "past the budget");
        assert_eq!(held.1, 8 << 20);
        assert!(admit(&mut held, 0x3000_0000, 2 << 20, 10 << 20), "a smaller one fits");
    }

    /// Memory no one allocated is told from memory that is: a free
    /// region far from any allocation, against a live allocation and the
    /// null page.
    #[test]
    fn memory_no_one_allocated_is_told_apart() {
        let held = vec![1u8; 1 << 16];
        let at = held.as_ptr() as u64;
        assert!(!free_span(at & !(PAGE - 1), PAGE), "a live allocation");
        assert!(!never_allocated(Missed::Page(0)), "the null page");
        // Far above what the title or the heap allocates. Not just below 2^47: Wine
        // commits memory of its own there for an ARM64EC process (`VirtualQuery` says
        // `MEM_COMMIT` at 0x7fff_e000_0000).
        let far = 1u64 << 46;
        assert!(free_span(far, REGION));
        assert!(never_allocated(Missed::Region(far)));
        assert!(never_allocated(Missed::Page(far + 3 * PAGE)));
    }

    /// The host's memory map: a committed allocation is found from below
    /// it, and nothing past it.
    #[test]
    fn the_first_committed_byte_is_found_by_the_memory_map() {
        let held = vec![1u8; 3 << 16];
        let at = held.as_ptr() as u64;
        assert_eq!(first_committed(at, at + 1), Some(at));
        let page = at.next_multiple_of(1 << 16);
        assert_eq!(first_committed(page, page + (1 << 16)), Some(page));
    }
}
