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





}
