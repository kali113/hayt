//! mac: fast marked and snapshot copy-back (`HAYT_COPY_BACK_SPANS=1`).
//!
//! Kept in its own file, apart from `shadow.rs`.


#[cfg(test)]
use super::MARKED_SPLIT;




thread_local! {
    /// Warm 64 KiB page buffer per thread, avoiding repeated heap allocations
    /// and zero-fill page faults while staying hot in L1/L2 cache.
    static SCAN_BUF: std::cell::Cell<Vec<u8>> = const { std::cell::Cell::new(Vec::new()) };
}


