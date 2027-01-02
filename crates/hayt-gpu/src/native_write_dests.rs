//! mac: the recorder's `immediate writes` reason (`HAYT_METAL_RECORD`):
//! which memory a bottom-of-pipe value write goes to and what became of the
//! Mac-side buffer over it, counted at record time and logged for the first
//! write into each run of memory (docs/metal/COMPATIBILITY.md, "Native
//! compatibility metrics"). Counting only: nothing here changes what runs.
//!
//! The recorder stops a list for a value write whose destination has no
//! buffer the native side can store through (`native_metal::resolve_buffer`:
//! in the registry *and* answered by the Mac side, which writes 0 for a
//! buffer it refused), while the writes census once counted registry
//! presence alone. [`Dest`] tells the two apart.
//!
//! Plain std (the Windows glue is in `native_metal.rs` and `host.rs`), so the
//! rules' tests run everywhere.

#![cfg_attr(not(windows), allow(dead_code))]

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Which memory a destination is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Memory {
    /// Views of a physical section (`xmem` mappings).
    Section = 0,
    /// A committed private region (`VirtualAlloc`).
    Region = 1,
    /// A span over views of several sections.
    Span = 2,
    /// In none of them.
    Unregistered = 3,
}





const MEMORY_NAMES: [&str; 4] = ["section views", "private regions", "spans", "outside the registry"];
const BUFFER_NAMES: [&str; 4] = ["answered", "not answered or refused", "lift handshake", "no buffer kept"];

/// Value writes seen at record time, by destination memory and by what
/// became of the buffer over it.
static WRITES: [[AtomicU64; 4]; 4] = [const { [const { AtomicU64::new(0) }; 4] }; 4];

/// Value writes with no usable Mac-side buffer that were left to the CPU's
/// store after the fence, as timestamps are (`HAYT_METAL_CPU_WRITES=1`).
static LEFT_TO_CPU: AtomicU64 = AtomicU64::new(0);




/// The census line of the value writes' destinations at record time.
pub(crate) fn line() -> String {
    let count = |m: usize, b: usize| WRITES[m][b].load(Relaxed);
    let by = MEMORY_NAMES
        .iter()
        .enumerate()
        .map(|(m, name)| {
            if m == Memory::Unregistered as usize {
                format!("{name} {}", (0..4).map(|b| count(m, b)).sum::<u64>())
            } else {
                format!("{name} {}", (0..4).map(|b| count(m, b).to_string()).collect::<Vec<_>>().join("/"))
            }
        })
        .collect::<Vec<_>>()
        .join(", ");
    format!(
        "native Metal immediate writes at record time (value writes by destination memory; by the Mac-side buffer: {}): {by}; left to the CPU's store after the fence (HAYT_METAL_CPU_WRITES): {}",
        BUFFER_NAMES.join(" / "),
        LEFT_TO_CPU.load(Relaxed)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const LIFT_TAKEN: u64 = u64::MAX - 1;



}
