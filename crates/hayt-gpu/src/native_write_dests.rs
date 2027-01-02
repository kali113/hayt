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

    #[test]
    fn a_reply_word_is_an_address_nothing_yet_or_the_lift_handshake() {
        assert_eq!(Buffer::of_reply(0, LIFT_TAKEN), Buffer::Waiting);
        assert_eq!(Buffer::of_reply(0x1_0000_0000, LIFT_TAKEN), Buffer::Answered);
        assert_eq!(Buffer::of_reply(LIFT_TAKEN, LIFT_TAKEN), Buffer::Lift);
        assert_eq!(Buffer::of_reply(u64::MAX, LIFT_TAKEN), Buffer::Lift);
    }

    #[test]
    fn a_destination_is_usable_when_registered_and_answered() {
        let d = |memory, buffer| Dest { memory, buffer, id: Some(1), run: Some((0x1000, 0x1000)) };
        assert!(d(Memory::Section, Buffer::Answered).usable());
        assert!(d(Memory::Region, Buffer::Answered).usable());
        assert!(!d(Memory::Region, Buffer::Waiting).usable());
        assert!(!d(Memory::Region, Buffer::Lift).usable());
        assert!(!d(Memory::Section, Buffer::Missing).usable());
        let none = Dest { memory: Memory::Unregistered, buffer: Buffer::Missing, id: None, run: None };
        assert!(!none.usable());
    }

    #[test]
    fn the_line_counts_by_memory_and_buffer_and_a_run_is_logged_once() {
        let dest = Dest {
            memory: Memory::Region,
            buffer: Buffer::Waiting,
            id: Some(9),
            run: Some((0x7000_0000, 0x2330_0000)),
        };
        let at = |d: Dest| WRITES[d.memory as usize][d.buffer as usize].load(Relaxed);
        let before = at(dest);
        let mut described = 0;
        note(0x7000_0100, 8, dest, || {
            described += 1;
            "private".into()
        });
        // Not described again: the run is logged once.
        note(0x7000_0108, 8, dest, || {
            described += 1;
            "private".into()
        });
        assert!(described <= 1);
        assert!(at(dest) >= before + 2);
        left_to_cpu();
        // A usable write is counted and never described.
        let usable = Dest { memory: Memory::Section, buffer: Buffer::Answered, id: Some(2), run: Some((0x1000, 0x1000)) };
        note(0x1000, 8, usable, || unreachable!("a usable write is not logged"));
        let line = line();
        assert!(line.contains("private regions") && line.contains("outside the registry"), "{line}");
        assert!(line.contains("left to the CPU"), "{line}");
        let logged = LOGGED.lock().unwrap();
        assert_eq!(logged.iter().filter(|&&r| r == 0x7000_0000).count(), 1);
    }
}
