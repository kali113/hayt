//! mac: when [`crate::shadow::release_idle`] gives up
//! the host copies of title memory that no view or list asked for lately,
//! and a line every 5 s of what went.
//!
//! `HAYT_RELEASE_COPIES` (off unless set, so that a run with it is a
//! clean A/B):
//!
//! - unset or `0`: never.
//! - `1` (or any value other than the two below): while less
//!   than `HAYT_RAM_LOW` (0.10) of the computer's memory is free as Wine
//!   counts it, until `HAYT_RAM_FREE` (0.15) is, together with the host
//!   textures (`crate::resource::evict_unused`). Wine counts free plus
//!   inactive pages (`host_statistics64`, `free_count + inactive_count`,
//!   `ntdll/unix/system.c`; `GlobalMemoryStatusEx` keeps it for a second).
//!   Inactive pages include anonymous ones, which macOS frees only by
//!   compressing or swapping them, so that count does not fall as the
//!   compressor and swap grow: on the 48 GB M4 Pro in the boat it read about
//!   7 GB (14 %) while macOS had 0.1 GB free, 7.4 GB in the compressor and
//!   2.4 GB swapped out.
//! - `host`, `host:<low GB>` or `host:<low GB>:<free GB>`: while less than
//!   `low` GB ([`HOST_LOW_GB`]) is available as macOS counts it, until
//!   `free` GB (`low` + [`HOST_ABOVE_GB`]) is. The textures keep Wine's
//!   count. macOS's count is `kern.memorystatus_level`, the share that
//!   `memory_pressure` prints as "System-wide memory free percentage": free
//!   pages and pages macOS can drop without compressing them (file-backed,
//!   purgeable), not the anonymous inactive pages Wine adds. `host:0` gives
//!   nothing up but still writes the 5-s line, with both counts.
//!
//! With any of the last two, a line every 5 s gives the copies and MB given
//! up in those 5 s, the MB since the start, the copies made again since the
//! start, what the copies that may go hold now, and the memory as both
//! counts see it, with macOS's compressor and swap.

#![cfg_attr(not(windows), allow(dead_code))]









#[cfg(windows)]
mod imp {







    /// The memory as macOS counts it, read with `sysctl(2)` straight from
    /// The title's x86-64 code under Rosetta (as `crate::alias` makes its
    /// Mach calls).
    pub(crate) mod host {






    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const G: u64 = 1 << 30;





}
