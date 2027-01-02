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

    /// Unset or `0` is off on this line; `1` and other values release
    /// under memory pressure; `host` takes macOS's count with its marks.
    #[test]
    fn the_switch_picks_the_mode() {
        assert_eq!(mode_from(None), Mode::Off);
        assert_eq!(mode_from(Some("0")), Mode::Off);
        assert_eq!(mode_from(Some(" 0 ")), Mode::Off);
        assert_eq!(mode_from(Some("1")), Mode::Wine);
        assert_eq!(mode_from(Some("yes")), Mode::Wine);
        assert_eq!(mode_from(Some("hostile")), Mode::Wine);
        assert_eq!(
            mode_from(Some("host")),
            Mode::Host {
                low: 15 * G,
                free: 17 * G
            }
        );
        assert_eq!(
            mode_from(Some("host:4")),
            Mode::Host {
                low: 4 * G,
                free: 6 * G
            }
        );
        assert_eq!(
            mode_from(Some("host:4:8")),
            Mode::Host {
                low: 4 * G,
                free: 8 * G
            }
        );
        assert_eq!(
            mode_from(Some("host:0")),
            Mode::Host { low: 0, free: 2 * G }
        );
    }

    /// A mark that is no number of GB is left out, and `free` is never
    /// under `low`.
    #[test]
    fn host_marks_ignore_bad_values_and_keep_their_order() {
        let default = mode_from(Some("host"));
        for bad in ["host:", "host:x", "host:-1", "host:2000", "host:nan"] {
            assert_eq!(mode_from(Some(bad)), default, "{bad:?}");
        }
        assert_eq!(
            mode_from(Some("host:8:4")),
            Mode::Host {
                low: 8 * G,
                free: 8 * G
            }
        );
        assert_eq!(
            mode_from(Some("host:4:x")),
            Mode::Host {
                low: 4 * G,
                free: 6 * G
            }
        );
    }

    /// Below `low` it asks for what brings the memory up to `free`; at or
    /// above `low`, nothing. `low` 0 never asks.
    #[test]
    fn host_excess_works_to_the_free_mark() {
        assert_eq!(host_excess(14 * G, 15 * G, 17 * G), 3 * G);
        assert_eq!(host_excess(15 * G, 15 * G, 17 * G), 0);
        assert_eq!(host_excess(0, 0, 2 * G), 0);
        assert_eq!(host_excess(G, 2 * G, 2 * G), G);
    }

    /// The window counts copies, bytes and the frames in which some went.
    #[test]
    fn the_window_counts_frames_with_copies() {
        let mut c = Counts::default();
        c.add(0, 0);
        c.add(3, 30);
        c.add(1, 5);
        assert_eq!(
            c,
            Counts {
                copies: 4,
                bytes: 35,
                frames: 2
            }
        );
    }

    /// Under Wine on macOS, macOS's count reads: a share of the memory
    /// available, and the compressor and swap.
    #[cfg(windows)]
    #[test]
    fn macos_memory_reads_under_rosetta() {
        if !crate::watch::rosetta() && crate::metal::made().is_none() {
            assert!(host::memory().is_none());
            return;
        }
        let m = host::memory().expect("macOS's count");
        assert!(m.available > 0 && m.available < 1024 * G, "{m:?}");
        assert!(m.compressor.is_some() && m.swap.is_some(), "{m:?}");
    }
}
