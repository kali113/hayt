//! `HAYT_NO_READ_AHEAD` (on unless `0`; Metal host only): macOS does not read ahead in the title's archives.
//!
//! For a file read slowly in order, such as an archive of movies, macOS fetches up to some 200 MB at once. On a
//! slow external drive every other read then waits seconds behind that. The title reads its archives in the pieces
//! it needs. `bridge/metal/read-ahead.h` marks the open file.
//!
//! Adapted from earlier GPL-3.0-or-later projects (see NOTICE).

/// Whether a file at `path`, opened with these Win32 numbers, is an archive opened only to read.
#[cfg_attr(not(windows), allow(dead_code))]
fn wanted(path: &[u16], access: u32, disposition: u32) -> bool {
    /// `GENERIC_WRITE`, `GENERIC_ALL`, `FILE_WRITE_DATA`, `FILE_APPEND_DATA`.
    const WRITES: u32 = 0x4000_0000 | 0x1000_0000 | 2 | 4;
    const OPEN_EXISTING: u32 = 3;
    let end = path.iter().position(|&c| c == 0).unwrap_or(path.len());
    access & WRITES == 0
        && disposition == OPEN_EXISTING
        && path[..end].last_chunk::<4>().is_some_and(|tail| {
            tail.iter().zip(b".rpf").all(|(&c, &want)| u8::try_from(c).is_ok_and(|c| c.eq_ignore_ascii_case(&want)))
        })
}

/// The title opened the file at `path` as `handle`. Leaves the thread's last error as it is.
#[cfg(windows)]
pub(crate) fn opened(path: &[u16], access: u32, disposition: u32, handle: *mut std::ffi::c_void) {
    use windows_sys::Win32::Foundation::{GetLastError, SetLastError};
    if handle.is_null() || handle as isize == -1 || !wanted(path, access, disposition) {
        return;
    }
    // SAFETY: plain query of the thread's last error.
    let error = unsafe { GetLastError() };
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *ON.get_or_init(|| hayt_metal_bridge::metal_on() && hayt_core::switch::on("HAYT_NO_READ_AHEAD")) {
        let path = String::from_utf16_lossy(path.split(|&c| c == 0).next().unwrap_or_default());
        let name = path.rsplit(['\\', '/']).next().unwrap_or(&path);
        let marked = hayt_metal_bridge::bridge::Bridge::read_ahead_off(handle as usize, name);
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| tracing::info!(marked, "HAYT_NO_READ_AHEAD: macOS does not read ahead in the title's archives"));
    }
    // SAFETY: sets the thread's last error.
    unsafe { SetLastError(error) };
}

#[cfg(test)]
mod tests {
    use super::wanted;

    #[test]
    fn archives_opened_to_read_are_marked_and_nothing_else() {
        const READ: u32 = 0x8000_0000;
        let wide = |s: &str| s.encode_utf16().collect::<Vec<u16>>();
        for path in ["G:\\data\\movies.rpf", "movies.RPF\0", "g:/x/a.rpf\0.txt"] {
            assert!(wanted(&wide(path), READ, 3), "{path:?}");
        }
        for path in ["G:\\data\\movies.bk2", "rpf", "", "a.rpf.tmp", "a.\u{172}pf"] {
            assert!(!wanted(&wide(path), READ, 3), "{path:?}");
        }
        let archive = wide("a.rpf");
        assert!(!wanted(&archive, READ | 0x4000_0000, 3), "opened to write");
        assert!(!wanted(&archive, READ, 2), "made anew");
    }
}
