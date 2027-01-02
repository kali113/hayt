//! Movie skipping policy and Bink2 IAT hooks (`HAYT_SKIP_MOVIES`).
//!
//! Supported values:
//! - unset / empty / `0` / `off` / `false`: disabled.
//! - `log` / `list`: observe and log movie opens without skipping.
//! - `intro` / `startup`: skip movies opened before the 3D world starts
//!   rendering (`hayt_gpu::queue::world_entered()`).
//! - `all` / `1` / `on` / `true`: skip all movies.
//! - `<glob1>,<glob2>`: comma-separated movie names (case-insensitive, `*`
//!   wildcard). Matches both with and without `.bk2`/`.bik` extensions when
//!   only one side includes an extension.
//! - Default skip behavior uses fast-finish on hooked Bink2 titles: open the
//!   movie normally, mute it, report it ready in `BinkWait`, and jump once to
//!   its final frame in `BinkNextFrame` so titles that wait for playback end
//!   do not hang on a black screen. Loose `.bk2`/`.bik` opens still fail as
//!   not found when Bink2 is not hooked.
//! - `fast:<rule>`: explicit alias for fast-finish mode (never fails loose
//!   file opens).
//! - `fail:<rule>`: opt into returning `NULL` from `BinkOpen*` (and failing
//!   loose `.bk2`/`.bik` opens).

use std::sync::{Mutex, OnceLock};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SkipMode {
    Off,
    Log,
    FailOpen,
    FastFinish,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SkipRule {
    All,
    Intro,
    Patterns(Vec<String>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Config {
    pub mode: SkipMode,
    pub rule: SkipRule,
    /// Whether unprefixed or `fail:` rules may fail loose `.bk2`/`.bik` opens
    /// as file-not-found (`false` for `fast:`, `log`, and `off`).
    pub allow_loose_fail: bool,
}

/// Parses `HAYT_SKIP_MOVIES` into a normalized skip mode and matching rule.
pub fn parse_config(raw: &str) -> Config {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("0")
        || trimmed.eq_ignore_ascii_case("off")
        || trimmed.eq_ignore_ascii_case("false")
    {
        return Config {
            mode: SkipMode::Off,
            rule: SkipRule::Patterns(Vec::new()),
            allow_loose_fail: false,
        };
    }
    if trimmed.eq_ignore_ascii_case("log") || trimmed.eq_ignore_ascii_case("list") {
        return Config {
            mode: SkipMode::Log,
            rule: SkipRule::All,
            allow_loose_fail: false,
        };
    }

    let (mode, allow_loose_fail, rest) =
        if trimmed.len() >= 5 && trimmed[..5].eq_ignore_ascii_case("fast:") {
            (SkipMode::FastFinish, false, trimmed[5..].trim())
        } else if trimmed.len() >= 5 && trimmed[..5].eq_ignore_ascii_case("fail:") {
            (SkipMode::FailOpen, true, trimmed[5..].trim())
        } else {
            (SkipMode::FastFinish, true, trimmed)
        };

    if rest.is_empty()
        || rest.eq_ignore_ascii_case("0")
        || rest.eq_ignore_ascii_case("off")
        || rest.eq_ignore_ascii_case("false")
    {
        return Config {
            mode: SkipMode::Off,
            rule: SkipRule::Patterns(Vec::new()),
            allow_loose_fail: false,
        };
    }
    if rest.eq_ignore_ascii_case("all")
        || rest.eq_ignore_ascii_case("1")
        || rest.eq_ignore_ascii_case("on")
        || rest.eq_ignore_ascii_case("true")
    {
        return Config {
            mode,
            rule: SkipRule::All,
            allow_loose_fail,
        };
    }
    if rest.eq_ignore_ascii_case("intro") || rest.eq_ignore_ascii_case("startup") {
        return Config {
            mode,
            rule: SkipRule::Intro,
            allow_loose_fail,
        };
    }

    let patterns: Vec<String> = rest
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_ascii_lowercase)
        .collect();
    if patterns.is_empty() {
        Config {
            mode: SkipMode::Off,
            rule: SkipRule::Patterns(Vec::new()),
            allow_loose_fail: false,
        }
    } else {
        Config {
            mode,
            rule: SkipRule::Patterns(patterns),
            allow_loose_fail,
        }
    }
}

/// Whether `name` (lower case) has a Bink movie extension (`.bk2` or `.bik`).
pub fn is_movie_file(name: &str) -> bool {
    name.ends_with(".bk2") || name.ends_with(".bik")
}

/// Matches `text` against `pattern`, where `*` stands for any run of bytes.
pub fn matches_glob(pattern: &[u8], text: &[u8]) -> bool {
    match pattern.split_first() {
        None => text.is_empty(),
        Some((b'*', rest)) => (0..=text.len()).any(|i| matches_glob(rest, &text[i..])),
        Some((c, rest)) => text.first() == Some(c) && matches_glob(rest, &text[1..]),
    }
}

fn movie_basename(path: &str) -> String {
    path.rsplit(['\\', '/'])
        .next()
        .unwrap_or(path)
        .to_ascii_lowercase()
}

fn strip_movie_ext(name: &str) -> &str {
    name.strip_suffix(".bk2")
        .or_else(|| name.strip_suffix(".bik"))
        .unwrap_or(name)
}

impl Config {
    /// Returns whether a movie with optional `name` should be skipped given
    /// whether the title has entered the 3D world.
    pub fn should_skip(&self, name: Option<&str>, world_entered: bool) -> bool {
        match (&self.mode, &self.rule) {
            (SkipMode::Off | SkipMode::Log, _) => false,
            (_, SkipRule::All) => true,
            (_, SkipRule::Intro) => !world_entered,
            (_, SkipRule::Patterns(patterns)) => {
                let Some(raw_name) = name else {
                    return false;
                };
                let base = movie_basename(raw_name);
                let base_is_movie = is_movie_file(&base);
                patterns.iter().any(|p| {
                    if matches_glob(p.as_bytes(), base.as_bytes()) {
                        return true;
                    }
                    let pat_is_movie = is_movie_file(p);
                    if !pat_is_movie && base_is_movie {
                        matches_glob(p.as_bytes(), strip_movie_ext(&base).as_bytes())
                    } else if pat_is_movie && !base_is_movie {
                        matches_glob(strip_movie_ext(p).as_bytes(), base.as_bytes())
                    } else {
                        false
                    }
                })
            }
        }
    }

    /// Returns whether a loose `.bk2`/`.bik` file open should fail as not found.
    pub fn should_skip_loose_file(
        &self,
        name: &str,
        world_entered: bool,
        bink_hooked: bool,
    ) -> bool {
        is_movie_file(&movie_basename(name))
            && self.should_skip(Some(name), world_entered)
            && (self.mode == SkipMode::FailOpen || (self.allow_loose_fail && !bink_hooked))
    }
}

struct State {
    raw: String,
    config: Config,
}

fn state() -> &'static State {
    static STATE: OnceLock<State> = OnceLock::new();
    STATE.get_or_init(|| {
        let raw = std::env::var("HAYT_SKIP_MOVIES").unwrap_or_default();
        let config = parse_config(&raw);
        if config.mode != SkipMode::Off {
            tracing::info!(
                names = %raw,
                mode = ?config.mode,
                rule = ?config.rule,
                "HAYT_SKIP_MOVIES active"
            );
        }
        State { raw, config }
    })
}

/// The parsed process-wide `HAYT_SKIP_MOVIES` configuration.
pub fn config() -> &'static Config {
    &state().config
}

/// Raw `HAYT_SKIP_MOVIES` environment string as read at startup.
pub fn raw_value() -> &'static str {
    &state().raw
}

/// Whether `HAYT_SKIP_MOVIES` enables logging or skipping.
pub fn wanted() -> bool {
    config().mode != SkipMode::Off
}

/// Whether `HAYT_SKIP_MOVIES` uses fast-finish mode (`fast:` prefix).
pub fn fast_finish() -> bool {
    config().mode == SkipMode::FastFinish
}

/// Checks whether a loose file open of UTF-16 `path` should be skipped as a
/// missing Bink movie. Logs each unique Bink movie name once.
pub fn skipped_loose_file(path: &[u16]) -> bool {
    static SEEN: Mutex<Vec<String>> = Mutex::new(Vec::new());
    let text = String::from_utf16_lossy(path);
    let base = movie_basename(&text);
    if !is_movie_file(&base) {
        return false;
    }
    let skip =
        config().should_skip_loose_file(&base, hayt_gpu::queue::world_entered(), bink_hooked());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if seen.len() < 128 && !seen.contains(&base) {
        tracing::info!(movie = %base, skipped = skip, "a Bink movie opened (HAYT_SKIP_MOVIES)");
        seen.push(base);
    }
    skip
}

#[cfg(windows)]
fn bink_hooked() -> bool {
    bink::is_hooked()
}

#[cfg(not(windows))]
fn bink_hooked() -> bool {
    false
}

/// Returns whether `BinkNextFrame` should return without invoking the original
/// advance after `BinkGoto(..., frames, BINKGOTOQUICK)`. When `BinkGoto` already
/// positioned `FrameNum` on the final frame, calling `BinkNextFrame` immediately
/// wraps `FrameNum` back to 1 and replays the entire movie.
pub(crate) fn should_skip_orig_next_frame(
    frames: u32,
    frame_after: u32,
    goto_present: bool,
) -> bool {
    frames > 1 && goto_present && frame_after >= frames
}

#[cfg(windows)]
mod bink {
    use super::*;
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE,
        PAGE_EXECUTE_WRITECOPY, PAGE_GUARD, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE,
        PAGE_WRITECOPY, VirtualQuery,
    };

    const BINKFILEHANDLE: u32 = 0x0080_0000;
    const BINKFROMMEMORY: u32 = 0x0400_0000;
    const BINKGOTOQUICK: i32 = 1;

    static BINK_HOOKED: AtomicBool = AtomicBool::new(false);
    static FAST_TRACKED_TOTAL: AtomicU64 = AtomicU64::new(0);
    static ORIG_OPEN_WITH_OPTIONS: AtomicUsize = AtomicUsize::new(0);
    static ORIG_OPEN: AtomicUsize = AtomicUsize::new(0);
    static ORIG_CLOSE: AtomicUsize = AtomicUsize::new(0);
    static ORIG_WAIT: AtomicUsize = AtomicUsize::new(0);
    static ORIG_NEXT_FRAME: AtomicUsize = AtomicUsize::new(0);
    static ORIG_GOTO: AtomicUsize = AtomicUsize::new(0);
    static ORIG_SET_VOLUME: AtomicUsize = AtomicUsize::new(0);

    #[derive(Clone, Copy)]
    struct FastHandle {
        handle: usize,
        jumped: bool,
        frames: u32,
        opened_at: std::time::Instant,
    }

    static FAST_HANDLES: Mutex<Vec<FastHandle>> = Mutex::new(Vec::new());
    static SEEN_BINK: Mutex<Vec<(String, u32, bool, bool)>> = Mutex::new(Vec::new());
    static SEEN_FAST: Mutex<Vec<(String, u32, u32, u32)>> = Mutex::new(Vec::new());

    pub(super) fn is_hooked() -> bool {
        BINK_HOOKED.load(Ordering::Acquire)
    }

    /// Original `Bink2Scarlett.dll` entry points captured before IAT patching.
    #[derive(Clone, Copy, Debug, Default)]
    pub struct BinkOriginals {
        pub open_with_options: usize,
        pub open: usize,
        pub close: usize,
        pub wait: usize,
        pub next_frame: usize,
        pub goto: usize,
        pub set_volume: usize,
    }

    /// Stores the original `Bink2Scarlett.dll` function addresses.
    pub fn set_bink_originals(orig: BinkOriginals) {
        ORIG_OPEN_WITH_OPTIONS.store(orig.open_with_options, Ordering::Release);
        ORIG_OPEN.store(orig.open, Ordering::Release);
        ORIG_CLOSE.store(orig.close, Ordering::Release);
        ORIG_WAIT.store(orig.wait, Ordering::Release);
        ORIG_NEXT_FRAME.store(orig.next_frame, Ordering::Release);
        ORIG_GOTO.store(orig.goto, Ordering::Release);
        ORIG_SET_VOLUME.store(orig.set_volume, Ordering::Release);
        BINK_HOOKED.store(
            orig.open_with_options != 0 || orig.open != 0,
            Ordering::Release,
        );
    }

    fn readable_region_end(addr: usize) -> Option<usize> {
        if addr == 0 {
            return None;
        }
        let mut mbi = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: `mbi` is a valid out-parameter for `VirtualQuery`.
        let queried = unsafe {
            VirtualQuery(
                addr as *const c_void,
                &mut mbi,
                std::mem::size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        if queried == 0 {
            return None;
        }
        let base_prot = mbi.Protect & 0xff;
        let readable = mbi.State == MEM_COMMIT
            && (mbi.Protect & (PAGE_GUARD | PAGE_NOACCESS)) == 0
            && matches!(
                base_prot,
                PAGE_READONLY
                    | PAGE_READWRITE
                    | PAGE_WRITECOPY
                    | PAGE_EXECUTE_READ
                    | PAGE_EXECUTE_READWRITE
                    | PAGE_EXECUTE_WRITECOPY
            );
        if !readable {
            return None;
        }
        let region_end = (mbi.BaseAddress as usize).checked_add(mbi.RegionSize)?;
        if addr < region_end {
            Some(region_end)
        } else {
            None
        }
    }

    fn is_readable(ptr: *const c_void, len: usize) -> bool {
        if ptr.is_null() {
            return false;
        }
        let Some(end) = (ptr as usize).checked_add(len) else {
            return false;
        };
        let mut cur = ptr as usize;
        while cur < end {
            let Some(region_end) = readable_region_end(cur) else {
                return false;
            };
            cur = region_end;
        }
        true
    }

    fn read_ascii_cstr(ptr: *const u8, max_len: usize) -> Option<String> {
        let mut addr = ptr as usize;
        if addr < 0x1_0000 {
            return None;
        }
        let mut buf = Vec::new();
        while buf.len() < max_len {
            let region_end = readable_region_end(addr)?;
            let avail = (region_end - addr).min(max_len - buf.len());
            // SAFETY: `[addr, addr + avail)` lies inside a committed readable region.
            let slice = unsafe { std::slice::from_raw_parts(addr as *const u8, avail) };
            for &b in slice {
                if b == 0 {
                    return if buf.is_empty() {
                        None
                    } else {
                        String::from_utf8(buf).ok()
                    };
                }
                if !(0x20..=0x7e).contains(&b) {
                    return None;
                }
                buf.push(b);
            }
            addr = addr.checked_add(avail)?;
        }
        None
    }

    fn probe_bink_name(name: *const c_void, flags: u32) -> (Option<String>, &'static str) {
        if name.is_null() {
            return (None, "<null>");
        }
        if flags & BINKFROMMEMORY != 0 {
            return (None, "<memory>");
        }
        if flags & BINKFILEHANDLE != 0 {
            return (None, "<handle>");
        }
        if let Some(s) = read_ascii_cstr(name.cast(), 255) {
            return (Some(s), "path");
        }
        if is_readable(name, std::mem::size_of::<usize>()) {
            // SAFETY: verified readable for `size_of::<usize>()` bytes.
            let inner = unsafe { name.cast::<usize>().read_unaligned() };
            if inner >= 0x1_0000
                && let Some(s) = read_ascii_cstr(inner as *const u8, 255)
            {
                return (Some(s), "descriptor");
            }
        }
        (None, "<opaque>")
    }

    fn handle_bink_open(
        name: *const c_void,
        flags: u32,
        open_fn: impl FnOnce() -> usize,
    ) -> usize {
        let cfg = config();
        let (opt_name, kind) = probe_bink_name(name, flags);
        let world_entered = hayt_gpu::queue::world_entered();
        let skip = cfg.should_skip(opt_name.as_deref(), world_entered);
        let label = opt_name.as_deref().unwrap_or(kind).to_owned();

        {
            let mut seen = SEEN_BINK.lock().unwrap_or_else(|e| e.into_inner());
            let key = (label.clone(), flags, world_entered, skip);
            if seen.len() < 128 && !seen.contains(&key) {
                tracing::info!(
                    movie = %label,
                    kind,
                    flags = format_args!("{flags:#x}"),
                    world_entered,
                    skipped = skip,
                    mode = ?cfg.mode,
                    "Bink movie open (HAYT_SKIP_MOVIES)"
                );
                seen.push(key);
            }
        }

        if skip && cfg.mode == SkipMode::FailOpen {
            return 0;
        }

        let handle = open_fn();
        if handle != 0 && skip && cfg.mode == SkipMode::FastFinish {
            let total = FAST_TRACKED_TOTAL.fetch_add(1, Ordering::Relaxed) + 1;
            let mut tracked_frames = 0u32;
            if is_readable(handle as *const c_void, 0x18) {
                let ptr = handle as *const u32;
                // SAFETY: verified readable for 0x18 bytes (Bink2 public header:
                // +0x00 width, +0x04 height, +0x08 frames, +0x10 last frame).
                let (width, height, frames) = unsafe {
                    (
                        ptr.read_unaligned(),
                        ptr.add(1).read_unaligned(),
                        ptr.add(2).read_unaligned(),
                    )
                };
                tracked_frames = frames;
                let key = (label.clone(), width, height, frames);
                let mut seen = SEEN_FAST.lock().unwrap_or_else(|e| e.into_inner());
                if seen.len() < 64 && !seen.contains(&key) {
                    seen.push(key);
                    tracing::info!(
                        movie = %label,
                        width,
                        height,
                        frames,
                        tracked_total = total,
                        "Bink fast-finish tracking movie (HAYT_SKIP_MOVIES)"
                    );
                } else {
                    tracing::debug!(
                        movie = %label,
                        handle = format_args!("{handle:#x}"),
                        width,
                        height,
                        frames,
                        tracked_total = total,
                        "Bink fast-finish tracking repeat movie (HAYT_SKIP_MOVIES)"
                    );
                }
            }
            let mut list = FAST_HANDLES.lock().unwrap_or_else(|e| e.into_inner());
            list.retain(|h| h.handle != handle);
            list.push(FastHandle {
                handle,
                jumped: false,
                frames: tracked_frames,
                opened_at: std::time::Instant::now(),
            });
            drop(list);

            let set_vol = ORIG_SET_VOLUME.load(Ordering::Acquire);
            if set_vol != 0 {
                // SAFETY: original `BinkSetVolume(HBINK, U32 trackid, S32 volume)`.
                let func: extern "system" fn(usize, u32, i32) =
                    unsafe { std::mem::transmute(set_vol) };
                func(handle, 0, 0);
            }
        }
        handle
    }

    /// IAT hook for `Bink2Scarlett.dll!BinkOpenWithOptions`.
    pub extern "system" fn bink_open_with_options(
        name: *const c_void,
        opts: *const c_void,
        flags: u32,
    ) -> usize {
        let orig = ORIG_OPEN_WITH_OPTIONS.load(Ordering::Acquire);
        if orig == 0 {
            return 0;
        }
        handle_bink_open(name, flags, || {
            // SAFETY: original `BinkOpenWithOptions(const char *, const BINK_OPTIONS *, U32)`.
            let func: extern "system" fn(*const c_void, *const c_void, u32) -> usize =
                unsafe { std::mem::transmute(orig) };
            func(name, opts, flags)
        })
    }

    /// IAT hook for `Bink2Scarlett.dll!BinkOpen`.
    pub extern "system" fn bink_open(name: *const c_void, flags: u32) -> usize {
        let orig = ORIG_OPEN.load(Ordering::Acquire);
        if orig == 0 {
            return 0;
        }
        handle_bink_open(name, flags, || {
            // SAFETY: original `BinkOpen(const char *, U32)`.
            let func: extern "system" fn(*const c_void, u32) -> usize =
                unsafe { std::mem::transmute(orig) };
            func(name, flags)
        })
    }

    /// IAT hook for `Bink2Scarlett.dll!BinkWait`.
    pub extern "system" fn bink_wait(bink: usize) -> i32 {
        let tracked = FAST_HANDLES
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .any(|h| h.handle == bink);
        if tracked {
            return 0;
        }
        let orig = ORIG_WAIT.load(Ordering::Acquire);
        if orig == 0 {
            return 0;
        }
        // SAFETY: original `BinkWait(HBINK)`.
        let func: extern "system" fn(usize) -> i32 = unsafe { std::mem::transmute(orig) };
        func(bink)
    }

    /// IAT hook for `Bink2Scarlett.dll!BinkNextFrame`.
    pub extern "system" fn bink_next_frame(bink: usize) {
        let should_jump = {
            let mut list = FAST_HANDLES.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(entry) = list.iter_mut().find(|h| h.handle == bink) {
                if !entry.jumped {
                    entry.jumped = true;
                    true
                } else {
                    false
                }
            } else {
                false
            }
        };

        if should_jump && is_readable(bink as *const c_void, 0x18) {
            let ptr = bink as *const u32;
            // SAFETY: verified readable for 0x18 bytes (+0x08 frames, +0x0C frame_num, +0x10 last_frame).
            let (frames, frame_before, last_before) = unsafe {
                (
                    ptr.add(2).read_unaligned(),
                    ptr.add(3).read_unaligned(),
                    ptr.add(4).read_unaligned(),
                )
            };
            let goto = ORIG_GOTO.load(Ordering::Acquire);
            if frames > 1 && last_before < frames && goto != 0 {
                // SAFETY: original `BinkGoto(HBINK, U32 frame, S32 flags)`.
                let func: extern "system" fn(usize, u32, i32) =
                    unsafe { std::mem::transmute(goto) };
                func(bink, frames, BINKGOTOQUICK);
            }
            // SAFETY: verified readable for 0x18 bytes (+0x0C frame_num, +0x10 last_frame).
            let (frame_after, last_after) =
                unsafe { (ptr.add(3).read_unaligned(), ptr.add(4).read_unaligned()) };
            let skip_orig_next = should_skip_orig_next_frame(frames, frame_after, goto != 0);
            static JUMP_LOGS: AtomicU64 = AtomicU64::new(0);
            if JUMP_LOGS.fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::info!(
                    frames,
                    frame_before,
                    last_before,
                    frame_after,
                    last_after,
                    goto_present = goto != 0,
                    skip_orig_next,
                    "Bink fast-finish jump (HAYT_SKIP_MOVIES)"
                );
            } else {
                tracing::debug!(
                    frames,
                    frame_before,
                    last_before,
                    frame_after,
                    last_after,
                    goto_present = goto != 0,
                    skip_orig_next,
                    "Bink fast-finish jump (HAYT_SKIP_MOVIES)"
                );
            }
            if skip_orig_next {
                return;
            }
        }

        let orig = ORIG_NEXT_FRAME.load(Ordering::Acquire);
        if orig != 0 {
            // SAFETY: original `BinkNextFrame(HBINK)`.
            let func: extern "system" fn(usize) = unsafe { std::mem::transmute(orig) };
            func(bink);
        }
    }

    /// IAT hook for `Bink2Scarlett.dll!BinkClose`.
    pub extern "system" fn bink_close(bink: usize) {
        let closed = {
            let mut list = FAST_HANDLES.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(pos) = list.iter().position(|h| h.handle == bink) {
                Some(list.swap_remove(pos))
            } else {
                None
            }
        };
        if let Some(entry) = closed {
            let (frame_num, last_frame) = if is_readable(bink as *const c_void, 0x18) {
                let ptr = bink as *const u32;
                // SAFETY: verified readable for 0x18 bytes (+0x0C frame_num, +0x10 last_frame).
                unsafe { (ptr.add(3).read_unaligned(), ptr.add(4).read_unaligned()) }
            } else {
                (0, 0)
            };
            let elapsed_ms = entry.opened_at.elapsed().as_millis() as u64;
            static CLOSE_LOGS: AtomicU64 = AtomicU64::new(0);
            if CLOSE_LOGS.fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::info!(
                    frames = entry.frames,
                    jumped = entry.jumped,
                    frame_num,
                    last_frame,
                    elapsed_ms,
                    "Bink fast-finish closed (HAYT_SKIP_MOVIES)"
                );
            } else {
                tracing::debug!(
                    frames = entry.frames,
                    jumped = entry.jumped,
                    frame_num,
                    last_frame,
                    elapsed_ms,
                    "Bink fast-finish closed (HAYT_SKIP_MOVIES)"
                );
            }
        }
        let orig = ORIG_CLOSE.load(Ordering::Acquire);
        if orig != 0 {
            // SAFETY: original `BinkClose(HBINK)`.
            let func: extern "system" fn(usize) = unsafe { std::mem::transmute(orig) };
            func(bink);
        }
    }
}

#[cfg(windows)]
pub use bink::{
    BinkOriginals, bink_close, bink_next_frame, bink_open, bink_open_with_options, bink_wait,
    set_bink_originals,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_modes_and_rules() {
        for off in [
            "",
            "   ",
            "0",
            "off",
            "OFF",
            "false",
            "False",
            "fast:",
            "fast:off",
            "fail:",
            "fail:off",
            " , , ",
        ] {
            let cfg = parse_config(off);
            assert_eq!(cfg.mode, SkipMode::Off, "input={off:?}");
            assert!(!cfg.allow_loose_fail, "input={off:?}");
        }
        for log in ["log", "LOG", "list", " List "] {
            let cfg = parse_config(log);
            assert_eq!(cfg.mode, SkipMode::Log, "input={log:?}");
            assert_eq!(cfg.rule, SkipRule::All, "input={log:?}");
            assert!(!cfg.allow_loose_fail, "input={log:?}");
        }
        for all in ["all", "ALL", "1", "on", "true"] {
            assert_eq!(
                parse_config(all),
                Config {
                    mode: SkipMode::FastFinish,
                    rule: SkipRule::All,
                    allow_loose_fail: true,
                },
                "input={all:?}"
            );
        }
        for intro in ["intro", "INTRO", "startup"] {
            assert_eq!(
                parse_config(intro),
                Config {
                    mode: SkipMode::FastFinish,
                    rule: SkipRule::Intro,
                    allow_loose_fail: true,
                },
                "input={intro:?}"
            );
        }
        assert_eq!(
            parse_config("fast:intro"),
            Config {
                mode: SkipMode::FastFinish,
                rule: SkipRule::Intro,
                allow_loose_fail: false,
            }
        );
        assert_eq!(
            parse_config("FAST:all"),
            Config {
                mode: SkipMode::FastFinish,
                rule: SkipRule::All,
                allow_loose_fail: false,
            }
        );
        assert_eq!(
            parse_config("fast:intro*, *LOGO*"),
            Config {
                mode: SkipMode::FastFinish,
                rule: SkipRule::Patterns(vec!["intro*".to_owned(), "*logo*".to_owned()]),
                allow_loose_fail: false,
            }
        );
        assert_eq!(
            parse_config("fail:intro"),
            Config {
                mode: SkipMode::FailOpen,
                rule: SkipRule::Intro,
                allow_loose_fail: true,
            }
        );
        assert_eq!(
            parse_config("FAIL:all"),
            Config {
                mode: SkipMode::FailOpen,
                rule: SkipRule::All,
                allow_loose_fail: true,
            }
        );
    }

    #[test]
    fn should_skip_respects_mode_world_state_and_globs() {
        let intro = parse_config("intro");
        assert!(intro.should_skip(Some("opening.bk2"), false));
        assert!(intro.should_skip(None, false));
        assert!(!intro.should_skip(Some("opening.bk2"), true));
        assert!(!intro.should_skip(None, true));

        let all = parse_config("all");
        assert!(all.should_skip(None, false));
        assert!(all.should_skip(None, true));

        let log = parse_config("log");
        assert!(!log.should_skip(Some("intro.bk2"), false));
        assert!(!log.should_skip(None, false));

        let pat = parse_config("intro*.bk2, logo.bk2");
        assert!(pat.should_skip(Some(r"G:\movies\intro_4k.bk2"), false));
        assert!(pat.should_skip(Some("LOGO.BK2"), true));
        assert!(pat.should_skip(Some("intro_4k"), false));
        assert!(!pat.should_skip(Some("credits.bk2"), false));
        assert!(pat.should_skip(Some("intro2.bk2"), false));
        assert!(!pat.should_skip(None, false));

        let exact = parse_config("intro.bk2");
        assert!(exact.should_skip(Some("intro.bk2"), false));
        assert!(!exact.should_skip(Some("intro2.bk2"), false));

        let extless = parse_config("intro*");
        assert!(extless.should_skip(Some("intro"), false));
        assert!(extless.should_skip(Some("intro_4k.bk2"), false));
        assert!(!extless.should_skip(Some("credits.bk2"), false));
    }

    #[test]
    fn loose_file_skip_checks_extension_and_mode() {
        assert!(is_movie_file("intro.bk2"));
        assert!(is_movie_file("logo.bik"));
        assert!(!is_movie_file("intro.bk2.txt"));
        assert!(!is_movie_file("world.pak"));
        assert!(!is_movie_file("movies.rpf"));

        let all = parse_config("all");
        assert!(all.should_skip_loose_file("intro.bk2", false, false));
        assert!(all.should_skip_loose_file("logo.bik", true, false));
        assert!(!all.should_skip_loose_file("intro.bk2", false, true));
        assert!(!all.should_skip_loose_file("world.pak", false, false));
        assert!(!all.should_skip_loose_file("movies.rpf", false, false));
        assert!(!all.should_skip_loose_file("intro.bk2.txt", false, false));

        let fast = parse_config("fast:all");
        assert!(!fast.should_skip_loose_file("intro.bk2", false, false));
        assert!(!fast.should_skip_loose_file("intro.bk2", false, true));

        let fail = parse_config("fail:all");
        assert!(fail.should_skip_loose_file("intro.bk2", false, false));
        assert!(fail.should_skip_loose_file("intro.bk2", false, true));

        let log = parse_config("log");
        assert!(!log.should_skip_loose_file("intro.bk2", false, false));
        assert!(!log.should_skip_loose_file("intro.bk2", false, true));

        let intro = parse_config("intro");
        assert!(intro.should_skip_loose_file("intro.bk2", false, false));
        assert!(!intro.should_skip_loose_file("intro.bk2", false, true));
        assert!(!intro.should_skip_loose_file("intro.bk2", true, false));
    }

    #[test]
    fn fast_finish_skips_orig_next_frame_only_when_goto_reached_end() {
        assert!(should_skip_orig_next_frame(450, 450, true));
        assert!(should_skip_orig_next_frame(450, 451, true));
        assert!(!should_skip_orig_next_frame(450, 1, true));
        assert!(!should_skip_orig_next_frame(450, 449, true));
        assert!(!should_skip_orig_next_frame(450, 450, false));
        assert!(!should_skip_orig_next_frame(1, 1, true));
    }
}
