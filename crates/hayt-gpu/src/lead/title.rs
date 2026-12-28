//! The places in the title that [`super`] needs: where it reads the clock for a frame, where a frame begins, and its own
//! records of the last frames.
//!
//! Only places in the title are kept here (docs/asset-policy.md); with another build of it the bytes differ and nothing
//! changes.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

/// The load of the counter function the title reads its frame's clock with, twice in a row: `mov rdi, [rip + d]`.
const LOADS: usize = 0x222_66a1;
const LOAD: [u8; 7] = [0x48, 0x8b, 0x3d, 0xa8, 0xce, 0x56, 0x04];
/// The call of the same function for the stamp (`call [rip + d]`).
const CALLS: usize = 0x9e_f117;
const CALL: [u8; 6] = [0xff, 0x15, 0x33, 0x44, 0xda, 0x05];
/// The load of the records' address behind it (`lea rbx, [rip + d]`), and that address.
const NAMES: usize = 0x9e_f12c;
const NAME: [u8; 7] = [0x48, 0x8d, 0x1d, 0x7d, 0xf3, 0xbe, 0x06];
const RECORDS: usize = 0x75d_e4b0;

const KEPT: usize = 16;
const WORDS: usize = 0x90 / 8;
const RENDERS: usize = 5 + 3;
const READY: usize = 5 + 5;

static AT: AtomicUsize = AtomicUsize::new(0);

/// Puts both functions below in the title's way.
///
/// # Safety
/// The title's image is mapped at `base`, whole, and none of its threads runs.
#[cfg(any(windows, target_os = "macos"))]
pub(super) unsafe fn find(base: usize) -> Result<(), &'static str> {
    // SAFETY: inside the image (the caller's).
    let same = |at: usize, bytes: &[u8]| unsafe { std::slice::from_raw_parts((base + at) as *const u8, bytes.len()) == bytes };
    if !same(LOADS, &LOAD) || !same(CALLS, &CALL) || !same(NAMES, &NAME) {
        return Err("not the build it was written for");
    }
    // SAFETY: the caller's; both are the counter function's kind.
    unsafe {
        point(base + LOADS, &LOAD, counter as *const () as usize)?;
        point(base + CALLS, &CALL, begins as *const () as usize)?;
    }
    AT.store(base + RECORDS, Ordering::Release);
    Ok(())
}

#[cfg(any(windows, target_os = "macos"))]
unsafe extern "system" fn begins(out: *mut i64) -> i32 {
    // SAFETY: the title's own out value, as for the counter function.
    unsafe { out.write(now()) };
    super::begins();
    1
}

const GRID: i64 = 240;

fn next_step(last: i64, now: f64, least: i64) -> i64 {
    let passed = now.floor() as i64;
    if passed - last > GRID / 4 {
        return passed;
    }
    let least = least.max(1);
    passed.max((last + least).min(passed + least)).max(last + 1)
}

fn least_steps(interval: std::time::Duration) -> i64 {
    (interval.as_secs_f64() * GRID as f64 + 0.02).floor() as i64
}

#[cfg(any(windows, target_os = "macos"))]
unsafe extern "system" fn counter(out: *mut i64) -> i32 {
    use windows_sys::Win32::System::Performance::QueryPerformanceCounter;
    static GIVEN: std::sync::Mutex<(i64, i64, i64, bool)> = std::sync::Mutex::new((0, 0, 0, false));
    let mut now = 0;
    // SAFETY: an out value.
    unsafe { QueryPerformanceCounter(&mut now) };
    let mut given = GIVEN.lock().unwrap_or_else(|e| e.into_inner());
    if given.3 {
        given.3 = false;
    } else {
        let rate = rate();
        if given.0 == 0 {
            given.0 = now;
        }
        let steps = ((now - given.0) as f64 / rate as f64 + super::hold_ns() as f64 / 1e9) * GRID as f64;
        let least = least_steps(crate::frame::interval());
        given.1 = next_step(given.1, steps, least);
        given.2 = given.0 + (i128::from(given.1) * i128::from(rate) / i128::from(GRID)) as i64;
        given.3 = true;
    }
    // SAFETY: the title's own out value, as for the counter function.
    unsafe { out.write(given.2) };
    1
}

#[cfg(any(windows, target_os = "macos"))]
unsafe fn point(site: usize, bytes: &[u8], to: usize) -> Result<(), &'static str> {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, PAGE_READWRITE, VirtualAlloc, VirtualProtect,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let next = site + bytes.len();
    let site = site as *mut u8;
    let place = (1..0x700usize)
        // SAFETY: a new page, or null.
        .map(|k| unsafe {
            VirtualAlloc((next + k * 0x10_0000 & !0xffff) as *const _, 8, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
        } as usize)
        .find(|&at| at != 0 && i32::try_from(at as i64 - next as i64).is_ok())
        .ok_or("no memory within reach of the title's code")?;
    let away = (place as i64 - next as i64) as i32;
    // SAFETY: our page; then four bytes of the title's code, made writable for it, before any title thread runs.
    unsafe {
        (place as *mut usize).write(to);
        let mut old = 0;
        if VirtualProtect(site as *const _, bytes.len(), PAGE_EXECUTE_READWRITE, &mut old) == 0 {
            return Err("the title's code could not be made writable");
        }
        site.add(bytes.len() - 4).cast::<[u8; 4]>().write_unaligned(away.to_le_bytes());
        VirtualProtect(site as *const _, bytes.len(), old, &mut old);
        FlushInstructionCache(GetCurrentProcess(), std::ptr::null(), 0);
    }
    Ok(())
}

pub(super) fn rate() -> i64 {
    static RATE: std::sync::OnceLock<i64> = std::sync::OnceLock::new();
    *RATE.get_or_init(|| {
        let mut rate = 0i64;
        // SAFETY: an out value.
        #[cfg(any(windows, target_os = "macos"))]
        unsafe {
            windows_sys::Win32::System::Performance::QueryPerformanceFrequency(&mut rate)
        };
        rate.max(1)
    })
}

#[cfg(any(windows, target_os = "macos"))]
pub(super) fn now() -> i64 {
    let mut now = 0;
    // SAFETY: an out value.
    unsafe { windows_sys::Win32::System::Performance::QueryPerformanceCounter(&mut now) };
    now
}

pub(super) fn passed_ns(read: u64) -> i128 {
    let mut now = 0i64;
    // SAFETY: an out value.
    #[cfg(any(windows, target_os = "macos"))]
    unsafe {
        windows_sys::Win32::System::Performance::QueryPerformanceCounter(&mut now)
    };
    #[cfg(not(windows))]
    {
        now = read as i64;
    }
    (i128::from(now) - i128::from(read)) * 1_000_000_000 / i128::from(rate())
}

fn frames() -> impl Iterator<Item = (u64, &'static [AtomicU64; WORDS])> {
    let at = AT.load(Ordering::Acquire);
    let records: &[[AtomicU64; WORDS]] = if at == 0 {
        &[]
    } else {
        // SAFETY: the title's records, in its data (`find`); aligned words, written by its other threads meanwhile.
        unsafe { &*(at as *const [[AtomicU64; WORDS]; KEPT]) }
    };
    records.iter().map(|r| (r[0].load(Ordering::Relaxed), r)).filter(|&(number, _)| number < u64::MAX / 2)
}

pub(super) fn newest() -> Option<u64> {
    frames().map(|(number, _)| number).max()
}

pub(super) fn ready() -> Option<u64> {
    frames().filter(|(_, r)| r[READY].load(Ordering::Relaxed) != 0).map(|(number, _)| number).max()
}

pub(super) fn renders(number: u64) -> Option<u64> {
    let (_, record) = frames().find(|&(n, _)| n == number)?;
    Some(record[RENDERS].load(Ordering::Relaxed)).filter(|&at| at != 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_titles_steps_are_the_screens_and_keep_the_clock() {
        let (mut last, mut now, mut seen) = (0, 0.0, [0; 2]);
        for _ in 0..1000 {
            now += 27.3 * 0.24;
            let next = next_step(last, now, 6);
            seen[usize::try_from(next - last - 6).expect("6 or 7")] += 1;
            assert!((0.0..1.0).contains(&(now - next as f64)), "{next} at {now}");
            last = next;
        }
        assert!(seen[0] > 400 && seen[1] > 500, "{seen:?}");
        assert_eq!(next_step(100, 104.5, 6), 106);
        assert_eq!(next_step(106, 113.9, 6), 113);
        let (mut last, mut now) = (0, 0.0);
        for _ in 0..800 {
            now += 3.0;
            last = next_step(last, now, 6);
            assert!(last as f64 - now <= 6.0, "{last} at {now}");
        }
        assert_eq!([40, 30, 60, 50, 45].map(|fps| least_steps(std::time::Duration::from_micros(1_000_000 / fps))), [6, 8, 4, 4, 5]);
        assert_eq!(next_step(100, 100.2, 0), 101);
        assert_eq!(next_step(100, 700.4, 6), 700);
    }

    #[test]
    fn the_places_are_what_they_are_taken_for() {
        let to = |at: usize, bytes: &[u8]| {
            let away = i32::from_le_bytes(bytes[bytes.len() - 4..].try_into().unwrap());
            at + bytes.len() + away as usize
        };
        assert_eq!(LOAD[..3], [0x48, 0x8b, 0x3d], "mov rdi, [rip + disp32]");
        assert_eq!(CALL[..2], [0xff, 0x15], "call [rip + disp32]");
        assert_eq!(NAME[..3], [0x48, 0x8d, 0x1d], "lea rbx, [rip + disp32]");
        assert_eq!(to(CALLS, &CALL), to(LOADS, &LOAD), "the same import");
        assert_eq!(to(NAMES, &NAME), RECORDS);
        assert_eq!([RENDERS, READY].map(|w| w * 8), [0x40, 0x50]);
    }
}
