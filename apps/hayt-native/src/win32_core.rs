//! Real macOS ARM64 implementations of Windows core (`api-ms-win-core-*`) APIs.
//!
//! Uses `hayt_platform::win32` directly for shared kernel handles (events/fences,
//! virtual memory, QPC, WaitOnAddress), and adds real POSIX-backed implementations
//! for critical sections, SRW locks, mutexes, semaphores, threads, files, directory
//! enumeration, file times, system time, GUIDs, and UTF-8/UTF-16 conversion.
//!
//! Unimplemented APIs (`CoCreateInstance`, `PropVariantClear`, `LoadLibraryEx*`,
//! `RtlVirtualUnwind`, etc.) are intentionally left missing so callers stop with
//! the exact symbol name.

#![allow(non_snake_case, clippy::missing_safety_doc)]

use core::ffi::{c_char, c_void};
use std::cell::Cell;
use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::os::unix::fs::MetadataExt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use hayt_rt::{Binding, Import};

const FILETIME_EPOCH_DIFF_100NS: i64 = 116_444_736_000_000_000;
const INVALID_HANDLE_VALUE: isize = -1;
const INVALID_FILE_ATTRIBUTES: u32 = u32::MAX;
const FILE_ATTRIBUTE_DIRECTORY: u32 = 0x10;
const FILE_ATTRIBUTE_NORMAL: u32 = 0x80;
const WAIT_TIMEOUT: u32 = 0x102;
const WAIT_FAILED: u32 = 0xFFFF_FFFF;
const ERROR_NOT_ENOUGH_MEMORY: u32 = 8;
const ERROR_FILE_NOT_FOUND: u32 = 2;
const ERROR_PATH_NOT_FOUND: u32 = 3;
const ERROR_ACCESS_DENIED: u32 = 5;
const ERROR_INVALID_HANDLE: u32 = 6;
const ERROR_NO_MORE_FILES: u32 = 18;
const ERROR_FILE_EXISTS: u32 = 80;
const ERROR_INVALID_PARAMETER: u32 = 87;
const ERROR_ALREADY_EXISTS: u32 = 183;

// ============================================================================
// LastError (TLS), Debug, Interlocked, Heap, ProcessEnv
// ============================================================================

thread_local! {
    static LAST_ERROR: Cell<u32> = const { Cell::new(0) };
}

fn set_last_error(e: u32) {
    LAST_ERROR.with(|c| c.set(e));
}

extern "C" fn w32_get_last_error() -> u32 {
    LAST_ERROR.with(Cell::get)
}

pub(crate) static UNHANDLED_FILTER: AtomicU64 = AtomicU64::new(0);

extern "C" fn w32_set_unhandled_exception_filter(f: u64) -> u64 {
    UNHANDLED_FILTER.swap(f, Ordering::Relaxed)
}

extern "C" fn w32_unhandled_exception_filter(_info: *const c_void) -> i32 {
    0 // EXCEPTION_CONTINUE_SEARCH
}

extern "C" fn w32_output_debug_string_a(s: *const c_char) {
    if !s.is_null() {
        let text = unsafe { read_cstr(s.cast()) };
        eprint!("{text}");
    }
}

unsafe extern "C" {
    fn free(ptr: *mut c_void);
    fn arc4random_buf(buf: *mut c_void, nbytes: usize);
    fn getpid() -> i32;
    fn pthread_self() -> *mut c_void;
    fn pthread_mach_thread_np(t: *mut c_void) -> u32;
    fn pthread_get_stackaddr_np(t: *mut c_void) -> *mut c_void;
    fn pthread_get_stacksize_np(t: *mut c_void) -> usize;
    fn pthread_mutexattr_init(attr: *mut c_void) -> i32;
    fn pthread_mutexattr_settype(attr: *mut c_void, kind: i32) -> i32;
    fn pthread_mutexattr_destroy(attr: *mut c_void) -> i32;
    fn pthread_mutex_init(m: *mut c_void, attr: *const c_void) -> i32;
    fn pthread_mutex_destroy(m: *mut c_void) -> i32;
    fn pthread_mutex_lock(m: *mut c_void) -> i32;
    fn pthread_mutex_unlock(m: *mut c_void) -> i32;
    fn calloc(nmemb: usize, size: usize) -> *mut c_void;
}

extern "C" fn w32_is_debugger_present() -> i32 {
    0
}

extern "C" fn w32_initialize_slist_head(head: *mut u64) {
    if !head.is_null() {
        unsafe {
            head.write(0);
            head.add(1).write(0);
        }
    }
}

extern "C" fn w32_local_free(ptr: *mut c_void) -> *mut c_void {
    if !ptr.is_null() {
        unsafe { free(ptr) };
    }
    core::ptr::null_mut()
}

static CMDLINE_A: &[u8] = b"program.exe\0";

extern "C" fn w32_get_command_line_a() -> *const c_char {
    CMDLINE_A.as_ptr().cast()
}

extern "C" fn w32_get_current_thread_id() -> u32 {
    unsafe { pthread_mach_thread_np(pthread_self()) }
}

extern "C" fn w32_get_process_id(_h: *mut c_void) -> u32 {
    unsafe { getpid() as u32 }
}

extern "C" fn w32_terminate_process(_h: *mut c_void, code: u32) -> i32 {
    std::process::exit(code as i32);
}

extern "C" fn w32_get_current_thread_stack_limits(low: *mut usize, high: *mut usize) {
    unsafe {
        let t = pthread_self();
        let top = pthread_get_stackaddr_np(t) as usize;
        let sz = pthread_get_stacksize_np(t);
        if !high.is_null() { high.write(top); }
        if !low.is_null() { low.write(top.saturating_sub(sz)); }
    }
}

extern "C" fn w32_is_processor_feature_present(feat: u32) -> i32 {
    // Common x64/ARM64 baseline flags:
    // 2=MMX, 6=SSE, 10=SSE2, 12=CMPXCHG16B, 13=SSE3, 14=CX128, 22=RDRAND, 23=FASTFAIL, 28=SSE4.1/4.2
    i32::from(matches!(feat, 2 | 3 | 6 | 10 | 12 | 13 | 14 | 17 | 23 | 38))
}

extern "C" fn w32_get_startup_info_w(info: *mut u8) {
    if !info.is_null() {
        // STARTUPINFOW is 104 bytes on x64; `cb` is first u32.
        unsafe {
            core::ptr::write_bytes(info, 0, 104);
            (info as *mut u32).write(104);
        }
    }
}

extern "C" fn w32_get_thread_priority(_h: *mut c_void) -> i32 { 0 }
extern "C" fn w32_set_thread_priority(_h: *mut c_void, _prio: i32) -> i32 { 1 }
extern "C" fn w32_set_process_priority_boost(_h: *mut c_void, _disable: i32) -> i32 { 1 }

// ============================================================================
// String helpers (UTF-8 / UTF-16LE)
// ============================================================================

unsafe fn read_cstr(p: *const u8) -> String {
    if p.is_null() { return String::new(); }
    let mut b = Vec::new();
    let mut i = 0usize;
    loop {
        let c = unsafe { *p.add(i) };
        if c == 0 { break; }
        b.push(c);
        i += 1;
    }
    String::from_utf8_lossy(&b).into_owned()
}

unsafe fn read_wcstr(p: *const u16) -> String {
    if p.is_null() { return String::new(); }
    let mut u = Vec::new();
    let mut i = 0usize;
    loop {
        let c = unsafe { *p.add(i) };
        if c == 0 { break; }
        u.push(c);
        i += 1;
    }
    String::from_utf16_lossy(&u)
}

/// The console's fixed drives, as `hayt run` mounts them: the title's folder as `G:`, temporary files as `T:`.
static DRIVES: OnceLock<[(u8, PathBuf); 2]> = OnceLock::new();

pub(crate) fn mount_title_drives(title: PathBuf, temp: PathBuf) {
    let _ = DRIVES.set([(b'G', title), (b'T', temp)]);
}

/// The host path of a title's path: a console drive becomes its folder (`..` does not climb out of it), and
/// backslashes become slashes.
pub(crate) fn norm_path(p: &str) -> PathBuf {
    let path = p.strip_prefix(r"\\?\").unwrap_or(p).replace('\\', "/");
    if let [letter, b':', ..] = path.as_bytes()
        && let Some((_, root)) = DRIVES.get().and_then(|d| d.iter().find(|d| d.0 == letter.to_ascii_uppercase()))
    {
        let mut parts = Vec::new();
        for part in path[2..].split('/') {
            match part {
                "" | "." => {}
                ".." => drop(parts.pop()),
                _ => parts.push(part),
            }
        }
        return parts.iter().fold(root.clone(), |host, part| host.join(part));
    }
    PathBuf::from(path)
}

extern "C" fn w32_multi_byte_to_wide_char(
    _cp: u32,
    _flags: u32,
    src: *const u8,
    src_len: i32,
    dst: *mut u16,
    dst_len: i32,
) -> i32 {
    if src.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let slice = if src_len < 0 {
        let mut n = 0usize;
        while unsafe { *src.add(n) } != 0 { n += 1; }
        unsafe { core::slice::from_raw_parts(src, n + 1) }
    } else {
        unsafe { core::slice::from_raw_parts(src, src_len as usize) }
    };
    let s = String::from_utf8_lossy(slice);
    let units: Vec<u16> = s.encode_utf16().collect();
    if dst.is_null() || dst_len == 0 {
        return units.len() as i32;
    }
    if (dst_len as usize) < units.len() {
        set_last_error(122); // ERROR_INSUFFICIENT_BUFFER
        return 0;
    }
    unsafe { core::ptr::copy_nonoverlapping(units.as_ptr(), dst, units.len()) };
    units.len() as i32
}

extern "C" fn w32_wide_char_to_multi_byte(
    _cp: u32,
    _flags: u32,
    src: *const u16,
    src_len: i32,
    dst: *mut u8,
    dst_len: i32,
    _def_char: *const u8,
    _used_def: *mut i32,
) -> i32 {
    if src.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let slice = if src_len < 0 {
        let mut n = 0usize;
        while unsafe { *src.add(n) } != 0 { n += 1; }
        unsafe { core::slice::from_raw_parts(src, n + 1) }
    } else {
        unsafe { core::slice::from_raw_parts(src, src_len as usize) }
    };
    let s = String::from_utf16_lossy(slice);
    let bytes = s.as_bytes();
    if dst.is_null() || dst_len == 0 {
        return bytes.len() as i32;
    }
    if (dst_len as usize) < bytes.len() {
        set_last_error(122);
        return 0;
    }
    unsafe { core::ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len()) };
    bytes.len() as i32
}

extern "C" fn w32_lstrcmp_w(a: *const u16, b: *const u16) -> i32 {
    let mut i = 0usize;
    loop {
        let ca = unsafe { *a.add(i) };
        let cb = unsafe { *b.add(i) };
        if ca != cb || ca == 0 {
            return i32::from(ca) - i32::from(cb);
        }
        i += 1;
    }
}

// ============================================================================
// Critical sections, SRW locks, Mutexes, Semaphores, Threads
// ============================================================================

const PTHREAD_MUTEX_RECURSIVE: i32 = 2;

struct RawMutex(*mut c_void);
unsafe impl Send for RawMutex {}
unsafe impl Sync for RawMutex {}

fn lock_table() -> &'static Mutex<HashMap<usize, RawMutex>> {
    static T: OnceLock<Mutex<HashMap<usize, RawMutex>>> = OnceLock::new();
    T.get_or_init(|| Mutex::new(HashMap::new()))
}

fn get_or_init_lock(addr: usize, recursive: bool) -> *mut c_void {
    let mut m = lock_table().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(rm) = m.get(&addr) {
        return rm.0;
    }
    let raw = unsafe { calloc(1, 128) };
    let mut attr = [0u64; 8];
    unsafe {
        pthread_mutexattr_init(attr.as_mut_ptr().cast());
        if recursive {
            pthread_mutexattr_settype(attr.as_mut_ptr().cast(), PTHREAD_MUTEX_RECURSIVE);
        }
        pthread_mutex_init(raw, attr.as_ptr().cast());
        pthread_mutexattr_destroy(attr.as_mut_ptr().cast());
    }
    m.insert(addr, RawMutex(raw));
    raw
}

fn destroy_lock(addr: usize) {
    let removed = lock_table().lock().unwrap_or_else(|e| e.into_inner()).remove(&addr);
    if let Some(rm) = removed {
        unsafe {
            pthread_mutex_destroy(rm.0);
            free(rm.0);
        }
    }
}

extern "C" fn w32_init_cs(cs: *mut c_void) {
    if !cs.is_null() { let _ = get_or_init_lock(cs as usize, true); }
}
extern "C" fn w32_init_cs_spin(cs: *mut c_void, _spin: u32) -> i32 {
    if cs.is_null() { return 0; }
    let _ = get_or_init_lock(cs as usize, true);
    1
}
extern "C" fn w32_enter_cs(cs: *mut c_void) {
    if !cs.is_null() { unsafe { pthread_mutex_lock(get_or_init_lock(cs as usize, true)) }; }
}
extern "C" fn w32_leave_cs(cs: *mut c_void) {
    if !cs.is_null() { unsafe { pthread_mutex_unlock(get_or_init_lock(cs as usize, true)) }; }
}
extern "C" fn w32_delete_cs(cs: *mut c_void) {
    if !cs.is_null() { destroy_lock(cs as usize); }
}

extern "C" fn w32_acquire_srw_excl(srw: *mut c_void) {
    if !srw.is_null() { unsafe { pthread_mutex_lock(get_or_init_lock(srw as usize, false)) }; }
}
extern "C" fn w32_release_srw_excl(srw: *mut c_void) {
    if !srw.is_null() { unsafe { pthread_mutex_unlock(get_or_init_lock(srw as usize, false)) }; }
}

// Unified handle table for files, directory enumerators, mutexes, semaphores, threads.
// Uses a distinct high tag bit (0x7000_0000_0000_0000) so handles never collide with
// `hayt_platform::win32` event/fence handles.
const HANDLE_TAG: u64 = 0x7000_0000_0000_0000;
static NEXT_HANDLE: AtomicU64 = AtomicU64::new(1);

enum CoreHandle {
    File(Mutex<File>),
    Find { entries: Mutex<Vec<PathBuf>>, idx: Mutex<usize> },
    WinMutex(Arc<(Mutex<(u32, u32)>, Condvar)>), // (owner_tid, depth)
    Semaphore(Arc<(Mutex<i32>, Condvar)>),
    Thread(Arc<ThreadState>),
}

/// A thread this host started: its id, whether it may run yet and whether it has ended.
struct ThreadState {
    tid: u32,
    /// (suspended, ended)
    run: Mutex<(bool, bool)>,
    changed: Condvar,
}

fn core_handles() -> &'static Mutex<HashMap<u64, Arc<CoreHandle>>> {
    static H: OnceLock<Mutex<HashMap<u64, Arc<CoreHandle>>>> = OnceLock::new();
    H.get_or_init(|| Mutex::new(HashMap::new()))
}

fn insert_handle(h: CoreHandle) -> *mut c_void {
    let id = HANDLE_TAG | NEXT_HANDLE.fetch_add(1, Ordering::Relaxed);
    core_handles().lock().unwrap_or_else(|e| e.into_inner()).insert(id, Arc::new(h));
    id as *mut c_void
}

fn get_handle(raw: *mut c_void) -> Option<Arc<CoreHandle>> {
    let id = raw as u64;
    if id & HANDLE_TAG != HANDLE_TAG {
        return None;
    }
    core_handles().lock().unwrap_or_else(|e| e.into_inner()).get(&id).cloned()
}

extern "C" fn w32_close_handle(h: *mut c_void) -> i32 {
    let id = h as u64;
    if id & HANDLE_TAG == HANDLE_TAG {
        let removed = core_handles().lock().unwrap_or_else(|e| e.into_inner()).remove(&id);
        return i32::from(removed.is_some());
    }
    unsafe { hayt_platform::win32::CloseHandle(h) }
}

extern "C" fn w32_create_event_a(
    sa: *const c_void,
    manual: i32,
    initial: i32,
    _name: *const c_char,
) -> *mut c_void {
    unsafe { hayt_platform::win32::CreateEventW(sa.cast(), manual, initial, core::ptr::null()) }
}

extern "C" fn w32_create_mutex_a(_sa: *const c_void, initial_owner: i32, _name: *const c_char) -> *mut c_void {
    let state = if initial_owner != 0 { (w32_get_current_thread_id(), 1) } else { (0, 0) };
    insert_handle(CoreHandle::WinMutex(Arc::new((Mutex::new(state), Condvar::new()))))
}

extern "C" fn w32_release_mutex(h: *mut c_void) -> i32 {
    let entry = get_handle(h);
    let Some(CoreHandle::WinMutex(arc)) = entry.as_deref() else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let (lock, cv) = &**arc;
    let mut g = lock.lock().unwrap_or_else(|e| e.into_inner());
    let me = w32_get_current_thread_id();
    if g.0 != me || g.1 == 0 {
        set_last_error(288); // ERROR_NOT_OWNER
        return 0;
    }
    g.1 -= 1;
    if g.1 == 0 {
        g.0 = 0;
        cv.notify_one();
    }
    1
}

pub(crate) extern "C" fn w32_create_semaphore_w(_sa: *const c_void, initial: i32, _max: i32, _name: *const u16) -> *mut c_void {
    insert_handle(CoreHandle::Semaphore(Arc::new((Mutex::new(initial.max(0)), Condvar::new()))))
}

extern "C" fn w32_create_semaphore_ex_w(
    sa: *const c_void,
    initial: i32,
    max: i32,
    name: *const u16,
    _flags: u32,
    _access: u32,
) -> *mut c_void {
    w32_create_semaphore_w(sa, initial, max, name)
}

extern "C" fn w32_release_semaphore(h: *mut c_void, count: i32, prev: *mut i32) -> i32 {
    let entry = get_handle(h);
    let Some(CoreHandle::Semaphore(arc)) = entry.as_deref() else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let (lock, cv) = &**arc;
    let mut g = lock.lock().unwrap_or_else(|e| e.into_inner());
    if !prev.is_null() { unsafe { prev.write(*g) }; }
    *g += count;
    cv.notify_all();
    1
}

/// Waits on `cv` while `blocked`; `None` once `timeout` passes.
fn wait_while<'a, T>(
    mut guard: MutexGuard<'a, T>,
    cv: &Condvar,
    timeout: Option<Duration>,
    blocked: impl Fn(&T) -> bool,
) -> Option<MutexGuard<'a, T>> {
    let deadline = timeout.map(|d| Instant::now() + d);
    while blocked(&guard) {
        guard = match deadline {
            None => cv.wait(guard).unwrap_or_else(|e| e.into_inner()),
            Some(deadline) => {
                let left = deadline.checked_duration_since(Instant::now()).filter(|l| !l.is_zero())?;
                cv.wait_timeout(guard, left).unwrap_or_else(|e| e.into_inner()).0
            }
        };
    }
    Some(guard)
}

fn locked<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

extern "C" fn w32_wait_for_single_object_ex(h: *mut c_void, ms: u32, _alertable: i32) -> u32 {
    if let Some(entry) = get_handle(h) {
        let timeout = (ms != u32::MAX).then(|| Duration::from_millis(u64::from(ms)));
        match &*entry {
            CoreHandle::WinMutex(arc) => {
                let (lock, cv) = &**arc;
                let me = w32_get_current_thread_id();
                let Some(mut g) = wait_while(locked(lock), cv, timeout, |g| g.0 != 0 && g.0 != me) else {
                    return WAIT_TIMEOUT;
                };
                g.0 = me;
                g.1 += 1;
                return 0;
            }
            CoreHandle::Semaphore(arc) => {
                let (lock, cv) = &**arc;
                let Some(mut g) = wait_while(locked(lock), cv, timeout, |count| *count <= 0) else {
                    return WAIT_TIMEOUT;
                };
                *g -= 1;
                return 0;
            }
            CoreHandle::Thread(t) => {
                return match wait_while(locked(&t.run), &t.changed, timeout, |run| !run.1) {
                    Some(_) => 0,
                    None => WAIT_TIMEOUT,
                };
            }
            _ => return WAIT_FAILED,
        }
    }
    unsafe { hayt_platform::win32::WaitForSingleObject(h, ms) }
}

extern "C" fn w32_wait_for_single_object(h: *mut c_void, ms: u32) -> u32 {
    w32_wait_for_single_object_ex(h, ms, 0)
}

/// Takes every object of `handles` if all are signalled, and none otherwise: `Ok(false)` when not all are,
/// `Err` for a handle that cannot be waited on.
///
/// The host's own objects are all locked (in handle order, so two such waits cannot block each other) while they
/// are looked at and taken. Events live in `hayt-platform`, which can only take one at a time, so those already
/// taken are set again when a later object is not ready.
fn try_take_all(handles: &[*mut c_void]) -> Result<bool, ()> {
    let mut order: Vec<*mut c_void> = handles.to_vec();
    order.sort_unstable();
    order.dedup();
    let entries: Vec<(*mut c_void, Option<Arc<CoreHandle>>)> = order.iter().map(|&h| (h, get_handle(h))).collect();

    let me = w32_get_current_thread_id();
    let mut mutexes = Vec::new();
    let mut semaphores = Vec::new();
    for (_, entry) in &entries {
        match entry.as_deref() {
            Some(CoreHandle::WinMutex(arc)) => {
                let g = locked(&arc.0);
                if g.0 != 0 && g.0 != me {
                    return Ok(false);
                }
                mutexes.push(g);
            }
            Some(CoreHandle::Semaphore(arc)) => {
                let g = locked(&arc.0);
                if *g <= 0 {
                    return Ok(false);
                }
                semaphores.push(g);
            }
            Some(CoreHandle::Thread(t)) => {
                if !locked(&t.run).1 {
                    return Ok(false);
                }
            }
            Some(_) => return Err(()),
            None => {}
        }
    }
    let mut taken = Vec::new();
    for &(h, _) in entries.iter().filter(|(_, entry)| entry.is_none()) {
        let got = unsafe { hayt_platform::win32::WaitForSingleObject(h, 0) };
        if got != 0 {
            for &h in &taken {
                unsafe { hayt_platform::win32::SetEvent(h) };
            }
            return if got == WAIT_TIMEOUT { Ok(false) } else { Err(()) };
        }
        taken.push(h);
    }
    for g in &mut mutexes {
        g.0 = me;
        g.1 += 1;
    }
    for g in &mut semaphores {
        **g -= 1;
    }
    Ok(true)
}

extern "C" fn w32_wait_for_multiple_objects(
    count: u32,
    handles: *const *mut c_void,
    wait_all: i32,
    ms: u32,
) -> u32 {
    if count == 0 || handles.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return WAIT_FAILED;
    }
    let slice = unsafe { core::slice::from_raw_parts(handles, count as usize) };
    let deadline = (ms != u32::MAX).then(|| Instant::now() + Duration::from_millis(u64::from(ms)));
    loop {
        if wait_all != 0 {
            match try_take_all(slice) {
                Ok(true) => return 0,
                Ok(false) => {}
                Err(()) => {
                    set_last_error(ERROR_INVALID_HANDLE);
                    return WAIT_FAILED;
                }
            }
        } else {
            for (i, &h) in slice.iter().enumerate() {
                if w32_wait_for_single_object_ex(h, 0, 0) == 0 {
                    return i as u32;
                }
            }
        }
        if deadline.is_some_and(|dl| Instant::now() >= dl) {
            return WAIT_TIMEOUT;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

extern "C" fn w32_set_file_time(
    h: *mut c_void,
    _c: *const WinFileTime,
    a: *const WinFileTime,
    w: *const WinFileTime,
) -> i32 {
    use std::os::unix::io::AsRawFd;
    #[repr(C)]
    struct Timespec { tv_sec: i64, tv_nsec: i64 }
    const UTIME_OMIT: i64 = -2;
    unsafe extern "C" {
        fn futimens(fd: i32, times: *const Timespec) -> i32;
    }
    let entry = get_handle(h);
    let Some(CoreHandle::File(fm)) = entry.as_deref() else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let to_ts = |p: *const WinFileTime| -> Timespec {
        if p.is_null() {
            return Timespec { tv_sec: 0, tv_nsec: UTIME_OMIT };
        }
        let raw = unsafe { *p };
        let t100 = ((raw.high as u64) << 32 | raw.low as u64) as i64 - FILETIME_EPOCH_DIFF_100NS;
        let secs = t100.div_euclid(10_000_000);
        let nsec = t100.rem_euclid(10_000_000) * 100;
        Timespec { tv_sec: secs, tv_nsec: nsec }
    };
    let times = [to_ts(a), to_ts(w)];
    let f = fm.lock().unwrap_or_else(|e| e.into_inner());
    i32::from(unsafe { futimens(f.as_raw_fd(), times.as_ptr()) } == 0)
}

const CREATE_SUSPENDED: u32 = 0x4;

/// Starts a guest thread at `start(param)`; its handle and its id, the one `GetCurrentThreadId` returns on it.
pub(crate) fn create_thread(start: u64, param: u64, flags: u32, out_tid: *mut u32) -> *mut c_void {
    if start == 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return core::ptr::null_mut();
    }
    let (to_parent, from_child) = std::sync::mpsc::channel::<Arc<ThreadState>>();
    let suspended = flags & CREATE_SUSPENDED != 0;
    let spawned = std::thread::Builder::new().spawn(move || {
        let state = Arc::new(ThreadState {
            tid: w32_get_current_thread_id(),
            run: Mutex::new((suspended, false)),
            changed: Condvar::new(),
        });
        // The parent waits for this, so the send cannot fail while it matters.
        let _ = to_parent.send(Arc::clone(&state));
        drop(wait_while(locked(&state.run), &state.changed, None, |run| run.0));
        let _ = hayt_rt::call_guest(start, &[param], 0);
        locked(&state.run).1 = true;
        state.changed.notify_all();
    });
    let Some(state) = spawned.ok().and_then(|_| from_child.recv().ok()) else {
        set_last_error(ERROR_NOT_ENOUGH_MEMORY);
        return core::ptr::null_mut();
    };
    if !out_tid.is_null() {
        unsafe { out_tid.write(state.tid) };
    }
    insert_handle(CoreHandle::Thread(state))
}

/// `ResumeThread` of a thread created suspended: its suspend count before. `None` for any other handle.
pub(crate) fn resume_created(h: *mut c_void) -> Option<u32> {
    let entry = get_handle(h);
    let Some(CoreHandle::Thread(t)) = entry.as_deref() else { return None };
    let mut run = locked(&t.run);
    let before = u32::from(run.0);
    run.0 = false;
    t.changed.notify_all();
    Some(before)
}

extern "C" fn w32_create_thread(
    _sa: *const c_void,
    _stack_size: usize,
    start: u64,
    param: u64,
    flags: u32,
    out_tid: *mut u32,
) -> *mut c_void {
    create_thread(start, param, flags, out_tid)
}

extern "C" fn w32_get_thread_id(h: *mut c_void) -> u32 {
    // The `GetCurrentThread` pseudo-handle.
    if h as isize == -2 {
        return w32_get_current_thread_id();
    }
    match get_handle(h).as_deref() {
        Some(CoreHandle::Thread(t)) => t.tid,
        _ => {
            set_last_error(ERROR_INVALID_HANDLE);
            0
        }
    }
}

// ============================================================================
// System time, TickCount64, FileTime, GUID / COM basics
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct WinFileTime {
    low: u32,
    high: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct WinSystemTime {
    year: u16,
    month: u16,
    day_of_week: u16,
    day: u16,
    hour: u16,
    minute: u16,
    second: u16,
    milliseconds: u16,
}

fn unix_to_filetime(secs: i64, nanos: u32) -> WinFileTime {
    let ft = secs
        .saturating_mul(10_000_000)
        .saturating_add(i64::from(nanos / 100))
        .saturating_add(FILETIME_EPOCH_DIFF_100NS) as u64;
    WinFileTime { low: ft as u32, high: (ft >> 32) as u32 }
}

fn filetime_to_unix(ft: WinFileTime) -> i64 {
    let raw = ((ft.high as u64) << 32 | ft.low as u64) as i64;
    raw.saturating_sub(FILETIME_EPOCH_DIFF_100NS) / 10_000_000
}

fn start_instant() -> Instant {
    static START: OnceLock<Instant> = OnceLock::new();
    *START.get_or_init(Instant::now)
}

extern "C" fn w32_get_tick_count64() -> u64 {
    start_instant().elapsed().as_millis() as u64
}

extern "C" fn w32_get_system_time_as_file_time(out: *mut WinFileTime) {
    if out.is_null() { return; }
    let d = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
    unsafe { out.write(unix_to_filetime(d.as_secs() as i64, d.subsec_nanos())) };
}

extern "C" fn w32_file_time_to_system_time(ft: *const WinFileTime, st: *mut WinSystemTime) -> i32 {
    if ft.is_null() || st.is_null() { return 0; }
    #[repr(C)]
    #[derive(Default)]
    struct PosixTm {
        tm_sec: i32, tm_min: i32, tm_hour: i32, tm_mday: i32,
        tm_mon: i32, tm_year: i32, tm_wday: i32, tm_yday: i32,
        tm_isdst: i32, tm_gmtoff: i64, tm_zone: *const c_char,
    }
    unsafe extern "C" {
        fn gmtime_r(timep: *const i64, res: *mut PosixTm) -> *mut PosixTm;
    }
    let raw = unsafe { *ft };
    let t = filetime_to_unix(raw);
    let ms = ((((raw.high as u64) << 32 | raw.low as u64) / 10_000) % 1000) as u16;
    let mut tm = PosixTm::default();
    if unsafe { gmtime_r(&t, &mut tm) }.is_null() { return 0; }
    unsafe {
        st.write(WinSystemTime {
            year: (tm.tm_year + 1900) as u16,
            month: (tm.tm_mon + 1) as u16,
            day_of_week: tm.tm_wday as u16,
            day: tm.tm_mday as u16,
            hour: tm.tm_hour as u16,
            minute: tm.tm_min as u16,
            second: tm.tm_sec as u16,
            milliseconds: ms,
        });
    }
    1
}

extern "C" fn w32_system_time_to_file_time(st: *const WinSystemTime, ft: *mut WinFileTime) -> i32 {
    if st.is_null() || ft.is_null() { return 0; }
    #[repr(C)]
    struct PosixTm {
        tm_sec: i32, tm_min: i32, tm_hour: i32, tm_mday: i32,
        tm_mon: i32, tm_year: i32, tm_wday: i32, tm_yday: i32,
        tm_isdst: i32, tm_gmtoff: i64, tm_zone: *const c_char,
    }
    unsafe extern "C" {
        fn timegm(tm: *mut PosixTm) -> i64;
    }
    let s = unsafe { *st };
    let mut tm = PosixTm {
        tm_sec: i32::from(s.second),
        tm_min: i32::from(s.minute),
        tm_hour: i32::from(s.hour),
        tm_mday: i32::from(s.day),
        tm_mon: i32::from(s.month).saturating_sub(1),
        tm_year: i32::from(s.year).saturating_sub(1900),
        tm_wday: 0, tm_yday: 0, tm_isdst: 0, tm_gmtoff: 0, tm_zone: core::ptr::null(),
    };
    let t = unsafe { timegm(&mut tm) };
    if t == -1 { return 0; }
    unsafe { ft.write(unix_to_filetime(t, u32::from(s.milliseconds) * 1_000_000)) };
    1
}

extern "C" fn w32_get_system_time(st: *mut WinSystemTime) {
    let mut ft = WinFileTime::default();
    w32_get_system_time_as_file_time(&mut ft);
    let _ = w32_file_time_to_system_time(&ft, st);
}

extern "C" fn w32_get_local_time(st: *mut WinSystemTime) {
    w32_get_system_time(st);
}

extern "C" fn w32_file_time_to_local_file_time(ft: *const WinFileTime, out: *mut WinFileTime) -> i32 {
    if ft.is_null() || out.is_null() { return 0; }
    unsafe { out.write(*ft) };
    1
}

extern "C" fn w32_local_file_time_to_file_time(ft: *const WinFileTime, out: *mut WinFileTime) -> i32 {
    if ft.is_null() || out.is_null() { return 0; }
    unsafe { out.write(*ft) };
    1
}

extern "C" fn w32_co_initialize_ex(_reserved: *mut c_void, _coinit: u32) -> i32 { 0 }
extern "C" fn w32_co_uninitialize() {}
extern "C" fn w32_co_task_mem_free(p: *mut c_void) {
    if !p.is_null() { unsafe { free(p) }; }
}

extern "C" fn w32_co_create_guid(guid: *mut u8) -> i32 {
    if guid.is_null() { return -2147024809; /* E_INVALIDARG */ }
    let mut b = [0u8; 16];
    unsafe { arc4random_buf(b.as_mut_ptr().cast(), 16) };
    b[7] = (b[7] & 0x0f) | 0x40; // version 4
    b[8] = (b[8] & 0x3f) | 0x80; // variant 1
    unsafe { core::ptr::copy_nonoverlapping(b.as_ptr(), guid, 16) };
    0
}

extern "C" fn w32_string_from_guid2(guid: *const u8, buf: *mut u16, cch_max: i32) -> i32 {
    if guid.is_null() || buf.is_null() || cch_max < 39 { return 0; }
    let b = unsafe { core::slice::from_raw_parts(guid, 16) };
    let d1 = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    let d2 = u16::from_le_bytes([b[4], b[5]]);
    let d3 = u16::from_le_bytes([b[6], b[7]]);
    let s = format!(
        "{{{d1:08X}-{d2:04X}-{d3:04X}-{:02X}{:02X}-{:02X}{:02X}{:02X}{:02X}{:02X}{:02X}}}\0",
        b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]
    );
    let u: Vec<u16> = s.encode_utf16().collect();
    unsafe { core::ptr::copy_nonoverlapping(u.as_ptr(), buf, u.len()) };
    u.len() as i32
}

// ============================================================================
// File I/O & directory enumeration
// ============================================================================

fn map_io_err(e: &std::io::Error) -> u32 {
    match e.kind() {
        std::io::ErrorKind::NotFound => ERROR_FILE_NOT_FOUND,
        std::io::ErrorKind::PermissionDenied => ERROR_ACCESS_DENIED,
        std::io::ErrorKind::AlreadyExists => ERROR_ALREADY_EXISTS,
        _ => 1,
    }
}

extern "C" fn w32_create_file_w(
    name: *const u16,
    access: u32,
    _share: u32,
    _sa: *const c_void,
    disposition: u32,
    _flags: u32,
    _template: *mut c_void,
) -> *mut c_void {
    if name.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return INVALID_HANDLE_VALUE as *mut c_void;
    }
    let path = norm_path(&unsafe { read_wcstr(name) });
    let mut oo = OpenOptions::new();
    let want_read = (access & 0x8000_0000) != 0 || (access & 0x1000_0000) != 0;
    let want_write = (access & 0x4000_0000) != 0 || (access & 0x1000_0000) != 0;
    oo.read(want_read || !want_write).write(want_write);
    match disposition {
        1 => { oo.create_new(true).write(true); } // CREATE_NEW
        2 => { oo.create(true).truncate(true).write(true); } // CREATE_ALWAYS
        3 => {} // OPEN_EXISTING
        4 => { oo.create(true).write(true); } // OPEN_ALWAYS
        5 => { oo.truncate(true).write(true); } // TRUNCATE_EXISTING
        _ => {}
    }
    match oo.open(&path) {
        Ok(f) => {
            set_last_error(0);
            insert_handle(CoreHandle::File(Mutex::new(f)))
        }
        Err(e) => {
            set_last_error(map_io_err(&e));
            INVALID_HANDLE_VALUE as *mut c_void
        }
    }
}

extern "C" fn w32_read_file(
    h: *mut c_void,
    buf: *mut u8,
    to_read: u32,
    read_out: *mut u32,
    _ovl: *mut c_void,
) -> i32 {
    let entry = get_handle(h);
    let Some(CoreHandle::File(fm)) = entry.as_deref() else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let slice = unsafe { core::slice::from_raw_parts_mut(buf, to_read as usize) };
    match fm.lock().unwrap_or_else(|e| e.into_inner()).read(slice) {
        Ok(n) => {
            if !read_out.is_null() { unsafe { read_out.write(n as u32) }; }
            1
        }
        Err(e) => { set_last_error(map_io_err(&e)); 0 }
    }
}

extern "C" fn w32_write_file(
    h: *mut c_void,
    buf: *const u8,
    to_write: u32,
    written_out: *mut u32,
    _ovl: *mut c_void,
) -> i32 {
    let entry = get_handle(h);
    let Some(CoreHandle::File(fm)) = entry.as_deref() else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let slice = unsafe { core::slice::from_raw_parts(buf, to_write as usize) };
    match fm.lock().unwrap_or_else(|e| e.into_inner()).write(slice) {
        Ok(n) => {
            if !written_out.is_null() { unsafe { written_out.write(n as u32) }; }
            1
        }
        Err(e) => { set_last_error(map_io_err(&e)); 0 }
    }
}

extern "C" fn w32_set_file_pointer_ex(h: *mut c_void, dist: i64, new_pos: *mut i64, method: u32) -> i32 {
    let entry = get_handle(h);
    let Some(CoreHandle::File(fm)) = entry.as_deref() else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let sf = match method {
        0 => SeekFrom::Start(dist as u64),
        1 => SeekFrom::Current(dist),
        2 => SeekFrom::End(dist),
        _ => { set_last_error(ERROR_INVALID_PARAMETER); return 0; }
    };
    match fm.lock().unwrap_or_else(|e| e.into_inner()).seek(sf) {
        Ok(pos) => {
            if !new_pos.is_null() { unsafe { new_pos.write(pos as i64) }; }
            1
        }
        Err(e) => { set_last_error(map_io_err(&e)); 0 }
    }
}

extern "C" fn w32_get_file_size_ex(h: *mut c_void, out: *mut i64) -> i32 {
    let entry = get_handle(h);
    let Some(CoreHandle::File(fm)) = entry.as_deref() else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    match fm.lock().unwrap_or_else(|e| e.into_inner()).metadata() {
        Ok(m) => {
            if !out.is_null() { unsafe { out.write(m.len() as i64) }; }
            1
        }
        Err(e) => { set_last_error(map_io_err(&e)); 0 }
    }
}

extern "C" fn w32_set_end_of_file(h: *mut c_void) -> i32 {
    let entry = get_handle(h);
    let Some(CoreHandle::File(fm)) = entry.as_deref() else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let mut f = fm.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(pos) = f.stream_position() else { return 0 };
    i32::from(f.set_len(pos).is_ok())
}

extern "C" fn w32_flush_file_buffers(h: *mut c_void) -> i32 {
    let entry = get_handle(h);
    let Some(CoreHandle::File(fm)) = entry.as_deref() else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    i32::from(fm.lock().unwrap_or_else(|e| e.into_inner()).flush().is_ok())
}

extern "C" fn w32_delete_file_w(name: *const u16) -> i32 {
    if name.is_null() { return 0; }
    match std::fs::remove_file(norm_path(&unsafe { read_wcstr(name) })) {
        Ok(()) => 1,
        Err(e) => { set_last_error(map_io_err(&e)); 0 }
    }
}

extern "C" fn w32_create_directory_w(name: *const u16, _sa: *const c_void) -> i32 {
    if name.is_null() { return 0; }
    match std::fs::create_dir(norm_path(&unsafe { read_wcstr(name) })) {
        Ok(()) => 1,
        Err(e) => { set_last_error(map_io_err(&e)); 0 }
    }
}

extern "C" fn w32_remove_directory_w(name: *const u16) -> i32 {
    if name.is_null() { return 0; }
    match std::fs::remove_dir(norm_path(&unsafe { read_wcstr(name) })) {
        Ok(()) => 1,
        Err(e) => { set_last_error(map_io_err(&e)); 0 }
    }
}

extern "C" fn w32_move_file_ex_w(from: *const u16, to: *const u16, flags: u32) -> i32 {
    if from.is_null() || to.is_null() { return 0; }
    let src = norm_path(&unsafe { read_wcstr(from) });
    let dst = norm_path(&unsafe { read_wcstr(to) });
    if (flags & 1) == 0 && dst.exists() {
        set_last_error(ERROR_FILE_EXISTS);
        return 0;
    }
    match std::fs::rename(src, dst) {
        Ok(()) => 1,
        Err(e) => { set_last_error(map_io_err(&e)); 0 }
    }
}

extern "C" fn w32_get_file_attributes_w(name: *const u16) -> u32 {
    if name.is_null() { return INVALID_FILE_ATTRIBUTES; }
    match std::fs::metadata(norm_path(&unsafe { read_wcstr(name) })) {
        Ok(m) => if m.is_dir() { FILE_ATTRIBUTE_DIRECTORY } else { FILE_ATTRIBUTE_NORMAL },
        Err(e) => { set_last_error(map_io_err(&e)); INVALID_FILE_ATTRIBUTES }
    }
}

extern "C" fn w32_get_file_attributes_a(name: *const u8) -> u32 {
    if name.is_null() { return INVALID_FILE_ATTRIBUTES; }
    match std::fs::metadata(norm_path(&unsafe { read_cstr(name) })) {
        Ok(m) => if m.is_dir() { FILE_ATTRIBUTE_DIRECTORY } else { FILE_ATTRIBUTE_NORMAL },
        Err(e) => { set_last_error(map_io_err(&e)); INVALID_FILE_ATTRIBUTES }
    }
}

#[repr(C)]
struct Win32FileAttributeData {
    attrs: u32,
    creation: WinFileTime,
    last_access: WinFileTime,
    last_write: WinFileTime,
    size_high: u32,
    size_low: u32,
}

extern "C" fn w32_get_file_attributes_ex_w(
    name: *const u16,
    _info_level: i32,
    out: *mut Win32FileAttributeData,
) -> i32 {
    if name.is_null() || out.is_null() { return 0; }
    match std::fs::metadata(norm_path(&unsafe { read_wcstr(name) })) {
        Ok(m) => {
            let sz = m.len();
            unsafe {
                out.write(Win32FileAttributeData {
                    attrs: if m.is_dir() { FILE_ATTRIBUTE_DIRECTORY } else { FILE_ATTRIBUTE_NORMAL },
                    creation: unix_to_filetime(m.ctime(), m.ctime_nsec() as u32),
                    last_access: unix_to_filetime(m.atime(), m.atime_nsec() as u32),
                    last_write: unix_to_filetime(m.mtime(), m.mtime_nsec() as u32),
                    size_high: (sz >> 32) as u32,
                    size_low: sz as u32,
                });
            }
            1
        }
        Err(e) => { set_last_error(map_io_err(&e)); 0 }
    }
}

extern "C" fn w32_get_file_time(
    h: *mut c_void,
    c: *mut WinFileTime,
    a: *mut WinFileTime,
    w: *mut WinFileTime,
) -> i32 {
    let entry = get_handle(h);
    let Some(CoreHandle::File(fm)) = entry.as_deref() else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let Ok(m) = fm.lock().unwrap_or_else(|e| e.into_inner()).metadata() else { return 0 };
    if !c.is_null() { unsafe { c.write(unix_to_filetime(m.ctime(), m.ctime_nsec() as u32)) }; }
    if !a.is_null() { unsafe { a.write(unix_to_filetime(m.atime(), m.atime_nsec() as u32)) }; }
    if !w.is_null() { unsafe { w.write(unix_to_filetime(m.mtime(), m.mtime_nsec() as u32)) }; }
    1
}

#[repr(C)]
struct Win32FindDataW {
    attrs: u32,
    creation: WinFileTime,
    last_access: WinFileTime,
    last_write: WinFileTime,
    size_high: u32,
    size_low: u32,
    reserved0: u32,
    reserved1: u32,
    file_name: [u16; 260],
    alt_name: [u16; 14],
}

fn fill_find_data(path: &PathBuf, out: *mut Win32FindDataW) {
    let meta = std::fs::metadata(path).ok();
    let mut fd = Win32FindDataW {
        attrs: meta.as_ref().map(|m| if m.is_dir() { FILE_ATTRIBUTE_DIRECTORY } else { FILE_ATTRIBUTE_NORMAL }).unwrap_or(FILE_ATTRIBUTE_NORMAL),
        creation: meta.as_ref().map(|m| unix_to_filetime(m.ctime(), m.ctime_nsec() as u32)).unwrap_or_default(),
        last_access: meta.as_ref().map(|m| unix_to_filetime(m.atime(), m.atime_nsec() as u32)).unwrap_or_default(),
        last_write: meta.as_ref().map(|m| unix_to_filetime(m.mtime(), m.mtime_nsec() as u32)).unwrap_or_default(),
        size_high: meta.as_ref().map(|m| (m.len() >> 32) as u32).unwrap_or(0),
        size_low: meta.as_ref().map(|m| m.len() as u32).unwrap_or(0),
        reserved0: 0,
        reserved1: 0,
        file_name: [0u16; 260],
        alt_name: [0u16; 14],
    };
    if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
        let units: Vec<u16> = name.encode_utf16().take(259).collect();
        fd.file_name[..units.len()].copy_from_slice(&units);
    }
    unsafe { out.write(fd) };
}

extern "C" fn w32_find_first_file_w(pattern: *const u16, out: *mut Win32FindDataW) -> *mut c_void {
    if pattern.is_null() || out.is_null() {
        return INVALID_HANDLE_VALUE as *mut c_void;
    }
    let pat = unsafe { read_wcstr(pattern) }.replace('\\', "/");
    let (dir, wildcard) = match pat.rfind('/') {
        Some(idx) => (&pat[..idx], &pat[idx + 1..]),
        None => (".", pat.as_str()),
    };
    let mut entries = Vec::new();
    if let Ok(rd) = std::fs::read_dir(if dir.is_empty() { "/" } else { dir }) {
        for e in rd.flatten() {
            let p = e.path();
            if wildcard == "*" || wildcard == "*.*" || p.file_name().and_then(|n| n.to_str()) == Some(wildcard) {
                entries.push(p);
            }
        }
    } else {
        set_last_error(ERROR_PATH_NOT_FOUND);
        return INVALID_HANDLE_VALUE as *mut c_void;
    }
    if entries.is_empty() {
        set_last_error(ERROR_FILE_NOT_FOUND);
        return INVALID_HANDLE_VALUE as *mut c_void;
    }
    fill_find_data(&entries[0], out);
    insert_handle(CoreHandle::Find { entries: Mutex::new(entries), idx: Mutex::new(1) })
}

extern "C" fn w32_find_next_file_w(h: *mut c_void, out: *mut Win32FindDataW) -> i32 {
    let entry = get_handle(h);
    let Some(CoreHandle::Find { entries, idx }) = entry.as_deref() else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let ents = entries.lock().unwrap_or_else(|e| e.into_inner());
    let mut i = idx.lock().unwrap_or_else(|e| e.into_inner());
    if *i >= ents.len() {
        set_last_error(ERROR_NO_MORE_FILES);
        return 0;
    }
    fill_find_data(&ents[*i], out);
    *i += 1;
    1
}

extern "C" fn w32_find_close(h: *mut c_void) -> i32 {
    w32_close_handle(h)
}

extern "C" fn w32_get_disk_free_space_ex_w(
    dir: *const u16,
    free_avail: *mut u64,
    total_bytes: *mut u64,
    total_free: *mut u64,
) -> i32 {
    #[repr(C)]
    struct Statvfs {
        f_bsize: u64, f_frsize: u64, f_blocks: u32, f_bfree: u32,
        f_bavail: u32, f_files: u32, f_ffree: u32, f_favail: u32,
        f_fsid: u64, f_flag: u64, f_namemax: u64,
    }
    unsafe extern "C" {
        fn statvfs(path: *const c_char, buf: *mut Statvfs) -> i32;
    }
    let p = if dir.is_null() { "/".to_string() } else { unsafe { read_wcstr(dir) }.replace('\\', "/") };
    let Ok(cp) = std::ffi::CString::new(p) else { return 0 };
    let mut sv = unsafe { core::mem::zeroed::<Statvfs>() };
    if unsafe { statvfs(cp.as_ptr(), &mut sv) } != 0 { return 0; }
    let fr = sv.f_frsize;
    if !free_avail.is_null() { unsafe { free_avail.write(u64::from(sv.f_bavail) * fr) }; }
    if !total_bytes.is_null() { unsafe { total_bytes.write(u64::from(sv.f_blocks) * fr) }; }
    if !total_free.is_null() { unsafe { total_free.write(u64::from(sv.f_bfree) * fr) }; }
    1
}

pub fn imports() -> Vec<Import> {
    vec![
        // Re-exports from `hayt_platform::win32` (replacing CloseHandle/WaitForSingleObject with tag-aware wrappers)
        Import { name: "GetCurrentProcess", binding: Binding::Typed(hayt_platform::win32::GetCurrentProcess as *const c_void, ">i") },
        Import { name: "SetEvent", binding: Binding::Typed(hayt_platform::win32::SetEvent as *const c_void, "i>w") },
        Import { name: "ResetEvent", binding: Binding::Typed(hayt_platform::win32::ResetEvent as *const c_void, "i>w") },
        Import { name: "WaitForMultipleObjects", binding: Binding::Typed(w32_wait_for_multiple_objects as *const c_void, "iiii>w") },
        Import { name: "SetFileTime", binding: Binding::Typed(w32_set_file_time as *const c_void, "iiii>w") },
        Import { name: "GlobalMemoryStatusEx", binding: Binding::Typed(hayt_platform::win32::GlobalMemoryStatusEx as *const c_void, "i>w") },
        Import { name: "WakeByAddressAll", binding: Binding::Typed(hayt_platform::win32::WakeByAddressAll as *const c_void, "i>v") },
        // Tag-aware handle overrides
        Import { name: "CloseHandle", binding: Binding::Typed(w32_close_handle as *const c_void, "i>w") },
        Import { name: "WaitForSingleObject", binding: Binding::Typed(w32_wait_for_single_object as *const c_void, "ii>w") },
        Import { name: "WaitForSingleObjectEx", binding: Binding::Typed(w32_wait_for_single_object_ex as *const c_void, "iii>w") },
        // Error / debug / interlocked / heap / processenv
        Import { name: "GetLastError", binding: Binding::Typed(w32_get_last_error as *const c_void, ">w") },
        Import { name: "SetUnhandledExceptionFilter", binding: Binding::Typed(w32_set_unhandled_exception_filter as *const c_void, "i>i") },
        Import { name: "UnhandledExceptionFilter", binding: Binding::Typed(w32_unhandled_exception_filter as *const c_void, "i>w") },
        Import { name: "IsDebuggerPresent", binding: Binding::Typed(w32_is_debugger_present as *const c_void, ">w") },
        Import { name: "OutputDebugStringA", binding: Binding::Typed(w32_output_debug_string_a as *const c_void, "i>v") },
        Import { name: "InitializeSListHead", binding: Binding::Typed(w32_initialize_slist_head as *const c_void, "i>v") },
        Import { name: "LocalFree", binding: Binding::Typed(w32_local_free as *const c_void, "i>i") },
        Import { name: "GetCommandLineA", binding: Binding::Typed(w32_get_command_line_a as *const c_void, ">i") },
        Import { name: "GetThreadId", binding: Binding::Typed(w32_get_thread_id as *const c_void, "i>w") },
        Import { name: "GetCurrentThreadId", binding: Binding::Typed(w32_get_current_thread_id as *const c_void, ">w") },
        Import { name: "GetProcessId", binding: Binding::Typed(w32_get_process_id as *const c_void, "i>w") },
        Import { name: "TerminateProcess", binding: Binding::Typed(w32_terminate_process as *const c_void, "ii>w") },
        Import { name: "GetCurrentThreadStackLimits", binding: Binding::Typed(w32_get_current_thread_stack_limits as *const c_void, "ii>v") },
        Import { name: "IsProcessorFeaturePresent", binding: Binding::Typed(w32_is_processor_feature_present as *const c_void, "i>w") },
        Import { name: "GetStartupInfoW", binding: Binding::Typed(w32_get_startup_info_w as *const c_void, "i>v") },
        Import { name: "GetThreadPriority", binding: Binding::Typed(w32_get_thread_priority as *const c_void, "i>w") },
        Import { name: "SetThreadPriority", binding: Binding::Typed(w32_set_thread_priority as *const c_void, "ii>w") },
        Import { name: "SetProcessPriorityBoost", binding: Binding::Typed(w32_set_process_priority_boost as *const c_void, "ii>w") },
        // Strings
        Import { name: "MultiByteToWideChar", binding: Binding::Typed(w32_multi_byte_to_wide_char as *const c_void, "iiiiii>w") },
        Import { name: "WideCharToMultiByte", binding: Binding::Typed(w32_wide_char_to_multi_byte as *const c_void, "iiiiiiii>w") },
        Import { name: "lstrcmpW", binding: Binding::Typed(w32_lstrcmp_w as *const c_void, "ii>w") },
        // Sync & Threads
        Import { name: "InitializeCriticalSection", binding: Binding::Typed(w32_init_cs as *const c_void, "i>v") },
        Import { name: "InitializeCriticalSectionAndSpinCount", binding: Binding::Typed(w32_init_cs_spin as *const c_void, "ii>w") },
        Import { name: "EnterCriticalSection", binding: Binding::Typed(w32_enter_cs as *const c_void, "i>v") },
        Import { name: "LeaveCriticalSection", binding: Binding::Typed(w32_leave_cs as *const c_void, "i>v") },
        Import { name: "DeleteCriticalSection", binding: Binding::Typed(w32_delete_cs as *const c_void, "i>v") },
        Import { name: "AcquireSRWLockExclusive", binding: Binding::Typed(w32_acquire_srw_excl as *const c_void, "i>v") },
        Import { name: "ReleaseSRWLockExclusive", binding: Binding::Typed(w32_release_srw_excl as *const c_void, "i>v") },
        Import { name: "CreateEventA", binding: Binding::Typed(w32_create_event_a as *const c_void, "iiii>i") },
        Import { name: "CreateMutexA", binding: Binding::Typed(w32_create_mutex_a as *const c_void, "iii>i") },
        Import { name: "ReleaseMutex", binding: Binding::Typed(w32_release_mutex as *const c_void, "i>w") },
        Import { name: "CreateSemaphoreW", binding: Binding::Typed(w32_create_semaphore_w as *const c_void, "iiii>i") },
        Import { name: "CreateSemaphoreExW", binding: Binding::Typed(w32_create_semaphore_ex_w as *const c_void, "iiiiii>i") },
        Import { name: "ReleaseSemaphore", binding: Binding::Typed(w32_release_semaphore as *const c_void, "iii>w") },
        Import { name: "CreateThread", binding: Binding::Typed(w32_create_thread as *const c_void, "iiiiii>i") },
        // Time & sysinfo
        Import { name: "GetTickCount64", binding: Binding::Typed(w32_get_tick_count64 as *const c_void, ">i") },
        Import { name: "GetSystemTime", binding: Binding::Typed(w32_get_system_time as *const c_void, "i>v") },
        Import { name: "GetLocalTime", binding: Binding::Typed(w32_get_local_time as *const c_void, "i>v") },
        Import { name: "GetSystemTimeAsFileTime", binding: Binding::Typed(w32_get_system_time_as_file_time as *const c_void, "i>v") },
        Import { name: "GetSystemTimePreciseAsFileTime", binding: Binding::Typed(w32_get_system_time_as_file_time as *const c_void, "i>v") },
        Import { name: "FileTimeToSystemTime", binding: Binding::Typed(w32_file_time_to_system_time as *const c_void, "ii>w") },
        Import { name: "SystemTimeToFileTime", binding: Binding::Typed(w32_system_time_to_file_time as *const c_void, "ii>w") },
        Import { name: "FileTimeToLocalFileTime", binding: Binding::Typed(w32_file_time_to_local_file_time as *const c_void, "ii>w") },
        Import { name: "LocalFileTimeToFileTime", binding: Binding::Typed(w32_local_file_time_to_file_time as *const c_void, "ii>w") },
        // COM basics
        Import { name: "CoInitializeEx", binding: Binding::Typed(w32_co_initialize_ex as *const c_void, "ii>w") },
        Import { name: "CoUninitialize", binding: Binding::Typed(w32_co_uninitialize as *const c_void, ">v") },
        Import { name: "CoTaskMemFree", binding: Binding::Typed(w32_co_task_mem_free as *const c_void, "i>v") },
        Import { name: "CoCreateGuid", binding: Binding::Typed(w32_co_create_guid as *const c_void, "i>w") },
        Import { name: "StringFromGUID2", binding: Binding::Typed(w32_string_from_guid2 as *const c_void, "iii>w") },
        // File I/O & directory enum
        Import { name: "CreateFileW", binding: Binding::Typed(w32_create_file_w as *const c_void, "iiiiiii>i") },
        Import { name: "ReadFile", binding: Binding::Typed(w32_read_file as *const c_void, "iiiii>w") },
        Import { name: "WriteFile", binding: Binding::Typed(w32_write_file as *const c_void, "iiiii>w") },
        Import { name: "SetFilePointerEx", binding: Binding::Typed(w32_set_file_pointer_ex as *const c_void, "iiii>w") },
        Import { name: "GetFileSizeEx", binding: Binding::Typed(w32_get_file_size_ex as *const c_void, "ii>w") },
        Import { name: "SetEndOfFile", binding: Binding::Typed(w32_set_end_of_file as *const c_void, "i>w") },
        Import { name: "FlushFileBuffers", binding: Binding::Typed(w32_flush_file_buffers as *const c_void, "i>w") },
        Import { name: "DeleteFileW", binding: Binding::Typed(w32_delete_file_w as *const c_void, "i>w") },
        Import { name: "CreateDirectoryW", binding: Binding::Typed(w32_create_directory_w as *const c_void, "ii>w") },
        Import { name: "RemoveDirectoryW", binding: Binding::Typed(w32_remove_directory_w as *const c_void, "i>w") },
        Import { name: "MoveFileExW", binding: Binding::Typed(w32_move_file_ex_w as *const c_void, "iii>w") },
        Import { name: "GetFileAttributesW", binding: Binding::Typed(w32_get_file_attributes_w as *const c_void, "i>w") },
        Import { name: "GetFileAttributesA", binding: Binding::Typed(w32_get_file_attributes_a as *const c_void, "i>w") },
        Import { name: "GetFileAttributesExW", binding: Binding::Typed(w32_get_file_attributes_ex_w as *const c_void, "iii>w") },
        Import { name: "GetFileTime", binding: Binding::Typed(w32_get_file_time as *const c_void, "iiii>w") },
        Import { name: "FindFirstFileW", binding: Binding::Typed(w32_find_first_file_w as *const c_void, "ii>i") },
        Import { name: "FindNextFileW", binding: Binding::Typed(w32_find_next_file_w as *const c_void, "ii>w") },
        Import { name: "FindClose", binding: Binding::Typed(w32_find_close as *const c_void, "i>w") },
        Import { name: "GetDiskFreeSpaceExW", binding: Binding::Typed(w32_get_disk_free_space_ex_w as *const c_void, "iiii>w") },
    ]
}

#[cfg(test)]
mod drive_tests {
    use super::*;

    #[test]
    fn console_drives_are_their_folders() {
        mount_title_drives(PathBuf::from("/title"), PathBuf::from("/scratch"));
        for (given, host) in [
            (r"G:\data\a.bin", "/title/data/a.bin"),
            ("g:/data/a.bin", "/title/data/a.bin"),
            (r"\\?\G:\data", "/title/data"),
            ("G:", "/title"),
            ("G:name", "/title/name"),
            (r"T:\x\..\..\..\etc", "/scratch/etc"),
            (r"C:\other", "C:/other"),
            (r"sub\file", "sub/file"),
        ] {
            assert_eq!(norm_path(given), PathBuf::from(host), "{given}");
        }
    }
}
