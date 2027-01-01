//! The one class the title makes with `CoCreateInstance`: the audio device enumerator.
//!
//! The title plays its own mix through an `ISpatialAudioClient` on the default render endpoint, and its audio setup
//! never finishes without one. This is an endpoint with a 7.1 bed that takes the stream, signals the title's event every
//! 10 ms and drops what is written: silent, until the mix goes to CoreAudio. There is no capture device.
//! `hayt-audio` has the same endpoint for hosts with Windows audio; that one needs a Windows COM library.

// Every method is called by the title with the arguments its interface has, on an object it holds, and checks each
// pointer it writes through for null: that is what its `unsafe` blocks rest on.
#![allow(clippy::undocumented_unsafe_blocks)]

use core::ffi::c_void;
use std::sync::atomic::{AtomicU32, Ordering, fence};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

type Hr = i32;
type Guid = [u8; 16];

const fn hr(v: u32) -> Hr {
    v as i32
}
const S_OK: Hr = 0;
const E_NOTIMPL: Hr = hr(0x8000_4001);
const E_NOINTERFACE: Hr = hr(0x8000_4002);
const E_POINTER: Hr = hr(0x8000_4003);
const E_OUTOFMEMORY: Hr = hr(0x8007_000e);
const E_INVALIDARG: Hr = hr(0x8007_0057);
const E_NOTFOUND: Hr = hr(0x8007_0490);
const CLASS_E_NOAGGREGATION: Hr = hr(0x8004_0110);
const REGDB_E_CLASSNOTREG: Hr = hr(0x8004_0154);
const AUDCLNT_E_UNSUPPORTED_FORMAT: Hr = hr(0x8889_0008);
const SPTLAUDCLNT_E_NO_MORE_OBJECTS: Hr = hr(0x8889_0103);

/// A GUID as it lies in memory, from its usual text form as a number.
const fn guid(v: u128) -> Guid {
    let b = v.to_be_bytes();
    [b[3], b[2], b[1], b[0], b[5], b[4], b[7], b[6], b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]]
}
const CLSID_MM_DEVICE_ENUMERATOR: Guid = guid(0xbcde0395_e52f_467c_8e3d_c4579291692e);
const IID_UNKNOWN: Guid = guid(0x00000000_0000_0000_c000_000000000046);
const IID_ENUMERATOR: Guid = guid(0xa95664d2_9614_4f35_a746_de8db63617e6);
const IID_COLLECTION: Guid = guid(0x0bd7a1be_7a1a_44db_8397_cc5392387b5e);
const IID_DEVICE: Guid = guid(0xd666063f_1587_4e43_81f1_b948e807363f);
const IID_CLIENT: Guid = guid(0xbbf8e066_aaaa_49be_9a4d_fd2a858ea27f);
const IID_FORMATS: Guid = guid(0xdcdaa858_895a_4a22_a5eb_67bda506096d);
const IID_STREAM_BASE: Guid = guid(0xfeaaf403_c1d8_450d_aa05_e0ccee7502a8);
const IID_STREAM: Guid = guid(0xbab5f473_b423_477b_85f5_b5a332a04153);
const IID_OBJECT_BASE: Guid = guid(0xcce0b8f2_8d4d_4efb_a8cf_3d6ecf1c30e0);
const IID_OBJECT: Guid = guid(0xdde28967_521b_46e5_8f00_bd6f2bc8ab1d);

/// 48 kHz mono float objects, 10 ms at a time.
const RATE: u32 = 48_000;
const FRAMES: u32 = RATE / 100;
/// Front left, right and centre, low frequency, sides and back.
const STATIC_OBJECTS: u32 = 0x1fe;
const DYNAMIC: u32 = 1;
const DYNAMIC_OBJECTS: u32 = 111;
const DEVICE_ID: &str = "{0.0.0.00000000}.{68617974-6e61-7469-7665-000000000000}";

/// `WAVEFORMATEX`: 18 bytes, packed.
static FORMAT: [u8; 18] = {
    let (r, b) = (RATE.to_le_bytes(), (RATE * 4).to_le_bytes());
    [3, 0, 1, 0, r[0], r[1], r[2], r[3], b[0], b[1], b[2], b[3], 4, 0, 32, 0, 0, 0]
};

// ---- objects ----

enum Kind {
    Enumerator,
    Collection(u32),
    Device,
    Client,
    Formats,
    Stream(Stream),
    Object(Object),
}

struct Object {
    kind: u32,
    /// Written by the title. Never resized, so its address stays good.
    buffer: Mutex<Vec<u8>>,
    /// The stream's count of dynamic objects, when this is one.
    held: Option<Arc<AtomicU32>>,
}
impl Drop for Object {
    fn drop(&mut self) {
        if let Some(held) = &self.held {
            held.fetch_sub(1, Ordering::Relaxed);
        }
    }
}

/// Every object here: what the title calls through, its references, what it is.
#[repr(C)]
struct Com {
    vtable: *const *const c_void,
    refs: AtomicU32,
    kind: Kind,
}

struct Table<const N: usize>([*const c_void; N]);
// SAFETY: addresses of functions.
unsafe impl<const N: usize> Sync for Table<N> {}

macro_rules! table {
    ($name:ident, $n:literal: $($f:ident),*) => {
        static $name: Table<$n> =
            Table([query as *const c_void, add_ref as *const c_void, release as *const c_void, $($f as *const c_void),*]);
    };
}
table!(ENUMERATOR, 8: enum_endpoints, default_endpoint, get_device, notify, notify);
table!(COLLECTION, 5: count, item);
table!(DEVICE, 7: activate, open_properties, get_id, get_state);
table!(CLIENT, 11: position, static_mask, max_dynamic, formats, max_frames, supported, available, activate_stream);
table!(FORMATS, 5: count, get_format);
table!(STREAM, 11: free_dynamic, no_service, start, stop, nothing, begin_update, nothing, activate_object);
table!(OBJECT, 9: get_buffer, nothing, is_active, object_type, nothing, nothing);

impl Kind {
    fn vtable(&self) -> &'static [*const c_void] {
        match self {
            Kind::Enumerator => &ENUMERATOR.0,
            Kind::Collection(_) => &COLLECTION.0,
            Kind::Device => &DEVICE.0,
            Kind::Client => &CLIENT.0,
            Kind::Formats => &FORMATS.0,
            Kind::Stream(_) => &STREAM.0,
            Kind::Object(_) => &OBJECT.0,
        }
    }
    fn is(&self, iid: &Guid) -> bool {
        let own: &[Guid] = match self {
            Kind::Enumerator => &[IID_ENUMERATOR],
            Kind::Collection(_) => &[IID_COLLECTION],
            Kind::Device => &[IID_DEVICE],
            Kind::Client => &[IID_CLIENT],
            Kind::Formats => &[IID_FORMATS],
            Kind::Stream(_) => &[IID_STREAM, IID_STREAM_BASE],
            Kind::Object(_) => &[IID_OBJECT, IID_OBJECT_BASE],
        };
        *iid == IID_UNKNOWN || own.contains(iid)
    }
    /// Gives the title a new object with one reference.
    ///
    /// # Safety
    /// `out` is null or the title's out parameter.
    unsafe fn give(self, out: *mut *mut c_void) -> Hr {
        if out.is_null() {
            return E_POINTER;
        }
        let vtable = self.vtable();
        let object = Box::into_raw(Box::new(Com { vtable: vtable.as_ptr(), refs: AtomicU32::new(1), kind: self }));
        #[cfg(target_os = "macos")]
        crate::register_com_object(object.cast(), vtable.len());
        // SAFETY: not null, so the title's.
        unsafe { out.write_unaligned(object.cast()) };
        S_OK
    }
}

/// The object behind a method's first argument.
///
/// # Safety
/// `this` is a live object made by [`Kind::give`].
unsafe fn of<'a>(this: *mut c_void) -> &'a Com {
    // SAFETY: the caller's.
    unsafe { &*this.cast::<Com>() }
}
/// Writes an out parameter.
///
/// # Safety
/// `out` is null or the title's.
unsafe fn put<T>(out: *mut T, v: T) -> Hr {
    if out.is_null() {
        return E_POINTER;
    }
    // SAFETY: the caller's.
    unsafe { out.write_unaligned(v) };
    S_OK
}
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

unsafe extern "C" fn query(this: *mut c_void, iid: *const Guid, out: *mut *mut c_void) -> Hr {
    if iid.is_null() || out.is_null() {
        return E_POINTER;
    }
    unsafe {
        if of(this).kind.is(&iid.read_unaligned()) {
            add_ref(this);
            return put(out, this);
        }
        put(out, core::ptr::null_mut());
    }
    E_NOINTERFACE
}
unsafe extern "C" fn add_ref(this: *mut c_void) -> u32 {
    unsafe { of(this) }.refs.fetch_add(1, Ordering::Relaxed) + 1
}
unsafe extern "C" fn release(this: *mut c_void) -> u32 {
    let left = unsafe { of(this) }.refs.fetch_sub(1, Ordering::Release) - 1;
    if left == 0 {
        fence(Ordering::Acquire);
        // SAFETY: the last reference is gone.
        drop(unsafe { Box::from_raw(this.cast::<Com>()) });
    }
    left
}
unsafe extern "C" fn nothing(_this: *mut c_void) -> Hr {
    S_OK
}

/// `CoCreateInstance`.
///
/// # Safety
/// Called with the title's arguments.
pub unsafe extern "C" fn create(clsid: *const Guid, outer: *mut c_void, _context: u32, iid: *const Guid, out: *mut *mut c_void) -> Hr {
    if clsid.is_null() || iid.is_null() || out.is_null() {
        return E_POINTER;
    }
    unsafe {
        put(out, core::ptr::null_mut());
        let (class, iid) = (clsid.read_unaligned(), iid.read_unaligned());
        if class != CLSID_MM_DEVICE_ENUMERATOR {
            static SAID: Mutex<Vec<Guid>> = Mutex::new(vec![]);
            let mut said = lock(&SAID);
            if !said.contains(&class) {
                said.push(class);
                eprintln!("hayt-native: CoCreateInstance: no class {}", text(&class));
            }
            return REGDB_E_CLASSNOTREG;
        }
        if !outer.is_null() {
            return CLASS_E_NOAGGREGATION;
        }
        if Kind::Enumerator.is(&iid) { Kind::Enumerator.give(out) } else { E_NOINTERFACE }
    }
}

fn text(g: &Guid) -> String {
    let hex = |r: &[u8]| r.iter().map(|b| format!("{b:02x}")).collect::<String>();
    let back = |r: &[u8]| hex(&r.iter().rev().copied().collect::<Vec<_>>());
    format!("{}-{}-{}-{}-{}", back(&g[..4]), back(&g[4..6]), back(&g[6..8]), hex(&g[8..10]), hex(&g[10..]))
}

// ---- IMMDeviceEnumerator, IMMDeviceCollection, IMMDevice ----

const RENDER: u32 = 0;
const CAPTURE: u32 = 1;
const ACTIVE: u32 = 1;

unsafe extern "C" fn enum_endpoints(_this: *mut c_void, flow: u32, states: u32, out: *mut *mut c_void) -> Hr {
    unsafe { Kind::Collection(u32::from(flow != CAPTURE && states & ACTIVE != 0)).give(out) }
}
unsafe extern "C" fn default_endpoint(_this: *mut c_void, flow: u32, _role: u32, out: *mut *mut c_void) -> Hr {
    unsafe {
        if flow == RENDER {
            return Kind::Device.give(out);
        }
        put(out, core::ptr::null_mut());
    }
    E_NOTFOUND
}
unsafe extern "C" fn get_device(_this: *mut c_void, id: *const u16, out: *mut *mut c_void) -> Hr {
    if id.is_null() {
        return E_POINTER;
    }
    // Stops at the first difference, so it never reads past the title's terminator.
    let ours = DEVICE_ID.encode_utf16().chain([0]).enumerate().all(|(k, c)| unsafe { id.add(k).read_unaligned() } == c);
    unsafe {
        if ours {
            return Kind::Device.give(out);
        }
        put(out, core::ptr::null_mut());
    }
    E_NOTFOUND
}
/// Registering for device changes, and the end of it: there are none.
unsafe extern "C" fn notify(_this: *mut c_void, client: *mut c_void) -> Hr {
    if client.is_null() { E_POINTER } else { S_OK }
}

unsafe extern "C" fn count(this: *mut c_void, out: *mut u32) -> Hr {
    let n = match unsafe { of(this) }.kind {
        Kind::Collection(n) => n,
        _ => 1,
    };
    unsafe { put(out, n) }
}
unsafe extern "C" fn item(this: *mut c_void, index: u32, out: *mut *mut c_void) -> Hr {
    unsafe {
        match of(this).kind {
            Kind::Collection(n) if index < n => Kind::Device.give(out),
            _ => E_INVALIDARG,
        }
    }
}

unsafe extern "C" fn activate(_this: *mut c_void, iid: *const Guid, _context: u32, _params: *const c_void, out: *mut *mut c_void) -> Hr {
    if iid.is_null() {
        return E_POINTER;
    }
    unsafe {
        if Kind::Client.is(&iid.read_unaligned()) {
            return Kind::Client.give(out);
        }
        put(out, core::ptr::null_mut());
    }
    E_NOINTERFACE
}
unsafe extern "C" fn open_properties(_this: *mut c_void, _access: u32, out: *mut *mut c_void) -> Hr {
    unsafe { put(out, core::ptr::null_mut()) };
    E_NOTIMPL
}
unsafe extern "C" fn get_id(_this: *mut c_void, out: *mut *mut u16) -> Hr {
    unsafe extern "C" {
        // The title frees it with CoTaskMemFree, which is `free` here.
        fn malloc(len: usize) -> *mut c_void;
    }
    if out.is_null() {
        return E_POINTER;
    }
    let id: Vec<u16> = DEVICE_ID.encode_utf16().chain([0]).collect();
    unsafe {
        let p = malloc(id.len() * 2).cast::<u16>();
        if p.is_null() {
            return E_OUTOFMEMORY;
        }
        p.copy_from_nonoverlapping(id.as_ptr(), id.len());
        put(out, p)
    }
}
unsafe extern "C" fn get_state(_this: *mut c_void, out: *mut u32) -> Hr {
    unsafe { put(out, ACTIVE) }
}

// ---- ISpatialAudioClient, IAudioFormatEnumerator ----

/// Float samples at the endpoint's rate.
unsafe fn check_format(format: *const u8) -> Hr {
    if format.is_null() {
        return E_POINTER;
    }
    // SAFETY: the title's WAVEFORMATEX, which is at least this long.
    let f = unsafe { format.cast::<[u8; 16]>().read_unaligned() };
    let (tag, rate, bits) = (u16::from_le_bytes([f[0], f[1]]), u32::from_le_bytes([f[4], f[5], f[6], f[7]]), f[14]);
    // IEEE float, or the extensible form, whose subformat comes after the header.
    if matches!(tag, 3 | 0xfffe) && rate == RATE && bits == 32 { S_OK } else { AUDCLNT_E_UNSUPPORTED_FORMAT }
}

unsafe extern "C" fn position(_this: *mut c_void, _object: u32, x: *mut f32, y: *mut f32, z: *mut f32) -> Hr {
    unsafe { put(x, 0.0) | put(y, 0.0) | put(z, 0.0) }
}
unsafe extern "C" fn static_mask(_this: *mut c_void, out: *mut u32) -> Hr {
    unsafe { put(out, STATIC_OBJECTS) }
}
unsafe extern "C" fn max_dynamic(_this: *mut c_void, out: *mut u32) -> Hr {
    unsafe { put(out, DYNAMIC_OBJECTS) }
}
unsafe extern "C" fn formats(_this: *mut c_void, out: *mut *mut c_void) -> Hr {
    unsafe { Kind::Formats.give(out) }
}
unsafe extern "C" fn max_frames(_this: *mut c_void, format: *const u8, out: *mut u32) -> Hr {
    match unsafe { check_format(format) } {
        S_OK => unsafe { put(out, FRAMES) },
        e => e,
    }
}
unsafe extern "C" fn supported(_this: *mut c_void, format: *const u8) -> Hr {
    unsafe { check_format(format) }
}
unsafe extern "C" fn available(_this: *mut c_void, stream: *const Guid, _params: *const c_void) -> Hr {
    if !stream.is_null() && unsafe { stream.read_unaligned() } == IID_STREAM { S_OK } else { E_INVALIDARG }
}
unsafe extern "C" fn get_format(_this: *mut c_void, index: u32, out: *mut *const u8) -> Hr {
    if index == 0 { unsafe { put(out, FORMAT.as_ptr()) } } else { E_INVALIDARG }
}

/// The start of `SpatialAudioObjectRenderStreamActivationParams`.
#[derive(Clone, Copy)]
#[repr(C)]
struct StreamParams {
    format: *const u8,
    static_mask: u32,
    min_dynamic: u32,
    max_dynamic: u32,
    category: u32,
    event: usize,
    notify: *mut c_void,
}

unsafe extern "C" fn activate_stream(_this: *mut c_void, params: *const u8, iid: *const Guid, out: *mut *mut c_void) -> Hr {
    if params.is_null() || iid.is_null() || out.is_null() {
        return E_POINTER;
    }
    unsafe {
        put(out, core::ptr::null_mut());
        // A PROPVARIANT with a blob: its type, then the size at 8 and the address at 16.
        let (ty, size) = (params.cast::<u16>().read_unaligned(), params.add(8).cast::<u32>().read_unaligned());
        let blob = params.add(16).cast::<*const StreamParams>().read_unaligned();
        if ty != 65 || (size as usize) < size_of::<StreamParams>() || blob.is_null() {
            return E_INVALIDARG;
        }
        let p = blob.read_unaligned();
        match check_format(p.format) {
            S_OK => {}
            e => return e,
        }
        let iid = iid.read_unaligned();
        if iid != IID_STREAM && iid != IID_UNKNOWN {
            return E_NOINTERFACE;
        }
        Kind::Stream(Stream::new(p)).give(out)
    }
}

// ---- ISpatialAudioObjectRenderStream, ISpatialAudioObject ----

/// Signals the title's event once per period while the stream runs.
struct Stream {
    clock: Arc<Clock>,
    thread: Option<JoinHandle<()>>,
    static_mask: u32,
    max_dynamic: u32,
    /// Dynamic objects the title holds.
    dynamic: Arc<AtomicU32>,
}
#[derive(Default)]
struct Clock {
    /// Running, and over.
    state: Mutex<(bool, bool)>,
    changed: Condvar,
}

impl Stream {
    fn new(p: StreamParams) -> Self {
        let clock = Arc::new(Clock::default());
        let (ticking, event) = (clock.clone(), p.event);
        let thread = std::thread::Builder::new().name("hayt audio clock".into()).spawn(move || tick(&ticking, event)).ok();
        let max_dynamic = p.max_dynamic.min(DYNAMIC_OBJECTS);
        Stream { clock, thread, static_mask: p.static_mask, max_dynamic, dynamic: Arc::default() }
    }
    fn run(&self, on: bool) -> Hr {
        lock(&self.clock.state).0 = on;
        self.clock.changed.notify_all();
        S_OK
    }
    fn free(&self) -> u32 {
        self.max_dynamic.saturating_sub(self.dynamic.load(Ordering::Relaxed))
    }
}
impl Drop for Stream {
    fn drop(&mut self) {
        lock(&self.clock.state).1 = true;
        self.clock.changed.notify_all();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// On a fixed schedule, so a late wake-up is made up for; after a long stall the missed periods are skipped.
fn tick(clock: &Clock, event: usize) {
    const PERIOD: Duration = Duration::from_millis(10);
    let mut state = lock(&clock.state);
    let mut next = Instant::now() + PERIOD;
    while !state.1 {
        if !state.0 {
            state = clock.changed.wait(state).unwrap_or_else(|e| e.into_inner());
            next = Instant::now() + PERIOD;
            continue;
        }
        let now = Instant::now();
        if now < next {
            state = clock.changed.wait_timeout(state, next - now).unwrap_or_else(|e| e.into_inner()).0;
            continue;
        }
        signal(event);
        next += PERIOD;
        if next + 10 * PERIOD < now {
            next = now + PERIOD;
        }
    }
}

#[cfg(not(test))]
fn signal(event: usize) {
    if event != 0 {
        // SAFETY: the title's event handle, which it keeps as long as the stream.
        unsafe { hayt_platform::win32::SetEvent(event as *mut c_void) };
    }
}
/// The tests' event is a counter.
#[cfg(test)]
fn signal(event: usize) {
    unsafe { &*(event as *const AtomicU32) }.fetch_add(1, Ordering::Relaxed);
}

unsafe fn stream<'a>(this: *mut c_void) -> &'a Stream {
    match &unsafe { of(this) }.kind {
        Kind::Stream(s) => s,
        _ => unreachable!("the stream's table is only on streams"),
    }
}
unsafe fn object<'a>(this: *mut c_void) -> &'a Object {
    match &unsafe { of(this) }.kind {
        Kind::Object(o) => o,
        _ => unreachable!("the object's table is only on objects"),
    }
}

unsafe extern "C" fn free_dynamic(this: *mut c_void, out: *mut u32) -> Hr {
    unsafe { put(out, stream(this).free()) }
}
unsafe extern "C" fn no_service(_this: *mut c_void, _iid: *const Guid, out: *mut *mut c_void) -> Hr {
    unsafe { put(out, core::ptr::null_mut()) };
    E_NOINTERFACE
}
unsafe extern "C" fn start(this: *mut c_void) -> Hr {
    unsafe { stream(this) }.run(true)
}
unsafe extern "C" fn stop(this: *mut c_void) -> Hr {
    unsafe { stream(this) }.run(false)
}
unsafe extern "C" fn begin_update(this: *mut c_void, free: *mut u32, frames: *mut u32) -> Hr {
    if free.is_null() || frames.is_null() {
        return E_POINTER;
    }
    unsafe { put(free, stream(this).free()) | put(frames, FRAMES) }
}
unsafe extern "C" fn activate_object(this: *mut c_void, kind: u32, out: *mut *mut c_void) -> Hr {
    if out.is_null() {
        return E_POINTER;
    }
    let s = unsafe { stream(this) };
    unsafe { put(out, core::ptr::null_mut()) };
    let held = if kind == DYNAMIC {
        let taken = s.dynamic.fetch_add(1, Ordering::Relaxed);
        if taken >= s.max_dynamic {
            s.dynamic.fetch_sub(1, Ordering::Relaxed);
            return SPTLAUDCLNT_E_NO_MORE_OBJECTS;
        }
        Some(s.dynamic.clone())
    } else if kind & s.static_mask == 0 {
        return E_INVALIDARG;
    } else {
        None
    };
    unsafe { Kind::Object(Object { kind, buffer: Mutex::new(vec![0; FRAMES as usize * 4]), held }).give(out) }
}

unsafe extern "C" fn get_buffer(this: *mut c_void, buffer: *mut *mut u8, len: *mut u32) -> Hr {
    if buffer.is_null() || len.is_null() {
        return E_POINTER;
    }
    let mut samples = lock(&unsafe { object(this) }.buffer);
    unsafe { put(buffer, samples.as_mut_ptr()) | put(len, samples.len() as u32) }
}
unsafe extern "C" fn is_active(_this: *mut c_void, out: *mut i32) -> Hr {
    unsafe { put(out, 1) }
}
unsafe extern "C" fn object_type(this: *mut c_void, out: *mut u32) -> Hr {
    unsafe { put(out, object(this).kind) }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Calls method `slot` the way the title does: through the object's own table, every argument a 64-bit word.
    fn call(this: *mut c_void, slot: usize, args: [u64; 4]) -> Hr {
        // SAFETY: a live object of this file and arguments its method takes.
        unsafe {
            let f = *(*this.cast::<*const *const c_void>()).add(slot);
            let f: unsafe extern "C" fn(*mut c_void, u64, u64, u64, u64) -> Hr = std::mem::transmute(f);
            f(this, args[0], args[1], args[2], args[3])
        }
    }
    fn at<T>(v: &mut T) -> u64 {
        &raw mut *v as u64
    }
    fn iid(g: &Guid) -> u64 {
        g.as_ptr() as u64
    }

    #[test]
    fn only_the_device_enumerator_can_be_made() {
        let mut out = core::ptr::dangling_mut::<c_void>();
        let other = guid(0x12345678_1234_1234_1234_123456789abc);
        assert_eq!(text(&other), "12345678-1234-1234-1234-123456789abc");
        // SAFETY: valid arguments.
        unsafe {
            assert_eq!(create(&other, core::ptr::null_mut(), 1, &IID_UNKNOWN, &mut out), REGDB_E_CLASSNOTREG);
            assert!(out.is_null());
            let class = CLSID_MM_DEVICE_ENUMERATOR;
            assert_eq!(create(&class, 8 as *mut c_void, 1, &IID_ENUMERATOR, &mut out), CLASS_E_NOAGGREGATION);
            assert_eq!(create(&class, core::ptr::null_mut(), 1, &IID_CLIENT, &mut out), E_NOINTERFACE);
            assert_eq!(create(&class, core::ptr::null_mut(), 1, &IID_ENUMERATOR, core::ptr::null_mut()), E_POINTER);
        }
    }

    #[test]
    fn a_stream_from_the_default_endpoint_takes_objects_and_ticks() {
        let mut list = [core::ptr::null_mut::<c_void>(); 8];
        let [enumerator, device, client, stream, bed, moving, extra, formats] = &mut list;
        // SAFETY: valid arguments.
        assert_eq!(unsafe { create(&CLSID_MM_DEVICE_ENUMERATOR, core::ptr::null_mut(), 1, &IID_ENUMERATOR, enumerator) }, S_OK);
        // No microphone; one speaker, by default, in the list and by its id.
        assert_eq!(call(*enumerator, 4, [1, 0, at(device), 0]), E_NOTFOUND);
        let mut n = 9u32;
        assert_eq!(call(*enumerator, 3, [1, 1, at(extra), 0]), S_OK);
        assert_eq!((call(*extra, 3, [at(&mut n), 0, 0, 0]), n), (S_OK, 0));
        call(*extra, 2, [0; 4]);
        assert_eq!(call(*enumerator, 3, [0, 1, at(extra), 0]), S_OK);
        assert_eq!((call(*extra, 3, [at(&mut n), 0, 0, 0]), n), (S_OK, 1));
        assert_eq!(call(*extra, 4, [1, at(device), 0, 0]), E_INVALIDARG);
        assert_eq!(call(*extra, 4, [0, at(device), 0, 0]), S_OK);
        call(*device, 2, [0; 4]);
        call(*extra, 2, [0; 4]);
        assert_eq!(call(*enumerator, 4, [0, 0, at(device), 0]), S_OK);
        let mut id = core::ptr::null_mut::<u16>();
        assert_eq!(call(*device, 5, [at(&mut id), 0, 0, 0]), S_OK);
        assert_eq!(call(*enumerator, 5, [id as u64, at(extra), 0, 0]), S_OK);
        call(*extra, 2, [0; 4]);
        assert_eq!(call(*enumerator, 5, [[b'{' as u16, 0].as_ptr() as u64, at(extra), 0, 0]), E_NOTFOUND);

        assert_eq!(call(*device, 3, [iid(&IID_STREAM), 1, 0, at(client)]), E_NOINTERFACE);
        assert_eq!(call(*device, 3, [iid(&IID_CLIENT), 1, 0, at(client)]), S_OK);
        assert_eq!(call(*client, 6, [at(formats), 0, 0, 0]), S_OK);
        let mut format = core::ptr::null::<u8>();
        assert_eq!(call(*formats, 4, [0, at(&mut format), 0, 0]), S_OK);
        assert_eq!((call(*client, 7, [format as u64, at(&mut n), 0, 0]), n), (S_OK, 480));
        let mut cd = FORMAT;
        cd[4..8].copy_from_slice(&44_100u32.to_le_bytes());
        assert_eq!(call(*client, 8, [cd.as_ptr() as u64, 0, 0, 0]), AUDCLNT_E_UNSUPPORTED_FORMAT);

        let ticks = AtomicU32::new(0);
        let mut params = StreamParams {
            format,
            static_mask: 0x6,
            min_dynamic: 0,
            max_dynamic: 1,
            category: 0,
            event: &raw const ticks as usize,
            notify: core::ptr::null_mut(),
        };
        let mut variant = [65u64, size_of::<StreamParams>() as u64, at(&mut params)];
        assert_eq!(size_of::<StreamParams>(), 40);
        let make = [at(&mut variant), iid(&IID_STREAM), at(stream), 0];
        assert_eq!(call(*client, 10, make), S_OK);
        assert_eq!(call(*client, 9, [iid(&IID_STREAM), 0, 0, 0]), S_OK);

        assert_eq!(call(*stream, 10, [0x8, at(bed), 0, 0]), E_INVALIDARG);
        assert_eq!(call(*stream, 10, [0x2, at(bed), 0, 0]), S_OK);
        assert_eq!(call(*stream, 10, [1, at(moving), 0, 0]), S_OK);
        assert_eq!(call(*stream, 10, [1, at(extra), 0, 0]), SPTLAUDCLNT_E_NO_MORE_OBJECTS);
        call(*moving, 2, [0; 4]);
        let mut frames = 0u32;
        assert_eq!((call(*stream, 8, [at(&mut n), at(&mut frames), 0, 0]), n, frames), (S_OK, 1, 480));
        let mut samples = core::ptr::null_mut::<u8>();
        assert_eq!((call(*bed, 3, [at(&mut samples), at(&mut n), 0, 0]), n), (S_OK, 1920));
        // SAFETY: the object's buffer, of that length.
        unsafe { samples.write_bytes(1, 1920) };

        std::thread::sleep(Duration::from_millis(30));
        assert_eq!(ticks.load(Ordering::Relaxed), 0);
        assert_eq!(call(*stream, 5, [0; 4]), S_OK);
        while ticks.load(Ordering::Relaxed) < 3 {
            std::thread::yield_now();
        }
        assert_eq!(call(*stream, 6, [0; 4]), S_OK);

        // Releasing in any order; the last release of the stream ends its thread.
        for o in [*stream, *bed, *client, *device, *enumerator, *formats] {
            assert_eq!(call(o, 1, [0; 4]), 2);
            assert_eq!(call(o, 2, [0; 4]), 1);
            assert_eq!(call(o, 2, [0; 4]), 0);
        }
        let after = ticks.load(Ordering::Relaxed);
        std::thread::sleep(Duration::from_millis(30));
        assert_eq!(ticks.load(Ordering::Relaxed), after);
    }
}
