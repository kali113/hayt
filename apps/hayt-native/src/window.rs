//! The AppKit side of the title's window (`window.m`).

unsafe extern "C" {
    fn hn_window_open(width: i32, height: i32, show: i32);
    fn hn_app_init();
    fn hn_app_run();
    fn hn_keys(vks: *mut u8, scans: *mut u32, room: i32) -> i32;
    fn hn_pad(slot: i32, out: *mut Pad) -> i32;
}

use hayt_platform::input::Pad;

fn keys() -> Vec<(u8, u32)> {
    let (mut vks, mut scans) = ([0u8; 64], [0u32; 64]);
    // SAFETY: room for 64 of each.
    let n = unsafe { hn_keys(vks.as_mut_ptr(), scans.as_mut_ptr(), 64) };
    vks.into_iter().zip(scans).take(n.max(0) as usize).collect()
}

fn pad(slot: usize) -> Option<Pad> {
    let mut out = Pad::default();
    // SAFETY: `Pad` has `struct hn_pad`'s layout.
    (unsafe { hn_pad(i32::try_from(slot).ok()?, &mut out) } != 0).then_some(out)
}

/// Opens the one window (once), and puts it on screen when `show`.
pub(crate) fn open(width: i32, height: i32, show: bool) {
    // SAFETY: plain values; the call hops to the main thread itself.
    unsafe { hn_window_open(width, height, i32::from(show)) };
}

/// Makes the application object. Call on the main thread before [`run`].
pub(crate) fn app_init() {
    // SAFETY: on the main thread.
    unsafe { hn_app_init() };
    hayt_platform::input::set_source(hayt_platform::input::Source { keys, pad });
    // What the host asks for when the title made no window of its own.
    hayt_platform::win32::set_window_factory(|width, height| {
        let hwnd = 0x000f_0000;
        open(width as i32, height as i32, true);
        hayt_platform::win32::set_native_window(hwnd, width as i32, height as i32, true);
        hwnd
    });
}

/// Runs the AppKit event loop on the main thread. Does not return.
pub(crate) fn run() {
    // SAFETY: on the main thread, after `app_init`.
    unsafe { hn_app_run() };
}
