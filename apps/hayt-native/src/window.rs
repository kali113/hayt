//! The AppKit side of the title's window (`window.m`).

unsafe extern "C" {
    fn hn_window_open(width: i32, height: i32, show: i32);
    fn hn_app_init();
    fn hn_app_run();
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
