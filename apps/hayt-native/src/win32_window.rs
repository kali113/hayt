//! Real macOS ARM64 implementations of `ext-ms-win-rtcore-ntuser-*` windowing
//! and message queue APIs (`RegisterClassExA`, `CreateWindowExA`, `ShowWindow`,
//! `DefWindowProcA`, `PeekMessageA`, `TranslateMessage`, `DispatchMessageA`).
//!
//! Tracks real registered window classes, live HWNDs, visibility state, and a
//! real per-process FIFO message queue dispatching to the guest `WndProc` via
//! `hayt_rt::call_guest`.

#![allow(non_snake_case, clippy::missing_safety_doc)]

use core::ffi::{c_char, c_void};
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use hayt_rt::{Binding, Import};

const WM_CREATE: u32 = 0x0001;
const WM_SHOWWINDOW: u32 = 0x0018;

#[repr(C)]
#[derive(Clone, Copy)]
struct WndClassExA {
    cb_size: u32,
    style: u32,
    wnd_proc: u64,
    cls_extra: i32,
    wnd_extra: i32,
    instance: u64,
    icon: u64,
    cursor: u64,
    background: u64,
    menu_name: *const c_char,
    class_name: *const c_char,
    icon_sm: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct WinMsg {
    hwnd: u64,
    message: u32,
    _pad: u32,
    wparam: usize,
    lparam: isize,
    time: u32,
    pt_x: i32,
    pt_y: i32,
    l_private: u32,
    _pad2: u32,
}

struct WindowState {
    wnd_proc: u64,
    visible: bool,
    width: i32,
    height: i32,
}

const WS_VISIBLE: u32 = 0x1000_0000;

static NEXT_ATOM: AtomicU64 = AtomicU64::new(0xc001);
static NEXT_HWND: AtomicU64 = AtomicU64::new(0x0010_0000);

fn classes() -> &'static Mutex<HashMap<String, u64>> {
    static C: OnceLock<Mutex<HashMap<String, u64>>> = OnceLock::new();
    C.get_or_init(|| Mutex::new(HashMap::new()))
}

fn windows() -> &'static Mutex<HashMap<u64, WindowState>> {
    static W: OnceLock<Mutex<HashMap<u64, WindowState>>> = OnceLock::new();
    W.get_or_init(|| Mutex::new(HashMap::new()))
}

fn msg_queue() -> &'static Mutex<VecDeque<WinMsg>> {
    static Q: OnceLock<Mutex<VecDeque<WinMsg>>> = OnceLock::new();
    Q.get_or_init(|| Mutex::new(VecDeque::new()))
}

/// Puts `hwnd` on screen and tells the host's window queries about it.
fn show_native(hwnd: u64) {
    let found = windows()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&hwnd)
        .map(|s| (s.width, s.height, s.visible));
    // Not under the lock: opening waits for the main thread.
    if let Some((width, height, visible)) = found {
        crate::window::open(width, height, visible);
        hayt_platform::win32::set_native_window(hwnd, width, height, visible);
    }
}

unsafe fn read_cstr(p: *const c_char) -> String {
    if p.is_null() { return String::new(); }
    let mut b = Vec::new();
    let mut i = 0usize;
    loop {
        let c = unsafe { *p.add(i).cast::<u8>() };
        if c == 0 { break; }
        b.push(c);
        i += 1;
    }
    String::from_utf8_lossy(&b).into_owned()
}

extern "C" fn usr_register_class_ex_a(wc: *const WndClassExA) -> u16 {
    if wc.is_null() {
        return 0;
    }
    let cls = unsafe { &*wc };
    if cls.class_name.is_null() {
        return 0;
    }
    let name = unsafe { read_cstr(cls.class_name) };
    classes().lock().unwrap_or_else(|e| e.into_inner()).insert(name, cls.wnd_proc);
    NEXT_ATOM.fetch_add(1, Ordering::Relaxed) as u16
}

extern "C" fn usr_create_window_ex_a(
    _ex_style: u32,
    class_name: *const c_char,
    _window_name: *const c_char,
    style: u32,
    _x: i32,
    _y: i32,
    w: i32,
    h: i32,
    _parent: u64,
    _menu: u64,
    _instance: u64,
    _param: u64,
) -> u64 {
    if class_name.is_null() {
        return 0;
    }
    let name = unsafe { read_cstr(class_name) };
    let Some(&wnd_proc) = classes().lock().unwrap_or_else(|e| e.into_inner()).get(&name) else {
        return 0;
    };
    let hwnd = NEXT_HWND.fetch_add(16, Ordering::Relaxed);
    windows()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(hwnd, WindowState {
            wnd_proc,
            visible: style & WS_VISIBLE != 0,
            // `CW_USEDEFAULT` is negative.
            width: if w > 0 { w } else { 1280 },
            height: if h > 0 { h } else { 720 },
        });
    show_native(hwnd);
    msg_queue().lock().unwrap_or_else(|e| e.into_inner()).push_back(WinMsg {
        hwnd,
        message: WM_CREATE,
        ..WinMsg::default()
    });
    hwnd
}

extern "C" fn usr_show_window(hwnd: u64, cmd_show: i32) -> i32 {
    let mut map = windows().lock().unwrap_or_else(|e| e.into_inner());
    let Some(st) = map.get_mut(&hwnd) else {
        return 0;
    };
    let prev = st.visible;
    st.visible = cmd_show != 0;
    drop(map);
    show_native(hwnd);
    msg_queue().lock().unwrap_or_else(|e| e.into_inner()).push_back(WinMsg {
        hwnd,
        message: WM_SHOWWINDOW,
        wparam: usize::from(cmd_show != 0),
        ..WinMsg::default()
    });
    i32::from(prev)
}

extern "C" fn usr_def_window_proc_a(_hwnd: u64, _msg: u32, _wp: usize, _lp: isize) -> isize {
    0
}

extern "C" fn usr_peek_message_a(
    msg_out: *mut WinMsg,
    hwnd_filter: u64,
    msg_min: u32,
    msg_max: u32,
    remove_flag: u32,
) -> i32 {
    let mut q = msg_queue().lock().unwrap_or_else(|e| e.into_inner());
    let pos = q.iter().position(|m| {
        (hwnd_filter == 0 || m.hwnd == hwnd_filter)
            && (msg_min == 0 && msg_max == 0 || (m.message >= msg_min && m.message <= msg_max))
    });
    let Some(idx) = pos else {
        return 0;
    };
    let msg = if (remove_flag & 1) != 0 {
        q.remove(idx).unwrap()
    } else {
        q[idx]
    };
    if !msg_out.is_null() {
        unsafe { msg_out.write(msg) };
    }
    1
}

extern "C" fn usr_translate_message(_msg: *const WinMsg) -> i32 {
    0 // No WM_KEYDOWN queued in headless message loop yet.
}

extern "C" fn usr_dispatch_message_a(msg: *const WinMsg) -> isize {
    if msg.is_null() {
        return 0;
    }
    let m = unsafe { *msg };
    let wnd_proc = windows()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&m.hwnd)
        .map(|s| s.wnd_proc)
        .unwrap_or(0);
    if wnd_proc == 0 {
        return 0;
    }
    let (rax, _) = hayt_rt::call_guest(
        wnd_proc,
        &[m.hwnd, u64::from(m.message), m.wparam as u64, m.lparam as u64],
        0,
    );
    rax as isize
}

pub fn imports() -> Vec<Import> {
    vec![
        Import { name: "RegisterClassExA", binding: Binding::Typed(usr_register_class_ex_a as *const c_void, "i>w") },
        Import { name: "CreateWindowExA", binding: Binding::Typed(usr_create_window_ex_a as *const c_void, "iiiiiiiiiiii>i") },
        Import { name: "ShowWindow", binding: Binding::Typed(usr_show_window as *const c_void, "ii>w") },
        Import { name: "DefWindowProcA", binding: Binding::Typed(usr_def_window_proc_a as *const c_void, "iiii>i") },
        Import { name: "PeekMessageA", binding: Binding::Typed(usr_peek_message_a as *const c_void, "iiiii>w") },
        Import { name: "TranslateMessage", binding: Binding::Typed(usr_translate_message as *const c_void, "i>w") },
        Import { name: "DispatchMessageA", binding: Binding::Typed(usr_dispatch_message_a as *const c_void, "i>i") },
    ]
}
