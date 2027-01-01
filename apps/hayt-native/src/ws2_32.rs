//! Real macOS ARM64 POSIX-backed implementations of `WS2_32.dll` (all 23 ordinal imports).
//!
//! Translates Windows x64 `sockaddr` (`u16 sa_family`) <-> macOS BSD `sockaddr`
//! (`u8 sa_len, u8 sa_family`) and Windows `fd_set` (`{ u32 count; u64 array[64] }`)
//! <-> POSIX `poll()`. Offline `gethostbyname` returns NULL + `WSAHOST_NOT_FOUND`.

#![allow(non_snake_case, clippy::missing_safety_doc)]

use core::ffi::{c_char, c_int, c_uint, c_void};
use std::cell::Cell;
use std::net::IpAddr;

use hayt_core::netrule;

use hayt_rt::{Binding, Import};

const SOCKET_ERROR: i32 = -1;
const INVALID_SOCKET: u64 = u64::MAX;
const AF_INET: u16 = 2;
const AF_INET6: u16 = 23; // Windows AF_INET6
const BSD_AF_INET6: u8 = 30; // macOS AF_INET6
const WSAHOST_NOT_FOUND: i32 = 11001;
const WSAEINVAL: i32 = 10022;
const WSAEADDRNOTAVAIL: i32 = 10049;
const WSAENETUNREACH: i32 = 10051;
const SOL_SOCKET_WIN: i32 = 0xffff;
const SOL_SOCKET_BSD: c_int = 0xffff;
const FIONBIO: u32 = 0x8004_667e;

thread_local! {
    static WSA_LAST_ERR: Cell<i32> = const { Cell::new(0) };
}

fn set_wsa_err(e: i32) {
    WSA_LAST_ERR.with(|c| c.set(e));
}

fn map_errno(e: i32) -> i32 {
    match e {
        35 => 10035, // EAGAIN -> WSAEWOULDBLOCK
        36 => 10036, // EINPROGRESS -> WSAEINPROGRESS
        48 => 10048, // EADDRINUSE -> WSAEADDRINUSE
        49 => 10049, // EADDRNOTAVAIL -> WSAEADDRNOTAVAIL
        54 => 10054, // ECONNRESET -> WSAECONNRESET
        60 => 10060, // ETIMEDOUT -> WSAETIMEDOUT
        61 => 10061, // ECONNREFUSED -> WSAECONNREFUSED
        _ => e,
    }
}

#[repr(C)]
struct PollFd {
    fd: c_int,
    events: i16,
    revents: i16,
}

const POLLIN: i16 = 0x0001;
const POLLOUT: i16 = 0x0004;
const POLLERR: i16 = 0x0008;

unsafe extern "C" {
    fn __error() -> *mut c_int;
    fn socket(domain: c_int, ty: c_int, proto: c_int) -> c_int;
    fn bind(fd: c_int, addr: *const u8, len: c_uint) -> c_int;
    fn listen(fd: c_int, backlog: c_int) -> c_int;
    fn accept(fd: c_int, addr: *mut u8, len: *mut c_uint) -> c_int;
    fn connect(fd: c_int, addr: *const u8, len: c_uint) -> c_int;
    fn close(fd: c_int) -> c_int;
    fn shutdown(fd: c_int, how: c_int) -> c_int;
    fn send(fd: c_int, buf: *const c_void, len: usize, flags: c_int) -> isize;
    fn sendto(fd: c_int, buf: *const c_void, len: usize, flags: c_int, addr: *const u8, addrlen: c_uint) -> isize;
    fn recv(fd: c_int, buf: *mut c_void, len: usize, flags: c_int) -> isize;
    fn recvfrom(fd: c_int, buf: *mut c_void, len: usize, flags: c_int, addr: *mut u8, addrlen: *mut c_uint) -> isize;
    fn getsockname(fd: c_int, addr: *mut u8, len: *mut c_uint) -> c_int;
    fn getsockopt(fd: c_int, level: c_int, opt: c_int, val: *mut c_void, len: *mut c_uint) -> c_int;
    fn setsockopt(fd: c_int, level: c_int, opt: c_int, val: *const c_void, len: c_uint) -> c_int;
    fn ioctl(fd: c_int, req: usize, ...) -> c_int;
    fn poll(fds: *mut PollFd, nfds: u32, timeout: c_int) -> c_int;
    fn gethostname(name: *mut c_char, len: usize) -> c_int;
}

fn last_host_errno() -> i32 {
    unsafe { *__error() }
}

/// Converts Windows `sockaddr` bytes into a macOS BSD `sockaddr` buffer.
fn win_to_bsd_sa(src: *const u8, len: i32) -> (Vec<u8>, c_uint) {
    if src.is_null() || len < 2 {
        return (vec![0u8; 16], 16);
    }
    let slice = unsafe { core::slice::from_raw_parts(src, len as usize) };
    let win_fam = u16::from_le_bytes([slice[0], slice[1]]);
    let bsd_fam = match win_fam {
        AF_INET => 2u8,
        AF_INET6 => BSD_AF_INET6,
        other => other as u8,
    };
    let mut out = slice.to_vec();
    out[0] = out.len() as u8; // sa_len
    out[1] = bsd_fam;         // sa_family
    let n = out.len() as c_uint;
    (out, n)
}

/// Converts a macOS BSD `sockaddr` buffer back to Windows `sockaddr` layout.
fn bsd_to_win_sa(bsd: &[u8], bsd_len: c_uint, dst: *mut u8, dst_len: *mut i32) {
    if dst.is_null() || dst_len.is_null() || bsd_len < 2 {
        return;
    }
    let cap = unsafe { *dst_len }.max(0) as usize;
    let copy_n = (bsd_len as usize).min(cap).min(bsd.len());
    let bsd_fam = bsd[1];
    let win_fam: u16 = match bsd_fam {
        2 => AF_INET,
        BSD_AF_INET6 => AF_INET6,
        other => u16::from(other),
    };
    let mut tmp = bsd[..copy_n].to_vec();
    if copy_n >= 2 {
        let fb = win_fam.to_le_bytes();
        tmp[0] = fb[0];
        tmp[1] = fb[1];
    }
    unsafe {
        core::ptr::copy_nonoverlapping(tmp.as_ptr(), dst, copy_n);
        dst_len.write(bsd_len as i32);
    }
}

/// Windows `fd_set` layout: `{ u32 fd_count; u64 fd_array[64]; }`.
#[repr(C)]
struct WinFdSet {
    fd_count: u32,
    _pad: u32,
    fd_array: [u64; 64],
}

#[repr(C)]
struct WinTimeval {
    tv_sec: i32,
    tv_usec: i32,
}

#[repr(C)]
struct WsaData {
    version: u16,
    high_version: u16,
    max_sockets: u16,
    max_udp_dg: u16,
    vendor_info: *mut c_char,
    description: [u8; 257],
    system_status: [u8; 129],
}

extern "C" fn ws_startup(req_ver: u16, data: *mut WsaData) -> i32 {
    if !data.is_null() {
        unsafe {
            core::ptr::write_bytes(data, 0, 1);
            (*data).version = req_ver;
            (*data).high_version = 0x0202;
            let desc = b"hayt-native ws2_32";
            core::ptr::copy_nonoverlapping(desc.as_ptr(), (&raw mut (*data).description).cast(), desc.len());
        }
    }
    0
}

extern "C" fn ws_get_last_error() -> i32 {
    WSA_LAST_ERR.with(Cell::get)
}

extern "C" fn ws_htons(v: u16) -> u16 {
    v.to_be()
}

extern "C" fn ws_inet_addr(cp: *const c_char) -> u32 {
    if cp.is_null() {
        return u32::MAX; // INADDR_NONE
    }
    let s = unsafe { std::ffi::CStr::from_ptr(cp) }.to_string_lossy();
    let parts: Vec<&str> = s.split('.').collect();
    if parts.len() != 4 {
        return u32::MAX;
    }
    let mut b = [0u8; 4];
    for (i, p) in parts.iter().enumerate() {
        let Ok(v) = p.parse::<u8>() else { return u32::MAX };
        b[i] = v;
    }
    u32::from_ne_bytes(b)
}

extern "C" fn ws_gethostname(name: *mut c_char, len: i32) -> i32 {
    if name.is_null() || len <= 0 {
        return SOCKET_ERROR;
    }
    let r = unsafe { gethostname(name, len as usize) };
    if r != 0 {
        set_wsa_err(map_errno(last_host_errno()));
        SOCKET_ERROR
    } else {
        0
    }
}

extern "C" fn ws_gethostbyname(_name: *const c_char) -> *mut c_void {
    // Offline: no DNS server.
    set_wsa_err(WSAHOST_NOT_FOUND);
    core::ptr::null_mut()
}

extern "C" fn ws_socket(af: i32, ty: i32, proto: i32) -> u64 {
    let bsd_af = if af == i32::from(AF_INET6) { i32::from(BSD_AF_INET6) } else { af };
    let fd = unsafe { socket(bsd_af, ty, proto) };
    if fd < 0 {
        set_wsa_err(map_errno(last_host_errno()));
        INVALID_SOCKET
    } else {
        fd as u64
    }
}

// A title reaches loopback only, by the rule normal Hayt applies (`hayt_core::netrule`), with the same errors.

/// The address in a Windows `sockaddr_in` or `sockaddr_in6` of `len` bytes.
fn win_ip(addr: *const u8, len: i32) -> Option<IpAddr> {
    let len = usize::try_from(len).ok()?;
    if addr.is_null() || len < 4 {
        return None;
    }
    // SAFETY: the title passes `len` readable bytes.
    let b = unsafe { core::slice::from_raw_parts(addr, len) };
    match u16::from_le_bytes([b[0], b[1]]) {
        AF_INET if len >= 16 => Some(<[u8; 4]>::try_from(&b[4..8]).ok()?.into()),
        AF_INET6 if len >= 28 => Some(<[u8; 16]>::try_from(&b[8..24]).ok()?.into()),
        _ => None,
    }
}

/// True for a loopback destination; otherwise sets `WSAENETUNREACH`, before anything reaches the system.
fn reachable(addr: *const u8, len: i32) -> bool {
    let ok = win_ip(addr, len).is_some_and(netrule::loopback);
    if !ok {
        set_wsa_err(WSAENETUNREACH);
    }
    ok
}

/// A connection-oriented socket, whose sends go to the peer `connect` vetted.
fn is_stream(s: u64) -> bool {
    const SO_TYPE: c_int = 0x1008;
    const SOCK_STREAM: c_int = 1;
    let (mut kind, mut len): (c_int, c_uint) = (0, 4);
    // SAFETY: an int and its size.
    let r = unsafe { getsockopt(s as c_int, SOL_SOCKET_BSD, SO_TYPE, (&raw mut kind).cast(), &mut len) };
    r == 0 && kind == SOCK_STREAM
}

extern "C" fn ws_bind(s: u64, addr: *const u8, len: i32) -> i32 {
    let ip = win_ip(addr, len);
    let local = ip.and_then(netrule::narrowed_bind);
    if local.is_none() && !ip.is_some_and(netrule::loopback) {
        set_wsa_err(WSAEADDRNOTAVAIL);
        return SOCKET_ERROR;
    }
    let (mut bsd, n) = win_to_bsd_sa(addr, len);
    // All interfaces become loopback, so nothing on the network can connect in.
    match local {
        Some(IpAddr::V4(ip)) => bsd[4..8].copy_from_slice(&ip.octets()),
        Some(IpAddr::V6(ip)) => bsd[8..24].copy_from_slice(&ip.octets()),
        None => {}
    }
    // SAFETY: a BSD sockaddr of `n` bytes.
    let r = unsafe { bind(s as c_int, bsd.as_ptr(), n) };
    if r < 0 { set_wsa_err(map_errno(last_host_errno())); SOCKET_ERROR } else { 0 }
}

extern "C" fn ws_listen(s: u64, backlog: i32) -> i32 {
    // The system would listen on every interface from an unbound socket; Windows refuses one.
    let mut name = [0u8; 128];
    let mut name_len: c_uint = 128;
    // SAFETY: a buffer of `name_len` bytes.
    let named = unsafe { getsockname(s as c_int, name.as_mut_ptr(), &mut name_len) };
    if named == 0 && name[2] == 0 && name[3] == 0 {
        set_wsa_err(WSAEINVAL);
        return SOCKET_ERROR;
    }
    let r = unsafe { listen(s as c_int, backlog) };
    if r < 0 { set_wsa_err(map_errno(last_host_errno())); SOCKET_ERROR } else { 0 }
}

extern "C" fn ws_accept(s: u64, addr: *mut u8, len: *mut i32) -> u64 {
    let mut bsd = [0u8; 128];
    let mut bsd_len: c_uint = 128;
    let fd = unsafe { accept(s as c_int, bsd.as_mut_ptr(), &mut bsd_len) };
    if fd < 0 {
        set_wsa_err(map_errno(last_host_errno()));
        return INVALID_SOCKET;
    }
    bsd_to_win_sa(&bsd, bsd_len, addr, len);
    fd as u64
}

extern "C" fn ws_connect(s: u64, addr: *const u8, len: i32) -> i32 {
    if !reachable(addr, len) {
        return SOCKET_ERROR;
    }
    let (bsd, n) = win_to_bsd_sa(addr, len);
    let r = unsafe { connect(s as c_int, bsd.as_ptr(), n) };
    if r < 0 { set_wsa_err(map_errno(last_host_errno())); SOCKET_ERROR } else { 0 }
}

extern "C" fn ws_closesocket(s: u64) -> i32 {
    let r = unsafe { close(s as c_int) };
    if r < 0 { set_wsa_err(map_errno(last_host_errno())); SOCKET_ERROR } else { 0 }
}

extern "C" fn ws_shutdown(s: u64, how: i32) -> i32 {
    let r = unsafe { shutdown(s as c_int, how) };
    if r < 0 { set_wsa_err(map_errno(last_host_errno())); SOCKET_ERROR } else { 0 }
}

extern "C" fn ws_send(s: u64, buf: *const c_void, len: i32, flags: i32) -> i32 {
    let r = unsafe { send(s as c_int, buf, len.max(0) as usize, flags) };
    if r < 0 { set_wsa_err(map_errno(last_host_errno())); SOCKET_ERROR } else { r as i32 }
}

extern "C" fn ws_sendto(s: u64, buf: *const c_void, len: i32, flags: i32, to: *const u8, tolen: i32) -> i32 {
    if !to.is_null() && !is_stream(s) && !reachable(to, tolen) {
        return SOCKET_ERROR;
    }
    let (bsd, n) = win_to_bsd_sa(to, tolen);
    let to_ptr = if to.is_null() { core::ptr::null() } else { bsd.as_ptr() };
    let n = if to.is_null() { 0 } else { n };
    let r = unsafe { sendto(s as c_int, buf, len.max(0) as usize, flags, to_ptr, n) };
    if r < 0 { set_wsa_err(map_errno(last_host_errno())); SOCKET_ERROR } else { r as i32 }
}

extern "C" fn ws_recv(s: u64, buf: *mut c_void, len: i32, flags: i32) -> i32 {
    let r = unsafe { recv(s as c_int, buf, len.max(0) as usize, flags) };
    if r < 0 { set_wsa_err(map_errno(last_host_errno())); SOCKET_ERROR } else { r as i32 }
}

extern "C" fn ws_recvfrom(s: u64, buf: *mut c_void, len: i32, flags: i32, from: *mut u8, fromlen: *mut i32) -> i32 {
    let mut bsd = [0u8; 128];
    let mut bsd_len: c_uint = 128;
    let r = unsafe { recvfrom(s as c_int, buf, len.max(0) as usize, flags, bsd.as_mut_ptr(), &mut bsd_len) };
    if r < 0 {
        set_wsa_err(map_errno(last_host_errno()));
        return SOCKET_ERROR;
    }
    bsd_to_win_sa(&bsd, bsd_len, from, fromlen);
    r as i32
}

extern "C" fn ws_getsockname(s: u64, addr: *mut u8, len: *mut i32) -> i32 {
    let mut bsd = [0u8; 128];
    let mut bsd_len: c_uint = 128;
    let r = unsafe { getsockname(s as c_int, bsd.as_mut_ptr(), &mut bsd_len) };
    if r < 0 {
        set_wsa_err(map_errno(last_host_errno()));
        return SOCKET_ERROR;
    }
    bsd_to_win_sa(&bsd, bsd_len, addr, len);
    0
}

extern "C" fn ws_getsockopt(s: u64, level: i32, opt: i32, val: *mut c_void, len: *mut i32) -> i32 {
    let bsd_level = if level == SOL_SOCKET_WIN { SOL_SOCKET_BSD } else { level };
    let mut clen = if len.is_null() { 0 } else { (unsafe { *len }) as c_uint };
    let r = unsafe { getsockopt(s as c_int, bsd_level, opt, val, &mut clen) };
    if !len.is_null() { unsafe { len.write(clen as i32) }; }
    if r < 0 { set_wsa_err(map_errno(last_host_errno())); SOCKET_ERROR } else { 0 }
}

extern "C" fn ws_setsockopt(s: u64, level: i32, opt: i32, val: *const c_void, len: i32) -> i32 {
    let bsd_level = if level == SOL_SOCKET_WIN { SOL_SOCKET_BSD } else { level };
    let r = unsafe { setsockopt(s as c_int, bsd_level, opt, val, len.max(0) as c_uint) };
    if r < 0 { set_wsa_err(map_errno(last_host_errno())); SOCKET_ERROR } else { 0 }
}

extern "C" fn ws_ioctlsocket(s: u64, cmd: u32, argp: *mut u32) -> i32 {
    if cmd == FIONBIO && !argp.is_null() {
        let mut nb: c_int = unsafe { *argp } as c_int;
        let r = unsafe { ioctl(s as c_int, 0x8004_667eusize, &mut nb) };
        if r < 0 { set_wsa_err(map_errno(last_host_errno())); SOCKET_ERROR } else { 0 }
    } else {
        SOCKET_ERROR
    }
}

extern "C" fn ws_fd_isset(fd: u64, set: *const WinFdSet) -> i32 {
    if set.is_null() { return 0; }
    let s = unsafe { &*set };
    let n = (s.fd_count as usize).min(64);
    i32::from(s.fd_array[..n].contains(&fd))
}

extern "C" fn ws_select(
    _nfds: i32,
    readfds: *mut WinFdSet,
    writefds: *mut WinFdSet,
    exceptfds: *mut WinFdSet,
    timeout: *const WinTimeval,
) -> i32 {
    let mut pfds = Vec::new();
    let collect = |set: *const WinFdSet, ev: i16, out: &mut Vec<PollFd>| {
        if set.is_null() { return; }
        let s = unsafe { &*set };
        let n = (s.fd_count as usize).min(64);
        for &sock in &s.fd_array[..n] {
            out.push(PollFd { fd: sock as c_int, events: ev, revents: 0 });
        }
    };
    collect(readfds, POLLIN, &mut pfds);
    let r_end = pfds.len();
    collect(writefds, POLLOUT, &mut pfds);
    let w_end = pfds.len();
    collect(exceptfds, POLLERR, &mut pfds);

    let ms = if timeout.is_null() {
        -1
    } else {
        let tv = unsafe { &*timeout };
        (tv.tv_sec.saturating_mul(1000)).saturating_add(tv.tv_usec / 1000)
    };
    let ret = if pfds.is_empty() {
        0
    } else {
        unsafe { poll(pfds.as_mut_ptr(), pfds.len() as u32, ms) }
    };
    if ret < 0 {
        set_wsa_err(map_errno(last_host_errno()));
        return SOCKET_ERROR;
    }
    let write_back = |set: *mut WinFdSet, slice: &[PollFd], mask: i16| {
        if set.is_null() { return; }
        let mut count = 0u32;
        for p in slice {
            if (p.revents & mask) != 0 && (count as usize) < 64 {
                unsafe { (*set).fd_array[count as usize] = p.fd as u64 };
                count += 1;
            }
        }
        unsafe { (*set).fd_count = count };
    };
    write_back(readfds, &pfds[..r_end], POLLIN | POLLERR);
    write_back(writefds, &pfds[r_end..w_end], POLLOUT);
    write_back(exceptfds, &pfds[w_end..], POLLERR);
    ret
}

pub fn imports() -> Vec<Import> {
    vec![
        Import { name: "accept", binding: Binding::Typed(ws_accept as *const c_void, "iii>i") },
        Import { name: "bind", binding: Binding::Typed(ws_bind as *const c_void, "iii>w") },
        Import { name: "closesocket", binding: Binding::Typed(ws_closesocket as *const c_void, "i>w") },
        Import { name: "connect", binding: Binding::Typed(ws_connect as *const c_void, "iii>w") },
        Import { name: "getsockname", binding: Binding::Typed(ws_getsockname as *const c_void, "iii>w") },
        Import { name: "getsockopt", binding: Binding::Typed(ws_getsockopt as *const c_void, "iiiii>w") },
        Import { name: "htons", binding: Binding::Typed(ws_htons as *const c_void, "i>w") },
        Import { name: "ioctlsocket", binding: Binding::Typed(ws_ioctlsocket as *const c_void, "iii>w") },
        Import { name: "inet_addr", binding: Binding::Typed(ws_inet_addr as *const c_void, "i>w") },
        Import { name: "listen", binding: Binding::Typed(ws_listen as *const c_void, "ii>w") },
        Import { name: "recv", binding: Binding::Typed(ws_recv as *const c_void, "iiii>w") },
        Import { name: "recvfrom", binding: Binding::Typed(ws_recvfrom as *const c_void, "iiiiii>w") },
        Import { name: "select", binding: Binding::Typed(ws_select as *const c_void, "iiiii>w") },
        Import { name: "send", binding: Binding::Typed(ws_send as *const c_void, "iiii>w") },
        Import { name: "sendto", binding: Binding::Typed(ws_sendto as *const c_void, "iiiiii>w") },
        Import { name: "setsockopt", binding: Binding::Typed(ws_setsockopt as *const c_void, "iiiii>w") },
        Import { name: "shutdown", binding: Binding::Typed(ws_shutdown as *const c_void, "ii>w") },
        Import { name: "socket", binding: Binding::Typed(ws_socket as *const c_void, "iii>i") },
        Import { name: "gethostbyname", binding: Binding::Typed(ws_gethostbyname as *const c_void, "i>i") },
        Import { name: "gethostname", binding: Binding::Typed(ws_gethostname as *const c_void, "ii>w") },
        Import { name: "WSAGetLastError", binding: Binding::Typed(ws_get_last_error as *const c_void, ">w") },
        Import { name: "WSAStartup", binding: Binding::Typed(ws_startup as *const c_void, "ii>w") },
        Import { name: "__WSAFDIsSet", binding: Binding::Typed(ws_fd_isset as *const c_void, "ii>w") },
    ]
}
