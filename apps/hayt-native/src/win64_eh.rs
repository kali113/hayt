//! Real macOS ARM64 implementation of Windows x64 structured exception unwinding:
//! - `RtlVirtualUnwind`: full Microsoft x64 `UNWIND_INFO` opcode decoder
//!   (PUSH_NONVOL, ALLOC_LARGE/SMALL, SET_FPREG, SAVE_NONVOL(_FAR),
//!    SAVE_XMM128(_FAR), PUSH_MACHFRAME, CHAININFO, EHANDLER/UHANDLER).
//! - `RtlUnwind` / `RtlUnwindEx`: walks frames using `RtlLookupFunctionEntry` +
//!   `RtlVirtualUnwind` invoking unwind handlers via `hayt_rt::call_guest`.
//! - `RaiseException`: captures live guest `hayt_rt::Cpu` context, builds
//!   `EXCEPTION_RECORD`, and dispatches through frame handlers.

#![allow(non_snake_case, clippy::missing_safety_doc)]

use core::ffi::{c_char, c_void};
use std::cell::RefCell;
use std::ffi::CStr;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use hayt_rt::{Binding, Cpu, Import, reg};

const UNW_FLAG_EHANDLER: u8 = 0x01;
const UNW_FLAG_UHANDLER: u8 = 0x02;
const UNW_FLAG_CHAININFO: u8 = 0x04;
const EXCEPTION_UNWINDING: u32 = 0x02;
const EXCEPTION_EXIT_UNWIND: u32 = 0x04;
const STATUS_UNWIND_CONSOLIDATE: u32 = 0x8000_0029;
const EXCEPTION_TARGET_UNWIND: u32 = 0x20;

// Win64 CONTEXT offsets (1232 bytes).
const CTX_RAX: usize = 0x78; // integer register `i` is at 0x78 + i * 8
const CTX_RSP: usize = 0x98;
const CTX_RIP: usize = 0xf8;
const CTX_XMM0: usize = 0x1a0;

#[repr(C)]
struct RuntimeFunction {
    begin_addr: u32,
    end_addr: u32,
    unwind_data: u32,
}

#[repr(C)]
struct ExceptionRecord {
    exception_code: u32,
    exception_flags: u32,
    exception_record: *mut ExceptionRecord,
    exception_address: u64,
    number_parameters: u32,
    _pad: u32,
    exception_information: [u64; 15],
}

#[repr(C)]
struct DispatcherContext {
    control_pc: u64,
    image_base: u64,
    function_entry: *const RuntimeFunction,
    establisher_frame: u64,
    target_ip: u64,
    context_record: *mut u8,
    language_handler: u64,
    handler_data: *mut u8,
    history_table: *mut c_void,
    scope_index: u32,
    fill0: u32,
}

type Context = [u8; 1232];

// What Windows finds on the stack itself and our walk cannot, because a handler or a catch block runs as a
// fresh callback: where the exceptions in flight were raised, and the frame each running catch block belongs to.
// Entries are dropped by stack depth, since `hayt_rt::resume` skips the host frames that pushed them.
std::thread_local! {
    static RAISED: RefCell<Vec<Context>> = const { RefCell::new(Vec::new()) };
    static CATCHING: RefCell<Vec<Context>> = const { RefCell::new(Vec::new()) };
}

fn ctx_u64(ctx: &Context, offset: usize) -> u64 {
    let mut bytes = [0u8; 8];
    bytes.copy_from_slice(&ctx[offset..offset + 8]);
    u64::from_le_bytes(bytes)
}

/// A function with no unwind data is a leaf: it has no frame, and its return address is on top of the stack.
fn leave_leaf(ctx: &mut Context) -> bool {
    let (pc, rsp) = (ctx_u64(ctx, CTX_RIP), ctx_u64(ctx, CTX_RSP));
    if hayt_rt::image_containing(pc).is_none() {
        return false;
    }
    // SAFETY: the stack of the frame being walked.
    let ret = unsafe { read_u64(rsp) };
    ctx[CTX_RIP..CTX_RIP + 8].copy_from_slice(&ret.to_le_bytes());
    ctx[CTX_RSP..CTX_RSP + 8].copy_from_slice(&rsp.wrapping_add(8).to_le_bytes());
    true
}

/// The frame to go on with when a walk reaches the bottom of a callback: the one whose catch block is running.
fn frame_below_callback(ctx: &mut Context, seen: &mut usize) -> bool {
    CATCHING.with_borrow(|catching| {
        let Some(parent) = catching.len().checked_sub(*seen + 1).map(|i| &catching[i]) else { return false };
        *seen += 1;
        *ctx = *parent;
        true
    })
}

unsafe fn read_ctx_gpr(ctx: *const u8, idx: usize) -> u64 {
    unsafe { (ctx.add(CTX_RAX + idx * 8) as *const u64).read_unaligned() }
}
unsafe fn write_ctx_gpr(ctx: *mut u8, idx: usize, val: u64) {
    unsafe { (ctx.add(CTX_RAX + idx * 8) as *mut u64).write_unaligned(val) };
}
unsafe fn read_u64(addr: u64) -> u64 {
    unsafe { (addr as *const u64).read_unaligned() }
}

extern "C" fn rtl_virtual_unwind(
    handler_type: u32,
    image_base: u64,
    control_pc: u64,
    rf: *const RuntimeFunction,
    ctx: *mut u8,
    handler_data_out: *mut *mut u8,
    establisher_frame_out: *mut u64,
    _context_pointers: *mut c_void,
) -> u64 {
    if rf.is_null() || ctx.is_null() || image_base == 0 {
        return 0;
    }
    let rf_ref = unsafe { &*rf };
    let mut unwind_rva = rf_ref.unwind_data as usize;
    let mut flags: u8 = 0;
    let mut handler_va: u64 = 0;
    let mut handler_data: *mut u8 = core::ptr::null_mut();

    let mut rsp = unsafe { read_ctx_gpr(ctx, 4) };
    let mut establisher_frame = rsp;
    let mut first = true;

    // Follow UNW_FLAG_CHAININFO links.
    for _ in 0..8 {
        if (unwind_rva & 1) != 0 {
            unwind_rva &= !1;
        }
        let ui = unsafe { (image_base as *const u8).add(unwind_rva) };
        let ver_flags = unsafe { *ui };
        let _prolog_size = unsafe { *ui.add(1) };
        let count_codes = unsafe { *ui.add(2) } as usize;
        let frame_reg_off = unsafe { *ui.add(3) };
        let cur_flags = ver_flags >> 3;
        if first {
            flags = cur_flags;
            first = false;
            let frame_reg = (frame_reg_off & 0x0f) as usize;
            let frame_off = ((frame_reg_off >> 4) as u64) * 16;
            if frame_reg != 0 {
                establisher_frame = unsafe { read_ctx_gpr(ctx, frame_reg) }.wrapping_sub(frame_off);
            }
        }
        let codes = unsafe { ui.add(4) as *const u16 };
        let mut i = 0usize;
        while i < count_codes {
            let cw = unsafe { codes.add(i).read_unaligned() };
            let op = ((cw >> 8) & 0x0f) as u8;
            let info = ((cw >> 12) & 0x0f) as usize;
            i += 1;
            match op {
                0 => {
                    // UWOP_PUSH_NONVOL
                    let val = unsafe { read_u64(rsp) };
                    unsafe { write_ctx_gpr(ctx, info, val) };
                    rsp = rsp.wrapping_add(8);
                }
                1 => {
                    // UWOP_ALLOC_LARGE
                    let sz = if info == 0 {
                        let w = unsafe { codes.add(i).read_unaligned() } as u64;
                        i += 1;
                        w * 8
                    } else {
                        let lo = unsafe { codes.add(i).read_unaligned() } as u64;
                        let hi = unsafe { codes.add(i + 1).read_unaligned() } as u64;
                        i += 2;
                        lo | (hi << 16)
                    };
                    rsp = rsp.wrapping_add(sz);
                }
                2 => {
                    // UWOP_ALLOC_SMALL
                    rsp = rsp.wrapping_add((info as u64) * 8 + 8);
                }
                3 => {
                    // UWOP_SET_FPREG
                    let frame_reg = (frame_reg_off & 0x0f) as usize;
                    let frame_off = ((frame_reg_off >> 4) as u64) * 16;
                    rsp = unsafe { read_ctx_gpr(ctx, frame_reg) }.wrapping_sub(frame_off);
                }
                4 => {
                    // UWOP_SAVE_NONVOL
                    let off = (unsafe { codes.add(i).read_unaligned() } as u64) * 8;
                    i += 1;
                    let val = unsafe { read_u64(establisher_frame.wrapping_add(off)) };
                    unsafe { write_ctx_gpr(ctx, info, val) };
                }
                5 => {
                    // UWOP_SAVE_NONVOL_FAR
                    let lo = unsafe { codes.add(i).read_unaligned() } as u64;
                    let hi = unsafe { codes.add(i + 1).read_unaligned() } as u64;
                    i += 2;
                    let val = unsafe { read_u64(establisher_frame.wrapping_add(lo | (hi << 16))) };
                    unsafe { write_ctx_gpr(ctx, info, val) };
                }
                8 => {
                    // UWOP_SAVE_XMM128
                    let off = (unsafe { codes.add(i).read_unaligned() } as u64) * 16;
                    i += 1;
                    unsafe {
                        let src = establisher_frame.wrapping_add(off) as *const u8;
                        core::ptr::copy_nonoverlapping(src, ctx.add(CTX_XMM0 + info * 16), 16);
                    }
                }
                9 => {
                    // UWOP_SAVE_XMM128_FAR
                    let lo = unsafe { codes.add(i).read_unaligned() } as u64;
                    let hi = unsafe { codes.add(i + 1).read_unaligned() } as u64;
                    i += 2;
                    unsafe {
                        let src = establisher_frame.wrapping_add(lo | (hi << 16)) as *const u8;
                        core::ptr::copy_nonoverlapping(src, ctx.add(CTX_XMM0 + info * 16), 16);
                    }
                }
                10 => {
                    // UWOP_PUSH_MACHFRAME
                    let off = if info != 0 { 8u64 } else { 0u64 };
                    let rip = unsafe { read_u64(rsp.wrapping_add(off)) };
                    let next_rsp = unsafe { read_u64(rsp.wrapping_add(off + 24)) };
                    unsafe {
                        (ctx.add(CTX_RIP) as *mut u64).write_unaligned(rip);
                        write_ctx_gpr(ctx, 4, next_rsp);
                    }
                    rsp = next_rsp;
                }
                _ => {}
            }
        }
        let aligned_codes = (count_codes + 1) & !1;
        let tail = unsafe { ui.add(4 + aligned_codes * 2) };
        if (cur_flags & UNW_FLAG_CHAININFO) != 0 {
            let chained = unsafe { &*(tail as *const RuntimeFunction) };
            unwind_rva = chained.unwind_data as usize;
            continue;
        }
        if handler_va == 0
            && (((handler_type as u8 & UNW_FLAG_EHANDLER) != 0 && (cur_flags & UNW_FLAG_EHANDLER) != 0)
                || ((handler_type as u8 & UNW_FLAG_UHANDLER) != 0
                    && (cur_flags & UNW_FLAG_UHANDLER) != 0))
        {
            let h_rva = unsafe { (tail as *const u32).read_unaligned() } as u64;
            if h_rva != 0 {
                handler_va = image_base.wrapping_add(h_rva);
                handler_data = unsafe { tail.add(4) as *mut u8 };
            }
        }
        break;
    }

    let _ = flags;
    let _ = control_pc;
    // Pop return address into Rip.
    let ret_ip = unsafe { read_u64(rsp) };
    unsafe {
        (ctx.add(CTX_RIP) as *mut u64).write_unaligned(ret_ip);
        (ctx.add(CTX_RSP) as *mut u64).write_unaligned(rsp.wrapping_add(8));
    }
    if !establisher_frame_out.is_null() {
        unsafe { establisher_frame_out.write(establisher_frame) };
    }
    if !handler_data_out.is_null() {
        unsafe { handler_data_out.write(handler_data) };
    }
    handler_va
}

extern "C" fn lookup_rf(pc: u64, base_out: *mut u64) -> *const RuntimeFunction {
    let Some(base) = hayt_rt::image_containing(pc) else {
        if !base_out.is_null() { unsafe { base_out.write(0) }; }
        return core::ptr::null();
    };
    let img = base as *const u8;
    if unsafe { (img as *const u16).read_unaligned() } != 0x5A4D {
        return core::ptr::null();
    }
    let pe_off = unsafe { (img.add(0x3c) as *const u32).read_unaligned() } as usize;
    let opt = unsafe { img.add(pe_off + 24) };
    let exc_rva = unsafe { (opt.add(112 + 3 * 8) as *const u32).read_unaligned() } as usize;
    let exc_sz = unsafe { (opt.add(112 + 3 * 8 + 4) as *const u32).read_unaligned() } as usize;
    if exc_rva == 0 || exc_sz < 12 {
        return core::ptr::null();
    }
    let rva = (pc - base as u64) as u32;
    let count = exc_sz / core::mem::size_of::<RuntimeFunction>();
    let table = unsafe { img.add(exc_rva) as *const RuntimeFunction };
    for i in 0..count {
        let rf = unsafe { &*table.add(i) };
        if rva >= rf.begin_addr && rva < rf.end_addr {
            if !base_out.is_null() { unsafe { base_out.write(base as u64) }; }
            return rf as *const RuntimeFunction;
        }
    }
    core::ptr::null()
}

extern "C" fn rtl_unwind_ex(
    target_frame: u64,
    target_ip: u64,
    exc_rec: *mut ExceptionRecord,
    return_val: u64,
    ctx: *mut u8,
    history: *mut c_void,
) {
    if ctx.is_null() {
        return;
    }
    let mut rec = if !exc_rec.is_null() {
        unsafe { core::ptr::read(exc_rec) }
    } else {
        ExceptionRecord {
            exception_code: 0xC000_0027, // STATUS_UNWIND
            exception_flags: EXCEPTION_UNWINDING,
            exception_record: core::ptr::null_mut(),
            exception_address: 0,
            number_parameters: 0,
            _pad: 0,
            exception_information: [0; 15],
        }
    };
    rec.exception_flags |= EXCEPTION_UNWINDING
        | if target_frame == 0 { EXCEPTION_EXIT_UNWIND } else { 0 };
    unsafe { write_ctx_gpr(ctx, 0, return_val) };

    let is_consolidate = rec.exception_code == STATUS_UNWIND_CONSOLIDATE;
    // The walk starts where the exception was raised, not at `ctx`, which is only a buffer for it: the frames
    // between the raise and the target have locals to destroy.
    let mut walk: Context = RAISED.with_borrow(|raised| raised.last().copied()).unwrap_or_else(|| {
        let mut current = [0u8; 1232];
        // SAFETY: `ctx` is the caller's CONTEXT.
        unsafe { core::ptr::copy_nonoverlapping(ctx, current.as_mut_ptr(), 1232) };
        current
    });
    let mut below = 0;
    let mut matched = false;
    for _ in 0..4096 {
        let pc = ctx_u64(&walk, CTX_RIP);
        let mut base = 0u64;
        let rf = lookup_rf(pc, &mut base);
        if rf.is_null() {
            if leave_leaf(&mut walk) || frame_below_callback(&mut walk, &mut below) {
                continue;
            }
            break;
        }
        let mut next_ctx = walk;
        let mut hdata: *mut u8 = core::ptr::null_mut();
        let mut est: u64 = 0;
        let handler = rtl_virtual_unwind(
            UNW_FLAG_UHANDLER.into(),
            base,
            pc,
            rf,
            next_ctx.as_mut_ptr(),
            &mut hdata,
            &mut est,
            core::ptr::null_mut(),
        );
        matched = target_frame != 0 && est == target_frame;
        if matched {
            rec.exception_flags |= EXCEPTION_TARGET_UNWIND;
            // SAFETY: `ctx` takes the target frame's registers.
            unsafe { core::ptr::copy_nonoverlapping(walk.as_ptr(), ctx, 1232) };
            unsafe { write_ctx_gpr(ctx, 0, return_val) };
        }
        if handler != 0 {
            let mut dc = DispatcherContext {
                control_pc: pc,
                image_base: base,
                function_entry: rf,
                establisher_frame: est,
                target_ip,
                context_record: walk.as_mut_ptr(),
                language_handler: handler,
                handler_data: hdata,
                history_table: history,
                scope_index: 0,
                fill0: 0,
            };
            let _ = hayt_rt::call_guest(
                handler,
                &[(&raw mut rec) as u64, est, walk.as_mut_ptr() as u64, (&raw mut dc) as u64],
                0,
            );
        }
        if matched {
            break;
        }
        walk = next_ctx;
    }
    if matched {
        // SAFETY: `ctx` holds the target frame's registers, copied above.
        let mut target: Context = unsafe { core::ptr::read_unaligned(ctx.cast()) };
        let rsp = ctx_u64(&target, CTX_RSP);
        let resume_ip = if is_consolidate
            && rec.number_parameters >= 1
            && rec.exception_information[0] != 0
        {
            let cb = rec.exception_information[0];
            CATCHING.with_borrow_mut(|catching| catching.push(target));
            let (cont_ip, _) = hayt_rt::call_guest(cb, &[(&raw mut rec) as u64], 0);
            cont_ip
        } else {
            target_ip
        };
        if resume_ip != 0 {
            // Everything raised or caught below the target frame is over.
            CATCHING.with_borrow_mut(|c| c.retain(|f| ctx_u64(f, CTX_RSP) > rsp));
            RAISED.with_borrow_mut(|r| r.retain(|f| ctx_u64(f, CTX_RSP) > rsp));
            target[CTX_RAX..CTX_RAX + 8].copy_from_slice(&return_val.to_le_bytes());
            let mut gprs = [0u64; 16];
            for (i, slot) in gprs.iter_mut().enumerate() {
                *slot = ctx_u64(&target, CTX_RAX + i * 8);
            }
            let mut xmm = [[0u8; 16]; 16];
            for (i, slot) in xmm.iter_mut().enumerate() {
                slot.copy_from_slice(&target[CTX_XMM0 + i * 16..CTX_XMM0 + i * 16 + 16]);
            }
            // SAFETY: the address is a landing pad of the target frame's function, which is still live.
            unsafe { hayt_rt::resume(&gprs, &xmm, resume_ip, 0) };
        }
    }
}

extern "C" fn rtl_unwind(
    target_frame: u64,
    target_ip: u64,
    exc_rec: *mut ExceptionRecord,
    return_val: u64,
) {
    let mut ctx = [0u8; 1232];
    rtl_unwind_ex(target_frame, target_ip, exc_rec, return_val, ctx.as_mut_ptr(), core::ptr::null_mut());
}

unsafe extern "C" fn win32_raise_exception(cpu: *mut Cpu) {
    let c = unsafe { &mut *cpu };
    let code = c.r[reg::RCX] as u32;
    let flags = c.r[reg::RDX] as u32;
    let nparams = (c.r[reg::R8] as u32).min(15);
    let args_ptr = c.r[reg::R9] as *const u64;
    let rsp = c.r[reg::RSP];
    let ret_ip = unsafe { read_u64(rsp) };

    let mut rec = ExceptionRecord {
        exception_code: code,
        exception_flags: flags,
        exception_record: core::ptr::null_mut(),
        exception_address: ret_ip,
        number_parameters: nparams,
        _pad: 0,
        exception_information: [0; 15],
    };
    if !args_ptr.is_null() && nparams > 0 {
        for i in 0..nparams as usize {
            rec.exception_information[i] = unsafe { args_ptr.add(i).read_unaligned() };
        }
    }
    let mut ctx = context_of(c);
    unsafe {
        (ctx.as_mut_ptr().add(CTX_RSP) as *mut u64).write_unaligned(rsp.wrapping_add(8));
        (ctx.as_mut_ptr().add(CTX_RIP) as *mut u64).write_unaligned(ret_ip);
    }

    // SAFETY: `ctx` describes the guest call being served.
    if dispatch(&mut rec, ctx) {
        // The runtime pops the return address after a raw handler.
        return;
    }
    eprintln!("hayt-native: unhandled guest exception {code:#010x} at {ret_ip:#x}");
    std::process::abort();
}

static VECTORED: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
static NEXT_VECTORED: AtomicU64 = AtomicU64::new(1);

extern "C" fn add_vectored_exception_handler(first: u32, handler: u64) -> u64 {
    if handler == 0 {
        return 0;
    }
    let id = NEXT_VECTORED.fetch_add(1, Ordering::Relaxed);
    let mut list = VECTORED.lock().unwrap_or_else(|e| e.into_inner());
    let at = if first != 0 { 0 } else { list.len() };
    list.insert(at, (id, handler));
    id
}

extern "C" fn remove_vectored_exception_handler(id: u64) -> u32 {
    let mut list = VECTORED.lock().unwrap_or_else(|e| e.into_inner());
    let before = list.len();
    list.retain(|h| h.0 != id);
    u32::from(list.len() != before)
}

/// What `KiUserExceptionDispatcher` does: the vectored handlers, the frames' language handlers, then the
/// unhandled-exception filter. `true` if one of them continues execution; an `__except` or a `catch` that takes
/// the exception does not return here.
fn dispatch(rec: &mut ExceptionRecord, mut ctx: Context) -> bool {
    // `EXCEPTION_POINTERS`; a handler may change the context it continues with.
    let mut continued = ctx;
    let pointers = [(&raw mut *rec) as u64, continued.as_mut_ptr() as u64];
    let filter = |f: u64| hayt_rt::call_guest(f, &[pointers.as_ptr() as u64], 0).0 as i32;
    // A later raise at or above this depth replaces what an earlier one left.
    let depth = ctx_u64(&ctx, CTX_RSP);
    RAISED.with_borrow_mut(|raised| {
        raised.retain(|f| ctx_u64(f, CTX_RSP) != depth);
        raised.push(ctx);
    });
    let done = |continued: &Context| {
        RAISED.with_borrow_mut(Vec::pop);
        CONTINUE.set(Some(*continued));
        true
    };

    let vectored: Vec<u64> = VECTORED.lock().unwrap_or_else(|e| e.into_inner()).iter().map(|h| h.1).collect();
    for handler in vectored {
        if filter(handler) < 0 {
            return done(&continued);
        }
    }

    let mut below = 0;
    for _ in 0..4096 {
        let pc = ctx_u64(&ctx, CTX_RIP);
        let mut base = 0u64;
        let rf = lookup_rf(pc, &mut base);
        if rf.is_null() {
            if leave_leaf(&mut ctx) || frame_below_callback(&mut ctx, &mut below) {
                continue;
            }
            break;
        }
        let mut next_ctx = ctx;
        let mut hdata: *mut u8 = core::ptr::null_mut();
        let mut est: u64 = 0;
        let handler = rtl_virtual_unwind(
            UNW_FLAG_EHANDLER.into(),
            base,
            pc,
            rf,
            next_ctx.as_mut_ptr(),
            &mut hdata,
            &mut est,
            core::ptr::null_mut(),
        );
        if handler != 0 {
            let mut dc = DispatcherContext {
                control_pc: pc,
                image_base: base,
                function_entry: rf,
                establisher_frame: est,
                target_ip: 0,
                context_record: ctx.as_mut_ptr(),
                language_handler: handler,
                handler_data: hdata,
                history_table: core::ptr::null_mut(),
                scope_index: 0,
                fill0: 0,
            };
            let (disp, _) = hayt_rt::call_guest(
                handler,
                &[(&raw mut *rec) as u64, est, continued.as_mut_ptr() as u64, (&raw mut dc) as u64],
                0,
            );
            if disp as i32 == 0 {
                // ExceptionContinueExecution
                return done(&continued);
            }
        }
        ctx = next_ctx;
    }
    let unhandled = crate::win32_core::UNHANDLED_FILTER.load(Ordering::Relaxed);
    if unhandled != 0 && filter(unhandled) < 0 {
        return done(&continued);
    }
    false
}

std::thread_local! {
    /// The context a handler continued with, for a fault to resume at.
    static CONTINUE: std::cell::Cell<Option<Context>> = const { std::cell::Cell::new(None) };
}

/// The function the faulting host instruction was lifted from, when the Cpu's `rip` is not in it: only functions
/// with landing pads record where they fault. Lifted functions are named after their RVA (`f_1000`, `fb_1000`).
fn faulting_at(host_pc: u64, marked: u64) -> u64 {
    #[repr(C)]
    struct Symbol {
        file: *const c_char,
        base: usize,
        name: *const c_char,
        address: usize,
    }
    unsafe extern "C" {
        fn dladdr(address: *const c_void, info: *mut Symbol) -> i32;
    }
    let mut symbol = Symbol { file: core::ptr::null(), base: 0, name: core::ptr::null(), address: 0 };
    // SAFETY: a valid out pointer.
    if unsafe { dladdr(host_pc as *const c_void, &mut symbol) } == 0 || symbol.name.is_null() {
        return marked;
    }
    // SAFETY: a name of the loaded dylib.
    let name = unsafe { CStr::from_ptr(symbol.name) }.to_string_lossy();
    let rva = name.strip_prefix("f_").or_else(|| name.strip_prefix("fb_"));
    let Some(Ok(rva)) = rva.map(|r| u32::from_str_radix(r, 16)) else {
        return marked;
    };
    let mut base = 0u64;
    let rf = lookup_rf(marked, &mut base);
    // SAFETY: an entry of a mapped image's function table.
    if !rf.is_null() && unsafe { (*rf).begin_addr } == rva { marked } else { hayt_rt::image_base() as u64 + u64::from(rva) }
}

/// A fault in lifted code becomes the exception Windows raises for it.
unsafe extern "C" fn on_fault(f: *const hayt_rt::Fault) {
    const SIGILL: u32 = 4;
    const SIGTRAP: u32 = 5;
    const SIGFPE: u32 = 8;
    // SAFETY: the runtime's record and the Cpu it names.
    let (f, cpu) = unsafe { (&*f, &*(*f).run) };
    let rip = faulting_at(f.pc, cpu.rip);
    let code = match f.signo {
        SIGFPE if f.code == 2 => 0xC000_0095, // INT_OVERFLOW
        SIGFPE => 0xC000_0094,                // INT_DIVIDE_BY_ZERO
        SIGILL => 0xC000_001D,                // ILLEGAL_INSTRUCTION
        SIGTRAP => 0x8000_0003,               // BREAKPOINT
        _ => 0xC000_0005,                     // ACCESS_VIOLATION
    };
    let mut rec = ExceptionRecord {
        exception_code: code,
        exception_flags: 0,
        exception_record: core::ptr::null_mut(),
        exception_address: rip,
        number_parameters: 0,
        _pad: 0,
        exception_information: [0; 15],
    };
    if code == 0xC000_0005 {
        rec.number_parameters = 2;
        rec.exception_information[0] = u64::from(f.esr >> 6 & 1); // write, not read
        rec.exception_information[1] = f.addr;
    }
    let mut ctx = context_of(cpu);
    ctx[CTX_RIP..CTX_RIP + 8].copy_from_slice(&rip.to_le_bytes());
    if dispatch(&mut rec, ctx) {
        let Some(ctx) = CONTINUE.take() else { std::process::abort() };
        let gprs: [u64; 16] = core::array::from_fn(|i| ctx_u64(&ctx, CTX_RAX + i * 8));
        let mut xmm = [[0u8; 16]; 16];
        for (i, slot) in xmm.iter_mut().enumerate() {
            slot.copy_from_slice(&ctx[CTX_XMM0 + i * 16..CTX_XMM0 + i * 16 + 16]);
        }
        // SAFETY: a function with landing pads has every faultable instruction as a resume point.
        unsafe { hayt_rt::resume(&gprs, &xmm, ctx_u64(&ctx, CTX_RIP), 0) };
    }
    eprintln!("hayt-native: unhandled guest exception {code:#010x} at {rip:#x} (address {:#x})", f.addr);
    std::process::abort();
}

/// Sends faults in lifted code to the program's handlers. Needs a loaded host.
pub fn install_faults() {
    hayt_rt::install_fault_hook(on_fault);
}

fn context_of(c: &Cpu) -> Context {
    let mut ctx = [0u8; 1232];
    for i in 0..16 {
        ctx[CTX_RAX + i * 8..CTX_RAX + i * 8 + 8].copy_from_slice(&c.r[i].to_le_bytes());
        ctx[CTX_XMM0 + i * 16..CTX_XMM0 + i * 16 + 16].copy_from_slice(&c.x[i]);
    }
    ctx
}

const EXCEPTION_CONTINUE_EXECUTION: i32 = 0;
const EXCEPTION_CONTINUE_SEARCH: i32 = 1;

/// One entry of a `__try` function's scope table: RVAs of the guarded range, of the filter or `__finally` block
/// (1 is a filter that always takes the exception) and of the `__except` block (0 for `__finally`).
#[repr(C)]
#[derive(Clone, Copy)]
struct Scope {
    begin: u32,
    end: u32,
    handler: u32,
    target: u32,
}

/// `__C_specific_handler`, the language handler of `__try`, for a program that does not bring its runtime DLL.
extern "C" fn c_specific_handler(
    record: *mut ExceptionRecord,
    frame: u64,
    context: *mut u8,
    dispatcher: *mut DispatcherContext,
) -> i32 {
    // SAFETY: the four pointers of a language handler, and the scope table is its handler data.
    let (dc, flags) = unsafe { (&mut *dispatcher, (*record).exception_flags) };
    let base = dc.image_base;
    let count = unsafe { dc.handler_data.cast::<u32>().read_unaligned() };
    let scope = |i: u32| unsafe { dc.handler_data.add(4 + i as usize * 16).cast::<Scope>().read_unaligned() };
    let pc = dc.control_pc - base;
    let target_ip = dc.target_ip.wrapping_sub(base);
    let inside = |s: &Scope, at: u64| at >= u64::from(s.begin) && at < u64::from(s.end);

    for i in dc.scope_index..count {
        let s = scope(i);
        if !inside(&s, pc) {
            continue;
        }
        if flags & (EXCEPTION_UNWINDING | EXCEPTION_EXIT_UNWIND) == 0 {
            // Looking for who takes it.
            if s.target == 0 {
                continue;
            }
            let verdict = if s.handler == 1 {
                1
            } else {
                let pointers = [record as u64, context as u64];
                let args = [pointers.as_ptr() as u64, frame];
                hayt_rt::call_guest(base + u64::from(s.handler), &args, 0).0 as i32
            };
            if verdict < 0 {
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            if verdict > 0 {
                // SAFETY: a live record; `__except` is given its code.
                let code = u64::from(unsafe { (*record).exception_code });
                // Does not return: it resumes in this frame at the `__except` block.
                rtl_unwind_ex(frame, base + u64::from(s.target), record, code, context, dc.history_table);
            }
        } else {
            // Unwinding: run the `__finally` blocks being left, not those the target is still inside.
            if flags & EXCEPTION_TARGET_UNWIND != 0 && inside(&s, target_ip) {
                break;
            }
            if s.target != 0 {
                if flags & EXCEPTION_TARGET_UNWIND != 0 && target_ip == u64::from(s.target) {
                    break;
                }
                continue;
            }
            // Before the call, so an exception inside the block does not run it again.
            dc.scope_index = i + 1;
            let _ = hayt_rt::call_guest(base + u64::from(s.handler), &[1, frame], 0);
        }
    }
    EXCEPTION_CONTINUE_SEARCH
}

pub fn imports() -> Vec<Import> {
    vec![
        Import { name: "RtlVirtualUnwind", binding: Binding::Typed(rtl_virtual_unwind as *const c_void, "iiiiiiii>i") },
        Import { name: "RtlUnwind", binding: Binding::Typed(rtl_unwind as *const c_void, "iiii>v") },
        Import { name: "RtlUnwindEx", binding: Binding::Typed(rtl_unwind_ex as *const c_void, "iiiiii>v") },
        Import { name: "AddVectoredExceptionHandler", binding: Binding::Typed(add_vectored_exception_handler as *const c_void, "ii>i") },
        Import { name: "RemoveVectoredExceptionHandler", binding: Binding::Typed(remove_vectored_exception_handler as *const c_void, "i>w") },
        Import { name: "RaiseException", binding: Binding::Raw(win32_raise_exception) },
        Import { name: "__C_specific_handler", binding: Binding::Typed(c_specific_handler as *const c_void, "iiii>w") },
    ]
}
