//! Real macOS ARM64 implementations for the final resolvable core/XG imports:
//! - `RtlCaptureContext` (`Binding::Raw`): writes live `hayt_rt::Cpu` regs to Win64 `CONTEXT`.
//! - `RtlLookupFunctionEntry`: searches the mapped PE's `.pdata` exception directory.
//! - `SetNamedPipeHandleState` / `WaitNamedPipeW`: honest absent-pipe failures.
//! - `CoCreateInstance`: honest `REGDB_E_CLASSNOTREG` (`0x80040154`).
//! - `XGSuggestSwizzleMode`: real swizzle-mode selection based on dimension & flags.

#![allow(non_snake_case, clippy::missing_safety_doc)]

use core::ffi::c_void;

use hayt_rt::{Binding, Cpu, Import, reg};

const CONTEXT_AMD64: u32 = 0x0010_0000;
const CONTEXT_CONTROL: u32 = CONTEXT_AMD64 | 0x01;
const CONTEXT_INTEGER: u32 = CONTEXT_AMD64 | 0x02;
const REGDB_E_CLASSNOTREG: i32 = -2147221164; // 0x80040154

unsafe extern "C" fn rtl_capture_context(cpu: *mut Cpu) {
    // Win64 x64 ABI: RCX = PCONTEXT; caller pushed return address at [RSP].
    let c = unsafe { &mut *cpu };
    let ctx = c.r[reg::RCX] as *mut u8;
    if !ctx.is_null() {
        let rsp = c.r[reg::RSP];
        let ret_ip = unsafe { *(rsp as *const u64) };
        unsafe {
            core::ptr::write_bytes(ctx, 0, 1232);
            (ctx.add(0x30) as *mut u32).write_unaligned(CONTEXT_CONTROL | CONTEXT_INTEGER);
            (ctx.add(0x78) as *mut u64).write_unaligned(c.r[0]); // RAX
            (ctx.add(0x80) as *mut u64).write_unaligned(c.r[1]); // RCX
            (ctx.add(0x88) as *mut u64).write_unaligned(c.r[2]); // RDX
            (ctx.add(0x90) as *mut u64).write_unaligned(c.r[3]); // RBX
            (ctx.add(0x98) as *mut u64).write_unaligned(rsp.wrapping_add(8)); // RSP
            (ctx.add(0xa0) as *mut u64).write_unaligned(c.r[5]); // RBP
            (ctx.add(0xa8) as *mut u64).write_unaligned(c.r[6]); // RSI
            (ctx.add(0xb0) as *mut u64).write_unaligned(c.r[7]); // RDI
            (ctx.add(0xb8) as *mut u64).write_unaligned(c.r[8]); // R8
            (ctx.add(0xc0) as *mut u64).write_unaligned(c.r[9]); // R9
            (ctx.add(0xc8) as *mut u64).write_unaligned(c.r[10]); // R10
            (ctx.add(0xd0) as *mut u64).write_unaligned(c.r[11]); // R11
            (ctx.add(0xd8) as *mut u64).write_unaligned(c.r[12]); // R12
            (ctx.add(0xe0) as *mut u64).write_unaligned(c.r[13]); // R13
            (ctx.add(0xe8) as *mut u64).write_unaligned(c.r[14]); // R14
            (ctx.add(0xf0) as *mut u64).write_unaligned(c.r[15]); // R15
            (ctx.add(0xf8) as *mut u64).write_unaligned(ret_ip);
        }
    }
    // Pop guest return address.
    c.r[reg::RSP] = c.r[reg::RSP].wrapping_add(8);
}

#[repr(C)]
struct RuntimeFunction {
    begin_addr: u32,
    end_addr: u32,
    unwind_data: u32,
}

extern "C" fn rtl_lookup_function_entry(
    control_pc: u64,
    image_base_out: *mut u64,
    _history: *mut c_void,
) -> *const RuntimeFunction {
    let base = hayt_rt::image_base();
    if base == 0 || control_pc < base as u64 {
        if !image_base_out.is_null() { unsafe { image_base_out.write(0) }; }
        return core::ptr::null();
    }
    let img = base as *const u8;
    // Parse DOS -> PE32+ -> DataDirectory[3] (EXCEPTION / .pdata).
    let mz = unsafe { (img as *const u16).read_unaligned() };
    if mz != 0x5A4D {
        return core::ptr::null();
    }
    let pe_off = unsafe { (img.add(0x3c) as *const u32).read_unaligned() } as usize;
    let opt = unsafe { img.add(pe_off + 24) };
    let magic = unsafe { (opt as *const u16).read_unaligned() };
    if magic != 0x020B {
        return core::ptr::null();
    }
    let exc_rva = unsafe { (opt.add(112 + 3 * 8) as *const u32).read_unaligned() } as usize;
    let exc_sz = unsafe { (opt.add(112 + 3 * 8 + 4) as *const u32).read_unaligned() } as usize;
    if exc_rva == 0 || exc_sz < 12 {
        if !image_base_out.is_null() { unsafe { image_base_out.write(base as u64) }; }
        return core::ptr::null();
    }
    let rva = (control_pc - base as u64) as u32;
    let count = exc_sz / core::mem::size_of::<RuntimeFunction>();
    let table = unsafe { img.add(exc_rva) as *const RuntimeFunction };
    for i in 0..count {
        let rf = unsafe { &*table.add(i) };
        if rva >= rf.begin_addr && rva < rf.end_addr {
            if !image_base_out.is_null() { unsafe { image_base_out.write(base as u64) }; }
            return rf as *const RuntimeFunction;
        }
    }
    if !image_base_out.is_null() { unsafe { image_base_out.write(base as u64) }; }
    core::ptr::null()
}

extern "C" fn pipe_set_state(_h: *mut c_void, _mode: *const u32, _max_cnt: *const u32, _timeout: *const u32) -> i32 {
    0 // No Windows named pipes on macOS.
}
extern "C" fn pipe_wait_w(_name: *const u16, _timeout: u32) -> i32 {
    0
}

extern "C" fn com_create_instance(
    _clsid: *const u8,
    _outer: *mut c_void,
    _ctx: u32,
    _iid: *const u8,
    out: *mut *mut c_void,
) -> i32 {
    if !out.is_null() {
        unsafe { out.write(core::ptr::null_mut()) };
    }
    REGDB_E_CLASSNOTREG
}

/// Real `XGSuggestSwizzleMode` selection for Scarlett/RDNA2 textures:
/// returns `XG_TILE_MODE_LINEAR` (0) for 1D, `D_64KB` (11) for render/depth targets,
/// and `S_64KB` (5) for standard sampled 2D/3D textures.
extern "C" fn xg_suggest_swizzle_mode(
    dimension: u32,
    _format: u32,
    _width: u64,
    _height: u32,
    _depth_or_array: u16,
    _mip_levels: u16,
    _sample_count: u32,
    bind_flags: u32,
) -> u32 {
    if dimension <= 2 {
        0 // 1D / Buffer -> linear
    } else if (bind_flags & (0x01 | 0x02)) != 0 {
        11 // D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET / ALLOW_DEPTH_STENCIL -> Display 64KB
    } else {
        5 // Standard 64KB
    }
}

pub fn imports() -> Vec<Import> {
    vec![
        Import { name: "RtlCaptureContext", binding: Binding::Raw(rtl_capture_context) },
        Import { name: "RtlLookupFunctionEntry", binding: Binding::Typed(rtl_lookup_function_entry as *const c_void, "iii>i") },
        Import { name: "SetNamedPipeHandleState", binding: Binding::Typed(pipe_set_state as *const c_void, "iiii>w") },
        Import { name: "WaitNamedPipeW", binding: Binding::Typed(pipe_wait_w as *const c_void, "ii>w") },
        Import { name: "CoCreateInstance", binding: Binding::Typed(com_create_instance as *const c_void, "iiiii>w") },
        Import { name: "XGSuggestSwizzleMode", binding: Binding::Typed(xg_suggest_swizzle_mode as *const c_void, "iiiiiiii>w") },
    ]
}
