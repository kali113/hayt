// Copyright (C) Hayt contributors
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Native ARM64 Mast MBI ABI v1 bridge (`hayt_native_mast.dll`).
// Exposes a single dispatcher export (`hayt_native_call(uint32_t code, void *args)`)
// matching the proven `iIp` ABI used by `hayt_metal_mast.dll`, so hot pure-Rust
// workloads run directly on ARM64 in the shared guest address space without copies.

pub mod abi;
pub mod audio;
pub mod ops;

use std::cell::RefCell;
use std::ffi::c_void;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

use abi::{
    HAYT_MBI_ABI_VERSION, HAYT_MBI_FAILED, HAYT_MBI_OK, HaytMbiBridge, HaytMbiExport,
    HaytMbiHost, HaytMbiModule, HaytMbiStatus,
};
use hayt_formats::bcpack::{self, Tables};

pub const NATIVE_ABI_VERSION: u64 = 1;

pub const OP_VERSION: u32 = 0;
pub const OP_ZLIB_INFLATE: u32 = 1;
pub const OP_BCPACK_INIT: u32 = 2;
pub const OP_BCPACK_DECODE: u32 = 3;

#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct VersionArgs {
    pub abi: u64,
    pub flags: u64,
    pub ok: u64,
}

#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct ZlibArgs {
    pub src: u64,
    pub src_len: u64,
    pub dst: u64,
    pub dst_len: u64,
    pub written: u64,
    pub ok: u64,
}

#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct BcpackInitArgs {
    pub tables: u64,
    pub tables_len: u64,
    pub ok: u64,
}

#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct BcpackDecodeArgs {
    pub mode: u64,
    pub src: u64,
    pub src_len: u64,
    pub dst: u64,
    pub dst_len: u64,
    pub ok: u64,
}

static HOST_PTR: AtomicUsize = AtomicUsize::new(0);
static BCPACK_TABLES: OnceLock<Tables> = OnceLock::new();

fn inflate_zlib_rs(source: &[u8], out: &mut [u8]) -> Result<usize, ()> {
    if source.len() < 6 || source.len() > u32::MAX as usize || out.len() > u32::MAX as usize {
        return Err(());
    }
    let cmf = source[0];
    let flg = source[1];
    if (cmf & 0x0f) != 8
        || (cmf >> 4) > 7
        || !((u16::from(cmf) << 8) | u16::from(flg)).is_multiple_of(31)
        || (flg & 0x20) != 0
    {
        return Err(());
    }
    thread_local! {
        static STATE: RefCell<zlib_rs::Inflate> = RefCell::new(zlib_rs::Inflate::new(false, 15));
    }
    let (consumed, written) = STATE.with(|cell| {
        let mut state = cell.borrow_mut();
        state.reset(false);
        match state.decompress(&source[2..], out, zlib_rs::InflateFlush::Finish) {
            Ok(zlib_rs::Status::StreamEnd) => {
                Ok((state.total_in() as usize, state.total_out() as usize))
            }
            _ => Err(()),
        }
    })?;
    let trailer_at = 2 + consumed;
    if trailer_at + 4 > source.len() {
        return Err(());
    }
    let expected = u32::from_be_bytes([
        source[trailer_at],
        source[trailer_at + 1],
        source[trailer_at + 2],
        source[trailer_at + 3],
    ]);
    let actual = zlib_rs::adler32::adler32(1, &out[..written]);
    if actual != expected {
        return Err(());
    }
    Ok(written)
}

fn inflate_native(source: &[u8], out: &mut [u8]) -> Result<usize, ()> {
    thread_local! {
        static DECOMPRESSOR: RefCell<Option<hayt_deflate::Decompressor>> =
            RefCell::new(hayt_deflate::Decompressor::new());
    }
    DECOMPRESSOR.with(|cell| {
        let mut guard = cell.borrow_mut();
        let Some(dec) = guard.as_mut() else {
            return inflate_zlib_rs(source, out);
        };
        dec.zlib(source, out).map_err(|_| ())
    })
}

/// Validates a raw guest pointer/length pair as a readable byte slice.
///
/// # Safety
/// The caller must guarantee the guest range `[ptr, ptr + len)` is mapped and
/// readable for the duration of the call when `len > 0`.
unsafe fn guest_slice<'a>(ptr: u64, len: u64) -> Option<&'a [u8]> {
    let len = usize::try_from(len).ok()?;
    if len == 0 {
        return Some(&[]);
    }
    if ptr == 0 {
        return None;
    }
    // SAFETY: Caller guarantees guest memory validity for `[ptr, ptr + len)`.
    Some(unsafe { std::slice::from_raw_parts(ptr as *const u8, len) })
}

/// Validates a raw guest pointer/length pair as a writable byte slice.
///
/// # Safety
/// The caller must guarantee the guest range `[ptr, ptr + len)` is mapped,
/// uniquely writable, and does not alias any other slice during the call.
unsafe fn guest_slice_mut<'a>(ptr: u64, len: u64) -> Option<&'a mut [u8]> {
    let len = usize::try_from(len).ok()?;
    if len == 0 {
        return Some(&mut []);
    }
    if ptr == 0 {
        return None;
    }
    // SAFETY: Caller guarantees exclusive guest memory validity for `[ptr, ptr + len)`.
    Some(unsafe { std::slice::from_raw_parts_mut(ptr as *mut u8, len) })
}

/// Dispatcher entry point invoked by Mast's guest trampoline (`types: "iIp"`).
///
/// # Safety
/// `args` must point to a valid `#[repr(C)]` struct matching `code`.
pub unsafe extern "C" fn hayt_native_call(code: u32, args: *mut c_void) -> i32 {
    #[cfg(hayt_pgo_gen)]
    {
        static PGO_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = PGO_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if n.is_multiple_of(2048) {
            unsafe extern "C" {
                fn __llvm_profile_set_filename(name: *const std::ffi::c_char);
                fn __llvm_profile_write_file() -> i32;
            }
            // SAFETY: LLVM profile runtime symbols are linked under `-Cprofile-generate`.
            unsafe {
                __llvm_profile_set_filename(c"/tmp/hayt-pgo/native/native.profraw".as_ptr());
                let _ = __llvm_profile_write_file();
            }
        }
    }
    if args.is_null() {
        return HAYT_MBI_FAILED;
    }
    match code {
        OP_VERSION => {
            // SAFETY: Caller passed a valid `VersionArgs`.
            let a = unsafe { &mut *args.cast::<VersionArgs>() };
            a.abi = NATIVE_ABI_VERSION;
            // Bit 0: libdeflate zlib, bit 1: BCPack decode, bit 2: BCPack tables ready,
            // bit 3: safe_copy, bit 4: hash_bytes, bit 5: copy_and_hash_pages,
            // bit 6: texture_walk, bit 7: native mem ops (memcpy/memmove/memset),
            // bit 8: shadow_sync_batch, bit 9: scan_changed_ranges,
            // bit 10: audio DSP convolution, bit 11: audio XMA decoder.
            a.flags = 0xffb | (u64::from(BCPACK_TABLES.get().is_some()) << 2);
            a.ok = 1;
            HAYT_MBI_OK
        }
        OP_ZLIB_INFLATE => {
            // SAFETY: Caller passed a valid `ZlibArgs` with non-aliasing slices.
            let a = unsafe { &mut *args.cast::<ZlibArgs>() };
            a.written = 0;
            a.ok = 0;
            let (Some(src), Some(dst)) = (
                unsafe { guest_slice(a.src, a.src_len) },
                unsafe { guest_slice_mut(a.dst, a.dst_len) },
            ) else {
                return HAYT_MBI_OK;
            };
            if let Ok(n) = inflate_native(src, dst) {
                a.written = n as u64;
                a.ok = 1;
            }
            HAYT_MBI_OK
        }
        OP_BCPACK_INIT => {
            // SAFETY: Caller passed a valid `BcpackInitArgs`.
            let a = unsafe { &mut *args.cast::<BcpackInitArgs>() };
            a.ok = 0;
            if BCPACK_TABLES.get().is_some() {
                a.ok = 1;
                return HAYT_MBI_OK;
            }
            let parsed = if a.tables == 0 && a.tables_len == 0 {
                Tables::from_user_file()
                    .ok()
                    .flatten()
                    .or_else(|| Tables::builtin().ok())
            } else {
                // SAFETY: Caller guarantees guest table bytes are readable.
                unsafe { guest_slice(a.tables, a.tables_len) }
                    .and_then(|bytes| Tables::parse(bytes).ok())
            };
            if let Some(tables) = parsed {
                let _ = BCPACK_TABLES.set(tables);
                a.ok = 1;
            }
            HAYT_MBI_OK
        }
        OP_BCPACK_DECODE => {
            // SAFETY: Caller passed a valid `BcpackDecodeArgs` with non-aliasing slices.
            let a = unsafe { &mut *args.cast::<BcpackDecodeArgs>() };
            a.ok = 0;
            let Some(tables) = BCPACK_TABLES.get() else {
                return HAYT_MBI_OK;
            };
            let Ok(mode) = u8::try_from(a.mode) else {
                return HAYT_MBI_OK;
            };
            let (Some(src), Some(dst)) = (
                unsafe { guest_slice(a.src, a.src_len) },
                unsafe { guest_slice_mut(a.dst, a.dst_len) },
            ) else {
                return HAYT_MBI_OK;
            };
            if bcpack::decode(mode, src, dst, tables).is_ok() {
                a.ok = 1;
            }
            HAYT_MBI_OK
        }
        ops::OP_SAFE_COPY => {
            // SAFETY: Caller passed a valid `SafeCopyArgs`.
            let a = unsafe { &mut *args.cast::<ops::SafeCopyArgs>() };
            a.ok = u64::from(ops::safe_copy_native(a.src, a.dst, a.len));
            HAYT_MBI_OK
        }
        ops::OP_HASH_BYTES => {
            // SAFETY: Caller passed a valid `HashBytesArgs`.
            let a = unsafe { &mut *args.cast::<ops::HashBytesArgs>() };
            a.hash = 0;
            a.zero_hit = 0;
            a.ok = 0;
            let Some(bytes) = (unsafe { guest_slice(a.ptr, a.len) }) else {
                return HAYT_MBI_OK;
            };
            let (h, hit) = ops::verify_page_hash_native(bytes, a.previous, a.fast != 0);
            a.hash = h;
            a.zero_hit = u64::from(hit);
            a.ok = 1;
            HAYT_MBI_OK
        }
        ops::OP_COPY_AND_HASH_PAGES => {
            // SAFETY: Caller passed a valid `CopyAndHashPagesArgs`.
            let a = unsafe { &mut *args.cast::<ops::CopyAndHashPagesArgs>() };
            a.ok = 0;
            let Ok(count) = usize::try_from(a.reqs_len) else {
                return HAYT_MBI_OK;
            };
            if count == 0 {
                a.ok = 1;
                return HAYT_MBI_OK;
            }
            if a.reqs_ptr == 0 || a.dst_base == 0 {
                return HAYT_MBI_OK;
            }
            // SAFETY: Caller guarantees `reqs` is live and mutable, and `dst_base` covers all ranges.
            let reqs = unsafe {
                std::slice::from_raw_parts_mut(a.reqs_ptr as *mut ops::PageVerifyReq, count)
            };
            let fast = a.fast != 0;
            for req in reqs {
                if req.off_hi <= req.off_lo {
                    req.out_hash = 0;
                    req.zero_hit = 0;
                    continue;
                }
                let len = req.off_hi - req.off_lo;
                let dst = a.dst_base.wrapping_add(req.off_lo);
                if a.src_base != 0 {
                    let src = a.src_base.wrapping_add(req.off_lo);
                    // SAFETY: Caller guarantees `dst` covers `[off_lo, off_hi)`.
                    unsafe { ops::copy_mapped_native(dst, src, len) };
                }
                // SAFETY: `dst..dst+len` was populated (either copied above or by the
                // caller when `src_base == 0` hash-only batch mode) and is live.
                let slice = unsafe { std::slice::from_raw_parts(dst as *const u8, len as usize) };
                let (h, hit) = ops::verify_page_hash_native(slice, req.prev_hash, fast);
                req.out_hash = h;
                req.zero_hit = u64::from(hit);
            }
            a.ok = 1;
            HAYT_MBI_OK
        }
        ops::OP_TEXTURE_WALK => {
            // SAFETY: Caller passed a valid `TextureWalkArgs`.
            let a = unsafe { &mut *args.cast::<ops::TextureWalkArgs>() };
            a.ok = u64::from(unsafe { ops::run_texture_walk(a) });
            HAYT_MBI_OK
        }
        ops::OP_MEMCPY => {
            // SAFETY: Caller passed a valid `MemCopyArgs`. Windows CRT `memcpy` permits
            // overlapping ranges, so use overlap-safe `std::ptr::copy` (`memmove`).
            let a = unsafe { &*args.cast::<ops::MemCopyArgs>() };
            if a.len > 0 && a.dst != 0 && a.src != 0 {
                let n = a.len as usize;
                unsafe { std::ptr::copy(a.src as *const u8, a.dst as *mut u8, n) };
            }
            HAYT_MBI_OK
        }
        ops::OP_MEMMOVE => {
            // SAFETY: Caller passed a valid `MemCopyArgs` (overlap allowed).
            let a = unsafe { &*args.cast::<ops::MemCopyArgs>() };
            if a.len > 0 && a.dst != 0 && a.src != 0 {
                let n = a.len as usize;
                unsafe { std::ptr::copy(a.src as *const u8, a.dst as *mut u8, n) };
            }
            HAYT_MBI_OK
        }
        ops::OP_MEMSET => {
            // SAFETY: Caller passed a valid `MemSetArgs`.
            let a = unsafe { &*args.cast::<ops::MemSetArgs>() };
            if a.len > 0 && a.dst != 0 {
                let n = a.len as usize;
                unsafe { std::ptr::write_bytes(a.dst as *mut u8, (a.val & 0xff) as u8, n) };
            }
            HAYT_MBI_OK
        }
        ops::OP_SHADOW_SYNC_BATCH => {
            // SAFETY: Caller passed a valid `ShadowSyncBatchArgs`.
            let a = unsafe { &mut *args.cast::<ops::ShadowSyncBatchArgs>() };
            a.changed = 0;
            a.ok = 0;
            if a.items_len == 0 {
                a.ok = 1;
                return HAYT_MBI_OK;
            }
            if a.items_ptr == 0 {
                return HAYT_MBI_OK;
            }
            let Ok(count) = usize::try_from(a.items_len) else {
                return HAYT_MBI_OK;
            };
            // SAFETY: Caller guarantees `items_ptr` holds `count` valid `ShadowSyncItem`s
            // and each item's `src`/`dst` slices are live and non-aliasing.
            let items = unsafe {
                std::slice::from_raw_parts(a.items_ptr as *const ops::ShadowSyncItem, count)
            };
            a.changed = unsafe { ops::run_shadow_sync_batch(items) };
            a.ok = 1;
            HAYT_MBI_OK
        }
        ops::OP_SCAN_CHANGED_RANGES => {
            // SAFETY: Caller passed a valid `ScanChangedRangesArgs`.
            let a = unsafe { &mut *args.cast::<ops::ScanChangedRangesArgs>() };
            a.out_len = 0;
            a.ok = 0;
            if a.ranges_len == 0 {
                a.ok = 1;
                return HAYT_MBI_OK;
            }
            if a.ranges_ptr == 0 || a.keys_ptr == 0 || a.out_idx_ptr == 0 {
                return HAYT_MBI_OK;
            }
            let (Ok(ranges_len), Ok(out_cap)) =
                (usize::try_from(a.ranges_len), usize::try_from(a.out_cap))
            else {
                return HAYT_MBI_OK;
            };
            // SAFETY: Caller guarantees valid slices for `ranges`, `keys`, and `out_idx`,
            // and readable guest descriptor slots covered by `ranges` (clamped to `count`).
            let ranges = unsafe {
                std::slice::from_raw_parts(a.ranges_ptr as *const [u32; 2], ranges_len)
            };
            let keys = unsafe {
                std::slice::from_raw_parts(
                    a.keys_ptr as *const std::sync::atomic::AtomicU64,
                    a.count as usize,
                )
            };
            let out_idx =
                unsafe { std::slice::from_raw_parts_mut(a.out_idx_ptr as *mut u32, out_cap) };
            if let Some(n) = unsafe {
                ops::run_scan_changed_ranges(
                    ranges, a.start, a.step, a.count, a.view_tag, keys, out_idx,
                )
            } {
                a.out_len = n as u64;
                a.ok = 1;
            }
            HAYT_MBI_OK
        }
        audio::OP_DSP_CONVOLVE_BLOCK => {
            // SAFETY: Caller passed a valid `DspConvolveBlockArgs`.
            let a = unsafe { &mut *args.cast::<audio::DspConvolveBlockArgs>() };
            a.ok = u64::from(unsafe { audio::run_dsp_convolve_block(a) });
            HAYT_MBI_OK
        }
        audio::OP_XMA_OP => {
            // SAFETY: Caller passed a valid `XmaOpArgs`.
            let a = unsafe { &mut *args.cast::<audio::XmaOpArgs>() };
            a.ok = u64::from(unsafe { audio::run_xma_op(a) });
            HAYT_MBI_OK
        }
        _ => HAYT_MBI_FAILED,
    }
}

unsafe extern "C" fn process_attach(host: *const HaytMbiHost) -> HaytMbiStatus {
    if host.is_null() {
        return HAYT_MBI_FAILED;
    }
    // SAFETY: Non-null host pointer provided by Mast matching `HaytMbiHost`.
    let h = unsafe { &*host };
    if h.abi_version != HAYT_MBI_ABI_VERSION || (h.size as usize) < size_of::<HaytMbiHost>() {
        return HAYT_MBI_FAILED;
    }
    HOST_PTR.store(host as usize, Ordering::Release);
    HAYT_MBI_OK
}

unsafe extern "C" fn process_detach() {
    HOST_PTR.store(0, Ordering::Release);
}

static NATIVE_EXPORTS: [HaytMbiExport; 1] = [HaytMbiExport {
    name: c"hayt_native_call".as_ptr(),
    function: hayt_native_call as *mut c_void,
    types: c"iIp".as_ptr(),
    refs: std::ptr::null(),
    ordinal: 0,
}];

static NATIVE_MODULES: [HaytMbiModule; 1] = [HaytMbiModule {
    name: c"hayt_native_mast.dll".as_ptr(),
    exports: NATIVE_EXPORTS.as_ptr(),
    export_count: NATIVE_EXPORTS.len(),
    version: c"1.0.0.0".as_ptr(),
}];

static NATIVE_BRIDGE: HaytMbiBridge = HaytMbiBridge {
    abi_version: HAYT_MBI_ABI_VERSION,
    size: size_of::<HaytMbiBridge>() as u32,
    name: c"hayt-native".as_ptr(),
    version: c"0.1.0".as_ptr(),
    license: c"GPL-3.0-or-later".as_ptr(),
    modules: NATIVE_MODULES.as_ptr(),
    module_count: NATIVE_MODULES.len(),
    interfaces: std::ptr::null(),
    interface_count: 0,
    process_attach: Some(process_attach),
    process_detach: Some(process_detach),
    structures: std::ptr::null(),
    structure_count: 0,
};

#[unsafe(no_mangle)]
pub extern "C" fn mbi_bridge_entry() -> *const HaytMbiBridge {
    &NATIVE_BRIDGE
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CStr;
    use std::mem::MaybeUninit;

    /// `zlib.compress(b"hello hello hello hello")`
    const HELLO_ZLIB: [u8; 16] = [
        0x78, 0x9c, 0xcb, 0x48, 0xcd, 0xc9, 0xc9, 0x57, 0xc8, 0x40, 0x27, 0x01, 0x68, 0x03, 0x08,
        0xb1,
    ];

    #[test]
    fn bridge_descriptor_and_version_work() {
        let ptr = mbi_bridge_entry();
        assert!(!ptr.is_null());
        // SAFETY: static descriptor returned by `mbi_bridge_entry`.
        unsafe {
            let b = &*ptr;
            assert_eq!(b.abi_version, HAYT_MBI_ABI_VERSION);
            assert_eq!(b.module_count, 1);
            let m = &*b.modules;
            assert_eq!(CStr::from_ptr(m.name), c"hayt_native_mast.dll");
            assert_eq!(m.export_count, 1);
            let e = &*m.exports;
            assert_eq!(CStr::from_ptr(e.name), c"hayt_native_call");
            assert_eq!(CStr::from_ptr(e.types), c"iIp");

            let mut host = MaybeUninit::<HaytMbiHost>::zeroed().assume_init();
            host.abi_version = HAYT_MBI_ABI_VERSION;
            host.size = size_of::<HaytMbiHost>() as u32;
            assert_eq!((b.process_attach.unwrap())(&host), HAYT_MBI_OK);

            // Invalid opcode and null args fail cleanly.
            assert_eq!(hayt_native_call(999, (&raw mut host).cast()), HAYT_MBI_FAILED);
            assert_eq!(hayt_native_call(OP_VERSION, std::ptr::null_mut()), HAYT_MBI_FAILED);

            let mut ver = VersionArgs::default();
            assert_eq!(hayt_native_call(OP_VERSION, (&raw mut ver).cast()), HAYT_MBI_OK);
            assert_eq!(ver.ok, 1);
            assert_eq!(ver.abi, NATIVE_ABI_VERSION);
            assert_eq!(ver.flags & 0xfb, 0xfb);

            (b.process_detach.unwrap())();
        }
    }

    #[test]
    fn zlib_inflate_round_trips_and_rejects_bad_data() {
        let expected = b"hello hello hello hello";
        let mut out = vec![0u8; 64];
        let mut args = ZlibArgs {
            src: HELLO_ZLIB.as_ptr() as u64,
            src_len: HELLO_ZLIB.len() as u64,
            dst: out.as_mut_ptr() as u64,
            dst_len: out.len() as u64,
            written: 0,
            ok: 0,
        };
        // SAFETY: valid `ZlibArgs` pointing to live buffers.
        let status = unsafe { hayt_native_call(OP_ZLIB_INFLATE, (&raw mut args).cast()) };
        assert_eq!(status, HAYT_MBI_OK);
        assert_eq!(args.ok, 1);
        assert_eq!(args.written as usize, expected.len());
        assert_eq!(&out[..expected.len()], expected);

        let mut bad = HELLO_ZLIB;
        bad[15] ^= 1;
        let mut bad_args = ZlibArgs {
            src: bad.as_ptr() as u64,
            src_len: bad.len() as u64,
            dst: out.as_mut_ptr() as u64,
            dst_len: out.len() as u64,
            written: 0,
            ok: 0,
        };
        // SAFETY: valid `ZlibArgs` pointing to live buffers.
        let status = unsafe { hayt_native_call(OP_ZLIB_INFLATE, (&raw mut bad_args).cast()) };
        assert_eq!(status, HAYT_MBI_OK);
        assert_eq!(bad_args.ok, 0);
        assert_eq!(bad_args.written, 0);

        // Also check fallback path directly.
        let mut fb = vec![0u8; 64];
        assert_eq!(inflate_zlib_rs(&HELLO_ZLIB, &mut fb).unwrap(), expected.len());
        assert_eq!(&fb[..expected.len()], expected);
    }

    #[test]
    fn bcpack_init_and_decode_round_trip() {
        let table_bytes = fast_bcpack::encode::synthetic_tables(1);
        let tables = fast_bcpack::Tables::parse(&table_bytes).unwrap();
        let (stream, _symbols) =
            fast_bcpack::encode::synthetic(fast_bcpack::format::Mode::Bc4, 7, 2, 4, &tables);
        let ref_tables = Tables::parse(&table_bytes).unwrap();
        let mut expected = vec![0u8; 16];
        bcpack::decode(4, &stream, &mut expected, &ref_tables).unwrap();

        let mut init = BcpackInitArgs {
            tables: table_bytes.as_ptr() as u64,
            tables_len: table_bytes.len() as u64,
            ok: 0,
        };
        // SAFETY: valid `BcpackInitArgs` pointing to live buffer.
        assert_eq!(unsafe { hayt_native_call(OP_BCPACK_INIT, (&raw mut init).cast()) }, HAYT_MBI_OK);
        assert_eq!(init.ok, 1);

        let mut dst = vec![0u8; expected.len()];
        let mut dec = BcpackDecodeArgs {
            mode: 4,
            src: stream.as_ptr() as u64,
            src_len: stream.len() as u64,
            dst: dst.as_mut_ptr() as u64,
            dst_len: dst.len() as u64,
            ok: 0,
        };
        // SAFETY: valid `BcpackDecodeArgs` pointing to live buffers.
        assert_eq!(unsafe { hayt_native_call(OP_BCPACK_DECODE, (&raw mut dec).cast()) }, HAYT_MBI_OK);
        assert_eq!(dec.ok, 1);
        assert_eq!(dst, expected);
    }

    #[test]
    fn copy_and_hash_pages_hash_only_batch_matches_hash_bytes() {
        let mut buf = vec![0u8; 8192];
        for (i, b) in buf[4096..].iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(17).wrapping_add(3);
        }
        let mut single = ops::HashBytesArgs {
            ptr: buf[4096..].as_ptr() as u64,
            len: 4096,
            previous: 0,
            fast: 0,
            hash: 0,
            zero_hit: 0,
            ok: 0,
        };
        // SAFETY: valid `HashBytesArgs` pointing to live buffer.
        assert_eq!(
            unsafe { hayt_native_call(ops::OP_HASH_BYTES, (&raw mut single).cast()) },
            HAYT_MBI_OK
        );
        assert_eq!(single.ok, 1);

        let mut reqs = [
            ops::PageVerifyReq {
                off_lo: 0,
                off_hi: 4096,
                prev_hash: 1,
                out_hash: 0,
                zero_hit: 0,
            },
            ops::PageVerifyReq {
                off_lo: 4096,
                off_hi: 8192,
                prev_hash: 0,
                out_hash: 0,
                zero_hit: 0,
            },
        ];
        let mut batch = ops::CopyAndHashPagesArgs {
            src_base: 0,
            dst_base: buf.as_mut_ptr() as u64,
            reqs_ptr: reqs.as_mut_ptr() as u64,
            reqs_len: reqs.len() as u64,
            fast: 1,
            ok: 0,
        };
        // SAFETY: valid `CopyAndHashPagesArgs` with `src_base == 0` hash-only mode.
        assert_eq!(
            unsafe { hayt_native_call(ops::OP_COPY_AND_HASH_PAGES, (&raw mut batch).cast()) },
            HAYT_MBI_OK
        );
        assert_eq!(batch.ok, 1);
        assert_eq!(reqs[0].out_hash, 1);
        assert_eq!(reqs[0].zero_hit, 1);
        assert_eq!(reqs[1].out_hash, single.hash);
        assert_eq!(reqs[1].zero_hit, 0);
    }

    #[test]
    fn mem_ops_round_trip() {
        for &len in &[0usize, 1, 13, 64, 4096, 65536] {
            let mut src: Vec<u8> = (0..len).map(|i| (i.wrapping_mul(37) ^ 0x5a) as u8).collect();
            let mut dst = vec![0u8; len];

            // OP_MEMSET
            let mut s = ops::MemSetArgs {
                dst: dst.as_mut_ptr() as u64,
                val: 0x1a5, // only low byte (0xa5) written
                len: len as u64,
            };
            assert_eq!(
                unsafe { hayt_native_call(ops::OP_MEMSET, (&raw mut s).cast()) },
                HAYT_MBI_OK
            );
            assert!(dst.iter().all(|&b| b == 0xa5));

            // OP_MEMCPY
            let mut c = ops::MemCopyArgs {
                dst: dst.as_mut_ptr() as u64,
                src: src.as_ptr() as u64,
                len: len as u64,
            };
            assert_eq!(
                unsafe { hayt_native_call(ops::OP_MEMCPY, (&raw mut c).cast()) },
                HAYT_MBI_OK
            );
            assert_eq!(dst, src);

            // Overlapping OP_MEMMOVE (forward and backward)
            if len >= 16 {
                let shift = 5;
                let move_len = len - shift;
                let mut expect = src.clone();
                expect.copy_within(0..move_len, shift);
                let mut m = ops::MemCopyArgs {
                    dst: unsafe { src.as_mut_ptr().add(shift) } as u64,
                    src: src.as_ptr() as u64,
                    len: move_len as u64,
                };
                assert_eq!(
                    unsafe { hayt_native_call(ops::OP_MEMMOVE, (&raw mut m).cast()) },
                    HAYT_MBI_OK
                );
                assert_eq!(src, expect);

                let mut expect2 = src.clone();
                expect2.copy_within(shift..len, 0);
                let mut m2 = ops::MemCopyArgs {
                    dst: src.as_mut_ptr() as u64,
                    src: unsafe { src.as_ptr().add(shift) } as u64,
                    len: move_len as u64,
                };
                assert_eq!(
                    unsafe { hayt_native_call(ops::OP_MEMMOVE, (&raw mut m2).cast()) },
                    HAYT_MBI_OK
                );
                assert_eq!(src, expect2);
            }
        }
    }

    #[test]
    fn shadow_sync_batch_round_trip() {
        let src_same = vec![7u8; 64];
        let mut dst_same = vec![7u8; 64];
        let src_diff = (0u8..48).collect::<Vec<_>>();
        let mut dst_diff = vec![0u8; 48];
        let src_widen = (1u8..=24).collect::<Vec<_>>();
        let mut dst_widen = vec![0u8; 32];

        let items = [
            ops::ShadowSyncItem {
                src: src_same.as_ptr() as u64,
                dst: dst_same.as_mut_ptr() as u64,
                len: src_same.len() as u64,
                widen: 0,
                has_widen: 0,
            },
            ops::ShadowSyncItem {
                src: src_diff.as_ptr() as u64,
                dst: dst_diff.as_mut_ptr() as u64,
                len: src_diff.len() as u64,
                widen: 0,
                has_widen: 0,
            },
            ops::ShadowSyncItem {
                src: src_widen.as_ptr() as u64,
                dst: dst_widen.as_mut_ptr() as u64,
                len: src_widen.len() as u64,
                widen: 0x3f80_0000,
                has_widen: 1,
            },
        ];
        let mut args = ops::ShadowSyncBatchArgs {
            items_ptr: items.as_ptr() as u64,
            items_len: items.len() as u64,
            changed: 0,
            ok: 0,
        };
        assert_eq!(
            unsafe { hayt_native_call(ops::OP_SHADOW_SYNC_BATCH, (&raw mut args).cast()) },
            HAYT_MBI_OK
        );
        assert_eq!(args.ok, 1);
        assert_eq!(args.changed, 2);
        assert_eq!(dst_same, src_same);
        assert_eq!(dst_diff, src_diff);
        assert_eq!(&dst_widen[0..12], &src_widen[0..12]);
        assert_eq!(&dst_widen[12..16], &0x3f80_0000u32.to_le_bytes());
        assert_eq!(&dst_widen[16..28], &src_widen[12..24]);
        assert_eq!(&dst_widen[28..32], &0x3f80_0000u32.to_le_bytes());

        // Second call with identical data reports 0 changed.
        args.changed = 99;
        args.ok = 0;
        assert_eq!(
            unsafe { hayt_native_call(ops::OP_SHADOW_SYNC_BATCH, (&raw mut args).cast()) },
            HAYT_MBI_OK
        );
        assert_eq!(args.ok, 1);
        assert_eq!(args.changed, 0);

        // Widened lengths across 4-element vector boundaries: unchanged, first, middle, tail.
        let w = 0x3f80_0000u32;
        for &count in &[1usize, 3, 4, 5, 9] {
            let mut src: Vec<u8> = (0..count * 12).map(|i| (i.wrapping_mul(19) + 3) as u8).collect();
            let mut dst = vec![0u8; count * 16];
            let call = |src: &[u8], dst: &mut [u8]| -> u64 {
                let item = [ops::ShadowSyncItem {
                    src: src.as_ptr() as u64,
                    dst: dst.as_mut_ptr() as u64,
                    len: src.len() as u64,
                    widen: w,
                    has_widen: 1,
                }];
                let mut a = ops::ShadowSyncBatchArgs {
                    items_ptr: item.as_ptr() as u64,
                    items_len: 1,
                    changed: 0,
                    ok: 0,
                };
                assert_eq!(
                    unsafe { hayt_native_call(ops::OP_SHADOW_SYNC_BATCH, (&raw mut a).cast()) },
                    HAYT_MBI_OK
                );
                assert_eq!(a.ok, 1);
                a.changed
            };
            let check = |src: &[u8], dst: &[u8]| {
                for k in 0..count {
                    assert_eq!(&dst[k * 16..k * 16 + 12], &src[k * 12..k * 12 + 12]);
                    assert_eq!(&dst[k * 16 + 12..k * 16 + 16], &w.to_le_bytes());
                }
            };
            assert_eq!(call(&src, &mut dst), 1, "initial count={count}");
            check(&src, &dst);
            assert_eq!(call(&src, &mut dst), 0, "unchanged count={count}");
            for &pos in &[0usize, count / 2, count - 1] {
                src[pos * 12 + 5] ^= 0xff;
                assert_eq!(call(&src, &mut dst), 1, "diff count={count} pos={pos}");
                check(&src, &dst);
                assert_eq!(call(&src, &mut dst), 0, "post-diff count={count} pos={pos}");
            }
            // Corrupt widen word at tail element.
            dst[(count - 1) * 16 + 12] ^= 1;
            assert_eq!(call(&src, &mut dst), 1, "widen diff count={count}");
            check(&src, &dst);
        }
    }

    #[test]
    fn scan_changed_ranges_round_trip() {
        use std::sync::atomic::AtomicU64;
        const TAG: u32 = 0x5649_4557;
        for &step in &[32usize, 16usize] {
            let count = 10u32;
            let mut mem = vec![0u8; count as usize * step];
            let keys: Vec<AtomicU64> = (0..count).map(|_| AtomicU64::new(0)).collect();
            let put = |mem: &mut [u8], idx: usize, tag: u32, key: u64| {
                let off = idx * step;
                mem[off..off + 4].copy_from_slice(&tag.to_le_bytes());
                mem[off + 4..off + 12].copy_from_slice(&key.to_le_bytes());
            };
            // Slot 0: unchanged valid
            put(&mut mem, 0, TAG, 0x1001);
            keys[0].store(0x1001, Ordering::Relaxed);
            // Slot 1: unchanged empty
            // Slot 2: changed valid
            put(&mut mem, 2, TAG, 0x2002);
            keys[2].store(0x1111, Ordering::Relaxed);
            // Slot 3: cleared (was live in keys)
            keys[3].store(0x3003, Ordering::Relaxed);
            // Slot 5: key==0 with TAG should be treated as null (unchanged when cur==0)
            put(&mut mem, 5, TAG, 0);
            // Slot 7: newly populated
            put(&mut mem, 7, TAG, 0x7007);
            // Slot 9: wrong tag with live cur -> changed
            put(&mut mem, 9, TAG ^ 1, 0x9009);
            keys[9].store(0x9009, Ordering::Relaxed);

            let ranges = [[0u32, 4u32], [5u32, 15u32]]; // clamped at count=10
            let mut out = vec![0u32; 8];
            let mut args = ops::ScanChangedRangesArgs {
                ranges_ptr: ranges.as_ptr() as u64,
                ranges_len: ranges.len() as u64,
                start: mem.as_ptr() as u64,
                step: step as u64,
                keys_ptr: keys.as_ptr() as u64,
                out_idx_ptr: out.as_mut_ptr() as u64,
                out_cap: out.len() as u64,
                out_len: 0,
                count,
                view_tag: TAG,
                ok: 0,
            };
            assert_eq!(
                unsafe { hayt_native_call(ops::OP_SCAN_CHANGED_RANGES, (&raw mut args).cast()) },
                HAYT_MBI_OK
            );
            assert_eq!(args.ok, 1);
            assert_eq!(&out[..args.out_len as usize], &[2, 3, 7, 9]);

            // Overflow returns ok == 0 cleanly.
            let mut small = vec![0u32; 2];
            args.out_idx_ptr = small.as_mut_ptr() as u64;
            args.out_cap = small.len() as u64;
            args.out_len = 99;
            assert_eq!(
                unsafe { hayt_native_call(ops::OP_SCAN_CHANGED_RANGES, (&raw mut args).cast()) },
                HAYT_MBI_OK
            );
            assert_eq!(args.ok, 0);
            assert_eq!(args.out_len, 0);

            // Empty ranges succeeds immediately.
            args.ranges_len = 0;
            args.ok = 0;
            assert_eq!(
                unsafe { hayt_native_call(ops::OP_SCAN_CHANGED_RANGES, (&raw mut args).cast()) },
                HAYT_MBI_OK
            );
            assert_eq!(args.ok, 1);
            assert_eq!(args.out_len, 0);
        }
    }

    #[test]
    fn audio_ops_args_layout() {
        assert_eq!(size_of::<audio::DspConvolveBlockArgs>(), 72);
        assert_eq!(size_of::<audio::XmaOpArgs>(), 80);
    }

    #[test]
    fn dsp_convolve_block_matches_direct_convolution() {
        const B: usize = 1024;
        const N: usize = 2048;
        let ir: Vec<f32> = (0..2500)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 400.0 * (-(i as f32) / 900.0).exp())
            .collect();
        let laid = audio::test_layout(&ir);
        let blocks = laid.len() / N - 1;
        let parts = blocks.max(1);
        let mut h_re = vec![0f32; parts * B];
        let mut h_im = vec![0f32; parts * B];
        for k in 0..blocks {
            let block = &laid[k * N..(k + 1) * N];
            for bin in 0..B {
                let (r, i) = (block[2 * bin], block[2 * bin + 1]);
                h_re[k * B + bin] = if r.is_finite() { r } else { 0.0 };
                h_im[k * B + bin] = if i.is_finite() { i } else { 0.0 };
            }
        }
        let mut x_re = vec![0f32; parts * B];
        let mut x_im = vec![0f32; parts * B];
        let input: Vec<f32> = (0..B * 5)
            .map(|i| ((i * 13 % 29) as f32 - 14.0) / 20.0)
            .collect();
        let mut got = vec![0f32; B * 5];
        let mut head = 0usize;
        for (i, o) in input.chunks(B).zip(got.chunks_mut(B)) {
            head = (head + 1) % parts;
            let mut a = audio::DspConvolveBlockArgs {
                x_re_ptr: x_re.as_mut_ptr() as u64,
                x_im_ptr: x_im.as_mut_ptr() as u64,
                h_re_ptr: h_re.as_ptr() as u64,
                h_im_ptr: h_im.as_ptr() as u64,
                input_ptr: i.as_ptr() as u64,
                output_ptr: o.as_mut_ptr() as u64,
                parts: parts as u32,
                head: head as u32,
                gain_bits: 1.0f32.to_bits(),
                silent: 0,
                ok: 0,
            };
            assert_eq!(
                unsafe { hayt_native_call(audio::OP_DSP_CONVOLVE_BLOCK, (&raw mut a).cast()) },
                HAYT_MBI_OK
            );
            assert_eq!(a.ok, 1);
        }
        for n in 0..B * 5 {
            let want: f32 = (0..=n)
                .filter(|&m| n - m < ir.len())
                .map(|m| input[m] * ir[n - m])
                .sum();
            assert!(
                (got[n] - want).abs() < 2e-3,
                "sample {n}: {} vs {want}",
                got[n]
            );
        }
        // Silent block path runs cleanly and updates ring tail.
        head = (head + 1) % parts;
        let mut tail = vec![1f32; B];
        let mut sa = audio::DspConvolveBlockArgs {
            x_re_ptr: x_re.as_mut_ptr() as u64,
            x_im_ptr: x_im.as_mut_ptr() as u64,
            h_re_ptr: h_re.as_ptr() as u64,
            h_im_ptr: h_im.as_ptr() as u64,
            input_ptr: 0,
            output_ptr: tail.as_mut_ptr() as u64,
            parts: parts as u32,
            head: head as u32,
            gain_bits: 1.0f32.to_bits(),
            silent: 1,
            ok: 0,
        };
        assert_eq!(
            unsafe { hayt_native_call(audio::OP_DSP_CONVOLVE_BLOCK, (&raw mut sa).cast()) },
            HAYT_MBI_OK
        );
        assert_eq!(sa.ok, 1);
        assert!(x_re[head * B..(head + 1) * B].iter().all(|&v| v == 0.0));
    }

    #[test]
    fn xma_op_create_decode_flush_drop_round_trip() {
        for &channels in &[1u32, 2u32] {
            let mut a = audio::XmaOpArgs {
                op: audio::XMA_OP_CREATE,
                channels,
                rate: 48_000,
                ..Default::default()
            };
            assert_eq!(
                unsafe { hayt_native_call(audio::OP_XMA_OP, (&raw mut a).cast()) },
                HAYT_MBI_OK
            );
            assert_eq!(a.ok, 1);
            let handle = a.handle;
            assert!(handle >= 1);

            let src = vec![0u8; 32];
            let mut out = vec![0i16; 512 * channels as usize];
            let mut d = audio::XmaOpArgs {
                op: audio::XMA_OP_DECODE,
                handle,
                src_ptr: src.as_ptr() as u64,
                src_len: src.len() as u64,
                bits: (src.len() * 8) as u64,
                out_ptr: out.as_mut_ptr() as u64,
                out_cap: out.len() as u64,
                ..Default::default()
            };
            assert_eq!(
                unsafe { hayt_native_call(audio::OP_XMA_OP, (&raw mut d).cast()) },
                HAYT_MBI_OK
            );
            assert_eq!(d.ok, 1);
            assert_eq!(d.out_len as usize, 512 * channels as usize);

            let mut f = audio::XmaOpArgs {
                op: audio::XMA_OP_FLUSH,
                handle,
                out_ptr: out.as_mut_ptr() as u64,
                out_cap: out.len() as u64,
                ..Default::default()
            };
            assert_eq!(
                unsafe { hayt_native_call(audio::OP_XMA_OP, (&raw mut f).cast()) },
                HAYT_MBI_OK
            );
            assert_eq!(f.ok, 1);
            assert_eq!(f.out_len as usize, 256 * channels as usize);

            let mut dr = audio::XmaOpArgs {
                op: audio::XMA_OP_DROP,
                handle,
                ..Default::default()
            };
            assert_eq!(
                unsafe { hayt_native_call(audio::OP_XMA_OP, (&raw mut dr).cast()) },
                HAYT_MBI_OK
            );
            assert_eq!(dr.ok, 1);

            // Using a dropped handle fails cleanly.
            let mut stale = audio::XmaOpArgs {
                op: audio::XMA_OP_FLUSH,
                handle,
                out_ptr: out.as_mut_ptr() as u64,
                out_cap: out.len() as u64,
                ..Default::default()
            };
            assert_eq!(
                unsafe { hayt_native_call(audio::OP_XMA_OP, (&raw mut stale).cast()) },
                HAYT_MBI_OK
            );
            assert_eq!(stale.ok, 0);
        }
    }
}
