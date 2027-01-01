//! Static TLS of an executable mapped as a DLL.
//!
//! An exe always gets TLS index 0, so title code reaches its thread-local
//! block as `mov r64, gs:[0x58]` (the thread's TLS array) followed by
//! `[r64]`, without reading `_tls_index`. Mapped as a DLL, the image gets
//! another index. Every such load is turned into a call to a thunk that
//! yields `&array[index]` instead, and the image's `_tls_index` (which CRT
//! code does read, and adds to the array pointer) is set to 0.

use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

use anyhow::{Result, bail};
use hayt_pe::ImageInfo;
use hayt_pe::layout::section_flags;
use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_READWRITE,
    VirtualAlloc, VirtualProtect,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

const TLS64_ADDRESS_OF_INDEX: usize = 16;
/// `mov r64, gs:[0x58]` is `65 REX 8B ModRM 25 58 00 00 00`.
const LOAD_LEN: usize = 9;
const THUNK_SIZE: usize = 32;

/// The TLS index the OS gave the title's image (`u32::MAX`: none yet).
/// For `crate::replay` and the recording threads it adds.
static TITLE_INDEX: AtomicU32 = AtomicU32::new(u32::MAX);

/// The `gs:[offset]` of our inline `TEB.TlsSlots` slot holding
/// `&tls_array[TITLE_INDEX]` on every thread (0: fall back to thunks).
static INLINE_TEB_OFFSET: AtomicUsize = AtomicUsize::new(0);

#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn read_gs_qword(offset: usize) -> usize {
    let val: usize;
    // SAFETY: caller passes a valid TEB offset.
    unsafe {
        std::arch::asm!(
            "mov {out}, gs:[{off}]",
            off = in(reg) offset,
            out = out(reg) val,
            options(nostack, readonly, preserves_flags)
        );
    }
    val
}

#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn write_gs_qword(offset: usize, val: usize) {
    // SAFETY: caller passes a valid owned TEB TLS slot offset.
    unsafe {
        std::arch::asm!(
            "mov gs:[{off}], {val}",
            off = in(reg) offset,
            val = in(reg) val,
            options(nostack, preserves_flags)
        );
    }
}

/// Populates the calling thread's inline TEB slot with `&tls_array[TITLE_INDEX]`.
/// Lock-free and touches no Rust std TLS, logging, or allocator so it is safe
/// at the top of `.CRT$XLAV` (`DLL_THREAD_ATTACH`).
pub(crate) fn sync_current_thread() {
    #[cfg(target_arch = "x86_64")]
    {
        let teb_off = INLINE_TEB_OFFSET.load(Ordering::Acquire);
        let idx = TITLE_INDEX.load(Ordering::Relaxed);
        if teb_off != 0 && idx != u32::MAX {
            // SAFETY: reads TEB.ThreadLocalStoragePointer and writes our owned
            // `TEB.TlsSlots[slot]` entry.
            unsafe {
                let array = read_gs_qword(0x58);
                if array != 0 {
                    write_gs_qword(teb_off, array + (idx as usize) * 8);
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
fn try_alloc_inline_teb_offset() -> Option<(u32, usize)> {
    use windows_sys::Win32::System::Threading::{
        TLS_OUT_OF_INDEXES, TlsAlloc, TlsFree, TlsGetValue, TlsSetValue,
    };
    if std::env::var("HAYT_TLS_INLINE").as_deref() == Ok("0") {
        return None;
    }
    // SAFETY: allocates a process-lifetime TLS slot in `TEB.TlsSlots` (0..64)
    // and validates that Win64 `gs:[0x1480 + slot * 8]` aliases it cleanly.
    unsafe {
        let slot = TlsAlloc();
        if slot == TLS_OUT_OF_INDEXES || slot >= 64 {
            if slot != TLS_OUT_OF_INDEXES {
                TlsFree(slot);
            }
            return None;
        }
        let teb_off = 0x1480usize + (slot as usize) * 8;
        const SENTINEL_A: usize = 0x5A17_C0DE_1234_5678;
        const SENTINEL_B: usize = 0xA5E8_3F21_8765_4321;
        TlsSetValue(slot, SENTINEL_A as *mut c_void);
        let ok_a = read_gs_qword(teb_off) == SENTINEL_A;
        write_gs_qword(teb_off, SENTINEL_B);
        let ok_b = TlsGetValue(slot) as usize == SENTINEL_B;
        TlsSetValue(slot, std::ptr::null_mut());
        if !ok_a || !ok_b {
            TlsFree(slot);
            tracing::warn!("inline TEB TLS self-test failed; falling back to thunks");
            return None;
        }
        Some((slot, teb_off))
    }
}

/// The slot of the thread's TLS array that holds the title's static TLS
/// block (`gs:[0x58]` then `[index]`): what the title's `[gs:58h][0]`
/// reads once its loads are redirected. `None` before the image is mapped,
/// or if it has no static TLS.
pub fn title_tls_index() -> Option<u32> {
    let index = TITLE_INDEX.load(std::sync::atomic::Ordering::Relaxed);
    (index != u32::MAX).then_some(index)
}

/// Redirects the image's TLS-array loads if the OS gave it an index other
/// than 0. Returns the number of loads patched.
///
/// # Safety
/// `base` is the image `info` describes, mapped and not yet running.
pub(crate) unsafe fn redirect(base: usize, info: &ImageInfo) -> Result<usize> {
    let Some(tls) = &info.tls else { return Ok(0) };
    // SAFETY: the TLS directory and the index it points to are in the image;
    // the OS relocated the pointer and wrote the index.
    let index_at = unsafe {
        ((base + tls.directory_rva as usize + TLS64_ADDRESS_OF_INDEX) as *const usize).read()
    } as *mut u32;
    // SAFETY: as above.
    let index = unsafe { index_at.read() };
    TITLE_INDEX.store(index, std::sync::atomic::Ordering::Relaxed);
    if index == 0 {
        return Ok(0);
    }
    #[cfg(target_arch = "x86_64")]
    let inline = try_alloc_inline_teb_offset();
    #[cfg(not(target_arch = "x86_64"))]
    let inline: Option<(u32, usize)> = None;
    let thunks = if let Some((_, teb_off)) = inline {
        INLINE_TEB_OFFSET.store(teb_off, Ordering::Release);
        sync_current_thread();
        None
    } else {
        Some(thunks(near(base, info.size_of_image as usize)?, index)?)
    };
    let mut patched = 0;
    for section in info
        .sections
        .iter()
        .filter(|s| s.characteristics & section_flags::MEM_EXECUTE != 0)
    {
        let start = base + section.rva as usize;
        let len = section.virtual_size as usize;
        let mut old = 0;
        // SAFETY: the section is part of the mapped image.
        if unsafe { VirtualProtect(start as _, len, PAGE_EXECUTE_READWRITE, &mut old) } == 0 {
            bail!(
                "VirtualProtect(code) failed: {}",
                std::io::Error::last_os_error()
            );
        }
        // SAFETY: writable now, and no title code runs yet.
        let code = unsafe { std::slice::from_raw_parts_mut(start as *mut u8, len) };
        patched += match (inline, thunks) {
            (Some((_, teb_off)), _) => patch_inline(code, teb_off as u32),
            (None, Some(thunks)) => patch(code, start, thunks),
            (None, None) => unreachable!(),
        };
        // SAFETY: restoring the protection we changed; flushing our own code.
        unsafe {
            VirtualProtect(start as _, len, old, &mut old);
            FlushInstructionCache(GetCurrentProcess(), start as _, len);
        }
    }
    // SAFETY: see `index_at`; `.data` is writable.
    unsafe { index_at.write(0) };
    if let Some((slot, teb_off)) = inline {
        tracing::info!(
            index,
            slot,
            teb_offset = format_args!("{teb_off:#x}"),
            patched,
            "static TLS redirected inline via TEB slot"
        );
    } else {
        tracing::info!(index, patched, "static TLS redirected");
    }
    Ok(patched)
}

/// Rewrites each `mov r64, gs:[0x58]` in `code` in place to `mov r64, gs:[teb_off]`.
fn patch_inline(code: &mut [u8], teb_off: u32) -> usize {
    let disp = teb_off.to_le_bytes();
    let mut count = 0;
    let mut i = 0;
    while i + LOAD_LEN <= code.len() {
        let c = &code[i..i + LOAD_LEN];
        let rex = c[1];
        let reg = usize::from((c[3] >> 3) & 7) | if rex & 4 != 0 { 8 } else { 0 };
        if c[0] == 0x65
            && (rex == 0x48 || rex == 0x4C)
            && c[2] == 0x8B
            && c[3] & 0xC7 == 0x04
            && c[4..] == [0x25, 0x58, 0, 0, 0]
            && reg != 4
        {
            code[i + 5..i + 9].copy_from_slice(&disp);
            count += 1;
            i += LOAD_LEN;
        } else {
            i += 1;
        }
    }
    count
}

/// Rewrites each `mov r64, gs:[0x58]` in `code` (at address `at`) as
/// `call thunks[r]; nop4`. `thunks` must be within 2 GiB of `code`.
fn patch(code: &mut [u8], at: usize, thunks: usize) -> usize {
    let mut count = 0;
    let mut i = 0;
    while i + LOAD_LEN <= code.len() {
        let c = &code[i..i + LOAD_LEN];
        let rex = c[1];
        let reg = usize::from((c[3] >> 3) & 7) | if rex & 4 != 0 { 8 } else { 0 };
        // shortcut: a byte match, not a decode. In the title all
        // 53,246 hits are instruction starts and none is missed (checked
        // against a full disassembly); decode .text if a title shows one.
        if c[0] == 0x65
            && (rex == 0x48 || rex == 0x4C)
            && c[2] == 0x8B
            && c[3] & 0xC7 == 0x04
            && c[4..] == [0x25, 0x58, 0, 0, 0]
            && reg != 4
        {
            let rel = (thunks + reg * THUNK_SIZE) as i64 - (at + i + 5) as i64;
            code[i] = 0xE8;
            code[i + 1..i + 5].copy_from_slice(&(rel as i32).to_le_bytes());
            code[i + 5..i + 9].copy_from_slice(&[0x0F, 0x1F, 0x40, 0x00]);
            count += 1;
            i += LOAD_LEN;
        } else {
            i += 1;
        }
    }
    count
}

/// Fills `block` with one thunk per register: `mov r, gs:[0x58];
/// lea r, [r + index * 8]; ret` (flags untouched, like the load it replaces).
fn thunks(block: *mut u8, index: u32) -> Result<usize> {
    let disp = (index * 8).to_le_bytes();
    for reg in 0..16u8 {
        let (r, low) = (reg >> 3, reg & 7);
        let mut code = vec![0x65, 0x48 | r << 2, 0x8B, low << 3 | 4, 0x25, 0x58, 0, 0, 0];
        code.extend([0x48 | r << 2 | r, 0x8D, 0x80 | low << 3 | low]);
        if low == 4 {
            code.push(0x24); // SIB: [r12 + disp32]
        }
        code.extend(disp);
        code.push(0xC3);
        // SAFETY: `block` holds 16 thunks and is still writable.
        unsafe {
            std::ptr::copy_nonoverlapping(
                code.as_ptr(),
                block.add(usize::from(reg) * THUNK_SIZE),
                code.len(),
            )
        };
    }
    let mut old = 0;
    // SAFETY: `block` is our allocation of one page.
    if unsafe { VirtualProtect(block as _, 4096, PAGE_EXECUTE_READ, &mut old) } == 0 {
        bail!(
            "VirtualProtect(TLS thunks) failed: {}",
            std::io::Error::last_os_error()
        );
    }
    Ok(block as usize)
}

/// One writable page within `rel32` reach of `[base, base + size)`. Leaked:
/// title code calls into it for the life of the process.
pub(crate) fn near(base: usize, size: usize) -> Result<*mut u8> {
    near_image(base, size, 4096)
}

/// Writable storage within the reach of a relative branch from the image.
pub(crate) fn near_image(base: usize, size: usize, bytes: usize) -> Result<*mut u8> {
    const GRANULE: usize = 0x1_0000;
    // The search spans 1 GiB each side, so every call site stays in reach.
    if size >= 1 << 30 {
        bail!("image too large for TLS thunks within rel32 reach");
    }
    let above = (base + size).next_multiple_of(GRANULE);
    // All of below first. FEX, with its disk cache and multiblock translation
    // (as a launch has them), follows a direct jump to a higher address and
    // then reads all the memory from the jump up to there: a page above the
    // image with nothing mapped in between ends the translator.
    const STEPS: usize = 1 << 14;
    let below = (0..STEPS).filter_map(|k| base.checked_sub(bytes.next_multiple_of(GRANULE) + k * GRANULE));
    for hint in below.chain((0..STEPS).map(|k| above + k * GRANULE)) {
        // SAFETY: a fresh allocation at a free address, or null.
        let p = unsafe { VirtualAlloc(hint as *const c_void, bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) };
        if !p.is_null() {
            return Ok(p.cast());
        }
    }
    bail!("no free page near the image for TLS thunks")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_page_near_an_image_lies_below_it_while_there_is_room() {
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
        // Taken right below what stands for the image, free from it on.
        // SAFETY: addresses of our own, given back and the lower half reserved.
        let taken = unsafe {
            let both = VirtualAlloc(std::ptr::null(), 0x2_0000, MEM_RESERVE, PAGE_READWRITE);
            assert!(!both.is_null());
            VirtualFree(both, 0, MEM_RELEASE);
            VirtualAlloc(both, 0x1_0000, MEM_RESERVE, PAGE_READWRITE)
        } as usize;
        assert_ne!(taken, 0);
        let image = taken + 0x1_0000;
        let page = near_image(image, 0, 0x1000).unwrap() as usize;
        assert!(page < taken, "{page:#x} for an image at {image:#x}");
        assert!(image - page < 1 << 30);
    }

    /// Reads the thread's TLS array pointer the way title code does.
    fn tls_array() -> usize {
        let array: usize;
        // SAFETY: reads TEB.ThreadLocalStoragePointer.
        #[cfg(target_arch = "x86_64")]
        unsafe { std::arch::asm!("mov {}, gs:[0x58]", out(reg) array) };
        #[cfg(target_arch = "arm64ec")]
        unsafe { std::arch::asm!("ldr {}, [x18, #0x58]", out(reg) array) };
        array
    }

    #[test]
    fn loads_become_calls_that_yield_the_title_slot() {
        let page = near(tls_array as *const () as usize, 0).unwrap();
        let thunks = thunks(near(page as usize, 4096).unwrap(), 3).unwrap();
        // (before the load, REX, ModRM, after the load): each case returns
        // the loaded register in rax; r12 is saved, being callee-saved.
        let cases: [(&[u8], u8, u8, &[u8]); 3] = [
            (&[], 0x48, 0x04, &[0xC3]),                   // rax
            (&[], 0x4C, 0x04, &[0x4C, 0x89, 0xC0, 0xC3]), // r8
            (
                &[0x41, 0x54],
                0x4C,
                0x24,
                &[0x4C, 0x89, 0xE0, 0x41, 0x5C, 0xC3],
            ), // r12
        ];
        for (before, rex, modrm, after) in cases {
            let mut code = before.to_vec();
            code.extend([0x65, rex, 0x8B, modrm, 0x25, 0x58, 0, 0, 0]);
            code.extend(after);
            // SAFETY: the page is ours and writable.
            let bytes = unsafe { std::slice::from_raw_parts_mut(page, code.len()) };
            bytes.copy_from_slice(&code);
            assert_eq!(patch(bytes, page as usize, thunks), 1);
            let mut old = 0;
            // SAFETY: our page, made executable to run the patched code.
            unsafe { VirtualProtect(page as _, 4096, PAGE_EXECUTE_READ, &mut old) };
            // SAFETY: the page holds the patched load and a return.
            let f: extern "system" fn() -> usize = unsafe { std::mem::transmute(page) };
            assert_eq!(f(), tls_array() + 3 * 8, "REX {rex:#x} ModRM {modrm:#x}");
            // SAFETY: our page again.
            unsafe { VirtualProtect(page as _, 4096, PAGE_READWRITE, &mut old) };
        }
    }

    #[test]
    fn patch_inline_rewrites_gs_offset_in_place() {
        let mut code = vec![
            0x65, 0x48, 0x8B, 0x04, 0x25, 0x58, 0x00, 0x00, 0x00, // mov rax, gs:[0x58]
            0x65, 0x4C, 0x8B, 0x0C, 0x25, 0x58, 0x00, 0x00, 0x00, // mov r9, gs:[0x58]
            0x65, 0x48, 0x8B, 0x24, 0x25, 0x58, 0x00, 0x00, 0x00, // mov rsp, gs:[0x58] (ignored)
        ];
        assert_eq!(patch_inline(&mut code, 0x1498), 2);
        assert_eq!(&code[5..9], &0x1498u32.to_le_bytes());
        assert_eq!(&code[14..18], &0x1498u32.to_le_bytes());
        assert_eq!(&code[23..27], &0x58u32.to_le_bytes());
    }
}
