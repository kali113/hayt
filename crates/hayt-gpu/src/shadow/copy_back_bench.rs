//! Integration tests and A/B benchmark for `HAYT_COPY_BACK_SPANS`
//! (`crate::shadow::copy_back_fast`).
//!
//! Run the benchmark alone, in release, under Wine + D3DMetal:
//! `tools/macos/test-wine.sh --release -p hayt-gpu --lib world_marked_and_snapshot_copy_back -- --ignored --nocapture --test-threads=1`

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

use super::*;
use crate::mac_switches::tests::CopyBackSpansHere;
use crate::watch::{PAGE, tests as watch_tests};

fn page_protections(base: usize, n_pages: usize) -> Vec<u32> {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
    (0..n_pages)
        .map(|k| {
            // SAFETY: plain data filled in by the query.
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: a valid out pointer of the right size.
            unsafe {
                VirtualQuery(
                    (base + k * PAGE) as *const _,
                    &mut info,
                    size_of_val(&info),
                )
            };
            info.Protect
        })
        .collect()
}


fn shadow_bytes(copy: &Shadow) -> Vec<u8> {
    // SAFETY: `copy.data` spans `copy.len` bytes and no submission is running.
    unsafe { std::slice::from_raw_parts(copy.data as *const u8, copy.len as usize).to_vec() }
}

/// Allocates a placeholder reservation of `slots.len()` 64 KiB pages and maps
/// each page `i` as its own `MapViewOfFile3` view onto physical page
/// `slots[i]` of a shared pagefile section (`section_pages` pages).
fn mapped_placeholder_views(section_pages: usize, slots: &[usize]) -> usize {
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER, MEM_RESERVE,
        MEM_RESERVE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc2,
        VirtualFree, MEM_RELEASE,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let total_len = slots.len() * PAGE;
    // SAFETY: a pagefile section and placeholder reservation of our own, split
    // into one view per entry of `slots`.
    unsafe {
        let section = CreateFileMappingW(
            -1isize as _,
            std::ptr::null(),
            PAGE_READWRITE,
            0,
            (section_pages * PAGE) as u32,
            std::ptr::null(),
        );
        assert!(!section.is_null());
        let base = VirtualAlloc2(
            GetCurrentProcess(),
            std::ptr::null(),
            total_len,
            MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
            PAGE_NOACCESS,
            std::ptr::null_mut(),
            0,
        ) as usize;
        assert_ne!(base, 0);
        for (i, &phys) in slots.iter().enumerate() {
            assert!(phys < section_pages);
            let at = base + i * PAGE;
            if i + 1 < slots.len() {
                VirtualFree(at as *mut _, PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);
            }
            let view = MapViewOfFile3(
                section,
                GetCurrentProcess(),
                at as *const _,
                (phys * PAGE) as u64,
                PAGE,
                MEM_REPLACE_PLACEHOLDER,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            );
            assert_eq!(view.Value as usize, at);
        }
        base
    }
}


/// Pages `[0, n_pages)` from `base` whose `armed` state is set (tests).
fn page_armed_flags(copy: &Shadow, base: usize, n_pages: usize) -> Vec<bool> {
    let t = copy.tracked.as_ref().expect("a tracked copy");
    (0..n_pages).map(|p| t.armed_now(base / PAGE + p)).collect()
}

/// The 4 KiB blocks of `[start, end)` whose bytes differ between `a` and `b`
/// (both from `base`).
fn blocks_differing(a: &[u8], b: &[u8], base: usize, start: usize, end: usize) -> u64 {
    const BLOCK: usize = 4096;
    (start / BLOCK..end.div_ceil(BLOCK))
        .filter(|&blk| {
            let (from, to) = ((blk * BLOCK).max(start) - base, ((blk + 1) * BLOCK).min(end) - base);
            a[from..to] != b[from..to]
        })
        .count() as u64
}






