//! OS virtual memory helpers for `hayt-gpu`: `hayt-platform` on macOS ARM64,
//! `VirtualAlloc` / `VirtualFree` on Windows.

/// Allocates `bytes` of zeroed, read-write, page-aligned memory.
/// Returns a null pointer on failure.
pub(crate) fn alloc_rw(bytes: usize) -> *mut u8 {
    if bytes == 0 {
        return std::ptr::null_mut();
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
        };
        // SAFETY: reserves and commits a fresh anonymous RW region.
        unsafe { VirtualAlloc(std::ptr::null(), bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }
            .cast::<u8>()
    }
    #[cfg(target_os = "macos")]
    {
        use hayt_platform::mem::{Protect, alloc};
        // SAFETY: `at = None` lets the OS pick a fresh anonymous RW region.
        unsafe { alloc(None, bytes, Protect::READ_WRITE) }.unwrap_or(std::ptr::null_mut())
    }
    #[cfg(not(any(windows, target_os = "macos")))]
    {
        panic!("hayt_gpu::os_mem::alloc_rw: unsupported platform");
    }
}

/// Releases a region previously returned by [`alloc_rw`].
///
/// # Safety
/// `ptr` must be null or the base pointer returned by [`alloc_rw`] with the same `bytes`.
pub(crate) unsafe fn free_rw(ptr: *mut u8, bytes: usize) {
    if ptr.is_null() {
        return;
    }
    #[cfg(windows)]
    {
        let _ = bytes;
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
        // SAFETY: caller owns the allocation returned by `alloc_rw`.
        unsafe {
            VirtualFree(ptr.cast(), 0, MEM_RELEASE);
        }
    }
    #[cfg(target_os = "macos")]
    {
        // SAFETY: caller owns the allocation returned by `alloc_rw` with length `bytes`.
        let _ = unsafe { hayt_platform::mem::release(ptr, bytes) };
    }
    #[cfg(not(any(windows, target_os = "macos")))]
    {
        let _ = bytes;
        panic!("hayt_gpu::os_mem::free_rw: unsupported platform");
    }
}

/// Allocates `bytes` aligned to `align` (must be a power of two >= OS page size).
/// Returns `(ptr, alloc_len)` where `alloc_len` must be passed back to [`free_rw`].
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn alloc_rw_page_aligned(bytes: usize) -> (*mut u8, usize) {
    let page = 16 * 1024;
    let rounded = bytes.div_ceil(page).saturating_mul(page);
    (alloc_rw(rounded), rounded)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alloc_and_free_round_trip() {
        let (ptr, len) = alloc_rw_page_aligned(64 * 1024);
        assert!(!ptr.is_null());
        // SAFETY: `ptr` is valid for `len` bytes.
        unsafe {
            ptr.write(0x5a);
            ptr.add(len - 1).write(0xa5);
            assert_eq!(ptr.read(), 0x5a);
            assert_eq!(ptr.add(len - 1).read(), 0xa5);
            free_rw(ptr, len);
        }
    }
}
