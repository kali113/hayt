//! Texture contents the title writes itself (decision 0007, "Texture
//! memory"): streamed pages, layout-library copies, movie frames, glyph
//! atlases. Such a texture lives in console memory in its tiled layout;
//! before a submission samples its host copy, the memory is detiled into a
//! staging buffer when its content changed, and the staging buffer is
//! copied into the host texture.
//!
//! "Changed" means a page of the memory changed since the last detiling
//! ([`crate::watch`], which follows writes through every mapping of the
//! same physical pages) in the runtime's memory; elsewhere, the whole memory
//! compared with the bytes last detiled at every submission that samples it.
//!
//! Both refresh paths detile only the subresources whose bytes changed: the
//! tracked one those whose bytes hash differently from the bytes last
//! detiled (or, for a subresource that owns a changed page, only the rows
//! whose tiled bytes changed, copied through a `D3D12_BOX`), the compared
//! one those that a differing run touches. A change inside one mip does not
//! detile the others.
//!
//! shortcut: a change to an untracked texture, or to a page the subresource
//! shares with other data, detiles the whole subresource.
//!
//! Textures read through descriptor tables are brought up to date, and for
//! shaders that index the heap themselves every texture with a resource
//! object the heap views (`crate::bindless`); textures the title placed in
//! memory itself are not made for the heap (see `descriptor::host`). Plane
//! 0 is uploaded (every mip and array slice), depth and stencil planes are
//! not.
#[cfg(test)]
use crate::object::This;

use std::sync::{ Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;


macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

/// A texture's upload state: how a staging buffer lays out the host
/// texture's subresources, and what was last detiled. The buffer itself is
/// taken for each upload from a small pool shared by all textures
/// ([`staging_buffer`]; kept for each texture's life, the buffers took its
/// size again in system memory: 2.6-2.8 GB with placed textures made on
/// read, run integ2).
pub(crate) struct Staging {
    /// A staging buffer's bytes.
    size: u64,
    footprints: Vec<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>,
    rows: Vec<u32>,
    layout: hayt_formats::texture::Layout,
    /// Mips per array slice.
    mips: u32,
    memory: *const u8,
    /// The memory's pages changed since detiled (none: not the runtime's
    /// memory, compared instead).
    tracked: Option<crate::watch::Tracked>,
    /// True once real readable title memory has been uploaded at least once.
    uploaded_once: std::sync::atomic::AtomicBool,
    /// Forces a refresh on the next pass even when a tracker reports clean
    /// (e.g. a pre-staged worker upload was discarded before reaching the GPU).
    force_refresh: std::sync::atomic::AtomicBool,
    /// Last `crate::queue::presented()` frame on which an untracked check ran.
    checked_frame: std::sync::atomic::AtomicU64,
    /// Per subresource, the bytes of the texture's memory it lies in (from
    /// its start, whole layout blocks); empty where the layout gives none.
    spans: Vec<(usize, usize)>,
    last: Mutex<Last>,
    /// Uploads [`record_upload`] recorded, and the subresources they
    /// copied.
    uploads: std::sync::atomic::AtomicU64,
    copied: std::sync::atomic::AtomicU64,
}

/// What was last detiled for one subresource of tracked memory.
#[derive(Clone, Copy, PartialEq, Eq, Default)]
enum TrackedSubresource {
    /// Never uploaded, or last upload failed, or uploaded via the whole-page
    /// bypass without a content digest.
    #[default]
    Unknown,
    /// Last successfully uploaded bytes had this BLAKE3 digest.
    Hashed(blake3::Hash),
    /// Last successfully uploaded bytes were all zeros (including unmapped
    /// pages), so an all-unmapped or all-zero refresh needs no detile.
    AllZero,
    /// mac (`HAYT_NMT_TEX=compare`): last successfully uploaded bytes are
    /// those kept in [`Last::kept`].
    Kept,
}

/// What was last detiled. Memory not tracked keeps the bytes (compared to
/// tell a change: hashing them ran at 0.45 GB/s under Wine on Rosetta, where
/// no memory is tracked); tracked memory tells from its pages that it
/// changed, keeps nothing (`read` stays empty), and hashes each
/// subresource's bytes.
#[derive(Default)]
struct Last {
    /// Untracked memory: the bytes last detiled; `valid` while they are the
    /// memory's (not before the first read, nor after a read that failed
    /// part way).
    read: Vec<u8>,
    valid: bool,
    /// A refresh compares `read` (taken out) with the memory on several
    /// workers, the lock let go meanwhile: a refresh that finds this set
    /// leaves the texture to it (it would have waited for it, then found
    /// nothing new).
    comparing: bool,
    /// Something was detiled (bytes or zeros), so the staging buffer holds
    /// the memory as it was then.
    uploaded: bool,
    /// Tracked memory: per-subresource content state last detiled.
    states: Vec<TrackedSubresource>,
    /// mac (`HAYT_NMT_TEX=compare`): tracked memory, per subresource, the
    /// bytes last read for it ([`TrackedSubresource::Kept`] while they are
    /// those last detiled).
    kept: Vec<Option<crate::nmt_tex::Kept>>,
    /// Tracked memory: 64 KiB page numbers known to be unmapped from earlier
    /// `take_split` calls, cleared when a later `take_split` reports them
    /// mapped.
    unmapped: std::collections::BTreeSet<usize>,
}




















// SAFETY: the title memory is only read, under `last`'s lock.
unsafe impl Send for Staging {}
// SAFETY: as above.
unsafe impl Sync for Staging {}




/// [`title_written`] for a texture with resource flags `flags`.
pub(crate) fn flags_title_written(flags: u32) -> bool {
    const TARGET_DEPTH_UNORDERED: u32 = 0x7;
    flags & TARGET_DEPTH_UNORDERED == 0
}









/// The uploads [`record_upload`] recorded into `resource`'s host texture
/// (tests: counts of their own texture, whatever other tests upload
/// meanwhile).
#[cfg(test)]
pub(crate) fn uploads(resource: This) -> u64 {
    let staging = crate::resource::host_copy(resource).and_then(|c| c.staging.lock().unwrap_or_else(|e| e.into_inner()).clone());
    staging.map_or(0, |s| s.uploads.load(std::sync::atomic::Ordering::Relaxed))
}

/// The subresources those uploads copied (tests, as [`uploads`]).
#[cfg(test)]
pub(crate) fn copied(resource: This) -> u64 {
    let staging = crate::resource::host_copy(resource).and_then(|c| c.staging.lock().unwrap_or_else(|e| e.into_inner()).clone());
    staging.map_or(0, |s| s.copied.load(std::sync::atomic::Ordering::Relaxed))
}





/// `HAYT_NMT_COPIES=wide` (`crate::nmt_copies::cut`):
/// the texture workers, for the pieces of a big copy.
pub(crate) fn worker_pool() -> Option<&'static rayon::ThreadPool> {
    workers()
}

/// The texture workers: a quarter of the CPUs, four at most, unless
/// `HAYT_TEXTURE_WORKERS` asks for another count
/// (`crate::mac_switches::texture_workers`); none where that is
/// fewer than two, the work then running on the submitting thread. The same
/// threads run the parallel refreshes and copy-backs of buffer copies and
/// the placed views' slots ([`in_parallel`]).
fn workers() -> Option<&'static rayon::ThreadPool> {
    static WORKERS: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();
    WORKERS
        .get_or_init(|| {
            // 16 when the count cannot be had: a quarter of that is the four
            // the uploads ran on then.
            let cpus = std::thread::available_parallelism().map_or(16, |n| n.get());
            let asked = std::env::var("HAYT_TEXTURE_WORKERS").ok();
            let threads = crate::mac_switches::texture_workers(asked.as_deref(), cpus)?;
            if let Some(asked) = &asked {
                tracing::info!(
                    threads,
                    asked,
                    cpus,
                    "HAYT_TEXTURE_WORKERS: the worker threads that read, hash and detile changed textures and \
                     split buffer refreshes and copy-backs, the submitting thread not among them"
                );
            }
            match rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .thread_name(|i| format!("texture worker {i}"))
                .build()
            {
                Ok(pool) => Some(pool),
                Err(error) => {
                    tracing::warn!(%error, "could not start texture workers");
                    None
                }
            }
        })
        .as_ref()
}







thread_local! {
    static SCRATCH: std::cell::Cell<Vec<u8>> = const { std::cell::Cell::new(Vec::new()) };
}






thread_local! {
    /// Where [`read_changed`] reads a chunk (`COMPARE_CHUNK` bytes).
    static COMPARE_SCRATCH: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}









/// Whether `[at, at + len)` is committed, readable memory (streamed textures
/// may be unmapped until their pages arrive).
pub(crate) fn committed(at: *const u8, len: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_NOACCESS, VirtualQuery,
    };
    let mut p = at as usize;
    let Some(end) = p.checked_add(len) else {
        return false;
    };
    while p < end {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(p as *const _, &mut info, size_of_val(&info)) };
        let unreadable = info.Protect == 0
            || info.Protect & (PAGE_NOACCESS | PAGE_GUARD) != 0;
        if n == 0 || info.State != MEM_COMMIT || unreadable {
            return false;
        }
        let next = (info.BaseAddress as usize).saturating_add(info.RegionSize);
        if next <= p {
            return false;
        }
        p = next;
    }
    true
}


#[cfg(test)]
thread_local! {
    /// Tests of the unmapped split's path: [`split_unmapped`] on for this
    /// thread, whatever the environment says.
    static SPLIT_IN_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}


#[cfg(test)]
thread_local! {
    /// Tests of the dirty rows' path: [`dirty_rows_enabled`] on for
    /// this thread, whatever the environment says.
    pub(crate) static ROWS_IN_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}





#[cfg(test)]
pub(crate) mod tests {
    #[allow(unused_imports)]
    use crate::object::This;
    #[allow(unused_imports)]
    use std::sync::Arc;
    use super::*;

    pub(crate) fn untracked_bytes(staging: &Staging) -> Vec<(usize, usize)> {
        let start = staging.memory as usize;
        staging
            .tracked
            .as_ref()
            .unwrap()
            .untracked(start, start + staging.layout.size as usize)
    }















    #[test]
    fn committed_rejects_overflow_and_noaccess_pages() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc,
            VirtualFree,
        };
        assert!(!committed(usize::MAX as *const u8, 16));
        // SAFETY: reserving and committing one private page for the test, freed below.
        let noaccess =
            unsafe { VirtualAlloc(std::ptr::null(), 4096, MEM_RESERVE | MEM_COMMIT, PAGE_NOACCESS) };
        assert!(!noaccess.is_null());
        assert!(!committed(noaccess.cast::<u8>(), 4096));
        // SAFETY: freeing the allocation above.
        unsafe { VirtualFree(noaccess, 0, MEM_RELEASE) };

        // Negative control: a readable committed page still passes.
        // SAFETY: reserving and committing one private page for the test, freed below.
        let rw =
            unsafe { VirtualAlloc(std::ptr::null(), 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!rw.is_null());
        assert!(committed(rw.cast::<u8>(), 4096));
        // SAFETY: freeing the allocation above.
        unsafe { VirtualFree(rw, 0, MEM_RELEASE) };
    }



    /// A reservation split into single-page placeholders backed by one section,
    /// mirroring `xmem`'s physical-page views so `Staging::refresh_now` can be
    /// tested directly against mapped and unmapped 64 KiB pages.
    struct PlaceholderPages {
        base: usize,
        pages: usize,
        section: windows_sys::Win32::Foundation::HANDLE,
        mapped: Vec<bool>,
    }

    impl PlaceholderPages {
        fn new(pages: usize) -> Self {
            use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
            use windows_sys::Win32::System::Memory::{
                CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE, MEM_RESERVE,
                MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, PAGE_READWRITE, SEC_COMMIT, VirtualAlloc2,
                VirtualFree,
            };
            use windows_sys::Win32::System::Threading::GetCurrentProcess;
            let page = crate::watch::PAGE;
            let total = pages * page;
            // SAFETY: reserves a fresh placeholder region for this test.
            let base = unsafe {
                VirtualAlloc2(
                    GetCurrentProcess(),
                    std::ptr::null(),
                    total,
                    MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                    PAGE_NOACCESS,
                    std::ptr::null_mut(),
                    0,
                )
            } as usize;
            assert!(base != 0 && base.is_multiple_of(page));
            for k in 0..pages.saturating_sub(1) {
                // SAFETY: splits each 64 KiB page off the placeholder.
                let ok = unsafe {
                    VirtualFree(
                        (base + k * page) as *mut _,
                        page,
                        MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                    )
                };
                assert_ne!(ok, 0);
            }
            // SAFETY: creates a private pagefile-backed section for this test.
            let section = unsafe {
                CreateFileMappingW(
                    INVALID_HANDLE_VALUE,
                    std::ptr::null(),
                    PAGE_READWRITE | SEC_COMMIT,
                    (total as u64 >> 32) as u32,
                    total as u32,
                    std::ptr::null(),
                )
            };
            assert!(!section.is_null());
            Self {
                base,
                pages,
                section,
                mapped: vec![false; pages],
            }
        }

        fn map(&mut self, index: usize, fill: u8) {
            use windows_sys::Win32::System::Memory::{
                MEM_REPLACE_PLACEHOLDER, MapViewOfFile3, PAGE_READWRITE,
            };
            use windows_sys::Win32::System::Threading::GetCurrentProcess;
            let page = crate::watch::PAGE;
            let at = self.base + index * page;
            assert!(!self.mapped[index]);
            // SAFETY: replaces the `index`-th single-page placeholder with the
            // matching slice of `self.section`.
            let view = unsafe {
                MapViewOfFile3(
                    self.section,
                    GetCurrentProcess(),
                    at as *const _,
                    (index * page) as u64,
                    page,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                )
            };
            assert_eq!(view.Value as usize, at);
            // SAFETY: freshly mapped writable 64 KiB page.
            unsafe { (at as *mut u8).write_bytes(fill, page) };
            self.mapped[index] = true;
            crate::watch::title_memory_remapped(at, page);
        }

        fn unmap(&mut self, index: usize) {
            use windows_sys::Win32::System::Memory::{
                MEM_PRESERVE_PLACEHOLDER, MEMORY_MAPPED_VIEW_ADDRESS, UnmapViewOfFile2,
            };
            use windows_sys::Win32::System::Threading::GetCurrentProcess;
            let page = crate::watch::PAGE;
            let at = self.base + index * page;
            assert!(self.mapped[index]);
            crate::watch::title_memory_remapped(at, page);
            // SAFETY: unmaps our view back to a single-page placeholder.
            let ok = unsafe {
                UnmapViewOfFile2(
                    GetCurrentProcess(),
                    MEMORY_MAPPED_VIEW_ADDRESS { Value: at as *mut _ },
                    MEM_PRESERVE_PLACEHOLDER,
                )
            };
            assert_ne!(ok, 0);
            self.mapped[index] = false;
        }
    }

    impl Drop for PlaceholderPages {
        fn drop(&mut self) {
            use windows_sys::Win32::Foundation::CloseHandle;
            use windows_sys::Win32::System::Memory::{
                MEM_RELEASE, MEMORY_MAPPED_VIEW_ADDRESS, UnmapViewOfFile2, VirtualFree,
            };
            use windows_sys::Win32::System::Threading::GetCurrentProcess;
            let page = crate::watch::PAGE;
            for index in 0..self.pages {
                let at = self.base + index * page;
                if self.mapped[index] {
                    // SAFETY: releases our mapped view without preserving it.
                    unsafe {
                        UnmapViewOfFile2(
                            GetCurrentProcess(),
                            MEMORY_MAPPED_VIEW_ADDRESS { Value: at as *mut _ },
                            0,
                        );
                    }
                } else {
                    // SAFETY: releases our split single-page placeholder.
                    unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
                }
            }
            // SAFETY: closes our section handle.
            unsafe { CloseHandle(self.section) };
        }
    }


    fn release_staging(object: This, s: Arc<Staging>) {
        if let Some(copy) = crate::resource::host_copy(object) {
            copy.staging.lock().unwrap_or_else(|e| e.into_inner()).take();
        }
        drop(s);
    }



}
