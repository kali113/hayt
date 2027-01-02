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











/// Called before a submission's uploads: the buffers of the last one are
/// free again (the oldest dropped past what any submission needed lately,
/// `KEPT_BYTES` to `KEPT_BYTES_MAX`), and so are its chunks, of which the
/// pool keeps what any submission needed lately, at most `CHUNKS_KEPT` (a
/// peak of 16 held 512 MB for good). Dropping a chunk from the pool frees it
/// only when the lists using it are done: each keeps its own reference
/// (`record_upload`). The big textures' read buffers that no refresh used
/// lately go too, one a call.
#[cfg(test)]
pub(crate) fn recycle() {
    recycle_in(0);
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
    use super::*;

    pub(crate) fn untracked_bytes(staging: &Staging) -> Vec<(usize, usize)> {
        let start = staging.memory as usize;
        staging
            .tracked
            .as_ref()
            .unwrap()
            .untracked(start, start + staging.layout.size as usize)
    }

    /// Simulates unavailable staging space after the texture took its pages.
    pub(crate) fn defer_one_upload(staging: &Staging) {
        let mut attempted = false;
        let (read, upload) = staging.refresh_now(|_, _, _| {
            attempted = true;
            None
        });
        assert!(attempted && read > 0 && upload.is_none());
    }

    #[test]
    fn dirty_rows_switch_is_off_unless_set() {
        // mac: off by default.
        use std::ffi::OsStr;
        assert!(!dirty_rows_from_env(None));
        assert!(dirty_rows_from_env(Some(OsStr::new("1"))));
        assert!(!dirty_rows_from_env(Some(OsStr::new("0"))));
    }

    #[test]
    fn single_page_write_in_bc7_mip_uploads_only_touched_block_rows() {
        // mac: the dirty rows' path is behind `HAYT_DIRTY_ROWS`.
        ROWS_IN_TEST.set(true);
        let Some(_host) = host() else {
            return; // no host GPU here
        };
        let page = crate::watch::PAGE;
        // 512x512 BC7 (format 98, 16 bytes/4x4 block = 128x128 block rows,
        // 256 KiB = 4 pages in SW_64KB_S layout = 0x109).
        let address = crate::watch::tests::pool(8);
        let words: [u32; 14] = [
            3,
            0,
            0,
            0,
            512,
            0,
            512,
            1 | (1 << 16),
            98, // DXGI_FORMAT_BC7_UNORM
            1,
            0,
            0x109, // SW_64KB_S
            0,
            0,
        ];
        let iid = crate::object::guid(
            0x696442be,
            0xa72e,
            0x4059,
            [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
        );
        let mut out = std::ptr::null();
        let hr = crate::resource::create_at_address(
            std::ptr::null(),
            address as u64,
            words.as_ptr().cast(),
            0,
            std::ptr::null(),
            &iid,
            &mut out,
        );
        assert_eq!(hr, 0);
        let tex = crate::resource::host_resource(out).expect("host texture");
        let s = staging(out, &tex).expect("staging");
        assert!(s.tracked.is_some());
        assert_eq!(s.layout.size as usize, 4 * page);
        assert_eq!(s.rows[0], 128, "512 px / 4 px per BC7 block");

        // Initial refresh uploads the entire mip.
        let (read0, upload0) = s.refresh_now(Staging::detile);
        assert_eq!(read0, 4 * page);
        let (_, _, subs0) = upload0.expect("initial upload");
        assert_eq!(subs0, vec![(0, Some(0..128))]);

        // Writing one 64 KiB page (page 2 of 4) touches only half the block rows
        // (64 of 128) and reads only the 2 pages covering that row band (128 KiB),
        // rather than all 256 KiB.
        // SAFETY: page 2 of our 8-page pool.
        unsafe { ((address + 2 * page) as *mut u8).write_bytes(0x5a, page) };
        let (read1, upload1) = s.refresh_now(Staging::detile);
        let (_, _, subs1) = upload1.expect("partial upload");
        assert_eq!(subs1.len(), 1);
        let (sub, band) = &subs1[0];
        assert_eq!(*sub, 0);
        let band = band.as_ref().expect("partial row band");
        assert!(
            !band.is_empty() && band.len() < s.rows[0] as usize,
            "expected partial block-row band, got {band:?} of {}",
            s.rows[0]
        );
        assert!(
            read1 < 4 * page,
            "expected fewer tiled bytes read ({read1}) than full mip ({})",
            4 * page
        );

        // Clean up tracker reference.
        if let Some(copy) = crate::resource::host_copy(out) {
            copy.staging.lock().unwrap_or_else(|e| e.into_inner()).take();
        }
        drop(s);
        crate::object::release(out);
    }

    #[test]
    fn texture_scratch_reuses_growing_buffers_within_the_retained_capacity() {
        let mib = 1 << 20;
        SCRATCH.set(Vec::new());
        drop(Scratch::take(31 * mib));
        drop(Scratch::take(32 * mib));
        let kept = SCRATCH.take();
        assert_eq!(kept.len(), 32 * mib);
        assert!(
            kept.capacity() <= 32 * mib,
            "kept {} bytes",
            kept.capacity()
        );
        drop(kept);
        drop(Scratch::take(33 * mib));
        assert_eq!(SCRATCH.take().capacity(), 0);
    }

    #[test]
    fn parallel_texture_work_reuses_workers_and_finishes_before_returning() {
        use std::collections::HashSet;
        use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

        let workers = Mutex::new(HashSet::new());
        let visits = [const { AtomicUsize::new(0) }; 16];
        for pass in 1..=8 {
            in_parallel(crate::serial_clocks::Parallel::Textures, visits.len(), |i| {
                let _ = workers.lock().unwrap().insert(std::thread::current().id());
                visits[i].fetch_add(1, Relaxed);
            });
            assert!(visits.iter().all(|count| count.load(Relaxed) == pass));
        }
        assert!(workers.into_inner().unwrap().len() <= 4);
    }

    #[test]
    fn subresource_len_stays_inside_staging_total() {
        // A 4x4 RGBA8 texture has RowPitch=256, rows=4, last_row=16 -> total=784.
        // Padded size (1024) must be clamped to 784 so from_raw_parts_mut stays in bounds.
        assert_eq!(subresource_len(0, 256, 4, 1, 784), 784);
        assert_eq!(subresource_len(512, 256, 4, 1, 784), 272);
        assert_eq!(subresource_len(0, 256, 4, 1, 2048), 1024);
    }

    /// `read_changed` over `memory` in chunks of 1000 bytes, the bytes from
    /// `hole` on unreadable (a read of them copies what comes before it and
    /// fails, as the kernel's does): whether the memory changed (any run),
    /// and the bytes read.
    fn changed(last: &mut Last, memory: &[u8], hole: usize) -> (Option<bool>, usize) {
        let read_bytes = std::cell::Cell::new(0);
        let answer = read_changed(last, memory.len(), &mut [0u8; 1000], |at, to| {
            let n = hole.saturating_sub(at).min(to.len());
            to[..n].copy_from_slice(&memory[at..at + n]);
            read_bytes.set(read_bytes.get() + n);
            n == to.len()
        });
        (answer.map(|runs| !runs.is_empty()), read_bytes.get())
    }

    #[test]
    fn untracked_memory_reads_as_changed_once_per_change() {
        let mut last = Last::default();
        let mut memory: Vec<u8> = (0..4500).map(|i| i as u8).collect();
        let all = usize::MAX;
        assert_eq!(
            changed(&mut last, &memory, all),
            (Some(true), 4500),
            "never detiled"
        );
        assert_eq!(last.read, memory);
        // Read once either way, whether or not it changed and wherever: first
        // chunk, last byte of one, first of the next, middle, tail.
        assert_eq!(changed(&mut last, &memory, all), (Some(false), 4500));
        for at in [0, 999, 1000, 2500, 4499] {
            memory[at] ^= 0xff;
            assert_eq!(
                changed(&mut last, &memory, all),
                (Some(true), 4500),
                "at {at}"
            );
            assert_eq!(last.read, memory);
            assert_eq!(changed(&mut last, &memory, all), (Some(false), 4500));
        }
    }

    /// A large memory compared on the workers a part each answers as one
    /// thread does: the same runs, the same bytes kept, and on a page that
    /// is not readable the same verdict on whether `last.read` stays valid.
    #[test]
    fn parts_on_the_workers_answer_as_one_thread_does() {
        let Some(pool) = workers() else {
            return;
        };
        let size = 3 * COMPARE_PART + 12_345;
        let memory: Vec<u8> = (0..size).map(|i| (i % 251) as u8).collect();
        let read_of = |memory: &[u8], hole: usize| {
            let memory = memory.to_vec();
            move |at: usize, to: &mut [u8]| {
                let n = hole.saturating_sub(at).min(to.len());
                to[..n].copy_from_slice(&memory[at..at + n]);
                n == to.len()
            }
        };
        let fresh = || Last {
            read: memory.clone(),
            valid: true,
            ..Last::default()
        };
        // Changes in the first byte, across a chunk and a part boundary,
        // in the middle of a part, and in the tail.
        let mut changed = memory.clone();
        for at in [
            0,
            COMPARE_CHUNK - 1,
            COMPARE_PART - 2,
            COMPARE_PART + 1,
            2 * COMPARE_PART + 77_777,
            size - 1,
        ] {
            changed[at] ^= 0x5a;
        }
        for (now, hole) in [
            (&memory, usize::MAX),
            (&changed, usize::MAX),
            (&changed, 2 * COMPARE_PART + 5),
            (&memory, COMPARE_PART + 5),
        ] {
            let mut one = fresh();
            let mut scratch = vec![0; COMPARE_CHUNK];
            let expected = read_changed(&mut one, size, &mut scratch, read_of(now, hole));
            let lock = Mutex::new(fresh());
            let guard = lock.lock().unwrap();
            let (guard, answer) =
                read_changed_in_parts(&lock, guard, size, pool, read_of(now, hole));
            assert_eq!(answer, expected, "hole at {hole}");
            assert_eq!(guard.valid, one.valid, "hole at {hole}");
            assert!(!guard.comparing);
            if hole == usize::MAX {
                assert_eq!(guard.read, *now);
            }
        }
    }

    /// While a refresh compares a texture's memory on the workers, another
    /// refresh of it finds `comparing` set (with the lock let go) and leaves
    /// the texture to it.
    #[test]
    fn a_refresh_meanwhile_sees_the_texture_being_compared() {
        let Some(pool) = workers() else {
            return;
        };
        let size = COMPARE_PART + 1;
        let lock = Mutex::new(Last {
            read: vec![0; size],
            valid: true,
            ..Last::default()
        });
        let seen = std::sync::atomic::AtomicBool::new(false);
        let guard = lock.lock().unwrap();
        let read = |_, to: &mut [u8]| {
            // The other part may hold it a moment; the refresh's own hold
            // would last until the parts are done.
            let until = std::time::Instant::now() + std::time::Duration::from_secs(1);
            let last = loop {
                if let Ok(last) = lock.try_lock() {
                    break last;
                }
                let now = std::time::Instant::now();
                assert!(now < until, "let go while the parts run");
                std::thread::yield_now();
            };
            let being_compared = last.comparing && last.read.is_empty();
            seen.store(being_compared, std::sync::atomic::Ordering::Relaxed);
            to.fill(0);
            true
        };
        let (guard, answer) = read_changed_in_parts(&lock, guard, size, pool, read);
        assert!(seen.into_inner());
        assert_eq!(answer, Some(Vec::new()));
        assert_eq!(guard.read.len(), size);
        assert!(!guard.comparing);
    }

    #[test]
    fn untracked_memory_reports_the_runs_that_changed() {
        fn read(last: &mut Last, memory: &[u8]) -> Vec<(usize, usize)> {
            let mut scratch = [0u8; 1000];
            read_changed(last, memory.len(), &mut scratch, |at, to| {
                to.copy_from_slice(&memory[at..at + to.len()]);
                true
            })
            .unwrap()
        }
        let mut last = Last::default();
        let mut memory = vec![0u8; 4500];
        // Memory not read whole yet: everything counts as changed, once.
        assert_eq!(read(&mut last, &memory), vec![(0, 4500)]);
        assert_eq!(read(&mut last, &memory), Vec::<(usize, usize)>::new());
        // A run of two bytes, and a lone one at the end of the memory.
        memory[1] = 1;
        memory[2] = 2;
        memory[4499] = 3;
        assert_eq!(read(&mut last, &memory), vec![(1, 2), (4499, 1)]);
        assert_eq!(last.read, memory);
        // A run stops at the scratch's edge; the intersection does not
        // need runs maximal.
        memory[999] = 9;
        memory[1000] = 10;
        assert_eq!(read(&mut last, &memory), vec![(999, 1), (1000, 1)]);
        assert_eq!(last.read, memory);
        // Only the runs' bytes are kept from the read; the rest keep theirs.
        assert_eq!(read(&mut last, &memory), Vec::<(usize, usize)>::new());
    }

    #[test]
    fn changed_runs_touch_only_the_subresources_they_overlap() {
        let runs = [(10usize, 5usize), (100, 1)];
        assert!(touches(&runs, 0, 16));
        assert!(touches(&runs, 14, 20));
        assert!(!touches(&runs, 15, 20));
        assert!(touches(&runs, 0, 200));
        assert!(!touches(&runs, 101, 500));
        assert!(!touches(&runs, 99, 100));
        assert!(!touches(&[], 0, 500));
    }

    #[test]
    fn a_page_that_cannot_be_read_keeps_the_last_bytes_unless_it_overwrote_them() {
        let mut last = Last::default();
        let mut memory = vec![7u8; 4500];
        // Never read: nothing to keep, and nothing detiled.
        assert_eq!(changed(&mut last, &memory, 3000).0, None);
        assert!(!last.valid);
        assert_eq!(changed(&mut last, &memory, 4500).0, Some(true));
        // Unchanged up to the page: what was detiled is still there.
        assert_eq!(changed(&mut last, &memory, 3000).0, None);
        assert!(last.valid);
        assert_eq!(last.read, memory);
        // Changed before the page: `last.read` is half new, and not trusted.
        memory[10] = 8;
        assert_eq!(changed(&mut last, &memory, 3000).0, None);
        assert!(!last.valid);
        // Readable again, the memory as it was then: detiled whatever the
        // bytes of `last.read` say, and once.
        assert_eq!(changed(&mut last, &memory, 4500), (Some(true), 4500));
        assert_eq!(last.read, memory);
        assert_eq!(changed(&mut last, &memory, 4500).0, Some(false));
    }

    #[test]
    fn kernel_reads_refuse_the_pages_committed_refuses() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc,
            VirtualFree, VirtualProtect,
        };
        const PAGE: usize = 4096;
        // SAFETY: reserving and committing three private pages for the test,
        // freed below.
        let base = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                3 * PAGE,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        }
        .cast::<u8>();
        assert!(!base.is_null());
        // SAFETY: the three pages are ours.
        unsafe { base.write_bytes(7, 3 * PAGE) };
        let protect = |protection| {
            let mut old = 0;
            // SAFETY: the middle page of the allocation above.
            let done = unsafe { VirtualProtect(base.add(PAGE).cast(), PAGE, protection, &mut old) };
            assert_ne!(done, 0);
        };
        let read = |at, to: &mut [u8]| crate::host::read_into(base.wrapping_add(at), to);
        let mut last = Last::default();
        let mut scratch = [0u8; PAGE];
        protect(PAGE_NOACCESS);
        assert!(!committed(base, 3 * PAGE));
        assert_eq!(read_changed(&mut last, 3 * PAGE, &mut scratch, read), None);
        protect(PAGE_READWRITE);
        assert!(committed(base, 3 * PAGE));
        assert_eq!(
            read_changed(&mut last, 3 * PAGE, &mut scratch, read),
            Some(vec![(0, 3 * PAGE)])
        );
        assert_eq!(read_changed(&mut last, 3 * PAGE, &mut scratch, read), Some(Vec::new()));
        // Out of reach again: unchanged as far as can be told.
        protect(PAGE_NOACCESS);
        assert_eq!(read_changed(&mut last, 3 * PAGE, &mut scratch, read), None);
        assert!(last.valid);
        // SAFETY: freeing the allocation above.
        unsafe { VirtualFree(base.cast(), 0, MEM_RELEASE) };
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

    #[test]
    fn once_per_frame_skips_repeat_checks_only_after_first_upload() {
        use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
        let uploaded = AtomicBool::new(false);
        let checked = AtomicU64::new(u64::MAX);
        // Before the first real upload, every submission checks.
        assert!(!skip_same_frame(&uploaded, &checked, 10));
        assert!(!skip_same_frame(&uploaded, &checked, 10));
        // After the first real upload, check once on frame 10, skip repeats,
        // and check again once frame advances to 11.
        uploaded.store(true, Relaxed);
        assert!(!skip_same_frame(&uploaded, &checked, 10));
        assert!(skip_same_frame(&uploaded, &checked, 10));
        assert!(skip_same_frame(&uploaded, &checked, 10));
        assert!(!skip_same_frame(&uploaded, &checked, 11));
        assert!(skip_same_frame(&uploaded, &checked, 11));
    }

    #[test]
    fn read_span_skipping_unmapped_splits_mapped_and_unmapped_pages() {
        let page = crate::watch::PAGE;
        let base = 100 * page;
        let backing: Vec<u8> = (0..4 * page).map(|i| ((i % 251) + 1) as u8).collect();
        let mut unmapped = std::collections::BTreeSet::new();

        // Empty unmapped set: single mapped read over the entire span.
        let mut out = vec![0xee; 4 * page];
        let mut calls = Vec::new();
        let (mapped, zeroed) = read_span_skipping_unmapped(
            &mut out,
            base,
            1000,
            3 * page + 500,
            &unmapped,
            |off, dst| {
                calls.push((off, dst.len()));
                dst.copy_from_slice(&backing[off..off + dst.len()]);
            },
        );
        assert_eq!((mapped, zeroed), (3 * page - 500, 0));
        assert_eq!(calls, vec![(1000, 3 * page - 500)]);
        assert_eq!(&out[1000..3 * page + 500], &backing[1000..3 * page + 500]);

        // Unmapped hole in page 101 and page 103: unaligned start in 100, end in 103.
        unmapped.insert(101);
        unmapped.insert(103);
        out.fill(0xee);
        calls.clear();
        let (mapped, zeroed) = read_span_skipping_unmapped(
            &mut out,
            base,
            1000,
            3 * page + 500,
            &unmapped,
            |off, dst| {
                calls.push((off, dst.len()));
                dst.copy_from_slice(&backing[off..off + dst.len()]);
            },
        );
        assert_eq!(calls, vec![(1000, page - 1000), (2 * page, page)]);
        assert_eq!(mapped, (page - 1000) + page);
        assert_eq!(zeroed, page + 500);
        assert_eq!(&out[1000..page], &backing[1000..page]);
        assert!(out[page..2 * page].iter().all(|&b| b == 0));
        assert_eq!(&out[2 * page..3 * page], &backing[2 * page..3 * page]);
        assert!(out[3 * page..3 * page + 500].iter().all(|&b| b == 0));

        // All pages in span unmapped: zero mapped reads.
        unmapped.insert(100);
        unmapped.insert(102);
        out.fill(0xee);
        calls.clear();
        let (mapped, zeroed) = read_span_skipping_unmapped(
            &mut out,
            base,
            1000,
            3 * page + 500,
            &unmapped,
            |off, dst| {
                calls.push((off, dst.len()));
                dst.copy_from_slice(&backing[off..off + dst.len()]);
            },
        );
        assert_eq!((mapped, zeroed), (0, 3 * page - 500));
        assert!(calls.is_empty());
        assert!(out[1000..3 * page + 500].iter().all(|&b| b == 0));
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

    fn linear_rgba8_staging(
        address: usize,
        width: u32,
        height: u32,
        slices: u32,
    ) -> Option<(This, Arc<Staging>)> {
        let _host = host()?;
        let words: [u32; 14] = [
            3,
            0,
            0,
            0,
            width,
            0,
            height,
            slices | (1 << 16),
            28, // DXGI_FORMAT_R8G8B8A8_UNORM
            1,
            0,
            0x100, // linear
            0,
            0,
        ];
        let iid = crate::object::guid(
            0x696442be,
            0xa72e,
            0x4059,
            [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
        );
        let mut out = std::ptr::null();
        let hr = crate::resource::create_at_address(
            std::ptr::null(),
            address as u64,
            words.as_ptr().cast(),
            0,
            std::ptr::null(),
            &iid,
            &mut out,
        );
        assert_eq!(hr, 0);
        let tex = crate::resource::host_resource(out).expect("host texture created");
        let s = staging(out, &tex).expect("staging created");
        Some((out, s))
    }

    fn release_staging(object: This, s: Arc<Staging>) {
        if let Some(copy) = crate::resource::host_copy(object) {
            copy.staging.lock().unwrap_or_else(|e| e.into_inner()).take();
        }
        drop(s);
    }

    fn staging_byte(upload: &Upload, staging: &Staging, sub: usize, offset: usize) -> u8 {
        let (buffer, at, _) = upload;
        let mut ptr = std::ptr::null_mut();
        // SAFETY: persistently mappable upload buffer owned by `upload`.
        unsafe { buffer.Map(0, None, Some(&mut ptr)).expect("map upload buffer") };
        let byte_off = (*at + staging.footprints[sub].Offset) as usize + offset;
        // SAFETY: `byte_off` is inside the mapped staging buffer.
        let value = unsafe { ptr.cast::<u8>().add(byte_off).read() };
        // SAFETY: pairs with `Map` above.
        unsafe { buffer.Unmap(0, None) };
        value
    }

    /// Tracked refreshes split mapped and unmapped pages via `take_split`:
    /// unmapped subresources initialize to zeros with zero `copy_mapped`
    /// fallbacks, repeat unmaps of already-zero subresources skip detiling,
    /// unmapping a previously non-zero subresource zeroes it once, and
    /// remapping a subresource reads and uploads the new bytes.
    #[test]
    fn tracked_refresh_skips_fallbacks_and_redundant_zero_uploads() {
        // mac: the unmapped split's path is behind `HAYT_UNMAPPED_SPLIT`.
        SPLIT_IN_TEST.set(true);
        let page = crate::watch::PAGE;
        let mut mem = PlaceholderPages::new(2);
        mem.map(0, 0x42);
        let Some((obj, s)) = linear_rgba8_staging(mem.base, 128, 128, 2) else {
            return; // no host GPU here
        };
        assert!(s.tracked.is_some(), "placeholder views must be tracked");
        assert_eq!(s.spans, vec![(0, page), (page, 2 * page)]);

        // First refresh: slice 0 is mapped (0x42), slice 1 is unmapped (zeros).
        let fb0 = crate::host::copy_mapped_fallbacks();
        let (bytes, upload) = s.refresh_now(Staging::detile);
        assert_eq!(crate::host::copy_mapped_fallbacks(), fb0, "no copy_mapped fallback on unmapped slice");
        assert_eq!(bytes, page, "only mapped slice read via copy_mapped");
        let upload = upload.expect("first upload initializes both slices");
        assert_eq!(upload.2.iter().map(|s| s.0).collect::<Vec<_>>(), vec![0, 1]);
        assert_eq!(staging_byte(&upload, &s, 0, 0), 0x42);
        assert_eq!(staging_byte(&upload, &s, 1, 0), 0x00);

        // Redundant remap notification on still-unmapped slice 1: skipped completely.
        crate::watch::title_memory_remapped(mem.base + page, page);
        let fb1 = crate::host::copy_mapped_fallbacks();
        let (bytes, upload) = s.refresh_now(Staging::detile);
        assert_eq!(crate::host::copy_mapped_fallbacks(), fb1);
        assert_eq!(bytes, 0);
        assert!(upload.is_none(), "already-zero unmapped slice must not re-upload");

        // Unmap previously non-zero slice 0: must upload zeros once without fallback.
        mem.unmap(0);
        let fb2 = crate::host::copy_mapped_fallbacks();
        let (bytes, upload) = s.refresh_now(Staging::detile);
        assert_eq!(crate::host::copy_mapped_fallbacks(), fb2);
        assert_eq!(bytes, 0, "unmapped slice zeroed directly without copy_mapped");
        let upload = upload.expect("unmapping non-zero slice must clear host texture");
        assert_eq!(upload.2.iter().map(|s| s.0).collect::<Vec<_>>(), vec![0]);
        assert_eq!(staging_byte(&upload, &s, 0, 0), 0x00);

        // A second remap notification on now-zero slice 0 is skipped.
        crate::watch::title_memory_remapped(mem.base, page);
        let (bytes, upload) = s.refresh_now(Staging::detile);
        assert_eq!(bytes, 0);
        assert!(upload.is_none());

        // Map slice 1 with non-zero bytes: reads and uploads slice 1 cleanly.
        mem.map(1, 0x99);
        let fb3 = crate::host::copy_mapped_fallbacks();
        let (bytes, upload) = s.refresh_now(Staging::detile);
        assert_eq!(crate::host::copy_mapped_fallbacks(), fb3);
        assert_eq!(bytes, page);
        let upload = upload.expect("newly mapped slice must upload");
        assert_eq!(upload.2.iter().map(|s| s.0).collect::<Vec<_>>(), vec![1]);
        assert_eq!(staging_byte(&upload, &s, 1, 0), 0x99);

        release_staging(obj, s);
    }

    /// A single subresource spanning a mapped prefix and an unmapped tail reads
    /// only the mapped prefix and zeroes the tail with zero fallbacks—both on
    /// first refresh and on later writes to the prefix while the tail remains
    /// unmapped—then reads both pages once the tail is mapped.
    #[test]
    fn tracked_refresh_partial_subresource_reads_mapped_prefix_and_zeroes_tail() {
        // mac: the unmapped split's path is behind `HAYT_UNMAPPED_SPLIT`.
        SPLIT_IN_TEST.set(true);
        // and the dirty rows' form of this test reads the rows of the page mapped alone
        // (`HAYT_DIRTY_ROWS`).
        ROWS_IN_TEST.set(true);
        let page = crate::watch::PAGE;
        let mut mem = PlaceholderPages::new(2);
        mem.map(0, 0x33);
        let Some((obj, s)) = linear_rgba8_staging(mem.base, 128, 256, 1) else {
            return; // no host GPU here
        };
        assert!(s.tracked.is_some());
        assert_eq!(s.spans, vec![(0, 2 * page)]);

        // First refresh: page 0 mapped (0x33), page 1 unmapped (zeros).
        let fb0 = crate::host::copy_mapped_fallbacks();
        let (bytes, upload) = s.refresh_now(Staging::detile);
        assert_eq!(crate::host::copy_mapped_fallbacks(), fb0);
        assert_eq!(bytes, page);
        let upload = upload.expect("initial partial upload");
        assert_eq!(upload.2.iter().map(|s| s.0).collect::<Vec<_>>(), vec![0]);
        assert_eq!(staging_byte(&upload, &s, 0, 0), 0x33);
        assert_eq!(staging_byte(&upload, &s, 0, page), 0x00);

        // Mutate mapped page 0 while page 1 is still unmapped: `last.unmapped`
        // remembers page 1 so `copy_mapped` still avoids any fallback.
        // SAFETY: page 0 is mapped and writable (write fault opens guard).
        unsafe { (mem.base as *mut u8).write_bytes(0x55, page) };
        let fb1 = crate::host::copy_mapped_fallbacks();
        let (bytes, upload) = s.refresh_now(Staging::detile);
        assert_eq!(crate::host::copy_mapped_fallbacks(), fb1);
        assert_eq!(bytes, page);
        let upload = upload.expect("prefix write re-uploads subresource");
        assert_eq!(upload.2.iter().map(|s| s.0).collect::<Vec<_>>(), vec![0]);
        assert_eq!(staging_byte(&upload, &s, 0, 0), 0x55);
        // (Page 1's rows are not detiled: the host texture keeps its zeros.)

        // Map page 1 with 0x77: only the rows in page 1 are read and uploaded
        // (page 0's rows keep what the host texture holds).
        mem.map(1, 0x77);
        let fb2 = crate::host::copy_mapped_fallbacks();
        let (bytes, upload) = s.refresh_now(Staging::detile);
        assert_eq!(crate::host::copy_mapped_fallbacks(), fb2);
        assert_eq!(bytes, page);
        let upload = upload.expect("mapping tail re-uploads subresource");
        assert_eq!(upload.2.iter().map(|s| s.0).collect::<Vec<_>>(), vec![0]);
        assert_eq!(staging_byte(&upload, &s, 0, page), 0x77);

        release_staging(obj, s);
    }
}
