//! Title memory at raw GPU addresses (decision 0005, the unified-memory
//! item; the contract is `hayt_shader::emit`'s "Title memory").
//! Translated shaders that read or write memory at addresses they compute
//! look each address up in a page table: per 64 KiB page below 2^40, the
//! heap index of a pair of raw views (SRV, UAV) of the host copy holding
//! the page (`crate::shadow`) and the low dword of that copy's title
//! address. The copies are the ones draws and dispatches use through views,
//! so what one shader writes through a view another reads at its address,
//! within a submission too.
//!
//! Each view heap has one page table, which every list using title memory
//! with that heap bound reads, and each host copy has a pair of views in
//! slots of the heap kept for it while it lives ([`HostHeap::pair`], past
//! the per-draw dynamic slots). At each submission with such a list the
//! table is rewritten if copies came or went since, and every copy it names
//! is brought up to date (page by page, as every refresh; once per
//! submission until a step writes title memory). Shaders mark the pages
//! they write in their list's bitmap; after the submission each marked page
//! goes back into title memory ([`crate::shadow::Shadow::copy_back_page`])
//! and the bitmap is cleared.
//!
//! Cost per submission with such a list: one change check of every host
//! copy (the refresh), copies of the pages the title wrote, a compare of
//! each 64 KiB page shaders wrote, and the table's rewrite when copies came
//! or went (two views per new copy); per list a bitmap of 256 KiB.
//!
//! Memory no copy holds reads 0 and takes no writes (null views,
//! bounds-checked); shaders mark such pages (or 256 MiB regions with no
//! block) in the bitmap and [`log_frame`] counts them.
//! shortcut: a page two copies share without either holding all of it is
//! the larger one's.
//! shortcut: a table names copies in at most [`CAPACITY`] 256 MiB regions;
//! past that, the smallest copies read as missing (logged once).

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use hayt_formats::pagetable::{self, BLOCK, CAPACITY};
use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::shadow::Shadow;

pub(crate) mod pointer_pages;

/// Bits in a list's dirty-page bitmap (one per level-2 entry across all blocks).
const BITMAP_BITS: usize = (CAPACITY + 1) * BLOCK;
/// 32-bit words in a dirty-page bitmap.
const BITMAP_WORDS: usize = BITMAP_BITS / 32;
/// Maximum number of dirty-page bitmaps kept in [`BITMAP_POOL`].
const BITMAP_POOL_CAP: usize = 64;




/// What a heap's page table names: the copies, the level-1 index of each
/// block (block 0 is the null one), and the copy each entry names (or none).
#[derive(Default)]
struct Layout {
    copies: Vec<Arc<Shadow>>,
    /// Each copy's bit in the change tracker (`crate::watch::clean_bit`).
    bits: Vec<Option<u32>>,
    blocks: Vec<usize>,
    owner: Vec<Option<usize>>,
    /// mac (`HAYT_LANDER=2`): what its programs can write ([`reach`]),
    /// made at the first ask.
    reach: std::sync::OnceLock<Arc<Vec<(usize, usize)>>>,
}








/// A view heap's page table, shared by every list using title memory with
/// the heap bound, and the view pairs of the copies it names.
struct Shared {
    /// The host heap it was made for (a heap made later at a released one's
    /// address is another).
    host: usize,
    table: ID3D12Resource,
    data: usize,
    gpu: u64,
    /// The pair of null views entries without a copy name.
    null: u32,
    /// Each copy's view pair (its first slot), by copy.
    pairs: HashMap<usize, u32>,
    /// The copies' generation it names ([`crate::shadow::generation`]).
    generation: u64,
    layout: Arc<Layout>,
    /// The table's working buffers, kept between rewrites (grown as
    /// needed, never shrunk): the copies' order, the level-1 index, each
    /// entry's owner and the dwords ([`pagetable::Scratch`]).
    scratch: pagetable::Scratch,
    /// Its native copy, when the heap is mirrored and argument buffers are on.
    native: Option<Native>,
}

/// The native copy of a heap's page table (`HAYT_METAL_ARGS=1` with a
/// mirrored heap): the same layout, but natively there are no host copies,
/// since the GPU reads title memory itself; so each entry names a pair of
/// native-only slots viewing the registry run that holds the page
/// (`Mirror::run_pair`) and that run's start. It names the runs under the
/// copies the host's table names, so the same pages are reachable on both
/// sides; rewritten with it.
/// Each list using it has a native page bitmap of its own ([`NativeMarks`],
/// zeroed): natively nothing goes back (shaders write title memory itself),
/// but the pages it marks say where a native run wrote
/// ([`HostList::native_written`]), for comparing against D3D12.
/// shortcut: a run's pair keeps the run's address and length from its
/// first use; a run that grows or goes is named as it was (as root views'
/// native slots).
struct Native {
    table: crate::native_metal::args::Table,
    null: u32,
    scratch: pagetable::Scratch,
    out: pagetable::Outputs,
    /// The registry's changes it was written at
    /// (`native_metal::registry_changes`).
    seen: u64,
    /// Rewrites left for runs whose buffer had no address yet (the Mac
    /// side answers within a submission or two): the next submissions
    /// write it again, a few times, even with no change.
    retries: u32,
    /// What each host copy's walk found (by its range), kept until a
    /// registry change touches it: most rewrites are for a few pages
    /// mapped or unmapped, under a few of ~5,000 copies.
    walked: HashMap<(u64, u64), Walked>,
}

/// A list's native page bitmap (`HAYT_METAL_ARGS=1`): where its native
/// shaders mark the pages they write, as the host's bitmap, laid out by the
/// heap's native page table. Zeroed, taken from [`NATIVE_MARKS`] for a list
/// and given back zeroed when the list is reset.
pub(crate) struct NativeMarks {
    table: Option<crate::native_metal::args::Table>,
}

/// Zeroed native page bitmaps, at most [`BITMAP_POOL_CAP`].
static NATIVE_MARKS: Mutex<Vec<crate::native_metal::args::Table>> = Mutex::new(Vec::new());

impl NativeMarks {


    /// The bitmap's words (read once the list's native run is done).
    pub(crate) fn words(&self) -> &[u32] {
        self.table
            .as_ref()
            .map_or(&[], |t| &t.words()[..BITMAP_WORDS])
    }
}

impl Drop for NativeMarks {
    fn drop(&mut self) {
        let Some(t) = self.table.take() else { return };
        t.clear();
        let mut pool = NATIVE_MARKS.lock().unwrap_or_else(|e| e.into_inner());
        if pool.len() < BITMAP_POOL_CAP {
            pool.push(t);
        }
    }
}

/// The title memory a page bitmap marks, laid out by a page table whose
/// blocks are `blocks` (their level-1 indexes, block 0 the null one): 64 KiB
/// pages of named blocks, and whole 256 MiB regions for block 0's bits
/// (regions with no block); adjacent ones joined (start, bytes).
pub(crate) fn marked_ranges(blocks: &[usize], marks: &[u32]) -> Vec<(u64, u64)> {
    let mut ranges = Vec::new();
    for (w, &mark) in marks.iter().enumerate() {
        let mut bits = mark;
        while bits != 0 {
            let entry = w * 32 + bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let (block, page) = (entry / BLOCK, entry % BLOCK);
            ranges.push(match block {
                0 => ((entry as u64) << 28, 1u64 << 28),
                b => match blocks.get(b) {
                    Some(&l1) => (((l1 as u64) << 28) | ((page as u64) << 16), 1 << 16),
                    None => continue,
                },
            });
        }
    }
    ranges.sort_unstable();
    let mut out: Vec<(u64, u64)> = Vec::new();
    for r in ranges {
        match out.last_mut() {
            Some(last) if last.0 + last.1 >= r.0 => last.1 = last.1.max(r.0 + r.1 - last.0),
            _ => out.push(r),
        }
    }
    out
}

/// The title memory `marks` (a list's [`NativeMarks`]) says native shaders
/// wrote, laid out by heap `key`'s native page table as it is now: valid
/// until the next submission writes the table again.
pub(crate) fn native_written(key: usize, marks: &NativeMarks) -> Vec<(u64, u64)> {
    let shared = shared();
    let Some(n) = shared
        .iter()
        .find(|(k, _)| *k == key)
        .and_then(|(_, s)| s.native.as_ref())
    else {
        return Vec::new();
    };
    marked_ranges(&n.out.blocks, marks.words())
}

/// One host copy's registry runs (start, length, GPU address), and its
/// bytes in no run and in runs without an address yet.
struct Walked {
    runs: Vec<(usize, usize, u64)>,
    unmapped: usize,
    refused: usize,
}


// SAFETY: `data` is the persistent mapping of `table`, written only under
// the lock; D3D12 resources are free-threaded.
unsafe impl Send for Shared {}

/// Page tables by view heap (the title heap's address, or [`OURS`]).
static SHARED: Mutex<Vec<(usize, Shared)>> = Mutex::new(Vec::new());

fn shared() -> std::sync::MutexGuard<'static, Vec<(usize, Shared)>> {
    SHARED.lock().unwrap_or_else(|e| e.into_inner())
}


/// View heap `key` was released: its page table goes with it (lists that
/// name it hold the table), and a heap made later at its address starts
/// with none of its state.
#[cfg(windows)]
pub(crate) fn release(key: usize) {
    shared().retain(|(k, _)| *k != key);
}

/// Whether view heap `key` has a page table.
#[cfg(test)]
pub(crate) fn has_table(key: usize) -> bool {
    shared().iter().any(|(k, _)| *k == key)
}




























#[cfg(test)]
mod tests {
    #[allow(unused_imports)]
    use hayt_formats::pagetable::LEVEL1;
    use super::*;
    use hayt_formats::pagetable::table;

    /// A native page bitmap's marks name 64 KiB pages of the table's
    /// blocks (joined when adjacent, across blocks too) and whole 256 MiB
    /// regions for block 0.
    #[test]
    fn marked_ranges_name_pages_and_regions() {
        // Block 1 is level-1 index 5 (0x5000_0000), block 2 index 6.
        let blocks = [usize::MAX, 5, 6];
        let mut marks = vec![0u32; 3 * BLOCK / 32];
        let mut mark = |entry: usize| marks[entry / 32] |= 1 << (entry % 32);
        mark(BLOCK + 3);
        mark(BLOCK + 4);
        mark(BLOCK + 4095);
        mark(2 * BLOCK);
        mark(2 * BLOCK + 10);
        mark(7);
        assert_eq!(
            marked_ranges(&blocks, &marks),
            [
                (0x5003_0000, 0x2_0000),
                (0x5fff_0000, 0x2_0000),
                (0x600a_0000, 0x1_0000),
                (7 << 28, 1 << 28),
            ]
        );
        // Bits of blocks the table does not have are no memory.
        let mut past = vec![0u32; 2 * BLOCK / 32];
        past[(BLOCK + 3) / 32] |= 1 << ((BLOCK + 3) % 32);
        assert!(marked_ranges(&blocks[..1], &past).is_empty());
    }



    /// The shader's lookup (`hayt_shader` lowering) over a table's
    /// dwords: the view index and the byte offset in that view.
    fn look_up(dwords: &[u32], address: u64) -> (u32, u32) {
        let (lo, hi) = (address as u32, (address >> 32) as u32);
        let inside = hi < 256;
        let l1 = if inside { hi << 4 | lo >> 28 } else { 0 };
        let block = if inside { dwords[l1 as usize] } else { 0 };
        let entry = block << 12 | (lo >> 16 & 0xFFF);
        let at = 4096 + 2 * entry as usize;
        (dwords[at], lo.wrapping_sub(dwords[at + 1]))
    }

    #[test]
    fn addresses_find_the_copy_holding_them() {
        // A 4 MiB window, a buffer inside it from 0x40_0000+0x1_8000
        // (pages in part), and a buffer above 4 GiB.
        let copies = [
            (0x40_0000, 0x40_0000),
            (0x41_8000, 0x3_0000),
            (0xd_1234_0000, 0x2_0000),
        ];
        let (dwords, blocks, owner) = table(&copies, &[102, 104, 106], 100);
        // Window, whole pages of the inner buffer, the high buffer.
        assert_eq!(look_up(&dwords, 0x40_0010), (102, 0x10));
        assert_eq!(look_up(&dwords, 0x42_0004), (104, 0x8004));
        assert_eq!(look_up(&dwords, 0xd_1235_fffc), (106, 0x1_fffc));
        // Pages the inner buffer holds in part stay the window's.
        assert_eq!(look_up(&dwords, 0x41_8000), (102, 0x1_8000));
        assert_eq!(look_up(&dwords, 0x44_0000), (102, 0x4_0000));
        // No copy, and above 2^40: the null pair, which reads nothing.
        assert_eq!(look_up(&dwords, 0x9000_0000).0, 100);
        assert_eq!(look_up(&dwords, 0x200_0000_0000).0, 100);
        // Entries map back to their copy and page.
        let entry = |a: u64| blocks.iter().position(|&l| l == (a >> 28) as usize).unwrap() * BLOCK
            + (a >> 16 & 0xFFF) as usize;
        assert_eq!(owner[entry(0x42_0000)], Some(1));
        assert_eq!(owner[entry(0xd_1234_0000)], Some(2));
        assert_eq!(blocks.len(), 3, "null, low 256 MiB, the high buffer's");
    }

    /// Copies in more regions than a table has room for: the largest are
    /// named, the rest read as missing; the table fits its buffer.
    #[test]
    fn a_full_table_names_the_largest_copies() {
        let copies: Vec<(u64, u64)> = (0..CAPACITY as u64 + 2).map(|k| (k << 28, 0x1_0000 + k)).collect();
        let pairs: Vec<u32> = (0..copies.len() as u32).map(|k| 10 + 2 * k).collect();
        let (dwords, blocks, _) = table(&copies, &pairs, 4);
        assert_eq!(blocks.len(), CAPACITY + 1);
        assert_eq!(dwords.len(), LEVEL1 + (CAPACITY + 1) * BLOCK * 2);
        assert_eq!(look_up(&dwords, (CAPACITY as u64 + 1) << 28).0, pairs[CAPACITY + 1]);
        assert_eq!(look_up(&dwords, 0).0, 4, "the smallest copy is left out");
    }

    #[test]
    fn table_skips_overflowing_and_out_of_range_copies() {
        let copies = [
            (u64::MAX - 0x100, 0x200),
            (1u64 << 40, 0x1_0000),
            (0x40_0000, 0x1_0000),
        ];
        let (dwords, blocks, owner) = table(&copies, &[102, 104, 106], 100);
        assert_eq!(blocks, vec![usize::MAX, 0]);
        assert_eq!(look_up(&dwords, 0x40_0010), (106, 0x10));
        assert_eq!(look_up(&dwords, 0).0, 100);
        assert_eq!(owner[BLOCK + 0x40], Some(2));
    }



    fn gpu_test_lock() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: Mutex<()> = Mutex::new(());
        LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }


    /// Reads 4 dwords of title memory at (`lo`, `hi`) through the page
    /// table and the heap's views, as translated shaders do, into `dst`
    /// from byte `at`.
    const SOURCE: &str = r#"
#define RS "DescriptorTable(SRV(t0, numDescriptors=unbounded)), SRV(t0, space=2), UAV(u0), RootConstants(num32BitConstants=3, b0)"
ByteAddressBuffer views[] : register(t0);
ByteAddressBuffer table : register(t0, space2);
RWByteAddressBuffer dst : register(u0);
cbuffer c : register(b0) { uint lo; uint hi; uint at; }
[RootSignature(RS)]
[numthreads(4, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint a = lo + id.x * 4;
    bool inside = hi < 256;
    uint l1 = inside ? (hi << 4 | a >> 28) : 0;
    uint block = inside ? table.Load(l1 * 4) : 0;
    uint entry = block << 12 | (a >> 16 & 0xFFF);
    uint2 e = table.Load2((4096 + 2 * entry) * 4);
    dst.Store(at + id.x * 4, views[NonUniformResourceIndex(e.x)].Load(a - e.y));
}
"#;


    /// A copy's view pair, in view heap `key`'s table.
    fn pair_of(key: usize, copy: &Arc<Shadow>) -> Option<u32> {
        shared()
            .iter()
            .find(|(k, _)| *k == key)?
            .1
            .pairs
            .get(&(Arc::as_ptr(copy) as usize))
            .copied()
    }

    /// A pool of title memory (below 2^40, as the runtime places it),
    /// `pages` 64 KiB pages, write-watched as its pools.
    fn pool(pages: usize) -> usize {
        use crate::watch::PAGE;
        use windows_sys::Win32::System::Memory::{
            MEM_ADDRESS_REQUIREMENTS, MEM_COMMIT, MEM_EXTENDED_PARAMETER, MEM_RESERVE, MemExtendedParameterAddressRequirements,
            PAGE_READWRITE, VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // Placed by address requirements, as the runtime places title
        // memory (`XMemVirtualAlloc`): Wine refuses fixed addresses there.
        let mut requirements = MEM_ADDRESS_REQUIREMENTS {
            LowestStartingAddress: (1usize << 32) as *mut _,
            HighestEndingAddress: ((1usize << 40) - 1) as *mut _,
            Alignment: 0,
        };
        let mut parameter = MEM_EXTENDED_PARAMETER::default();
        parameter.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
        parameter.Anonymous2.Pointer = (&raw mut requirements).cast();
        // SAFETY: a fresh allocation; the parameter points at
        // `requirements`, which outlives the call.
        let p = unsafe {
            VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                pages * PAGE,
                MEM_RESERVE | MEM_COMMIT | crate::watch::tests::MEM_WRITE_WATCH,
                PAGE_READWRITE,
                &mut parameter,
                1,
            )
        } as usize;
        assert!(p != 0 && p < 1 << 40, "memory below 2^40");
        p
    }


    /// Writes `value` at (`lo`, `hi`) through the page table, marking its
    /// page as translated shaders do, and with `missing_hi` non-zero reads
    /// (`missing_lo`, `missing_hi`), marking it if no copy holds it.
    const WRITE: &str = r#"
#define RS "DescriptorTable(UAV(u0, numDescriptors=unbounded)), SRV(t0, space=2), UAV(u0, space=2), RootConstants(num32BitConstants=5, b0)"
RWByteAddressBuffer views[] : register(u0);
ByteAddressBuffer table : register(t0, space2);
RWByteAddressBuffer dirty : register(u0, space2);
cbuffer c : register(b0) { uint lo; uint hi; uint value; uint missing_lo; uint missing_hi; }
void access(uint a, uint h, bool write) {
    bool inside = h < 256;
    uint l1 = inside ? (h << 4 | a >> 28) : 0;
    uint block = inside ? table.Load(l1 * 4) : 0;
    uint entry = block << 12 | (a >> 16 & 0xFFF);
    uint2 e = table.Load2((4096 + 2 * entry) * 4);
    bool miss = e.x == table.Load(4096 * 4);
    uint n = miss && block == 0 ? l1 : entry;
    if (write || miss) {
        dirty.InterlockedOr(n >> 5 << 2, 1u << (n & 31));
    }
    if (write && !miss) {
        views[NonUniformResourceIndex(e.x + 1)].Store(a - e.y, value);
    }
}
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main() {
    access(lo, hi, true);
    if (missing_hi != 0) {
        access(missing_lo, missing_hi, false);
    }
}
"#;



}
