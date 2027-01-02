//! Ultra GI reflection range repair for the supported build.
//!
//! Covered by `NOTICE` for earlier GPL-3.0-or-later sources.
//! Each frame reset computes reciprocals of the three range lengths; the
//! unused Ultra preset ships with three zero denominators.
//!
//! The same table says at which quality levels reflections are traced at half the render size, by three switches:
//! opaque surfaces, see-through ones, water. At the full size the title draws no water reflections at all, so the
//! water keeps the half size at every level, also with full-resolution reflections and on Ultra.
//!
//! With half-size reflections brought up to the full size, the program that fills the pixels of glass and water that
//! got no ray of their own this frame writes the neighbour's distance and black for its colour, which the next pass
//! averages in: dark dots that jump about. It copies the colour too now (see NOTICE). Always on.

pub(super) const TABLE: usize = 0x06b4_d760;
const ROW: usize = 0x100;
pub(super) const SIZE: usize = ROW * 4;
const RANGES: [usize; 3] = [0x80, 0x90, 0xa0];
const SHIPPED: [[f32; 4]; 4] = [
    [0.5, 1.0, 0.5, 0.5],
    [0.75, 1.0, 0.75, 0.75],
    [0.0, 0.25, 0.0, 0.0],
    [1.0; 4],
];

/// Validate all twelve entries before changing the table. Uses the console's
/// Medium ranges without touching Ultra's resolution or ray count.
pub(super) fn repair(table: &mut [u8]) -> bool {
    if table.len() != SIZE {
        return false;
    }
    for (row, expected) in SHIPPED.iter().enumerate() {
        for range in RANGES {
            for (word, value) in expected.iter().enumerate() {
                let at = row * ROW + range + word * 4;
                if table[at..at + 4] != value.to_le_bytes() {
                    return false;
                }
            }
        }
    }
    for range in RANGES {
        let start = ROW + range;
        table.copy_within(start..start + 16, 3 * ROW + range);
    }
    true
}

/// The fill program's copy of the switch for bringing half-size reflections up, which no other program reads:
/// `movzx eax, byte [6B4DF58h]` ahead of the store into its constants.
const FILL: usize = 0x0358_f388;
const FILL_BLACK: [u8; 7] = [0x0F, 0xB6, 0x05, 0xC9, 0xEB, 0x5B, 0x03];
/// `mov eax, 0`, which leaves the flags, and a two-byte `nop`.
const FILL_COLOUR: [u8; 7] = [0xB8, 0x00, 0x00, 0x00, 0x00, 0x66, 0x90];

/// Has the fill copy the colour too, where `code` is the instruction this was written for.
pub(super) fn copy_colour(code: &mut [u8]) -> bool {
    if code != FILL_BLACK {
        return false;
    }
    code.copy_from_slice(&FILL_COLOUR);
    true
}

/// Byte offset of the three per-surface half-resolution reflection switches inside each quality row.
const HALF_SIZE: usize = 0x20;
const HALF: [u8; 12] = [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0];
const FULL: [u8; 12] = [0; 12];
/// Opaque and see-through surfaces at the full size, the water at half. At the full size open water is flat and dark,
/// with its resolve program changed for that size or not. Seen by an earlier project (see NOTICE) on Apple family 10
/// only; the table is the title's own and the same on every family, so the change is not gated to one.
const FULL_BUT_WATER: [u8; 12] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0];

/// Clears the half-resolution reflection switches, but for the water's, on the three lower quality rows when all four
/// rows match shipped data.
pub(super) fn full_size(table: &mut [u8]) -> bool {
    let at = |row: usize| row * ROW + HALF_SIZE..row * ROW + HALF_SIZE + HALF.len();
    let ranges = |row: usize| {
        RANGES.iter().all(|r| {
            SHIPPED[row]
                .iter()
                .enumerate()
                .all(|(w, v)| table[row * ROW + r + 4 * w..][..4] == v.to_le_bytes())
        })
    };
    if table.len() != SIZE
        || !(0..3).all(|row| table[at(row)] == HALF && ranges(row))
        || table[at(3)] != FULL
    {
        return false;
    }
    (0..3).for_each(|row| table[at(row)].copy_from_slice(&FULL_BUT_WATER));
    true
}

/// The Ultra row ships with all three switches at full size, so it has no water reflections either: gives its water the
/// size of the other rows. Nothing unless the switches are as shipped.
pub(super) fn ultra_water(table: &mut [u8]) -> bool {
    let at = 3 * ROW + HALF_SIZE;
    let known = table.len() == SIZE && table[at..at + FULL.len()] == FULL;
    if known {
        table[at..at + FULL.len()].copy_from_slice(&FULL_BUT_WATER);
    }
    known
}

/// Per-console heap size table (Series S row at +0x0, Series X row at +0x50, render-target heap 2 at +0x18).
const HEAP_TABLE: usize = 0x0618_6250;
const HEAP_S_OFF: usize = 8 + 2 * 8;
const HEAP_X_OFF: usize = 0x50 + 8 + 2 * 8;
const HEAP_SPAN: usize = HEAP_X_OFF + 8;
const STOCK_S_HEAP: u64 = 1277 << 20;
const STOCK_X_HEAP: u64 = 2199 << 20;
/// 3,584 MiB (`0xe000_0000`), safely below the 32-bit allocator ceiling (`0xfff0_0000`).
const PRO_X_HEAP: u64 = 3584 << 20;

/// 64 KiB frame render-target page pool (`mov eax, <S>; mov esi, <X>; cmovne rsi, rax; mov ecx, esi; shl ecx, 16; call`).
#[cfg(any(windows, test))]
const PAGE_POOL_AT: usize = 0x01d4_88ac;
#[cfg(any(windows, test))]
const PAGE_POOL_LEN: usize = 24;
#[cfg(any(windows, test))]
const PAGE_POOL_CALL: usize = 0x05eb_2780;
/// Static array of `STOCK_X_PAGES` qword page addresses whose four `RIP+rel32` users must move when growing.
#[cfg(any(windows, test))]
const PAGE_ARRAY_OLD: usize = 0x075e_aee0;
#[cfg(any(windows, test))]
const PAGE_ARRAY_REFS: [usize; 4] = [0x0247_3fa4, 0x0247_407c, 0x0247_40ef, 0x05eb_2790];
#[cfg(any(windows, test))]
const STOCK_S_PAGES: u32 = 0x1290;
#[cfg(any(windows, test))]
const STOCK_X_PAGES: u32 = 0x2c60;
/// 16,384 × 64 KiB = 1,024 MiB (stock: 710 MiB). The title asks for 0x320d pages as it starts with the Pro graphics
/// and stops where the pool has fewer.
#[cfg(any(windows, test))]
const PRO_X_PAGES: u32 = 0x4000;
#[cfg(any(windows, test))]
const PRO_X_PAGE_ARRAY_BYTES: usize = PRO_X_PAGES as usize * 8;
#[cfg(any(windows, test))]
const PAGE_POOL_TAIL: [u8; 19] = [
    0xbe, 0x60, 0x2c, 0x00, 0x00, 0x48, 0x0f, 0x45, 0xf0, 0x89, 0xf1, 0xc1, 0xe1, 0x10, 0xe8,
    0xbc, 0x9e, 0x16, 0x04,
];

#[cfg(any(windows, test))]
fn rel32_addr(target: usize, from: usize) -> Option<[u8; 4]> {
    let diff = i128::from(target as u64) - i128::from(from as u64);
    i32::try_from(diff).ok().map(i32::to_le_bytes)
}

/// 64 KiB-aligned candidate addresses nearest above the image, then below it, within `rel32` reach.
#[cfg(any(windows, test))]
fn near_addresses(base: usize, size: usize, bytes: usize) -> impl Iterator<Item = usize> {
    const GRANULE: usize = 0x10000;
    let above = base
        .saturating_add(size)
        .checked_next_multiple_of(GRANULE);
    let below = base - base % GRANULE;
    let room = bytes.next_multiple_of(GRANULE);
    let above_iter = above
        .into_iter()
        .flat_map(|start| (0..0x4000).map_while(move |i| start.checked_add(i * GRANULE)));
    let below_iter = (0..0x4000)
        .map_while(move |i| below.checked_sub(room + i * GRANULE).filter(|&a| a >= GRANULE));
    above_iter.chain(below_iter)
}

/// Returns whether the page-pool setup block and its four page-array references match shipped code
/// (or the Series-S-matched variant written by `hayt-ultrawide` at resolutions like 3440×1440).
#[cfg(any(windows, test))]
pub(super) fn matches_stock_page_pool(block: &[u8], refs: &[[u8; 4]; 4]) -> bool {
    if block.len() != PAGE_POOL_LEN || block[0] != 0xb8 || block[5..] != PAGE_POOL_TAIL {
        return false;
    }
    let s_pages = u32::from_le_bytes([block[1], block[2], block[3], block[4]]);
    if s_pages != STOCK_S_PAGES && s_pages != STOCK_X_PAGES {
        return false;
    }
    PAGE_ARRAY_REFS
        .iter()
        .zip(refs)
        .all(|(&ref_rva, actual)| rel32_addr(PAGE_ARRAY_OLD, ref_rva + 4) == Some(*actual))
}

/// Builds the relocated 24-byte Series X page-pool block (`PRO_X_PAGES`) and four `rel32` displacements.
#[cfg(any(windows, test))]
pub(super) fn build_pro_page_pool_patches(
    base: usize,
    block: &[u8],
    refs: &[[u8; 4]; 4],
    new_array_addr: usize,
) -> Option<([u8; PAGE_POOL_LEN], [[u8; 4]; 4])> {
    if !matches_stock_page_pool(block, refs) {
        return None;
    }
    let mut new_block = [0x90u8; PAGE_POOL_LEN];
    new_block[7] = 0xbe;
    new_block[8..12].copy_from_slice(&PRO_X_PAGES.to_le_bytes());
    new_block[12..20].copy_from_slice(&[0x48, 0x89, 0xf1, 0x48, 0xc1, 0xe1, 0x10, 0xe8]);
    new_block[20..24].copy_from_slice(&rel32_addr(PAGE_POOL_CALL, PAGE_POOL_AT + PAGE_POOL_LEN)?);

    let mut new_refs = [[0u8; 4]; 4];
    for (slot, &ref_rva) in new_refs.iter_mut().zip(&PAGE_ARRAY_REFS) {
        *slot = rel32_addr(new_array_addr, base.checked_add(ref_rva + 4)?)?;
    }
    Some((new_block, new_refs))
}

#[cfg(windows)]
fn alloc_near_rw(base: usize, size_of_image: usize, bytes: usize) -> Option<usize> {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
    };
    near_addresses(base, size_of_image, bytes).find_map(|addr| {
        // SAFETY: reserves and commits fresh zeroed RW data memory near the mapped image.
        let ptr = unsafe {
            VirtualAlloc(
                addr as *mut std::ffi::c_void,
                bytes,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_READWRITE,
            )
        };
        (!ptr.is_null()).then_some(ptr as usize)
    })
}

#[cfg(windows)]
fn grow_pro_page_pool(base: usize, size_of_image: usize) {
    use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
    if PAGE_POOL_AT + PAGE_POOL_LEN > size_of_image
        || PAGE_ARRAY_REFS.iter().any(|&rva| rva + 4 > size_of_image)
    {
        return;
    }
    // SAFETY: all ranges are verified within the mapped image before any title thread runs.
    let orig_block =
        unsafe { std::slice::from_raw_parts((base + PAGE_POOL_AT) as *const u8, PAGE_POOL_LEN) }
            .to_vec();
    let mut orig_refs = [[0u8; 4]; 4];
    for (slot, &rva) in orig_refs.iter_mut().zip(&PAGE_ARRAY_REFS) {
        // SAFETY: verified within the mapped image above.
        let bytes = unsafe { std::slice::from_raw_parts((base + rva) as *const u8, 4) };
        slot.copy_from_slice(bytes);
    }
    if !matches_stock_page_pool(&orig_block, &orig_refs) {
        if orig_block.len() >= 7 && orig_block[..7] == [0x90; 7] {
            tracing::debug!(
                "gi_ultra: 64 KiB page pool already relocated; leaving existing allocation intact"
            );
        } else {
            tracing::warn!(
                "gi_ultra: 64 KiB page pool layout did not match expected bytes; leaving pool unchanged"
            );
        }
        return;
    }
    let Some(new_array_addr) = alloc_near_rw(base, size_of_image, PRO_X_PAGE_ARRAY_BYTES) else {
        tracing::warn!(
            "gi_ultra: could not allocate {} KiB near title image for Pro 64 KiB page pool",
            PRO_X_PAGE_ARRAY_BYTES >> 10
        );
        return;
    };
    let Some((new_block, new_refs)) =
        build_pro_page_pool_patches(base, &orig_block, &orig_refs, new_array_addr)
    else {
        // SAFETY: releasing the allocation we just created; no code references it yet.
        unsafe { VirtualFree(new_array_addr as *mut std::ffi::c_void, 0, MEM_RELEASE) };
        tracing::warn!(
            "gi_ultra: allocated Pro page-pool array is outside rel32 reach; leaving pool unchanged"
        );
        return;
    };
    let mut applied_refs = 0usize;
    for (&rva, (old, new)) in PAGE_ARRAY_REFS.iter().zip(orig_refs.iter().zip(&new_refs)) {
        if !hayt_loader::patch_code(base as u64, rva as u32, old, new) {
            for i in 0..applied_refs {
                hayt_loader::patch_code(
                    base as u64,
                    PAGE_ARRAY_REFS[i] as u32,
                    &new_refs[i],
                    &orig_refs[i],
                );
            }
            // SAFETY: all patched references have been rolled back.
            unsafe { VirtualFree(new_array_addr as *mut std::ffi::c_void, 0, MEM_RELEASE) };
            tracing::warn!(
                "gi_ultra: could not repoint 64 KiB page-pool array reference at title+{rva:#x}"
            );
            return;
        }
        applied_refs += 1;
    }
    if !hayt_loader::patch_code(base as u64, PAGE_POOL_AT as u32, &orig_block, &new_block) {
        for i in 0..applied_refs {
            hayt_loader::patch_code(
                base as u64,
                PAGE_ARRAY_REFS[i] as u32,
                &new_refs[i],
                &orig_refs[i],
            );
        }
        // SAFETY: all patched references have been rolled back and setup block failed to patch.
        unsafe { VirtualFree(new_array_addr as *mut std::ffi::c_void, 0, MEM_RELEASE) };
        tracing::warn!("gi_ultra: could not patch Series X 64 KiB page pool count");
        return;
    }
    tracing::info!(
        "gi_ultra: raised Series X 64 KiB page pool from {} MiB to {} MiB for high-resolution Pro graphics (HAYT_PRO_LOOK=1)",
        STOCK_X_PAGES / 16,
        PRO_X_PAGES / 16
    );
}

/// Returns whether Series X Pro graphics at this output size needs a larger render-target heap (and page pool).
pub fn needs_pro_rt_heap(pro_look: bool, series_x: bool, output_size: Option<(u32, u32)>) -> bool {
    pro_look
        && series_x
        && output_size.is_none_or(|(w, h)| u64::from(w) * u64::from(h) >= 2560 * 1440)
}

/// Raises the Series X render-target heap entry from stock (or ultrawide-grown below 3,584 MiB) to `PRO_X_HEAP`.
pub(super) fn grow_rt_heap(span: &mut [u8]) -> Option<(u64, u64)> {
    if span.len() != HEAP_SPAN {
        return None;
    }
    let s_bytes = u64::from_le_bytes(span[HEAP_S_OFF..HEAP_S_OFF + 8].try_into().ok()?);
    let x_bytes = u64::from_le_bytes(span[HEAP_X_OFF..HEAP_X_OFF + 8].try_into().ok()?);
    if (s_bytes != STOCK_S_HEAP && s_bytes != x_bytes) || !(STOCK_X_HEAP..PRO_X_HEAP).contains(&x_bytes) {
        return None;
    }
    span[HEAP_X_OFF..HEAP_X_OFF + 8].copy_from_slice(&PRO_X_HEAP.to_le_bytes());
    Some((x_bytes >> 20, PRO_X_HEAP >> 20))
}

/// Repairs the three zero-length Ultra GI ranges in the mapped image at `base`
/// before any title thread runs, brings Ultra's water reflections back, optionally enables full-resolution reflection
/// tracing when `full_reflections` is true, and optionally raises the Series X
/// render-target heap when `grow_pro_heap` is true.
#[cfg(windows)]
pub fn install(base: usize, size_of_image: usize, full_reflections: bool, grow_pro_heap: bool) {
    if grow_pro_heap && HEAP_TABLE + HEAP_SPAN <= size_of_image {
        // SAFETY: verified within the mapped image; read into a scratch copy first.
        let orig = unsafe { std::slice::from_raw_parts((base + HEAP_TABLE) as *const u8, HEAP_SPAN).to_vec() };
        let mut copy = orig.clone();
        if let Some((old_mb, new_mb)) = grow_rt_heap(&mut copy) {
            if hayt_loader::patch_code(
                base as u64,
                (HEAP_TABLE + HEAP_X_OFF) as u32,
                &orig[HEAP_X_OFF..HEAP_X_OFF + 8],
                &copy[HEAP_X_OFF..HEAP_X_OFF + 8],
            ) {
                tracing::info!(
                    "gi_ultra: raised Series X render-target heap from {old_mb} MiB to {new_mb} MiB for high-resolution Pro graphics (HAYT_PRO_LOOK=1)"
                );
            } else {
                tracing::warn!("gi_ultra: could not patch Series X render-target heap");
            }
        } else {
            tracing::warn!("gi_ultra: heap size table did not match expected layout; leaving Series X render-target heap unchanged");
        }
        grow_pro_page_pool(base, size_of_image);
    }
    if FILL + FILL_BLACK.len() <= size_of_image {
        // SAFETY: verified within the mapped image; read into a scratch copy first.
        let orig = unsafe { std::slice::from_raw_parts((base + FILL) as *const u8, FILL_BLACK.len()) }.to_vec();
        let mut copy = orig.clone();
        if copy_colour(&mut copy) && hayt_loader::patch_code(base as u64, FILL as u32, &orig, &copy) {
            tracing::info!("gi_ultra: pixels of glass and water without a ray of their own take their neighbour's colour");
        } else {
            tracing::warn!("gi_ultra: the reflection fill is not the code expected; dark dots in glass stay");
        }
    }
    if TABLE + SIZE > size_of_image {
        return;
    }
    if full_reflections {
        // SAFETY: verified within the mapped image; read into a scratch copy first.
        let orig = unsafe { std::slice::from_raw_parts((base + TABLE) as *const u8, SIZE).to_vec() };
        let mut copy = orig.clone();
        if !full_size(&mut copy) {
            tracing::warn!("gi_ultra: reflection quality table did not match expected layout; leaving resolution unchanged");
        } else if hayt_loader::patch_code(base as u64, TABLE as u32, &orig, &copy) {
            tracing::info!("gi_ultra: reflections configured for full render resolution, water at the title's own (HAYT_FULL_REFLECTIONS=1)");
        } else {
            tracing::warn!("gi_ultra: could not patch reflection quality table");
        }
    }
    let ptr = (base + TABLE) as *const u8;
    // SAFETY: verified within the mapped image; read into a scratch copy first.
    let orig = unsafe { std::slice::from_raw_parts(ptr, SIZE).to_vec() };
    let mut copy = orig.clone();
    if !repair(&mut copy) {
        return;
    }
    let water = ultra_water(&mut copy);
    if hayt_loader::patch_code(base as u64, TABLE as u32, &orig, &copy) {
        tracing::info!("gi_ultra: repaired three zero-length Ultra GI ranges at title+{TABLE:#x}");
        if water {
            tracing::info!("gi_ultra: Ultra's water reflections at the size of the other rows");
        }
    } else {
        tracing::warn!("gi_ultra: could not patch Ultra GI table");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> [u8; SIZE] {
        let mut table = [0xa5; SIZE];
        for (row, values) in SHIPPED.iter().enumerate() {
            for range in RANGES {
                for (word, value) in values.iter().enumerate() {
                    let at = row * ROW + range + word * 4;
                    table[at..at + 4].copy_from_slice(&value.to_le_bytes());
                }
            }
        }
        table
    }

    #[test]
    fn the_fill_copies_the_colour_in_place_of_black() {
        // What is read is the switch, and what takes its place sets the same register, whole, to 0.
        let reads = i32::from_le_bytes(FILL_BLACK[3..].try_into().unwrap());
        assert_eq!(FILL + FILL_BLACK.len() + reads as usize, 0x06b4_df58);
        assert_eq!((FILL_COLOUR[0], &FILL_COLOUR[1..5], &FILL_COLOUR[5..]), (0xB8, &[0; 4][..], &[0x66, 0x90][..]));
        let mut code = FILL_BLACK;
        assert!(copy_colour(&mut code));
        assert_eq!(code, FILL_COLOUR);
        assert!(!copy_colour(&mut code), "once");
        for at in 0..FILL_BLACK.len() {
            let mut other = FILL_BLACK;
            other[at] ^= 1;
            let before = other;
            assert!(!copy_colour(&mut other));
            assert_eq!(other, before);
        }
        assert!(!copy_colour(&mut [0x0F, 0xB6, 0x05]));
    }

    #[test]
    fn only_the_three_empty_ultra_ranges_change() {
        let mut table = fixture();
        let old = table;
        assert!(repair(&mut table));
        for offset in 0..SIZE {
            let expected = if (0x380..0x3b0).contains(&offset) {
                old[offset - 2 * ROW]
            } else {
                old[offset]
            };
            assert_eq!(table[offset], expected);
        }
        for range in RANGES {
            let at = 3 * ROW + range;
            let read = |i: usize| f32::from_le_bytes(table[i..i + 4].try_into().unwrap());
            assert_eq!((read(at + 4) - read(at)).recip(), 4.0);
        }
        let repaired = table;
        assert!(!repair(&mut table));
        assert_eq!(table, repaired);
    }

    #[test]
    fn full_size_clears_only_lower_row_switches() {
        let mut table = fixture();
        assert!(!full_size(&mut table));
        for row in 0..4 {
            table[row * ROW + HALF_SIZE..][..12]
                .copy_from_slice(if row < 3 { &HALF } else { &FULL });
        }
        let shipped = table;
        assert!(full_size(&mut table));
        for (at, (a, b)) in shipped.iter().zip(&table).enumerate() {
            // The third switch, the water's, stays.
            let switch =
                at / ROW < 3 && (HALF_SIZE..HALF_SIZE + 8).contains(&(at % ROW));
            assert_eq!(*b, if switch { 0 } else { *a }, "{at:#x}");
        }
        assert!(!full_size(&mut table));
        assert!(repair(&mut table));
        let mut other = shipped;
        assert!(repair(&mut other) && full_size(&mut other));
        assert_eq!(other, table);
    }

    #[test]
    fn ultra_water_gets_the_size_of_the_other_levels() {
        let mut table = fixture();
        assert!(!ultra_water(&mut table), "not the shipped switches");
        assert_eq!(table, fixture());
        for row in 0..4 {
            table[row * ROW + HALF_SIZE..][..12].copy_from_slice(if row < 3 { &HALF } else { &FULL });
        }
        let shipped = table;
        assert!(!ultra_water(&mut table[..SIZE - 1]));
        assert!(ultra_water(&mut table));
        let changed: Vec<_> = (0..SIZE).filter(|&at| table[at] != shipped[at]).collect();
        assert_eq!((changed, table[3 * ROW + HALF_SIZE + 8]), (vec![3 * ROW + HALF_SIZE + 8], 1));
        assert!(!ultra_water(&mut table), "once");
        // As `install` runs them: full size, then the ranges, then Ultra's water. Every level's water is at half size.
        let mut table = shipped;
        assert!(full_size(&mut table) && repair(&mut table) && ultra_water(&mut table));
        for row in 0..4 {
            assert_eq!(table[row * ROW + HALF_SIZE..][..12], FULL_BUT_WATER, "row {row}");
        }
    }

    #[test]
    fn unexpected_or_truncated_tables_remain_intact() {
        let mut table = fixture();
        assert!(!repair(&mut table[..SIZE - 1]));
        assert_eq!(table, fixture());
        for row in 0..4 {
            for range in RANGES {
                let mut table = fixture();
                table[row * ROW + range + 15] ^= 0x80;
                let before = table;
                assert!(!repair(&mut table));
                assert_eq!(table, before);
            }
        }
    }

    #[test]
    fn needs_pro_rt_heap_targets_high_res_series_x_pro_only() {
        assert!(needs_pro_rt_heap(true, true, None));
        assert!(needs_pro_rt_heap(true, true, Some((3840, 2160))));
        assert!(needs_pro_rt_heap(true, true, Some((3440, 1440))));
        assert!(needs_pro_rt_heap(true, true, Some((2560, 1440))));
        assert!(!needs_pro_rt_heap(true, true, Some((1920, 1080))));
        assert!(!needs_pro_rt_heap(false, true, Some((3840, 2160))));
        assert!(!needs_pro_rt_heap(true, false, Some((3840, 2160))));
    }

    #[test]
    fn grow_rt_heap_validates_and_raises_series_x_entry() {
        let mut span = [0xa5u8; HEAP_SPAN];
        span[HEAP_S_OFF..HEAP_S_OFF + 8].copy_from_slice(&STOCK_S_HEAP.to_le_bytes());
        span[HEAP_X_OFF..HEAP_X_OFF + 8].copy_from_slice(&STOCK_X_HEAP.to_le_bytes());
        let orig = span;
        assert_eq!(grow_rt_heap(&mut span), Some((2199, 3584)));
        assert_eq!(&span[HEAP_S_OFF..HEAP_S_OFF + 8], &orig[HEAP_S_OFF..HEAP_S_OFF + 8]);
        assert_eq!(
            u64::from_le_bytes(span[HEAP_X_OFF..HEAP_X_OFF + 8].try_into().unwrap()),
            PRO_X_HEAP
        );
        // Already at PRO_X_HEAP -> no-op
        assert_eq!(grow_rt_heap(&mut span), None);

        // Ultrawide-matched Series S == Series X below PRO_X_HEAP is accepted
        let mut uw = [0u8; HEAP_SPAN];
        let mid: u64 = 2560 << 20;
        uw[HEAP_S_OFF..HEAP_S_OFF + 8].copy_from_slice(&mid.to_le_bytes());
        uw[HEAP_X_OFF..HEAP_X_OFF + 8].copy_from_slice(&mid.to_le_bytes());
        assert_eq!(grow_rt_heap(&mut uw), Some((2560, 3584)));

        // Unexpected layout or truncated slice stays untouched
        let mut bad = orig;
        bad[HEAP_S_OFF] ^= 1;
        let bad_before = bad;
        assert_eq!(grow_rt_heap(&mut bad), None);
        assert_eq!(bad, bad_before);
        assert_eq!(grow_rt_heap(&mut bad[..HEAP_SPAN - 1]), None);
    }

    fn stock_page_pool_fixture(s_pages: u32) -> ([u8; PAGE_POOL_LEN], [[u8; 4]; 4]) {
        let mut block = [0u8; PAGE_POOL_LEN];
        block[0] = 0xb8;
        block[1..5].copy_from_slice(&s_pages.to_le_bytes());
        block[5..].copy_from_slice(&PAGE_POOL_TAIL);
        let refs = PAGE_ARRAY_REFS.map(|rva| rel32_addr(PAGE_ARRAY_OLD, rva + 4).unwrap());
        (block, refs)
    }

    #[test]
    fn pro_page_pool_patches_stock_and_ultrawide_series_s_variant() {
        let base: usize = 0x1_4000_0000;
        let size_of_image: usize = 0x0b00_0000;
        for (s_pages, new_array_addr) in [
            (STOCK_S_PAGES, base + size_of_image + 0x10000),
            (STOCK_X_PAGES, base - 0x40000),
        ] {
            let (block, refs) = stock_page_pool_fixture(s_pages);
            assert!(matches_stock_page_pool(&block, &refs));
            let (new_block, new_refs) =
                build_pro_page_pool_patches(base, &block, &refs, new_array_addr).unwrap();
            assert_eq!(&new_block[..7], &[0x90; 7]);
            assert_eq!(new_block[7], 0xbe);
            assert_eq!(u32::from_le_bytes(new_block[8..12].try_into().unwrap()), PRO_X_PAGES);
            assert_eq!(
                &new_block[12..20],
                &[0x48, 0x89, 0xf1, 0x48, 0xc1, 0xe1, 0x10, 0xe8]
            );
            let call_disp = i32::from_le_bytes(new_block[20..24].try_into().unwrap());
            assert_eq!(
                (PAGE_POOL_AT + PAGE_POOL_LEN) as i128 + i128::from(call_disp),
                PAGE_POOL_CALL as i128
            );
            for (&rva, disp_bytes) in PAGE_ARRAY_REFS.iter().zip(&new_refs) {
                let disp = i32::from_le_bytes(*disp_bytes);
                let target = (base + rva + 4) as i128 + i128::from(disp);
                assert_eq!(target, new_array_addr as i128);
            }
        }
    }

    #[test]
    fn pro_page_pool_skips_already_relocated_or_mismatched_sites() {
        let base: usize = 0x1_4000_0000;
        let near = base + 0x0b01_0000;
        let (block, refs) = stock_page_pool_fixture(STOCK_S_PAGES);
        let (relocated, relocated_refs) =
            build_pro_page_pool_patches(base, &block, &refs, near).unwrap();
        assert!(!matches_stock_page_pool(&relocated, &relocated_refs));
        assert!(build_pro_page_pool_patches(base, &relocated, &relocated_refs, near).is_none());

        let mut bad_refs = refs;
        bad_refs[2][0] ^= 1;
        assert!(!matches_stock_page_pool(&block, &bad_refs));
        assert!(build_pro_page_pool_patches(base, &block, &bad_refs, near).is_none());

        let mut bad_s = block;
        bad_s[1..5].copy_from_slice(&0x1000u32.to_le_bytes());
        assert!(!matches_stock_page_pool(&bad_s, &refs));

        // Out-of-rel32 reach address must fail cleanly.
        assert!(build_pro_page_pool_patches(base, &block, &refs, base + 0x1_0000_0000).is_none());
    }

    #[test]
    fn near_addresses_stays_within_rel32_reach() {
        let base: usize = 0x1_4000_0000;
        let size: usize = 0x0b00_0000;
        let cands: Vec<usize> = near_addresses(base, size, PRO_X_PAGE_ARRAY_BYTES).collect();
        assert!(!cands.is_empty());
        assert_eq!(cands[0], (base + size).next_multiple_of(0x10000));
        assert!(cands.iter().all(|&a| a % 0x10000 == 0 && a >= 0x10000));
        assert!(cands.iter().all(|&a| {
            rel32_addr(a, base).is_some() && rel32_addr(a, base + size).is_some()
        }));
        let below = base - PRO_X_PAGE_ARRAY_BYTES.next_multiple_of(0x10000);
        assert!(cands.contains(&below));
    }
}
