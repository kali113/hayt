//! The hooks placed in the title's own code. For the Metal structures'
//! memory (`HAYT_METAL_RT_FREE`): the table is the profile's `[bvh]`, else
//! `hayt_game::hooks` (`hayt_game::tables::bvh`). For the crowd and traffic
//! densities and the draw distance (`hayt_hle::population`): the table is
//! `hayt_game::hooks`. The detours are the loader's.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

/// `xmem_alloc_wc_256_or_break` and `xmem_free_bvh` as they were.
static BVH_ALLOC: AtomicUsize = AtomicUsize::new(0);
static BVH_FREE: AtomicUsize = AtomicUsize::new(0);

/// Beside `xmem_alloc_wc_256_or_break(size)`: the function as it was makes the block, and the
/// layer remembers it (`hayt_gpu::bvh::structure_block`). The title's structure memory
/// stays the title's.
extern "system" fn bvh_alloc(size: u64) -> u64 {
    // SAFETY: the function as it was, which takes the size and returns the address.
    let original: extern "system" fn(u64) -> u64 = unsafe { std::mem::transmute(BVH_ALLOC.load(Ordering::Acquire)) };
    let at = original(size);
    hayt_hle::bvh::structure_block(at, size);
    at
}

/// Beside `xmem_free_bvh(memory)`: the layer ends what it holds at the address
/// (`hayt_gpu::bvh::structure_freed`), then the function as it was gives the memory back;
/// its `rax` is passed back.
extern "system" fn bvh_freed(memory: u64) -> u64 {
    hayt_hle::bvh::structure_freed(memory);
    // SAFETY: the function as it was, which takes the address.
    let original: extern "system" fn(u64) -> u64 = unsafe { std::mem::transmute(BVH_FREE.load(Ordering::Acquire)) };
    original(memory)
}

/// mac (`HAYT_METAL_RT`): where the title counts its failed allocations of structure memory, for the
/// counters' line.
/// Read only where the structure memory's alloc is the code the table names.
pub fn bvh_failures(base: usize) {
    let Ok(Some((table, _))) = hayt_game::tables::bvh(None) else { return };
    let (alloc, Some(at)) = (&table.alloc, table.alloc_fail) else { return };
    // SAFETY: the image is mapped at `base`; the entry's bytes are read.
    if unsafe { std::slice::from_raw_parts((base + alloc.rva) as *const u8, alloc.entry.len()) } == &alloc.entry[..] {
        hayt_hle::bvh::alloc_failures_at(base + at);
    }
}

/// mac (`HAYT_METAL_RT_FREE=1`): detours `xmem_alloc_wc_256_or_break`
/// and `xmem_free_bvh` in the image at `base`, both or neither (both entries compared first),
/// to observe them, and gives `hayt_gpu::bvh` the structure arena's global. Call before the
/// title runs.
pub fn bvh_memory(base: usize) -> bool {
    let (table, origin) = match hayt_game::tables::bvh(None) {
        Ok(Some(found)) => found,
        Ok(None) => {
            tracing::warn!("hook: none in the table (xmem_alloc_wc_256_or_break, xmem_free_bvh, g_mem_bvh_arena_q): HAYT_METAL_RT_FREE does nothing");
            return false;
        }
        Err(why) => {
            tracing::warn!("hook: {why}: HAYT_METAL_RT_FREE does nothing");
            return false;
        }
    };
    let (alloc, free) = (&table.alloc, &table.free);
    // SAFETY: the image is mapped at `base`; each entry's bytes are read.
    let differs = [("xmem_alloc_wc_256_or_break", alloc), ("xmem_free_bvh", free)]
        .into_iter()
        .find(|(_, f)| unsafe { std::slice::from_raw_parts((base + f.rva) as *const u8, f.entry.len()) } != &f.entry[..]);
    if let Some((name, f)) = differs {
        tracing::warn!("hook: {name} at title+{:#x} is not the code the table names ({origin}): HAYT_METAL_RT_FREE does nothing", f.rva);
        return false;
    }
    hayt_hle::bvh::arena_at(base + table.arena);
    if let Some(at) = table.alloc_fail {
        hayt_hle::bvh::alloc_failures_at(base + at);
    }
    let placed = [
        ("xmem_alloc_wc_256_or_break", alloc, bvh_alloc as *const () as usize, &BVH_ALLOC),
        ("xmem_free_bvh", free, bvh_freed as *const () as usize, &BVH_FREE),
    ];
    for (name, f, hook, original) in placed {
        // SAFETY: the image is mapped at `base`, its entries compared above (the code the table names), and
        // no title code runs yet. Each detour alone only observes and runs the function as it was.
        match unsafe { hayt_loader::detour(base + f.rva, &f.entry, &f.rip_relative, hook, original) } {
            Ok(()) => tracing::debug!("hook: {name} at title+{:#x} (Metal structures' frees)", f.rva),
            Err(e) => {
                tracing::warn!("hook: {name} at title+{:#x} not placed: {e}", f.rva);
                return false;
            }
        }
    }
    println!("metal rt       the title's structure memory's alloc and free are observed ({origin}; HAYT_METAL_RT_FREE=1)");
    true
}

/// The density getters as they were.
static ORIG_CROWD_ACTIVE: AtomicUsize = AtomicUsize::new(0);
static ORIG_CROWD: AtomicUsize = AtomicUsize::new(0);
static ORIG_CROWD_PLACES: AtomicUsize = AtomicUsize::new(0);
static ORIG_TRAFFIC: AtomicUsize = AtomicUsize::new(0);
static ORIG_TRAFFIC_PARKED: AtomicUsize = AtomicUsize::new(0);

/// What each group's answers are multiplied by (`hayt_hle::population` keeps them).
static SCALE_CROWD_ACTIVE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(1.0_f32.to_bits());
static SCALE_CROWD: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(1.0_f32.to_bits());
static SCALE_TRAFFIC: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(1.0_f32.to_bits());

// The getter as it was, then its answer in xmm0 times the scale.
#[cfg(target_arch = "x86_64")]
macro_rules! density_hook {
    ($name:ident, $orig:ident, $scale:ident) => {
        #[unsafe(naked)]
        extern "C" fn $name() {
            core::arch::naked_asm!(
                "pushfq",
                "sub rsp, 0x20",
                "call qword ptr [rip + {orig}]",
                "vmulss xmm0, xmm0, dword ptr [rip + {scale}]",
                "add rsp, 0x20",
                "popfq",
                "ret",
                orig = sym $orig,
                scale = sym $scale,
            )
        }
    };
}

#[cfg(target_arch = "x86_64")]
density_hook!(crowd_active_hook, ORIG_CROWD_ACTIVE, SCALE_CROWD_ACTIVE);
#[cfg(target_arch = "x86_64")]
density_hook!(crowd_hook, ORIG_CROWD, SCALE_CROWD);
#[cfg(target_arch = "x86_64")]
density_hook!(crowd_places_hook, ORIG_CROWD_PLACES, SCALE_CROWD);
#[cfg(target_arch = "x86_64")]
density_hook!(traffic_hook, ORIG_TRAFFIC, SCALE_TRAFFIC);
#[cfg(target_arch = "x86_64")]
density_hook!(traffic_parked_hook, ORIG_TRAFFIC_PARKED, SCALE_TRAFFIC);

#[cfg(target_arch = "x86_64")]
fn density_hook_addrs() -> [usize; 5] {
    [
        crowd_active_hook as *const () as usize,
        crowd_hook as *const () as usize,
        crowd_places_hook as *const () as usize,
        traffic_hook as *const () as usize,
        traffic_parked_hook as *const () as usize,
    ]
}

/// On `arm64ec`, emit 5 tiny x86-64 stubs into executable memory so x86-64
/// title callers scale `xmm0` without needing x86-64 `#[unsafe(naked)]`.
#[cfg(not(target_arch = "x86_64"))]
fn density_hook_addrs() -> [usize; 5] {
    use std::sync::OnceLock;

    const MEM_COMMIT: u32 = 0x1000;
    const MEM_RESERVE: u32 = 0x2000;
    const PAGE_READWRITE: u32 = 0x04;
    const PAGE_EXECUTE_READ: u32 = 0x20;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn VirtualAlloc(addr: *const core::ffi::c_void, size: usize, ty: u32, prot: u32) -> *mut core::ffi::c_void;
        fn VirtualProtect(addr: *const core::ffi::c_void, size: usize, prot: u32, old: *mut u32) -> i32;
    }

    const STRIDE: usize = 64;
    static SLAB: OnceLock<usize> = OnceLock::new();
    let base = *SLAB.get_or_init(|| {
        let pairs: [(&AtomicUsize, &std::sync::atomic::AtomicU32); 5] = [
            (&ORIG_CROWD_ACTIVE, &SCALE_CROWD_ACTIVE),
            (&ORIG_CROWD, &SCALE_CROWD),
            (&ORIG_CROWD_PLACES, &SCALE_CROWD),
            (&ORIG_TRAFFIC, &SCALE_TRAFFIC),
            (&ORIG_TRAFFIC_PARKED, &SCALE_TRAFFIC),
        ];
        let size = pairs.len() * STRIDE;
        // SAFETY: allocates a private slab for 5 64-byte x86-64 stubs.
        unsafe {
            let mem = VirtualAlloc(std::ptr::null(), size, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)
                as *mut u8;
            assert!(!mem.is_null(), "VirtualAlloc failed for density hook stubs");
            for (i, &(orig, scale)) in pairs.iter().enumerate() {
                let mut stub = [0xCCu8; STRIDE];
                // pushfq; sub rsp, 0x20
                stub[0..5].copy_from_slice(&[0x9C, 0x48, 0x83, 0xEC, 0x20]);
                // mov rax, imm64(&orig); call qword ptr [rax]
                stub[5..7].copy_from_slice(&[0x48, 0xB8]);
                stub[7..15].copy_from_slice(&((orig as *const AtomicUsize) as u64).to_le_bytes());
                stub[15..17].copy_from_slice(&[0xFF, 0x10]);
                // mov rax, imm64(&scale); mulss xmm0, dword ptr [rax]
                stub[17..19].copy_from_slice(&[0x48, 0xB8]);
                stub[19..27].copy_from_slice(
                    &((scale as *const std::sync::atomic::AtomicU32) as u64).to_le_bytes(),
                );
                stub[27..31].copy_from_slice(&[0xF3, 0x0F, 0x59, 0x00]);
                // add rsp, 0x20; popfq; ret
                stub[31..37].copy_from_slice(&[0x48, 0x83, 0xC4, 0x20, 0x9D, 0xC3]);
                std::ptr::copy_nonoverlapping(stub.as_ptr(), mem.add(i * STRIDE), STRIDE);
            }
            let mut old = 0;
            VirtualProtect(mem.cast(), size, PAGE_EXECUTE_READ, &mut old);
            mem as usize
        }
    });
    [base, base + STRIDE, base + 2 * STRIDE, base + 3 * STRIDE, base + 4 * STRIDE]
}

type TitleHook<'a> = (&'a str, &'a hayt_game::hooks::Function, usize, &'a AtomicUsize);

/// Whether every function of `group` starts in the image at `base` with the bytes the table has.
fn group_matches(base: usize, group: &[TitleHook]) -> bool {
    group.iter().all(|&(name, f, _, _)| {
        // SAFETY: the image is mapped at `base`; the entry's bytes are read.
        let same = unsafe { std::slice::from_raw_parts((base + f.rva) as *const u8, f.entry.len()) } == f.entry;
        if !same {
            tracing::warn!("hook: {name} at title+{:#x} is not the code the table names", f.rva);
        }
        same
    })
}

/// Detours every function of `group`; `false` at the first not placed.
fn place_group(base: usize, group: &[TitleHook]) -> bool {
    group.iter().all(|&(name, f, hook, original)| {
        // SAFETY: the image is mapped at `base`, the group's entries were compared with the table
        // (`group_matches`), and no title code runs yet. Each detour runs the function as it was.
        match unsafe { hayt_loader::detour(base + f.rva, f.entry, f.rip_relative, hook, original) } {
            Ok(()) => {
                tracing::debug!("hook: {name} at title+{:#x}", f.rva);
                true
            }
            Err(e) => {
                tracing::warn!("hook: {name} at title+{:#x} not placed: {e}", f.rva);
                false
            }
        }
    })
}

/// `HAYT_CROWD_DENSITY`, `HAYT_TRAFFIC_DENSITY`: detours the title's density getters in the image at
/// `base`, a group only where its switch is set and every entry of the group is the code the table
/// names (all compared before any is written). A group not placed stays at 1. Call before the title runs.
pub fn population(base: usize) {
    hayt_hle::population::read_switches();
    let (crowd_asked, traffic_asked) = (hayt_hle::population::crowd_asked(), hayt_hle::population::traffic_asked());
    if !crowd_asked && !traffic_asked {
        return;
    }
    let Some(p) = hayt_game::hooks::hooks().population.as_ref() else {
        tracing::warn!("hook: none in the table (the density getters): HAYT_CROWD_DENSITY and HAYT_TRAFFIC_DENSITY do nothing");
        return;
    };
    let [h_crowd_active, h_crowd, h_crowd_places, h_traffic, h_traffic_parked] = density_hook_addrs();
    let crowd: [TitleHook; 3] = [
        ("the crowd's active share", &p.crowd_active, h_crowd_active, &ORIG_CROWD_ACTIVE),
        ("the crowd density", &p.crowd, h_crowd, &ORIG_CROWD),
        ("the crowd density at set places", &p.crowd_places, h_crowd_places, &ORIG_CROWD_PLACES),
    ];
    let traffic: [TitleHook; 2] = [
        ("the traffic density", &p.traffic, h_traffic, &ORIG_TRAFFIC),
        ("the parked traffic density", &p.traffic_parked, h_traffic_parked, &ORIG_TRAFFIC_PARKED),
    ];
    let crowd_ok = crowd_asked && group_matches(base, &crowd) && place_group(base, &crowd);
    let traffic_ok = traffic_asked && group_matches(base, &traffic) && place_group(base, &traffic);
    hayt_hle::population::set_hook_targets(&SCALE_CROWD_ACTIVE, &SCALE_CROWD, &SCALE_TRAFFIC);
    hayt_hle::population::mark_hooked(crowd_ok, traffic_ok);
    let says = |asked: bool, ok: bool, value: f32| match (asked, ok) {
        (false, _) => "not set, no hook".to_owned(),
        (true, false) => "1, its hooks not placed".to_owned(),
        (true, true) => value.to_string(),
    };
    println!(
        "population     crowd density {}, traffic density {} (HAYT_CROWD_DENSITY, HAYT_TRAFFIC_DENSITY)",
        says(crowd_asked, crowd_ok, hayt_hle::population::crowd()),
        says(traffic_asked, traffic_ok, hayt_hle::population::traffic()),
    );
}

/// `HAYT_DRAW_SCALE`: holds the title's world detail distance scale at the title's own value times the
/// switch (`hayt_hle::population::hold_detail`). The global is found from the start-up code that stores
/// it, and only where that code is what the table names; no title code is changed. Call before the title runs.
pub fn draw_scale(base: usize) {
    let Some(scale) = hayt_hle::population::draw_scale() else { return };
    let Some(store) = hayt_game::hooks::hooks().detail_scale.as_ref() else {
        tracing::warn!("hook: none in the table (the world detail scale): HAYT_DRAW_SCALE does nothing");
        return;
    };
    // SAFETY: the image is mapped at `base`; the code's bytes are read.
    let code = unsafe { std::slice::from_raw_parts((base + store.rva) as *const u8, store.code.len()) };
    let Some(at) = (code == store.code).then(|| store.global(code)).flatten() else {
        tracing::warn!("hook: the code at title+{:#x} is not the code the table names: HAYT_DRAW_SCALE does nothing", store.rva);
        return;
    };
    // SAFETY: the f32 global the title's own start-up code stores, in the image mapped for the process's life.
    unsafe { hayt_hle::population::hold_detail(base + at, scale) };
    println!("draw distance  the world detail scale is held at {scale} of the title's own (HAYT_DRAW_SCALE)");
}

static RENDER_SIZE: AtomicUsize = AtomicUsize::new(0);

static RENDER_PERCENT: OnceLock<i32> = OnceLock::new();

// From half size (FSR 4's Performance ratio; FSR 4 Lite's GPU check passes 960x544 -> 1920x1080) up to the title's
// quality scale. Balanced is 58%; below it the game runs faster on GPU-bound Macs and looks softer.
fn render_percent(mode: &str) -> Option<i32> {
    match mode.trim().to_ascii_lowercase().as_str() {
        "balanced" => Some(58),
        "performance" => Some(50),
        mode => mode.strip_suffix('%')?.parse().ok().filter(|p| (40..=66).contains(p)),
    }
}

// Round each dimension to the title's 16-pixel grid.
fn scaled_side(output: i32, percent: i32) -> i32 {
    hayt_core::frame_budget::scaled_side(output.max(0) as u32, percent) as i32
}

extern "system" fn scaled_size(context: usize, width: *mut i32, height: *mut i32, x: i32, y: i32) -> i32 {
    type Original = extern "system" fn(usize, *mut i32, *mut i32, i32, i32) -> i32;
    // SAFETY: the checked detour saves this function before the title starts.
    let original: Original = unsafe { std::mem::transmute(RENDER_SIZE.load(Ordering::Acquire)) };
    let result = original(context, width, height, x, y);
    if width.is_null() || height.is_null() || x < 16 || y < 16 {
        return result;
    }
    let Some(&percent) = RENDER_PERCENT.get() else { return result };
    let base = RESIZE_BASE.load(Ordering::Acquire);
    let percent = if base != 0 && x >= 1280 && y >= 720 {
        let allocating = width as usize == base + TARGET_WIDTH && height as usize == base + TARGET_WIDTH + 4;
        hayt_core::frame_budget::adaptive_size((x as u32, y as u32), percent, allocating, || {
            // SAFETY: `resize_matches` checked this whole function: it sets the title's resize flag and returns.
            let request: extern "system" fn() = unsafe { std::mem::transmute(base + REQUEST_RESIZE) };
            request();
        })
    } else {
        percent
    };
    let (w, h) = (scaled_side(x, percent), scaled_side(y, percent));
    // SAFETY: the verified function writes these two output dimensions and returns the height.
    unsafe {
        if result != height.read() || w > width.read() || h > result {
            return result;
        }
        width.write(w);
        height.write(h);
    }
    h
}

// The title lays its render targets out again at every size change. For each target it finds the
// later targets that share a memory page with it by comparing every pair of page lists: about
// 320 ms of one switch on M5 Pro. `overlaps` answers the same question from an index of the pages.
// Measured on Apple family 10 (M5 Pro) only.
const OVERLAP_LOOP: usize = 0x247_41f2;
const OVERLAP_DONE: usize = 0x247_42b5;
// The loop as the supported build has it, from the detour to the code that takes its answer.
const OVERLAP_CODE: [u8; 231] = [
    0x48, 0x8d, 0x0c, 0x40, 0x48, 0x8d, 0x70, 0x01, 0x49, 0x8d, 0x0c, 0xcf, 0x48, 0x89, 0x4d, 0x08, 0x4c, 0x39,
    0xee, 0x0f, 0x83, 0xaa, 0x00, 0x00, 0x00, 0x44, 0x8b, 0x41, 0x08, 0x41, 0x81, 0xf8, 0x00, 0x00, 0x01, 0x00,
    0x0f, 0x82, 0x99, 0x00, 0x00, 0x00, 0x41, 0xc1, 0xe8, 0x10, 0x49, 0x89, 0xf1, 0x4f, 0x8d, 0x14, 0x49, 0x47,
    0x8b, 0x5c, 0xd7, 0x08, 0x41, 0x81, 0xfb, 0x00, 0x00, 0x01, 0x00, 0x72, 0x74, 0x4f, 0x8d, 0x14, 0xd7, 0x41,
    0xc1, 0xeb, 0x10, 0x31, 0xdb, 0x45, 0x31, 0xff, 0x41, 0xf6, 0xc7, 0x01, 0x75, 0x32, 0x48, 0x8b, 0x4d, 0x10,
    0x48, 0x8b, 0x3c, 0xc1, 0x4e, 0x8b, 0x2c, 0xc9, 0x4c, 0x8b, 0x24, 0xdf, 0xbf, 0x01, 0x00, 0x00, 0x00, 0x4d,
    0x3b, 0x64, 0xfd, 0xf8, 0x44, 0x89, 0xf9, 0x41, 0x0f, 0x94, 0xc7, 0x41, 0x08, 0xcf, 0x4c, 0x39, 0xdf, 0x73,
    0x09, 0x48, 0xff, 0xc7, 0x41, 0xf6, 0xc7, 0x01, 0x74, 0xe3, 0x48, 0xff, 0xc3, 0x4c, 0x39, 0xc3, 0x73, 0x06,
    0x41, 0xf6, 0xc7, 0x01, 0x74, 0xba, 0x41, 0xf6, 0xc7, 0x01, 0x74, 0x13, 0x49, 0x8b, 0x0a, 0x4c, 0x8b, 0x5d,
    0x18, 0x41, 0x89, 0xd2, 0xff, 0xc2, 0x48, 0x8b, 0x09, 0x4b, 0x89, 0x0c, 0xd3, 0x4c, 0x8b, 0x6d, 0xf8, 0x4c,
    0x8b, 0x7d, 0x00, 0x49, 0xff, 0xc1, 0x4d, 0x39, 0xe9, 0x0f, 0x82, 0x6e, 0xff, 0xff, 0xff, 0x48, 0x8b, 0x45,
    0x08, 0x48, 0x8b, 0x00, 0x48, 0x8b, 0x08, 0x48, 0x83, 0xec, 0x20, 0x4c, 0x8b, 0x45, 0x18, 0xe8, 0x64, 0xaf,
    0xff, 0xfe, 0x48, 0x83, 0xc4, 0x20, 0x4c, 0x39, 0xee, 0x0f, 0x85, 0x94, 0xfe, 0xff, 0xff,
];
static OVERLAP_ORIGINAL: AtomicUsize = AtomicUsize::new(0);
static OVERLAP_RESUME: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    // The pages of one layout: who asked (entries, lists, count) and each page's targets in order.
    static PAGES: std::cell::RefCell<((usize, usize, usize), std::collections::HashMap<u64, Vec<u32>>)> =
        std::cell::RefCell::new(((0, 0, 0), std::collections::HashMap::new()));
}

/// Appends to `out[count..]` the object of every entry after `i` that has a page of entry `i`'s, in
/// the entries' order, as the title's loop does: the new count.
///
/// # Safety
/// `entries` has `n` 24-byte entries (a pointer to the object's pointer, and the number of pages in
/// the high half of the 32 bits at +8); `lists[k]` has entry `k`'s pages; `out` has room for `n`.
unsafe extern "system" fn overlaps(entries: *const [u64; 3], lists: *const *const u64, n: usize, i: usize, out: *mut u64, count: u32) -> u32 {
    // SAFETY: by contract, for every read below.
    let pages = |k: usize| unsafe {
        let len = ((*entries.add(k))[1] as u32 >> 16) as usize;
        std::slice::from_raw_parts(*lists.add(k), len)
    };
    let mine = pages(i);
    if i + 1 >= n || mine.is_empty() {
        return count;
    }
    PAGES.with_borrow_mut(|(key, index)| {
        let now = (entries as usize, lists as usize, n);
        if i == 0 || *key != now {
            *key = now;
            index.clear();
            for k in 0..n {
                for &page in pages(k) {
                    index.entry(page).or_default().push(k as u32);
                }
            }
        }
        let mut later: Vec<u32> = mine.iter().filter_map(|p| index.get(p)).flatten().copied().filter(|&k| k as usize > i).collect();
        later.sort_unstable();
        later.dedup();
        let mut count = count;
        for k in later {
            // SAFETY: by contract: the entry's first field points at the object's pointer.
            unsafe { *out.add(count as usize) = *((*entries.add(k as usize))[0] as *const u64) };
            count += 1;
        }
        count
    })
}

// Entered in place of the loop's first two instructions, in the title's frame: rax is the entry,
// r13 the count, r15 the entries, edx the answers so far, [rbp+0x10] the lists, [rbp+0x18] the answers.
#[cfg(target_arch = "x86_64")]
#[unsafe(naked)]
extern "C" fn overlap_hook() {
    core::arch::naked_asm!(
        "lea rcx, [rax + 2*rax]",
        "lea rsi, [rax + 1]",
        "lea rcx, [r15 + 8*rcx]",
        "mov [rbp + 8], rcx",
        "sub rsp, 0x30",
        "mov [rsp + 0x28], rdx",
        "mov rcx, r15",
        "mov r8, r13",
        "mov r9, rax",
        "mov rax, [rbp + 0x18]",
        "mov [rsp + 0x20], rax",
        "mov rdx, [rbp + 0x10]",
        "call {overlaps}",
        "add rsp, 0x30",
        "mov edx, eax",
        "jmp qword ptr [rip + {resume}]",
        overlaps = sym overlaps,
        resume = sym OVERLAP_RESUME,
    )
}

// The hook is x86-64 code entered from the title's own: under ARM64EC it is left out and the title's
// loop runs as it is.
#[cfg(not(target_arch = "x86_64"))]
fn install_overlaps(_base: usize) -> bool {
    false
}

#[cfg(target_arch = "x86_64")]
fn install_overlaps(base: usize) -> bool {
    // SAFETY: `resize_matches` checked that the image reaches past this code.
    if unsafe { std::slice::from_raw_parts((base + OVERLAP_LOOP) as *const u8, OVERLAP_CODE.len()) } != OVERLAP_CODE {
        return false;
    }
    OVERLAP_RESUME.store(base + OVERLAP_DONE, Ordering::Release);
    // SAFETY: the two displaced instructions are whole, hold no branch and only their start is branched to;
    // the hook leaves every register the code at `OVERLAP_DONE` reads as the loop does. No title code runs yet.
    unsafe { hayt_loader::detour(base + OVERLAP_LOOP, &OVERLAP_CODE[..8], &[], overlap_hook as *const () as usize, &OVERLAP_ORIGINAL) }.is_ok()
}

static RESIZE_BASE: AtomicUsize = AtomicUsize::new(0);
const REQUEST_RESIZE: usize = 0x247_3670;
const TARGET_WIDTH: usize = 0x99F_ECF8;

// The supported build passes the addresses of its global width and height
// only when allocating targets. Check both RIP-relative references and the
// entire request method before allowing the balanced hook to change tiers.
fn resize_matches(base: usize, image_size: usize) -> bool {
    if image_size < TARGET_WIDTH + 8 {
        return false;
    }
    let matches = |rva: usize, bytes: &[u8]| {
        // SAFETY: both code ranges are below the checked globals in the mapped image.
        unsafe { std::slice::from_raw_parts((base + rva) as *const u8, bytes.len()) == bytes }
    };
    matches(REQUEST_RESIZE, &[0xc6, 0x05, 0xa9, 0xad, 0x16, 0x05, 0x01, 0xc3])
        && matches(0x1DE_40DD, &[
            0x48, 0x8d, 0x0d, 0x14, 0xac, 0xc1, 0x07, 0x99, 0x41, 0xf7, 0xf8,
            0x48, 0x8d, 0x15, 0x0d, 0xac, 0xc1, 0x07,
        ])
}

pub fn render_mode(base: usize, image_size: usize) {
    let Ok(mode) = std::env::var("HAYT_UPSCALER_MODE") else { return };
    if matches!(mode.trim(), "" | "quality") {
        return;
    }
    let Some(percent) = render_percent(&mode) else {
        tracing::warn!("HAYT_UPSCALER_MODE accepts balanced, performance, quality or 40% through 66%, keeping the title's size");
        return;
    };
    let size = hayt_game::hooks::Function {
        rva: 0x28E_F680,
        entry: &[0x41, 0x56, 0x56, 0x57, 0x53],
        rip_relative: &[],
    };
    let group = [("render size", &size, scaled_size as *const () as usize, &RENDER_SIZE)];
    if !group_matches(base, &group) {
        tracing::warn!("render scale override unavailable for this title build");
        return;
    }
    if RENDER_PERCENT.set(percent).is_ok() && place_group(base, &group) {
        if hayt_core::frame_budget::adaptive() {
            if resize_matches(base, image_size) {
                if std::env::var("HAYT_FRAME_BUDGET_OVERLAPS").as_deref() != Ok("0") {
                    tracing::info!(placed = install_overlaps(base), "render target overlap index");
                }
                RESIZE_BASE.store(base, Ordering::Release);
            } else {
                tracing::warn!("adaptive resize unavailable for this title build, keeping {mode}");
            }
        }
        tracing::info!("HAYT_UPSCALER_MODE={mode}: using {percent}% render scale on the FidelityFX path");
    }
}

static FIRST_PERSON_SELECT: AtomicUsize = AtomicUsize::new(0);
static FIRST_PERSON_STATE: AtomicUsize = AtomicUsize::new(0);
static FIRST_PERSON_MODE_AT: AtomicUsize = AtomicUsize::new(0);

extern "C" fn first_person_selecting() {
    // SAFETY: the title's own accessor, which takes no arguments, called on the camera thread
    // as the title calls it.
    let state = unsafe {
        std::mem::transmute::<usize, extern "C" fn() -> usize>(FIRST_PERSON_STATE.load(Ordering::Acquire))
    }();
    if state != 0 {
        // SAFETY: the live object whose view mode the title's own test reads.
        unsafe {
            hayt_hle::firstperson::selecting(
                (state + FIRST_PERSON_MODE_AT.load(Ordering::Acquire)) as *mut u32,
            )
        };
    }
}

#[cfg(target_arch = "x86_64")]
#[unsafe(naked)]
extern "C" fn first_person_select() {
    core::arch::naked_asm!(
        "pushfq",
        "push rax",
        "push rcx",
        "push rdx",
        "push r8",
        "push r9",
        "push r10",
        "push r11",
        "sub rsp, 0x88",
        "movups [rsp + 0x20], xmm0",
        "movups [rsp + 0x30], xmm1",
        "movups [rsp + 0x40], xmm2",
        "movups [rsp + 0x50], xmm3",
        "movups [rsp + 0x60], xmm4",
        "movups [rsp + 0x70], xmm5",
        "call {selecting}",
        "movups xmm0, [rsp + 0x20]",
        "movups xmm1, [rsp + 0x30]",
        "movups xmm2, [rsp + 0x40]",
        "movups xmm3, [rsp + 0x50]",
        "movups xmm4, [rsp + 0x60]",
        "movups xmm5, [rsp + 0x70]",
        "add rsp, 0x88",
        "pop r11",
        "pop r10",
        "pop r9",
        "pop r8",
        "pop rdx",
        "pop rcx",
        "pop rax",
        "popfq",
        "jmp qword ptr [rip + {original}]",
        selecting = sym first_person_selecting,
        original = sym FIRST_PERSON_SELECT,
    )
}

#[cfg(target_arch = "x86_64")]
fn first_person_select_addr() -> usize {
    first_person_select as *const () as usize
}

/// Encodes a register-, XMM-, and flag-preserving x86-64 detour stub that calls
/// `selecting` and tail-jumps to `*original_slot` via a reserved stack slot.
#[cfg(any(not(target_arch = "x86_64"), test))]
fn encode_first_person_stub(selecting: usize, original_slot: usize) -> Vec<u8> {
    let mut c = Vec::with_capacity(128);
    // Reserve jump-target slot above saved flags/registers (does not modify flags),
    // then push flags + volatile GPRs. 9 pushes (72 B) from rsp % 16 == 8 -> 0 mod 16.
    c.extend([
        0x50, // push rax (reserved target slot)
        0x9C, // pushfq
        0x50, 0x51, 0x52, // push rax, rcx, rdx
        0x41, 0x50, 0x41, 0x51, 0x41, 0x52, 0x41, 0x53, // push r8..r11
    ]);
    // 0x20 Win64 shadow space + 6 * 16 B for xmm0..xmm5 (keeps rsp % 16 == 0).
    c.extend([0x48, 0x81, 0xEC, 0x80, 0x00, 0x00, 0x00]); // sub rsp, 0x80
    for x in 0..6u8 {
        c.extend([0x0F, 0x11, 0x44 | (x << 3), 0x24, 0x20 + 0x10 * x]); // movups [rsp+..], xmmN
    }
    c.extend([0x48, 0xB8]); // mov rax, imm64(selecting)
    c.extend((selecting as u64).to_le_bytes());
    c.extend([0xFF, 0xD0]); // call rax
    for x in 0..6u8 {
        c.extend([0x0F, 0x10, 0x44 | (x << 3), 0x24, 0x20 + 0x10 * x]); // movups xmmN, [rsp+..]
    }
    c.extend([0x48, 0x81, 0xC4, 0x80, 0x00, 0x00, 0x00]); // add rsp, 0x80
    // Load *original_slot into the reserved target slot at [rsp + 0x40] (above r11..rax + rflags).
    c.extend([0x48, 0xB8]); // mov rax, imm64(original_slot)
    c.extend((original_slot as u64).to_le_bytes());
    c.extend([0x48, 0x8B, 0x00]); // mov rax, [rax]
    c.extend([0x48, 0x89, 0x44, 0x24, 0x40]); // mov [rsp + 0x40], rax
    c.extend([
        0x41, 0x5B, 0x41, 0x5A, 0x41, 0x59, 0x41, 0x58, // pop r11..r8
        0x5A, 0x59, 0x58, // pop rdx, rcx, rax
        0x9D, // popfq
        0xC3, // ret (pops *original_slot into rip, preserving all regs and flags)
    ]);
    c
}

/// On `arm64ec`, emit the x86-64 camera-selector stub into executable memory so
/// the emulated x86-64 title preserves all registers/XMM/flags across `first_person_selecting`.
#[cfg(not(target_arch = "x86_64"))]
fn first_person_select_addr() -> usize {
    const MEM_COMMIT: u32 = 0x1000;
    const MEM_RESERVE: u32 = 0x2000;
    const PAGE_READWRITE: u32 = 0x04;
    const PAGE_EXECUTE_READ: u32 = 0x20;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn VirtualAlloc(addr: *const core::ffi::c_void, size: usize, ty: u32, prot: u32) -> *mut core::ffi::c_void;
        fn VirtualProtect(addr: *const core::ffi::c_void, size: usize, prot: u32, old: *mut u32) -> i32;
        fn FlushInstructionCache(process: *mut core::ffi::c_void, base: *const core::ffi::c_void, size: usize) -> i32;
        fn GetCurrentProcess() -> *mut core::ffi::c_void;
    }

    static STUB: OnceLock<usize> = OnceLock::new();
    *STUB.get_or_init(|| {
        let code = encode_first_person_stub(
            first_person_selecting as *const () as usize,
            (&FIRST_PERSON_SELECT as *const AtomicUsize) as usize,
        );
        // SAFETY: allocates a private executable page for the camera-selector stub.
        unsafe {
            let mem = VirtualAlloc(std::ptr::null(), 4096, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) as *mut u8;
            assert!(!mem.is_null(), "VirtualAlloc failed for first_person_select stub");
            std::ptr::copy_nonoverlapping(code.as_ptr(), mem, code.len());
            let mut old = 0;
            VirtualProtect(mem.cast(), 4096, PAGE_EXECUTE_READ, &mut old);
            FlushInstructionCache(GetCurrentProcess(), mem.cast(), code.len());
            mem as usize
        }
    })
}

/// Detours the title's camera selector in the image at `base`, enabling the
/// `first_person` option (F10 menu or F7) and the first-person FOV hook.
pub fn first_person(base: usize) {
    let Some(p) = hayt_game::hooks::hooks().first_person.as_ref() else {
        tracing::warn!("hook: none for this build (camera selector): the first-person option does nothing");
        return;
    };
    let f = &p.select;
    // SAFETY: the image is mapped at `base`; verify entry bytes before detouring.
    if unsafe { std::slice::from_raw_parts((base + f.rva) as *const u8, f.entry.len()) } != f.entry {
        tracing::warn!("hook: camera selector at title+{:#x} does not match expected bytes", f.rva);
        return;
    }
    FIRST_PERSON_STATE.store(base + p.view_state, Ordering::Release);
    FIRST_PERSON_MODE_AT.store(p.view_mode_at, Ordering::Release);
    // SAFETY: verified entry bytes, idle image, hook preserves all registers and stack.
    match unsafe {
        hayt_loader::detour(
            base + f.rva,
            f.entry,
            f.rip_relative,
            first_person_select_addr(),
            &FIRST_PERSON_SELECT,
        )
    } {
        Ok(()) => {
            tracing::debug!("hook: the camera selector at title+{:#x} (first-person view, F7 or the menu)", f.rva);
            // SAFETY: same idle image as the selector above, whose bytes matched.
            unsafe { crate::first_person_fov::install(base) };
        }
        Err(e) => tracing::warn!(
            "hook: the camera selector at title+{:#x} not placed: {e}; the first-person option does nothing",
            f.rva
        ),
    }
}

/// Leaves out the darker vignette when aiming or moving fast when `aim_vignette`
/// is off (`HAYT_AIM_VIGNETTE=0` or F10 `settings.ini`).
pub fn aim_vignette(base: usize) {
    use hayt_hle::settings::options::ScreenEffect;
    if hayt_hle::settings::screen_effect_kept(ScreenEffect::AimVignette) {
        return;
    }
    let Some(p) = hayt_game::hooks::hooks().aim_vignette.as_ref() else {
        return;
    };
    for (rva, bytes) in p.guards {
        // SAFETY: the image is mapped at `base`; verify bytes before writing.
        let found = unsafe { std::slice::from_raw_parts((base + rva) as *const u8, bytes.len()) };
        if found != bytes {
            tracing::warn!("hook: aim vignette not left out: title+{rva:#x} bytes differ");
            return;
        }
    }
    let [aim, fast] = p.jumps();
    let [(_, a), (_, f)] = p.guards;
    let jne = |g: &[u8]| [g[g.len() - 2], g[g.len() - 1]];
    let jmp = |g: &[u8]| [0xEB, g[g.len() - 1]];
    let ok = hayt_loader::patch_code(base as u64, aim as u32, &jne(a), &jmp(a))
        && (hayt_loader::patch_code(base as u64, fast as u32, &jne(f), &jmp(f)) || {
            hayt_loader::patch_code(base as u64, aim as u32, &jmp(a), &jne(a));
            false
        });
    if ok {
        tracing::info!("hook: aim and speed vignette left out (title+{aim:#x}, title+{fast:#x})");
    } else {
        tracing::warn!("hook: aim and speed vignette patch failed");
    }
}

static SETTINGS_APPLY: AtomicUsize = AtomicUsize::new(0);
static SETTINGS_ASK: AtomicUsize = AtomicUsize::new(0);

extern "system" fn settings_applied(manager: usize, settings: usize, flag: u32) -> u64 {
    // SAFETY: original function with its own arguments.
    let original: extern "system" fn(usize, usize, u32) -> u64 =
        unsafe { std::mem::transmute(SETTINGS_APPLY.load(Ordering::Acquire)) };
    // SAFETY: the title's manager and its writable settings block, on the applying thread.
    unsafe { hayt_hle::settings::applied(manager, settings as *mut u8, || original(manager, settings, flag)) }
}

extern "system" fn settings_asked(manager: usize) -> u64 {
    // SAFETY: the title's frame settings manager at needs_update entry.
    unsafe { hayt_hle::settings::asking(manager) };
    // SAFETY: original function with its own argument.
    let original: extern "system" fn(usize) -> u64 =
        unsafe { std::mem::transmute(SETTINGS_ASK.load(Ordering::Acquire)) };
    original(manager)
}

/// Detours `frame_settings_mgr_apply` and `frame_settings_mgr_needs_update`
/// so motion blur settings (`motion_blur`, `motion_blur_limit`, `motion_blur_scale`),
/// the HDR sliders (`HAYT_HDR_SLIDERS`) and the frame-rate limit (`frame_rate`) reach the title both at startup and live from F10.
pub fn title_settings(base: usize) {
    let Some(m) = hayt_game::hooks::hooks().settings.as_ref() else {
        return;
    };
    let group = [
        ("frame_settings_mgr_apply", &m.apply, settings_applied as *const () as usize, &SETTINGS_APPLY),
        ("frame_settings_mgr_needs_update", &m.needs_update, settings_asked as *const () as usize, &SETTINGS_ASK),
    ];
    if group_matches(base, &group) && place_group(base, &group) {
        hayt_hle::settings::hook_manager(m.current_at, m.pending_flag_at);
        hayt_hle::settings::hook_hdr_sliders(base + m.hdr_listener, base + m.hdr_paper_white);
        tracing::debug!("hook: title frame settings manager detoured (motion blur)");
    }
}

/// `HAYT_NO_SPEED_DROP=1`: holds the title's texture streaming speed threshold (`hayt_hle::speeddrop`).
/// The threshold is data, with no code of its own to compare, so it is held only where the functions the table
/// names around the image are the code it has. Call before any of them is detoured.
pub fn speed_drop(base: usize) {
    if !hayt_hle::speeddrop::asked() {
        return;
    }
    static UNUSED: AtomicUsize = AtomicUsize::new(0);
    let hooks = hayt_game::hooks::hooks();
    let (Some(motion), Some(m), Some(list)) = (hooks.motion_state, hooks.settings.as_ref(), hooks.instance_list.as_ref()) else {
        return;
    };
    let known = [
        ("frame_settings_mgr_apply", &m.apply, 0, &UNUSED),
        ("frame_settings_mgr_needs_update", &m.needs_update, 0, &UNUSED),
        ("instance_list_add", &list.add, 0, &UNUSED),
    ];
    if group_matches(base, &known) {
        // SAFETY: the image is mapped at `base` for the process's life, and its code is the table's.
        unsafe { hayt_hle::speeddrop::install(base + motion) };
    } else {
        tracing::warn!("speed drop: not held, this executable is not the one the table is for (HAYT_NO_SPEED_DROP)");
    }
}

/// Bounded append guard for the 47,500-entry instance array, on by default
/// (`HAYT_INSTANCE_LIST_GUARD=0` leaves it out).
pub fn install_instance_list_guard(base: usize, size_of_image: usize) {
    if instance_list_wanted(std::env::var("HAYT_INSTANCE_LIST_GUARD").ok().as_deref()) {
        instance_list::install(base, size_of_image);
    }
}

fn instance_list_wanted(value: Option<&str>) -> bool {
    value.map(str::trim) != Some("0")
}

#[test]
fn only_a_zero_leaves_the_instance_list_guard_out() {
    for on in [None, Some(""), Some("1")] {
        assert!(instance_list_wanted(on), "{on:?}");
    }
    assert!(!instance_list_wanted(Some("0")));
    assert!(!instance_list_wanted(Some(" 0 ")));
}

mod instance_list {
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
    use std::time::Instant;
    use hayt_game::hooks::InstanceList;

    const STRIDE: usize = 32;
    const CAPACITY: usize = 47_500;
    /// The second list: the batches the visibility jobs add.
    const BATCH: usize = 16;
    const BATCHES: usize = 5_500;

    #[derive(Clone, Copy)]
    struct Layout {
        add: usize,
        batch: usize,
        first: usize,
        end_at: usize,
        /// Where the count of batches lies, and how many there can be.
        batches_used: usize,
        batches: usize,
        settings_next_at: usize,
    }

    impl Layout {
        fn checked(base: usize, size: usize, list: InstanceList) -> Option<Self> {
            let inside = |rva: usize, len: usize| {
                let at = base.checked_add(rva)?;
                (rva.checked_add(len)? <= size).then_some(at)
            };
            let add = inside(list.add.rva, list.add.entry.len())?;
            let batch = inside(list.batch.rva, list.batch.entry.len())?;
            let first = inside(list.first, 0)?;
            let end_at = inside(list.end_at, size_of::<usize>())?;
            let batches = inside(list.batches, 0)?;
            let batches_used = inside(list.batches_used, size_of::<u32>())?;
            if base == 0
                || !first.is_multiple_of(align_of::<usize>())
                || !end_at.is_multiple_of(align_of::<AtomicUsize>())
                || !batches_used.is_multiple_of(align_of::<AtomicU32>())
                || end_at.checked_sub(first)? != CAPACITY * STRIDE
                || batches_used.checked_sub(batches)? != BATCHES * BATCH
            {
                return None;
            }
            let settings_next_at = list.settings_next_at;
            Some(Self { add, batch, first, end_at, batches_used, batches: BATCHES, settings_next_at })
        }

        fn records(self) -> usize {
            (self.end_at - self.first) / STRIDE
        }

        /// Records taken, by the list's next pointer.
        fn records_used(self) -> Option<usize> {
            // SAFETY: checked bounds and alignment.
            let next = unsafe { AtomicUsize::from_ptr(self.end_at as *mut usize) }.load(Ordering::SeqCst);
            let bytes = next.checked_sub(self.first)?;
            (bytes.is_multiple_of(STRIDE) && next <= self.end_at).then_some(bytes / STRIDE)
        }

        fn batches_taken(self) -> usize {
            // SAFETY: checked bounds and alignment.
            unsafe { AtomicU32::from_ptr(self.batches_used as *mut u32) }.load(Ordering::SeqCst) as usize
        }
    }

    #[derive(Debug, PartialEq, Eq)]
    enum Refusal {
        Capacity,
        Cursor,
    }

    /// Places of a list that a call running now may take: counted before the
    /// list is read and until the call is over, so no two calls are promised
    /// the same, and none has to be held back.
    struct Claim<'a> {
        taken: &'a AtomicUsize,
        places: usize,
    }

    impl<'a> Claim<'a> {
        /// Up to `wanted` of `most` places, of which `used` says how many are.
        fn take(taken: &'a AtomicUsize, most: usize, wanted: usize, used: impl Fn() -> usize) -> Option<Self> {
            let mut places = wanted;
            while places != 0 {
                let others = taken.fetch_add(places, Ordering::SeqCst);
                let claim = Self { taken, places };
                let room = most.saturating_sub(others.saturating_add(used()));
                if room >= places {
                    return Some(claim);
                }
                drop(claim);
                places = room;
            }
            None
        }
    }

    impl Drop for Claim<'_> {
        fn drop(&mut self) {
            self.taken.fetch_sub(self.places, Ordering::SeqCst);
        }
    }

    fn forward(
        layout: Layout,
        records: &AtomicUsize,
        original: impl FnOnce(usize) -> usize,
        instance: usize,
    ) -> Result<usize, Refusal> {
        let used = || layout.records_used();
        if used().is_none() {
            return Err(Refusal::Cursor);
        }
        let _claim = Claim::take(records, layout.records(), 1, || used().unwrap_or(layout.records()))
            .ok_or(Refusal::Capacity)?;
        Ok(original(instance))
    }

    /// One job's batch: cut to the room there is, and to nothing where there
    /// is no place among the batches. Answers how many records were left out.
    ///
    /// # Safety
    /// `job` and `batch` are the title's, as [`InstanceList::batch`] says.
    unsafe fn forward_batch(
        layout: Layout,
        records: &AtomicUsize,
        batches: &AtomicUsize,
        job: *const usize,
        batch: *mut u8,
        original: impl FnOnce() -> usize,
    ) -> (u32, usize) {
        // SAFETY: by contract.
        let (list, count) = unsafe {
            let count = batch.add(4).cast::<u32>();
            (*((*job + layout.settings_next_at) as *const usize), count)
        };
        // SAFETY: as above.
        let found = unsafe { count.read() };
        if list != layout.end_at || found == 0 {
            return (0, original());
        }
        let place = Claim::take(batches, layout.batches, 1, || layout.batches_taken());
        let room = place.as_ref().and_then(|_| {
            let used = || layout.records_used().unwrap_or(layout.records());
            Claim::take(records, layout.records(), found as usize, used)
        });
        let kept = room.as_ref().map_or(0, |claim| claim.places as u32);
        if kept < found {
            // SAFETY: the job's own count, which the title's function reads next.
            unsafe { count.write(kept) };
        }
        (found - kept, original())
    }

    static ORIGINAL: AtomicUsize = AtomicUsize::new(0);
    static ORIGINAL_BATCH: AtomicUsize = AtomicUsize::new(0);
    static LAYOUT: OnceLock<Layout> = OnceLock::new();
    static RECORDS_TAKEN: AtomicUsize = AtomicUsize::new(0);
    static BATCHES_TAKEN: AtomicUsize = AtomicUsize::new(0);
    static CAPACITY_DROPS: AtomicU64 = AtomicU64::new(0);
    static CURSOR_DROPS: AtomicU64 = AtomicU64::new(0);

    fn log_due(next: &AtomicU64, now_ms: u64) -> bool {
        next.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |deadline| {
            (now_ms >= deadline).then(|| now_ms.saturating_add(1000))
        })
        .is_ok()
    }

    fn refused(reason: Refusal, records: u64) {
        let count = match reason {
            Refusal::Capacity => &CAPACITY_DROPS,
            Refusal::Cursor => &CURSOR_DROPS,
        };
        count.fetch_add(records, Ordering::Relaxed);
        static START: OnceLock<Instant> = OnceLock::new();
        static NEXT: AtomicU64 = AtomicU64::new(0);
        if log_due(&NEXT, START.get_or_init(Instant::now).elapsed().as_millis() as u64) {
            tracing::warn!(
                ?reason,
                capacity = CAPACITY_DROPS.load(Ordering::Relaxed),
                invalid_cursor = CURSOR_DROPS.load(Ordering::Relaxed),
                "instance list: skipped an append"
            );
        }
    }

    extern "system" fn add(instance: usize) -> usize {
        let trampoline = ORIGINAL.load(Ordering::Acquire);
        if trampoline == 0 {
            return 0;
        }
        let Some(&layout) = LAYOUT.get() else { return 0 };
        // SAFETY: the loader published the displaced entry with this ABI.
        let original: extern "system" fn(usize) -> usize = unsafe { std::mem::transmute(trampoline) };
        forward(layout, &RECORDS_TAKEN, |arg| original(arg), instance).unwrap_or_else(|why| {
            refused(why, 1);
            0
        })
    }

    extern "system" fn add_batch(job: *const usize, batch: *mut u8) -> usize {
        let trampoline = ORIGINAL_BATCH.load(Ordering::Acquire);
        let (true, Some(&layout)) = (trampoline != 0, LAYOUT.get()) else { return 0 };
        // SAFETY: the loader published the displaced entry with this ABI.
        let original: extern "system" fn(*const usize, *mut u8) -> usize = unsafe { std::mem::transmute(trampoline) };
        // SAFETY: the title's own arguments.
        let (left, answer) = unsafe {
            forward_batch(layout, &RECORDS_TAKEN, &BATCHES_TAKEN, job, batch, || original(job, batch))
        };
        if left != 0 {
            refused(Refusal::Capacity, u64::from(left));
        }
        answer
    }

    pub(super) fn install(base: usize, size: usize) {
        let Some(list) = hayt_game::hooks::hooks().instance_list else {
            tracing::warn!("instance list: no guard for this build");
            return;
        };
        let Some(layout) = Layout::checked(base, size, list) else {
            tracing::warn!("instance list: invalid image layout");
            return;
        };
        let places = [
            (layout.add, list.add, add as *const () as usize, &ORIGINAL),
            (layout.batch, list.batch, add_batch as *const () as usize, &ORIGINAL_BATCH),
        ];
        // Both or neither: they count the same room.
        for (at, function, ..) in &places {
            // SAFETY: checked bounds inside the mapped image.
            let bytes = unsafe { std::slice::from_raw_parts(*at as *const u8, function.entry.len()) };
            if bytes != function.entry {
                tracing::warn!("instance list: unexpected entry");
                return;
            }
        }
        if LAYOUT.set(layout).is_err() {
            tracing::warn!("instance list: already installed");
            return;
        }
        for (at, function, hook, original) in places {
            // SAFETY: before title threads start; loader compares bytes again.
            if let Err(e) =
                unsafe { hayt_loader::detour(at, function.entry, function.rip_relative, hook, original) }
            {
                tracing::warn!("instance list: detour failed: {e}");
                return;
            }
        }
        println!("instance guard on (47,500-entry array and its 5,500 batches)");
        tracing::info!("instance list: bounded append guards installed");
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// A list of `records` places with `used` of them taken, and `batches`
        /// batch places with `noted` of them taken.
        struct Made {
            // The records are never written: only where the next one goes.
            memory: Box<[usize; 2]>,
            noted: Box<AtomicU32>,
            layout: Layout,
        }

        fn made(records: usize, used: usize, batches: usize, noted: u32) -> Made {
            let memory = Box::new([0usize; 2]);
            let noted = Box::new(AtomicU32::new(noted));
            let end_at = (&raw const memory[1]) as usize;
            let first = end_at - records * STRIDE;
            let layout = Layout {
                add: 0,
                batch: 0,
                first,
                end_at,
                batches_used: noted.as_ptr() as usize,
                batches,
                settings_next_at: 8,
            };
            let made = Made { memory, noted, layout };
            made.next().store(first + used * STRIDE, Ordering::SeqCst);
            made
        }

        impl Made {
            fn next(&self) -> &AtomicUsize {
                // SAFETY: the word this made for it.
                unsafe { AtomicUsize::from_ptr(self.layout.end_at as *mut usize) }
            }

            fn used(&self) -> usize {
                let _kept = &self.memory;
                (self.next().load(Ordering::SeqCst) - self.layout.first) / STRIDE
            }

            /// The title's batch function: takes the room and a place for the
            /// batch, with no test of either.
            fn titles(&self, batch: &[u32; 2]) -> usize {
                if batch[1] != 0 {
                    self.next().fetch_add(batch[1] as usize * STRIDE, Ordering::SeqCst);
                    self.noted.fetch_add(1, Ordering::SeqCst);
                }
                0
            }

            /// One batch of `found` records through the guard, for the list of
            /// `other` if not this one. Answers how many were left out.
            fn add(&self, found: u32, other: usize) -> u32 {
                let settings = [0usize, if other == 0 { self.layout.end_at } else { other }];
                let job = settings.as_ptr() as usize;
                let mut batch = [0u32, found];
                let (records, batches) = (AtomicUsize::new(0), AtomicUsize::new(0));
                let words = batch.as_mut_ptr();
                // SAFETY: a job and a batch of the shape named.
                let (left, _) = unsafe {
                    forward_batch(self.layout, &records, &batches, &job, words.cast(), || self.titles(&*words.cast()))
                };
                assert_eq!((records.load(Ordering::SeqCst), batches.load(Ordering::SeqCst)), (0, 0));
                left
            }
        }

        #[test]
        fn the_layout_is_the_two_lists_of_their_sizes() {
            let list = hayt_game::hooks::hooks().instance_list.unwrap();
            let layout = Layout::checked(0x1_4000_0000, 0x1000_0000, list).unwrap();
            assert_eq!((layout.records(), layout.batches), (47_500, 5_500));
            assert!(Layout::checked(0x1_4000_0000, list.end_at, list).is_none());
            assert!(Layout::checked(0, 0x1000_0000, list).is_none());
            let moved = InstanceList { batches_used: list.batches_used + 16, ..list };
            assert!(Layout::checked(0x1_4000_0000, 0x1000_0000, moved).is_none());
        }

        #[test]
        fn a_batch_is_cut_to_the_room_left() {
            let list = made(400, 100, 3, 0);
            assert_eq!((list.add(300, 0), list.used()), (0, 400));
            let list = made(400, 390, 3, 0);
            assert_eq!((list.add(320, 0), list.used(), list.noted.load(Ordering::SeqCst)), (310, 400, 1));
            assert_eq!((list.add(320, 0), list.used(), list.noted.load(Ordering::SeqCst)), (320, 400, 1));
            // No place among the batches: none of it.
            let list = made(400, 0, 3, 3);
            assert_eq!((list.add(20, 0), list.used(), list.noted.load(Ordering::SeqCst)), (20, 0, 3));
            // Another list's job is left as it is, and so is an empty batch.
            assert_eq!((list.add(500, 0x1234), list.used()), (0, 500));
            assert_eq!(list.add(0, 0), 0);
        }

        #[test]
        fn one_record_takes_the_last_place_and_no_more() {
            let list = made(4, 3, 1, 0);
            let records = AtomicUsize::new(0);
            let take = |next: &AtomicUsize| {
                next.fetch_add(STRIDE, Ordering::SeqCst);
                7
            };
            assert_eq!(forward(list.layout, &records, |_| take(list.next()), 0), Ok(7));
            assert_eq!(forward(list.layout, &records, |_| take(list.next()), 0), Err(Refusal::Capacity));
            assert_eq!((list.used(), records.load(Ordering::SeqCst)), (4, 0));
            list.next().store(list.layout.first + 1, Ordering::SeqCst);
            assert_eq!(forward(list.layout, &records, |_| 7, 0), Err(Refusal::Cursor));
        }

        #[test]
        fn calls_at_once_are_not_promised_the_same_places() {
            let (taken, used) = (AtomicUsize::new(0), AtomicUsize::new(0));
            std::thread::scope(|s| {
                for _ in 0..4 {
                    s.spawn(|| {
                        while let Some(claim) = Claim::take(&taken, 10_000, 7, || used.load(Ordering::SeqCst)) {
                            assert!(used.fetch_add(claim.places, Ordering::SeqCst) + claim.places <= 10_000);
                        }
                    });
                }
            });
            assert!(used.load(Ordering::SeqCst) <= 10_000 && used.load(Ordering::SeqCst) > 10_000 - 7 * 4);
        }
    }
}

#[test]
fn balanced_render_dimensions() {
    for (output, expected) in [(1920, 1120), (1080, 624), (1280, 736), (720, 416), (1664, 960), (936, 544)] {
        assert_eq!(scaled_side(output, 58), expected);
    }
}

#[test]
fn render_percent_is_bounded_and_grid_aligned() {
    assert_eq!(render_percent("balanced"), Some(58));
    assert_eq!(render_percent("performance"), Some(50));
    assert_eq!(render_percent("40%"), Some(40));
    assert_eq!(render_percent("44%"), Some(44));
    for invalid in ["quality", "39%", "67%", "65", "0.65", ""] {
        assert_eq!(render_percent(invalid), None);
    }
    for (mode, expected) in [("50%", (960, 544)), ("52%", (992, 560)), ("54%", (1040, 576)), ("58%", (1120, 624)), ("62%", (1184, 672)), ("65%", (1248, 704)), ("66%", (1264, 720))] {
        let p = render_percent(mode).unwrap();
        assert_eq!((scaled_side(1920, p), scaled_side(1080, p)), expected);
    }
}

#[test]
fn first_person_stub_preserves_regs_and_embeds_targets() {
    let selecting = 0x1122_3344_5566_7788usize;
    let original = 0x8877_6655_4433_2211usize;
    let stub = encode_first_person_stub(selecting, original);
    // Prologue: push rax; pushfq; push rax..r11; sub rsp, 0x80
    assert_eq!(&stub[..20], &[
        0x50, 0x9C, 0x50, 0x51, 0x52, 0x41, 0x50, 0x41, 0x51, 0x41, 0x52, 0x41, 0x53,
        0x48, 0x81, 0xEC, 0x80, 0x00, 0x00, 0x00,
    ]);
    // Embedded selecting target before `call rax` (0xFF 0xD0)
    assert!(stub.windows(10).any(|w| w[..8] == (selecting as u64).to_le_bytes() && w[8..] == [0xFF, 0xD0]));
    // Embedded original_slot target before `mov rax, [rax]; mov [rsp+0x40], rax`
    assert!(stub.windows(16).any(|w| {
        w[..8] == (original as u64).to_le_bytes()
            && w[8..] == [0x48, 0x8B, 0x00, 0x48, 0x89, 0x44, 0x24, 0x40]
    }));
    // Epilogue: pop r11..r8, rdx, rcx, rax, popfq, ret
    assert!(stub.ends_with(&[0x41, 0x5B, 0x41, 0x5A, 0x41, 0x59, 0x41, 0x58, 0x5A, 0x59, 0x58, 0x9D, 0xC3]));
}
