//! What the title lays out for 16:9, kept at that shape on an output wider than that, once the
//! resolution patches have given the UI the output's own shape. Adapted from earlier GPL-3.0-or-later
//! projects (see NOTICE). Four parts, each left out on its own if the title's code at its places differs:
//!
//! * the black bars a cutscene gets at its sides go (past 2:1; the ones at the top and bottom stay);
//! * the contents of the HUD and the menus stand in the 16:9 middle, backgrounds stay as wide as the screen;
//! * a whole page or picture made to cover the screen keeps its 16:9 size, in the middle;
//! * a title card laid over the picture keeps its 16:9 width.
//!
//! Full-screen films are fitted where they are drawn (hayt-gpu). Not covered: the end credits' pictures, the art
//! behind menus and alerts, the band behind the pause menu's tabs, the pages that ask before something is done,
//! scopes and camera frames, the mini-games. Nothing is
//! patched at 16:9, near it or narrower, and the output's size is fixed for the run, so there is no resize
//! to follow. The first two parts are x86-64 code of ours in memory near the image; the other two call the
//! functions below from there, the way the title calls its own.
#![cfg_attr(not(windows), allow(dead_code))] // only the Windows build patches
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering::Relaxed};

use crate::patches::{Asm, Patch, rel};

/// Bytes of memory near the image the stubs take.
pub(crate) const MEM: usize = 0x1000;
/// Where each stands in it.
const BARS_STUB: usize = 0;
const ZONE_STUB: usize = 0x20;
const WIDEST: usize = 0x70;
const CARD_JUMP: usize = 0x80;
const BOX_JUMP: usize = 0x90;
const IMAGE_JUMP: usize = 0xa0;

/// What the title makes its pages for.
const PAGE_ASPECT: f32 = 16.0 / 9.0;

/// Where the title has worked out the bars' two sizes (`vmulps xmm1, xmm1, xmm3; vandps xmm0, xmm0, xmm1`):
/// xmm0 then begins with the height of those at the top and bottom and the width of those at the sides.
const BARS: usize = 0x0191_493a;
const BARS_CODE: [u8; 8] = [0xc5, 0xf0, 0x59, 0xcb, 0xc5, 0xf8, 0x54, 0xc1];

/// Where the one function that arranges the contents of a safe zone takes `1 - X` of the player's Safe
/// Zone (`vsubss xmm1, xmm0, [rdi+0x1f0]`; xmm0 = 1, xmm8 and xmm9 the stage's size, rax, xmm2 and the
/// flags dead).
const ZONE: usize = 0x005c_6269;
const ZONE_CODE: [u8; 8] = [0xc5, 0xfa, 0x5c, 0x8f, 0xf0, 0x01, 0x00, 0x00];
/// joaat("safeframe_hud"), the style of the safe zones that hold marks of points in the world (compass,
/// prompts). Those stay over what they mark: the whole width.
const WORLD_STYLE: u32 = 0xa1a0_8c01;

/// The call that makes a frame's layer from a running screen effect's, and what it calls.
const CARD_SITE: usize = 0x0020_adcb;
const CARD_MAKE: usize = 0x0020_afa0;

/// How much a viewbox scales, `(parameters, scale out, room, contents)`, and its callers.
const BOX_SCALE: usize = 0x007b_d520;
const BOX_SITES: [usize; 3] = [0x007b_d497, 0x012a_5051, 0x01fb_d4e7];
/// An image's size in its room, `(element, size out, room)`, and its callers.
const IMAGE_SIZE: usize = 0x00b4_5c50;
const IMAGE_SITES: [usize; 3] = [0x007b_ecaa, 0x00b4_59e5, 0x00b4_5bfd];
/// How the element's parameters say it fills its room, and the answer for "covers it".
const STRETCH_MODE: usize = 0x00b4_5d00;
const COVERS: u32 = 3;
/// The place in an image's class of its own-size function, and the plain image's function there.
const OWN_SIZE_SLOT: usize = 38;
const OWN_SIZE: usize = 0x015b_e700;
/// Whether a picture comes from the texture store, or from a dictionary.
const FROM_STORE: usize = 0x013b_8930;
const FROM_DICTIONARY: usize = 0x015b_e8b0;
const PARAMETERS: usize = 0xe8;
const OWNER: usize = 0x88;
const STORE_NAME: usize = 0x198;

static BASE: AtomicUsize = AtomicUsize::new(0);
/// The output's width over its height, and the UI stage's width and height (f32 bits).
static ASPECT: AtomicU32 = AtomicU32::new(0);
static STAGE: [AtomicU32; 2] = [const { AtomicU32::new(0) }; 2];

/// Whether an output is wider than 16:9 by enough to matter (past 1.8, so 1366x768 is 16:9).
pub(crate) fn wider((w, h): (u32, u32)) -> bool {
    u64::from(w) * 5 > u64::from(h) * 9
}

/// `call` to `to` in place of whole instructions of `len` bytes.
fn call(site: usize, to: usize, len: usize) -> Vec<u8> {
    let mut c = vec![0xe8];
    c.extend(rel(to, site + 5));
    c.resize(len, 0x90);
    c
}

/// The bars' instructions as the title has them, then the sizes at the sides zeroed.
fn bars_stub() -> Vec<u8> {
    // vinsertps xmm0, xmm0, xmm0, 0x0e (the first stays, the others are 0) ; ret
    [&BARS_CODE[..], &[0xc4, 0xe3, 0x79, 0x21, 0xc0, 0x0e, 0xc3]].concat()
}

/// In the place of [`ZONE_CODE`]: `xmm1 = 1 - X * min(1, 16/9 * height / width)`, so X is a share of the
/// 16:9 middle of whatever surface is laid out (one of 16:9 is left as it was), and `1 - X` as it was for
/// the zones of the world's marks. `at` is where the stub goes, `widest` where the f32 16/9 is.
fn zone_stub(at: usize, widest: usize) -> Vec<u8> {
    let mut a = Asm::new(at);
    a.b("c5f828d0") // vmovaps xmm2, xmm0
        .b("81bf2c010000").d(WORLD_STYLE).j("0f84", "take") // cmp dword [rdi+0x12c], style ; je
        .b("c5b25915").to(widest) // vmulss xmm2, xmm9, [widest]
        .b("c4c16a5ed0") // vdivss xmm2, xmm2, xmm8
        .b("c5ea5dd0") // vminss xmm2, xmm2, xmm0
        .l("take")
        .b("c5ea5997f0010000") // vmulss xmm2, xmm2, [rdi+0x1f0]
        .b("c5fa5cca") // vsubss xmm1, xmm0, xmm2
        .b("c3");
    a.finish()
}

/// `jmp [rip+0]` and the address: from title code to a function of ours anywhere.
fn jump(to: usize) -> Vec<u8> {
    [&[0xff, 0x25, 0, 0, 0, 0][..], &(to as u64).to_le_bytes()].concat()
}

/// The parts for an output of `output`, `at` being the RVA of [`MEM`] zeroed executable bytes near the
/// image mapped at `base`, and `stage` the size the UI is laid out at. Nothing unless [`wider`].
pub(crate) fn patches(
    base: usize,
    at: usize,
    output: (u32, u32),
    stage: (u32, u32),
    read: &dyn Fn(usize, usize) -> Option<Vec<u8>>,
) -> Vec<Patch> {
    if !wider(output) {
        return Vec::new();
    }
    BASE.store(base, Relaxed);
    ASPECT.store((output.0 as f32 / output.1 as f32).to_bits(), Relaxed);
    STAGE[0].store((stage.0 as f32).to_bits(), Relaxed);
    STAGE[1].store((stage.1 as f32).to_bits(), Relaxed);

    let mut code = vec![0xcc; IMAGE_JUMP + 14];
    let mut put = |off: usize, bytes: Vec<u8>| code[off..off + bytes.len()].copy_from_slice(&bytes);
    put(BARS_STUB, bars_stub());
    put(ZONE_STUB, zone_stub(at + ZONE_STUB, at + WIDEST));
    put(WIDEST, PAGE_ASPECT.to_le_bytes().to_vec());
    put(CARD_JUMP, jump(card_layer as *const () as usize));
    put(BOX_JUMP, jump(box_scale as *const () as usize));
    put(IMAGE_JUMP, jump(image_size as *const () as usize));

    // Each part's places: what the title has there, and what goes there.
    let calls = |sites: &[usize], target: usize, off: usize| -> Vec<Patch> {
        sites.iter().map(|&s| (s, call(s, target, 5), call(s, at + off, 5))).collect()
    };
    let parts: [(&str, Vec<Patch>); 4] = [
        ("cutscenes' side bars", vec![(BARS, BARS_CODE.to_vec(), call(BARS, at + BARS_STUB, 8))]),
        ("HUD and menu contents", vec![(ZONE, ZONE_CODE.to_vec(), call(ZONE, at + ZONE_STUB, 8))]),
        ("title cards", calls(&[CARD_SITE], CARD_MAKE, CARD_JUMP)),
        ("whole pages", [calls(&BOX_SITES, BOX_SCALE, BOX_JUMP), calls(&IMAGE_SITES, IMAGE_SIZE, IMAGE_JUMP)].concat()),
    ];
    let mut out = Vec::new();
    for (name, sites) in parts {
        if sites.iter().all(|(s, old, _)| read(*s, old.len()).as_ref() == Some(old)) {
            out.extend(sites);
        } else {
            eprintln!("uw: title code differs: {name} left as the title has them on a wide screen");
        }
    }
    if !out.is_empty() {
        out.insert(0, (at, vec![0; code.len()], code));
    }
    out
}

fn aspect() -> f32 {
    f32::from_bits(ASPECT.load(Relaxed))
}

fn stage() -> [f32; 2] {
    [&STAGE[0], &STAGE[1]].map(|side| f32::from_bits(side.load(Relaxed)))
}

/// Whether something of this size is as large as `stage`.
fn is_stage([width, height]: [f32; 2], stage: [f32; 2]) -> bool {
    (width - stage[0]).abs() < 8.0 && (height - stage[1]).abs() < 8.0
}

/// The size of a covering picture whose room is the whole stage: the stage's 16:9 middle.
fn page_size(room: [f32; 2], stage: [f32; 2]) -> Option<[f32; 2]> {
    is_stage(room, stage).then_some([room[1] * PAGE_ASPECT, room[1]])
}

/// The scale of contents that cover the whole stage (`scale` is what brings their width to the room's): the one
/// that covers its 16:9 middle, as they have it at 16:9. Contents the title does not scale to the room, or
/// shows whole, keep theirs.
fn page_scale(scale: [f32; 2], room: [f32; 2], [width, height]: [f32; 2], stage: [f32; 2]) -> Option<[f32; 2]> {
    if !is_stage(room, stage) || !(width > 0.0 && height > 0.0) || width / height > 1.9 {
        return None;
    }
    let across = room[0] / width;
    let middle = (room[1] * PAGE_ASPECT / width).max(room[1] / height);
    ((scale[0] - across).abs() <= across * 0.001 && scale[0] > middle * 1.001).then_some([middle; 2])
}

/// The share of its width a title card keeps: a layer in the middle of the screen and clear of its top and
/// bottom (the screen is -1 to 1 each way, a size of 1 all of it), which does not point between two places.
/// Tints and rims reach an edge and stay.
fn card_share(screen: f32, place: [f32; 2], size: [f32; 2], points: bool) -> Option<f32> {
    let share = PAGE_ASPECT / screen;
    let card = !points && place[0].abs() < 0.01 && place[1].abs() + size[1].abs() < 0.99;
    (card && (0.05..0.99).contains(&share)).then_some(share)
}

/// The title's function at `rva`.
///
/// # Safety
/// [`patches`] was applied, and `F` is the function pointer type of what is there.
unsafe fn title<F: Copy>(rva: usize) -> F {
    const { assert!(size_of::<F>() == size_of::<usize>()) };
    // SAFETY: as this function's contract.
    unsafe { std::mem::transmute_copy(&(BASE.load(Relaxed) + rva)) }
}

/// In place of the call that makes a frame's layer from a running effect's.
///
/// # Safety
/// Only the title's call at [`CARD_SITE`] comes here, with its own arguments.
unsafe extern "system" fn card_layer(running: usize, layer: usize, films: usize) -> usize {
    // SAFETY: the title's arguments; the layer is the caller's, filled by its function. The offsets are
    // that function's: whether the effect points between two places (+0x57, from +0x60 to +0x70), and in
    // the layer its place, size (+0x10), picture (+0x90) and film (+0x9c).
    unsafe {
        let make: unsafe extern "system" fn(usize, usize, usize) -> usize = title(CARD_MAKE);
        let result = make(running, layer, films);
        let picture = ((layer + 0x90) as *const usize).read_unaligned();
        let film = ((layer + 0x9c) as *const u32).read_unaligned();
        if picture == 0 && film == 0 {
            return result;
        }
        let points = ((running + 0x57) as *const u8).read() == 1
            && ((running + 0x60) as *const [f32; 2]).read_unaligned() != ((running + 0x70) as *const [f32; 2]).read_unaligned();
        let size = (layer + 0x10) as *mut [f32; 2];
        let [width, height] = size.read_unaligned();
        let place = (layer as *const [f32; 2]).read_unaligned();
        if let Some(share) = card_share(aspect(), place, [width, height], points) {
            size.write_unaligned([width * share, height]);
        }
        result
    }
}

/// In place of the calls of the viewbox's scale.
///
/// # Safety
/// Only the title's calls at [`BOX_SITES`] come here, with their own arguments.
unsafe extern "system" fn box_scale(parameters: usize, out: *mut [f32; 2], room: *const [f32; 2], contents: *const [f32; 2]) -> usize {
    // SAFETY: the title's arguments, passed on to its function.
    unsafe {
        let original: unsafe extern "system" fn(usize, *mut [f32; 2], *const [f32; 2], *const [f32; 2]) -> usize = title(BOX_SCALE);
        let (given, holds) = (room.read_unaligned(), contents.read_unaligned());
        let answer = original(parameters, out, room, contents);
        if let Some(scale) = page_scale(out.read_unaligned(), given, holds, stage()) {
            out.write_unaligned(scale);
        }
        answer
    }
}

/// In place of the calls of an image's size.
///
/// # Safety
/// Only the title's calls at [`IMAGE_SITES`] come here, with their own arguments.
unsafe extern "system" fn image_size(element: usize, out: *mut [f32; 2], room: *const [f32; 2]) -> usize {
    // SAFETY: the title's arguments; the functions called are its own and read the element they are given.
    unsafe {
        let original: unsafe extern "system" fn(usize, *mut [f32; 2], *const [f32; 2]) -> usize = title(IMAGE_SIZE);
        let given = room.read_unaligned();
        let answer = original(element, out, room);
        let Some(size) = page_size(given, stage()) else { return answer };
        let word = |at: usize| (at as *const usize).read_unaligned();
        if word(word(element) + OWN_SIZE_SLOT * 8) != BASE.load(Relaxed) + OWN_SIZE {
            return answer;
        }
        let mode: unsafe extern "system" fn(usize) -> u32 = title(STRETCH_MODE);
        if mode(word(element + PARAMETERS)) != COVERS {
            return answer;
        }
        let store: unsafe extern "system" fn(usize, usize) -> u8 = title(FROM_STORE);
        let dictionary: unsafe extern "system" fn(usize) -> u8 = title(FROM_DICTIONARY);
        if store(word(element + OWNER), word(element + STORE_NAME)) != 0 || dictionary(element) != 0 {
            out.write_unaligned(size);
        }
        answer
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const AT: usize = 0xB10_0000;

    /// An image that has at every place what the patches expect.
    fn stock(rva: usize, n: usize) -> Option<Vec<u8>> {
        if rva == BARS {
            return Some(BARS_CODE.to_vec());
        }
        if rva == ZONE {
            return Some(ZONE_CODE.to_vec());
        }
        let calls = BOX_SITES.iter().map(|&s| (s, BOX_SCALE))
            .chain(IMAGE_SITES.iter().map(|&s| (s, IMAGE_SIZE)))
            .chain([(CARD_SITE, CARD_MAKE)]);
        calls.into_iter().find(|c| c.0 == rva && n == 5).map(|(s, to)| call(s, to, 5))
    }

    fn lands(site: usize, new: &[u8]) -> usize {
        (site + 5).wrapping_add_signed(i32::from_le_bytes(new[1..5].try_into().unwrap()) as isize)
    }

    #[test]
    fn only_an_output_wider_than_16_9_is_patched() {
        for res in [(2560, 1080), (3440, 1440), (3840, 1600), (5120, 1440), (7680, 2160), (4096, 2160)] {
            assert!(wider(res), "{res:?}");
            assert_eq!(patches(0, AT, res, res, &stock).len(), 1 + 9, "{res:?}");
        }
        for res in [(1920, 1080), (3840, 2160), (1366, 768), (1920, 1200), (3024, 1890), (1440, 1080)] {
            assert!(patches(0, AT, res, res, &stock).is_empty(), "{res:?}");
        }
    }

    #[test]
    fn every_place_calls_its_own_stub_and_the_bytes_are_compared() {
        let p = patches(0, AT, (3440, 1440), (5160, 2160), &stock);
        assert_eq!(p[0].0, AT);
        for (site, old, new) in &p[1..] {
            assert_eq!(old.len(), new.len());
            assert_eq!(stock(*site, old.len()).as_ref(), Some(old));
            let to = match *site {
                BARS => BARS_STUB,
                ZONE => ZONE_STUB,
                CARD_SITE => CARD_JUMP,
                s if BOX_SITES.contains(&s) => BOX_JUMP,
                _ => IMAGE_JUMP,
            };
            assert_eq!((new[0], lands(*site, new)), (0xe8, AT + to), "{site:#x}");
        }
        assert_eq!(&p[0].2[CARD_JUMP..CARD_JUMP + 2], &[0xff, 0x25]);
    }

    #[test]
    fn a_differing_place_leaves_out_its_part_alone() {
        let other = |rva: usize, n: usize| if rva == BOX_SITES[1] { Some(vec![0x90; n]) } else { stock(rva, n) };
        let p = patches(0, AT, (3440, 1440), (3440, 1440), &other);
        let has = |s: usize| p.iter().any(|x| x.0 == s);
        assert!(has(BARS) && has(ZONE) && has(CARD_SITE));
        assert!(!BOX_SITES.iter().chain(&IMAGE_SITES).any(|&s| has(s)), "a part goes in whole or not at all");
        assert!(patches(0, AT, (3440, 1440), (3440, 1440), &|_, n| Some(vec![0; n])).is_empty());
    }

    #[test]
    fn the_world_style_is_the_hash_of_its_name() {
        let joaat = "safeframe_hud".bytes().fold(0u32, |mut h, b| {
            h = h.wrapping_add(u32::from(b));
            h = h.wrapping_add(h << 10);
            h ^ (h >> 6)
        });
        let h = joaat.wrapping_add(joaat << 3);
        let h = (h ^ (h >> 11)).wrapping_add((h ^ (h >> 11)) << 15);
        assert_eq!(h, WORLD_STYLE);
    }

    #[test]
    fn pages_and_cards_keep_their_16_9_size() {
        for stage in [[5160.0f32, 2160.0], [7680.0, 2160.0]] {
            assert_eq!(page_size(stage, stage), Some([3840.0, 2160.0]));
            assert_eq!(page_size([840.0, 2160.0], stage), None);
            // A 16:9 page scaled to cover the stage is scaled to fit it.
            let cover = stage[0] / 3840.0;
            assert_eq!(page_scale([cover; 2], stage, [3840.0, 2160.0], stage), Some([1.0; 2]));
            assert_eq!(page_scale([1.0; 2], stage, [3840.0, 2160.0], stage), None, "already fits");
            assert_eq!(page_scale([cover; 2], stage, stage, stage), None, "made for the wide stage");
            // Taller contents are cut above and below at 16:9 too, and are as wide there.
            let tall = [3840.0, 2400.0];
            assert_eq!(page_scale([cover; 2], stage, tall, stage), Some([1.0; 2]));
            assert_eq!(page_scale([0.9; 2], stage, tall, stage), None, "shown whole");
            assert_eq!(page_scale([1.0; 2], stage, [4096.0, 2304.0], stage), None, "not scaled to the room");
        }
        let at = |screen, size, points| card_share(screen, [0.0, 0.1], size, points);
        assert_eq!(at(32.0 / 9.0, [0.5, 0.25], false), Some(0.5));
        assert!((at(3440.0 / 1440.0, [1.0, 0.25], false).unwrap() - 0.744).abs() < 1e-3);
        assert_eq!(at(32.0 / 9.0, [1.0, 1.0], false), None, "a tint over the whole screen");
        assert_eq!(at(32.0 / 9.0, [0.1, 0.1], true), None, "a mark that points");
        assert_eq!(at(16.0 / 9.0, [0.5, 0.25], false), None);
    }

    /// The two stubs run as the title would run them.
    #[cfg(all(target_arch = "x86_64", unix))]
    mod run {
        use super::super::*;

        unsafe extern "C" {
            fn mmap(at: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
        }

        fn lasting(code: &[u8]) -> usize {
            #[cfg(target_os = "macos")]
            const ANON: i32 = 0x1002;
            #[cfg(not(target_os = "macos"))]
            const ANON: i32 = 0x22;
            // SAFETY: new private memory, readable, writable and executable.
            unsafe {
                let at = mmap(std::ptr::null_mut(), MEM, 7, ANON, -1, 0);
                assert!(at as isize > 0);
                at.copy_from_nonoverlapping(code.as_ptr(), code.len());
                at as usize
            }
        }

        #[test]
        fn the_bars_at_the_sides_are_none_and_the_others_stay() {
            if !std::arch::is_x86_feature_detected!("avx") {
                return;
            }
            let at = lasting(&bars_stub());
            let (mask, sizes, half) = ([u32::MAX; 4], [0.111f32, 0.4375, 3.0, 4.0], [0.5f32; 4]);
            let mut left = [9.0f32; 4];
            // SAFETY: the stub changes xmm0 and xmm1 alone.
            unsafe {
                std::arch::asm!("movups xmm0, [{mask}]", "movups xmm1, [{sizes}]", "movups xmm3, [{half}]",
                    "call {at}", "movups [{left}], xmm0",
                    mask = in(reg) mask.as_ptr(), sizes = in(reg) sizes.as_ptr(), half = in(reg) half.as_ptr(),
                    left = in(reg) left.as_mut_ptr(), at = in(reg) at,
                    out("xmm0") _, out("xmm1") _, out("xmm3") _);
            }
            assert_eq!(left, [0.0555, 0.0, 0.0, 0.0]);
        }

        #[test]
        fn a_safe_zone_is_a_share_of_the_16_9_middle() {
            if !std::arch::is_x86_feature_detected!("avx") {
                return;
            }
            let mut code = vec![0xcc; WIDEST + 4];
            let stub = zone_stub(0, WIDEST);
            code[..stub.len()].copy_from_slice(&stub);
            code[WIDEST..].copy_from_slice(&PAGE_ASPECT.to_le_bytes());
            let at = lasting(&code);
            // What is taken off a stage of this size: xmm1.
            let off = |style: u32, zone: f32, [width, height]: [f32; 2]| {
                let mut element = [0f32; 0x200 / 4];
                element[0x12c / 4] = f32::from_bits(style);
                element[0x1f0 / 4] = zone;
                let mut off: f32;
                // SAFETY: the stub reads the element behind rdi and writes xmm1, xmm2 and the flags.
                unsafe {
                    std::arch::asm!("push rdi", "mov rdi, {of}", "call {at}", "pop rdi",
                        of = in(reg) element.as_ptr(), at = in(reg) at,
                        inout("xmm0") 1f32 => _, out("xmm1") off, out("xmm2") _,
                        in("xmm8") width, in("xmm9") height);
                }
                off
            };
            let near = |a: f32, b: f32| assert!((a - b).abs() < 1e-5, "{a} {b}");
            for zone in [0.93f32, 1.0] {
                near(off(0, zone, [7680.0, 2160.0]), 1.0 - zone / 2.0);
                near(off(0, zone, [5160.0, 2160.0]), 1.0 - zone * 3840.0 / 5160.0);
                near(off(0, zone, [3840.0, 2160.0]), 1.0 - zone);
                near(off(0, zone, [3840.0, 2400.0]), 1.0 - zone);
                near(off(WORLD_STYLE, zone, [7680.0, 2160.0]), 1.0 - zone);
            }
        }
    }
}
