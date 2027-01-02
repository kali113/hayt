//! `HAYT_RT_ROOM` (by the Mac's memory: on from 24 GB, with ray tracing): room for the moving things of a busy street in
//! the scene the rays see.
//!
//! Cars and people take room for the corners of their triangles there anew each frame. At the title's lowest ray level,
//! which Series S has, there is room for 1,048,576. The first one that does not fit fills it up, and what comes behind it
//! finds none either: such a car is in no reflection and no ray-traced shadow until there is room again. The title's next
//! level has three times that. The title makes two buffers from the number right after it is set, 40 MiB more, and they
//! lie in the pool of pages its render targets share, so that grows by as much.
//!
//! Adapted from earlier GPL-3.0-or-later projects (see NOTICE).
#![cfg_attr(not(windows), allow(dead_code))]

use std::sync::atomic::{AtomicUsize, Ordering};

/// Sets the numbers of a ray level, and its one call.
const SETUP: usize = 0x325_E740;
const CALL: usize = 0xBF_B0D8;
const CALL_BYTES: [u8; 5] = [0xE8, 0x63, 0x36, 0x66, 0x02];
/// For how many corners a frame has room.
const CORNERS: usize = 0x842_07DC;
/// The room at the lowest level, and at the next.
const LOW: u32 = 0x10_0000;
const MORE: u32 = 0x30_0000;
/// What makes the number safe to change: where it is set, the two buffers made from it, and who asks for room and counts
/// what is taken.
const CODE: &[(usize, &[u8])] = &[
    (0x325_E759, &[0xC7, 0x05, 0x79, 0x20, 0x1C, 0x05, 0x00, 0x00, 0x10, 0x00]),
    (0x325_E7D0, &[0xC7, 0x05, 0x02, 0x20, 0x1C, 0x05, 0x00, 0x00, 0x30, 0x00]),
    (0xBF_B18E, &[0x8B, 0x15, 0x48, 0x56, 0x82, 0x07]),
    (0xBF_B1FC, &[0x8B, 0x1D, 0xDA, 0x55, 0x82, 0x07]),
    (0x7_51C0, &[0x03, 0x0D, 0x46, 0x87, 0x39, 0x08, 0x8B, 0x05, 0x10, 0xB6, 0x3A, 0x08, 0x39, 0xC1]),
    (0x4EE_032A, &[0x8B, 0x3D, 0xDC, 0xD5, 0x52, 0x03]),
    (0x4EE_03B0, &[0x03, 0x7E, 0x1C, 0x89, 0x3D, 0x53, 0xD5, 0x52, 0x03]),
];

/// `mov eax, <pages>`: the pool of Series S in 64 KiB pages; `mov esi, <pages>`, that of Series X; `cmovne rsi, rax`.
const POOL: usize = 0x1D4_88AC;
const POOL_LARGE: u32 = 0x2C60;
const POOL_STOCK: u32 = 0x1290;
/// 40 MiB.
const POOL_MORE: u32 = 0x280;

static BASE: AtomicUsize = AtomicUsize::new(0);

/// The room at `level`, where the title has `own`: more at the lowest level, and never less.
fn corners(level: u32, own: u32) -> u32 {
    if level == 0 && own == LOW { MORE } else { own }
}

/// The pool's instruction with room for the larger buffers, `code` the 14 bytes at [`POOL`] (other patches may have made
/// the pool larger already); none if it is as large as Series X has it, or if `hayt_game::gi_ultra` has made Series X's
/// own larger (seven `nop`s in place of Series S's count: there is none to raise).
fn pool(code: &[u8]) -> Result<Option<[u8; 5]>, &'static str> {
    if let [0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0xBE, x0, x1, x2, x3, ..] = *code
        && u32::from_le_bytes([x0, x1, x2, x3]) >= POOL_LARGE
    {
        return Ok(None);
    }
    let [0xB8, p0, p1, p2, p3, 0xBE, x0, x1, x2, x3, 0x48, 0x0F, 0x45, 0xF0] = *code else {
        return Err("the page pool is not made as expected");
    };
    if u32::from_le_bytes([x0, x1, x2, x3]) < POOL_LARGE {
        return Err("the page pool of Series X is not as expected");
    }
    let pages = u32::from_le_bytes([p0, p1, p2, p3]);
    if pages < POOL_STOCK {
        return Err("the page pool is smaller than the title's own");
    }
    let [a, b, c, d] = pages.saturating_add(POOL_MORE).min(POOL_LARGE).to_le_bytes();
    Ok((pages < POOL_LARGE).then_some([0xB8, a, b, c, d]))
}

unsafe extern "system" fn setup(level: u32) {
    let base = BASE.load(Ordering::Acquire);
    // SAFETY: the title's function, whose one call this stands in for, with its own argument.
    unsafe { std::mem::transmute::<usize, unsafe extern "system" fn(u32)>(base + SETUP)(level) };
    let room = (base + CORNERS) as *mut u32;
    // SAFETY: the number the title's function has just written, on its thread; the buffers are made from it after this call.
    let (own, now) = unsafe {
        let own = room.read_volatile();
        let now = corners(level, own);
        if now != own {
            room.write_volatile(now);
        }
        (own, now)
    };
    tracing::info!(level, own, now, "HAYT_RT_ROOM: room for corners of moving things in the scene for the rays");
}

/// # Safety
/// `base` is the mapped title image of `size` bytes, with the patches of its output size in; no title thread runs yet.
pub(super) unsafe fn install(base: usize, size: usize) {
    if !hayt_core::switch::on("HAYT_RT_ROOM") || !hayt_gpu::pro_look::rays() {
        return;
    }
    // SAFETY: by contract.
    match unsafe { place(base, size) } {
        Ok(()) => println!("rays           room for three times as many moving things"),
        Err(why) => println!("rays           room for moving things as the title has it: {why}"),
    }
}

unsafe fn place(base: usize, size: usize) -> Result<(), String> {
    let at = |rva: usize, len: usize| {
        // SAFETY: inside the mapped image, by contract.
        (rva + len <= size).then(|| unsafe { std::slice::from_raw_parts((base + rva) as *const u8, len) })
    };
    let same = CODE.iter().all(|(rva, code)| at(*rva, code.len()) == Some(*code));
    if !same || at(CALL, 5) != Some(&CALL_BYTES[..]) {
        return Err("unexpected code bytes".into());
    }
    let old = at(POOL, 14).ok_or("unexpected code bytes")?;
    let new = pool(old)?;
    BASE.store(base, Ordering::Release);
    #[cfg(windows)]
    {
        // The pool first: the larger buffers must fit.
        if let Some(new) = new {
            let old: [u8; 5] = std::array::from_fn(|i| old[i]);
            // SAFETY: one whole instruction of the same length; nothing runs it yet.
            unsafe { hayt_loader::detour::patch(base + POOL, &old, &new) }.map_err(|e| e.to_string())?;
        }
        // SAFETY: a direct call, compared above; the hook has the signature of the function called there.
        unsafe { hayt_loader::detour::call_site(base + CALL, &CALL_BYTES, setup as *const () as usize) }
            .map_err(|e| e.to_string())?;
    }
    #[cfg(not(windows))]
    let _ = new;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_code_names_what_it_is_said_to() {
        let far = |b: &[u8]| i32::from_le_bytes(b.try_into().unwrap()) as isize;
        assert_eq!((CALL + 5).wrapping_add_signed(far(&CALL_BYTES[1..])), SETUP);
        // Both stores: `mov dword [rip + x], room`; both loads: `mov r32, [rip + x]`.
        for (i, room) in [(0, LOW), (1, MORE)] {
            let (at, code) = CODE[i];
            assert_eq!((at + 10).wrapping_add_signed(far(&code[2..6])), CORNERS);
            assert_eq!(code[6..], room.to_le_bytes());
        }
        for (at, code) in &CODE[2..4] {
            assert_eq!((at + 6).wrapping_add_signed(far(&code[2..6])), CORNERS);
        }
    }

    #[test]
    fn only_the_lowest_level_gets_more_room() {
        assert_eq!([0, 1, 2, 3].map(|level| corners(level, LOW)), [MORE, LOW, LOW, LOW]);
        assert_eq!([0, MORE, 0x60_0000].map(|own| corners(0, own)), [0, MORE, 0x60_0000]);
    }

    #[test]
    fn the_pool_grows_with_the_buffers() {
        let code = |s: u32, x: u32| {
            let mut c = vec![0xB8];
            c.extend(s.to_le_bytes());
            c.push(0xBE);
            c.extend(x.to_le_bytes());
            c.extend([0x48, 0x0F, 0x45, 0xF0]);
            c
        };
        let pages = |s| pool(&code(s, POOL_LARGE)).map(|new| new.map(|n| u32::from_le_bytes([n[1], n[2], n[3], n[4]])));
        assert_eq!(pages(POOL_STOCK), Ok(Some(POOL_STOCK + POOL_MORE)));
        assert_eq!(pages(0x1730), Ok(Some(0x1730 + POOL_MORE)), "fitted to another output");
        assert_eq!(pages(POOL_LARGE - 1), Ok(Some(POOL_LARGE)));
        assert_eq!(pages(POOL_LARGE), Ok(None));
        assert!(pages(0x1000).is_err());
        assert!(pool(&[0x90; 14]).is_err(), "another patch rewrote it");
        // As `hayt_game::gi_ultra` leaves it with Series X's pool made larger.
        let moved = |x: u32| {
            let mut c = [0x90; 14];
            c[7] = 0xBE;
            c[8..12].copy_from_slice(&x.to_le_bytes());
            c[12..].copy_from_slice(&[0x48, 0x89]);
            pool(&c)
        };
        assert_eq!(moved(0x4000), Ok(None));
        assert!(moved(0x1000).is_err());
        assert!(pool(&code(POOL_STOCK, 0x1000)).is_err());
    }
}
