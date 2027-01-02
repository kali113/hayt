use super::*;
use crate::watch::PAGE;
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
};

/// Two adjacent live allocations, ordinary committed memory followed by a
/// write-watched pool.
fn mixed_pages() -> usize {
    let flags = MEM_RESERVE | MEM_COMMIT;
    for _ in 0..16 {
        // SAFETY: ask Windows for a candidate address. Another allocator
        // may win it after release, so check both following reservations.
        unsafe {
            let slot = VirtualAlloc(std::ptr::null(), 3 * PAGE, MEM_RESERVE, PAGE_READWRITE);
            assert!(!slot.is_null());
            assert_ne!(VirtualFree(slot, 0, MEM_RELEASE), 0);
            let ordinary = VirtualAlloc(slot, PAGE, flags, PAGE_READWRITE);
            if ordinary.is_null() {
                continue;
            }
            let pool = (ordinary as usize + PAGE) as *mut std::ffi::c_void;
            if !VirtualAlloc(
                pool,
                2 * PAGE,
                flags | crate::watch::tests::MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
            .is_null()
            {
                return ordinary as usize;
            }
            assert_ne!(VirtualFree(ordinary, 0, MEM_RELEASE), 0);
        }
    }
    panic!("could not allocate adjacent watched and ordinary pages");
}



/// BC1 colors as RGB565 endpoints, and what they decode to.
const RED: u16 = 0xF800;
const GREEN: u16 = 0x07E0;
const BLUE: u16 = 0x001F;
const YELLOW: u16 = 0xFFE0;
const WHITE: u16 = 0xFFFF;

fn decoded(color: u16) -> [f32; 4] {
    let (r, g, b) = (
        f32::from(color >> 11),
        f32::from(color >> 5 & 63),
        f32::from(color & 31),
    );
    [r / 31.0, g / 63.0, b / 31.0, 1.0]
}


