//! The sun's shadows for every pixel, everywhere, for the supported build only.
//!
//! In some places (beaches, coast roads, motorways) the title works the mask of
//! the sun's shadows out for every second pixel only, like the squares of a
//! chessboard, whatever the quality, and trusts its own anti-aliasing with the
//! rest. With another upscaler in its place the squares can stay in the
//! picture. One byte of the numbers the title picked for a place says so; it is
//! now read as no. In those places the mask then costs as much as elsewhere.
//!
//! `HAYT_SUN_SHADOW_CHEQUERED=1` leaves the title's code. Adapted from Tequila
//! 2.0.0 (GPL-3.0-or-later; see NOTICE), which has it from Cobalt 1.0.5 and
//! names Peacerabbit as who found the place.

/// `mov al, [r14+0Ch]` and the store behind it.
const ASKS: usize = 0x97_EDE9;
const TITLES: [u8; 10] = [0x41, 0x8A, 0x46, 0x0C, 0x88, 0x87, 0x09, 0x01, 0x00, 0x00];
/// `xor eax, eax`, two no-ops, and the same store.
const OURS: [u8; 10] = [0x31, 0xC0, 0x90, 0x90, 0x88, 0x87, 0x09, 0x01, 0x00, 0x00];

/// Places the change in the image at `base` where the bytes match.
///
/// # Safety
/// `base` is the mapped title image; no title thread runs yet.
#[cfg(windows)]
pub unsafe fn install(base: usize) {
    if std::env::var("HAYT_SUN_SHADOW_CHEQUERED").is_ok_and(|v| v.trim() == "1") {
        return;
    }
    // SAFETY: all ten bytes are compared, and the instructions keep their
    // length; nothing reads RAX or the flags behind the store.
    match unsafe { hayt_loader::detour::patch(base + ASKS, &TITLES, &OURS) } {
        Ok(()) => println!("sun shadows    for every pixel everywhere"),
        Err(why) => println!("sun shadows    left as the title has them: {why}"),
    }
}

#[cfg(not(windows))]
pub unsafe fn install(_base: usize) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_load_changes() {
        assert_eq!(TITLES[4..], OURS[4..]);
        assert_ne!(TITLES[..4], OURS[..4]);
    }
}
