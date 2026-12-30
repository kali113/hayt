//! `HAYT_CAMERA_TURN` (default on; `0`, `off`, `false`, or `no` disables):
//! removes the title's high-angular-speed camera-turn clamp (~330 deg/s)
//! before motion-vector derivation so fast camera pans produce full-length
//! motion vectors for temporal upscaling and frame generation.
//!
//! Byte-checked before patching. Adapted from earlier GPL-3.0-or-later
//! projects (see NOTICE).

#[cfg(any(windows, test))]
const JUMP: u32 = 0x87_52D4;
#[cfg(any(windows, test))]
const HAS: [u8; 6] = [0x0F, 0x87, 0x26, 0x03, 0x00, 0x00];
#[cfg(any(windows, test))]
const GETS: [u8; 6] = [0x90; 6];

fn wanted_val(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

fn wanted() -> bool {
    wanted_val(std::env::var("HAYT_CAMERA_TURN").ok().as_deref())
}

#[cfg_attr(not(windows), allow(dead_code))]
pub(super) fn install(base: usize, size_of_image: usize) {
    if !wanted() {
        tracing::info!("HAYT_CAMERA_TURN=0: leaving camera-turn motion clamp as-is");
        return;
    }
    #[cfg(windows)]
    if (JUMP as usize)
        .checked_add(HAS.len())
        .is_some_and(|end| end <= size_of_image)
        && hayt_loader::patch_code(base as u64, JUMP, &HAS, &GETS)
    {
        println!("camera turn    full turn kept in motion vectors (HAYT_CAMERA_TURN=1)");
    } else {
        tracing::warn!("camera turn: title+{JUMP:#x} bytes did not match; left as-is");
    }
    #[cfg(not(windows))]
    let _ = (base, size_of_image);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forward_jump_becomes_nops() {
        assert_eq!(HAS[..2], [0x0F, 0x87]);
        assert_eq!(i32::from_le_bytes(HAS[2..].try_into().unwrap()), 0x326);
        assert_eq!((HAS.len(), GETS), (GETS.len(), [0x90; 6]));
    }

    #[test]
    fn wanted_defaults_on_and_respects_disable_values() {
        for raw in [None, Some(""), Some("1"), Some("on"), Some("yes")] {
            assert!(wanted_val(raw), "expected on for {raw:?}");
        }
        for raw in [Some("0"), Some("off"), Some("FALSE"), Some("no"), Some(" 0 ")] {
            assert!(!wanted_val(raw), "expected off for {raw:?}");
        }
    }
}
