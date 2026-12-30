//! mac: the sun's shadow worked out for every pixel (`HAYT_FULL_SUN_SHADOWS`).
//!
//! The title puts the sun's shadow on the screen in tiles of 16x16 pixels. In most of them it works out every other
//! pixel, a checkerboard that changes sides each frame, and gives the pixel beside it the same shadow wherever the two
//! are about as deep: at steep edges in the sun that leaves teeth, and soft shadows get dots. The title has each of
//! these programs a second time for every pixel, with the same inputs and the same list of tiles. A tile's dispatch
//! runs that one instead, once its Metal pipeline is made; until then, and wherever it cannot, the title's own runs.
//! Nothing is translated differently, so the shader cache keeps its entries.
//!
//! `HardwarePolicy` sets it on Apple family 10, the one its authors ship it on; they measured 0 to 0.9 ms a frame on
//! an M5 Pro. Not measured here. Credits: NOTICE.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};

use hayt_shader::UsedResource;

/// The programs for every other pixel, and each one's for every pixel.
const PAIRS: [(&str, &str); 6] = [
    ("be6ce5d849d51127", "191ecaed66eea3b1"), // the shadow maps
    ("20b78ee12ecdb57d", "ce79e9eba7ae0348"), // the shadow maps, softer
    ("922e1d0ee1e19a85", "ab5455fc6abb804f"), // the shadow maps, seen through
    ("f133e35efed2a48a", "d7db57731ada919b"), // the shadow maps, seen through, softer
    ("804b342cb4b9d1e9", "65de113e23fa4fdd"), // the rest
    ("56f3bf2d9388e5a7", "466ec41d3f9d24c0"), // the rest, softer
];

/// The title's pipelines of the programs for every pixel, once it has made them (0: not yet).
static FULL: [AtomicUsize; 6] = [const { AtomicUsize::new(0) }; 6];

/// Whether each pair binds alike: 0 not looked at yet, 1 yes, 2 no.
static ALIKE: [AtomicU8; 6] = [const { AtomicU8::new(0) }; 6];

/// Whether the sun's shadow is asked for at every pixel (read once).
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("HAYT_FULL_SUN_SHADOWS").is_ok_and(|v| v.trim() == "1");
        if on {
            tracing::info!("HAYT_FULL_SUN_SHADOWS: the sun's shadow is worked out for every pixel");
        }
        on
    })
}

/// 1 to 6 for a program that works out every other pixel, 0 for any other.
pub(crate) fn half(hash: &str) -> u8 {
    PAIRS.iter().position(|(h, _)| *h == hash).map_or(0, |i| i as u8 + 1)
}

/// Which of the six programs for every pixel this is.
pub(crate) fn full(hash: &str) -> Option<usize> {
    PAIRS.iter().position(|(_, h)| *h == hash)
}

/// Keeps `pipeline`, which the title just made from the program for every pixel number `pair` ([`full`]), if it is
/// the first; `keep` takes a reference to it, so that it stays when the title lets go of it.
pub(crate) fn note(pair: usize, pipeline: usize, keep: impl FnOnce()) {
    if FULL[pair].compare_exchange(0, pipeline, Ordering::AcqRel, Ordering::Acquire).is_ok() {
        keep();
    }
}

/// The pipeline for every pixel that goes with a pipeline tagged `tag` ([`half`]), once the title has made it.
pub(crate) fn twin(tag: u8) -> Option<usize> {
    let p = FULL.get(usize::from(tag).checked_sub(1)?)?.load(Ordering::Acquire);
    (p != 0).then_some(p)
}

/// Whether everything `full` reads through the root signature is something `half` reads too, so that what the title
/// bound for the one serves the other.
fn within(full: &[UsedResource], half: &[UsedResource]) -> bool {
    let place = |r: &UsedResource| (r.kind, r.root, r.slot, r.table_offset_dwords, r.lower_bound, r.stride, r.dwords);
    full.iter().all(|f| half.iter().any(|h| place(h) == place(f)))
}

/// [`within`] for the pair tagged `tag`, looked at once: `used` gives what the half and the full program read, and
/// `None` while either has no translation.
pub(crate) fn alike<'a>(tag: u8, used: impl FnOnce() -> Option<(&'a [UsedResource], &'a [UsedResource])>) -> bool {
    let Some(known) = usize::from(tag).checked_sub(1).and_then(|i| ALIKE.get(i)) else {
        return false;
    };
    match known.load(Ordering::Relaxed) {
        0 => {
            let Some((half, full)) = used() else { return false };
            let yes = within(full, half);
            if !yes {
                tracing::warn!(
                    pair = tag,
                    "HAYT_FULL_SUN_SHADOWS: the program for every pixel reads other resources; the title's own stays"
                );
            }
            known.store(if yes { 1 } else { 2 }, Ordering::Relaxed);
            yes
        }
        k => k == 1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hayt_shader::native::{ResourceType, RootType};

    fn read(slot: u8, offset: u32) -> UsedResource {
        UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: offset,
            lower_bound: 0,
            stride: 0,
            dwords: 8,
            user_data: 0,
            slot,
        }
    }

    #[test]
    fn every_half_program_has_one_full_twin() {
        for (i, (a, b)) in PAIRS.iter().enumerate() {
            assert_eq!((half(a), full(b), half(b), full(a)), (i as u8 + 1, Some(i), 0, None));
        }
        let all: std::collections::HashSet<_> = PAIRS.iter().flat_map(|(a, b)| [a, b]).collect();
        assert_eq!(all.len(), 12, "no program is in two pairs");
    }

    #[test]
    fn a_twin_is_kept_once_and_only_for_its_own_tag() {
        let mut kept = 0;
        note(2, 0x10, || kept += 1);
        note(2, 0x20, || kept += 1);
        assert_eq!((kept, twin(3), twin(0), twin(4), twin(200)), (1, Some(0x10), None, None, None));
    }

    #[test]
    fn a_twin_that_reads_something_else_is_left_out() {
        let half = [read(1, 0), read(1, 8)];
        // Its user data may sit elsewhere; its resources may not.
        let mut moved = read(1, 8);
        moved.user_data = 4;
        assert!(within(&[moved], &half));
        assert!(!within(&[read(1, 16)], &half) && !within(&[read(2, 0)], &half));
        // Nothing is decided while a translation is missing; after that, the answer stays.
        assert!(!alike(5, || None));
        let other = [read(2, 0)];
        assert!(!alike(5, || Some((&half[..], &other[..]))));
        assert!(!alike(5, || Some((&half[..], &half[..]))));
        assert!(alike(6, || Some((&half[..], &half[..]))));
        assert!(alike(6, || None));
        assert!(!alike(0, || Some((&half[..], &half[..]))));
    }
}
