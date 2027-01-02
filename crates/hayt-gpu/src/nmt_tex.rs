//! Texture refreshes and the eviction pass made cheaper (`HAYT_NMT_TEX`, off by
//! default), and a line beside the `serial path`
//! one that splits their time.
//!
//! `HAYT_NMT_TEX`, a comma list of these words (any of them counts too):
//!
//! - unset, `0` or `off`: as before, no line.
//! - `count`: as before, and the line every five seconds: the texture
//!   refreshes' thread time split into reading title memory, hashing,
//!   comparing with kept bytes and detiling; the upload list's gathering and
//!   recording on the submitting thread; the eviction pass's parts. The
//!   baseline to compare the others with.
//! - `compare`: a tracked texture's subresource
//!   that shares its pages with other data is told changed by comparing its
//!   bytes with the bytes kept from its last detile, not by hashing them
//!   (BLAKE3 under Rosetta: about 0.45 GB/s; a compare runs at memory
//!   speed). At most [`KEPT_BUDGET`] kept in all, [`KEPT_MOST`] per
//!   subresource; past that, hashed as before.
//! - `micro`: whole
//!   256-byte micro tiles are detiled one at a time
//!   (`hayt_formats::texture::set_microtiles`).
//! - `evict` (a sweep once a second): the eviction pass gives up textures and copies at most
//!   every [`evict_ms`] (`HAYT_NMT_EVICT_MS`, default 1000), and every
//!   frame while the last full pass found the card or the computer short of
//!   memory. The use stamps it takes from the heaps' read marks are still
//!   taken every frame (the upload list brings up only textures read
//!   lately), from a table of the host textures kept since the last full
//!   pass; a read texture not in it walks the title textures as before.
//! - `1` or `all`: all of them.

#![cfg_attr(not(windows), allow(dead_code))]

use std::sync::atomic::{ AtomicUsize, Ordering::Relaxed};



















static KEPT_BYTES: AtomicUsize = AtomicUsize::new(0);

/// The bytes of a subresource as last detiled, inside [`KEPT_BUDGET`].
pub(crate) struct Kept(Box<[u8]>);


impl Drop for Kept {
    fn drop(&mut self) {
        KEPT_BYTES.fetch_sub(self.0.len(), Relaxed);
    }
}





#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    thread_local! {
        pub(crate) static MODE: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
    }

    #[test]
    fn the_switch_reads_its_words() {
        assert_eq!(rule(None), 0);
        assert_eq!(rule(Some("")), 0);
        assert_eq!(rule(Some("0")), 0);
        assert_eq!(rule(Some("off")), 0);
        assert_eq!(rule(Some("count")), COUNT);
        assert_eq!(rule(Some("compare")), COUNT | COMPARE);
        assert_eq!(rule(Some("count, compare")), COUNT | COMPARE);
        assert_eq!(rule(Some("micro")), COUNT | MICRO);
        assert_eq!(rule(Some("compare,micro")), COUNT | COMPARE | MICRO);
        assert_eq!(rule(Some("evict")), COUNT | EVICT);
        assert_eq!(rule(Some("1")), ALL);
        assert_eq!(rule(Some("all")), ALL);
        assert_eq!(rule(Some("nonsense")), 0);
        for v in ["count", "compare", "micro", "evict", "compare,micro", "1"] {
            assert_eq!(name(rule(Some(v))), v);
        }
        assert_eq!(name(0), "off");
    }

    #[test]
    fn the_parts_follow_the_mode() {
        MODE.with(|m| m.set(Some(0)));
        assert!(!counting() && !compare() && !evict());
        MODE.with(|m| m.set(Some(rule(Some("count")))));
        assert!(counting() && !compare() && !evict());
        MODE.with(|m| m.set(Some(rule(Some("compare,evict")))));
        assert!(counting() && compare() && evict());
        MODE.with(|m| m.set(None));
    }

    #[test]
    fn the_period_reads_its_value() {
        assert_eq!(evict_ms_from(None), 1000);
        assert_eq!(evict_ms_from(Some("250")), 250);
        assert_eq!(evict_ms_from(Some("0")), 0);
        assert_eq!(evict_ms_from(Some("999999")), 60_000);
        assert_eq!(evict_ms_from(Some("soon")), 1000);
    }

    #[test]
    fn a_full_pass_is_due_after_the_period_or_while_memory_is_short() {
        assert!(full_due(5, None, false, 1000), "the first pass is full");
        assert!(!full_due(1500, Some(1000), false, 1000));
        assert!(full_due(2000, Some(1000), false, 1000));
        assert!(full_due(1001, Some(1000), true, 1000), "short of memory: every frame");
        assert!(full_due(1000, Some(1000), false, 0), "period 0: every frame, as before");
        assert!(!full_due(10, Some(1000), false, 1000), "a clock behind is not a period gone by");
    }

    #[test]
    fn kept_bytes_tell_a_change_as_a_hash_does() {
        MODE.with(|m| m.set(Some(rule(Some("compare")))));
        let mut kept = None;
        // Nothing kept yet: changed, and kept.
        assert_eq!(changed(&mut kept, false, &[1, 2, 3]), Some(true));
        assert!(kept.is_some());
        // The same bytes, trusted: unchanged.
        assert_eq!(changed(&mut kept, true, &[1, 2, 3]), Some(false));
        // Other bytes: changed, and those kept now.
        assert_eq!(changed(&mut kept, true, &[1, 2, 4]), Some(true));
        assert_eq!(changed(&mut kept, true, &[1, 2, 4]), Some(false));
        // Not trusted (a failed detile since): changed even if equal.
        assert_eq!(changed(&mut kept, false, &[1, 2, 4]), Some(true));
        // Another length: kept anew.
        assert_eq!(changed(&mut kept, true, &[9; 5]), Some(true));
        assert_eq!(changed(&mut kept, true, &[9; 5]), Some(false));
        // Too big to keep: hashed by the caller.
        let mut none = None;
        assert_eq!(changed(&mut none, true, &vec![0u8; KEPT_MOST + 1]), None);
        assert!(none.is_none());
        MODE.with(|m| m.set(None));
    }

    #[test]
    fn kept_bytes_are_given_back_when_dropped() {
        let k = Kept::new(&[7u8; 4096]).unwrap();
        assert_eq!(k.0.len(), 4096);
        assert!(KEPT_BYTES.load(Relaxed) >= 4096);
        drop(k);
        assert!(Kept::new(&[]).is_none(), "nothing to keep");
    }

    #[test]
    fn the_line_splits_the_refreshes() {
        let mut n = [0u64; N];
        n[C::ReadNs as usize] = 50_000_000;
        n[C::ReadBytes as usize] = 250_000_000;
        n[C::HashNs as usize] = 100_000_000;
        n[C::KeptEqual as usize] = 25;
        n[C::GatherNs as usize] = 185_000_000;
        n[C::EvictFull as usize] = 1;
        n[C::EvictStamped as usize] = 4;
        let l = line(COUNT | COMPARE, 52.0, 54.0, &n, 3_000_000, 10, 5.0);
        assert!(l.starts_with("textures (HAYT_NMT_TEX=compare): refreshes 52.0 ms of thread time for 54.0 MB"), "{l}");
        assert!(l.contains("read 10.0 ms (50.0 MB), hashed 20.0 ms"), "{l}");
        assert!(l.contains("5 equal"), "{l}");
        assert!(l.contains("2 subresources by whole micro tiles"), "{l}");
        assert!(l.contains("kept bytes now 3 MB"), "{l}");
        assert!(l.contains("gathering 37.0 ms"), "{l}");
        assert!(l.contains("0.20 full and 0.80 stamping only a frame"), "{l}");
        // No frames, no bytes: no division by zero.
        assert!(line(COUNT, 0.0, 0.0, &[0; N], 0, 0, 0.0).contains("(0.00 ms/MB;"));
    }
}
