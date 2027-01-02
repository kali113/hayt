//! mac: opt-in per-list descriptor table entry memoization
//! (`HAYT_TABLE_MEMO`, off by default).
//!
//! A list's draws bind the same table entries again and again. Each one
//! mirrors the title's slot into the host heap (a look in the view table,
//! under its lock), finds the buffer's host copy, asks for its refresh and
//! for the slot's (both kept out by the list's sets once asked), and moves
//! the texture to the state it needs. With the switch, an entry is
//! remembered per list (title slot, kind) once prepared, and a later draw
//! skips it while all of these still stand:
//!
//! - the slot's record bytes are the same (a rewrite of the slot misses);
//! - for buffers, constants and samplers: the list's sets of refreshes and
//!   slots asked are the same (`HostList::deferred_epoch`: a title copy or
//!   a reset clears them), and no host copy of a buffer was made or given
//!   up since (`crate::shadow::generation`, so that a
//!   copy made for the range later is asked for);
//! - for textures: no texture of the list changed state and no depth twin
//!   was copied or written since (`HostList::epoch`), and the title
//!   texture's host copy is the one it was;
//! - the host slot still holds the view made from this record
//!   (`HostHeap::texture_slot_made_from`; tables made afresh have none).
//!
//! Never remembered: unordered views of buffers (each draw declares its
//! writes), three-channel buffer views (their widened reads), textures whose
//! memory another title texture writes (their copy each time).
//!
//! `HAYT_TABLE_MEMO=2` (or `verify`) runs the whole preparation on hits
//! too, and counts hits after which it changed the list's epochs or added
//! steps (must be 0). There is no tested-depth bookkeeping: nothing on this
//! line would read it.


use hayt_shader::ResourceType;




#[cfg(test)]
thread_local! {
    static OVERRIDE: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
}

/// While it lives, [`mode`] is the one given on this thread (tests).
#[cfg(test)]
pub(super) struct ModeHere(Option<u8>);

#[cfg(test)]
impl ModeHere {
    pub(super) fn set(mode: u8) -> Self {
        Self(OVERRIDE.with(|c| c.replace(Some(mode))))
    }
}

#[cfg(test)]
impl Drop for ModeHere {
    fn drop(&mut self) {
        OVERRIDE.with(|c| c.set(self.0));
    }
}

/// FNV-1a over the key's words.
#[derive(Default)]
pub(super) struct Fnv(u64);

impl std::hash::Hasher for Fnv {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(u64::from(b));
        }
    }

    fn write_u64(&mut self, i: u64) {
        let h = if self.0 == 0 { 0xcbf2_9ce4_8422_2325 } else { self.0 };
        self.0 = (h ^ i).wrapping_mul(0x0000_0100_0000_01b3);
    }

    fn write_usize(&mut self, i: usize) {
        self.write_u64(i as u64);
    }
}

/// What a remembered entry depended on beyond the list's epochs.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Seen {
    /// A buffer view, constants or a sampler: the host copies made so far.
    Buffers(u64),
    /// A title texture and its host copy (a placed texture's, `placed`).
    Texture { resource: usize, copy: usize, placed: bool },
}

#[derive(Clone, Copy)]
struct Remembered {
    bytes: [u64; 4],
    epoch: u64,
    seen: Seen,
}

/// A list's remembered entries: (title slot, kind).
#[derive(Default)]
pub(super) struct Memo(std::collections::HashMap<(u64, ResourceType), Remembered, std::hash::BuildHasherDefault<Fnv>>);

impl Memo {

    #[cfg(test)]
    pub(super) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}



#[cfg(test)]
thread_local! {
    /// [`copies_made`] on this thread, while set (other tests make copies).
    pub(super) static GENERATION_HERE: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}







#[cfg(test)]
mod tests {
    use super::mode_rule;

    #[test]
    fn the_memo_is_off_unless_asked_for() {
        for off in [None, Some(""), Some("0"), Some("on"), Some("3")] {
            assert_eq!(mode_rule(off), 0, "{off:?}");
        }
        assert_eq!(mode_rule(Some("1")), 1);
        assert_eq!(mode_rule(Some(" 1 ")), 1);
        assert_eq!(mode_rule(Some("2")), 2);
        assert_eq!(mode_rule(Some("verify")), 2);
    }
}
