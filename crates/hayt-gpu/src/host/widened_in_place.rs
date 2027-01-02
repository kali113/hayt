//! mac: `HAYT_WIDENED_IN_PLACE=1` (`crate::mac_switches::widened_in_place`):
//! a buffer barrier takes the UAV writes
//! since the last one into the list's widened history without copying the
//! history. Without the switch, [`HostList::sync_widened`] makes a list of
//! the whole history and the new writes at every barrier that has widened
//! views to refresh (hackgods' world frames: about 90,000 writes, 2 MB, ~55
//! times a frame), and a list of the barrier's expanded writes each time.
//! Here the writes go into a buffer the list keeps (`widened_new`), and
//! `crate::widened::sync` gets the history and that buffer as two slices.
//! The same writes reach it in the same order, and a heap's ranges are taken
//! as without the switch (`HAYT_CENSUS_FAST`'s rules included).



use super::HostList;



impl HostList {


    /// The widened history (address, bytes per write), where the history
    /// and the buffer of writes not widened yet are, and whether anything
    /// waits for a barrier (tests).
    #[cfg(test)]
    pub(crate) fn widened_state(&self) -> (Vec<(usize, usize)>, *const u8, *const u8, bool) {
        let history = self
            .widened_writes
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let pending = self
            .widened_pending
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let new = self.widened_new.lock().unwrap_or_else(|e| e.into_inner());
        (
            history.iter().map(|&(_, at, len)| (at, len)).collect(),
            history.as_ptr().cast(),
            new.as_ptr().cast(),
            !pending.is_empty() || !new.is_empty(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::{KEEP_MIN, empty_kept};

    /// A list's buffer keeps its room up to twice what a use needed, and
    /// never less than the floor.
    #[test]
    fn widened_buffers_keep_their_room_but_not_a_peak() {
        let mut v: Vec<u64> = Vec::with_capacity(100_000);
        v.extend(0..90_000);
        empty_kept(&mut v, 90_000);
        assert!(
            v.is_empty() && v.capacity() >= 90_000,
            "the room a world list needs stays"
        );
        empty_kept(&mut v, 10);
        assert!(
            v.capacity() >= KEEP_MIN && v.capacity() <= 2 * KEEP_MIN,
            "{}",
            v.capacity()
        );
    }
}
