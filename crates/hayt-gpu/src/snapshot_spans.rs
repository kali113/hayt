//! Behind `HAYT_SNAPSHOT_SPANS=1`: a
//! write snapshot that saves only the bytes each declared GPU write newly
//! covers. Spans keep their title-address order; the bytes behind them stay
//! in capture order in one pooled buffer. Off, `Shadow::writing` keeps
//! merging overlapping declarations into one segment, copying the old
//! segments' bytes again each time the covered range grows.
//!
//! mac: the 64 KiB pieces already compared stay in the shadow's snapshot
//! beside the segments (shared by both forms), not in here; and the module
//! sits outside `shadow` so that its tests run on any host.

#[cfg(windows)]

/// Off Windows (native tests) there is no snapshot pool.
#[cfg(not(windows))]
fn pooled_preferring(_: usize, _: usize) -> Option<Vec<u8>> {
    None
}

#[cfg(not(windows))]
fn give_back(_: Vec<u8>) {}

#[derive(Default)]
pub(crate) struct Spans {
    bytes: Vec<u8>,
    /// The last captured size guides the first pool checkout next submission.
    last_size: usize,
    /// Disjoint spans in address order, pointing into the capture buffer.
    spans: Vec<Span>,
}

struct Span {
    start: usize,
    end: usize,
    offset: usize,
}

impl Spans {

    /// The bytes held (the shadow's tests, which run under Wine).
    #[cfg(all(test, windows))]
    pub(crate) fn len(&self) -> usize {
        self.bytes.len()
    }






}

#[cfg(test)]
mod tests {
    use super::Spans;

    #[test]
    fn overlapping_snapshots_keep_old_bytes_until_a_refresh() {
        let mut snapshot = Spans { bytes: Vec::with_capacity(7), ..Spans::default() };
        let mut scratch = Vec::new();
        assert_eq!(snapshot.capture(4, &[14, 15]), (2, 0));
        let data = snapshot.bytes.as_ptr();
        assert_eq!(snapshot.capture(4, &[0, 0]), (0, 0));
        assert_eq!(snapshot.bytes.as_ptr(), data, "covered bytes need no growth");
        assert_eq!(snapshot.capture(0, &[10, 11]), (2, 0));
        assert!(!snapshot.covers(0, 6), "there is a gap");
        assert_eq!(snapshot.capture(1, &[21, 12, 13, 24, 25, 16]), (3, 0));
        assert_eq!(snapshot.capture(0, &[0; 7]), (0, 0));
        assert!(snapshot.covers(0, 7));
        assert!(!snapshot.covers(0, 8));
        let original = [10, 11, 12, 13, 14, 15, 16];
        assert!(snapshot.changed_piece(0, &original, &mut scratch).is_none());
        assert!(scratch.is_empty());
        assert_eq!(snapshot.changed_piece(0, &[0; 7], &mut scratch).unwrap(), original);
        snapshot.refresh(1, &[21, 22, 23, 24, 25]);
        assert_eq!(snapshot.changed_piece(0, &[0; 7], &mut scratch).unwrap(), [10, 21, 22, 23, 24, 25, 16]);
        assert_eq!(snapshot.changed_piece(5, &[0], &mut scratch).unwrap(), [25]);
        snapshot.clear();
        assert!(snapshot.is_empty());
        assert!(!snapshot.covers(0, 1));
    }

    #[test]
    fn snapshot_traffic_counts_moving_the_saved_bytes_only_on_growth() {
        let mut snapshot = Spans { bytes: Vec::with_capacity(2), ..Spans::default() };
        assert_eq!(snapshot.capture(0, &[1, 2]), (2, 0));
        assert_eq!(snapshot.capture(1, &[9, 3, 4]), (2, 2), "two new, two moved");
        assert_eq!(snapshot.capture(0, &[9; 4]), (0, 0));
        let mut scratch = Vec::new();
        assert!(snapshot.changed_piece(0, &[1, 2, 3, 4], &mut scratch).is_none());
    }
}
