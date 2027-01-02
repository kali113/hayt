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


}
