// Adapted from earlier GPL-3.0-or-later projects (see NOTICE), changed for Hayt.
//! `HAYT_METAL_STAGING_FIT`: staging memory of about the size used. On by
//! hardware policy where memory is short (under 36 GB).
//!
//! Each worker's part of a texture refresh takes a staging chunk of its own,
//! 8 MiB of which it often writes a few hundred KiB, and [`super::stage`]
//! makes a new, cleared buffer for each streamed level above 64 KiB. A chunk
//! lies in a heap that is resident as a whole, so what is not used is still
//! memory the Mac has to find.
//!
//! Here a part's first two chunks have 2 MiB and what outgrows them the
//! 8 MiB as before; a larger request takes what it did. A streamed level
//! takes a used buffer of the next power of two. The pools are given back
//! when the others are: idle for long, or under memory pressure.

use super::*;

/// A part's first chunks.
pub(super) const PART: usize = 2 << 20;
/// So many of them, then chunks of [`CHUNK_BYTES`].
const PARTS: usize = 2;

/// The sizes kept, 128 KiB to 2 MiB, and how many of each may lie idle. As
/// many of [`PART`] as of the chunks they stand in for, so a frame's parts
/// never make buffers the 8 MiB pool would have had.
const LEAST: usize = 128 << 10;
pub(super) const CLASSES: usize = 5;
const IDLE: [usize; CLASSES] = [16, 8, 8, 4, MAX_POOLED_CHUNKS];
pub(super) static FREE: [Mutex<VecDeque<(RawChunk, u64)>>; CLASSES] =
    [const { Mutex::new(VecDeque::new()) }; CLASSES];

pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("HAYT_METAL_STAGING_FIT"))
}

/// The pool of a chunk of `len` bytes, and its size limit.
pub(super) fn pool(len: usize) -> Option<(&'static Mutex<VecDeque<(RawChunk, u64)>>, usize)> {
    if !len.is_power_of_two() || !(LEAST..=PART).contains(&len) {
        return None;
    }
    let class = (len / LEAST).trailing_zeros() as usize;
    Some((&FREE[class], IDLE[class]))
}

/// The size of a part's next chunk, for `bytes`, with `had` chunks full;
/// `None`: as without the switch.
pub(super) fn next(on: bool, bytes: usize, had: usize) -> Option<usize> {
    (on && had < PARTS && bytes <= PART).then_some(PART)
}

/// What a request of [`super::stage`] for `bytes` takes; `None`: as without
/// the switch.
pub(super) fn whole(on: bool, bytes: usize) -> Option<usize> {
    (on && bytes > SMALL_CHUNK_BYTES && bytes <= PART).then(|| bytes.next_power_of_two().max(LEAST))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_follow_the_need() {
        assert_eq!(
            [next(true, 100, 0), next(true, PART, 1), next(true, 100, 2), next(true, PART + 1, 0)],
            [Some(PART), Some(PART), None, None]
        );
        assert_eq!(
            [64 << 10, 65 << 10, 300 << 10, PART, PART + 1, usize::MAX].map(|b| whole(true, b)),
            [None, Some(128 << 10), Some(512 << 10), Some(PART), None, None]
        );
        for bytes in (SMALL_CHUNK_BYTES + 1..=PART).step_by(4093) {
            let size = whole(true, bytes).unwrap();
            assert!(size >= bytes && pool(size).is_some(), "{bytes} bytes fit and come back to a pool");
        }
        assert!(pool(CHUNK_BYTES).is_none() && pool(LEAST / 2).is_none() && pool(3 << 17).is_none());
        assert_eq!((next(false, 100, 0), whole(false, 300 << 10)), (None, None));
    }

    /// A chunk of plain memory in its pool, for a machine with no Metal.
    fn put(len: usize) {
        // SAFETY: memory of its own, freed by `release_raw_chunk`.
        let at = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
        assert!(!at.is_null());
        let raw = RawChunk { at, len, handle: 0, virtual_alloc: true };
        super::super::pool(len).unwrap().0.lock().unwrap().push_back((raw, 0));
    }

    /// Parts of every size get memory of their own, inside their chunk; what
    /// outgrows two small chunks goes on in the 8 MiB ones.
    #[test]
    fn a_part_that_outgrows_its_chunks_goes_on_in_large_ones() {
        if crate::metal::metal().is_some() {
            return; // The pools are the device's then.
        }
        (0..2).for_each(|_| put(PART));
        (0..3).for_each(|_| put(CHUNK_BYTES));
        let mut batch = StagingBatch::default();
        let mut spans: Vec<(usize, usize)> = Vec::new();
        for bytes in [1, 900 << 10, 1100 << 10, PART - 256, PART, 5 << 20, CHUNK_BYTES, 300] {
            let (_, offset, ptr, _) = batch.alloc_fit(bytes, true).expect("a pooled chunk");
            let chunk = &batch.current.as_ref().unwrap().0;
            assert!(offset as usize + bytes <= chunk.raw().len);
            // SAFETY: the span just given out.
            unsafe { ptr.write_bytes(0xa5, bytes) };
            let at = ptr as usize;
            assert!(spans.iter().all(|&(a, b)| at + bytes <= a || b <= at), "{bytes} bytes overlap");
            spans.push((at, at + bytes));
            if bytes == CHUNK_BYTES {
                put(CHUNK_BYTES);
            }
        }
        let lens: Vec<usize> = batch.done.iter().map(|c| c.raw().len).collect();
        assert_eq!(lens[..2], [PART, PART]);
        assert!(lens[2..].iter().all(|&l| l == CHUNK_BYTES), "{lens:?}");
        // Dropped, they come back to their pools, and go when idle for long.
        drop(batch.finish());
        assert_eq!(FREE[CLASSES - 1].lock().unwrap().len(), 2);
        let now = crate::frame::current() + 1000;
        (0..64).for_each(|_| trim_staging_pools(now));
        assert!(FREE.iter().all(|f| f.lock().unwrap().is_empty()));
        assert!(FREE_CHUNKS.lock().unwrap().len() <= 4);
    }
}
