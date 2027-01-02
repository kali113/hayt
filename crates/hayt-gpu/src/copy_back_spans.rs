//! mac: word-scanned diff, three-way merge and coalesced writeback spans for
//! [`crate::shadow`] (`HAYT_COPY_BACK_SPANS=1`).
//!
//! Marked and snapshot copy-backs previously compared and merged byte by byte
//! (writing every byte of `host`, a GPU-mapped buffer, even where nothing
//! changed) and wrote whole 64 KiB pages back into title memory whenever a
//! single byte differed. Here clean 4 KiB blocks are skipped by slice
//! comparison, differing words are scanned 8 bytes at a time without touching
//! unchanged GPU memory, and adjacent GPU changes within [`COALESCE_GAP`]
//! bytes are joined into one writeback span without bridging across page
//! boundaries unless the spans meet byte-for-byte.
//!
//! Plain std, so its tests run on every host.

#![cfg_attr(not(windows), allow(dead_code))]











#[cfg(test)]
mod tests {
    use super::*;

    fn oracle_merge(title: &[u8], host: &[u8], old: &[u8]) -> (Vec<u8>, bool) {
        let expected: Vec<u8> = host
            .iter()
            .zip(old)
            .zip(title)
            .map(|((&gpu, &prev), &cpu)| if gpu == prev { cpu } else { gpu })
            .collect();
        let changed = expected != title;
        (expected, changed)
    }




}
