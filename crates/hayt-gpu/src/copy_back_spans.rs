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

    #[test]
    fn diff_spans_finds_exact_bytes_and_coalesces_within_piece_only() {
        let page = 64 << 10;
        let title = vec![0x11u8; 2 * page];
        let mut host = title.clone();
        // Page 0: two changes 200 bytes apart (coalesced at COALESCE_GAP=1024),
        // and one 4000 bytes further on (separate span), ending at page end.
        host[10] = 0xaa;
        host[210] = 0xbb;
        host[4500] = 0xcc;
        host[page - 1] = 0xdd;
        // Page 1: starts at byte 0 (touches page 0's end -> merges across boundary),
        // and another change at +5000.
        host[page] = 0xee;
        host[page + 5000] = 0xff;

        let mut spans = Vec::new();
        assert!(diff_spans(&host[..page], &title[..page], 0x10_0000, COALESCE_GAP, &mut spans));
        assert!(diff_spans(
            &host[page..],
            &title[page..],
            0x10_0000 + page,
            COALESCE_GAP,
            &mut spans
        ));
        assert_eq!(
            spans,
            vec![
                (0x10_0000 + 10, 0x10_0000 + 211),
                (0x10_0000 + 4500, 0x10_0000 + 4501),
                (0x10_0000 + page - 1, 0x10_0000 + page + 1),
                (0x10_0000 + page + 5000, 0x10_0000 + page + 5001),
            ]
        );

        // Non-touching changes across a piece boundary never bridge the boundary
        // even when their distance is below `coalesce`.
        let mut gap_spans = Vec::new();
        let mut h2 = title.clone();
        h2[page - 4] = 0x77;
        h2[page + 4] = 0x88;
        assert!(diff_spans(&h2[..page], &title[..page], 0, COALESCE_GAP, &mut gap_spans));
        assert!(diff_spans(&h2[page..], &title[page..], page, COALESCE_GAP, &mut gap_spans));
        assert_eq!(gap_spans, vec![(page - 4, page - 3), (page + 4, page + 5)]);
    }

    #[test]
    fn merge_spans_matches_bytewise_oracle_and_reconstructs_title_via_spans() {
        for len in [0usize, 1, 7, 8, 9, 63, 64, 65, 193, 4103, 65_536] {
            let old: Vec<u8> = (0..len).map(|i| (i.wrapping_mul(17) ^ 0x5a) as u8).collect();
            for (cpu_stride, gpu_stride) in [(3, 5), (1, 67), (64, 128), (len + 1, 9), (7, len + 1)] {
                let mut title = old.clone();
                let mut host = old.clone();
                for i in (0..len).step_by(cpu_stride) {
                    title[i] = title[i].wrapping_add(0x21);
                }
                for i in (0..len).step_by(gpu_stride) {
                    host[i] = if i % 2 == 0 { title[i] } else { old[i] ^ 0xa5 };
                }
                let orig_title = title.clone();
                let (expected, expected_changed) = oracle_merge(&title, &host, &old);

                let base = 0x40_0000;
                let mut spans = Vec::new();
                let changed = merge_spans(&mut title, &mut host, &old, base, COALESCE_GAP, &mut spans);
                assert_eq!(changed, expected_changed, "len={len} strides=({cpu_stride},{gpu_stride})");
                assert_eq!(title, expected, "title mismatch at len={len}");
                assert_eq!(host, expected, "host mismatch at len={len}");

                // Applying only the emitted spans from `host` onto `orig_title`
                // must also produce `expected` byte-for-byte.
                let mut applied = orig_title;
                for &(from, to) in &spans {
                    applied[from - base..to - base].copy_from_slice(&host[from - base..to - base]);
                }
                assert_eq!(applied, expected, "span replay mismatch at len={len}");
            }
        }
    }

    #[test]
    fn page_runs_merges_overlapping_and_adjacent_pages() {
        let p = 64 << 10;
        let spans = [
            (10, 20),
            (500, 700),
            (p - 4, p + 4),
            (2 * p + 100, 2 * p + 200),
            (4 * p, 5 * p),
        ];
        assert_eq!(page_runs(&spans, p), vec![(0, 3), (4, 5)]);
    }

    #[test]
    fn diff_spans_matches_bytewise_oracle_across_coalesce_sizes_and_patterns() {
        let oracle = |host: &[u8], title: &[u8], base: usize, coalesce: usize| {
            let mut out = Vec::new();
            for i in 0..host.len() {
                if host[i] != title[i] {
                    push_span(&mut out, base, base + i, base + i + 1, coalesce);
                }
            }
            out
        };
        for len in [0usize, 1, 7, 8, 9, 64, 1023, 1024, 1025, 4096, 8195, 65_536] {
            let title = vec![0x42u8; len];
            for coalesce in [0usize, 1, 8, 64, 1024] {
                // Clean, full dense, strided, and pseudo-random bursts.
                for mode in 0..4 {
                    let mut host = title.clone();
                    match mode {
                        0 => {}
                        1 => host.fill(0x99),
                        2 => {
                            for i in (0..len).step_by(317) {
                                host[i] = 0x77;
                            }
                        }
                        _ => {
                            let mut x = 0x1234_5678_9abc_def0u64 ^ len as u64;
                            for _ in 0..24 {
                                x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
                                if len > 0 {
                                    let idx = (x as usize) % len;
                                    let run = ((x >> 32) as usize % 48).min(len - idx);
                                    host[idx..idx + run].fill(0xcc);
                                }
                            }
                        }
                    }
                    let expected = oracle(&host, &title, 0x20_0000, coalesce);
                    let mut actual = Vec::new();
                    let differs = diff_spans(&host, &title, 0x20_0000, coalesce, &mut actual);
                    assert_eq!(differs, !expected.is_empty());
                    assert_eq!(actual, expected, "len={len} coalesce={coalesce} mode={mode}");
                    if coalesce < BLOCK {
                        let base = 0x20_0000;
                        let end = base + len;
                        let mut oracle_blocks = 0u64;
                        for blk in base / BLOCK..end.div_ceil(BLOCK) {
                            let a = (blk * BLOCK).max(base) - base;
                            let b = ((blk + 1) * BLOCK).min(end) - base;
                            if a < b && host[a..b] != title[a..b] {
                                oracle_blocks += 1;
                            }
                        }
                        assert_eq!(
                            block_count(&actual, BLOCK),
                            oracle_blocks,
                            "4 KiB block count mismatch at len={len} coalesce={coalesce} mode={mode}"
                        );
                    }
                }
            }
        }
    }
}
