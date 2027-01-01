use super::*;

#[path = "../../../../hayt-formats/tests/fuzz_common/mod.rs"]
mod common;

fn read(file: &[u8]) {
    let Ok(pack) = Pack::parse(file) else { return };
    let _ = (pack.driver(), pack.compiler(), pack.fingerprint());
    for g in pack.graphics().take(64) {
        let _ = (
            g.target_formats(),
            g.depth_targets_topology(),
            g.samples(),
            g.input_layout(),
        );
        for s in g.stages.iter().flatten() {
            program_id(s.program);
        }
    }
    for c in pack.compute().take(64) {
        c.fspx_container();
    }
}

/// The pack as an archive holds it: zlib streams at multiples of 16.
fn archive(pack: &[u8], piece: usize) -> Vec<u8> {
    let mut out = vec![0x5a; 48];
    for part in pack.chunks(piece.max(1)) {
        out.resize(out.len().next_multiple_of(16), 0);
        out.extend(miniz_oxide::deflate::compress_to_vec_zlib(part, 6));
    }
    out
}

#[test]
fn damaged_packs_and_archives_are_answered() {
    let pack = pack_bytes();
    common::run("shader pack", 3_000, |seed, rng| {
        let mut file = pack.clone();
        rng.mutate(&mut file);
        read(&file);
        let piece = 64 + rng.below(0x400);
        let whole = archive(&pack, piece);
        assert_eq!(find(&whole).as_deref(), Some(&pack[..]), "seed {seed}");
        let mut damaged = if rng.one_in(2) {
            archive(&file, piece)
        } else {
            whole
        };
        rng.mutate(&mut damaged);
        if let Some(found) = find(&damaged) {
            read(&found);
        }
    });
}
