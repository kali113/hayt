use super::*;

#[path = "../../../../hayt-formats/tests/fuzz_common/mod.rs"]
mod common;

fn all(file: &[u8]) {
    is_sgd5(file);
    for db in databases(file) {
        for s in db.shaders.iter().flatten() {
            if s.record.unpacked_size <= 1 << 20 {
                s.record.unpack();
            }
        }
    }
    for r in records(file) {
        if r.unpacked_size <= 1 << 20 {
            r.unpack();
        }
    }
    let _ = record_headers(file).count();
}

#[test]
fn damaged_databases_are_answered() {
    let seed_file = database();
    common::run("sgd5", 5_000, |_, rng| {
        let mut file = seed_file.clone();
        rng.mutate(&mut file);
        if rng.one_in(8) {
            file.extend_from_within(rng.below(file.len().max(1))..);
        }
        all(&file);
    });
}
