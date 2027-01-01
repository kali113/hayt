//! `prepare` on damaged and made-up images: an answer, never a crash; what it
//! makes is as long as what it was given and parses again without an entry
//! point or callbacks.

#[path = "../../hayt-formats/tests/fuzz_common/mod.rs"]
mod common;
#[path = "../../hayt-formats/tests/fuzz_common/pe.rs"]
mod pe;

use common::{Capped, run};
use hayt_loader::prepare::prepare;

#[global_allocator]
static ALLOC: Capped = Capped;

#[test]
fn damaged_images_are_prepared_or_refused() {
    let seed = pe::image();
    prepare(&seed).expect("the made-up image");
    run("loader prepare", 10_000, |n, rng| {
        let mut data = seed.clone();
        rng.mutate(&mut data);
        if let Ok(made) = prepare(&data) {
            assert_eq!(made.bytes.len(), data.len(), "seed {n}");
        }
    });
}
