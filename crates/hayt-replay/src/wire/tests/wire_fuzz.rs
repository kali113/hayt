use super::*;

#[path = "../../../../hayt-formats/tests/fuzz_common/mod.rs"]
mod common;

#[test]
fn damaged_captures_are_answered() {
    let mut commands = Vec::new();
    every_command().iter().for_each(|c| c.put(&mut commands));
    let mut frame = Vec::new();
    a_frame().put(&mut frame);
    common::run("capture", 10_000, |_, rng| {
        let mut data = commands.clone();
        rng.mutate(&mut data);
        let _ = Cmd::all(&data);
        let mut data = frame.clone();
        rng.mutate(&mut data);
        let _ = Frame::get(&mut Dec::new(&data));
        let n = rng.below(300);
        let _ = Cmd::all(&rng.bytes(n));
    });
}
