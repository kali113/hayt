//! Without ray tracing the title's scene for the rays rests (always, where no ray can find anything).
//!
//! In every frame one of the title's tasks goes through the whole scene for what rays would hit: measured elsewhere
//! as 6 to 7 ms of processor work a frame. With the lighting stand-ins (`HAYT_RAYS=0`) nothing is built of it: the
//! title's structure builder is held back in every frame, no Metal structure is made, and every ray misses. The title
//! has a short way through that task for its menus, which keeps what is there and prepares nothing; the task goes that
//! way then. Whether it builds on a queue of its own is answered with no for the same reason.
//!
//! Who else could read it: the stand-ins (`hayt_gpu`'s `ambient`, `ambient_estimate`, `alpha_light`) take the frame's
//! depth, light image and sky, all made on the GPU without it; the observers of the builder are only placed with
//! `HAYT_METAL_RT`; and with compute rays (`HAYT_RAYS=compute`) the builder runs, so nothing here is changed. All of
//! that is settled before the start ([`hayt_gpu::pro_look::no_ray_finds`]), so no ray ever meets a scene that rested.
//!
//! Every place is compared byte for byte first; nothing is written where one differs.
//!
//! Adapted from earlier GPL-3.0-or-later projects (see NOTICE).

/// The task gets `cl`, whether it is to prepare everything (`mov ecx, ebx`): never (`xor ecx, ecx`).
const IN_FULL: (usize, [u8; 2], [u8; 2]) = (0x93_CD9A, [0x89, 0xD9], [0x31, 0xC9]);
/// The question for the queue, a call whose answer is in `al`: no (`xor eax, eax` and a nop of three bytes).
const OWN_QUEUE: (usize, [u8; 5], [u8; 5]) =
    (0x325_EDD8, [0xE8, 0x23, 0x2C, 0xD3, 0xFE], [0x31, 0xC0, 0x0F, 0x1F, 0x00]);
/// What shows that the two are what they are: the call of the task, its short way, and where the answer goes.
const KNOWN: [(usize, &[u8]); 3] = [
    (0x93_CD9C, &[0xE8, 0xEF, 0x24, 0xDB, 0x00]),
    (0x16E_F2FD, &[0x84, 0xC9, 0x0F, 0x84, 0xCF, 0x28, 0x00, 0x00]),
    (0x325_EDE1, &[0x88, 0x05, 0xCB, 0xEA, 0x1A, 0x05]),
];

/// `rests`: no ray can find anything in this run.
///
/// # Safety
/// `base` is the mapped title image of `size` bytes; no title thread runs yet.
#[cfg(windows)]
pub(super) unsafe fn install(base: usize, size: usize, rests: bool) {
    if !rests {
        return;
    }
    // SAFETY: by contract.
    match unsafe { place(base, size) } {
        Ok(()) => println!("ray scene      at rest: no ray finds anything in this run"),
        Err(why) => println!("ray scene      prepared in every frame, read or not: {why}"),
    }
}

/// The first place whose bytes are not the ones expected.
fn other(is: impl Fn(usize, &[u8]) -> bool) -> Option<usize> {
    let ours = [(IN_FULL.0, &IN_FULL.1[..]), (OWN_QUEUE.0, &OWN_QUEUE.1[..])];
    KNOWN.into_iter().chain(ours).find(|&(at, code)| !is(at, code)).map(|(at, _)| at)
}

/// # Safety
/// As [`install`].
#[cfg(windows)]
unsafe fn place(base: usize, size: usize) -> Result<(), String> {
    let is = |at: usize, code: &[u8]| {
        // SAFETY: only read inside the mapped image (`size`).
        at + code.len() <= size && unsafe { std::slice::from_raw_parts((base + at) as *const u8, code.len()) == code }
    };
    if let Some(at) = other(is) {
        return Err(format!("title+{at:#x} is not the code expected"));
    }
    // SAFETY: by contract; whole instructions in the place of as many bytes of others, compared above.
    unsafe {
        hayt_loader::patch(base + IN_FULL.0, &IN_FULL.1, &IN_FULL.2).map_err(|e| e.to_string())?;
        hayt_loader::patch(base + OWN_QUEUE.0, &OWN_QUEUE.1, &OWN_QUEUE.2).map_err(|e| e.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The calls and jumps lead where the comments say.
    #[test]
    fn the_places_belong_together() {
        let to = |(at, code): (usize, &[u8]), opcode: usize| {
            let next = at + opcode + 4;
            next.wrapping_add_signed(i32::from_le_bytes(code[opcode..opcode + 4].try_into().unwrap()) as isize)
        };
        const TASK: usize = 0x16E_F290;
        assert_eq!(to(KNOWN[0], 1), TASK);
        assert_eq!(IN_FULL.0 + IN_FULL.1.len(), KNOWN[0].0, "the argument is put there right before the call");
        assert!((TASK..TASK + 0x100).contains(&KNOWN[1].0));
        assert_eq!(to(KNOWN[1], 4), 0x16F_1BD4, "the short way");
        assert_eq!(to((OWN_QUEUE.0, &OWN_QUEUE.1), 1), 0x1F9_1A00);
    }

    #[test]
    fn one_other_byte_anywhere_is_another_program() {
        assert_eq!(other(|_, _| true), None);
        for at in [KNOWN[0].0, KNOWN[1].0, KNOWN[2].0, IN_FULL.0, OWN_QUEUE.0] {
            assert_eq!(other(|a, _| a != at), Some(at));
        }
    }
}
