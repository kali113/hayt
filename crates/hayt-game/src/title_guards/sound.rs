//! Without a sound device the title gives its sound lock back.
//!
//! The function that mixes the title's sound into its output streams takes a
//! lock first. With no output stream it leaves at once and keeps the lock.
//! There is none when the playback device could not be set up: the first
//! update then leaves the lock taken, the sound thread waits for it for ever,
//! nothing empties the commands the game goes on writing, and with their
//! buffer full the title ends, about 15 seconds after its start.
//!
//! The jump of that early way out leads to the function's usual one now,
//! which lets the same frame go and gives the lock back first: the title runs
//! on without sound. With a device the jump is not taken and nothing that
//! runs is another.

#[cfg(windows)]
use super::Title;
use super::Known;

/// The function up to and with the jump; its usual way out (the lock's owner
/// to `rcx`, the frame let go, a jump to what gives the lock back); the early
/// one (the frame let go, `ret`); and what gives the lock back.
const KNOWN: [Known; 4] = [
    Known { at: 0x526_7720, len: 0x2D, fnv: 0xB574_61B1_F0A6_818C },
    Known { at: USUAL, len: 0x1E, fnv: 0x6661_8A8E_4AE4_DC31 },
    Known { at: EARLY, len: 0x14, fnv: 0xF6CA_5BA9_878A_6210 },
    Known { at: 0x4D9_DAB0, len: 0x60, fnv: 0x11BD_0BAD_0C69_BB7A },
];
/// The `je` taken where there is no output stream.
const JUMP: usize = 0x526_7747;
const USUAL: usize = 0x526_7C7F;
const EARLY: usize = 0x526_7CFB;

/// The `je` at `from` to `to`.
fn jump_if_none(from: usize, to: usize) -> [u8; 6] {
    let [a, b, c, d] = (to as i32 - (from as i32 + 6)).to_le_bytes();
    [0x0F, 0x84, a, b, c, d]
}

/// # Safety
/// As [`super::install`].
#[cfg(windows)]
pub(super) unsafe fn place(title: Title) -> Result<(), String> {
    // SAFETY: by contract; the same instruction with another place to go,
    // inside the function just compared.
    unsafe {
        title.compare_known(&KNOWN)?;
        hayt_loader::patch(title.address(JUMP, 6)?, &jump_if_none(JUMP, EARLY), &jump_if_none(JUMP, USUAL))
    }
    .map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The jump is the last instruction of the first place compared, and both
    /// ways out lie behind it in the function.
    #[test]
    fn the_jump_goes_to_the_ways_out() {
        assert_eq!(KNOWN[0].at + KNOWN[0].len, JUMP + 6);
        for to in [EARLY, USUAL] {
            let jump = jump_if_none(JUMP, to);
            let by = i32::from_le_bytes(jump[2..].try_into().unwrap());
            assert_eq!((&jump[..2], JUMP + 6 + by as usize), (&[0x0F, 0x84][..], to));
        }
        assert!(JUMP < USUAL && USUAL < EARLY);
    }
}
