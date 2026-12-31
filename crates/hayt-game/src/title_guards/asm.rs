//! Small stubs put together: bytes, conditional jumps to a place named later,
//! and jumps to the title's code anywhere.

/// Conditions, as the second byte of a near `jcc`.
pub(super) const IF_ZERO: u8 = 0x84;
pub(super) const IF_NOT_ZERO: u8 = 0x85;
/// Unsigned: at or above, below.
pub(super) const IF_NOT_BELOW: u8 = 0x83;
pub(super) const IF_BELOW: u8 = 0x82;

/// A place in the stub.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Label(pub(super) u8);

#[derive(Default)]
pub(super) struct Code {
    bytes: Vec<u8>,
    /// Displacements to fill in, and the place each is to reach.
    jumps: Vec<(usize, Label)>,
    placed: Vec<(Label, usize)>,
}

impl Code {
    pub(super) fn add(&mut self, bytes: &[u8]) -> &mut Self {
        self.bytes.extend_from_slice(bytes);
        self
    }

    /// `value` as the eight bytes behind a `mov r64, imm64` (`load`).
    pub(super) fn load(&mut self, load: [u8; 2], value: usize) -> &mut Self {
        self.add(&load).add(&(value as u64).to_le_bytes())
    }

    pub(super) fn when(&mut self, condition: u8, to: Label) -> &mut Self {
        self.add(&[0x0F, condition]);
        self.jumps.push((self.bytes.len(), to));
        self.add(&[0; 4])
    }

    /// Here is `label`.
    pub(super) fn here(&mut self, label: Label) -> &mut Self {
        self.placed.push((label, self.bytes.len()));
        self
    }

    /// `jmp [rip]; address`: changes no register and no flag.
    pub(super) fn leave(&mut self, address: usize) -> &mut Self {
        self.add(&[0xFF, 0x25, 0, 0, 0, 0]).add(&(address as u64).to_le_bytes())
    }

    /// The finished code.
    pub(super) fn done(&mut self) -> Vec<u8> {
        for &(at, label) in &self.jumps {
            let to = self.placed.iter().find(|p| p.0 == label).expect("a label that was placed").1;
            self.bytes[at..at + 4].copy_from_slice(&(to as i32 - (at as i32 + 4)).to_le_bytes());
        }
        std::mem::take(&mut self.bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jumps_reach_their_places_both_ways() {
        let (back, on) = (Label(0), Label(1));
        let code = Code::default()
            .here(back)
            .add(&[0x90])
            .when(IF_ZERO, on)
            .when(IF_BELOW, back)
            .here(on)
            .leave(0x1234)
            .done();
        assert_eq!(code[..13], [0x90, 0x0F, 0x84, 6, 0, 0, 0, 0x0F, 0x82, 0xF3, 0xFF, 0xFF, 0xFF]);
        assert_eq!(code[13..], [0xFF, 0x25, 0, 0, 0, 0, 0x34, 0x12, 0, 0, 0, 0, 0, 0]);
    }
}
