//! Functions of the title that are replaced whole, and how the supported build is known by their code.

/// A function of the title: where it is, how it begins, and how long it is.
pub(crate) struct Function {
    pub(crate) name: &'static str,
    pub(crate) rva: usize,
    /// Its first whole instructions, five bytes or more: what the jump to ours is written over.
    pub(crate) entry: &'static [u8],
    /// Its length, where known: an instruction ends there, counted from the entry.
    pub(crate) len: Option<usize>,
}

impl Function {
    /// Whether the image of `size` bytes at `base` has this function.
    ///
    /// # Safety
    /// An image, mapped whole at `base`.
    pub(crate) unsafe fn is_in(&self, base: usize, size: usize) -> bool {
        let len = self.len.unwrap_or(0).max(self.entry.len());
        if self.rva.checked_add(len).is_none_or(|end| end > size) {
            return false;
        }
        // SAFETY: inside the image, just checked.
        let code = unsafe { std::slice::from_raw_parts((base + self.rva) as *const u8, len) };
        code.starts_with(self.entry) && (self.len.is_none() || whole_instructions(code))
    }
}

/// Whether `code` is whole instructions from its first byte to its last.
fn whole_instructions(code: &[u8]) -> bool {
    use iced_x86::{Decoder, DecoderOptions};
    Decoder::with_ip(64, code, 0, DecoderOptions::NONE).into_iter().all(|instruction| !instruction.is_invalid())
}

/// Puts ours in place of each function, or of none: all are compared before the first is written.
///
/// # Safety
/// The title's image is mapped whole at `base` for `size` bytes and stays mapped; no thread runs its code yet. Each
/// address is a function with the signature of the title's that does what its callers rely on, for as long as the
/// process lives.
#[cfg(windows)]
pub(crate) unsafe fn replace_all(base: usize, size: usize, functions: &[(&Function, usize)]) -> Result<(), String> {
    for (function, _) in functions {
        // SAFETY: the caller's promise.
        if !unsafe { function.is_in(base, size) } {
            return Err(format!("{} at title+{:#x} is not the code expected", function.name, function.rva));
        }
    }
    for (n, (function, ours)) in functions.iter().enumerate() {
        // SAFETY: the caller's promise; the entry was compared.
        if let Err(why) = unsafe { crate::detour::replace(base + function.rva, function.entry, *ours) } {
            for (function, _) in &functions[..n] {
                let mut now = vec![0; function.entry.len()];
                let at = base + function.rva;
                // SAFETY: the bytes written just now go back; nothing runs yet.
                unsafe {
                    std::ptr::copy_nonoverlapping(at as *const u8, now.as_mut_ptr(), now.len());
                    let _ = crate::detour::patch(at, &now, function.entry);
                }
            }
            return Err(format!("{} at title+{:#x} not replaced: {why}", function.name, function.rva));
        }
    }
    Ok(())
}

/// Whether the switch `name` leaves ours on: they are, unless it says `0`.
pub(crate) fn wanted(name: &str) -> bool {
    std::env::var(name).ok().is_none_or(|value| value.trim() != "0")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_function_is_known_by_its_entry_and_its_end() {
        // push rsi; mov rax, [rcx+10h]; xor eax, eax; pop rsi; ret | int3
        let code = [0x56, 0x48, 0x8b, 0x41, 0x10, 0x31, 0xc0, 0x5e, 0xc3, 0xcc, 0xcc];
        let image = [&[0xcc; 7][..], &code].concat();
        let f = |entry, len| Function { name: "a function", rva: 7, entry, len };
        let is_in = |f: &Function, image: &[u8]| {
            // SAFETY: `image` is all there.
            unsafe { f.is_in(image.as_ptr() as usize, image.len()) }
        };
        assert!(is_in(&f(&[0x56, 0x48, 0x8b, 0x41, 0x10], Some(9)), &image));
        assert!(is_in(&f(&[0x56, 0x48, 0x8b, 0x41, 0x10], None), &image));
        assert!(!is_in(&f(&[0x57, 0x48, 0x8b, 0x41, 0x10], None), &image), "another entry");
        assert!(!is_in(&f(&[0x56, 0x48, 0x8b, 0x41, 0x10], Some(6)), &image), "inside an instruction");
        assert!(!is_in(&f(&[0x56, 0x48, 0x8b, 0x41, 0x10], Some(9)), &image[..15]), "nothing past the image is read");
    }
}
