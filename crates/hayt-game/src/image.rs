//! What the byte-patched modules share: reading the mapped title and the switch that turns one off.

/// Whether the bytes at `base + rva` are `expected`. Every place a hook relies on is compared before anything is
/// written, so another build is left as it is.
#[cfg(windows)]
pub(crate) fn matches(base: usize, rva: usize, expected: &[u8]) -> bool {
    // SAFETY: inside the mapped title image.
    unsafe { std::slice::from_raw_parts((base + rva) as *const u8, expected.len()) == expected }
}

/// On unless `name` is `0`, `off`, `false` or `no`.
pub(crate) fn wanted(name: &str) -> bool {
    !matches!(std::env::var(name).ok().as_deref().map(str::trim), Some("0" | "off" | "false" | "no"))
}

/// Makes the five-byte jump at `target` (the bytes `old`: `E9` and a 32-bit displacement) go to `hook` instead.
///
/// # Safety
/// As `hayt_loader::detour::call_site`; `hook` takes what the function the jump named takes.
#[cfg(windows)]
pub(crate) unsafe fn jmp_site(target: usize, old: &[u8; 5], hook: usize) -> Result<(), hayt_loader::detour::DetourError> {
    // `jmp [rip+0]` with the address behind it, reached by the title's own five bytes.
    let mut stub = [0u8; 14];
    stub[..6].copy_from_slice(&[0xFF, 0x25, 0, 0, 0, 0]);
    stub[6..].copy_from_slice(&(hook as u64).to_le_bytes());
    // SAFETY: the caller's promise.
    unsafe { hayt_loader::detour::jump_stub(target, old, &stub) }
}
