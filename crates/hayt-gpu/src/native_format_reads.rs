//! mac: the recorder's `format reads` reason (`HAYT_METAL_RECORD`), worked
//! out per bind instead of per shader (docs/metal/COMPATIBILITY.md, "Native
//! compatibility metrics"). Counting only: nothing here changes what runs.
//!
//! The reason used to be a static flag of the shader (`Translated::format`:
//! its console code has a buffer access with a format), so it stopped every
//! list with such a bind whether or not the Mac side served the typed views
//! the bind reads. With `HAYT_METAL_TYPED=1` each bind is checked slot by
//! slot: the buffer views its shader reads through tables, in the mirror of
//! the heap they lie in ([`slot`]). A typed view whose texture buffer view
//! the Mac side served (the entry names it; a view that needs a fold the
//! shaders do not add stays unfinished, `hayt_metal_proto::texel::entry`)
//! clears the reason for that bind; every other typed view keeps it, counted
//! by why ([`FormatBlock`]).
//!
//! What it does not know: which of a shader's buffer views its format
//! accesses read (the translator does not say, so every typed view in a
//! table the shader names must be served); views a shader reaches by
//! indexing the heap itself (counted apart, [`format_bind`]); and whether
//! the served view is resident in the native pass (typed views are not
//! declared with `UseTextures`).
//!
//! Plain std (the Windows glue is in `draw.rs`), so the rules' tests run
//! everywhere.

#![cfg_attr(not(windows), allow(dead_code))]


/// The typed-buffer bit of a buffer entry's metadata (the converter's
/// `kIRTypedBufferOffset`; `native_metal::mirror::TYPED_BUFFER`).
const TYPED_BUFFER: u64 = 1 << 63;
#[cfg(windows)]
const _: () = assert!(TYPED_BUFFER == crate::native_metal::mirror::TYPED_BUFFER);








#[cfg(test)]
mod tests {
    #[allow(unused_imports)]
    use std::sync::atomic::Ordering::Relaxed;
    use super::*;
    use hayt_metal_proto::texel;



}
