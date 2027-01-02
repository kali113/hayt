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
    use super::*;
    use hayt_metal_proto::texel;

    #[test]
    fn an_entry_says_what_the_slot_holds() {
        // Raw, structured and constant buffers: `{gpuVA, 0, length}`.
        assert_eq!(slot(&[0x1000, 0, 256]), Slot::Plain);
        // A texture: `{0, textureViewID, LOD clamp}`.
        assert_eq!(slot(&[0, 77, u64::from(0.0f32.to_bits())]), Slot::Plain);
        assert_eq!(slot(&[0, 77, u64::from((-1.5f32).to_bits())]), Slot::Plain);
        // A typed view with its texture buffer view, with and without a gap.
        assert_eq!(slot(&[0x1000, 77, texel::metadata(256, 0)]), Slot::Served);
        assert_eq!(slot(&[0x1000, 77, texel::metadata(256, 3)]), Slot::Served);
        // The unfinished typed entry: address and typed bit, no texture view.
        assert_eq!(slot(&[0x1000, 0, texel::metadata(256, 0)]), Slot::Unserved);
        assert_eq!(slot(&[0, 0, 0]), Slot::Empty);
    }

    #[test]
    fn a_view_that_needs_a_fold_is_unserved_unless_shaders_add_the_gap() {
        // The Mac side answered with a gap of 3 elements.
        assert_eq!(slot(&texel::entry(0x1000, 77, 3, 256, false)), Slot::Unserved);
        assert_eq!(slot(&texel::entry(0x1000, 77, 3, 256, true)), Slot::Served);
        // No gap: served either way; a refusal (resource 0) never is.
        assert_eq!(slot(&texel::entry(0x1000, 77, 0, 256, false)), Slot::Served);
        assert_eq!(slot(&texel::entry(0x1000, 0, 0, 256, true)), Slot::Unserved);
    }

    #[test]
    fn the_counters_say_what_cleared_and_what_stopped_a_bind() {
        let read = || -> Vec<u64> { BINDS.iter().chain(&BLOCKED).map(|c| c.load(Relaxed)).collect() };
        let before = read();
        format_bind(Ok(3), false);
        format_bind(Ok(0), true);
        format_bind(Err(FormatBlock::NotServed), false);
        format_bind(Err(FormatBlock::NoBuffer), true);
        let d: Vec<u64> = read().iter().zip(&before).map(|(a, b)| a - b).collect();
        // Tests run side by side and may add to the same counters: at least.
        assert!(d[0] >= 4 && d[1] >= 2 && d[2] >= 1 && d[3] >= 3);
        assert!(d[4 + FormatBlock::NotServed as usize] >= 1);
        assert!(d[4 + FormatBlock::NoBuffer as usize] >= 1);
        assert!(line().contains("a typed view with no texture buffer view"));
    }
}
