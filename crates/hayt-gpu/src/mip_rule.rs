//! Which textures `HAYT_METAL_TEX_MIP_DROP` takes the finest mip levels from, by their shape and format alone.
//! Plain std, so its tests run everywhere.

/// `DXGI_FORMAT_BC3_TYPELESS`, `_UNORM` and `_UNORM_SRGB`.
const BC3: std::ops::RangeInclusive<u32> = 76..=78;

/// How many of its `mips` levels a plain sampled 2D texture leaves out when `n` are asked for: none under 1024
/// texels, and at least 4 levels stay. Each level dropped takes 3/4 of its memory.
///
/// BC3 textures of 1024 texels keep every level: the title copies a person's skin together from parts in such
/// ones, and a texture made again when a copy names a level left out has lost what earlier copies put in the
/// others (`list::metal::texture_at`), which shows as coloured noise on the skin.
pub(crate) fn left_out(n: u32, width: u64, height: u32, format: u32, mips: u32) -> u32 {
    let size = width.max(u64::from(height));
    if size < 1024 || (size == 1024 && BC3.contains(&format)) {
        return 0;
    }
    n.min(mips.saturating_sub(4))
}

#[cfg(test)]
mod tests {
    use super::left_out;

    #[test]
    fn bc3_textures_up_to_1024_keep_every_level() {
        for n in 1..=3 {
            for format in 76..=78 {
                assert_eq!(left_out(n, 1024, 1024, format, 11), 0);
                assert_eq!(left_out(n, 1024, 512, format, 11), 0);
                assert_eq!(left_out(n, 512, 1024, format, 11), 0);
                assert_eq!(left_out(n, 2048, 1024, format, 12), n, "larger ones still drop");
            }
            // BC2, BC4, BC7 and a plain format, as before.
            for format in [75, 79, 98, 28] {
                assert_eq!(left_out(n, 1024, 1024, format, 11), n);
            }
        }
    }

    #[test]
    fn small_textures_and_the_last_four_levels_stay() {
        assert_eq!(left_out(3, 512, 512, 98, 10), 0);
        assert_eq!(left_out(3, 2048, 2048, 98, 6), 2);
        assert_eq!(left_out(1, 2048, 2048, 98, 1), 0);
        assert_eq!(left_out(0, 4096, 4096, 98, 13), 0);
    }
}
