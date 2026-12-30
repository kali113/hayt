//! Contains parts of HybridMac by bobaknabe, https://github.com/TheHandsomeShr3k/HybridMac
//! (changed for Hayt).
//!
//! mac: textures seen at a low angle take at least [`LEAST`] samples (always on).
//!
//! The title says for each sampler how many samples it may take where a surface is seen at a low angle, and asks for only 2
//! or 4 in many places: the road ahead gets soft early. Those get [`LEAST`]. A sampler that wants a single sample keeps it (its
//! texture is not meant to get sharper that way), and one that compares, or takes the smallest or largest texel, keeps its number.
//!
//! Every Apple GPU family can take as many (families 7 to 10). What it costs in the title is not measured on any.

/// The least samples of a sampler that filters by the angle: also the most Metal takes.
const LEAST: u32 = 16;

/// How many samples a sampler takes, from the filter of its `D3D12_SAMPLER_DESC` and the number it asks for.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn samples(filter: u32, asked: u32) -> u32 {
    const BY_ANGLE: u32 = 0x40;
    const REDUCTION: u32 = 0x180;
    let asked = asked.clamp(1, 16);
    if filter & BY_ANGLE == 0 {
        1
    } else if filter & REDUCTION != 0 || asked == 1 {
        asked
    } else {
        asked.max(LEAST)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_samplers_that_filter_by_the_angle_get_sixteen_and_no_others() {
        for (filter, asked, gets) in [
            (0x54, 2, 16),
            (0x55, 4, 16),
            (0x55, 16, 16),
            (0x55, 99, 16),
            // One sample is what it wants.
            (0x55, 1, 1),
            (0x55, 0, 1),
            // Compares, smallest, largest.
            (0xD5, 4, 4),
            (0x155, 2, 2),
            (0x1D5, 8, 8),
            // Not by the angle at all.
            (0x15, 8, 1),
            (0x95, 8, 1),
        ] {
            assert_eq!(samples(filter, asked), gets, "{filter:#x} {asked}");
        }
    }
}
