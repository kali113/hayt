//! Scales the constant depth bias of draws targeting the console's 16-bit
//! depth-with-stencil format (DXGI format 118), which [`crate::resource::pc_format`]
//! emulates with 32-bit float depth with stencil (format 20).
//!
//! A constant depth bias counts in minimum representable steps of the depth
//! format: `1 / 65536` for 16-bit UNORM, versus `2^(exponent(z) - 23)` for
//! 32-bit float depth. Passing the console's bias through unchanged shrinks
//! the offset by at least 256×, causing shadow acne/stripes.
//!
//! Scaling by [`FACTOR`] (256) matches the console exactly for `z ∈ [0.5, 1.0)`
//! and scales proportionally below 0.5, never exceeding the console's offset
//! anywhere below depth 1.0. Slope-scaled bias and clamp are already in depth
//! units and are left untouched.

use super::host::GraphicsState;

/// Steps of 32-bit float depth in `[0.5, 1.0)` per step of 16-bit UNORM depth.
pub(super) const FACTOR: i32 = 256;

/// Scales a console constant depth bias for 32-bit float depth emulation.
pub(super) fn scaled(bias: i32) -> i32 {
    bias.saturating_mul(FACTOR)
}

/// Applies [`scaled`] once the full pipeline state stream has been read
/// (rasterizer state and depth format may appear in either order).
pub(super) fn apply(graphics: &mut GraphicsState) {
    if !graphics.d16_stencil || graphics.rasterizer.DepthBias == 0 {
        return;
    }
    graphics.rasterizer.DepthBias = scaled(graphics.rasterizer.DepthBias);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn float_step(z: f32) -> f64 {
        let exponent = (z.to_bits() >> 23 & 0xFF) as i32 - 127;
        2f64.powi(exponent - 23)
    }

    #[test]
    fn offset_matches_console_from_half_depth_up() {
        for bias in [1, 5, -3, 100, -2000] {
            let console = f64::from(bias) / 65536.0;
            let host = |b: i32, z: f32| f64::from(b) * float_step(z);
            for z in [0.5, 0.6, 0.75, 0.999_999_94] {
                assert_eq!(host(bias, z), console / 256.0);
                assert_eq!(host(scaled(bias), z), console);
            }
            for (z, part) in [(0.25, 2.0), (0.49, 2.0), (0.125, 4.0), (0.01, 64.0)] {
                assert_eq!(host(scaled(bias), z), console / part);
            }
        }
    }

    #[test]
    fn extreme_bias_saturates() {
        assert_eq!(scaled(i32::MAX / 2), i32::MAX);
        assert_eq!(scaled(i32::MIN / 2), i32::MIN);
        assert_eq!(scaled(0), 0);
    }

    #[test]
    fn only_d16_stencil_scales_bias_in_either_stream_order() {
        use windows::Win32::Graphics::Direct3D12::D3D12_RASTERIZER_DESC;
        #[repr(C, align(8))]
        struct Raster(u32, D3D12_RASTERIZER_DESC);
        #[repr(C, align(8))]
        struct Format(u32, u32);
        let raster = Raster(
            10,
            D3D12_RASTERIZER_DESC {
                DepthBias: -7,
                SlopeScaledDepthBias: -2.0,
                ..Default::default()
            },
        );
        for (format, d16) in [(118, true), (55, false), (20, false), (40, false), (0, false)] {
            let depth = Format(16, format);
            for raster_first in [true, false] {
                let mut g = GraphicsState::default();
                // SAFETY: aligned subobjects matching the stream records.
                unsafe {
                    if raster_first {
                        g.read(10, std::ptr::from_ref(&raster).cast());
                    }
                    g.read(16, std::ptr::from_ref(&depth).cast());
                    if !raster_first {
                        g.read(10, std::ptr::from_ref(&raster).cast());
                    }
                }
                assert_eq!(g.d16_stencil, d16, "format {format}");
                apply(&mut g);
                let want = if d16 { -7 * FACTOR } else { -7 };
                assert_eq!(g.rasterizer.DepthBias, want, "format {format}");
                assert_eq!(g.rasterizer.SlopeScaledDepthBias, -2.0);
            }
        }
    }
}
