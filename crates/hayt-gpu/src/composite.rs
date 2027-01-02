//! Draws a presented overlay plane over the picture plane.
//!
//! The title can present a scene and a UI plane at different resolutions.
//! Hayt blends the other plane over the selected picture when
//! `HAYT_PRESENT_COMPOSITE=1`. The overlay uses straight alpha and
//! nearest-texel sampling in picture coordinates. `HAYT_PRESENT_MAX`
//! fits the final picture into the requested size, with or without an overlay.

use windows::Win32::Graphics::Direct3D12::*;

/// Whether the pass runs: `HAYT_PRESENT_COMPOSITE=1` or `=0` says so;
/// unset, on for a Series S, whose picture is plane 1 under a 1920x1080
/// overlay with the HUD: without the pass the window showed the overlay
/// alone, the world black. Also on, unset, with HDR10 output (`HAYT_HDR`):
/// the title then hands its UI in a plane of its own beside the HDR10 scene.
pub(crate) fn wanted() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let value = std::env::var("HAYT_PRESENT_COMPOSITE").ok();
        wanted_by(value.as_deref(), crate::console::current(), value.is_none() && crate::hdr::display_info().is_some())
    })
}

fn wanted_by(value: Option<&str>, console: crate::console::Console, hdr: bool) -> bool {
    match value {
        Some(v) => v == "1",
        None => console == crate::console::Console::SeriesS || hdr,
    }
}





/// The pass's pipeline and its shader-visible heap of three views
/// (picture, overlay, result). Presents run one at a time, under the
/// presenter's lock, and each waits for its list, so one heap serves all.
pub(crate) struct Compositor {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    heap: ID3D12DescriptorHeap,
    step: u32,
}





#[cfg(test)]
mod tests {
    use super::*;


    /// A copy location for `texture`'s first subresource.
    fn whole(texture: &ID3D12Resource) -> D3D12_TEXTURE_COPY_LOCATION {
        D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: 0,
            },
        }
    }







}

#[cfg(test)]
mod wanted_tests {
    use super::wanted_by;
    use crate::console::Console;

    #[test]
    fn on_by_default_on_series_s_only_and_the_switch_wins() {
        assert!(wanted_by(None, Console::SeriesS, false));
        assert!(!wanted_by(None, Console::SeriesX, false));
        assert!(wanted_by(Some("1"), Console::SeriesX, false));
        assert!(!wanted_by(Some("0"), Console::SeriesS, false));
    }

    #[test]
    fn on_by_default_with_hdr10_output_and_the_switch_still_wins() {
        assert!(wanted_by(None, Console::SeriesX, true));
        assert!(!wanted_by(Some("0"), Console::SeriesX, true));
    }
}
