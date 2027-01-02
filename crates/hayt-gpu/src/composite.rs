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
    use crate::host::transition;

    /// A buffer of `len` bytes in `heap`, in `state`.
    fn buffer(heap: D3D12_HEAP_TYPE, len: u64, state: D3D12_RESOURCE_STATES) -> ID3D12Resource {
        let device = &crate::host::host().unwrap().device;
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: plain creation.
        unsafe {
            device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: heap,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: len,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC {
                            Count: 1,
                            Quality: 0,
                        },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        ..Default::default()
                    },
                    state,
                    None,
                    &mut buffer,
                )
                .unwrap();
        }
        buffer.unwrap()
    }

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

    /// A copy location for 8-bit RGBA rows at a 256-byte pitch in `buffer`.
    fn rows(buffer: &ID3D12Resource, width: u32, height: u32) -> D3D12_TEXTURE_COPY_LOCATION {
        D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        Width: width,
                        Height: height,
                        Depth: 1,
                        RowPitch: (width * 4).next_multiple_of(256),
                    },
                },
            },
        }
    }

    /// An 8-bit RGBA texture of `width` x `height` holding `texels`, left
    /// in the non-pixel shader resource state; its upload buffer is kept.
    fn texture(
        width: u32,
        height: u32,
        texels: &[[u8; 4]],
        list: &ID3D12GraphicsCommandList,
        keep: &mut Vec<ID3D12Resource>,
    ) -> ID3D12Resource {
        let device = &crate::host::host().unwrap().device;
        let texture =
            result_texture(device, width.into(), height, DXGI_FORMAT_R8G8B8A8_UNORM).unwrap();
        let upload = buffer(
            D3D12_HEAP_TYPE_UPLOAD,
            u64::from((width * 4).next_multiple_of(256)) * u64::from(height),
            D3D12_RESOURCE_STATE_GENERIC_READ,
        );
        let mut data: *mut std::ffi::c_void = std::ptr::null_mut();
        // SAFETY: a mapped upload buffer written in bounds; an open list and
        // copy locations naming live resources.
        unsafe {
            upload.Map(0, None, Some(&mut data)).unwrap();
            for y in 0..height {
                for x in 0..width {
                    let at = data.cast::<u8>().add((y * (width * 4).next_multiple_of(256) + x * 4) as usize);
                    std::ptr::copy_nonoverlapping(texels[(y * width + x) as usize].as_ptr(), at, 4);
                }
            }
            list.ResourceBarrier(&[transition(
                &texture,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )]);
            list.CopyTextureRegion(
                &whole(&texture),
                0,
                0,
                0,
                &rows(&upload, width, height),
                None,
            );
            list.ResourceBarrier(&[transition(
                &texture,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            )]);
        }
        keep.push(upload);
        texture
    }

    #[test]
    fn the_presentation_cap_preserves_aspect_and_never_enlarges() {
        let cap = (1280, 720);
        assert_eq!(fit_output(1920, 1080, cap), cap);
        assert_eq!(fit_output(3840, 2160, cap), cap);
        assert_eq!(fit_output(1024, 768, cap), (960, 720));
        assert_eq!(fit_output(2560, 1080, cap), (1280, 540));
        assert_eq!(fit_output(640, 360, cap), (640, 360));
        assert_eq!(fit_output(1, 1440, cap), (1, 720));
    }

    #[test]
    fn the_720p_output_samples_the_whole_picture_and_overlay() {
        check_presented_pixels((1280, 720), (1280, 720));
    }

    #[test]
    fn different_client_aspects_center_the_picture_and_overlay_inside_black_bars() {
        check_presented_pixels((960, 720), (960, 540));
        check_presented_pixels((1280, 540), (960, 540));
    }

    fn check_presented_pixels((w, h): (u32, u32), (image_w, image_h): (u32, u32)) {
        let Some(host) = crate::host::host() else { return };
        let format = DXGI_FORMAT_R8G8B8A8_UNORM;
        let compositor = Compositor::new(&host.device).unwrap();
        let left = (w - image_w) / 2;
        let top = (h - image_h) / 2;
        let stride = (w * 4).next_multiple_of(256);
        let picture_pixel = |x: u32, y: u32| [x as u8, y as u8, 37, 77];
        let overlay_pixel = |x: u32, y: u32| [21, x as u8, y as u8, if (x + y).is_multiple_of(3) { 255 } else { 0 }];
        let upload = host.new_list().unwrap();
        let mut keep = Vec::new();
        let picture = texture(1920, 1080, &(0..1920 * 1080).map(|n| picture_pixel(n % 1920, n / 1920)).collect::<Vec<_>>(), &upload.list, &mut keep);
        let overlay = texture(3840, 2160, &(0..3840 * 2160).map(|n| overlay_pixel(n % 3840, n / 3840)).collect::<Vec<_>>(), &upload.list, &mut keep);
        upload.close();
        host.execute(&[&upload]);
        for blend in [false, true] {
            let run = host.new_list().unwrap();
            let result = result_texture(&host.device, u64::from(w), h, format).unwrap();
            compositor.record(&host.device, &run.list, (&picture, format),
                blend.then_some((&overlay, format)), &result, format);
            let back = buffer(D3D12_HEAP_TYPE_READBACK, u64::from(stride) * u64::from(h), D3D12_RESOURCE_STATE_COPY_DEST);
            // SAFETY: live resources and a destination covering the full output.
            unsafe {
                run.list.ResourceBarrier(&[transition(&result, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                run.list.CopyTextureRegion(&rows(&back, w, h), 0, 0, 0, &whole(&result), None);
            }
            run.close();
            host.execute(&[&run]);
            let mut data = std::ptr::null_mut();
            // SAFETY: the copy finished and the buffer stays mapped through the checks.
            unsafe { back.Map(0, None, Some(&mut data)) }.unwrap();
            for y in 0..h {
                for x in 0..w {
                    let mut expected = [0, 0, 0, 255];
                    if (left..left + image_w).contains(&x) && (top..top + image_h).contains(&y) {
                        let sx = (2 * (x - left) + 1) * 1920 / (2 * image_w);
                        let sy = (2 * (y - top) + 1) * 1080 / (2 * image_h);
                        expected = picture_pixel(sx, sy);
                        if blend {
                            let overlay = overlay_pixel(sx * 2, sy * 2);
                            if overlay[3] == 255 { expected = overlay; }
                            expected[3] = 255;
                        }
                    }
                    // SAFETY: x and y are inside the mapped output footprint.
                    let actual = unsafe { *data.cast::<[u8; 4]>().add((y * stride / 4 + x) as usize) };
                    assert_eq!(actual, expected, "pixel {x},{y}, overlay {blend}");
                }
            }
            // SAFETY: this test owns the finished readback.
            unsafe { back.Unmap(0, None) };
        }
        eprintln!("verified {image_w}x{image_h} image on {w}x{h} output with and without the overlay");
    }

    /// A 4x4 red picture under a 2x2 overlay whose top-left texel is opaque
    /// green, top-right half-transparent blue and the rest clear: each
    /// overlay texel covers a 2x2 block of the picture.
    #[test]
    fn the_overlay_is_blended_over_the_picture() {
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let device = &host.device;
        let compositor = Compositor::new(device).expect("the pass compiles");
        let run = host.new_list().unwrap();
        let list = &run.list;
        let mut keep = Vec::new();
        let picture = texture(4, 4, &[[255, 0, 0, 255]; 16], list, &mut keep);
        let clear = [9, 9, 9, 0];
        let overlay = texture(
            2,
            2,
            &[[0, 255, 0, 255], [0, 0, 255, 128], clear, clear],
            list,
            &mut keep,
        );
        let format = DXGI_FORMAT_R8G8B8A8_UNORM;
        let result = result_texture(device, 4, 4, format).unwrap();
        compositor.record(
            device,
            list,
            (&picture, format),
            Some((&overlay, format)),
            &result,
            format,
        );
        let back = buffer(
            D3D12_HEAP_TYPE_READBACK,
            256 * 4,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        // SAFETY: an open list and live resources.
        unsafe {
            list.ResourceBarrier(&[transition(
                &result,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            list.CopyTextureRegion(&rows(&back, 4, 4), 0, 0, 0, &whole(&result), None);
        }
        run.close();
        host.execute(&[&run]);
        let mut data: *mut std::ffi::c_void = std::ptr::null_mut();
        // SAFETY: a finished readback buffer.
        unsafe { back.Map(0, None, Some(&mut data)) }.unwrap();
        // SAFETY: inside the mapped buffer: 4 rows at a 256-byte pitch.
        let texel = |x: usize, y: usize| unsafe { *data.cast::<[u8; 4]>().add(y * 64 + x) };
        for (x, y) in [(0, 0), (1, 1)] {
            assert_eq!(
                texel(x, y),
                [0, 255, 0, 255],
                "opaque overlay at ({x}, {y})"
            );
        }
        let half = texel(3, 0);
        assert!(
            half[0].abs_diff(127) <= 1 && half[1] == 0 && half[2].abs_diff(128) <= 1,
            "half blue over red: {half:?}"
        );
        for (x, y) in [(0, 2), (3, 3)] {
            assert_eq!(texel(x, y), [255, 0, 0, 255], "clear overlay at ({x}, {y})");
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
