//! What a library outside this crate records into a title's command list in place of a console call (the
//! FidelityFX upscaler's MetalFX stand-in).

use crate::object::Object;

/// Parameters for a native MetalFX temporal (or spatial) upscaling dispatch.
#[derive(Clone, Copy, Debug)]
pub struct TemporalUpscale {
    pub color: *const Object,
    pub depth: *const Object,
    pub motion: *const Object,
    pub exposure: *const Object,
    pub reactive: *const Object,
    pub output: *const Object,
    pub input_size: [u32; 2],
    pub output_size: [u32; 2],
    pub max_render: [u32; 2],
    pub jitter: [f32; 2],
    pub mv_scale: [f32; 2],
    pub pre_exposure: f32,
    pub sharpness: f32,
    pub near_plane: f32,
    pub far_plane: f32,
    pub fov_deg: f32,
    pub delta_time: f32,
    pub flags: u64,
}

/// Record a bilinear upscale on the active native Metal command list.
pub fn spatial_upscale(list: *const Object, src: *const Object, dst: *const Object, input: [u32; 2], output: [u32; 2]) -> bool {
    crate::metal::on() && crate::list::metal::spatial_upscale(list, src, dst, input, output)
}

/// Record a MetalFX temporal/spatial upscale on the active native Metal command list.
pub fn temporal_upscale(list: *const Object, desc: &TemporalUpscale) -> bool {
    crate::metal::on() && crate::list::metal::temporal_upscale(list, desc)
}

/// The title's vertical field of view in degrees, `f32` bits; 0 until its upscaler has been told one.
static FIELD_OF_VIEW: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Keeps the vertical field of view, in degrees, that the title gave its upscaler with a frame.
pub fn set_field_of_view(degrees: f32) {
    FIELD_OF_VIEW.store(degrees.to_bits(), std::sync::atomic::Ordering::Relaxed);
}

/// The vertical field of view, in degrees, that the title last gave its upscaler; `None` before the first.
pub fn field_of_view() -> Option<f32> {
    let bits = FIELD_OF_VIEW.load(std::sync::atomic::Ordering::Relaxed);
    (bits != 0).then(|| f32::from_bits(bits))
}
