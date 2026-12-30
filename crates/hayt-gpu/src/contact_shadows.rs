//! Ray-traced contact shadows (`HAYT_CONTACT_SHADOWS`): on with hardware rays (`HAYT_METAL_RT`) unless `0`.
//!
//! Right after the title's program that resolves the indirect diffuse light, two short rays a texel are traced
//! against the title's own near top-level structure, and the light is darkened where they hit something close:
//! under cars, at the foot of walls and posts, between objects. Before that program runs again the light is put
//! back as it was, so that a history the program reads holds no shadow and none adds up over frames.
//!
//! The method and the title's places are Tequila's standalone ray-traced ambient occlusion
//! (https://github.com/recompdev/tequila, GPL-3.0-or-later; see NOTICE; `engine/pt/sites.rs`,
//! `engine/pt/scene_hook.rs`, `render/pt/camera.rs`, `shaders/pt/pt_standalone_ao.hlsl`), which has them from
//! larp-more-better. Changed for Hayt. **Not run in the game.**
//!
//! What it assumes, none of it seen in a run here: the first of the title's two viewports is the main one; the
//! top level is relative to the camera with the world's axes, as Tequila traces it; the upscaler's jitter is
//! left out (half a texel at most); and the resolve's light is what the lighting after it reads.

use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
use windows_sys::Win32::System::Threading::GetCurrentProcess;

use crate::metal::texture::MetalTexture;

/// The supported build's main scene pointer and viewports, and an instruction that addresses each.
const MAIN_SCENE: usize = 0x852_7DC8;
const VIEWPORTS: usize = 0xA94_BBB0;
const GUARDS: [(usize, [u8; 7]); 2] = [
    (0x27_FED6, [0x48, 0x8B, 0x0D, 0xEB, 0x7E, 0x2A, 0x08]),
    (0x4F9_046C, [0x4C, 0x8D, 0x35, 0x3D, 0xB7, 0x9B, 0x05]),
];
/// Of a viewport: its camera's matrix (four rows), and near, far, field of view in degrees and aspect.
const CAMERA_MATRIX: usize = 0xC0;
const CAMERA_LENS: usize = 0x6D0;
/// Of the scene: its builds, each of 0x70 bytes with its top level's address at 0x18, and how many there are.
const SCENE_COUNT: usize = 0x10C;
const SCENE_BUILDS: usize = 0x18;
const BUILD_TOP: usize = 0x18;

/// The rays' length in metres, how dark a fully enclosed texel gets, and the instances they see: Tequila's.
const RADIUS: f32 = 1.5;
const STRENGTH: f32 = 0.7;
const MASK: u32 = 0xDA;

pub(crate) static TITLE: AtomicUsize = AtomicUsize::new(0);
static FRAME: AtomicU32 = AtomicU32::new(0);
/// The light image that holds shadows now, to be put back.
static SHADED: Mutex<Option<Arc<MetalTexture>>> = Mutex::new(None);

/// Whether the pass runs: hardware rays, and not switched off.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let off = std::env::var("HAYT_CONTACT_SHADOWS").is_ok_and(|v| matches!(v.trim(), "0" | "off" | "false" | "no"));
        !off && crate::mac_switches::metal_rt()
    })
}

/// Tells the pass where the title is mapped. Another build's bytes leave it out.
///
/// # Safety
/// `base` is the mapped title image, which stays mapped.
pub unsafe fn title_at(base: usize) {
    if !on() {
        return;
    }
    let known = GUARDS.iter().all(|(rva, code)| read::<[u8; 7]>(base + rva) == Some(*code));
    if known {
        TITLE.store(base, Ordering::Release);
        println!("contact shadows on (ray traced; HAYT_CONTACT_SHADOWS=0 leaves them out)");
    } else {
        println!("contact shadows left out: other code than the build they were written for");
    }
}

/// A value of this process, or `None` where nothing is mapped: the title's pointers are read from another thread.
pub(crate) fn read<T: Copy>(at: usize) -> Option<T> {
    let mut value = std::mem::MaybeUninit::<T>::uninit();
    let mut got = 0;
    // SAFETY: the kernel checks the source; the destination is as large as is asked for.
    let ok = unsafe {
        ReadProcessMemory(GetCurrentProcess(), at as *const _, value.as_mut_ptr().cast(), size_of::<T>(), &mut got)
    };
    // SAFETY: every byte was written; the callers' types take any bytes.
    (ok != 0 && got == size_of::<T>()).then(|| unsafe { value.assume_init() })
}

/// What the kernel needs of the camera: the ray through a pixel and the depth's two numbers.
#[derive(Debug)]
pub(crate) struct Lens {
    rays: [[f32; 3]; 3],
    depth_num: f32,
    depth_add: f32,
}

/// Of the title's camera: `matrix`'s first three rows are its right, up and backward axes in the world; depth is
/// reversed (1 at `near`, 0 at `far`). `None` for anything that is no camera.
fn lens(matrix: [[f32; 4]; 4], [a, b, fov_degrees, aspect]: [f32; 4]) -> Option<Lens> {
    let (near, far) = (a.min(b), a.max(b));
    let half = fov_degrees.to_radians() * 0.5;
    if !(near > 0.0 && far > near && (0.01..1.55).contains(&half) && (0.1..10.0).contains(&aspect)) {
        return None;
    }
    for i in 0..3 {
        for j in 0..=i {
            let dot: f32 = (0..3).map(|k| matrix[i][k] * matrix[j][k]).sum();
            let off = (dot - f32::from(u8::from(i == j))).abs();
            if off.is_nan() || off > 0.02 {
                return None;
            }
        }
    }
    let up = half.tan();
    let row = |i: usize, by: f32| std::array::from_fn(|k| matrix[i][k] * by);
    let endless = far >= 1e30;
    let depth_add = if endless { 0.0 } else { near / (far - near) };
    Some(Lens {
        rays: [row(0, up * aspect), row(1, up), row(2, -1.0)],
        depth_num: if endless { near } else { far * depth_add },
        depth_add,
    })
}

/// The camera of the first viewport and the near top level's address.
pub(crate) fn view() -> Option<(Lens, u64)> {
    let base = TITLE.load(Ordering::Acquire);
    if base == 0 {
        return None;
    }
    let camera = base + VIEWPORTS;
    let lens = lens(read(camera + CAMERA_MATRIX)?, read(camera + CAMERA_LENS)?)?;
    let scene: usize = read(base + MAIN_SCENE).filter(|s| *s != 0)?;
    if !(1..=64).contains(&read::<u32>(scene + SCENE_COUNT)?) {
        return None;
    }
    let builds: usize = read(scene + SCENE_BUILDS).filter(|b| *b != 0)?;
    let top: u64 = read(builds + BUILD_TOP).filter(|t| *t != 0)?;
    Some((lens, top))
}

/// The kernel's `Contact`, which ends in the address of the structure's header.
pub(crate) fn constants(lens: &Lens, size: [u32; 2], frame: u32, scene: u64, to_sun: [f32; 3]) -> [u8; 88] {
    let mut bytes = [0u8; 88];
    let mut at = 0;
    let mut put = |word: u32| {
        bytes[at..at + 4].copy_from_slice(&word.to_le_bytes());
        at += 4;
    };
    // The sun's direction rides in the fourth places (`sun_trace` alone reads them).
    for (ray, sun) in lens.rays.iter().zip(to_sun) {
        ray.iter().chain([&sun]).for_each(|v| put(v.to_bits()));
    }
    [lens.depth_num, lens.depth_add, RADIUS, STRENGTH].iter().for_each(|v| put(v.to_bits()));
    [size[0], size[1], frame, MASK].into_iter().for_each(&mut put);
    put(scene as u32);
    put((scene >> 32) as u32);
    bytes
}

/// The `R32Uint` view of the light image, if it is one the kernel can write.
fn light_view(light: &MetalTexture) -> Option<crate::metal::Handle> {
    use crate::metal::format::{self, mtl};
    use crate::metal::texture::kind;
    if (light.kind != kind::TWO && light.kind != kind::TWO_ARRAY) || !format::view_compatible(light.format, mtl::R32_UINT) {
        return None;
    }
    light.view((mtl::R32_UINT, kind::TWO, 0, 1, 0, 1, 0)).map(|v| v.handle)
}

pub(crate) fn groups(size: [u32; 2]) -> [u32; 3] {
    [size[0].div_ceil(8), size[1].div_ceil(8), 1]
}

/// Before the resolve runs: the light of the last frame as it was, without its shadows.
pub(crate) fn restore(stream: &mut crate::metal::Stream, keep: &mut Vec<Arc<MetalTexture>>) {
    let Some(light) = SHADED.lock().unwrap_or_else(|e| e.into_inner()).take() else { return };
    let Some(view) = light_view(&light) else { return };
    let lens = Lens { rays: [[0.0; 3]; 3], depth_num: 0.0, depth_add: 0.0 };
    let size = [light.width, light.height];
    stream.ambient(9, view, 0, 0, groups(size), &constants(&lens, size, 0, 0, [0.0; 3]));
    keep.push(light);
}

/// After the resolve: traces and darkens `light`, whose depth image is `depth`. Gives the structure to be kept
/// until the list has run.
pub(crate) fn shade(
    stream: &mut crate::metal::Stream,
    keep: &mut Vec<Arc<MetalTexture>>,
    light: *const crate::object::Object,
    depth: *const crate::object::Object,
) -> Option<crate::metal::rt::Kept> {
    use crate::metal::texture::kind;
    let (lens, top) = view()?;
    let light = crate::metal::texture::texture(light)?;
    let depth = crate::metal::texture::texture(depth)
        .filter(|d| crate::metal::format::has_depth(d.format) && (d.width, d.height) == (light.width, light.height))?;
    let view = light_view(&light)?;
    let depth_view = depth.view((depth.format, kind::TWO, 0, 1, 0, 1, 0))?.handle;
    // A structure that is not built yet has no header of its own: nothing is traced for it.
    let (header, _, held) = crate::metal::rt::traced(Some(top), 0, false)?;
    let held = held?;
    let size = [light.width, light.height];
    let frame = FRAME.fetch_add(1, Ordering::Relaxed);
    stream.ambient(8, view, depth_view, 0, groups(size), &constants(&lens, size, frame, header, [0.0; 3]));
    *SHADED.lock().unwrap_or_else(|e| e.into_inner()) = Some(light.clone());
    keep.push(light);
    keep.push(depth);
    static LOGGED: std::sync::Once = std::sync::Once::new();
    LOGGED.call_once(|| tracing::info!(?size, "contact shadows: first frame traced"));
    Some(held)
}

#[cfg(test)]
mod tests {
    use super::*;

    const LEVEL: [[f32; 4]; 4] = [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, -1.0, 0.0, 0.0], [9.0, 9.0, 9.0, 1.0]];

    #[test]
    fn a_camera_gives_the_depth_back() {
        for (a, b) in [(0.1f32, 1000.0f32), (1000.0, 0.1), (0.1, 1e31)] {
            let lens = lens(LEVEL, [a, b, 60.0, 16.0 / 9.0]).unwrap();
            let z = |d: f32| lens.depth_num / (d + lens.depth_add);
            assert!((z(1.0) - 0.1).abs() < 1e-3, "{a} {b}");
        }
        // Looking along the world's +y: the third axis points back.
        let lens = lens(LEVEL, [0.1, 1000.0, 90.0, 2.0]).unwrap();
        assert_eq!(lens.rays[2], [0.0, 1.0, 0.0]);
        assert!((lens.rays[0][0] - 2.0).abs() < 1e-5 && (lens.rays[1][2] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn what_is_no_camera_is_refused() {
        let mut skew = LEVEL;
        skew[0][1] = 0.5;
        assert!(lens(skew, [0.1, 1000.0, 60.0, 1.7]).is_none());
        assert!(lens([[0.0; 4]; 4], [0.1, 1000.0, 60.0, 1.7]).is_none());
        for nothing in [[0.0, 1000.0, 60.0, 1.7], [0.1, 0.1, 60.0, 1.7], [0.1, 1000.0, 0.0, 1.7], [0.1, 1000.0, f32::NAN, 1.7]] {
            assert!(lens(LEVEL, nothing).is_none());
        }
    }

    #[test]
    fn the_constants_end_in_the_header_s_address() {
        let lens = lens(LEVEL, [0.1, 1000.0, 60.0, 1.7]).unwrap();
        let bytes = constants(&lens, [640, 360], 7, 0x1122_3344_5566_7788, [0.0, 0.0, 1.0]);
        assert_eq!(bytes[64..68], 640u32.to_le_bytes());
        assert_eq!(bytes[80..], 0x1122_3344_5566_7788u64.to_le_bytes());
    }
}
