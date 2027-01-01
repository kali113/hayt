//! Standalone Metal copy-back regression. Run the Windows test executable with
//! the Metal bridge and HAYT_GPU=metal. No title files needed.
#![cfg(windows)]

use std::ffi::c_void;
use std::ptr::null;
use std::time::{Duration, Instant};

use hayt_formats::texture::{Desc, Layout, Swizzle};
use hayt_gpu::object::{HRESULT, Iid, Object, S_OK, guid};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};
use windows::core::Interface;

type This = *const Object;

fn slot<F: Copy>(object: This, index: usize) -> F {
    // SAFETY: the device creates console interfaces. The caller names a slot
    // and its corresponding function signature below.
    unsafe {
        let table = object.cast::<*const *const ()>().read();
        std::mem::transmute_copy(&table.add(index).read())
    }
}

#[test]
fn metal_water_clears_land_before_fence() {
    if std::env::var("HAYT_GPU").as_deref() != Ok("metal") {
        eprintln!("SKIPPED metal_water_clears_land_before_fence: set HAYT_GPU=metal with a Metal bridge");
        return;
    }
    let _ = tracing_subscriber::fmt().with_ansi(false).with_max_level(tracing::Level::INFO).try_init();
    // The copy-back is a run's default (`run_config`'s engine baseline), which a test process
    // does not load.
    // SAFETY: before the device, so before any thread of Hayt's reads the environment; the
    // binary's other test is ignored.
    unsafe { std::env::set_var("HAYT_WATER_XOR", "1") };
    hayt_core::title_defaults::give(hayt_core::title_defaults::built_in());
    let mut device = null();
    assert_eq!(
        hayt_gpu::device::create(null(), &hayt_gpu::device::CHECKED_VERSION, &hayt_gpu::device::IID, &mut device),
        S_OK
    );
    // SAFETY: these methods share the PC ABI and slot numbers with Hayt's device.
    let device = unsafe { ID3D12Device::from_raw(device.cast_mut().cast()) };
    let device_ptr: This = device.as_raw().cast();
    let queue: ID3D12CommandQueue = unsafe { device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()) }.unwrap();
    let fence: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
    let allocator: ID3D12CommandAllocator = unsafe { device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }.unwrap();
    let list_iid = guid(0x5b160d0f, 0xac1b, 0x4185, [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55]);
    let create_list = slot::<extern "system" fn(This, u32, u32, This, This, *const Iid, *mut This) -> HRESULT>(device_ptr, 12);
    let create_rtv = slot::<extern "system" fn(This, This, *const [u32; 6], u64)>(device_ptr, 20);
    let create_uav = slot::<extern "system" fn(This, This, This, *const [u32; 10], u64)>(device_ptr, 19);
    let new_list = || {
        let mut list = null();
        assert_eq!(create_list(device_ptr, 0, 0, allocator.as_raw().cast(), null(), &list_iid, &mut list), S_OK);
        list
    };
    let release = |list| assert_eq!(slot::<extern "system" fn(This) -> u32>(list, 2)(list), 0);
    let close = |list| assert_eq!(slot::<extern "system" fn(This) -> HRESULT>(list, 9)(list), S_OK);
    let submit = |lists: &[This], signal| {
        let queue_ptr = queue.as_raw().cast();
        slot::<extern "system" fn(This, u32, *const This)>(queue_ptr, 10)(queue_ptr, lists.len() as u32, lists.as_ptr());
        // SAFETY: live queue and fence, with their standard D3D12 slots.
        unsafe { queue.Signal(&fence, signal) }.unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while unsafe { fence.GetCompletedValue() } < signal && Instant::now() < deadline {
            std::thread::yield_now();
        }
        assert_eq!(unsafe { fence.GetCompletedValue() }, signal);
    };

    for (trial, (width, height, format, expected)) in [
        (256, 256, 61, &[128][..]),
        (64, 64, 50, &[128, 93]),
        (2048, 128, 62, &[128]),
        (4096, 64, 62, &[128]),
        (4096, 64, 57, &[128, 0x12]),
    ].into_iter().enumerate() {
        let swizzle = match format {
            61 => Swizzle::SW_64KB_R_X,
            50 => Swizzle::LINEAR,
            _ => Swizzle::SW_4KB_S,
        };
        let layout = Layout::new(&Desc {
            width: width as u32, height, element_bytes: expected.len() as u32, swizzle, ..water_xor::WATER_FLOW
        }).unwrap();
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: width,
            Height: height,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT(format),
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT((0x100 | swizzle.0) as i32),
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let mut image: Option<ID3D12Resource> = None;
        // SAFETY: the descriptions are initialized. Hayt maps committed texture memory as on the console.
        unsafe { device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut image) }.unwrap();
        let image = image.unwrap();
        let size = layout.size as usize;
        let mut mapping = std::ptr::null_mut();
        unsafe { image.Map(0, None, Some(&mut mapping)) }.unwrap();
        let mapping = mapping.cast::<u8>();
        unsafe { std::ptr::write_bytes(mapping, 0xcd, size) };
        if format == 61 {
            assert_eq!(mapping as usize % 65536, 0);
        }

        let resource = image.as_raw().cast();
        let mut rtv = [0u64; 14];
        let mut uav = [0u64; 14];
        let rtv = rtv.as_mut_ptr() as u64;
        let uav = uav.as_mut_ptr() as u64;
        create_rtv(device_ptr, resource, null(), rtv);
        create_uav(device_ptr, resource, null(), null(), uav);
        type ClearRtv = extern "system" fn(This, u64, *const [f32; 4], u32, *const c_void);
        type ClearUav = extern "system" fn(This, u64, u64, This, *const [u32; 4], u32, *const c_void);
        let lists = [false, true].map(|last| {
            let list = new_list();
            if last && format != 61 {
                let words = match format {
                    50 => [128, 93, 0, 0],
                    57 => [0x1280, 0, 0, 0],
                    _ => [128, 0, 0, 0],
                };
                slot::<ClearUav>(list, 53)(list, 0, uav, resource, &words, 0, null());
            } else {
                let color = [if last { 128.0 / 255.0 } else { 0.0 }, 0.0, 0.0, 0.0];
                slot::<ClearRtv>(list, 52)(list, rtv, &color, 0, null());
            }
            close(list);
            list
        });
        let signal = 2 * trial as u64 + 1;
        submit(&lists, signal);
        // SAFETY: the fence covers both lists and their CPU writes to the live resource.
        let landed = unsafe { std::slice::from_raw_parts(mapping, size) };
        if format == 61 {
            assert!(landed.iter().all(|&texel| texel == 128));
        } else {
            for y in 0..height {
                for x in 0..width as u32 {
                    let at = layout.offset(0, x, y, 0).unwrap() as usize;
                    assert_eq!(&landed[at..at + expected.len()], expected, "format {format} at ({x}, {y})");
                }
            }
            if format == 50 {
                assert!(landed.chunks_exact(256).all(|row| row[128..].iter().all(|&b| b == 0xcd)));
            }
        }
        for list in lists {
            release(list);
        }
        if format == 61 {
            let list = new_list();
            // The first 16 bytes are the first row's x=0..16 on both consoles.
            let rect = [0i32, 0, 16, 1];
            slot::<ClearRtv>(list, 52)(list, rtv, &[1.0, 0.0, 0.0, 0.0], 1, rect.as_ptr().cast());
            close(list);
            submit(&[list], signal + 1);
            // SAFETY: the second fence covers the rectangular write and readback.
            let landed = unsafe { std::slice::from_raw_parts(mapping, size) };
            assert!(landed[..16].iter().all(|&b| b == 255));
            assert!(landed[16..].iter().all(|&b| b == 128));
            release(list);
        }
    }
}

#[path = "../src/texback/water_xor.rs"]
#[allow(dead_code)]
mod water_xor;

#[test]
#[ignore = "timing probe for the native Mast texture walker and guest fallback"]
fn water_copyback_cpu_cost() {
    use hayt_core::console::Console;
    use hayt_metal_bridge::mast_native::{self, TextureWalkArgs};
    use windows_sys::Win32::System::{Diagnostics::Debug::ReadProcessMemory, Threading::GetCurrentProcess};
    use water_xor::{WATER_FLOW, WaterXor, tile_water};

    let mut copies = Vec::new();
    for (width, height, element_bytes) in [(256, 256, 1), (64, 64, 2), (2048, 128, 1), (4096, 64, 1), (4096, 64, 2)] {
        let swizzle = if width == 256 { Swizzle::SW_64KB_R_X } else { Swizzle::SW_4KB_S };
        let desc = Desc { width, height, element_bytes, swizzle, ..WATER_FLOW };
        let layout = Layout::new(&desc).unwrap();
        let pitch = (width * element_bytes).next_multiple_of(256) as usize;
        let linear: Vec<u8> = (0..pitch * height as usize).map(|i| (i * 7 + i / pitch) as u8).collect();
        let title = vec![0xcd; layout.size as usize];
        copies.push((layout, pitch, linear, title));
    }

    let tile = |layout: &Layout, pitch: usize, linear: &[u8], tiled: &mut [u8], native: bool| {
        let d = layout.desc;
        let depth_pitch = pitch * d.height as usize;
        if let Some(map) = WaterXor::of(d) {
            tile_water(map, Console::SeriesX, tiled, linear, pitch).unwrap();
        } else if native {
            let mut args = TextureWalkArgs {
                dimension: 1, width: d.width, height: d.height, depth: d.depth, mips: d.mips,
                element_bytes: d.element_bytes, block: d.block, samples: d.samples, swizzle: d.swizzle.0,
                kind: mast_native::WALK_TILE, row_pitch: pitch as u64, depth_pitch: depth_pitch as u64,
                tiled_ptr: tiled.as_mut_ptr() as u64, tiled_len: tiled.len() as u64,
                linear_ptr: linear.as_ptr() as u64, linear_len: linear.len() as u64,
                ..Default::default()
            };
            assert_eq!(mast_native::texture_walk(&mut args), Some(true));
        } else {
            layout.tile(tiled, 0, 0, linear, pitch, depth_pitch).unwrap();
        }
    };
    let copy = |dst: &mut [u8], src: &[u8]| {
        assert_eq!(dst.len(), src.len());
        let mut done = 0;
        // SAFETY: both slices cover all bytes passed to the same kernel copy used by live copy-back.
        assert_ne!(unsafe {
            ReadProcessMemory(GetCurrentProcess(), src.as_ptr().cast(), dst.as_mut_ptr().cast(), src.len(), &mut done)
        }, 0);
        assert_eq!(done, src.len());
    };

    let native_available = mast_native::has_cap(mast_native::CAP_TEXTURE_WALK);
    let modes: &[bool] = if native_available { &[false, true] } else { &[false] };
    if native_available {
        for (layout, pitch, linear, title) in &copies {
            let mut fallback = title.clone();
            let mut native = title.clone();
            tile(layout, *pitch, linear, &mut fallback, false);
            tile(layout, *pitch, linear, &mut native, true);
            assert_eq!(fallback, native);
        }
    }
    let mapped: usize = copies.iter().map(|(_, _, linear, _)| linear.len()).sum();
    let tiled_bytes: usize = copies.iter().map(|(_, _, _, title)| title.len()).sum();
    println!("{mapped} mapped bytes; {tiled_bytes} tiled bytes");
    const SAMPLES: usize = 300;
    let mut samples = [[(0.0, 0.0); SAMPLES]; 2];
    for iteration in 0..SAMPLES + 50 {
        for &native in modes {
            let mut tiling = Duration::ZERO;
            let started = Instant::now();
            for (layout, pitch, linear, title) in &mut copies {
                let mut tiled = vec![0; title.len()];
                copy(&mut tiled, title);
                let before_tile = Instant::now();
                tile(layout, *pitch, linear, &mut tiled, native);
                tiling += before_tile.elapsed();
                copy(title, &tiled);
            }
            if iteration >= 50 {
                samples[usize::from(native)][iteration - 50] = (tiling.as_secs_f64() * 1e6, started.elapsed().as_secs_f64() * 1e6);
            }
        }
    }
    for &native in modes {
        let values = &samples[usize::from(native)];
        let mut tile = values.map(|v| v.0);
        let mut total = values.map(|v| v.1);
        tile.sort_unstable_by(f64::total_cmp);
        total.sort_unstable_by(f64::total_cmp);
        println!(
            "native walker {native}: tiling p50/p95 {:.2}/{:.2} us, incl. allocation and kernel copies {:.2}/{:.2} us",
            tile[SAMPLES / 2], tile[SAMPLES * 95 / 100], total[SAMPLES / 2], total[SAMPLES * 95 / 100]
        );
    }
}
