//! Synthetic shaders, depth target and readback for a pipeline stream and
//! draws that go through the title entry points.

use super::*;
use crate::object::{S_OK, slot};
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::{Fxc::D3DCompile, ID3DBlob};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter1, IDXGIFactory4,
};
use windows::core::{GUID, Interface, PCSTR, s};

#[repr(C, align(8))]
struct Depth1(u32, D3D12_DEPTH_STENCIL_DESC1);

#[test]
fn depth_bounds_flag_changes_the_stream_state() {
    let mut g = host::GraphicsState::default();
    let mut depth = Depth1(21, D3D12_DEPTH_STENCIL_DESC1::default());
    let read = |g: &mut host::GraphicsState, d: &Depth1| {
        // SAFETY: a whole kind-21 subobject.
        unsafe { g.read(21, std::ptr::from_ref(d).cast()) };
    };
    read(&mut g, &depth);
    let disabled = g.describe();
    depth.1.DepthBoundsTestEnable = true.into();
    read(&mut g, &depth);
    assert!(g.describe() != disabled, "enabled bounds must have a different pipeline key");
    depth.1.DepthBoundsTestEnable = false.into();
    read(&mut g, &depth);
    assert_eq!(g.describe(), disabled);
}

fn fullscreen_vertex_shader() -> Arc<Shader> {
    let source = b"float4 main(uint id : SV_VertexID) : SV_Position {
        return float4(id == 1 ? 3 : -1, id == 2 ? -3 : 1, 0.25, 1);
    }";
    let mut code: Option<ID3DBlob> = None;
    // SAFETY: the arguments are live and code is the output pointer.
    unsafe {
        D3DCompile(
            source.as_ptr().cast(), source.len(), PCSTR::null(), None, None,
            s!("main"), s!("vs_5_1"), 0, 0, &mut code, None,
        ).unwrap();
    }
    let code = code.unwrap();
    // SAFETY: the blob owns these bytes.
    let bytes = unsafe {
        std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize())
    };
    host_shader("vertex", hayt_shader::HwStage::Vs, bytes)
}

fn host_shader(stage: &'static str, hw_stage: hayt_shader::HwStage, bytes: &[u8]) -> Arc<Shader> {
    let shader = shader(stage, bytes);
    shader.translated.get_or_init(|| Some(Translated {
        host: hayt_shader::emit::HostShader {
            stage: hw_stage,
            dxil: bytes.to_vec(),
            user_data: Vec::new(),
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            root_srv_bytes: Vec::new(),
            memory: false,
            memory_writes: false,
            view_addresses: false,
            heap: false,
            heap_writes: false,
            view_marks: false,
            host_reads: Default::default(),
        },
        used: Vec::new(),
        format: false,
    }));
    shader
}



