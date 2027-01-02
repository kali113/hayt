//! Host pipelines for title pipelines (decision 0007, step 3): the
//! title's graphics state with the translated shaders, under a root
//! signature of our own that the translated shaders' bindings define
//! (`hayt_shader::emit`): per stage one block of root constants for the
//! user data, root views for the title's root views, static samplers for
//! the immediate samplers, and directly indexed heaps.

use std::ffi::{CStr, CString};
#[cfg(windows)]
use std::sync::Arc;

#[cfg(windows)]
#[cfg(windows)]
#[cfg(windows)]
use windows::Win32::Graphics::Direct3D12::*;
#[cfg(windows)]
use windows::Win32::Graphics::Dxgi::Common::*;
#[cfg(windows)]
use windows::core::PCSTR;
#[cfg(target_os = "macos")]
use super::d3d12_types::*;

#[cfg(windows)]
use super::Shader;
#[cfg(windows)]

/// A stream's graphics state, owned (the title's stream lives only for the
/// creation call). Subobjects the stream leaves out keep D3D12's defaults.
pub(crate) struct GraphicsState {
    pub(crate) blend: D3D12_BLEND_DESC,
    pub(crate) sample_mask: u32,
    pub(crate) rasterizer: D3D12_RASTERIZER_DESC,
    pub(crate) depth: D3D12_DEPTH_STENCIL_DESC,
    pub(crate) depth_bounds: bool,
    /// The title's depth format is the console's 16-bit one with stencil, which
    /// 32-bit float depth stands in for (`super::depth16_bias`).
    pub(crate) d16_stencil: bool,
    /// Input elements, their names pointing into `names`.
    pub(crate) inputs: Vec<D3D12_INPUT_ELEMENT_DESC>,
    names: Vec<CString>,
    strip_cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE,
    pub(crate) topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE,
    pub(crate) targets: D3D12_RT_FORMAT_ARRAY,
    pub(crate) depth_format: DXGI_FORMAT,
    pub(crate) samples: DXGI_SAMPLE_DESC,
}

impl Default for GraphicsState {
    fn default() -> Self {
        let target = D3D12_RENDER_TARGET_BLEND_DESC {
            SrcBlend: D3D12_BLEND_ONE,
            DestBlend: D3D12_BLEND_ZERO,
            BlendOp: D3D12_BLEND_OP_ADD,
            SrcBlendAlpha: D3D12_BLEND_ONE,
            DestBlendAlpha: D3D12_BLEND_ZERO,
            BlendOpAlpha: D3D12_BLEND_OP_ADD,
            LogicOp: D3D12_LOGIC_OP_NOOP,
            RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
            ..Default::default()
        };
        let keep = D3D12_DEPTH_STENCILOP_DESC {
            StencilFailOp: D3D12_STENCIL_OP_KEEP,
            StencilDepthFailOp: D3D12_STENCIL_OP_KEEP,
            StencilPassOp: D3D12_STENCIL_OP_KEEP,
            StencilFunc: D3D12_COMPARISON_FUNC_ALWAYS,
        };
        GraphicsState {
            blend: D3D12_BLEND_DESC {
                RenderTarget: [target; 8],
                ..Default::default()
            },
            sample_mask: u32::MAX,
            rasterizer: D3D12_RASTERIZER_DESC {
                FillMode: D3D12_FILL_MODE_SOLID,
                CullMode: D3D12_CULL_MODE_BACK,
                DepthClipEnable: true.into(),
                ..Default::default()
            },
            depth: D3D12_DEPTH_STENCIL_DESC {
                DepthEnable: true.into(),
                DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
                DepthFunc: D3D12_COMPARISON_FUNC_LESS,
                StencilReadMask: 0xff,
                StencilWriteMask: 0xff,
                FrontFace: keep,
                BackFace: keep,
                ..Default::default()
            },
            depth_bounds: false,
            d16_stencil: false,
            inputs: Vec::new(),
            names: Vec::new(),
            strip_cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_DISABLED,
            topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE_UNDEFINED,
            targets: D3D12_RT_FORMAT_ARRAY::default(),
            depth_format: DXGI_FORMAT_UNKNOWN,
            samples: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
        }
    }
}

/// Integer render target formats: D3D12 cannot blend into them.
fn integer_format(f: DXGI_FORMAT) -> bool {
    matches!(
        f,
        DXGI_FORMAT_R32G32B32A32_UINT
            | DXGI_FORMAT_R32G32B32A32_SINT
            | DXGI_FORMAT_R32G32B32_UINT
            | DXGI_FORMAT_R32G32B32_SINT
            | DXGI_FORMAT_R16G16B16A16_UINT
            | DXGI_FORMAT_R16G16B16A16_SINT
            | DXGI_FORMAT_R32G32_UINT
            | DXGI_FORMAT_R32G32_SINT
            | DXGI_FORMAT_R10G10B10A2_UINT
            | DXGI_FORMAT_R8G8B8A8_UINT
            | DXGI_FORMAT_R8G8B8A8_SINT
            | DXGI_FORMAT_R16G16_UINT
            | DXGI_FORMAT_R16G16_SINT
            | DXGI_FORMAT_R32_UINT
            | DXGI_FORMAT_R32_SINT
            | DXGI_FORMAT_R8G8_UINT
            | DXGI_FORMAT_R8G8_SINT
            | DXGI_FORMAT_R16_UINT
            | DXGI_FORMAT_R16_SINT
            | DXGI_FORMAT_R8_UINT
            | DXGI_FORMAT_R8_SINT
    )
}


/// The title's blend state as the host takes it: blending off on integer
/// render targets. The console ignores blending there, and titles leave it
/// on (the world sets it on an `R8_UINT` target), but D3D12 does not allow
/// it: vkd3d-proton refuses such a pipeline with `E_INVALIDARG` ("using
/// integer format is not supported"), and its draws are lost. With one
/// description for every target, each target gets its own copy so the
/// others keep theirs.
pub(super) fn host_blend(blend: &D3D12_BLEND_DESC, targets: &D3D12_RT_FORMAT_ARRAY) -> D3D12_BLEND_DESC {
    let count = (targets.NumRenderTargets as usize).min(8);
    let per_target = blend.IndependentBlendEnable.as_bool();
    let blends = |i: usize| {
        blend.RenderTarget[if per_target { i } else { 0 }]
            .BlendEnable
            .as_bool()
    };
    if !(0..count).any(|i| integer_format(targets.RTFormats[i]) && blends(i)) {
        return *blend;
    }
    let mut host = *blend;
    if !per_target {
        host.IndependentBlendEnable = true.into();
        host.RenderTarget = [blend.RenderTarget[0]; 8];
    }
    for i in 0..count {
        if integer_format(targets.RTFormats[i]) {
            host.RenderTarget[i].BlendEnable = false.into();
        }
    }
    host
}

impl GraphicsState {
    /// mac (`HAYT_NO_DEPTH_WRITE`, `super::no_depth_write`): the
    /// depth-stencil state, to change before the pipeline is made.
    pub(super) fn depth_mut(&mut self) -> &mut D3D12_DEPTH_STENCIL_DESC {
        &mut self.depth
    }

    /// Takes in one subobject of a stream: its type, then its data at +4
    /// (+8 for those holding pointers).
    ///
    /// # Safety
    /// `at` points at a whole subobject of type `kind`.
    pub(crate) unsafe fn read(&mut self, kind: u32, at: *const u8) {
        // SAFETY: the caller passes a whole subobject.
        unsafe {
            let data = at.add(4);
            match kind {
                8 => self.blend = data.cast::<D3D12_BLEND_DESC>().read_unaligned(),
                9 => self.sample_mask = data.cast::<u32>().read_unaligned(),
                10 => self.rasterizer = data.cast::<D3D12_RASTERIZER_DESC>().read_unaligned(),
                11 => {
                    self.depth = data.cast::<D3D12_DEPTH_STENCIL_DESC>().read_unaligned();
                    self.depth_bounds = false;
                }
                21 => {
                    // As before, read this console subobject with the PC layout.
                    let d = data.cast::<D3D12_DEPTH_STENCIL_DESC1>().read_unaligned();
                    self.depth_bounds = d.DepthBoundsTestEnable.as_bool();
                    self.depth = D3D12_DEPTH_STENCIL_DESC {
                        DepthEnable: d.DepthEnable,
                        DepthWriteMask: d.DepthWriteMask,
                        DepthFunc: d.DepthFunc,
                        StencilEnable: d.StencilEnable,
                        StencilReadMask: d.StencilReadMask,
                        StencilWriteMask: d.StencilWriteMask,
                        FrontFace: d.FrontFace,
                        BackFace: d.BackFace,
                    };
                }
                12 => {
                    let layout = at.add(8).cast::<D3D12_INPUT_LAYOUT_DESC>().read_unaligned();
                    if layout.pInputElementDescs.is_null() {
                        return;
                    }
                    let elements = std::slice::from_raw_parts(
                        layout.pInputElementDescs,
                        layout.NumElements as usize,
                    );
                    self.names = elements
                        .iter()
                        .map(|e| CStr::from_ptr(e.SemanticName.0.cast()).to_owned())
                        .collect();
                    self.inputs = elements
                        .iter()
                        .zip(&self.names)
                        .map(|(e, name)| D3D12_INPUT_ELEMENT_DESC {
                            SemanticName: PCSTR(name.as_ptr().cast()),
                            Format: DXGI_FORMAT(
                                crate::resource::pc_format(e.Format.0 as u32) as i32
                            ),
                            ..*e
                        })
                        .collect();
                }
                13 => {
                    self.strip_cut =
                        D3D12_INDEX_BUFFER_STRIP_CUT_VALUE(data.cast::<i32>().read_unaligned())
                }
                14 => {
                    self.topology =
                        D3D12_PRIMITIVE_TOPOLOGY_TYPE(data.cast::<i32>().read_unaligned())
                }
                15 => {
                    self.targets = data.cast::<D3D12_RT_FORMAT_ARRAY>().read_unaligned();
                    for f in &mut self.targets.RTFormats {
                        f.0 = crate::resource::target_format(f.0 as u32) as i32;
                    }
                }
                16 => {
                    let f = data.cast::<u32>().read_unaligned();
                    self.depth_format = DXGI_FORMAT(crate::resource::pc_format(f) as i32);
                    self.d16_stencil = f == 118;
                }
                17 => self.samples = data.cast::<DXGI_SAMPLE_DESC>().read_unaligned(),
                _ => {}
            }
        }
    }

    /// Leaves the first of six colour targets, an sRGB one of 8 bits a channel, with the 16-bit depth the title has
    /// beside it then. False, and nothing changed, for any other set of targets.
    pub(crate) fn keep_first_target(&mut self) -> bool {
        const RGBA8_SRGB: i32 = 29;
        const D16: i32 = 55;
        let targets = &mut self.targets;
        if targets.NumRenderTargets != 6 || targets.RTFormats[0].0 != RGBA8_SRGB {
            return false;
        }
        targets.RTFormats[1..].fill(DXGI_FORMAT(0));
        targets.NumRenderTargets = 1;
        self.depth_format.0 = D16;
        true
    }

    /// Everything the state holds, as text: part of a pipeline's name in
    /// the library and of the key a title pipeline is started early by.
    pub(crate) fn describe(&self) -> String {
        let inputs: Vec<String> = self
            .inputs
            .iter()
            .zip(&self.names)
            .map(|(e, name)| {
                format!(
                    "{name:?} {} {} {} {} {} {}",
                    e.SemanticIndex,
                    e.Format.0,
                    e.InputSlot,
                    e.AlignedByteOffset,
                    e.InputSlotClass.0,
                    e.InstanceDataStepRate
                )
            })
            .collect();
        let depth_bounds = if self.depth_bounds { " depth bounds" } else { "" };
        format!(
            "{:?} {} {:?} {:?} {inputs:?} {} {} {:?} {} {:?}{depth_bounds}",
            self.blend,
            self.sample_mask,
            self.rasterizer,
            self.depth,
            self.strip_cut.0,
            self.topology.0,
            self.targets,
            self.depth_format.0,
            self.samples
        )
    }


    /// Whether these are a pass over the screen's draws: no vertex input, no
    /// depth or stencil. Such passes fill tables once; their shaders are few.
    pub(crate) fn screen_pass(&self) -> bool {
        self.inputs.is_empty()
            && (self.depth_format == DXGI_FORMAT_UNKNOWN
                || !self.depth.DepthEnable.as_bool() && !self.depth.StencilEnable.as_bool())
            && self.topology == D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE
    }


}

/// One input element: vertex buffer slot, byte offset, format.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Input {
    pub(crate) slot: u32,
    pub(crate) offset: u32,
    pub(crate) format: u32,
    pub(crate) per_instance: bool,
}

/// The console's own primitive topology types.
pub(super) const RECTANGLES: i32 = 19;
pub(super) const QUADS: i32 = 32;

/// One stage of a host pipeline and where its bindings go.
#[cfg(windows)]
pub(crate) struct Stage {
    pub(crate) shader: Arc<Shader>,
    /// The root parameter of its user data, and its size in dwords.
    pub(crate) user_data: Option<(u32, u32)>,
    /// Root parameters of its root views: (title root parameter, ours).
    pub(crate) root_cbvs: Vec<(u8, u32)>,
    pub(crate) root_srvs: Vec<(u8, u32)>,
    pub(crate) root_uavs: Vec<(u8, u32)>,
    /// Our root parameters of the title-memory page table and of the
    /// written-pages bitmap (`crate::memory`), if it reads or writes there.
    pub(crate) memory: Option<u32>,
    pub(crate) memory_dirty: Option<u32>,
    /// Our root parameter of the heap's view addresses (`crate::memory`).
    pub(crate) view_addresses: Option<u32>,
}


#[cfg(windows)]
pub(crate) struct HostPipeline {
    /// A compute pipeline (else graphics).
    pub(crate) compute: bool,
    /// A mesh pipeline (graphics without vertex input).
    pub(crate) mesh: bool,
    pub(crate) pso: ID3D12PipelineState,
    pub(crate) root: ID3D12RootSignature,
    /// Vertex, then pixel stage, or the compute stage.
    pub(crate) stages: Vec<Stage>,
    /// A graphics pipeline of the console's rectangle lists whose geometry
    /// shader completes each rectangle (`hayt_shader::emit::rectangle_gs`):
    /// it draws them as triangles, one per rectangle.
    pub(crate) rectangles: bool,
    /// The vertex buffer slots it reads (bit per slot).
    pub(crate) slots: u32,
    pub(crate) inputs: Vec<Input>,
    /// Its shaders, for reports of slow submissions.
    pub(crate) name: String,
    /// Our root parameters of the view-mark table and the buffer views'
    /// written-pages bitmap, if a stage marks its writes through views
    /// (`hayt_shader::emit`, "Write marks").
    pub(crate) marks: Option<(u32, u32)>,
    /// The native backend's top-level argument buffer of its root
    /// signature (`native_metal::args::layout`).
    pub(crate) args: crate::native_metal::args::TopLevel,
    /// Its static sampler table for native argument buffers.
    pub(crate) native_samplers: Option<&'static crate::native_metal::args::Samplers>,
    /// Its depth and stencil state on the native side (graphics only).
    #[allow(dead_code)] // read by the native recorder's render passes (M3)
    pub(crate) native_depth: Option<&'static crate::native_metal::DepthStencil>,
    /// Its rasterizer state as native encoder settings (graphics only).
    #[allow(dead_code)] // read by the native recorder's render passes (M3)
    pub(crate) native_raster: Option<hayt_metal_proto::Raster>,
}


/// Logs a pipeline that gets no host pipeline, once per reason.
#[cfg(windows)]
fn refuse(reason: &'static str, shaders: &[Arc<Shader>]) -> Option<HostPipeline> {
    static SEEN: std::sync::Mutex<Vec<&str>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.contains(&reason) {
        seen.push(reason);
        tracing::warn!(?shaders, "no host pipeline: {reason} (logged once)");
    }
    None
}

#[cfg(windows)]
impl HostPipeline {
    /// A host pipeline for vertex and pixel shaders with the graphics
    /// state `g`, or for one compute shader.
    pub(crate) fn new(shaders: &[Arc<Shader>], g: Option<&GraphicsState>) -> Option<HostPipeline> {
        let find = |stage| shaders.iter().find(|s| s.stage == stage);
        let compute = match shaders {
            [cs] if cs.stage == "compute" => Some(cs),
            _ => None,
        };
        if compute.is_none()
            && shaders
                .iter()
                .any(|s| !matches!(s.stage, "vertex" | "pixel" | "mesh"))
        {
            return refuse(
                "only vertex, mesh, pixel and compute stages are translated",
                shaders,
            );
        }
        let mesh = find("mesh");
        let stages = if let Some(cs) = compute {
            vec![(cs, D3D12_SHADER_VISIBILITY_ALL)]
        } else {
            let first = match (mesh, find("vertex")) {
                (Some(ms), _) => (ms, D3D12_SHADER_VISIBILITY_MESH),
                (None, Some(vs)) => (vs, D3D12_SHADER_VISIBILITY_VERTEX),
                (None, None) => return refuse("no vertex or mesh shader", shaders),
            };
            let mut stages = vec![first];
            stages.extend(find("pixel").map(|ps| (ps, D3D12_SHADER_VISIBILITY_PIXEL)));
            stages
        };
        if mesh.is_some() {
            return refuse(
                "the host GPU has no mesh shaders (or no shader model 6.6)",
                shaders,
            );
        }
        for (s, _) in &stages {
            s.translated()?;
        }
        // Mesh shaders whose standalone output footprint exceeds Metal's 32 KiB
        // limit are re-translated together with their paired pixel shader,
        // pruning outputs the pixel shader never reads.
        let linked = mesh.filter(|_| super::link_mesh_outputs()).and_then(|ms| {
            let bytes = hayt_shader::emit::mesh_outputs(&ms.dxil()?)?.bytes();
            if bytes <= super::link_mesh_over() {
                return None;
            }
            super::translate_linked(ms, find("pixel").map(Arc::as_ref), false)
        });
        let stages: Vec<(&Arc<Shader>, D3D12_SHADER_VISIBILITY)> = match &linked {
            Some((ms, ps)) => {
                let mut v = vec![(ms, D3D12_SHADER_VISIBILITY_MESH)];
                if let Some(ps) = ps {
                    v.push((ps, D3D12_SHADER_VISIBILITY_PIXEL));
                }
                v
            }
            None => stages,
        };
        if super::refuse_over_limit_mesh()
            && let Some((ms, _)) = stages.iter().find(|(_, v)| *v == D3D12_SHADER_VISIBILITY_MESH)
            && let Some(ms_dxil) = ms.dxil()
            // The larger of the packed count and the aligned layout: shaders
            // the packed count puts under the limit (34,816 bytes aligned)
            // still hang the queue.
            // mac: where a linked pair's rows are merged
            // (`HAYT_MERGE_MESH_ROWS`, the default under Wine), the count
            // is the measured rule's (`MeshOutputs::metal_bytes`), which
            // the rows were ordered by: the aligned layout above models the
            // clip distances differently and would refuse pairs that fit
            // and draw.
            && let Some(bytes) = hayt_shader::emit::mesh_outputs(&ms_dxil)
                .map(|o| if super::merge_mesh_rows() != 0 { o.metal_bytes() } else { o.bytes() })
                .max(metal_mesh_bytes(&ms_dxil).filter(|_| super::merge_mesh_rows() == 0))
            && bytes > hayt_shader::emit::METAL_MESH_OUTPUT_BYTES
        {
            tracing::warn!(
                ?shaders,
                bytes,
                "mesh outputs over Metal's 32 KiB after linking: pipeline refused \
                 (HAYT_MESH_OVER_LIMIT=1 makes it)"
            );
            return refuse(
                "the mesh shader's outputs take more than the host GPU allows",
                shaders,
            );
        }
        return None;
    }
}








/// Output bytes as Apple's Metal counts them for a translated mesh shader
/// (measured on D3DMetal): per vertex, clip/cull distances, position, then
/// remaining outputs in signature order, aligned to own size; same for
/// primitives; multiplied by declared max counts.
#[cfg(windows)]
pub(crate) fn metal_mesh_bytes(dxil: &[u8]) -> Option<u32> {
    let u32_at = |b: &[u8], at: usize| {
        b.get(at..at + 4)
            .map(|v| u32::from_le_bytes(v.try_into().expect("4 bytes")) as usize)
    };
    let part = |name: &[u8; 4]| {
        (0..u32_at(dxil, 28)?).find_map(|i| {
            let at = u32_at(dxil, 32 + 4 * i)?;
            (dxil.get(at..at + 4)? == name)
                .then(|| dxil.get(at + 8..at + 8 + u32_at(dxil, at + 4)?))
                .flatten()
        })
    };
    let elements = |name: &[u8; 4]| -> Option<Vec<(usize, u32)>> {
        let Some(data) = part(name) else {
            return Some(Vec::new());
        };
        (0..u32_at(data, 0)?)
            .map(|i| {
                let at = 8 + 32 * i;
                let mask = *data.get(at + 24)?;
                Some((u32_at(data, at + 12)?, mask.count_ones()))
            })
            .collect()
    };
    const POSITION: usize = 1;
    const DISTANCES: [usize; 2] = [2, 3];
    let layout = |sizes: &mut dyn Iterator<Item = u32>| {
        sizes
            .filter(|&size| size > 0)
            .fold(0, |end: u32, size| end.next_multiple_of(size) + size)
    };
    let vertex = elements(b"OSG1")?;
    let distances = vertex
        .iter()
        .filter(|(kind, _)| DISTANCES.contains(kind))
        .map(|&(_, n)| n)
        .sum::<u32>();
    let vertex_bytes = layout(
        &mut std::iter::repeat_n(4, distances as usize)
            .chain([16])
            .chain(vertex.iter().filter(|e| e.0 != POSITION).map(|e| 4 * e.1)),
    );
    let primitive_bytes = layout(&mut elements(b"PSG1")?.iter().map(|e| 4 * e.1));
    let info = part(b"PSV0")?.get(4..)?;
    let maximum = |at: usize| {
        Some(u32::from(u16::from_le_bytes(
            info.get(at..at + 2)?.try_into().ok()?,
        )))
    };
    Some(maximum(12)? * vertex_bytes + maximum(14)? * primitive_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn targets(formats: &[DXGI_FORMAT]) -> D3D12_RT_FORMAT_ARRAY {
        let mut t = D3D12_RT_FORMAT_ARRAY {
            NumRenderTargets: formats.len() as u32,
            ..Default::default()
        };
        t.RTFormats[..formats.len()].copy_from_slice(formats);
        t
    }

    fn blending(independent: bool) -> D3D12_BLEND_DESC {
        let mut b = GraphicsState::default().blend;
        b.IndependentBlendEnable = independent.into();
        for t in &mut b.RenderTarget {
            t.BlendEnable = true.into();
            t.SrcBlend = D3D12_BLEND_SRC_ALPHA;
            t.DestBlend = D3D12_BLEND_INV_SRC_ALPHA;
        }
        b
    }

    #[test]
    fn integer_targets_do_not_blend() {
        let t = targets(&[
            DXGI_FORMAT_R8G8B8A8_UNORM,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            DXGI_FORMAT_R8_UINT,
        ]);
        for independent in [false, true] {
            let host = host_blend(&blending(independent), &t);
            assert!(host.IndependentBlendEnable.as_bool());
            assert!(host.RenderTarget[0].BlendEnable.as_bool());
            assert!(host.RenderTarget[1].BlendEnable.as_bool());
            assert!(!host.RenderTarget[2].BlendEnable.as_bool());
            // The rest of the target's state is the title's.
            assert_eq!(host.RenderTarget[2].SrcBlend, D3D12_BLEND_SRC_ALPHA);
            assert_eq!(host.RenderTarget[0].DestBlend, D3D12_BLEND_INV_SRC_ALPHA);
        }
    }

    #[test]
    fn blend_states_without_integer_blending_are_kept() {
        // No integer target.
        let b = blending(false);
        let t = targets(&[DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R11G11B10_FLOAT]);
        assert_eq!(host_blend(&b, &t), b);
        // An integer target that does not blend.
        let mut b = blending(true);
        b.RenderTarget[1].BlendEnable = false.into();
        let t = targets(&[DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R32_UINT]);
        assert_eq!(host_blend(&b, &t), b);
        // Integer formats past the targets in use.
        let mut t = targets(&[DXGI_FORMAT_R8G8B8A8_UNORM]);
        t.RTFormats[1] = DXGI_FORMAT_R8_UINT;
        assert_eq!(host_blend(&blending(false), &t), blending(false));
    }
    fn element(format: DXGI_FORMAT, offset: u32) -> D3D12_INPUT_ELEMENT_DESC {
        D3D12_INPUT_ELEMENT_DESC {
            SemanticName: PCSTR(c"TEXCOORD".as_ptr().cast()),
            SemanticIndex: 0,
            Format: format,
            InputSlot: 0,
            AlignedByteOffset: offset,
            InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
            InstanceDataStepRate: 0,
        }
    }

    fn offsets(inputs: &[D3D12_INPUT_ELEMENT_DESC]) -> Vec<u32> {
        let state = GraphicsState {
            inputs: inputs.to_vec(),
            ..GraphicsState::default()
        };
        state.elements().iter().map(|e| e.offset).collect()
    }

    /// An appended element after one of 1 or 2 bytes started right after
    /// it; D3D12 aligns it to min(4, its size), so the rectangle expansion
    /// read its vertices from the wrong bytes.
    #[test]
    fn appended_elements_are_aligned() {
        const APPEND: u32 = D3D12_APPEND_ALIGNED_ELEMENT;
        // RG8 (2 bytes) then RG32 float: 4, not 2.
        let a = [
            element(DXGI_FORMAT_R8G8_UNORM, 0),
            element(DXGI_FORMAT_R32G32_FLOAT, APPEND),
        ];
        assert_eq!(offsets(&a), [0, 4]);
        // R8 then R16 float: 2, not 1; then R8 packs right after it.
        let b = [
            element(DXGI_FORMAT_R8_UNORM, 0),
            element(DXGI_FORMAT_R16_FLOAT, APPEND),
            element(DXGI_FORMAT_R8_UNORM, APPEND),
        ];
        assert_eq!(offsets(&b), [0, 2, 4]);
        // Already aligned layouts are unchanged.
        let c = [
            element(DXGI_FORMAT_R8G8B8A8_UNORM, 0),
            element(DXGI_FORMAT_R32G32_FLOAT, APPEND),
            element(DXGI_FORMAT_R32G32B32_FLOAT, APPEND),
        ];
        assert_eq!(offsets(&c), [0, 4, 12]);
    }

    /// An explicit offset near 4 GiB overflowed the next appended offset
    /// (a panic in debug builds).
    #[test]
    fn a_huge_explicit_offset_does_not_overflow() {
        let inputs = [
            element(DXGI_FORMAT_R32G32B32A32_FLOAT, u32::MAX - 8),
            element(DXGI_FORMAT_R32_FLOAT, D3D12_APPEND_ALIGNED_ELEMENT),
        ];
        let _ = offsets(&inputs);
    }

    #[test]
    fn only_six_targets_that_start_with_srgb_colour_leave_the_first_alone() {
        let state = |count, first| {
            let mut g = GraphicsState::default();
            g.targets.NumRenderTargets = count;
            g.targets.RTFormats[0] = first;
            g.targets.RTFormats[1..6].fill(DXGI_FORMAT_R16G16B16A16_FLOAT);
            g.depth_format = DXGI_FORMAT_D32_FLOAT_S8X24_UINT;
            g
        };
        for mut other in [state(5, DXGI_FORMAT(29)), state(6, DXGI_FORMAT_R8G8B8A8_UNORM)] {
            let before = other.describe();
            assert!(!other.keep_first_target());
            assert_eq!(other.describe(), before);
        }
        let mut g = state(6, DXGI_FORMAT(29));
        assert!(g.keep_first_target());
        assert_eq!((g.targets.NumRenderTargets, g.targets.RTFormats[0].0, g.depth_format.0), (1, 29, 55));
        assert!(g.targets.RTFormats[1..].iter().all(|f| f.0 == 0));
        assert!(!g.keep_first_target(), "once");
    }

    /// Ensures `GraphicsState::describe()` (and therefore `early-pipelines.txt`
    /// and `prebuilt-metal-pipelines.txt` keys) matches byte-for-byte between
    /// `windows` (`windows 0.62.2`) and native macOS (`d3d12_types`).
    #[test]
    fn graphics_state_describe_matches_windows_golden() {
        let mut g = GraphicsState::default();
        g.blend.IndependentBlendEnable = true.into();
        g.blend.RenderTarget[0].BlendEnable = true.into();
        g.blend.RenderTarget[0].SrcBlend = D3D12_BLEND_SRC_ALPHA;
        g.blend.RenderTarget[0].DestBlend = D3D12_BLEND_INV_SRC_ALPHA;
        g.blend.RenderTarget[0].RenderTargetWriteMask = 0x7;
        g.sample_mask = 0x00ff_ffff;
        g.rasterizer.CullMode = D3D12_CULL_MODE_NONE;
        g.rasterizer.SlopeScaledDepthBias = 1.75;
        g.depth.DepthFunc = D3D12_COMPARISON_FUNC_GREATER_EQUAL;
        g.depth.StencilEnable = true.into();
        g.depth_bounds = true;
        g.topology = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        g.targets.NumRenderTargets = 2;
        g.targets.RTFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        g.targets.RTFormats[1] = DXGI_FORMAT_R16G16B16A16_FLOAT;
        g.depth_format = DXGI_FORMAT_D32_FLOAT_S8X24_UINT;
        g.samples = DXGI_SAMPLE_DESC { Count: 4, Quality: 1 };
        let name = CString::new("TEXCOORD").unwrap();
        let elem = D3D12_INPUT_ELEMENT_DESC {
            SemanticName: PCSTR(name.as_ptr().cast()),
            SemanticIndex: 2,
            Format: DXGI_FORMAT_R32G32_FLOAT,
            InputSlot: 1,
            AlignedByteOffset: 8,
            InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA,
            InstanceDataStepRate: 3,
        };
        g.names = vec![name];
        g.inputs = vec![elem];

        let desc = g.describe();
        let digest = blake3::hash(desc.as_bytes()).to_hex().to_string();
        assert_eq!(
            digest,
            "64a0d9ed6e1939fd439be637c70ed336dd7fa8251dc80f3c64d4e8ade1dbcc7a",
            "describe() mismatch; actual={desc}"
        );
    }
}
