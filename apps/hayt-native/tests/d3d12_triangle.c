/*
 * Tiny x86-64 D3D12.X test program for `hayt-native run`.
 *
 * Step-by-step goal:
 *   1. Create Hayt's D3D12.X device via `D3D12XboxCreateDevice`.
 *   2. Query `GetNodeCount()` (vtable slot 7).
 *   3. Create a command queue, command allocator, command list, fence,
 *      RTV descriptor heap, and a 64x64 RGBA8_UNORM render target + readback.
 *   4. Record ClearRenderTargetView -> ResourceBarrier -> CopyTextureRegion -> Close.
 *   5. Execute on the queue, signal fence, wait, map readback, verify every pixel.
 *
 * The shader header is generated, not committed:
 *   python3 gen_rdna2_shaders.py
 *
 * Compiled with:
 *   x86_64-w64-mingw32-dlltool -d d3d12_xs.def -l libd3d12_xs.a
 *   x86_64-w64-mingw32-gcc -O2 -nostdlib -e _start -Wl,--subsystem,console \
 *       d3d12_triangle.c -L. -ld3d12_xs -luser32 -lkernel32 -o d3d12_triangle.exe
 */

#include <stdint.h>
#include "rdna2_shaders.h"

typedef int32_t HRESULT;
typedef uint32_t ULONG;
typedef uint32_t UINT;
typedef uint64_t UINT64;
typedef void *HANDLE;

typedef struct {
    uint32_t Data1;
    uint16_t Data2;
    uint16_t Data3;
    uint8_t  Data4[8];
} GUID;

/* Standard D3D12 COM IIDs (matching Hayt's `hayt-gpu` tables). */
static const GUID IID_ID3D12Device =
    { 0x189819f1, 0x1db6, 0x4b57, { 0xbe, 0x54, 0x18, 0x21, 0x33, 0x9b, 0x85, 0xf7 } };
static const GUID IID_ID3D12CommandQueue =
    { 0x0ec870a6, 0x5d7e, 0x4c22, { 0x8c, 0xfc, 0x5b, 0xaa, 0xe0, 0x76, 0x16, 0xed } };
static const GUID IID_ID3D12CommandAllocator =
    { 0x6102dee4, 0xaf59, 0x4b09, { 0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24 } };
static const GUID IID_ID3D12GraphicsCommandList =
    { 0x5b160d0f, 0xac1b, 0x4185, { 0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55 } };
static const GUID IID_ID3D12Fence =
    { 0x0a753dcf, 0xc4d8, 0x4b91, { 0xad, 0xf6, 0xbe, 0x5a, 0x60, 0xd9, 0x5a, 0x76 } };
static const GUID IID_ID3D12DescriptorHeap =
    { 0x8efb471d, 0x616c, 0x4f49, { 0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51 } };
static const GUID IID_ID3D12Resource =
    { 0x696442be, 0xa72e, 0x4059, { 0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad } };
static const GUID IID_ID3D12PipelineState =
    { 0x765a30f3, 0xf624, 0x4c6f, { 0xa8, 0x28, 0xac, 0xe9, 0x48, 0x62, 0x24, 0x45 } };

/* Imports from d3d12_xs.dll and kernel32.dll */
__declspec(dllimport) HRESULT D3D12XboxCreateDevice(
    void *adapter,
    const uint32_t *params,
    const GUID *iid,
    void **out_device);

__declspec(dllimport) HANDLE CreateEventW(void *sec, int manual, int initial, const uint16_t *name);
__declspec(dllimport) UINT WaitForSingleObject(HANDLE h, UINT ms);
__declspec(dllimport) int CloseHandle(HANDLE h);
__declspec(dllimport) int QueryPerformanceFrequency(int64_t *freq);
__declspec(dllimport) int QueryPerformanceCounter(int64_t *count);
__declspec(dllimport) void *VirtualAlloc(const void *addr, uint64_t size, UINT type, UINT protect);
__declspec(dllimport) int VirtualFree(void *addr, uint64_t size, UINT type);
__declspec(dllimport) int VirtualProtect(const void *addr, uint64_t size, UINT new_prot, UINT *old_prot);
__declspec(dllimport) uint64_t GetCurrentProcessId(void);
__declspec(dllimport) void ExitProcess(UINT code);

/* From user32 and kernel32: the window the frames are shown in. */
typedef struct {
    UINT cb_size, style;
    void *wnd_proc;
    int cls_extra, wnd_extra;
    void *instance, *icon, *cursor, *background;
    const char *menu_name, *class_name;
    void *icon_sm;
} WndClass;
__declspec(dllimport) uint16_t RegisterClassExA(const WndClass *wc);
__declspec(dllimport) HANDLE CreateWindowExA(UINT ex, const char *cls, const char *name, UINT style,
    int x, int y, int w, int h, HANDLE parent, HANDLE menu, HANDLE instance, void *param);
__declspec(dllimport) int64_t DefWindowProcA(HANDLE hwnd, UINT msg, uint64_t wp, int64_t lp);
__declspec(dllimport) void Sleep(UINT ms);
typedef HRESULT (*PresentFn)(void *this_ptr, UINT planes, const void *plane, const void *params);

static inline void *vtbl_fn(void *obj, UINT slot) {
    void **vtbl = *(void ***)obj;
    return vtbl[slot];
}

typedef ULONG   (*ReleaseFn)(void *this_ptr);
typedef UINT    (*GetNodeCountFn)(void *this_ptr);
typedef HRESULT (*CreateCommandQueueFn)(void *this_ptr, const void *desc, const GUID *iid, void **out);
typedef HRESULT (*CreateCommandAllocatorFn)(void *this_ptr, UINT type, const GUID *iid, void **out);
typedef HRESULT (*CreateCommandListFn)(void *this_ptr, UINT node_mask, UINT type, void *alloc, void *pso, const GUID *iid, void **out);
typedef HRESULT (*CreateDescriptorHeapFn)(void *this_ptr, const void *desc, const GUID *iid, void **out);
typedef void    (*CreateRtvFn)(void *this_ptr, void *resource, const void *desc, UINT64 handle);
typedef void    (*CreateDsvFn)(void *this_ptr, void *resource, const void *desc, UINT64 handle);
typedef void    (*ClearDsvFn)(void *this_ptr, UINT64 dsv, UINT flags, float depth, uint8_t stencil, UINT num_rects, const void *rects);
typedef HRESULT (*CreateCommittedResourceFn)(
    void *this_ptr, const void *heap, UINT heap_flags, const void *desc,
    UINT state, const void *clear, const GUID *iid, void **out);
typedef HRESULT (*CreateFenceFn)(void *this_ptr, UINT64 initial, UINT flags, const GUID *iid, void **out);
typedef HRESULT (*CreatePipelineStateFn)(void *this_ptr, const void *desc, const GUID *iid, void **out);

typedef UINT64  (*GetCpuHeapStartFn)(void *this_ptr);
typedef UINT64  (*GetGpuVaFn)(void *this_ptr);
typedef void    (*ClearRtvFn)(void *this_ptr, UINT64 rtv, const float color[4], UINT num_rects, const void *rects);
typedef void    (*OmSetRenderTargetsFn)(void *this_ptr, UINT num_rtv, const UINT64 *rtvs, int single_handle, const UINT64 *dsv);
typedef void    (*RsSetViewportsFn)(void *this_ptr, UINT num, const float *vps);
typedef void    (*RsSetScissorsFn)(void *this_ptr, UINT num, const int32_t *rects);
typedef void    (*SetPipelineStateFn)(void *this_ptr, void *pso);
typedef void    (*IaSetTopologyFn)(void *this_ptr, UINT topo);
typedef void    (*IaSetVertexBuffersFn)(void *this_ptr, UINT start_slot, UINT num_views, const void *views);
typedef void    (*IaSetIndexBufferFn)(void *this_ptr, const void *view);
typedef void    (*SetGraphicsRoot32BitConstantsFn)(void *this_ptr, UINT root_idx, UINT num, const void *data, UINT dest_off);
typedef void    (*DrawInstancedFn)(void *this_ptr, UINT vert_count, UINT inst_count, UINT start_vert, UINT start_inst);
typedef void    (*DrawIndexedInstancedFn)(void *this_ptr, UINT idx_count, UINT inst_count, UINT start_idx, int32_t base_vert, UINT start_inst);
typedef void    (*CopyTextureRegionFn)(
    void *this_ptr, const void *dst, UINT x, UINT y, UINT z, const void *src, const void *src_box);
typedef HRESULT (*MapFn)(void *this_ptr, UINT sub, const void *read_range, void **out_data);
typedef void    (*UnmapFn)(void *this_ptr, UINT sub, const void *written_range);
typedef HRESULT (*CloseFn)(void *this_ptr);
typedef HRESULT (*ResetAllocFn)(void *this_ptr);
typedef HRESULT (*ResetListFn)(void *this_ptr, void *alloc, void *pso);

typedef struct {
    void *resource;
    UINT kind; /* 0 = SUBRESOURCE_INDEX, 1 = PLACED_FOOTPRINT */
    UINT pad;
    UINT64 offset;
    UINT format;
    UINT width;
    UINT height;
    UINT depth;
    UINT row_pitch;
    UINT pad2;
} CopyLocation;
typedef void    (*ExecuteCommandListsFn)(void *this_ptr, UINT count, void *const *lists);
typedef HRESULT (*QueueSignalFn)(void *this_ptr, void *fence, UINT64 value);
typedef HRESULT (*SetEventOnCompletionFn)(void *this_ptr, UINT64 value, HANDLE event);
typedef UINT64  (*GetCompletedValueFn)(void *this_ptr);

/* Minimal D3D12_COMMAND_QUEUE_DESC (24 bytes). */
typedef struct {
    UINT Type;
    int32_t Priority;
    UINT Flags;
    UINT NodeMask;
    uint64_t Extra;
} QueueDesc;

/* D3D12_DESCRIPTOR_HEAP_DESC (16 bytes). */
typedef struct {
    UINT Type;
    UINT NumDescriptors;
    UINT Flags;
    UINT NodeMask;
} HeapDesc;

/* D3D12_HEAP_PROPERTIES (20 bytes). */
typedef struct {
    UINT Type;
    UINT CPUPageProperty;
    UINT MemoryPoolPreference;
    UINT CreationNodeMask;
    UINT VisibleNodeMask;
} HeapProps;

void _start(void) {
    /* 1. Create device (version 2.4 = 0x00020004). */
    uint32_t params[4] = { 0x00020004u, 0, 0, 0 };
    void *device = 0;
    HRESULT hr = D3D12XboxCreateDevice(0, params, &IID_ID3D12Device, &device);
    if (hr != 0 || !device) {
        ExitProcess(10);
    }

    /* 2. GetNodeCount() -> slot 7 (must return 1). */
    if (((GetNodeCountFn)vtbl_fn(device, 7))(device) != 1) {
        ExitProcess(11);
    }

    /* 3. CreateCommandQueue -> slot 8. */
    QueueDesc qdesc = { 0, 0, 0, 0, 0 };
    void *queue = 0;
    hr = ((CreateCommandQueueFn)vtbl_fn(device, 8))(device, &qdesc, &IID_ID3D12CommandQueue, &queue);
    if (hr != 0 || !queue) {
        ExitProcess(12);
    }

    /* 4. CreateCommandAllocator -> slot 9. */
    void *alloc = 0;
    hr = ((CreateCommandAllocatorFn)vtbl_fn(device, 9))(device, 0, &IID_ID3D12CommandAllocator, &alloc);
    if (hr != 0 || !alloc) {
        ExitProcess(13);
    }

    /* 5. CreateCommandList -> slot 12. */
    void *list = 0;
    hr = ((CreateCommandListFn)vtbl_fn(device, 12))(device, 0, 0, alloc, 0, &IID_ID3D12GraphicsCommandList, &list);
    if (hr != 0 || !list) {
        ExitProcess(14);
    }

    /* 6. CreateDescriptorHeap (RTV, 1 descriptor) -> slot 14. */
    HeapDesc rtv_hdesc = { 2 /* RTV */, 1, 0, 0 };
    void *rtv_heap = 0;
    hr = ((CreateDescriptorHeapFn)vtbl_fn(device, 14))(device, &rtv_hdesc, &IID_ID3D12DescriptorHeap, &rtv_heap);
    if (hr != 0 || !rtv_heap) {
        ExitProcess(16);
    }
    UINT64 rtv_handle = ((GetCpuHeapStartFn)vtbl_fn(rtv_heap, 9))(rtv_heap);
    if (!rtv_handle) {
        ExitProcess(17);
    }

    /* 7. CreateCommittedResource (64x64 RGBA8_UNORM render target) -> slot 27. */
    HeapProps def_heap = { 1 /* DEFAULT */, 0, 0, 1, 1 };
    uint32_t rt_desc[14] = {
        3 /* TEX2D */, 0, 0, 0,
        64 /* width */, 0, 64 /* height */, 1 | (1 << 16) /* depth|mips */,
        28 /* R8G8B8A8_UNORM */, 1 /* sample count */, 0 /* quality */,
        0x105 /* layout */, 1 /* D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET */, 0
    };
    void *rt = 0;
    hr = ((CreateCommittedResourceFn)vtbl_fn(device, 27))(
        device, &def_heap, 0, rt_desc, 4 /* RENDER_TARGET */, 0, &IID_ID3D12Resource, &rt);
    if (hr != 0 || !rt) {
        ExitProcess(18);
    }

    /* 7b. CreateCommittedResource (readback buffer 64*256 bytes) -> slot 27. */
    HeapProps rb_heap = { 3 /* READBACK */, 0, 0, 1, 1 };
    uint32_t rb_desc[14] = {
        1 /* BUFFER */, 0, 0, 0,
        64 * 256 /* width */, 0, 1 /* height */, 1 | (1 << 16) /* depth|mips */,
        0 /* UNKNOWN */, 1 /* sample count */, 0 /* quality */,
        1 /* ROW_MAJOR */, 0, 0
    };
    void *rb = 0;
    hr = ((CreateCommittedResourceFn)vtbl_fn(device, 27))(
        device, &rb_heap, 0, rb_desc, 0x400 /* COPY_DEST */, 0, &IID_ID3D12Resource, &rb);
    if (hr != 0 || !rb) {
        ExitProcess(25);
    }

    /* 7c. CreateCommittedResource (upload vertex buffer, 4096 bytes) -> slot 27. */
    HeapProps vb_heap = { 2 /* UPLOAD */, 0, 0, 1, 1 };
    uint32_t vb_desc[14] = {
        1 /* BUFFER */, 0, 0, 0,
        4096 /* width */, 0, 1 /* height */, 1 | (1 << 16) /* depth|mips */,
        0 /* UNKNOWN */, 1 /* sample count */, 0 /* quality */,
        1 /* ROW_MAJOR */, 0, 0
    };
    void *vb = 0;
    hr = ((CreateCommittedResourceFn)vtbl_fn(device, 27))(
        device, &vb_heap, 0, vb_desc, 0xC00 /* GENERIC_READ */, 0, &IID_ID3D12Resource, &vb);
    if (hr != 0 || !vb) {
        ExitProcess(30);
    }
    float *vb_data = 0;
    hr = ((MapFn)vtbl_fn(vb, 8))(vb, 0, 0, (void **)&vb_data);
    if (hr != 0 || !vb_data) {
        ExitProcess(31);
    }
    static const float k_verts[12] = {
        -0.75f, -0.75f, 0.0f, 1.0f,
         0.75f, -0.75f, 0.0f, 1.0f,
        -0.75f,  0.75f, 0.0f, 1.0f,
    };
    for (UINT i = 0; i < 12; i++) {
        vb_data[i] = k_verts[i];
    }
    /* Index buffer at offset 256 bytes inside the same upload buffer: [0, 1, 2] (R16_UINT). */
    uint16_t *ib_data = (uint16_t *)((uint8_t *)vb_data + 256);
    ib_data[0] = 0;
    ib_data[1] = 1;
    ib_data[2] = 2;
    ((UnmapFn)vtbl_fn(vb, 9))(vb, 0, 0);
    UINT64 vb_gpu = ((GetGpuVaFn)vtbl_fn(vb, 11))(vb);

    /* 7d. CreatePipelineState (stream, device slot 86) with real RDNA2 VS + PS containers. */
    typedef struct {
        const char *SemanticName;
        UINT SemanticIndex;
        UINT Format;
        UINT InputSlot;
        UINT AlignedByteOffset;
        UINT InputSlotClass;
        UINT InstanceDataStepRate;
    } InputElem;
    InputElem pos_elem = { "POSITION", 0, 2 /* R32G32B32A32_FLOAT */, 0, 0, 0, 0 };

    typedef struct {
        UINT kind;
        UINT pad;
        const void *ptr;
        uint64_t size;
    } SubShaderOrLayout;
    typedef struct {
        UINT kind;
        UINT value;
    } SubU32;
    typedef struct {
        UINT kind;
        UINT formats[8];
        UINT num_rt;
    } SubRtFormats;
    typedef struct {
        UINT kind;
        UINT count;
        UINT quality;
        UINT pad;
    } SubSample;
    typedef struct {
        UINT kind;
        UINT fill_mode;
        UINT cull_mode;
        int32_t front_ccw;
        int32_t depth_bias;
        float depth_bias_clamp;
        float slope_scaled_depth_bias;
        int32_t depth_clip_enable;
        int32_t multisample_enable;
        int32_t aa_line_enable;
        UINT forced_sample_count;
        UINT conservative_raster;
    } SubRaster;
    struct {
        SubShaderOrLayout vs;
        SubShaderOrLayout ps;
        SubShaderOrLayout il;
        SubRaster rast;
        SubU32 topo;
        SubRtFormats rtv;
        SubU32 dsv;
        SubSample samp;
    } __attribute__((packed)) pso_stream = {
        .vs = { 1, 0, k_vs_dxbc, k_vs_dxbc_len },
        .ps = { 2, 0, k_ps_dxbc, k_ps_dxbc_len },
        .il = { 12, 0, &pos_elem, 1 },
        .rast = { 10, 3 /* SOLID */, 1 /* CULL_NONE */, 0, 0, 0.0f, 0.0f, 1, 0, 0, 0, 0 },
        .topo = { 14, 3 /* TRIANGLE */ },
        .rtv = { 15, { 28 /* R8G8B8A8_UNORM */, 0, 0, 0, 0, 0, 0, 0 }, 1 },
        .dsv = { 16, 40 /* D32_FLOAT */ },
        .samp = { 17, 1, 0, 0 },
    };
    struct {
        uint64_t size;
        const void *stream;
    } pso_desc = { sizeof(pso_stream), &pso_stream };
    void *pso = 0;
    hr = ((CreatePipelineStateFn)vtbl_fn(device, 86))(device, &pso_desc, &IID_ID3D12PipelineState, &pso);
    if (hr != 0 || !pso) {
        ExitProcess(32);
    }

    /* 8. CreateRenderTargetView -> slot 20. */
    ((CreateRtvFn)vtbl_fn(device, 20))(device, rt, 0, rtv_handle);

    /* 8b. Depth buffer (64x64 D32_FLOAT) + DSV heap -> device slots 14, 27, 21. */
    HeapDesc dsv_hdesc = { 3 /* DSV */, 1, 0, 0 };
    void *dsv_heap = 0;
    hr = ((CreateDescriptorHeapFn)vtbl_fn(device, 14))(device, &dsv_hdesc, &IID_ID3D12DescriptorHeap, &dsv_heap);
    if (hr != 0 || !dsv_heap) {
        ExitProcess(70);
    }
    UINT64 dsv_handle = ((GetCpuHeapStartFn)vtbl_fn(dsv_heap, 9))(dsv_heap);
    if (!dsv_handle) {
        ExitProcess(71);
    }
    uint32_t ds_desc[14] = {
        3 /* TEX2D */, 0, 0, 0,
        64 /* width */, 0, 64 /* height */, 1 | (1 << 16) /* depth|mips */,
        40 /* D32_FLOAT */, 1 /* sample count */, 0 /* quality */,
        0x105 /* layout */, 2 /* D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL */, 0
    };
    void *ds = 0;
    hr = ((CreateCommittedResourceFn)vtbl_fn(device, 27))(
        device, &def_heap, 0, ds_desc, 0x10 /* DEPTH_WRITE */, 0, &IID_ID3D12Resource, &ds);
    if (hr != 0 || !ds) {
        ExitProcess(72);
    }
    ((CreateDsvFn)vtbl_fn(device, 21))(device, ds, 0, dsv_handle);

    /* 9. CreateFence -> slot 36. */
    void *fence = 0;
    hr = ((CreateFenceFn)vtbl_fn(device, 36))(device, 0, 0, &IID_ID3D12Fence, &fence);
    if (hr != 0 || !fence) {
        ExitProcess(15);
    }

    /* 10-13. Multi-frame check (3 frames with changing root constants) + QPC timer check. */
    int64_t qpc_freq = 0, t0 = 0, t1 = 0;
    if (!QueryPerformanceFrequency(&qpc_freq) || qpc_freq <= 0) {
        ExitProcess(40);
    }
    if (!QueryPerformanceCounter(&t0)) {
        ExitProcess(41);
    }
    if (GetCurrentProcessId() == 0) {
        ExitProcess(42);
    }

    /* Check VirtualAlloc / VirtualProtect / VirtualFree round-trip. */
    uint8_t *vmem = (uint8_t *)VirtualAlloc(0, 65536, 0x3000 /* RESERVE|COMMIT */, 0x04 /* RW */);
    if (!vmem) {
        ExitProcess(43);
    }
    vmem[0] = 0x5A;
    vmem[4096] = 0xA5;
    UINT old_prot = 0;
    if (!VirtualProtect(vmem, 65536, 0x02 /* RO */, &old_prot) || old_prot != 0x04) {
        ExitProcess(44);
    }
    if (vmem[0] != 0x5A || vmem[4096] != 0xA5) {
        ExitProcess(45);
    }
    if (!VirtualFree(vmem, 0, 0x8000 /* RELEASE */)) {
        ExitProcess(46);
    }

    HANDLE ev = CreateEventW(0, 0, 0, 0);
    if (!ev) {
        ExitProcess(21);
    }

    static const float k_frame_colors[3][4] = {
        { 0.2f, 0.6f, 0.8f, 1.0f }, /* [51, 153, 204, 255] */
        { 0.8f, 0.4f, 0.2f, 1.0f }, /* [204, 102, 51, 255] */
        { 0.4f, 0.8f, 0.2f, 1.0f }, /* [102, 204, 51, 255] */
    };
    static const uint8_t k_frame_bytes[3][4] = {
        { 51, 153, 204, 255 },
        { 204, 102, 51, 255 },
        { 102, 204, 51, 255 },
    };
    float red[4] = { 1.0f, 0.0f, 0.0f, 1.0f };
    float vp[6] = { 0.0f, 0.0f, 64.0f, 64.0f, 0.0f, 1.0f };
    int32_t sc[4] = { 0, 0, 64, 64 };
    struct {
        UINT64 buffer_location;
        UINT size_in_bytes;
        UINT stride_in_bytes;
    } vbv = { vb_gpu, 48, 16 };
    CopyLocation dst_loc = { 0 };
    dst_loc.resource = rb;
    dst_loc.kind = 1; /* PLACED_FOOTPRINT */
    dst_loc.offset = 0;
    dst_loc.format = 28; /* R8G8B8A8_UNORM */
    dst_loc.width = 64;
    dst_loc.height = 64;
    dst_loc.depth = 1;
    dst_loc.row_pitch = 256;
    CopyLocation src_loc = { 0 };
    src_loc.resource = rt;
    src_loc.kind = 0; /* SUBRESOURCE_INDEX */

    for (UINT frame = 0; frame < 3; frame++) {
        if (frame > 0) {
            hr = ((ResetAllocFn)vtbl_fn(alloc, 8))(alloc);
            if (hr != 0) {
                ExitProcess(47);
            }
            hr = ((ResetListFn)vtbl_fn(list, 10))(list, alloc, pso);
            if (hr != 0) {
                ExitProcess(48);
            }
        }
        ((ClearRtvFn)vtbl_fn(list, 52))(list, rtv_handle, red, 0, 0);
        ((ClearDsvFn)vtbl_fn(list, 51))(list, dsv_handle, 1 /* DEPTH */, 1.0f, 0, 0, 0);
        ((OmSetRenderTargetsFn)vtbl_fn(list, 50))(list, 1, &rtv_handle, 0, &dsv_handle);
        ((RsSetViewportsFn)vtbl_fn(list, 21))(list, 1, vp);
        ((RsSetScissorsFn)vtbl_fn(list, 22))(list, 1, sc);
        ((SetPipelineStateFn)vtbl_fn(list, 25))(list, pso);
        ((IaSetTopologyFn)vtbl_fn(list, 20))(list, 4 /* TRIANGLELIST */);
        ((IaSetVertexBuffersFn)vtbl_fn(list, 48))(list, 0, 1, &vbv);
        ((SetGraphicsRoot32BitConstantsFn)vtbl_fn(list, 40))(list, 0, 4, k_frame_colors[frame], 0);
        if (frame == 1) {
            /* Frame 1 verifies indexed draw via IASetIndexBuffer + DrawIndexedInstanced. */
            struct {
                UINT64 buffer_location;
                UINT size_in_bytes;
                UINT format;
            } ibv = { vb_gpu + 256, 6, 57 /* R16_UINT */ };
            ((IaSetIndexBufferFn)vtbl_fn(list, 47))(list, &ibv);
            ((DrawIndexedInstancedFn)vtbl_fn(list, 13))(list, 3, 1, 0, 0, 0);
        } else {
            ((DrawInstancedFn)vtbl_fn(list, 12))(list, 3, 1, 0, 0);
        }
        ((CopyTextureRegionFn)vtbl_fn(list, 16))(list, &dst_loc, 0, 0, 0, &src_loc, 0);

        hr = ((CloseFn)vtbl_fn(list, 9))(list);
        if (hr != 0) {
            ExitProcess(19);
        }

        void *lists[1] = { list };
        ((ExecuteCommandListsFn)vtbl_fn(queue, 10))(queue, 1, lists);
        UINT64 target_val = (UINT64)(frame + 1);
        hr = ((QueueSignalFn)vtbl_fn(queue, 14))(queue, fence, target_val);
        if (hr != 0) {
            ExitProcess(20);
        }
        hr = ((SetEventOnCompletionFn)vtbl_fn(fence, 9))(fence, target_val, ev);
        if (hr != 0) {
            ExitProcess(22);
        }
        if (WaitForSingleObject(ev, 5000) != 0) {
            ExitProcess(23);
        }
        if (((GetCompletedValueFn)vtbl_fn(fence, 8))(fence) < target_val) {
            ExitProcess(24);
        }

        uint8_t *mapped = 0;
        hr = ((MapFn)vtbl_fn(rb, 8))(rb, 0, 0, (void **)&mapped);
        if (hr != 0 || !mapped) {
            ExitProcess(26);
        }
        const uint8_t *fg = k_frame_bytes[frame];
        UINT inside_ok = 0, inside_total = 0;
        UINT outside_ok = 0, outside_total = 0;
        for (UINT y = 0; y < 64; y++) {
            float ndc_y = 1.0f - 2.0f * ((float)y + 0.5f) / 64.0f;
            const uint8_t *row = mapped + (UINT64)y * 256;
            for (UINT x = 0; x < 64; x++) {
                float ndc_x = 2.0f * ((float)x + 0.5f) / 64.0f - 1.0f;
                float diag = ndc_x + ndc_y;
                if (diag > -0.0001f && diag < 0.0001f) {
                    continue;
                }
                const uint8_t *px = row + x * 4;
                int inside = (ndc_x > -0.75f && ndc_y > -0.75f && diag < 0.0f);
                if (inside) {
                    inside_total++;
                    if (px[0] == fg[0] && px[1] == fg[1] && px[2] == fg[2] && px[3] == fg[3]) {
                        inside_ok++;
                    }
                } else {
                    outside_total++;
                    if (px[0] == 255 && px[1] == 0 && px[2] == 0 && px[3] == 255) {
                        outside_ok++;
                    }
                }
            }
        }
        ((UnmapFn)vtbl_fn(rb, 9))(rb, 0, 0);
        if (inside_total == 0 || outside_total == 0) {
            ExitProcess(33);
        }
        if (inside_ok != inside_total) {
            ExitProcess(50 + frame);
        }
        if (outside_ok != outside_total) {
            ExitProcess(60 + frame);
        }
    }
    /* 14. A window, and the render target shown in it for a few seconds (PresentX, queue slot 30). */
    {
        WndClass wc = {0};
        wc.cb_size = sizeof(wc);
        wc.wnd_proc = (void *)DefWindowProcA;
        wc.class_name = "hayt-test";
        if (!RegisterClassExA(&wc)) {
            ExitProcess(80);
        }
        HANDLE hwnd = CreateWindowExA(0, "hayt-test", "test", 0x10CF0000u /* overlapped, visible */,
                                      0, 0, 640, 640, 0, 0, 0, 0);
        if (!hwnd) {
            ExitProcess(81);
        }
        void *resources[1] = { rt };
        struct { uint64_t token; uint32_t count; uint32_t pad; void **resources; } plane = { 1, 1, 0, resources };
        for (UINT i = 0; i < 600; i++) {
            plane.token = i + 1;
            if (((PresentFn)vtbl_fn(queue, 30))(queue, 1, &plane, 0) != 0) {
                ExitProcess(82);
            }
            Sleep(16);
        }
    }
    CloseHandle(ev);

    if (!QueryPerformanceCounter(&t1) || t1 < t0) {
        ExitProcess(49);
    }

    /* Release created objects in reverse order. */
    ((ReleaseFn)vtbl_fn(fence, 2))(fence);
    ((ReleaseFn)vtbl_fn(ds, 2))(ds);
    ((ReleaseFn)vtbl_fn(dsv_heap, 2))(dsv_heap);
    ((ReleaseFn)vtbl_fn(pso, 2))(pso);
    ((ReleaseFn)vtbl_fn(vb, 2))(vb);
    ((ReleaseFn)vtbl_fn(rb, 2))(rb);
    ((ReleaseFn)vtbl_fn(rt, 2))(rt);
    ((ReleaseFn)vtbl_fn(rtv_heap, 2))(rtv_heap);
    ((ReleaseFn)vtbl_fn(list, 2))(list);
    ((ReleaseFn)vtbl_fn(alloc, 2))(alloc);
    ((ReleaseFn)vtbl_fn(queue, 2))(queue);
    ((ReleaseFn)vtbl_fn(device, 2))(device);

    ExitProcess(0);
}
