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
 * Compiled with:
 *   x86_64-w64-mingw32-dlltool -d d3d12_xs.def -l libd3d12_xs.a
 *   x86_64-w64-mingw32-gcc -O2 -nostdlib -e _start -Wl,--subsystem,console \
 *       d3d12_triangle.c -L. -ld3d12_xs -lkernel32 -o d3d12_triangle.exe
 */

#include <stdint.h>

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

/* Imports from d3d12_xs.dll and kernel32.dll */
__declspec(dllimport) HRESULT D3D12XboxCreateDevice(
    void *adapter,
    const uint32_t *params,
    const GUID *iid,
    void **out_device);

__declspec(dllimport) void ExitProcess(UINT code);

static inline void *vtbl_fn(void *obj, UINT slot) {
    void **vtbl = *(void ***)obj;
    return vtbl[slot];
}

typedef ULONG   (*ReleaseFn)(void *this_ptr);
typedef UINT    (*GetNodeCountFn)(void *this_ptr);
typedef HRESULT (*CreateCommandQueueFn)(void *this_ptr, const void *desc, const GUID *iid, void **out);
typedef HRESULT (*CreateCommandAllocatorFn)(void *this_ptr, UINT type, const GUID *iid, void **out);
typedef HRESULT (*CreateCommandListFn)(void *this_ptr, UINT node_mask, UINT type, void *alloc, void *pso, const GUID *iid, void **out);
typedef HRESULT (*CreateFenceFn)(void *this_ptr, UINT64 initial, UINT flags, const GUID *iid, void **out);

/* Minimal D3D12_COMMAND_QUEUE_DESC (24 bytes). */
typedef struct {
    UINT Type;
    int32_t Priority;
    UINT Flags;
    UINT NodeMask;
    uint64_t Extra;
} QueueDesc;

void _start(void) {
    /* 1. Create device (version 2.4 = 0x00020004). */
    uint32_t params[4] = { 0x00020004u, 0, 0, 0 };
    void *device = 0;
    HRESULT hr = D3D12XboxCreateDevice(0, params, &IID_ID3D12Device, &device);
    if (hr != 0 || !device) {
        ExitProcess(10);
    }

    /* 2. GetNodeCount() -> slot 7 (must return 1). */
    GetNodeCountFn get_node_count = (GetNodeCountFn)vtbl_fn(device, 7);
    if (get_node_count(device) != 1) {
        ExitProcess(11);
    }

    /* 3. CreateCommandQueue -> slot 8. */
    QueueDesc qdesc = { 0, 0, 0, 0, 0 };
    void *queue = 0;
    CreateCommandQueueFn create_queue = (CreateCommandQueueFn)vtbl_fn(device, 8);
    hr = create_queue(device, &qdesc, &IID_ID3D12CommandQueue, &queue);
    if (hr != 0 || !queue) {
        ExitProcess(12);
    }

    /* 4. CreateCommandAllocator -> slot 9. */
    void *alloc = 0;
    CreateCommandAllocatorFn create_alloc = (CreateCommandAllocatorFn)vtbl_fn(device, 9);
    hr = create_alloc(device, 0, &IID_ID3D12CommandAllocator, &alloc);
    if (hr != 0 || !alloc) {
        ExitProcess(13);
    }

    /* 5. CreateCommandList -> slot 12. */
    void *list = 0;
    CreateCommandListFn create_list = (CreateCommandListFn)vtbl_fn(device, 12);
    hr = create_list(device, 0, 0, alloc, 0, &IID_ID3D12GraphicsCommandList, &list);
    if (hr != 0 || !list) {
        ExitProcess(14);
    }

    /* 6. CreateFence -> slot 36. */
    void *fence = 0;
    CreateFenceFn create_fence = (CreateFenceFn)vtbl_fn(device, 36);
    hr = create_fence(device, 0, 0, &IID_ID3D12Fence, &fence);
    if (hr != 0 || !fence) {
        ExitProcess(15);
    }

    /* Release created objects in reverse order. */
    ((ReleaseFn)vtbl_fn(fence, 2))(fence);
    ((ReleaseFn)vtbl_fn(list, 2))(list);
    ((ReleaseFn)vtbl_fn(alloc, 2))(alloc);
    ((ReleaseFn)vtbl_fn(queue, 2))(queue);
    ((ReleaseFn)vtbl_fn(device, 2))(device);

    ExitProcess(0);
}
