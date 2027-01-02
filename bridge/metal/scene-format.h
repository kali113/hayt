// What a captured scene is on disk, shared by the recorder in the bridge (scene-capture.h) and the program that runs one
// again without the title (tools/metal/scene-replay/main.m, docs/scene-replay.md). Original Mac work.
//
// A scene is cut at this library's own entries: the word streams of `submit`, and every object a stream, a heap entry or
// an address in memory can name. Nothing in it is rewritten. The replay gives each buffer and ray structure the GPU
// address it had and each texture, sampler and structure the resource id it had, so the words that hold them stand.
//
// `log.bin`: records, each {kind, bytes of payload} and the payload, padded to 8 bytes. `data.bin`: contents, in pieces
// of at most SCENE_PIECE bytes, LZ4 where that is smaller.
#pragma once
#include <stdint.h>
#include <string.h>
#include <dlfcn.h>
#include <time.h>

#define SCENE_MAGIC 0x31454e4543534848ull
#define SCENE_VERSION 1u
#define SCENE_PAGE 16384u
#define SCENE_PIECE (256u << 10)

enum {
    SR_HEAD = 1,     // struct scene_head
    SR_ENV,          // "NAME=value"
    SR_CONFIG,       // the words of entry 31
    SR_BUFFER,       // struct scene_buffer
    SR_TEXTURE,      // struct scene_texture
    SR_STRUCTURE,    // struct scene_structure
    SR_HEAP,         // struct scene_heap: a private placement heap a handle names
    SR_STATE,        // struct scene_state, then the entry's own arguments; its programs are in the data
    SR_DATA,         // struct scene_data: contents from here on in the order of the records
    SR_SEGMENT,      // struct scene_segment: which memory a run of a shared buffer's pages is (two buffers can show one)
    SR_SUBMIT,       // struct scene_submit, its words, then the bytes its words point to
    SR_REGION,       // the words of entry 11 (a write), then its bytes
    SR_PRESENT,      // struct scene_present
    SR_CHECK,        // struct scene_check: what memory held after the last submission
    SR_END,          // struct scene_end: the capture is whole
};

struct scene_rec { uint64_t kind, bytes; };
struct scene_head { uint64_t magic, version, abi, init_flags, family; char device[64], system[64]; };
struct scene_buffer { uint64_t handle, gpu, length, wrapped, shared, heap, live; };
struct scene_texture {
    uint64_t handle, id, gpu, bytes;
    uint64_t type, format, width, height, depth, levels, samples, layers, usage, storage, optimised;
    uint64_t parent, parent_level, parent_slice, swizzle;   // a view: the texture under it
    uint64_t buffer, offset, row;                           // over a buffer's bytes
    uint64_t heap, heap_offset;                             // placed: the heap's handle (or a buffer's heap), its place
};
struct scene_structure { uint64_t handle, id, gpu, bytes; };
struct scene_heap { uint64_t handle, gpu, bytes; };
enum { SCENE_COMPUTE = 6, SCENE_SAMPLER = 10, SCENE_GRAPHICS = 12, SCENE_DEPTH = 13 };   // the entry that made it
struct scene_state { uint64_t handle, entry, id, bytes, program[3]; };   // program: offset in programs.bin plus 1, or 0
// Addresses are the GPU's. SHARED: memory the processor sees, by the page; PRIVATE: what only the GPU sees.
enum { SCENE_SHARED = 0, SCENE_PRIVATE = 1 };
struct scene_data { uint64_t space, address, length, at, stored; };      // stored 0: zeros; == length: as it is; less: LZ4
struct scene_segment { uint64_t gpu, length, object, offset; };
struct scene_submit { uint64_t words, blobs, blob_bytes, gpu_ns; };      // blobs: {word index, offset, length} each
struct scene_present { uint64_t texture, hash, width, height, frame; };
struct scene_check { uint64_t space, address, length, hash; };     // of a shared page: scene_page_hash
struct scene_end { uint64_t frames, submits, raw_bytes, file_bytes, paused_ns, spare; };

static inline uint64_t scene_mix(uint64_t a, uint64_t b)
{
    unsigned __int128 m = (unsigned __int128)a * b;
    return (uint64_t)m ^ (uint64_t)(m >> 64);
}
// A content hash (not for security): 32 bytes a step.
static inline uint64_t scene_hash(const void *p, size_t n)
{
    const uint8_t *b = (const uint8_t *)p;
    uint64_t h = 0x9e3779b97f4a7c15ull ^ n, g = 0xe7037ed1a0b428dbull, w[4];
    for (; n >= 32; b += 32, n -= 32) {
        memcpy(w, b, 32);
        h = scene_mix(w[0] ^ 0xa0761d6478bd642full, w[1] ^ h);
        g = scene_mix(w[2] ^ 0x8ebc6af09c88c6e3ull, w[3] ^ g);
    }
    if (n) {
        memset(w, 0, 32);
        memcpy(w, b, n);
        h = scene_mix(w[0] ^ 0xa0761d6478bd642full, w[1] ^ h);
        g = scene_mix(w[2] ^ 0x8ebc6af09c88c6e3ull, w[3] ^ g);
    }
    return scene_mix(h ^ 0x589965cc75374cc3ull, g ^ 0x1d8e4e27c47d124full);
}
static inline int scene_zero(const void *p, size_t n)
{
    const uint64_t *w = (const uint64_t *)p;
    size_t k = n / 8, i = 0;
    for (; i + 8 <= k; i += 8)
        if (w[i] | w[i + 1] | w[i + 2] | w[i + 3] | w[i + 4] | w[i + 5] | w[i + 6] | w[i + 7]) return 0;
    for (; i < k; i++) if (w[i]) return 0;
    for (size_t r = k * 8; r < n; r++) if (((const uint8_t *)p)[r]) return 0;
    return 1;
}

// libcompression, found at run time so that no build of the bridge has one more library to name.
typedef size_t (*scene_codec)(uint8_t *, size_t, const uint8_t *, size_t, void *, int);
#define SCENE_LZ4 0x100
static inline scene_codec scene_codec_named(const char *name)
{
    void *lib = dlopen("/usr/lib/libcompression.dylib", RTLD_LAZY);
    return lib ? (scene_codec)dlsym(lib, name) : (scene_codec)0;
}

// The GPU's time of a submission that has ended: handlers add to `word` one command buffer after another (a submission can
// be several), each a little after its end. So until it has moved and then stood still for a while.
static inline uint64_t scene_gpu_time(const _Atomic uint64_t *word, uint64_t before)
{
    uint64_t seen = __c11_atomic_load(word, __ATOMIC_SEQ_CST), still = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    const uint64_t start = still;
    for (;;) {
        struct timespec nap = { 0, 20000 };
        nanosleep(&nap, NULL);
        uint64_t now = clock_gettime_nsec_np(CLOCK_UPTIME_RAW), v = __c11_atomic_load(word, __ATOMIC_SEQ_CST);
        if (v != seen) { seen = v; still = now; }
        if (v != before ? now - still > 400000ull : now - start > 20000000ull) return v - before;
    }
}

// A command is one word, kind | words << 16 (itself counted), and its operands. Some operands are processor addresses of
// bytes the encoder copies: the operand that points, with the length in the one behind it. -1: none.
static inline int scene_pointer_operand(uint64_t kind)
{
    switch (kind) {
    case 1: return 3;    // K_DISPATCH
    case 13: return 1;   // K_ARGS
    case 21: return 11;  // K_INDIRECT
    case 24: return 7;   // K_AMBIENT
    case 54: return 0;   // K_PULL_ARGS
    default: return -1;
    }
}

// Operands that name an object of ours or none, as bits, for the commonest commands: a replay that does not know one of
// these stops ahead of the encoder, which would take the number for an object.
static inline uint64_t scene_handle_operands(uint64_t kind)
{
    switch (kind) {
    case 1: return 1 | 1 << 1 | 1 << 2;                                              // K_DISPATCH
    case 3: return 1 | 1 << 2;                                                       // K_COPY
    case 4: return 1;                                                                // K_FILL
    case 5: return 1 | 1 << 5 | 1 << 10 | 1 << 15 | 1 << 20 | 1 << 25 | 1 << 30 | 1ull << 35 | 1ull << 40 | 1ull << 44;   // K_PASS
    case 7: return 1 | 1 << 1;                                                       // K_RENDER_PIPELINE
    case 13: return 1 << 3 | 1 << 4;                                                 // K_ARGS
    case 15: return 1 << 3;                                                          // K_DRAW_INDEXED
    case 17: return 1 | 1 << 4;                                                      // K_UPLOAD
    case 18: return 1 | 1 << 9;                                                      // K_DOWNLOAD
    case 20: return 1 | 1 << 9;                                                      // K_COPY_TEXTURE
    case 21: return 1 << 1 | 1 << 5;                                                 // K_INDIRECT
    case 29: case 30: return 1;                                                      // K_BUILD_BOTTOM, K_BUILD_TOP
    default: return 0;
    }
}

// Private memory as plain bytes: textures (compressed targets, depth, multisampled and block formats too) and ray
// structures are moved by address, whatever they hold. tools/tests/scene-replay.sh proves it on this Mac.
static const char *const SCENE_MOVE_SOURCE =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "kernel void scene_get(device ulong *out [[buffer(0)]], constant ulong &from [[buffer(1)]], uint i [[thread_position_in_grid]]) {\n"
    "    out[i] = *reinterpret_cast<const device ulong *>(from + ulong(i) * 8ul);\n"
    "}\n"
    "kernel void scene_put(const device ulong *in [[buffer(0)]], constant ulong &to [[buffer(1)]], uint i [[thread_position_in_grid]]) {\n"
    "    *reinterpret_cast<device ulong *>(to + ulong(i) * 8ul) = in[i];\n"
    "}\n"
    "kernel void scene_look(const device ulong *pages [[buffer(0)]], device atomic_uint *out [[buffer(1)]], uint i [[thread_position_in_grid]]) {\n"
    "    uint page = i >> 4, part = i & 15u;\n"
    "    const device uint4 *w = reinterpret_cast<const device uint4 *>(pages[page] + ulong(part) * 1024ul);\n"
    "    uint4 h = part * 0x9E3779B1u + uint4(1u, 2u, 3u, 4u), any = 0u;\n"
    "    for (uint k = 0; k < 64u; k++) {\n"
    "        uint4 v = w[k];\n"
    "        any |= v;\n"
    "        h = (h ^ v) * 0x85EBCA77u;\n"
    "        h = h.yzwx ^ (h >> 15);\n"
    "    }\n"
    "    h = (h ^ (h >> 13)) * 0xC2B2AE3Du;\n"
    "    h ^= h >> 16;\n"
    "    atomic_fetch_add_explicit(out + page * 4u, h.x + h.y * 3u, memory_order_relaxed);\n"
    "    atomic_fetch_add_explicit(out + page * 4u + 1u, h.z + h.w * 3u, memory_order_relaxed);\n"
    "    any.xy |= any.zw;\n"
    "    atomic_fetch_or_explicit(out + page * 4u + 2u, any.x | any.y, memory_order_relaxed);\n"
    "}\n";

// What `scene_look` says of a page, by the processor: 0 for zeros, never 0 or 1 for another.
static inline uint64_t scene_page_hash_of(uint32_t a, uint32_t b, uint32_t any) { return any ? ((uint64_t)b << 32 | a) | 2 : 0; }
static inline uint64_t scene_page_hash(const void *p)
{
    uint32_t a = 0, b = 0, all = 0;
    for (uint32_t part = 0; part < 16; part++) {
        uint32_t w[256], h[4], n[4];
        memcpy(w, (const uint8_t *)p + part * 1024u, 1024);
        for (uint32_t c = 0; c < 4; c++) h[c] = part * 0x9E3779B1u + c + 1;
        for (uint32_t k = 0; k < 256; k += 4) {
            for (int c = 0; c < 4; c++) { all |= w[k + c]; h[c] = (h[c] ^ w[k + c]) * 0x85EBCA77u; }
            for (int c = 0; c < 4; c++) n[c] = h[(c + 1) & 3] ^ (h[c] >> 15);
            memcpy(h, n, 16);
        }
        for (int c = 0; c < 4; c++) { h[c] = (h[c] ^ (h[c] >> 13)) * 0xC2B2AE3Du; h[c] ^= h[c] >> 16; }
        a += h[0] + h[1] * 3; b += h[2] + h[3] * 3;
    }
    return scene_page_hash_of(a, b, all);
}

#ifdef __OBJC__
#import <Metal/Metal.h>
// The address of a texture or ray structure. Metal's headers give one for buffers only; the class of every resource
// answers the same message. Asked for, never assumed: 0 where it does not.
static inline uint64_t scene_address(id<MTLResource> r)
{
    SEL s = @selector(gpuAddress);
    if (![(id)r respondsToSelector:s]) return 0;
    return ((uint64_t (*)(id, SEL))[(NSObject *)r methodForSelector:s])((id)r, s);
}

struct scene_mover {
    __unsafe_unretained id<MTLDevice> device;
    __strong id<MTLCommandQueue> queue;
    __strong id<MTLComputePipelineState> get, put, look;
    __strong id<MTLResidencySet> set;
};
static inline int scene_mover_make(struct scene_mover *m, id<MTLDevice> device, NSUInteger room)
{
    NSError *e = nil;
    m->device = device;
    m->queue = [device newCommandQueue];
    id<MTLLibrary> l = [device newLibraryWithSource:@(SCENE_MOVE_SOURCE) options:nil error:&e];
    id<MTLFunction> g = [l newFunctionWithName:@"scene_get"], p = [l newFunctionWithName:@"scene_put"], k = [l newFunctionWithName:@"scene_look"];
    m->get = g ? [device newComputePipelineStateWithFunction:g error:&e] : nil;
    m->put = p ? [device newComputePipelineStateWithFunction:p error:&e] : nil;
    m->look = k ? [device newComputePipelineStateWithFunction:k error:&e] : nil;
    MTLResidencySetDescriptor *d = [MTLResidencySetDescriptor new];
    d.initialCapacity = room;
    m->set = [device newResidencySetWithDescriptor:d error:&e];
    if (m->set) [m->queue addResidencySet:m->set];
    return m->queue && m->get && m->put && m->look && m->set;
}
struct scene_span { uint64_t gpu, staging, bytes; };
// Moves the spans between their addresses and `staging`; lengths are rounded up to 8 bytes.
static inline int scene_move(struct scene_mover *m, int put, id<MTLBuffer> staging, const struct scene_span *s, size_t n)
{
    id<MTLCommandBuffer> c = [m->queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
    [e setComputePipelineState:put ? m->put : m->get];
    for (size_t i = 0; i < n; i++) {
        [e setBuffer:staging offset:s[i].staging atIndex:0];
        [e setBytes:&s[i].gpu length:8 atIndex:1];
        [e dispatchThreads:MTLSizeMake((s[i].bytes + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    [e endEncoding];
    [c commit];
    [c waitUntilCompleted];
    return c.status == MTLCommandBufferStatusCompleted;
}

// The GPU clocks down while the processor looks at memory or puts it back; then the next submission takes longer than in
// a run that never stands still. So work for `ns` just ahead of it.
static inline void scene_warm(struct scene_mover *m, id<MTLBuffer> bytes, uint64_t ns)
{
    for (uint64_t t0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW); clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - t0 < ns;) @autoreleasepool {
        struct scene_span s[4];
        for (int i = 0; i < 4; i++) s[i] = (struct scene_span){ bytes.gpuAddress, 0, bytes.length & ~255ull };
        scene_move(m, 0, bytes, s, 4);
    }
}

static inline NSUInteger scene_pixel_bytes(MTLPixelFormat f)
{
    switch (f) {
    case MTLPixelFormatRGBA8Unorm: case MTLPixelFormatRGBA8Unorm_sRGB: case MTLPixelFormatBGRA8Unorm:
    case MTLPixelFormatBGRA8Unorm_sRGB: case MTLPixelFormatRGB10A2Unorm: case MTLPixelFormatBGR10A2Unorm:
    case MTLPixelFormatRG11B10Float: case MTLPixelFormatR32Float: case MTLPixelFormatR32Uint: return 4;
    case MTLPixelFormatRGBA16Float: case MTLPixelFormatRGBA16Unorm: return 8;
    default: return 0;
    }
}
// The texture's first level as tight rows, or nil for a format no picture is shown in.
static inline NSData *scene_picture(struct scene_mover *m, id<MTLTexture> t)
{
    NSUInteger texel = t ? scene_pixel_bytes(t.pixelFormat) : 0;
    if (!texel || t.sampleCount > 1) return nil;
    NSUInteger row = t.width * texel, bytes = row * t.height;
    id<MTLBuffer> out = [m->device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> c = [m->queue commandBuffer];
    id<MTLBlitCommandEncoder> e = [c blitCommandEncoder];
    [e copyFromTexture:t sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(t.width, t.height, 1)
              toBuffer:out destinationOffset:0 destinationBytesPerRow:row destinationBytesPerImage:bytes];
    [e endEncoding];
    [c commit];
    [c waitUntilCompleted];
    return c.status == MTLCommandBufferStatusCompleted ? [NSData dataWithBytes:out.contents length:bytes] : nil;
}
#endif
