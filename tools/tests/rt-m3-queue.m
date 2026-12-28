// Standalone Metal cross-queue test for the HAYT_MTL4_RT_M3 handoff: ray structures are built
// on one Metal 3 command queue (as the bridge does on its Metal 3 ray-structure queue), handed
// to a second command queue through an MTLSharedEvent (as the bridge does between the Metal 4
// queue and its Metal 3 queue), and traced there by a compute kernel. Checks that the trace
// sees the structure built on the other queue (ray hits at the expected distance), including
// after the structure is rebuilt with a moved triangle on the first queue and handed back.
//
// Build and run (macOS 26+, Apple GPU family 9+ for the TLAS; also runs on family 10):
//   clang -fobjc-arc -O2 -mmacosx-version-min=15.0 -framework Metal -framework Foundation \
//       tools/tests/rt-m3-queue.m -o /tmp/rt-m3-queue && /tmp/rt-m3-queue
//
// It proves the cross-queue ordering and hand-off only: on M5 Pro (family 10) Metal 4 builds ray
// structures itself, so only an M1/M2 (family 7/8) tester can prove the hardware behaviour the
// switch exists for (Metal 4's own structure builds doing nothing there).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

typedef struct { float x, y, z; } V3;
typedef struct {
    float dist;
    uint32_t prim;
    uint32_t geo;
    uint32_t hit;
} ProbeOut;

static NSString *kShader =
    @"#include <metal_stdlib>\n"
     "#include <metal_raytracing>\n"
     "using namespace metal;\n"
     "using namespace raytracing;\n"
     "struct ProbeOut { float dist; uint prim; uint geo; uint hit; };\n"
     "kernel void rt_probe(device ProbeOut *out [[buffer(0)]],\n"
     "                     primitive_acceleration_structure accel [[buffer(1)]],\n"
     "                     uint tid [[thread_position_in_grid]])\n"
     "{\n"
     "    if (tid != 0) return;\n"
     "    ray r;\n"
     "    r.origin = float3(0.2f, 0.2f, -1.0f);\n"
     "    r.direction = float3(0.0f, 0.0f, 1.0f); // probe from -2\n"
     "    r.min_distance = 0.0f;\n"
     "    r.max_distance = 100.0f;\n"
     "    intersector<triangle_data> probe;\n"
     "    auto res = probe.intersect(r, accel);\n"
     "    ProbeOut h;\n"
     "    h.hit = (res.type == intersection_type::none) ? 0u : 1u;\n"
     "    h.dist = res.distance;\n"
     "    h.prim = res.primitive_id;\n"
     "    h.geo = res.geometry_id;\n"
     "    out[0] = h;\n"
     "}\n";

static id<MTLDevice> g_dev;
static id<MTLCommandQueue> g_build_q, g_trace_q;
static id<MTLSharedEvent> g_event;
static uint64_t g_event_value;
static id<MTLBuffer> g_vb, g_ib, g_inst, g_out;
static id<MTLAccelerationStructure> g_blas, g_tlas;
static id<MTLBuffer> g_blas_scratch, g_tlas_scratch;
static id<MTLComputePipelineState> g_pso;
static MTLAccelerationStructureSizes g_blas_sizes, g_tlas_sizes;

static id<MTLAccelerationStructureCommandEncoder> accel_encoder(id<MTLCommandBuffer> cb) {
    return [cb accelerationStructureCommandEncoder];
}

static void wait_cb(id<MTLCommandBuffer> cb, const char *what) {
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        fprintf(stderr, "rt-m3-queue: %s command buffer failed: %s\n", what,
                cb.error ? cb.error.description.UTF8String : "?");
        exit(2);
    }
}

static MTLAccelerationStructureDescriptor *blas_descriptor(void) {
    MTLAccelerationStructureTriangleGeometryDescriptor *tri =
        [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
    tri.vertexBuffer = g_vb;
    tri.vertexBufferOffset = 0;
    tri.vertexStride = sizeof(V3);
    tri.vertexFormat = MTLAttributeFormatFloat3;
    tri.indexBuffer = g_ib;
    tri.indexBufferOffset = 0;
    tri.indexType = MTLIndexTypeUInt16;
    tri.triangleCount = 1;
    MTLPrimitiveAccelerationStructureDescriptor *d = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
    d.geometryDescriptors = @[tri];
    return d;
}

static MTLAccelerationStructureDescriptor *tlas_descriptor(void) {
    MTLInstanceAccelerationStructureDescriptor *d = [MTLInstanceAccelerationStructureDescriptor descriptor];
    d.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeDefault;
    d.instanceDescriptorBuffer = g_inst;
    d.instanceDescriptorBufferOffset = 0;
    d.instanceCount = 1;
    d.instancedAccelerationStructures = @[g_blas];
    return d;
}

// Builds the bottom and top structure on the first queue, waits for `wait_value` from the trace
// queue first (so the two queues alternate, as the bridge's do), then signals `signal_value`.
static void build_on_queue_a(uint64_t wait_value, uint64_t signal_value) {
    id<MTLCommandBuffer> cb = [g_build_q commandBuffer];
    cb.label = @"build ray structures (queue A)";
    if (wait_value) [cb encodeWaitForEvent:g_event value:wait_value];
    id<MTLAccelerationStructureCommandEncoder> enc = accel_encoder(cb);
    [enc buildAccelerationStructure:g_blas descriptor:blas_descriptor()
                      scratchBuffer:g_blas_scratch scratchBufferOffset:0];
    [enc buildAccelerationStructure:g_tlas descriptor:tlas_descriptor()
                      scratchBuffer:g_tlas_scratch scratchBufferOffset:0];
    [enc endEncoding];
    [cb encodeSignalEvent:g_event value:signal_value];
    wait_cb(cb, "build");
}

// Traces on the second queue: waits for the build queue's event, dispatches the kernel, reads
// the hit back on the CPU and checks it against the triangle's expected distance.
static void trace_on_queue_b(uint64_t wait_value, uint64_t signal_value, float want_dist) {
    id<MTLCommandBuffer> cb = [g_trace_q commandBuffer];
    cb.label = @"trace (queue B)";
    [cb encodeWaitForEvent:g_event value:wait_value];
    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
    [ce setComputePipelineState:g_pso];
    [ce setBuffer:g_out offset:0 atIndex:0];
    [ce setAccelerationStructure:g_tlas atBufferIndex:1];
    [ce dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [ce endEncoding];
    if (signal_value) [cb encodeSignalEvent:g_event value:signal_value];
    wait_cb(cb, "trace");
    ProbeOut h;
    memcpy(&h, g_out.contents, sizeof h);
    if (!h.hit || h.prim != 0 || h.geo != 0 || fabsf(h.dist - want_dist) > 1e-3f) {
        fprintf(stderr, "rt-m3-queue: trace on the second queue missed: hit=%u dist=%.4f (want %.4f) prim=%u geo=%u\n",
                h.hit, h.dist, want_dist, h.prim, h.geo);
        exit(3);
    }
    fprintf(stdout, "rt-m3-queue: trace on queue B after queue A build: hit=%u dist=%.4f (want %.4f)\n",
            h.hit, h.dist, want_dist);
}

int main(void) {
    @autoreleasepool {
        g_dev = MTLCreateSystemDefaultDevice();
        if (!g_dev) { fprintf(stderr, "rt-m3-queue: no Metal device\n"); return 1; }
        if (![g_dev supportsFamily:MTLGPUFamilyApple9]) {
            fprintf(stderr, "rt-m3-queue: ray tracing on Metal needs Apple GPU family 9+ (this is family %ld)\n",
                    (long)3);
            return 77; // skipped
        }
        g_build_q = [g_dev newCommandQueue];
        g_trace_q = [g_dev newCommandQueue];
        g_event = [g_dev newSharedEvent];
        if (!g_build_q || !g_trace_q || !g_event) { fprintf(stderr, "rt-m3-queue: queue/event failed\n"); return 1; }

        // Triangle in the XY plane at z = 0: (0,0,0) (1,0,0) (0,1,0), one instance, identity.
        V3 verts[3] = { {0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f} };
        uint16_t idx[3] = { 0, 1, 2 };
        g_vb = [g_dev newBufferWithBytes:verts length:sizeof verts options:MTLResourceStorageModeShared];
        g_ib = [g_dev newBufferWithBytes:idx length:sizeof idx options:MTLResourceStorageModeShared];
        MTLAccelerationStructureInstanceDescriptor inst;
        memset(&inst, 0, sizeof inst);
        inst.transformationMatrix = (MTLPackedFloat4x3){ { {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {0, 0, 0} } };
        inst.mask = 0xff;
        inst.accelerationStructureIndex = 0;
        g_inst = [g_dev newBufferWithBytes:&inst length:sizeof inst options:MTLResourceStorageModeShared];
        g_out = [g_dev newBufferWithLength:sizeof(ProbeOut) options:MTLResourceStorageModeShared];

        g_blas_sizes = [g_dev accelerationStructureSizesWithDescriptor:blas_descriptor()];
        g_blas = [g_dev newAccelerationStructureWithSize:g_blas_sizes.accelerationStructureSize];
        if (!g_blas) { fprintf(stderr, "rt-m3-queue: bottom structure failed\n"); return 1; }
        g_tlas_sizes = [g_dev accelerationStructureSizesWithDescriptor:tlas_descriptor()];
        g_tlas = [g_dev newAccelerationStructureWithSize:g_tlas_sizes.accelerationStructureSize];
        g_blas_scratch = [g_dev newBufferWithLength:g_blas_sizes.buildScratchBufferSize
                                            options:MTLResourceStorageModePrivate];
        g_tlas_scratch = [g_dev newBufferWithLength:g_tlas_sizes.buildScratchBufferSize
                                            options:MTLResourceStorageModePrivate];
        if (!g_blas || !g_tlas || !g_blas_scratch || !g_tlas_scratch) {
            fprintf(stderr, "rt-m3-queue: structures or scratch failed\n");
            return 1;
        }

        NSError *err = nil;
        id<MTLLibrary> lib = [g_dev newLibraryWithSource:kShader options:nil error:&err];
        if (!lib) { fprintf(stderr, "rt-m3-queue: shader: %s\n", err.description.UTF8String); return 1; }
        g_pso = [g_dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"rt_probe"] error:&err];
        if (!g_pso) { fprintf(stderr, "rt-m3-queue: pipeline: %s\n", err.description.UTF8String); return 1; }

        // 1. Build on queue A, trace on queue B after the shared-event handoff: distance 1.0 (z = 0).
        uint64_t built = ++g_event_value;
        build_on_queue_a(0, built);
        uint64_t traced = ++g_event_value;
        trace_on_queue_b(built, traced, 1.0f);

        // 2. Move the triangle to z = 0.5 and rebuild on queue A after queue B is done with the
        //    structure (queue A waits for queue B's event); trace again on queue B: distance 1.5 (z = 0.5).
        ((V3 *)g_vb.contents)[0].z = 0.5f;
        ((V3 *)g_vb.contents)[1].z = 0.5f;
        ((V3 *)g_vb.contents)[2].z = 0.5f;
        uint64_t rebuilt = ++g_event_value;
        build_on_queue_a(traced, rebuilt);
        uint64_t traced2 = ++g_event_value;
        trace_on_queue_b(rebuilt, traced2, 1.5f);

        // Structures are released here, after both queues' command buffers have completed.
        printf("rt-m3-queue: PASS (build on queue A, trace on queue B, both handoffs seen)\n");
        return 0;
    }
}
