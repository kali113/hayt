// Pipelines that may run from an indirect command buffer (icb-draws.h). Metal takes only a pipeline built with
// supportIndirectCommandBuffers there. Building every one that way would drop every saved pipeline archive, so the
// descriptor of a plain or a mesh pipeline is kept with it, and the second pipeline is built on a queue of its own the
// first time an indirect draw could use it. Until it is there, and if it does not build, the draw loop goes on as before.
//
// HAYT_METAL_ICB_DRAWS: 1 or unset on Apple family 9 and newer (M3 on), 0 off, all: every indirect draw that fits, with
// neither the least number of records nor the density check (for tests). Families 7 and 8 have no mesh draws in
// indirect command buffers and keep the loop.
//
// So does everything under shader validation (MTL_SHADER_VALIDATION): there a buffer offset set between two executions
// does not reach the second, also in a plain Metal program, and the commands the compute program wrote drew nothing,
// with no error.
#pragma once
enum { ICB_OFF, ICB_ON, ICB_ALL };
static int icb_mode(void)
{
    static int mode = -1;
    if (mode < 0) {
        const char *e = getenv("HAYT_METAL_ICB_DRAWS");
        const char *validated = getenv("MTL_SHADER_VALIDATION");
        mode = gpu_family < 1009 || (e && !strcmp(e, "0")) || (validated && atoi(validated)) ? ICB_OFF : e && !strcmp(e, "all") ? ICB_ALL : ICB_ON;
        if (mode) fprintf(stderr, "hayt_metal: sparse indirect draws run from indirect command buffers (Apple family %d%s)\n",
                          gpu_family - 1000, mode == ICB_ALL ? ", all of them" : "");
    }
    return mode;
}

static char icb_descriptor_key, icb_pipeline_key;

// Keeps what `pipeline` was built from. `archive`: its archive kind (Metal 4), or -1 (Metal 3). Not where shader
// libraries are held short (HAYT_LEAN_SHADERS, 16 and 24 GB): a descriptor keeps its libraries alive.
static void icb_remember(id<MTLRenderPipelineState> pipeline, id<NSCopying> descriptor, int archive)
{
    if (!pipeline || prebuild_mode() || lean_shader_libraries() || !icb_mode()) return;
    objc_setAssociatedObject(pipeline, &icb_descriptor_key, @[ [(id)descriptor copy], @(archive) ], OBJC_ASSOCIATION_RETAIN);
}

static id<MTLRenderPipelineState> icb_build(id descriptor, int archive, NSError **error)
{
#if HAYT_HAVE_MTL4
    if (archive >= 0) {
        if (@available(macOS 26.0, *)) {
            if ([descriptor isKindOfClass:[MTL4MeshRenderPipelineDescriptor class]])
                ((MTL4MeshRenderPipelineDescriptor *)descriptor).supportIndirectCommandBuffers = MTL4IndirectCommandBufferSupportStateEnabled;
            else
                ((MTL4RenderPipelineDescriptor *)descriptor).supportIndirectCommandBuffers = MTL4IndirectCommandBufferSupportStateEnabled;
            return mtl4_build_render_pipeline(archive, "indirect-command", descriptor, error);
        }
        return nil;
    }
#endif
    if ([descriptor isKindOfClass:[MTLMeshRenderPipelineDescriptor class]]) {
        MTLMeshRenderPipelineDescriptor *d = descriptor;
        d.supportIndirectCommandBuffers = YES;
        return [device newRenderPipelineStateWithMeshDescriptor:d options:MTLPipelineOptionNone reflection:nil error:error];
    }
    MTLRenderPipelineDescriptor *d = descriptor;
    d.supportIndirectCommandBuffers = YES;
    return [device newRenderPipelineStateWithDescriptor:d error:error];
}

// The pipeline to run `handle`'s draws from an indirect command buffer with, or nil: none yet, or none at all. It lives
// as long as `handle`'s own. Under submit_lock.
static id<MTLRenderPipelineState> icb_variant(u64 handle)
{
    id<MTLRenderPipelineState> own = OBJ(handle);
    if (own.supportIndirectCommandBuffers) return own;
    id made = objc_getAssociatedObject(own, &icb_pipeline_key); // a number: being built, or did not build
    if (made) return [made isKindOfClass:[NSNumber class]] ? nil : made;
    NSArray *from = objc_getAssociatedObject(own, &icb_descriptor_key);
    if (!from) return nil;
    objc_setAssociatedObject(own, &icb_pipeline_key, @0, OBJC_ASSOCIATION_RETAIN);
    static dispatch_queue_t builds;
    if (!builds) builds = dispatch_queue_create("hayt.icb-pipelines", dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_UTILITY, 0));
    dispatch_async(builds, ^{
        @autoreleasepool {
            NSError *error = nil;
            id<MTLRenderPipelineState> p = icb_build(from[0], [from[1] intValue], &error);
            if (p && p.supportIndirectCommandBuffers) {
                objc_setAssociatedObject(own, &icb_pipeline_key, p, OBJC_ASSOCIATION_RETAIN);
            } else {
                static _Atomic u64 failed;
                if (atomic_fetch_add(&failed, 1) < 8)
                    fprintf(stderr, "hayt_metal: no pipeline for indirect command buffers (%s): its draws keep the loop\n",
                            error.localizedDescription.UTF8String ?: "?");
            }
            objc_setAssociatedObject(own, &icb_descriptor_key, nil, OBJC_ASSOCIATION_RETAIN);
        }
    });
    return nil;
}
