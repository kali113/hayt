// Part of Hayt's ARM64 Metal bridge (bridge-pipelines.h); included in order by bridge.m.
#pragma once
#include "shadow-blur.h"
#include "direct-textures.h"
#include "release-kind.h"
// Bumped whenever a heap-backed texture is released or a texture heap is
// pruned, invalidating cached "heap too full" hints in `alloc_private_texture`.
static _Atomic u64 tex_heap_free_gen = 1;

static void conc_drop(u64 handle);
// Lets go of one handle, in the caller's autorelease pool. Whether it lay in a heap (1), and a texture there (2).
static unsigned release_one(u64 handle)
{
    conc_drop(handle);
    shadowRelease(handle);
    {
        id object = (__bridge_transfer id)(void *)(uintptr_t)handle;
        // Heap-backed resources stay resident via their owning MTLHeap and are
        // never added to or removed from the residency set individually.
        const unsigned kind = release_kind(object);
        int from_heap = (kind & IS_RESOURCE) && [(id<MTLResource>)object heap] != nil;
        int is_tex = (kind & IS_TEXTURE) != 0;
        // Texture views and typed buffer views inherit residency from their parent
        // resource and are never added to the residency set individually.
        int is_view = is_tex && (((id<MTLTexture>)object).parentTexture != nil || ((id<MTLTexture>)object).buffer != nil);
        if (!from_heap && !is_view && (kind & IS_ALLOCATION)) {
            unresident(object);
        }
        if ((kind & IS_HEAP) && ((id<MTLHeap>)object).type == MTLHeapTypePlacement) {
            atomic_fetch_sub(&placed_heaps, 1);
            atomic_fetch_sub(&placed_heap_bytes, (long long)((id<MTLHeap>)object).size);
        }
        if (!from_heap) {
            if (kind & IS_BUFFER) {
                u64 n = ((id<MTLBuffer>)object).length;
                atomic_fetch_sub([((id<MTLBuffer>)object).label isEqualToString:@"w"] ? &mem_wrap : &mem_buf, (long long)n);
            } else if (is_tex && !is_view) {
                atomic_fetch_sub(&mem_tex, (long long)((id<MTLTexture>)object).allocatedSize);
            }
        }
        direct_released(object);
        return from_heap ? is_tex ? 3 : 1 : 0;
    }
}

// After `count` things of a heap were let go, `textures` among them: caches of what is full look again, and empty heaps
// go now and then.
static void released_from_heaps(u64 count, int textures)
{
    if (textures) atomic_fetch_add_explicit(&tex_heap_free_gen, 1, memory_order_release);
    if (!count) return;
    static _Atomic u64 heap_releases = 0;
    static _Atomic u64 last_prune_ns = 0;
    u64 now = now_ns(), last = atomic_load(&last_prune_ns);
    u64 before = atomic_fetch_add(&heap_releases, count);
    if ((before + count) / 256 != before / 256 || now - last > 1000000000ull) {
        atomic_store(&last_prune_ns, now);
        prune_empty_tex_heaps();
    }
}

static NTSTATUS release_handle(void *p)
{
    struct release_args *a = p;
    @autoreleasepool {
        unsigned what = release_one(a->handle);
        released_from_heaps(what & 1, what & 2);
    }
    return 0;
}

// 35: release_handle for `count` handles at `handles` in one call: one way into the library and out, and the heaps looked
// at once. Adapted from earlier GPL-3.0-or-later projects (see NOTICE).
struct release_many_args { u64 handles, count; };
static NTSTATUS release_many(void *p)
{
    struct release_many_args *a = p;
    const u64 *handles = (const u64 *)(uintptr_t)a->handles;
    const u64 began = pace_on() ? now_ns() : 0;
    u64 from_heaps = 0;
    int textures = 0;
    for (u64 base = 0; base < a->count; base += 256) {
        @autoreleasepool {
            for (u64 i = base; i < a->count && i < base + 256; i++) {
                if (!handles[i]) continue;
                unsigned what = release_one(handles[i]);
                from_heaps += what & 1;
                textures |= what & 2;
            }
        }
    }
    @autoreleasepool {
        released_from_heaps(from_heaps, textures);
    }
    if (began) pace_note(&pace_release, now_ns() - began);
    return 0;
}

// An early start (bit 32 of a pipeline's `kind`) skips uncached work.
#define ONLY_CACHED (1ull << 32)
#define WARM_IR_ONLY (1ull << 33)
#define WARM_IR_COMPUTE (1ull << 35)
static _Thread_local int only_cached, not_cached;

// How convert() takes a program: Direct-AIR loads pre-built HAIR MTLB payloads directly.
enum { PLAIN = 0, COMPUTE_PLAIN = 3 };

// The attribute index the reflection gave vertex input `name` (its
// "vertex_inputs" entry's "index"), or -1 if the program reads no such input.
static long vertex_input_index(NSString *json, const char *name)
{
    const char *text = json.UTF8String;
    const char *start = text ? strstr(text, "\"vertex_inputs\":[") : NULL;
    if (!start) return -1;
    const char *end = strchr(start, ']');
    char key[64];
    snprintf(key, sizeof(key), "\"name\":\"%s\"", name);
    const char *at = strstr(start, key);
    if (!at || (end && at > end)) return -1;
    const char *object = at;
    while (object > start && *object != '{') object--;
    const char *index = strstr(object, "\"index\":");
    return index && index < at ? strtol(index + 8, NULL, 10) : -1;
}

// "name":number in a reflection's text, else `otherwise`.
static long number(NSString *json, const char *name, long otherwise)
{
    const char *text = json.UTF8String;
    char key[96];
    snprintf(key, sizeof(key), "\"%s\":", name);
    const char *at = text ? strstr(text, key) : NULL;
    long value;
    return at && sscanf(at + strlen(key), "%ld", &value) == 1 ? value : otherwise;
}

static NSString *ir_cache_key(u64 payload, u64 len, int mode, int dual)
{
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    uint32_t key_mode = (mode == COMPUTE_PLAIN) ? (uint32_t)PLAIN : (uint32_t)mode;
    uint32_t hdr[3] = {key_mode, (uint32_t)dual, (uint32_t)gpu_family};
    CC_SHA256_Update(&ctx, hdr, sizeof(hdr));
    CC_SHA256_Update(&ctx, (const void *)(uintptr_t)payload, (CC_LONG)len);
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, &ctx);
    char hex[CC_SHA256_DIGEST_LENGTH * 2 + 1];
    static const char d[] = "0123456789abcdef";
    for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; i++) {
        hex[i * 2] = d[digest[i] >> 4];
        hex[i * 2 + 1] = d[digest[i] & 15];
    }
    hex[CC_SHA256_DIGEST_LENGTH * 2] = 0;
    return [NSString stringWithUTF8String:hex];
}

// Loads a Direct-AIR HAIR container (embedded MTLB + JSON reflection) into a Metal
// function, deduplicated in the in-memory `ir_cache`.
static _Atomic u64 direct_air_ok, direct_air_fail, direct_air_us;

enum { IR_CACHE_LEAN_CAP = 256 };

static int lean_shader_libraries(void)
{
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("HAYT_LEAN_SHADERS");
        on = e && (!strcmp(e, "1") || !strcmp(e, "libraries")) ? 1 : 0;
        if (on) {
            fprintf(stderr, "hayt_metal: HAYT_LEAN_SHADERS: capping in-memory ir_cache to %d libraries\n",
                    IR_CACHE_LEAN_CAP);
        }
    }
    return on;
}

static id<MTLFunction> convert_as_ex(u64 dxil, u64 len, int mode, long *vertex_output, int dual,
                                     char *err, size_t errlen, NSString **json, struct converted_fn *out_fn)
{
    (void)vertex_output;
    static const uint32_t HAIR_MAGIC = 0x52494148u; // "HAIR"
    if (len < 16 || !dxil) {
        atomic_fetch_add(&direct_air_fail, 1);
        snprintf(err, errlen, "expected Direct-AIR HAIR payload");
        return nil;
    }
    const uint8_t *raw = (const uint8_t *)(uintptr_t)dxil;
    uint32_t h[4];
    memcpy(h, raw, 16);
    if (h[0] != HAIR_MAGIC || (u64)16 + h[1] + h[2] + h[3] != len || h[1] == 0 || h[3] == 0) {
        atomic_fetch_add(&direct_air_fail, 1);
        snprintf(err, errlen, "expected Direct-AIR HAIR payload");
        return nil;
    }
    NSString *probe_ref = h[2] ? [[NSString alloc] initWithBytes:raw + 16 + h[1] length:h[2] encoding:NSUTF8StringEncoding] : nil;
    long hair_dual = probe_ref ? number(probe_ref, "dual", 0) : 0;
    if (dual && !hair_dual) {
        snprintf(err, errlen, "direct AIR shader lacks dual-source metadata");
        return nil;
    }
    u64 t0 = now_ns();
    int lean = lean_shader_libraries();
    NSString *key = ir_cache_key(dxil, len, mode, dual);
    id<MTLLibrary> library = nil;
    NSString *entry = nil, *reflected = nil;
    os_unfair_lock_lock(&ir_cache_lock);
    NSArray *cached = ir_cache[key];
    if (cached && lean && ir_cache_order) {
        NSUInteger idx = [ir_cache_order indexOfObject:key];
        if (idx != NSNotFound && idx + 1 < ir_cache_order.count) {
            [ir_cache_order removeObjectAtIndex:idx];
            [ir_cache_order addObject:key];
        }
    }
    os_unfair_lock_unlock(&ir_cache_lock);
    if (cached) {
        library = cached[0];
        entry = cached[1];
        NSString *r = cached[2];
        reflected = r.length ? r : nil;
    } else {
        entry = [[NSString alloc] initWithBytes:raw + 16 length:h[1] encoding:NSUTF8StringEncoding];
        reflected = probe_ref;
        dispatch_data_t data = dispatch_data_create(raw + 16 + h[1] + h[2], h[3], NULL, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
        NSError *lib_err = nil;
        library = [device newLibraryWithData:data error:&lib_err];
        if (!library || !entry) {
            atomic_fetch_add(&direct_air_fail, 1);
            snprintf(err, errlen, "direct AIR newLibraryWithData: %s",
                     lib_err.localizedDescription.UTF8String ?: "?");
            return nil;
        }
        u64 evicted_now = 0;
        NSUInteger kept_now = 0;
        os_unfair_lock_lock(&ir_cache_lock);
        if (!ir_cache[key]) {
            if (lean) {
                if (!ir_cache_order) ir_cache_order = [NSMutableArray new];
                while (ir_cache_order.count >= IR_CACHE_LEAN_CAP) {
                    NSString *old = ir_cache_order[0];
                    [ir_cache_order removeObjectAtIndex:0];
                    [ir_cache removeObjectForKey:old];
                    evicted_now = atomic_fetch_add(&ir_cache_evicted, 1) + 1;
                }
                [ir_cache_order addObject:key];
            }
            ir_cache[key] = @[library, entry, reflected ?: @""];
            kept_now = ir_cache.count;
        }
        os_unfair_lock_unlock(&ir_cache_lock);
        if (evicted_now == 1 || (evicted_now > 0 && (evicted_now % 500) == 0)) {
            fprintf(stderr, "hayt_metal: HAYT_LEAN_SHADERS: ir_cache=%lu cap=%d evicted=%llu\n",
                    (unsigned long)kept_now, IR_CACHE_LEAN_CAP, (unsigned long long)evicted_now);
        }
        atomic_fetch_add(&direct_air_ok, 1);
        atomic_fetch_add(&direct_air_us, (now_ns() - t0) / 1000);
    }
    if (json) *json = reflected;
    id<MTLFunction> function = [library newFunctionWithName:entry];
    if (!function) {
        atomic_fetch_add(&direct_air_fail, 1);
        snprintf(err, errlen, "direct AIR missing function %s", entry.UTF8String ?: "?");
        return nil;
    }
    if (out_fn) {
        long hmask = reflected ? number(reflected, "heaps", 7) : 7;
        out_fn->fn = function;
        out_fn->lib = library;
        out_fn->entry = entry;
        out_fn->constants = nil;
        out_fn->is_direct_air = 1;
        out_fn->heap_mask = (uint8_t)(hmask & 7);
        out_fn->air = raw + 16 + h[1] + h[2];
        out_fn->air_len = h[3];
        out_fn->cache_key = key;
    }
    return function;
}

static id<MTLFunction> convert_as(u64 dxil, u64 len, int mode, long *vertex_output, int dual, char *err, size_t errlen, NSString **json)
{
    return convert_as_ex(dxil, len, mode, vertex_output, dual, err, errlen, json, NULL);
}

static id<MTLFunction> convert(u64 dxil, u64 len, char *err, size_t errlen, NSString **json)
{
    return convert_as_ex(dxil, len, PLAIN, NULL, 0, err, errlen, json, NULL);
}

// "name":[x,y,z] in a reflection's text, into `out`.
static void three(NSString *json, const char *name, u64 *out)
{
    const char *text = json.UTF8String;
    char key[64];
    snprintf(key, sizeof(key), "\"%s\":[", name);
    const char *at = text ? strstr(text, key) : NULL;
    unsigned x = 0, y = 0, z = 0;
    if (at && sscanf(at + strlen(key), "%u,%u,%u", &x, &y, &z) == 3) {
        out[0] = x;
        out[1] = y;
        out[2] = z;
    }
}

// 6: a compute pipeline from a DXIL container that carries its root
// signature; `threads` is its thread-group size.
struct pipeline_args { u64 kind, dxil, len, ok, handle, threads_x, threads_y, threads_z, convert_us, build_us; char err[256]; };
// The blit option that moves a combined depth-stencil texture's depth plane
// to or from a buffer (Metal refuses such a blit without one); none for any
// other texture (HAYT_METAL_DEPTH_PLANE_COPY).
static MTLBlitOption depth_plane_option(id<MTLTexture> t)
{
    switch (t.pixelFormat) {
    case MTLPixelFormatDepth32Float_Stencil8:
    case MTLPixelFormatDepth24Unorm_Stencil8:
        return MTLBlitOptionDepthFromDepthStencil;
    default:
        return MTLBlitOptionNone;
    }
}

// HAYT_METAL_CONCURRENT_PIPES=<fnv,fnv,...> (the FNV-1a hashes `HAYT_METAL_GPU_TIMES=1` logs for each
// compute pipeline): runs of dispatches of these pipelines go to a concurrent encoder instead of the serial one
// (their dispatches may overlap; the title's own barriers still apply, and the encoders stay ordered by fences).
// Only for pipelines whose dispatches write independent cells; off by default.
// A released handle's address is reused by later objects, so release drops it from the list.
static u64 conc_handles[64];
static int conc_n;
static os_unfair_lock conc_lock = OS_UNFAIR_LOCK_INIT;
static int conc_pipe(u64 handle)
{
    int found = 0;
    os_unfair_lock_lock(&conc_lock);
    for (int i = 0; i < conc_n; i++) if (conc_handles[i] == handle) found = 1;
    os_unfair_lock_unlock(&conc_lock);
    return found;
}
static void conc_drop(u64 handle)
{
    if (!conc_n) return;
    os_unfair_lock_lock(&conc_lock);
    for (int i = 0; i < conc_n; i++) if (conc_handles[i] == handle) { conc_handles[i] = conc_handles[--conc_n]; break; }
    os_unfair_lock_unlock(&conc_lock);
}

#include "hair-exchange.h"

static NTSTATUS make_pipeline(void *p)
{
    struct pipeline_args *a = p;
    only_cached = (a->kind & ONLY_CACHED) != 0;
    int warm_ir = (a->kind & WARM_IR_ONLY) != 0;
    int warm_ir_compute = (a->kind & WARM_IR_COMPUTE) != 0;
    not_cached = 0;
    const unsigned rays = a->kind & TRACES_RAYS ? RAYS_BIND_BIT : 0;
    a->kind &= ~(ONLY_CACHED | WARM_IR_ONLY | WARM_IR_COMPUTE | TRACES_RAYS);
    if (a->kind != 0) {
        SAY(a->err, "pipeline kind %llu: use the graphics entry", a->kind);
        return 0;
    }
    @autoreleasepool {
        u64 t = now_ns();
        NSString *json = nil;
        struct converted_fn cfn = {0};
        id<MTLFunction> function = convert_as_ex(
            a->dxil, a->len, (!warm_ir || warm_ir_compute) ? COMPUTE_PLAIN : PLAIN,
            NULL, 0, a->err, sizeof(a->err), &json, &cfn);
        a->convert_us = (now_ns() - t) / 1000;
        if (!function) {
            a->ok = not_cached ? 2 : 0;
            return 0;
        }
        if (warm_ir) {
            a->handle = 0;
            a->ok = 1;
            return 0;
        }
        COMPILE_PROGRAMS(&cfn, NULL);
        three(json, "tg_size", &a->threads_x);
        t = now_ns();
        NSError *error = nil;
        id<MTLComputePipelineState> pipeline = nil;
        if (@available(macOS 26.0, *)) {
            if (!prebuild_mode() && a->len == 281460 && a->threads_x == 8 && a->threads_y == 8 && a->threads_z == 1) {
                pipeline = exchangePipeline((const void *)(uintptr_t)a->dxil);
                // A cache-only probe must leave the variant pending for first use.
                if (not_cached) {
                    a->ok = 2;
                    return 0;
                }
            }
        }
        u64 tx = a->threads_x, ty = a->threads_y ? a->threads_y : 1, tz = a->threads_z ? a->threads_z : 1;
        u64 cthreads = tx * ty * tz;
        int mtl4_transient_fail = 0;
#if HAYT_HAVE_MTL4
        if (!pipeline && mtl4_compiler_active && mtl4_compilers[ARCHIVE_KIND_COMPUTE][0]) {
            if (@available(macOS 26.0, *)) {
                MTL4ComputePipelineDescriptor *d4 = [MTL4ComputePipelineDescriptor new];
                d4.computeFunctionDescriptor = mtl4_fn_desc(&cfn);
                if (cthreads > 0 && cthreads <= 1024) {
                    d4.maxTotalThreadsPerThreadgroup = (NSUInteger)cthreads;
                    if ((cthreads & 31) == 0) d4.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
                }
                apply_compute_hints(d4, tx, ty, tz);
                int has_arc = use_mtl4_archive_kind(ARCHIVE_KIND_COMPUTE);
                if (has_arc) pipeline = mtl4_lookup_compute_archive(d4);
                if (pipeline) {
                    atomic_fetch_add(&archive_hits, 1);
                } else {
                    if (has_arc) atomic_fetch_add(&archive_misses, 1);
                    MTL4CompilerTaskOptions *opts4 = mtl4_lookup_options(ARCHIVE_KIND_COMPUTE);
                    __block int compiled_slot = 0;
                    __block u64 dirty_after = 0;
                    // Apple 10+ compute-miss admission gate (first measured on
                    // one 48 GiB M5 Pro).
                    // A compute miss must fit the compute serializer pool before
                    // competing with other kinds for the shared service permits.
                    // Leave archive hits, prebuild and transient retries intact.
                    static dispatch_semaphore_t compute_admission;
                    static dispatch_once_t admission_once;
                    dispatch_once(&admission_once, ^{
                        if (gpu_family >= 1010 && !prebuild_mode() && mtl4_serializers[ARCHIVE_KIND_COMPUTE][0]) {
                            compute_admission = dispatch_semaphore_create(mtl4_slot_count);
                        }
                    });
                    if (compute_admission) dispatch_semaphore_wait(compute_admission, DISPATCH_TIME_FOREVER);
                    pipeline = compile_with_retry("compute-mtl4", &error, d4, ^id(NSError **e) {
                        int s = mtl4_acquire_slot_wrlock(ARCHIVE_KIND_COMPUTE);
                        id<MTL4Compiler> comp4 = mtl4_compilers[ARCHIVE_KIND_COMPUTE][s];
                        id<MTLComputePipelineState> pso = [comp4 newComputePipelineStateWithDescriptor:d4 compilerTaskOptions:opts4 error:e];
                        if (pso && mtl4_serializers[ARCHIVE_KIND_COMPUTE][s]) {
                            compiled_slot = s;
                            dirty_after = atomic_fetch_add_explicit(&mtl4_slot_dirty[ARCHIVE_KIND_COMPUTE][s], 1, memory_order_acq_rel) + 1;
                        }
                        pthread_rwlock_unlock(&mtl4_slot_rwlock[ARCHIVE_KIND_COMPUTE][s]);
                        return pso;
                    });
                    if (compute_admission) dispatch_semaphore_signal(compute_admission);
                    if (pipeline) {
                        atomic_fetch_add(&archive_added, 1);
                        if (dirty_after) schedule_mtl4_archive_flush(ARCHIVE_KIND_COMPUTE, compiled_slot, dirty_after);
                    } else if (is_transient_compiler_error(error)) {
                        mtl4_transient_fail = 1;
                    } else {
                        static _Atomic u64 mtl4_c_fb;
                        if (atomic_fetch_add(&mtl4_c_fb, 1) < 8)
                            fprintf(stderr, "hayt_metal: MTL4Compiler compute failed (%s); falling back to Metal 3\n",
                                    error.localizedDescription.UTF8String ?: "?");
                        error = nil;
                    }
                }
            }
        }
#endif
        if (!pipeline && !mtl4_transient_fail) {
            MTLComputePipelineDescriptor *cd = [MTLComputePipelineDescriptor new];
            cd.computeFunction = cfn.fn;
            if (cthreads > 0 && cthreads <= 1024) {
                cd.maxTotalThreadsPerThreadgroup = (NSUInteger)cthreads;
                if ((cthreads & 31) == 0) cd.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
            }
            apply_compute_hints(cd, tx, ty, tz);
            if (!mtl4_compiler_active && use_binary_archive_kind(ARCHIVE_KIND_COMPUTE)) {
                cd.binaryArchives = read_archives_by_kind[ARCHIVE_KIND_COMPUTE];
                pipeline = [device newComputePipelineStateWithDescriptor:cd options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:nil];
            }
            if (pipeline) {
                atomic_fetch_add(&archive_hits, 1);
            } else {
                if (!mtl4_compiler_active && use_binary_archive_kind(ARCHIVE_KIND_COMPUTE)) atomic_fetch_add(&archive_misses, 1);
                cd.binaryArchives = nil;
                if (!mtl4_compiler_active && prebuild_mode() && archive_write_enabled()) {
                    if (!prebuild_archive_add(ARCHIVE_KIND_COMPUTE, "compute", cd,
                        ^BOOL(id<MTLBinaryArchive> wa, NSError **e) {
                            return [wa addComputePipelineFunctionsWithDescriptor:cd error:e];
                        }, &error)) {
                        SAY(a->err, "pipeline: %s", error.localizedDescription.UTF8String ?: "?");
                        return 0;
                    }
                    a->build_us = (now_ns() - t) / 1000;
                    a->handle = 0;
                    a->ok = 1;
                    return 0;
                }
                pipeline = compile_with_retry("compute", &error, cd, ^id(NSError **e) {
                    return [device newComputePipelineStateWithDescriptor:cd options:MTLPipelineOptionNone reflection:nil error:e];
                });
                if (pipeline && !mtl4_compiler_active) {
                    atomic_fetch_add(&archive_added, 1);
                    enqueue_archive_add(ARCHIVE_KIND_COMPUTE, ^(id<MTLBinaryArchive> wa, NSString *wp) {
                        NSError *e = nil;
                        if (![wa addComputePipelineFunctionsWithDescriptor:cd error:&e])
                            archive_warn(&archive_add_failures, "compute pipeline registration", wp, e.localizedDescription.UTF8String);
                    });
                }
            }
        }
        a->build_us = (now_ns() - t) / 1000;
        if (!pipeline) {
            SAY(a->err, "pipeline: %s", error.localizedDescription.UTF8String ?: "?");
            return 0;
        }
        if (mtl4_compiler_active && prebuild_mode()) {
            a->handle = 0;
            a->ok = 1;
            return 0;
        }
        if (cfn.is_direct_air) {
            objc_setAssociatedObject(pipeline, &direct_air_bind_key,
                                     @((unsigned)(0x80u | (cfn.heap_mask & 7u)) | rays),
                                     OBJC_ASSOCIATION_RETAIN_NONATOMIC);
        }
        a->handle = hand_out(pipeline);
        const char *conc_list = getenv("HAYT_METAL_CONCURRENT_PIPES");
        const char *shadow = a->len == 3860 && a->threads_x == 8 && a->threads_y == 8 &&
                             a->threads_z == 1 ? getenv("HAYT_SHADOW_26") : NULL;
        BOOL blur = shadow && !strcmp(shadow, "1");
        if (blur || conc_list || getenv("HAYT_METAL_GPU_TIMES")) {
            u64 h = 1469598103934665603ull;
            for (u64 i = 0; i < a->len; i++) h = (h ^ ((const unsigned char *)(uintptr_t)a->dxil)[i]) * 1099511628211ull;
            if (blur) shadowPrepare(device, a->handle, h);
            if (getenv("HAYT_METAL_GPU_TIMES"))
                fprintf(stderr, "hayt_metal: compute pipeline %#llx dxil %llu bytes fnv %016llx\n", a->handle, a->len, h);
            char hex[17];
            snprintf(hex, sizeof hex, "%016llx", h);
            if (conc_list && strcasestr(conc_list, hex) && conc_n < 64) {
                os_unfair_lock_lock(&conc_lock);
                conc_handles[conc_n++] = a->handle;
                os_unfair_lock_unlock(&conc_lock);
                fprintf(stderr, "hayt_metal: pipeline %#llx (fnv %s) dispatches concurrently (HAYT_METAL_CONCURRENT_PIPES)\n", a->handle, hex);
            }
        }
        a->ok = 1;
    }
    return 0;
}

// 12: a render pipeline: kind 1, a vertex and a fragment program; kind 2, a
// mesh and a fragment program (no object stage); kind 3, a vertex, a
// geometry and a fragment program, through the converter's geometry
// emulation (the vertex program as an object function, the geometry
// program as a mesh function). `fragment` may be 0 (depth only). Formats are MTLPixelFormat values; each `blend` word packs
// one target's state: enabled (bit 0), source and destination factors and
// operation for colour (bits 1-5, 6-10, 11-13) and alpha (14-18, 19-23,
// 24-26), and the MTLColorWriteMask (27-30). `topology` is the input
// MTLPrimitiveTopologyClass of a vertex pipeline. `threads` returns a mesh
// program's thread-group size; for kind 3, the vertices an object thread
// group runs (whole triangles whose outputs fit the payload), the input
// triangles a mesh thread group takes and the geometry program's instances.
// A vertex input of an input layout: the converter's name for it (the
// semantic in lower case and its index), MTLVertexFormat, byte offset, the
// title's vertex buffer slot, per instance, instance step rate.
struct vertex_input { char name[40]; u64 format, offset, slot, instanced, step_rate; };
struct graphics_args {
    u64 kind, first, first_len, geometry, geometry_len, fragment, fragment_len;
    u64 colors[8], depth, stencil, samples, alpha_to_coverage, topology, blend[8];
    u64 inputs;
    struct vertex_input input[16];
    u64 ok, handle, threads[3], convert_us, build_us;
    char err[256];
};
// Premultiplied RGBA over a loaded target: one, one minus source alpha,
// add, for both colour and alpha. This says nothing about the shader's identity.
static BOOL fg_composite_blend(const struct graphics_args *a)
{
    if (a->kind != 1 || !a->fragment || a->depth || a->stencil || a->samples != 1 || a->alpha_to_coverage)
        return NO;
    for (int i = 1; i < 8; ++i) if (a->colors[i]) return NO;
    const u64 over = 1 | (MTLBlendFactorOne << 1) | (MTLBlendFactorOneMinusSourceAlpha << 6)
        | (MTLBlendFactorOne << 14) | (MTLBlendFactorOneMinusSourceAlpha << 19)
        | ((u64)MTLColorWriteMaskAll << 27);
    if (a->colors[0] == MTLPixelFormatRGBA8Unorm)
        return a->blend[0] == over;
    if (a->colors[0] == MTLPixelFormatRGB10A2Unorm || a->colors[0] == MTLPixelFormatBGR10A2Unorm) {
        u64 b = a->blend[0];
        u64 srgb = (b >> 1) & 31, drgb = (b >> 6) & 31, orgb = (b >> 11) & 7, mask = (b >> 27) & 15;
        return (b & 1)
            && (srgb == MTLBlendFactorOne || srgb == MTLBlendFactorSourceAlpha)
            && drgb == MTLBlendFactorOneMinusSourceAlpha
            && orgb == MTLBlendOperationAdd
            && (mask & 7) == 7;
    }
    return NO;
}

#include "wire-overlay.h"
#include "lamp-grid.h"
#include "icb-pipelines.h"
static NTSTATUS make_graphics(void *p)
{
    struct graphics_args *a = p;
    only_cached = (a->kind & ONLY_CACHED) != 0;
    not_cached = 0;
    int wire = (a->kind & WIRE_OVERLAY) != 0;
    a->kind &= ~(ONLY_CACHED | WIRE_OVERLAY);
    const u64 apart = lamp_layers_may(a->kind) ? APART : 0;
    a->kind &= ~APART;
    @autoreleasepool {
        u64 t = now_ns();
        NSString *json = nil;
        struct converted_fn first_fn = {0}, frag_fn = {0};
        int fused_geom = (a->kind == 3);
        if (a->kind == 3 && a->geometry_len != 0) {
            SAY(a->err, "non-fused geometry emulation retired; expected fused Direct-AIR HAIR");
            return 0;
        }
        id<MTLFunction> first = convert_as_ex(a->first, a->first_len, PLAIN, NULL, 0, a->err, sizeof(a->err), &json, &first_fn);
        // HAYT_WIRE_OVERLAY: the title's vertex or mesh program with the coverage fragment program.
        if (wire) {
            if (!first || (a->kind != 1 && a->kind != 2)) {
                if (first) SAY(a->err, "wire overlay: graphics kind %llu", a->kind);
                a->ok = not_cached ? 2 : 0;
                return 0;
            }
            if (a->kind == 2) three(json, "num_threads", a->threads);
            id<MTLRenderPipelineState> pipeline = wire_overlay_pipeline(first, a->kind == 2, a->topology, a->threads,
                                                                        a->colors, a->blend, a->err, sizeof(a->err));
            a->convert_us = (now_ns() - t) / 1000;
            if (!pipeline) return 0;
            a->handle = hand_out(pipeline);
            a->ok = 1;
            return 0;
        }
        // Dual-source blending: the first target's blending reads the
        // second source (MTLBlendFactorSource1Color to
        // OneMinusSource1Alpha, 15 to 18).
        static const int factors_at[] = {1, 6, 14, 19};
        int dual = 0;
        for (int i = 0; i < 4 && (a->blend[0] & 1); i++) {
            u64 factor = a->blend[0] >> factors_at[i] & 31;
            dual |= factor >= 15 && factor <= 18;
        }
        id<MTLFunction> fragment = first && a->fragment
            ? convert_as_ex(a->fragment, a->fragment_len, PLAIN, NULL, dual, a->err, sizeof(a->err), NULL, &frag_fn) : nil;
        a->convert_us = (now_ns() - t) / 1000;
        if (!first || (a->fragment && !fragment)) {
            a->ok = not_cached ? 2 : 0;
            return 0;
        }
            COMPILE_PROGRAMS(&first_fn, &frag_fn);
            t = now_ns();
            NSError *error = nil;
            id<MTLRenderPipelineState> pipeline = nil;
            void (^targets)(MTLRenderPipelineColorAttachmentDescriptorArray *) = ^(MTLRenderPipelineColorAttachmentDescriptorArray *colors) {
                for (int i = 0; i < 8; i++) {
                    if (!a->colors[i]) continue;
                    MTLRenderPipelineColorAttachmentDescriptor *c = colors[i];
                    u64 b = a->blend[i];
                    c.pixelFormat = (MTLPixelFormat)a->colors[i];
                    c.blendingEnabled = b & 1;
                    c.sourceRGBBlendFactor = (MTLBlendFactor)(b >> 1 & 31);
                    c.destinationRGBBlendFactor = (MTLBlendFactor)(b >> 6 & 31);
                    c.rgbBlendOperation = (MTLBlendOperation)(b >> 11 & 7);
                    c.sourceAlphaBlendFactor = (MTLBlendFactor)(b >> 14 & 31);
                    c.destinationAlphaBlendFactor = (MTLBlendFactor)(b >> 19 & 31);
                    c.alphaBlendOperation = (MTLBlendOperation)(b >> 24 & 7);
                    c.writeMask = (MTLColorWriteMask)(b >> 27 & 15);
                }
            };
            if (a->kind == 1) {
                MTLVertexDescriptor *vdesc = nil;
                if (a->inputs) {
                    vdesc = [MTLVertexDescriptor vertexDescriptor];
                    for (u64 i = 0; i < a->inputs && i < 16; i++) {
                        const struct vertex_input *e = &a->input[i];
                        char name[41];
                        memcpy(name, e->name, 40);
                        name[40] = 0;
                        long index = vertex_input_index(json, name);
                        if (index < 0) continue;
                        MTLVertexAttributeDescriptor *at = vdesc.attributes[11 + index];
                        at.format = (MTLVertexFormat)e->format;
                        at.offset = e->offset;
                        at.bufferIndex = 6 + e->slot;
                        MTLVertexBufferLayoutDescriptor *l = vdesc.layouts[6 + e->slot];
                        l.stride = MTLBufferLayoutStrideDynamic;
                        if (!e->instanced) {
                            l.stepFunction = MTLVertexStepFunctionPerVertex;
                        } else if (e->step_rate) {
                            l.stepFunction = MTLVertexStepFunctionPerInstance;
                            l.stepRate = e->step_rate;
                        } else {
                            l.stepFunction = MTLVertexStepFunctionConstant;
                            l.stepRate = 0;
                        }
                    }
                }
#if HAYT_HAVE_MTL4
                if (mtl4_compiler_active && mtl4_compilers[ARCHIVE_KIND_RENDER][0]) {
                    if (@available(macOS 26.0, *)) {
                        u64 in_n = a->inputs < 16 ? a->inputs : 16;
                        NSData *dkey = MTL4_PSO_DEDUP_KEY(a, 1, dual, a->topology | apart, 0, 0, in_n ? a->input : NULL, in_n * sizeof(a->input[0]));
                        MTL4_PSO_PREBUILD_SKIP(dkey, a, t);
                        if (!(pipeline = mtl4_pso_cache_get(dkey))) {
                            MTL4RenderPipelineDescriptor *d4 = [MTL4RenderPipelineDescriptor new];
                            d4.vertexFunctionDescriptor = mtl4_fn_desc(&first_fn);
                            d4.fragmentFunctionDescriptor = fragment ? mtl4_fn_desc(&frag_fn) : nil;
                            mtl4_fill_color_attachments(d4.colorAttachments, a->colors, a->blend);
                            d4.rasterSampleCount = a->samples ? a->samples : 1;
                            d4.alphaToCoverageState = a->alpha_to_coverage ? MTL4AlphaToCoverageStateEnabled : MTL4AlphaToCoverageStateDisabled;
                            int has_col4 = 0;
                            for (int ci = 0; ci < 8; ci++) if (a->colors[ci]) { has_col4 = 1; break; }
                            d4.rasterizationEnabled = (fragment != nil || has_col4 || a->depth != 0 || a->stencil != 0) ? YES : NO;
                            d4.inputPrimitiveTopology = (MTLPrimitiveTopologyClass)a->topology;
                            if (vdesc) d4.vertexDescriptor = vdesc;
                            if (apart) d4.maxVertexAmplificationCount = 2;      // lamp-grid.h
                            NSData *fkey = mtl4_flex_pso_on() ? MTL4_FLEX_BASE_KEY(a, 1, a->topology | apart, 0, 0, in_n ? a->input : NULL, in_n * sizeof(a->input[0])) : nil;
                            pipeline = mtl4_build_render_pipeline_dedup_flex(ARCHIVE_KIND_RENDER, "render-mtl4", dkey, d4, fkey, a->colors, dual, &error);
                            if (!apart) icb_remember(pipeline, d4, ARCHIVE_KIND_RENDER);
                        }
                        if (pipeline && prebuild_mode()) {
                            a->build_us = (now_ns() - t) / 1000;
                            a->handle = 0;
                            a->ok = 1;
                            return 0;
                        }
                        if (!pipeline && is_transient_compiler_error(error)) {
                            a->build_us = (now_ns() - t) / 1000;
                            SAY(a->err, "pipeline: %s", error.localizedDescription.UTF8String ?: "?");
                            return 0;
                        }
                        if (!pipeline) error = nil;
                    }
                }
#endif
                if (!pipeline) {
                    MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
                    d.vertexFunction = first_fn.fn;
                    d.fragmentFunction = frag_fn.fn;
                    targets(d.colorAttachments);
                    d.depthAttachmentPixelFormat = (MTLPixelFormat)a->depth;
                    d.stencilAttachmentPixelFormat = (MTLPixelFormat)a->stencil;
                    d.rasterSampleCount = a->samples ? a->samples : 1;
                    d.alphaToCoverageEnabled = a->alpha_to_coverage != 0;
                    d.inputPrimitiveTopology = (MTLPrimitiveTopologyClass)a->topology;
                    if (vdesc) d.vertexDescriptor = vdesc;
                    if (apart) d.maxVertexAmplificationCount = 2;               // lamp-grid.h
                    if (!mtl4_compiler_active && use_binary_archive_kind(ARCHIVE_KIND_RENDER)) {
                        d.binaryArchives = read_archives_by_kind[ARCHIVE_KIND_RENDER];
                        pipeline = [device newRenderPipelineStateWithDescriptor:d options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:nil];
                    }
                    if (pipeline) {
                        atomic_fetch_add(&archive_hits, 1);
                    } else {
                        if (!mtl4_compiler_active && use_binary_archive_kind(ARCHIVE_KIND_RENDER)) atomic_fetch_add(&archive_misses, 1);
                        d.binaryArchives = nil;
                        int has_color = 0;
                        for (int ci = 0; ci < 8; ci++) if (a->colors[ci] && ((a->blend[ci] >> 27) & 15)) has_color = 1;
                        if (!mtl4_compiler_active && prebuild_mode() && archive_write_enabled() && fragment && has_color) {
                            if (!prebuild_archive_add(ARCHIVE_KIND_RENDER, "render", d,
                                ^BOOL(id<MTLBinaryArchive> wa, NSError **e) {
                                    return [wa addRenderPipelineFunctionsWithDescriptor:d error:e];
                                }, &error)) {
                                SAY(a->err, "pipeline: %s", error.localizedDescription.UTF8String ?: "?");
                                return 0;
                            }
                            a->build_us = (now_ns() - t) / 1000;
                            a->handle = 0;
                            a->ok = 1;
                            return 0;
                        }
                        pipeline = compile_with_retry("render", &error, d, ^id(NSError **e) {
                            return [device newRenderPipelineStateWithDescriptor:d error:e];
                        });
                        if (pipeline && fragment && has_color && !mtl4_compiler_active) {
                            atomic_fetch_add(&archive_added, 1);
                            enqueue_archive_add(ARCHIVE_KIND_RENDER, ^(id<MTLBinaryArchive> wa, NSString *wp) {
                                NSError *e = nil;
                                if (![wa addRenderPipelineFunctionsWithDescriptor:d error:&e])
                                    archive_warn(&archive_add_failures, "render pipeline registration", wp, e.localizedDescription.UTF8String);
                            });
                        }
                    }
                    if (!apart) icb_remember(pipeline, d, -1);
                }
            } else if (a->kind == 2) {
                three(json, "num_threads", a->threads);
                u64 mx = a->threads[0], my = a->threads[1] ? a->threads[1] : 1, mz = a->threads[2] ? a->threads[2] : 1;
                u64 threads = mx * my * mz;
#if HAYT_HAVE_MTL4
                if (mtl4_compiler_active && mtl4_compilers[ARCHIVE_KIND_MESH][0]) {
                    if (@available(macOS 26.0, *)) {
                        NSData *dkey = MTL4_PSO_DEDUP_KEY(a, 2, dual, mx, my, mz, NULL, 0);
                        MTL4_PSO_PREBUILD_SKIP(dkey, a, t);
                        if (!(pipeline = mtl4_pso_cache_get(dkey))) {
                            MTL4MeshRenderPipelineDescriptor *d4 = [MTL4MeshRenderPipelineDescriptor new];
                            d4.meshFunctionDescriptor = mtl4_fn_desc(&first_fn);
                            d4.fragmentFunctionDescriptor = fragment ? mtl4_fn_desc(&frag_fn) : nil;
                            mtl4_fill_color_attachments(d4.colorAttachments, a->colors, a->blend);
                            d4.rasterSampleCount = a->samples ? a->samples : 1;
                            d4.alphaToCoverageState = a->alpha_to_coverage ? MTL4AlphaToCoverageStateEnabled : MTL4AlphaToCoverageStateDisabled;
                            int has_col4 = 0;
                            for (int ci = 0; ci < 8; ci++) if (a->colors[ci]) { has_col4 = 1; break; }
                            d4.rasterizationEnabled = (fragment != nil || has_col4 || a->depth != 0 || a->stencil != 0) ? YES : NO;
                            if (threads) {
                                d4.maxTotalThreadsPerMeshThreadgroup = threads;
                                if ((threads & 31) == 0) d4.meshThreadgroupSizeIsMultipleOfThreadExecutionWidth = YES;
                                apply_mesh_req_tpg(d4, mx, my, mz);
                            }
                            NSData *fkey = mtl4_flex_pso_on() ? MTL4_FLEX_BASE_KEY(a, 2, mx, my, mz, NULL, 0) : nil;
                            pipeline = mtl4_build_render_pipeline_dedup_flex(ARCHIVE_KIND_MESH, "mesh-mtl4", dkey, d4, fkey, a->colors, dual, &error);
                            icb_remember(pipeline, d4, ARCHIVE_KIND_MESH);
                        }
                        if (pipeline && prebuild_mode()) {
                            a->build_us = (now_ns() - t) / 1000;
                            a->handle = 0;
                            a->ok = 1;
                            return 0;
                        }
                        if (!pipeline && is_transient_compiler_error(error)) {
                            a->build_us = (now_ns() - t) / 1000;
                            SAY(a->err, "pipeline: %s", error.localizedDescription.UTF8String ?: "?");
                            return 0;
                        }
                        if (!pipeline) error = nil;
                    }
                }
#endif
                if (!pipeline) {
                    MTLMeshRenderPipelineDescriptor *d = [MTLMeshRenderPipelineDescriptor new];
                    d.meshFunction = first_fn.fn;
                    d.fragmentFunction = frag_fn.fn;
                    targets(d.colorAttachments);
                    d.depthAttachmentPixelFormat = (MTLPixelFormat)a->depth;
                    d.stencilAttachmentPixelFormat = (MTLPixelFormat)a->stencil;
                    d.rasterSampleCount = a->samples ? a->samples : 1;
                    d.alphaToCoverageEnabled = a->alpha_to_coverage != 0;
                    if (threads) {
                        d.maxTotalThreadsPerMeshThreadgroup = threads;
                        if ((threads & 31) == 0) d.meshThreadgroupSizeIsMultipleOfThreadExecutionWidth = YES;
                        apply_mesh_req_tpg(d, mx, my, mz);
                    }
                    if (!mtl4_compiler_active && use_binary_archive_kind(ARCHIVE_KIND_MESH)) {
                        d.binaryArchives = read_archives_by_kind[ARCHIVE_KIND_MESH];
                        pipeline = [device newRenderPipelineStateWithMeshDescriptor:d options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:nil];
                    }
                    if (pipeline) {
                        atomic_fetch_add(&archive_hits, 1);
                    } else {
                        if (!mtl4_compiler_active && use_binary_archive_kind(ARCHIVE_KIND_MESH)) atomic_fetch_add(&archive_misses, 1);
                        d.binaryArchives = nil;
                        int has_color = 0;
                        for (int ci = 0; ci < 8; ci++) if (a->colors[ci] && ((a->blend[ci] >> 27) & 15)) has_color = 1;
                        if (!mtl4_compiler_active && prebuild_mode() && archive_write_enabled() && fragment && has_color) {
                            if (!prebuild_archive_add(ARCHIVE_KIND_MESH, "mesh", d,
                                ^BOOL(id<MTLBinaryArchive> wa, NSError **e) {
                                    return [wa addMeshRenderPipelineFunctionsWithDescriptor:d error:e];
                                }, &error)) {
                                SAY(a->err, "pipeline: %s", error.localizedDescription.UTF8String ?: "?");
                                return 0;
                            }
                            a->build_us = (now_ns() - t) / 1000;
                            a->handle = 0;
                            a->ok = 1;
                            return 0;
                        }
                        pipeline = compile_with_retry("mesh", &error, d, ^id(NSError **e) {
                            return [device newRenderPipelineStateWithMeshDescriptor:d options:MTLPipelineOptionNone reflection:nil error:e];
                        });
                        if (pipeline && fragment && has_color && !mtl4_compiler_active) {
                            atomic_fetch_add(&archive_added, 1);
                            enqueue_archive_add(ARCHIVE_KIND_MESH, ^(id<MTLBinaryArchive> wa, NSString *wp) {
                                NSError *e = nil;
                                if (![wa addMeshRenderPipelineFunctionsWithDescriptor:d error:&e])
                                    archive_warn(&archive_add_failures, "mesh pipeline registration", wp, e.localizedDescription.UTF8String);
                            });
                        }
                    }
                    icb_remember(pipeline, d, -1);
                }
            } else if (a->kind == 3 && fused_geom) {
                if (number(json, "geom_fused", 0) != 1) {
                    SAY(a->err, "fused geometry missing geom_fused reflection flag");
                    return 0;
                }
#if HAYT_HAVE_MTL4
                if (mtl4_compiler_active && mtl4_compilers[ARCHIVE_KIND_GEOM][0]) {
                    if (@available(macOS 26.0, *)) {
                        NSData *dkey = MTL4_PSO_DEDUP_KEY(a, 3, dual, 24, 24, 1, NULL, 0);
                        MTL4_PSO_PREBUILD_SKIP(dkey, a, t);
                        if (!(pipeline = mtl4_pso_cache_get(dkey))) {
                            MTL4MeshRenderPipelineDescriptor *d4 = [MTL4MeshRenderPipelineDescriptor new];
                            d4.meshFunctionDescriptor = mtl4_fn_desc(&first_fn);
                            d4.fragmentFunctionDescriptor = fragment ? mtl4_fn_desc(&frag_fn) : nil;
                            mtl4_fill_color_attachments(d4.colorAttachments, a->colors, a->blend);
                            d4.rasterSampleCount = a->samples ? a->samples : 1;
                            d4.alphaToCoverageState = a->alpha_to_coverage ? MTL4AlphaToCoverageStateEnabled : MTL4AlphaToCoverageStateDisabled;
                            int has_col4 = 0;
                            for (int ci = 0; ci < 8; ci++) if (a->colors[ci]) { has_col4 = 1; break; }
                            d4.rasterizationEnabled = (fragment != nil || has_col4 || a->depth != 0 || a->stencil != 0) ? YES : NO;
                            d4.maxTotalThreadsPerMeshThreadgroup = 24;
                            apply_mesh_req_tpg(d4, 24, 1, 1);
                            NSData *fkey = mtl4_flex_pso_on() ? MTL4_FLEX_BASE_KEY(a, 3, 24, 24, 1, NULL, 0) : nil;
                            pipeline = mtl4_build_render_pipeline_dedup_flex(ARCHIVE_KIND_GEOM, "geom-fused-mtl4", dkey, d4, fkey, a->colors, dual, &error);
                        }
                        if (pipeline && prebuild_mode()) {
                            a->build_us = (now_ns() - t) / 1000;
                            a->handle = 0;
                            a->ok = 1;
                            return 0;
                        }
                        if (!pipeline && is_transient_compiler_error(error)) {
                            a->build_us = (now_ns() - t) / 1000;
                            SAY(a->err, "pipeline: %s", error.localizedDescription.UTF8String ?: "?");
                            return 0;
                        }
                        if (!pipeline) error = nil;
                    }
                }
#endif
                if (!pipeline) {
                    MTLMeshRenderPipelineDescriptor *d = [MTLMeshRenderPipelineDescriptor new];
                    d.meshFunction = first_fn.fn;
                    d.fragmentFunction = frag_fn.fn;
                    targets(d.colorAttachments);
                    d.depthAttachmentPixelFormat = (MTLPixelFormat)a->depth;
                    d.stencilAttachmentPixelFormat = (MTLPixelFormat)a->stencil;
                    d.rasterSampleCount = a->samples ? a->samples : 1;
                    d.alphaToCoverageEnabled = a->alpha_to_coverage != 0;
                    d.maxTotalThreadsPerMeshThreadgroup = 24;
                    apply_mesh_req_tpg(d, 24, 1, 1);
                    pipeline = compile_with_retry("geom-fused", &error, d, ^id(NSError **e) {
                        return [device newRenderPipelineStateWithMeshDescriptor:d options:MTLPipelineOptionNone reflection:nil error:e];
                    });
                }
                a->threads[0] = 24;
                a->threads[1] = 24;
                a->threads[2] = 1;
            } else {
                SAY(a->err, "graphics kind %llu unknown", a->kind);
                return 0;
            }
            a->build_us = (now_ns() - t) / 1000;
            if (!pipeline) {
                SAY(a->err, "pipeline: %s", error.localizedDescription.UTF8String ?: "?");
                return 0;
            }
            if (prebuild_mode()) {
                a->handle = 0;
                a->ok = 1;
                return 0;
            }
            // Attach the hint to the PSO itself. Reused handle addresses and
            // parallel pipeline creation cannot leave a stale HUD match.
            if (fg_ui_split_enabled && fg_composite_blend(a))
                objc_setAssociatedObject(pipeline, &fg_composite_tag, @YES, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
            if (fg_ui_split_enabled && (a->colors[0] == MTLPixelFormatRGBA8Unorm
                                        || a->colors[0] == MTLPixelFormatRGB10A2Unorm || a->colors[0] == MTLPixelFormatBGR10A2Unorm))
                objc_setAssociatedObject(pipeline, &fg_ui_blend_key, @(a->blend[0]), OBJC_ASSOCIATION_RETAIN_NONATOMIC);
            if (fg_pass_capture_enabled() && a->fragment) {
                unsigned cwrites = 0;
                for (int ci = 0; ci < 8; ci++) {
                    if (a->colors[ci] && ((a->blend[ci] >> 27) & 15)) cwrites |= (1u << ci);
                }
                if (cwrites) {
                    objc_setAssociatedObject(pipeline, &fg_color_writes_key, @(cwrites), OBJC_ASSOCIATION_RETAIN_NONATOMIC);
                }
            }
            if ((a->kind == 1 || a->kind == 2 || (a->kind == 3 && fused_geom)) && (first_fn.is_direct_air || (fragment && frag_fn.is_direct_air) || !fragment)) {
                unsigned m0 = first_fn.is_direct_air ? (0x80u | (first_fn.heap_mask & 7u) | (fused_geom ? 0x40u : 0u)) : 0x07u;
                unsigned m1 = !fragment ? 0x80u : (frag_fn.is_direct_air ? (0x80u | (frag_fn.heap_mask & 7u)) : 0x07u);
                objc_setAssociatedObject(pipeline, &direct_air_bind_key,
                                         @((unsigned)(m0 | (m1 << 8))),
                                         OBJC_ASSOCIATION_RETAIN_NONATOMIC);
            }
            a->handle = hand_out(pipeline);
            a->ok = 1;
        }
    return 0;
}

// 13: a depth-stencil state. Compares are MTLCompareFunction values, the
// stencil operations MTLStencilOperation values (front, then back face:
// fail, depth fail, pass, compare).
struct depth_args { u64 compare, write, stencil, front[4], back[4], read_mask, write_mask, ok, handle; };
static NTSTATUS make_depth(void *p)
{
    struct depth_args *a = p;
    @autoreleasepool {
        MTLDepthStencilDescriptor *d = [MTLDepthStencilDescriptor new];
        d.depthCompareFunction = (MTLCompareFunction)a->compare;
        d.depthWriteEnabled = a->write != 0;
        if (a->stencil) {
            MTLStencilDescriptor *faces[2] = {[MTLStencilDescriptor new], [MTLStencilDescriptor new]};
            const u64 *ops[2] = {a->front, a->back};
            for (int f = 0; f < 2; f++) {
                faces[f].stencilFailureOperation = (MTLStencilOperation)ops[f][0];
                faces[f].depthFailureOperation = (MTLStencilOperation)ops[f][1];
                faces[f].depthStencilPassOperation = (MTLStencilOperation)ops[f][2];
                faces[f].stencilCompareFunction = (MTLCompareFunction)ops[f][3];
                faces[f].readMask = (uint32_t)a->read_mask;
                faces[f].writeMask = (uint32_t)a->write_mask;
            }
            d.frontFaceStencil = faces[0];
            d.backFaceStencil = faces[1];
        }
        id<MTLDepthStencilState> state = [device newDepthStencilStateWithDescriptor:d];
        if (!state) return 0;
        if (fg_pass_capture_enabled() && a->write && (MTLCompareFunction)a->compare != MTLCompareFunctionNever) {
            objc_setAssociatedObject(state, &fg_depth_compare_key, @((unsigned)a->compare), OBJC_ASSOCIATION_RETAIN_NONATOMIC);
        }
        a->handle = hand_out(state);
        a->ok = 1;
    }
    return 0;
}

// The command stream: 64-bit words, each command a header word (kind in
// bits 0-15, its length in words, header included, in bits 16-31) and its
// operands. Kinds (crates/hayt-gpu/src/metal/stream.rs keeps the same):
enum {
    K_DISPATCH = 1,  // pipeline, resource heap, sampler heap, tlab address, tlab bytes, groups x y z, threads x y z
    K_BARRIER = 2,   // (nothing): earlier writes are visible to later commands
    K_COPY = 3,      // source buffer, source offset, destination buffer, destination offset, bytes
    K_FILL = 4,      // buffer, offset, bytes, byte value
    K_PASS = 5,      // a render pass: 8 colours (texture, level | slice << 16, load | store << 8,
                     // clear red | green << 32, clear blue | alpha << 32, as float bits), depth
                     // (texture, level | slice << 16, load | store << 8, clear depth bits), stencil
                     // (texture, level | slice << 16, load | store << 8, clear value), width,
                     // height, samples, layers. Load: 0 load, 1 clear, 2 don't care. Store: 0
                     // store, 1 don't care.
    K_END_PASS = 6,  // (nothing)
    K_RENDER_PIPELINE = 7, // pipeline, depth-stencil state (0: none)
    K_RASTER = 8,    // cull, winding, fill, depth bias, slope, clamp (float bits), depth clip mode
    K_VIEWPORTS = 9, // count, then x | y << 32, width | height << 32, near | far << 32 (float bits) each
    K_SCISSORS = 10, // count, then x | y << 32, width | height << 32 each
    K_BLEND_COLOR = 11, // red | green << 32, blue | alpha << 32 (float bits)
    K_STENCIL_REF = 12, // front, back
    K_ARGS = 13,     // stage (0 vertex, 1 fragment, 2 mesh, 3 object), tlab address, tlab bytes, resource heap, sampler heap
    K_DRAW = 14,     // primitive, vertex start, vertex count, instances, base instance
    K_DRAW_INDEXED = 15, // primitive, index count, index type (0 16-bit, 1 32-bit), index buffer,
                     // index offset, instances, base vertex, base instance
    K_DRAW_MESH = 16, // groups x y z, threads per mesh group x y z
    K_UPLOAD = 17,   // buffer, offset, row bytes, image bytes, texture, level, slice, x, y, z, width, height, depth
    K_DOWNLOAD = 18, // texture, level, slice, x, y, z, width, height, depth, buffer, offset, row bytes, image bytes
    K_DRAW_GEOMETRY = 19, // through a kind 3 pipeline: index type (0 none, 1 16-bit, 2 32-bit), index
                     // buffer GPU address, count, instances, first vertex or index, base vertex,
                     // base instance, vertices per object group, triangles per mesh group, instances
                     // of the geometry program
    K_COPY_TEXTURE = 20, // source texture, slice, level, x, y, z, width, height, depth, destination
                     // texture, slice, level, x, y, z
    K_VERTEX_BUFFERS = 22, // count, then per buffer: the title's slot, buffer, offset, stride
    K_INDIRECT = 21, // ExecuteIndirect of one argument: kind (0 draw, 1 indexed draw, 2 dispatch, 3 mesh
                     // dispatch), records buffer, offset, stride, most records, count buffer (0: none),
                     // offset, the most groups in x; then a draw's primitive, an indexed draw's primitive,
                     // index type (0 16-bit, 1 32-bit), index buffer and offset, a dispatch's pipeline,
                     // resource heap, sampler heap, tlab address, tlab bytes, threads x y z, a mesh
                     // dispatch's threads x y z (16 operands in all)
    K_SYNC_DEPTH = 23, // mode (0 u16->d, 1 d->u16, 2 u32->d, 3 d->u32, 4 u8->s, 5 s->u8), src tex, dst tex, w, h
    K_AMBIENT = 24, // pass (0 keep..6 hold), uav tex, srv tex, sky tex, gx, gy, gz, const_ptr, const_len
    K_CLEAR_UAV = 25, // mode (0 buf, 1..9 tex), handle, p2, p3, p4, v0|v1, v2|v3
    K_EXPAND_RECTS_INDIRECT = 26,
    K_SPATIAL_UPSCALE = 27, // src tex, dst tex, in w, in h, out w, out h
    K_TEMPORAL_UPSCALE = 28, // color, depth, motion, exposure, reactive, dst, in w|h, out w|h, max render w|h, jitter x|y, mv scale x|y, pre-exposure|sharpness, flags, 0
    // HAYT_METAL_RT (crates/hayt-gpu/src/metal/rt.rs): Metal acceleration structures, built in list order.
    K_BUILD_BOTTOM = 29, // (usage bit 8: a refit in place, its scratch the refit's) structure, usage, scratch bytes, geometry count, the buffer unmapped title memory resolves to (0: none),
                         // then per geometry 13 words (rt_bottom)
    K_BUILD_TOP = 30, // structure, usage, scratch bytes, instance buffer, offset, count buffer, offset, most instances
    K_RT_VIEW = 31, // top-level structure, counts buffer (0: none), offset, width | height << 32, centre x | y, half span | top z,
                    // low z | high z (float bits): the map of HAYT_METAL_RT_VIEW into the view texture
    K_RT_DECODE = 32, // pass (0: packed indices, 1: quantised positions, 2: plain 16-bit indices, 3: plain 32-bit indices, 4: float3 positions), source buffer, offset, output buffer, offset,
                      // count (triangles, vertices), argument (corner swap, stride), most (the vertices an index may name; 0: any),
                      // the buffer unmapped title memory resolves to (0: none; from such a source every read is 0):
                      // a console input format decoded for the build that follows (rt_decode)
    K_RT_COPY = 34, // structure to, structure from, compact (0: a clone of the same size; 1: copied and compacted): Stage 3's copies
    K_RT_SIZE = 35, // structure, buffer, offset: the structure's compacted size as a dword into the buffer, once it is built
    K_RT_POSITIONS = 33, // the pool's buffer, a copy's offset in it, the bytes of its header, the geometry's first triangle
                         // in the copy, its vertices, the buffer unmapped title memory resolves to (0: none), then the
                         // geometry's 13 words as the build has them (rt_bottom): its triangles' positions into the copy
    K_DRAIN = 42,    // HAYT_DRAIN_BEFORE: commit the command buffer here; 1: and wait until the GPU has run it
    K_RESOLVE = 43,  // ResolveSubresource: multisample texture, slice, level, single-sample texture, slice, level
    K_CLEAR_RECT = 44, // target, first slice, level, slices, type (0 float, 1 unsigned, 2 signed), x|y, w|h, v0|v1, v2|v3
    K_WIRE_RESOLVE = 45, // HAYT_WIRE_OVERLAY (wire-overlay.h)
    K_DISCARD = 46, // backing texture, packed (first_mip | num_mips<<16 | first_slice<<32 | num_slices<<48) or ~0ull (all), aspect_mask (1 color, 2 depth, 4 stencil)
    K_QUERY_BEGIN = 47, // heap_buf, index (HAYT_METAL_OCCLUSION)
    K_QUERY_END = 48,   // heap_buf, index
    K_QUERY_RESOLVE = 49, // heap_buf, kind, first, count, dst_buf, dst_off
    K_CHARACTER_GRAPH = 51, // character-graph.h
    K_RT_LANE = 52, // HAYT_MTL4_RT_LANE: word count | (wide << 32) of commands that may run beside what follows
    K_RT_JOIN = 53, // HAYT_MTL4_RT_LANE: wait for any structure work running beside the stream
    K_DEPTH_BOUNDS = 54, // min | max << 32 (float bits), within 0..1 or min above max: nothing passes (depth-bounds.h)
 // slot, src_buf, src_off, stride, max_rects, elems_len, elems...
};
#include "occlusion-query.h"
#include "character-graph.h"
#include "depth-bounds.h"

#include "fg-ui-split.h"

#include "clamp-source.h"

// Compute kernels that sync a depth/stencil texture with its compute-writable twin
// (matching crates/hayt-gpu/src/twin.rs, including the 16-bit 0x37800080 scale).
// Apple Silicon forbids compute `access::write` on depth/stencil pixel formats, so
// twin -> depth/stencil copies go through a scratch buffer + MTLBlitCommandEncoder
// (with `u16_to_f32_buf` converting R16_UINT -> float32 for upgraded D16 -> Depth32Float).
static const char *SYNC_DEPTH_SOURCE =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "kernel void u16_to_f32_buf(texture2d<uint, access::read> s [[texture(0)]], device float *d [[buffer(0)]], constant uint &stride [[buffer(1)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < s.get_width() && p.y < s.get_height()) d[p.y * stride + p.x] = float(s.read(p).x) * as_type<float>(0x37800080u);\n"
    "}\n"
    "kernel void depth_to_u16(texture2d<float, access::read> s [[texture(0)]], texture2d<uint, access::write> d [[texture(1)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < d.get_width() && p.y < d.get_height()) d.write(uint4(uint(saturate(s.read(p).x) * 65535.0f + 0.5f), 0, 0, 0), p);\n"
    "}\n"
    "kernel void depth_to_u32(texture2d<float, access::read> s [[texture(0)]], texture2d<uint, access::write> d [[texture(1)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < d.get_width() && p.y < d.get_height()) d.write(uint4(as_type<uint>(s.read(p).x), 0, 0, 0), p);\n"
    "}\n"
    "kernel void u8_copy(texture2d<uint, access::read> s [[texture(0)]], texture2d<uint, access::write> d [[texture(1)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < d.get_width() && p.y < d.get_height()) d.write(uint4(s.read(p).x, 0, 0, 0), p);\n"
    "}\n";

static id<MTLComputePipelineState> sync_depth_pipeline(u64 mode)
{
    static id<MTLComputePipelineState> made[4];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSError *e = nil;
        id<MTLLibrary> l = [device newLibraryWithSource:[NSString stringWithUTF8String:SYNC_DEPTH_SOURCE] options:nil error:&e];
        static NSString *names[4] = {@"u16_to_f32_buf", @"depth_to_u16", @"depth_to_u32", @"u8_copy"};
        for (int i = 0; i < 4; i++) {
            id<MTLFunction> f = [l newFunctionWithName:names[i]];
            made[i] = f ? [device newComputePipelineStateWithFunction:f error:&e] : nil;
            if (!made[i]) fprintf(stderr, "hayt_metal: sync_depth[%d] failed: %s\n", i, e.localizedDescription.UTF8String ?: "?");
        }
    });
    return mode < 4 ? made[mode] : nil;
}

// The buffer is replaced by a larger one when a copy needs more. Command buffers do not retain what they name, and
// work encoded earlier (in this submission or one still in flight) may name the old buffer: it is kept in `keep`,
// which the submission's completion handler holds, so it is released only after all of that has run. (Until
// 8 Dec 2026 the old buffer was released at once: a GPU address fault in the blit that read it.)
static id<MTLBuffer> sync_depth_scratch_buf(u64 bytes, NSMutableArray * __strong *keep)
{
    static id<MTLBuffer> buf;
    static u64 cap;
    if (bytes <= cap && buf) return buf;
    u64 want = (bytes + 65535ull) & ~65535ull;
    if (want < (1ull << 20)) want = 1ull << 20;
    id<MTLBuffer> next = [device newBufferWithLength:want options:MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked];
    if (!next) return nil;
    make_resident(next);
    if (buf) {
        if (!*keep) *keep = [NSMutableArray new];
        [*keep addObject:buf];
        defer_unresident(buf);
        fprintf(stderr, "hayt_metal: the sync depth scratch buffer grows from %llu to %llu bytes; the old one is kept until this submission has run\n", cap, want);
    }
    buf = next;
    cap = want;
    return buf;
}

// As sync_depth_scratch_buf: the old buffer is kept until the submission has run.
static id<MTLBuffer> rect_expand_scratch_buf(u64 bytes, NSMutableArray * __strong *keep)
{
    static id<MTLBuffer> buf;
    static u64 cap;
    if (bytes <= cap && buf) return buf;
    u64 want = (bytes + 65535ull) & ~65535ull;
    if (want < (1ull << 20)) want = 1ull << 20;
    id<MTLBuffer> next = [device newBufferWithLength:want options:MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked];
    if (!next) return nil;
    make_resident(next);
    if (buf) {
        if (!*keep) *keep = [NSMutableArray new];
        [*keep addObject:buf];
        defer_unresident(buf);
        fprintf(stderr, "hayt_metal: the rect expand scratch buffer grows from %llu to %llu bytes; the old one is kept until this submission has run\n", cap, want);
    }
    buf = next;
    cap = want;
    return buf;
}

// Compute kernels for ClearUnorderedAccessViewUint / Float (buffers & 2D/2DArray/3D textures).
static const char *CLEAR_UAV_SOURCE =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct ClearUavArgs { uint4 v; uint x0; uint y0; uint w; uint h; uint slices; uint channels; };\n"
    "kernel void clear_buf_u32(device uint *dst [[buffer(0)]], constant ClearUavArgs &a [[buffer(1)]], uint id [[thread_position_in_grid]]) {\n"
    "    if (id < a.w) { uint ch = max(a.channels, 1u); dst[id] = a.v[id % ch]; }\n"
    "}\n"
    "kernel void clear_tex2d_f(texture2d<float, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h) d.write(as_type<float4>(a.v), uint2(a.x0 + p.x, a.y0 + p.y));\n"
    "}\n"
    "kernel void clear_tex2d_u(texture2d<uint, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h) d.write(a.v, uint2(a.x0 + p.x, a.y0 + p.y));\n"
    "}\n"
    "kernel void clear_tex2d_i(texture2d<int, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h) d.write(as_type<int4>(a.v), uint2(a.x0 + p.x, a.y0 + p.y));\n"
    "}\n"
    "kernel void clear_tex2da_f(texture2d_array<float, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint3 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h && p.z < a.slices) d.write(as_type<float4>(a.v), uint2(a.x0 + p.x, a.y0 + p.y), p.z);\n"
    "}\n"
    "kernel void clear_tex2da_u(texture2d_array<uint, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint3 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h && p.z < a.slices) d.write(a.v, uint2(a.x0 + p.x, a.y0 + p.y), p.z);\n"
    "}\n"
    "kernel void clear_tex2da_i(texture2d_array<int, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint3 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h && p.z < a.slices) d.write(as_type<int4>(a.v), uint2(a.x0 + p.x, a.y0 + p.y), p.z);\n"
    "}\n"
    "kernel void clear_tex3d_f(texture3d<float, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint3 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h && p.z < a.slices) d.write(as_type<float4>(a.v), uint3(a.x0 + p.x, a.y0 + p.y, a.channels + p.z));\n"
    "}\n"
    "kernel void clear_tex3d_u(texture3d<uint, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint3 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h && p.z < a.slices) d.write(a.v, uint3(a.x0 + p.x, a.y0 + p.y, a.channels + p.z));\n"
    "}\n"
    "kernel void clear_tex3d_i(texture3d<int, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint3 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h && p.z < a.slices) d.write(as_type<int4>(a.v), uint3(a.x0 + p.x, a.y0 + p.y, a.channels + p.z));\n"
    "}\n"
    "kernel void scale_tex3d_f(texture3d<float, access::read_write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint3 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h && p.z < a.slices) { uint3 c = uint3(a.x0 + p.x, a.y0 + p.y, a.channels + p.z); d.write(d.read(c) * as_type<float>(a.v.x), c); }\n"
    "}\n";

// The upscales the FidelityFX stand-in records
// (`HAYT_FIDELITYFX_METALFX`): a bilinear compute upscale, and Apple's MetalFX temporal and spatial scalers with a
// pass that copies, sharpens and packs their output into the title's target.
static id<MTLComputePipelineState> spatial_upscale_pipeline(int dst_rgb9e5)
{
    static id<MTLComputePipelineState> pipelines[2];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSString *source = @"#include <metal_stdlib>\nusing namespace metal;\n"
            "static inline uint pack_rgb9e5(float3 v) {"
            "float3 c = clamp(select(float3(0.0f), v, isfinite(v)), float3(0.0f), float3(65408.0f));"
            "float max_c = max(c.r, max(c.g, c.b));"
            "int exp_shared = max(-16, (max_c > 0.0f) ? int(floor(log2(max_c))) : -16) + 16;"
            "float denom = exp2(float(exp_shared - 24));"
            "int max_m = int(floor(max_c / denom + 0.5f));"
            "if (max_m == 512) { denom *= 2.0f; exp_shared += 1; }"
            "uint r = min(511u, uint(floor(c.r / denom + 0.5f)));"
            "uint g = min(511u, uint(floor(c.g / denom + 0.5f)));"
            "uint b = min(511u, uint(floor(c.b / denom + 0.5f)));"
            "return r | (g << 9u) | (b << 18u) | (uint(clamp(exp_shared, 0, 31)) << 27u); }\n"
            "kernel void upscale(texture2d<float,access::sample> src [[texture(0)]],"
            "texture2d<float,access::write> dst [[texture(1)]],constant uint4 &size [[buffer(0)]],"
            "uint2 p [[thread_position_in_grid]]) {"
            "if (any(p >= size.zw)) return;"
            "constexpr sampler s(coord::pixel, address::clamp_to_edge, filter::linear);"
            "float2 uv = clamp((float2(p)+0.5f)*float2(size.xy)/float2(size.zw), float2(0.5f), float2(size.xy)-0.5f);"
            "dst.write(src.sample(s, uv), p); }\n"
            "kernel void upscale_rgb9e5(texture2d<float,access::sample> src [[texture(0)]],"
            "texture2d<uint,access::write> dst [[texture(1)]],constant uint4 &size [[buffer(0)]],"
            "uint2 p [[thread_position_in_grid]]) {"
            "if (any(p >= size.zw)) return;"
            "constexpr sampler s(coord::pixel, address::clamp_to_edge, filter::linear);"
            "float2 uv = clamp((float2(p)+0.5f)*float2(size.xy)/float2(size.zw), float2(0.5f), float2(size.xy)-0.5f);"
            "dst.write(uint4(pack_rgb9e5(src.sample(s, uv).rgb), 0u, 0u, 0u), p); }";
        NSError *error = nil;
        id<MTLLibrary> lib = [device newLibraryWithSource:source options:nil error:&error];
        NSString *names[2] = { @"upscale", @"upscale_rgb9e5" };
        for (int i = 0; i < 2; i++) {
            id<MTLFunction> f = [lib newFunctionWithName:names[i]];
            if (f) pipelines[i] = [device newComputePipelineStateWithFunction:f error:&error];
            if (!pipelines[i]) fprintf(stderr, "hayt_metal: spatial upscaler (%s): %s\n",
                names[i].UTF8String, error.localizedDescription.UTF8String ?: "?");
        }
    });
    return pipelines[dst_rgb9e5 ? 1 : 0];
}

// HAYT_METALFX_TEMPORAL_CLAMP=1: clamp negative and non-finite color values to zero before the
// temporal scaler. On Apple Silicon with native f16 (HAYT_METAL_F16_RNE=1), very dark pixels can
// acquire tiny negative values from rounding; the temporal scaler's history blend amplifies these
// into green/magenta fringes at object edges in night scenes.
static int mfx_temporal_clamp_enabled(void)
{
    static dispatch_once_t once;
    static int enabled;
    dispatch_once(&once, ^{
        const char *e = getenv("HAYT_METALFX_TEMPORAL_CLAMP");
        enabled = e && (!strcmp(e, "1") || !strcasecmp(e, "on") || !strcasecmp(e, "true"));
    });
    return enabled;
}

static id<MTLComputePipelineState> mfx_temporal_clamp_pipeline(void)
{
    static id<MTLComputePipelineState> pso;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSString *source =
            @"#include <metal_stdlib>\n"
            @"using namespace metal;\n"
            @"kernel void clamp(texture2d<float,access::read> color [[texture(0)]],\n"
            @"                  texture2d<float,access::write> dst [[texture(1)]],\n"
            @"                  uint2 p [[thread_position_in_grid]]) {\n"
            @"    if (p.x >= dst.get_width() || p.y >= dst.get_height()) return;\n"
            @"    float4 c = color.read(p);\n"
            @"    c.rgb = select(float3(0.0f), max(c.rgb, 0.0f), isfinite(c.rgb));\n"
            @"    dst.write(c, p);\n"
            @"}";
        NSError *error = nil;
        id<MTLLibrary> lib = [device newLibraryWithSource:source options:nil error:&error];
        if (lib) {
            id<MTLFunction> f = [lib newFunctionWithName:@"clamp"];
            if (f) pso = [device newComputePipelineStateWithFunction:f error:&error];
            if (!pso) fprintf(stderr, "hayt_metal: temporal clamp pipeline: %s\n",
                error.localizedDescription.UTF8String ?: "?");
        } else {
            fprintf(stderr, "hayt_metal: temporal clamp library: %s\n",
                error.localizedDescription.UTF8String ?: "?");
        }
    });
    return pso;
}

struct mfx_finish_args { uint32_t w, h; float sharpness, pad; };

static id<MTLComputePipelineState> mfx_finish_pipeline(int idx)
{
    static id<MTLComputePipelineState> pipelines[3];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSString *source = @"#include <metal_stdlib>\nusing namespace metal;\n"
            "struct Args { uint w; uint h; float sharpness; float pad; };\n"
            "static inline uint pack_rgb9e5(float3 v) {\n"
            "    float3 c = clamp(select(float3(0.0f), v, isfinite(v)), float3(0.0f), float3(65408.0f));\n"
            "    float max_c = max(c.r, max(c.g, c.b));\n"
            "    int exp_shared = max(-16, (max_c > 0.0f) ? int(floor(log2(max_c))) : -16) + 16;\n"
            "    float denom = exp2(float(exp_shared - 24));\n"
            "    int max_m = int(floor(max_c / denom + 0.5f));\n"
            "    if (max_m == 512) { denom *= 2.0f; exp_shared += 1; }\n"
            "    uint r = min(511u, uint(floor(c.r / denom + 0.5f)));\n"
            "    uint g = min(511u, uint(floor(c.g / denom + 0.5f)));\n"
            "    uint b = min(511u, uint(floor(c.b / denom + 0.5f)));\n"
            "    return r | (g << 9u) | (b << 18u) | (uint(clamp(exp_shared, 0, 31)) << 27u);\n"
            "}\n"
            "static inline float luma(float3 v) { return dot(max(v, 0.0f), float3(0.2126f, 0.7152f, 0.0722f)); }\n"
            "static inline float3 to_perceptual(float3 v) { float3 c = max(select(float3(0.0f), v, isfinite(v)), 0.0f); return c / (1.0f + luma(c)); }\n"
            "static inline float3 from_perceptual(float3 v) { return v / max(1.0f - luma(v), 1e-4f); }\n"
            "static inline float3 cas_sample(texture2d<float, access::read> src, uint2 p, Args a) {\n"
            "    float3 c = src.read(p).rgb;\n"
            "    if (a.sharpness <= 0.001f) return c;\n"
            "    uint2 hi = uint2(a.w - 1u, a.h - 1u);\n"
            "    float3 tc = to_perceptual(c);\n"
            "    float3 tn = to_perceptual(src.read(uint2(p.x, p.y > 0u ? p.y - 1u : 0u)).rgb);\n"
            "    float3 ts = to_perceptual(src.read(uint2(p.x, min(p.y + 1u, hi.y))).rgb);\n"
            "    float3 tw = to_perceptual(src.read(uint2(p.x > 0u ? p.x - 1u : 0u, p.y)).rgb);\n"
            "    float3 te = to_perceptual(src.read(uint2(min(p.x + 1u, hi.x), p.y)).rgb);\n"
            "    float3 mn = min(tc, min(min(tn, ts), min(tw, te)));\n"
            "    float3 mx = max(tc, max(max(tn, ts), max(tw, te)));\n"
            "    float3 amp = sqrt(clamp(min(mn, 1.0f - mx) / max(mx, 1e-5f), 0.0f, 1.0f));\n"
            "    float3 wt = amp * (-0.125f * clamp(a.sharpness, 0.0f, 1.0f));\n"
            "    float3 out_t = clamp((tc + (tn + ts + tw + te) * wt) / (1.0f + 4.0f * wt), mn, mx);\n"
            "    return max(from_perceptual(out_t), 0.0f);\n"
            "}\n"
            "kernel void mfx_finish(texture2d<float, access::read> src [[texture(0)]],\n"
            "                       texture2d<float, access::write> dst [[texture(1)]],\n"
            "                       constant Args &a [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {\n"
            "    if (p.x >= a.w || p.y >= a.h) return;\n"
            "    float4 c = src.read(p);\n"
            "    dst.write(float4(cas_sample(src, p, a), c.a), p);\n"
            "}\n"
            "kernel void mfx_finish_rgb9e5(texture2d<float, access::read> src [[texture(0)]],\n"
            "                              texture2d<uint, access::write> dst [[texture(1)]],\n"
            "                              constant Args &a [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {\n"
            "    if (p.x >= a.w || p.y >= a.h) return;\n"
            "    dst.write(uint4(pack_rgb9e5(cas_sample(src, p, a)), 0u, 0u, 0u), p);\n"
            "}\n"
            "kernel void mfx_copy_exposure(texture2d<float, access::read> src [[texture(0)]],\n"
            "                              texture2d<half, access::write> dst [[texture(1)]],\n"
            "                              uint2 p [[thread_position_in_grid]]) {\n"
            "    if (p.x != 0u || p.y != 0u) return;\n"
            "    float e = src.read(uint2(0u, 0u)).r;\n"
            "    if (!isfinite(e) || e <= 0.0f) e = 1.0f;\n"
            "    dst.write(half4(half(clamp(e, 1e-4f, 65504.0f)), 0.0h, 0.0h, 1.0h), uint2(0u, 0u));\n"
            "}\n";
        NSError *error = nil;
        id<MTLLibrary> lib = [device newLibraryWithSource:source options:nil error:&error];
        NSString *names[3] = { @"mfx_finish", @"mfx_finish_rgb9e5", @"mfx_copy_exposure" };
        for (int i = 0; i < 3; i++) {
            id<MTLFunction> f = [lib newFunctionWithName:names[i]];
            if (f) pipelines[i] = [device newComputePipelineStateWithFunction:f error:&error];
            if (!pipelines[i]) fprintf(stderr, "hayt_metal: mfx finish (%s): %s\n",
                names[i].UTF8String, error.localizedDescription.UTF8String ?: "?");
        }
    });
    return (idx >= 0 && idx < 3) ? pipelines[idx] : nil;
}

// Cached MetalFX scaler + private intermediate textures (guarded by submit_lock).
struct mfx_temporal_key {
    MTLPixelFormat color_fmt, depth_fmt, motion_fmt, reactive_fmt;
    NSUInteger in_w, in_h, out_w, out_h;
    uint64_t cfg_flags;
};
struct mfx_spatial_key {
    MTLPixelFormat color_fmt;
    NSUInteger in_w, in_h, out_w, out_h;
    MTLFXSpatialScalerColorProcessingMode mode;
};
static id<MTLFXTemporalScaler> mfx_temporal;
static struct mfx_temporal_key mfx_temporal_k;
static id<MTLFXSpatialScaler> mfx_spatial;
static struct mfx_spatial_key mfx_spatial_k;
static id<MTLTexture> mfx_out;
static NSUInteger mfx_out_w, mfx_out_h;
static MTLTextureUsage mfx_out_usage;
static id<MTLTexture> mfx_exp;
static id<MTLTexture> mfx_unit_exp;
#include "mfx-drops.h"
#include "mfx-calm.h"
static id<MTLTexture> mfx_clamp_tex;
static u64 mfx_clamp_w, mfx_clamp_h, mfx_clamp_fmt, mfx_clamp_usage;

// MetalFX temporal upscaling needs a process with a valid code signature.
// Without one the Neural Engine refuses to compile the scaler's model. After
// that, under load, the scaler's command buffers have been seen to take about
// 4 s each and time out, and after a few such timeouts macOS ignores all of
// this process's work. Wine runs every program as its loader
// (lib/wine/x86_64-unix/wine), which tools/macos/hayt.sh signs. csops has no public
// header: CS_OPS_STATUS is 0 and CS_VALID is 0x1.
extern int csops(pid_t pid, unsigned int ops, void *useraddr, size_t usersize);
static int mfx_temporal_allowed(void)
{
    static _Atomic int known = -1;
    int v = atomic_load(&known);
    if (v < 0) {
        uint32_t flags = 0;
        int ok = csops(getpid(), 0, &flags, sizeof(flags)) == 0 && (flags & 0x1u) != 0;
        int expect = -1;
        if (atomic_compare_exchange_strong(&known, &expect, ok) && !ok)
            fprintf(stderr, "hayt_metal: MetalFX temporal upscaling is off and spatial is used: this process has no valid code signature, "
                            "so the Neural Engine refuses the temporal scaler and the GPU would time out. The title still jitters its frames for temporal, "
                            "so the image shimmers. Sign Wine's loader (codesign -f -s - target/wine-cx/lib/wine/x86_64-unix/wine), or set HAYT_FIDELITYFX_METALFX=spatial for a steady image.\n");
        v = ok;
    }
    return v;
}

static MTLFXTemporalScalerDescriptor *mfx_descriptor(struct mfx_temporal_key key)
{
    MTLFXTemporalScalerDescriptor *desc = [MTLFXTemporalScalerDescriptor new];
    desc.colorTextureFormat = key.color_fmt;
    desc.depthTextureFormat = key.depth_fmt;
    desc.motionTextureFormat = key.motion_fmt;
    desc.outputTextureFormat = (key.cfg_flags & 32) ? MTLPixelFormatRGB9E5Float : MTLPixelFormatRGBA16Float;
    desc.inputWidth = key.in_w;
    desc.inputHeight = key.in_h;
    desc.outputWidth = key.out_w;
    desc.outputHeight = key.out_h;
    desc.autoExposureEnabled = (key.cfg_flags & 1) != 0;
    desc.requiresSynchronousInitialization = YES;
    if (key.cfg_flags & 8) {
        desc.inputContentPropertiesEnabled = YES;
        float min_s = [MTLFXTemporalScalerDescriptor supportedInputContentMinScaleForDevice:device];
        float max_s = [MTLFXTemporalScalerDescriptor supportedInputContentMaxScaleForDevice:device];
        desc.inputContentMinScale = min_s > 1.0f ? min_s : 1.0f;
        desc.inputContentMaxScale = max_s < 3.0f ? max_s : 3.0f;
    }
    if (key.cfg_flags & 16) {
        desc.reactiveMaskTextureEnabled = YES;
        desc.reactiveMaskTextureFormat = key.reactive_fmt;
    }
    if ((key.cfg_flags & 2) && [desc respondsToSelector:@selector(setOutputResolutionMotionVectorsEnabled:)])
        ((void (*)(id, SEL, BOOL))objc_msgSend)(desc, @selector(setOutputResolutionMotionVectorsEnabled:), YES);
    if ((key.cfg_flags & 4) && [desc respondsToSelector:@selector(setJitteredMotionVectorsEnabled:)])
        ((void (*)(id, SEL, BOOL))objc_msgSend)(desc, @selector(setJitteredMotionVectorsEnabled:), YES);
    return desc;
}

static int mfx_hint(const char *hint, struct mfx_temporal_key *key)
{
    unsigned width, height, out_width, out_height;
    char extra;
    if (!hint || hint[strspn(hint, "0123456789x,")] ||
        sscanf(hint, "%4ux%4u,%4ux%4u%c", &width, &height, &out_width, &out_height, &extra) != 4 ||
        !width || !height || width > out_width || height > out_height ||
        out_width > 4096 || out_height > 4096) return 0;
    *key = (struct mfx_temporal_key){
        .color_fmt = MTLPixelFormatRGBA16Float,
        // With `HAYT_METALFX_DROPS` the scaler reads a depth of its own (mfx-drops.h).
        .depth_fmt = mfx_drops_setting() ? MTLPixelFormatR32Float : MTLPixelFormatDepth32Float_Stencil8,
        .motion_fmt = MTLPixelFormatRG16Float, .in_w = width, .in_h = height,
        .out_w = out_width, .out_h = out_height
    };
    return 1;
}

static pthread_mutex_t prewarm_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t prewarm_done = PTHREAD_COND_INITIALIZER;
static id<MTLFXTemporalScaler> prewarmed;
static __strong id prewarmed4;
static struct mfx_temporal_key prewarm_key;
static id<MTLDevice> prewarm_device;
static int prewarm_consumed, prewarm_making;
#if HAYT_HAVE_MTL4
static int mtl4_prewarm_want_fx4(void);
static id mtl4_make_prewarm_temporal(id<MTLDevice> dev, MTLFXTemporalScalerDescriptor *desc);
#endif

// The temporal scaler the title's upscale last had made, kept beside the shader cache: the next start makes the same
// one in the background at its first present (the menus), so the first upscale in the world does not wait the
// 0.5 to 1 s its making takes with the submit lock held. A key that no longer fits (another output or render size)
// is simply not used, and the upscale makes its own as before.
static NSString *mfx_key_path(void)
{
    return archive_root ? [archive_root stringByAppendingPathComponent:@"temporal-scaler.key"] : nil;
}

static void mfx_remember(struct mfx_temporal_key key)
{
    NSString *path = mfx_key_path();
    if (!path) return;
    NSData *now = [NSData dataWithBytes:&key length:sizeof(key)];
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^{
        if (![[NSData dataWithContentsOfFile:path] isEqualToData:now]) [now writeToFile:path atomically:YES];
    });
}

static int mfx_remembered(struct mfx_temporal_key *key)
{
    NSString *path = mfx_key_path();
    NSData *kept = path ? [NSData dataWithContentsOfFile:path] : nil;
    if (kept.length != sizeof(*key)) return 0;
    memcpy(key, kept.bytes, sizeof(*key));
    return key->in_w && key->in_h && key->in_w <= key->out_w && key->in_h <= key->out_h
        && key->out_w <= 8192 && key->out_h <= 8192 && key->cfg_flags < 32;
}

// HAYT_METALFX_PREWARM: a size pair makes that scaler; 0 makes none; unset (or anything else) makes the one
// remembered from the last start.
static void mfx_prepare(struct mfx_temporal_key key, int remembered)
{
    id<MTLDevice> selected = device;
    pthread_mutex_lock(&prewarm_lock);
    if (prewarm_making) {
        pthread_mutex_unlock(&prewarm_lock);
        return;
    }
    prewarm_consumed = 0;
    prewarm_making = 1;
    prewarm_key = key;
    pthread_mutex_unlock(&prewarm_lock);
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^{
        @autoreleasepool {
            u64 began = now_ns();
            MTLFXTemporalScalerDescriptor *desc = mfx_descriptor(key);
            desc.requiresSynchronousInitialization = NO;
            int want4 = 0;
            id ready4 = nil;
            id<MTLFXTemporalScaler> ready = nil;
#if HAYT_HAVE_MTL4
            want4 = mtl4_prewarm_want_fx4();
            if (want4) ready4 = mtl4_make_prewarm_temporal(selected, desc);
#endif
            if (!want4) ready = [desc newTemporalScalerWithDevice:selected];
            pthread_mutex_lock(&prewarm_lock);
            if ((ready || ready4) && !prewarm_consumed) {
                prewarmed = ready;
                prewarmed4 = ready4;
                prewarm_device = selected;
            }
            prewarm_making = 0;
            pthread_cond_broadcast(&prewarm_done);
            pthread_mutex_unlock(&prewarm_lock);
            fprintf(stderr, "hayt_metal: MetalFX%s temporal scaler %lux%lu -> %lux%lu %s in the background in %.0f ms%s\n",
                    want4 ? " 4" : "",
                    (unsigned long)key.in_w, (unsigned long)key.in_h, (unsigned long)key.out_w, (unsigned long)key.out_h,
                    (ready || ready4) ? "made" : "not made", (double)(now_ns() - began) / 1e6,
                    remembered ? " (the last start's)" : "");
        }
    });
}

static void mfx_prewarm(void)
{
    struct mfx_temporal_key key;
    const char *mode = getenv("HAYT_FIDELITYFX_METALFX");
    const char *hint = getenv("HAYT_METALFX_PREWARM");
#ifdef HAYT_HAVE_FSR4
    // HAYT_FSR4_PREPARE (on unless 0): the same for FSR 4, whose first frame else compiles its kernels inside the
    // world's first submission. The kind of frame is the last run's.
    if (fsr4_requested() && archive_root) {
        NSString *kind = [archive_root stringByAppendingPathComponent:@"fsr4-frame.key"];
        dispatch_async(dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^{ hayt_fsr4_prepare(device, kind); });
    }
#endif
    if (hint && !strcmp(hint, "0")) return;
    if (!mode || strcmp(mode, "temporal") || !mfx_temporal_allowed() ||
        ![MTLFXTemporalScalerDescriptor supportsDevice:device]) return;
    int remembered = 0;
    if (!mfx_hint(hint, &key)) {
        if (!mfx_remembered(&key)) return;
        remembered = 1;
    }
    mfx_prepare(key, remembered);
}

// Measured on M5 Pro only. Prepare the other balanced-path tier while
// gameplay continues.
static void mfx_next_size(struct mfx_temporal_key key)
{
    const char *budget = getenv("HAYT_FRAME_BUDGET");
    const char *hint = getenv("HAYT_METALFX_PREWARM");
    int adaptive = budget && !strcmp(budget, "adaptive") && key.out_w == 1920 && key.out_h == 1080;
    // Launch at balanced even if the previous session ended at half size.
    if (!adaptive || key.in_w != 960 || key.in_h != 544) mfx_remember(key);
    if (!adaptive || (hint && !strcmp(hint, "0"))) return;
    if (key.in_w == 1120 && key.in_h == 624) {
        key.in_w = 960;
        key.in_h = 544;
    } else if (key.in_w == 960 && key.in_h == 544) {
        key.in_w = 1120;
        key.in_h = 624;
    } else return;
    mfx_prepare(key, 0);
}

static id<MTLFXTemporalScaler> mfx_take_prewarmed(struct mfx_temporal_key want)
{
    pthread_mutex_lock(&prewarm_lock);
    // The one being made is the one wanted: the rest of its making is shorter than making a second beside it.
    while (prewarm_making && !prewarm_consumed && !memcmp(&prewarm_key, &want, sizeof(want)))
        pthread_cond_wait(&prewarm_done, &prewarm_lock);
    prewarm_consumed = 1;
    id<MTLFXTemporalScaler> ready = prewarmed;
    int match = ready && prewarm_device == device && !memcmp(&prewarm_key, &want, sizeof(want));
    prewarmed = nil;
    prewarmed4 = nil;
    prewarm_device = nil;
    pthread_mutex_unlock(&prewarm_lock);
    if (match) fprintf(stderr, "hayt_metal: reusing prewarmed MetalFX temporal scaler\n");
    return match ? ready : nil;
}

static id mfx_take_prewarmed4(struct mfx_temporal_key want)
{
    pthread_mutex_lock(&prewarm_lock);
    while (prewarm_making && !prewarm_consumed && !memcmp(&prewarm_key, &want, sizeof(want)))
        pthread_cond_wait(&prewarm_done, &prewarm_lock);
    prewarm_consumed = 1;
    id ready = prewarmed4;
    int match = ready && prewarm_device == device && !memcmp(&prewarm_key, &want, sizeof(want));
    prewarmed = nil;
    prewarmed4 = nil;
    prewarm_device = nil;
    pthread_mutex_unlock(&prewarm_lock);
    if (match) fprintf(stderr, "hayt_metal: reusing prewarmed MetalFX 4 temporal scaler\n");
    return match ? ready : nil;
}

static id<MTLTexture> ensure_mfx_out(NSUInteger w, NSUInteger h, MTLTextureUsage req_usage, NSMutableArray *cb_retain)
{
    MTLTextureUsage need = req_usage | MTLTextureUsageShaderRead;
    if (mfx_out && mfx_out_w == w && mfx_out_h == h && (mfx_out_usage & need) == need) return mfx_out;
    if (mfx_out) {
        [cb_retain addObject:mfx_out];
        defer_unresident(mfx_out);
        mfx_out = nil;
    }
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                                                 width:w height:h mipmapped:NO];
    d.storageMode = MTLStorageModePrivate;
    d.hazardTrackingMode = MTLHazardTrackingModeUntracked;
    d.usage = need;
    mfx_out = [device newTextureWithDescriptor:d];
    if (mfx_out) {
        make_resident(mfx_out);
        mfx_out_w = w;
        mfx_out_h = h;
        mfx_out_usage = need;
    }
    return mfx_out;
}

static id<MTLTexture> ensure_mfx_exp(void)
{
    if (mfx_exp) return mfx_exp;
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR16Float
                                                                                 width:1 height:1 mipmapped:NO];
    d.storageMode = MTLStorageModePrivate;
    d.hazardTrackingMode = MTLHazardTrackingModeUntracked;
    d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    mfx_exp = [device newTextureWithDescriptor:d];
    if (mfx_exp) make_resident(mfx_exp);
    return mfx_exp;
}

// A 1x1 R16Float exposure texture holding 1.0h. MetalFX's autoExposureEnabled
// writes an all-zero black frame whenever the HDR color input contains any
// +Inf texel; passing a constant 1.0 exposure texture avoids that blackout.
static id<MTLTexture> ensure_mfx_unit_exp(void)
{
    if (mfx_unit_exp) return mfx_unit_exp;
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR16Float
                                                                                 width:1 height:1 mipmapped:NO];
    d.storageMode = MTLStorageModeShared;
    d.hazardTrackingMode = MTLHazardTrackingModeUntracked;
    d.usage = MTLTextureUsageShaderRead;
    mfx_unit_exp = [device newTextureWithDescriptor:d];
    if (mfx_unit_exp) {
        uint16_t one = 0x3c00u; // 1.0 in IEEE-754 binary16
        [mfx_unit_exp replaceRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0 withBytes:&one bytesPerRow:2];
        make_resident(mfx_unit_exp);
    }
    return mfx_unit_exp;
}

// `pad`: the kernels' ClearUavArgs starts with a uint4, so Metal takes 48 bytes (API validation stops at 40).
struct clear_uav_args { uint32_t v[4]; uint32_t x0, y0, w, h, slices, channels, pad[2]; };
_Static_assert(sizeof(struct clear_uav_args) == 48, "ClearUavArgs in the kernels");

static id<MTLComputePipelineState> clear_uav_pipeline(u64 mode)
{
    static id<MTLComputePipelineState> made[11];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSError *e = nil;
        id<MTLLibrary> l = [device newLibraryWithSource:[NSString stringWithUTF8String:CLEAR_UAV_SOURCE] options:nil error:&e];
        static NSString *names[11] = {
            @"clear_buf_u32",
            @"clear_tex2d_f", @"clear_tex2d_u", @"clear_tex2d_i",
            @"clear_tex2da_f", @"clear_tex2da_u", @"clear_tex2da_i",
            @"clear_tex3d_f", @"clear_tex3d_u", @"clear_tex3d_i",
            @"scale_tex3d_f"
        };
        for (int i = 0; i < 11; i++) {
            id<MTLFunction> f = [l newFunctionWithName:names[i]];
            made[i] = f ? [device newComputePipelineStateWithFunction:f error:&e] : nil;
            if (!made[i]) fprintf(stderr, "hayt_metal: clear_uav[%d] failed: %s\n", i, e.localizedDescription.UTF8String ?: "?");
        }
    });
    return mode < 11 ? made[mode] : nil;
}

// K_CLEAR_RECT: ClearRenderTargetView of a rectangle of a target no compute clear can write (made without
// shader write, or of a format shaders cannot write, sRGB among them). One triangle over the scissor
// rectangle writes the colour: as floats, or as the integers the caller converted them to.
static const char *CLEAR_RECT_SOURCE =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct ClearRectOut { float4 position [[position]]; };\n"
    "vertex ClearRectOut clear_rect_v(uint i [[vertex_id]]) {\n"
    "    ClearRectOut o;\n"
    "    o.position = float4(float((i << 1) & 2u) * 2.0 - 1.0, float(i & 2u) * 2.0 - 1.0, 0.0, 1.0);\n"
    "    return o;\n"
    "}\n"
    "fragment float4 clear_rect_f(constant float4 &c [[buffer(0)]]) { return c; }\n"
    "fragment uint4 clear_rect_u(constant uint4 &c [[buffer(0)]]) { return c; }\n"
    "fragment int4 clear_rect_i(constant int4 &c [[buffer(0)]]) { return c; }\n";

// The pipeline that clears a rectangle of a target of `format` with `samples` samples; nil (said once for
// each) where Metal makes none. Kept for the run: a title clears rectangles of few kinds of target.
static id<MTLRenderPipelineState> clear_rect_pipeline(MTLPixelFormat format, NSUInteger samples, u64 type)
{
    enum { CAP = 32 };
    static struct { MTLPixelFormat format; NSUInteger samples; u64 type; __strong id<MTLRenderPipelineState> state; } made[CAP];
    static int used;
    static id<MTLLibrary> library;
    static os_unfair_lock lock = OS_UNFAIR_LOCK_INIT;
    if (type > 2) return nil;
    id<MTLRenderPipelineState> state = nil;
    os_unfair_lock_lock(&lock);
    int i = 0;
    while (i < used && !(made[i].format == format && made[i].samples == samples && made[i].type == type)) i++;
    if (i < used) {
        state = made[i].state;
    } else if (used < CAP) {
        NSError *e = nil;
        if (!library) library = [device newLibraryWithSource:[NSString stringWithUTF8String:CLEAR_RECT_SOURCE] options:nil error:&e];
        if (library) {
            static NSString *names[3] = { @"clear_rect_f", @"clear_rect_u", @"clear_rect_i" };
            MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
            d.vertexFunction = [library newFunctionWithName:@"clear_rect_v"];
            d.fragmentFunction = [library newFunctionWithName:names[type]];
            d.colorAttachments[0].pixelFormat = format;
            d.rasterSampleCount = samples ? samples : 1;
            state = [device newRenderPipelineStateWithDescriptor:d error:&e];
        }
        if (!state)
            fprintf(stderr, "hayt_metal: no pipeline to clear a rectangle of format %lu, %lu samples, type %llu: %s\n",
                    (unsigned long)format, (unsigned long)samples, type, e.localizedDescription.UTF8String ?: "?");
        made[used].format = format; made[used].samples = samples; made[used].type = type; made[used].state = state;
        used++;
    }
    os_unfair_lock_unlock(&lock);
    return state;
}

// Compute kernels for GPU-side indirect RECTANGLE_LIST vertex expansion (3 corners -> 6 triangle vertices).
static const char *EXPAND_RECTS_SOURCE =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct RectExpandParams {\n"
    "    uint stride; uint max_rects; uint elems_len; uint indexed; uint src_verts; uint records;\n"
    "    uint elem_off[16]; uint elem_kind[16]; uint elem_n[16];\n"
    "};\n"
    "struct RectRewriteParams { uint max_rects; uint is_indexed; uint records; };\n"
    "static inline uint elem_bytes(uint k) { return k == 0 ? 4u : ((k == 1 || k == 2 || k == 4) ? 2u : 1u); }\n"
    "static inline float read_comp(const device uchar *p, uint k) {\n"
    "    if (k == 0) { uint u = uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16) | (uint(p[3]) << 24); return as_type<float>(u); }\n"
    "    if (k == 1) { ushort u = ushort(p[0]) | (ushort(p[1]) << 8); return float(as_type<half>(u)); }\n"
    "    if (k == 2) { ushort u = ushort(p[0]) | (ushort(p[1]) << 8); return float(u) / 65535.0f; }\n"
    "    if (k == 3) { return float(p[0]) / 255.0f; }\n"
    "    if (k == 4) { short s = as_type<short>(ushort(uint(p[0]) | (uint(p[1]) << 8))); return max(float(s) / 32767.0f, -1.0f); }\n"
    "    char s = as_type<char>(p[0]); return max(float(s) / 127.0f, -1.0f);\n"
    "}\n"
    "static inline void write_comp(device uchar *p, uint k, float v) {\n"
    "    if (k == 0) { uint u = as_type<uint>(v); p[0]=u&255; p[1]=(u>>8)&255; p[2]=(u>>16)&255; p[3]=(u>>24)&255; }\n"
    "    else if (k == 1) { ushort u = as_type<ushort>(half(v)); p[0]=u&255; p[1]=(u>>8)&255; }\n"
    "    else if (k == 2) { ushort u = ushort(rint(clamp(v, 0.0f, 1.0f) * 65535.0f)); p[0]=u&255; p[1]=(u>>8)&255; }\n"
    "    else if (k == 3) { p[0] = uchar(rint(clamp(v, 0.0f, 1.0f) * 255.0f)); }\n"
    "    else if (k == 4) { ushort u = as_type<ushort>(short(rint(clamp(v, -1.0f, 1.0f) * 32767.0f))); p[0]=u&255; p[1]=(u>>8)&255; }\n"
    "    else { p[0] = as_type<uchar>(char(rint(clamp(v, -1.0f, 1.0f) * 127.0f))); }\n"
    "}\n"
    "static inline uint fetch_index(const device uchar *ib, uint idx, uint indexed, int base_v, uint max_v) {\n"
    "    uint raw = (indexed == 2u)\n"
    "        ? (uint(ib[idx*4u]) | (uint(ib[idx*4u+1u]) << 8) | (uint(ib[idx*4u+2u]) << 16) | (uint(ib[idx*4u+3u]) << 24))\n"
    "        : (uint(ib[idx*2u]) | (uint(ib[idx*2u+1u]) << 8));\n"
    "    int v = int(raw) + base_v;\n"
    "    return uint(clamp(v, 0, max(int(max_v) - 1, 0)));\n"
    "}\n"
    "kernel void expand_rects_indirect(\n"
    "    const device uint *all_args [[buffer(0)]],\n"
    "    const device uchar *src [[buffer(1)]],\n"
    "    device uchar *dst [[buffer(2)]],\n"
    "    constant RectExpandParams &p [[buffer(3)]],\n"
    "    const device uchar *ib [[buffer(4)]],\n"
    "    uint2 gid [[thread_position_in_grid]]\n"
    ") {\n"
    "    uint rid = gid.x, rec = gid.y;\n"
    "    if (rec >= p.records) return;\n"
    "    const device uint *args = all_args + rec * 5u;\n"
    "    uint rects = min(args[0] / 3u, p.max_rects);\n"
    "    if (rid >= rects || p.stride == 0 || p.src_verts == 0) return;\n"
    "    uint start_i = args[2];\n"
    "    uint v0, v1, v2;\n"
    "    if (p.indexed == 0u) {\n"
    "        uint last = p.src_verts - 1u;\n"
    "        v0 = min(start_i + rid * 3u, last);\n"
    "        v1 = min(v0 + 1u, last);\n"
    "        v2 = min(v0 + 2u, last);\n"
    "    } else {\n"
    "        int bv = as_type<int>(args[3]);\n"
    "        v0 = fetch_index(ib, start_i + rid * 3u, p.indexed, bv, p.src_verts);\n"
    "        v1 = fetch_index(ib, start_i + rid * 3u + 1u, p.indexed, bv, p.src_verts);\n"
    "        v2 = fetch_index(ib, start_i + rid * 3u + 2u, p.indexed, bv, p.src_verts);\n"
    "    }\n"
    "    uint s0 = v0 * p.stride;\n"
    "    uint s1 = v1 * p.stride;\n"
    "    uint s2 = v2 * p.stride;\n"
    "    uint right = 1u;\n"
    "    for (uint e = 0; e < p.elems_len; e++) {\n"
    "        uint k = p.elem_kind[e], off = p.elem_off[e], n = p.elem_n[e];\n"
    "        uint eb = elem_bytes(k);\n"
    "        if (k <= 1u && n >= 2u && off + 2u * eb <= p.stride) {\n"
    "            float2 q0 = float2(read_comp(src + s0 + off, k), read_comp(src + s0 + off + eb, k));\n"
    "            float2 q1 = float2(read_comp(src + s1 + off, k), read_comp(src + s1 + off + eb, k));\n"
    "            float2 q2 = float2(read_comp(src + s2 + off, k), read_comp(src + s2 + off + eb, k));\n"
    "            float d0 = abs(dot(q1 - q0, q2 - q0));\n"
    "            float d1 = abs(dot(q0 - q1, q2 - q1));\n"
    "            float d2 = abs(dot(q0 - q2, q1 - q2));\n"
    "            right = (d0 <= d1 && d0 <= d2) ? 0u : ((d1 <= d2) ? 1u : 2u);\n"
    "            break;\n"
    "        }\n"
    "    }\n"
    "    uint a = (right + 2u) % 3u, b = (right + 1u) % 3u;\n"
    "    uint sv[3] = { s0, s1, s2 };\n"
    "    uint map[6] = { 0u, 1u, 2u, a, b, a };\n"
    "    uint db = (rec * p.max_rects + rid) * 6u * p.stride;\n"
    "    for (uint slot = 0; slot < 6u; slot++) {\n"
    "        uint sp = sv[map[slot]], dp = db + slot * p.stride;\n"
    "        for (uint i = 0; i < p.stride; i++) dst[dp + i] = src[sp + i];\n"
    "    }\n"
    "    uint d5 = db + 5u * p.stride;\n"
    "    for (uint e = 0; e < p.elems_len; e++) {\n"
    "        uint k = p.elem_kind[e], off = p.elem_off[e], n = p.elem_n[e];\n"
    "        uint eb = elem_bytes(k);\n"
    "        uint inside = (off < p.stride) ? ((p.stride - off) / eb) : 0u;\n"
    "        uint cnt = min(n, inside);\n"
    "        for (uint c = 0; c < cnt; c++) {\n"
    "            uint co = off + c * eb;\n"
    "            float va = read_comp(src + sv[a] + co, k);\n"
    "            float vb = read_comp(src + sv[b] + co, k);\n"
    "            float vr = read_comp(src + sv[right] + co, k);\n"
    "            write_comp(dst + d5 + co, k, va + vb - vr);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "kernel void rewrite_rect_indirect(device uint *all_args [[buffer(0)]], constant RectRewriteParams &rw [[buffer(1)]],\n"
    "                                  uint rec [[thread_position_in_grid]]) {\n"
    "    if (rec >= rw.records) return;\n"
    "    device uint *args = all_args + rec * 5u;\n"
    "    uint rects = min(args[0] / 3u, rw.max_rects);\n"
    "    args[0] = rects * 6u;\n"
    "    args[2] = rec * rw.max_rects * 6u;\n"
    "    if (rw.is_indexed != 0u) args[3] = args[4];\n"
    "}\n";

struct rect_expand_params {
    uint32_t stride, max_rects, elems_len, indexed, src_verts, records;
    uint32_t elem_off[16], elem_kind[16], elem_n[16];
};
struct rect_rewrite_params { uint32_t max_rects, is_indexed, records; };
// K_EXPAND_RECTS_INDIRECT's operand 4: the most rectangles a record in its low half, the records (each expands into a
// run of that many) in its high half.
static inline u64 rect_records(u64 operand) { return operand >> 32 ? operand >> 32 : 1; }

static id<MTLComputePipelineState> expand_rects_pipeline(int rewrite)
{
    static id<MTLComputePipelineState> made[2];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSError *e = nil;
        id<MTLLibrary> l = [device newLibraryWithSource:[NSString stringWithUTF8String:EXPAND_RECTS_SOURCE] options:nil error:&e];
        static NSString *names[2] = {@"expand_rects_indirect", @"rewrite_rect_indirect"};
        for (int i = 0; i < 2; i++) {
            id<MTLFunction> f = [l newFunctionWithName:names[i]];
            made[i] = f ? [device newComputePipelineStateWithFunction:f error:&e] : nil;
            if (!made[i]) fprintf(stderr, "hayt_metal: expand_rects[%d] failed: %s\n", i, e.localizedDescription.UTF8String ?: "?");
        }
    });
    return made[rewrite ? 1 : 0];
}

// Compute kernels for HAYT_AMBIENT=estimate (MSL port of ambient_estimate_set.rs::SOURCE).
#include "ambient-source.h"

#include "ambient-smooth.h"

static id<MTLComputePipelineState> ambient_pipeline(u64 pass)
{
    static id<MTLComputePipelineState> made[8];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        ambient_cells = [device newBufferWithLength:(2 * 2304 + 2 + 5 * 144) * 16 options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
        ambient_points = [device newBufferWithLength:160 * 90 * 48 options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
        if (ambient_cells) { memset(ambient_cells.contents, 0, ambient_cells.length); make_resident(ambient_cells); }
        if (ambient_points) { memset(ambient_points.contents, 0, ambient_points.length); make_resident(ambient_points); }
        NSError *e = nil;
        // Safe math: the kernels' NaN checks (sane, clamp) must survive, or one NaN
        // from the title's images stays in the running mean and lights nothing.
        MTLCompileOptions *co = [MTLCompileOptions new];
        co.mathMode = MTLMathModeSafe;
        const char *recip = getenv("HAYT_METAL_AMBIENT_RECIP");
        const char *shade = getenv("HAYT_METAL_AMBIENT_SHADE");
        BOOL useRecip = recip && !strcmp(recip, "1");
        BOOL useShade = shade && !strcmp(shade, "1");
        const char *unroll = getenv("HAYT_METAL_AMBIENT_UNROLL");
        BOOL useUnroll = unroll && !strcmp(unroll, "1");
        const char *ao = getenv("HAYT_METAL_AMBIENT_UNROLL_AO");
        ambient_unroll_ao = ao && !strcmp(ao, "1");
        // On unless 0: blocks of cells far from a point count whole in the gather (far_block in ambient-source.h).
        const char *blocks = getenv("HAYT_METAL_AMBIENT_FAR");
        BOOL useFar = !blocks || strcmp(blocks, "0");
        co.preprocessorMacros = @{@"AMBIENT_FAR": @(useFar ? 1 : 0),
                                  @"AMBIENT_RECIP": @(useRecip ? 1 : 0), @"AMBIENT_SHADE": @(useShade ? 1 : 0),
                                  @"AMBIENT_UNROLL_AO": @(ambient_unroll_ao),
                                  @"AMBIENT_UNROLL": @(useUnroll ? 1 : 0)};
        fprintf(stderr, "hayt_metal: ambient gather sums %s (HAYT_METAL_AMBIENT_FAR=%d)\n",
                useFar ? "far cells by blocks of 16" : "every cell", useFar ? 1 : 0);
        if (useUnroll && !useFar)
            fprintf(stderr, "hayt_metal: ambient gather unroll count 6 (HAYT_METAL_AMBIENT_UNROLL=1)\n");
        if (useShade)
            fprintf(stderr, "hayt_metal: ambient shading uses reciprocals (HAYT_METAL_AMBIENT_SHADE=1)\n");
        if (useRecip) {
            fprintf(stderr, "hayt_metal: ambient gather uses reciprocals (HAYT_METAL_AMBIENT_RECIP=1)\n");
        }
        id<MTLLibrary> l = [device newLibraryWithSource:[NSString stringWithUTF8String:AMBIENT_SOURCE] options:co error:&e];
        if (!l) fprintf(stderr, "hayt_metal: ambient library failed: %s\n", e.localizedDescription.UTF8String ?: "?");
        static NSString *names[8] = {@"ambient_keep", @"ambient_mean", @"ambient_place", @"ambient_gather", @"ambient_raise", @"ambient_air", @"ambient_hold", @"ambient_hold_f"};
        for (int i = 0; i < 8; i++) {
            id<MTLFunction> f = [l newFunctionWithName:names[i]];
            made[i] = f ? [device newComputePipelineStateWithFunction:f error:&e] : nil;
            if (!made[i]) fprintf(stderr, "hayt_metal: ambient[%d] failed: %s\n", i, e.localizedDescription.UTF8String ?: "?");
        }
        ambient_smooth_make(co);
        const char *large = getenv("HAYT_METAL_AMBIENT_LARGE_GROUPS");
        if (large && !strcmp(large, "1") && made[4]) {
            ambient_large_groups = made[4].maxTotalThreadsPerThreadgroup >= 1024;
            fprintf(stderr, "hayt_metal: ambient shading groups %s (pipeline limit %lu)\n",
                    ambient_large_groups ? "32x32" : "8x8", (unsigned long)made[4].maxTotalThreadsPerThreadgroup);
        }
        const char *reuse = getenv("HAYT_METAL_AMBIENT_DEPTH_CACHE");
        if (reuse && !strcmp(reuse, "1") && made[3] && made[4]) {
            NSMutableDictionary *macros = [co.preprocessorMacros mutableCopy];
            macros[@"AMBIENT_DEPTH_CACHE"] = @1;
            const char *occlusion = getenv("HAYT_METAL_AMBIENT_OCCLUSION_UNROLL");
            BOOL unrollOcclusion = occlusion ? !strcmp(occlusion, "1") : [device.name isEqualToString:@"Apple M2 Pro"];
            macros[@"AMBIENT_OCCLUSION_UNROLL"] = @(useShade && unrollOcclusion && !ambient_unroll_ao);
            co.preprocessorMacros = macros;
            id<MTLLibrary> cached = [device newLibraryWithSource:[NSString stringWithUTF8String:AMBIENT_SOURCE] options:co error:&e];
            id<MTLFunction> gather = [cached newFunctionWithName:names[3]];
            id<MTLFunction> raise = [cached newFunctionWithName:names[4]];
            id<MTLFunction> hold = [cached newFunctionWithName:names[6]];
            id<MTLFunction> hold_f = [cached newFunctionWithName:names[7]];
            if (gather && raise) {
                cached_gather = [device newComputePipelineStateWithFunction:gather error:&e];
                cached_raise = [device newComputePipelineStateWithFunction:raise error:&e];
                cached_hold = hold ? [device newComputePipelineStateWithFunction:hold error:&e] : nil;
                cached_hold_f = hold_f ? [device newComputePipelineStateWithFunction:hold_f error:&e] : nil;
                const char *wide = getenv("HAYT_METAL_AMBIENT_CACHED_GROUPS");
                if (cached_raise && wide && !strcmp(wide, "1")) {
                    MTLSize limit = device.maxThreadsPerThreadgroup;
                    BOOL supported = limit.width >= 16 && limit.height >= 48 && cached_raise.maxTotalThreadsPerThreadgroup >= 768;
                    cached_raise_threads = supported ? MTLSizeMake(16, 48, 1) : MTLSizeMake(8, 8, 1);
                }
                if (cached_gather && cached_raise &&
                    (cached_raise_threads.width || !ambient_large_groups || cached_raise.maxTotalThreadsPerThreadgroup >= 1024)) {
                    ambient_depth = [device newBufferWithLength:160 * 90 * 4 * sizeof(float) options:MTLResourceStorageModePrivate];
                    if (ambient_depth) make_resident(ambient_depth);
                }
            }
            if (!ambient_depth)
                fprintf(stderr, "hayt_metal: ambient depth cache unavailable, using original pipelines\n");
        }
    });
    return pass < 8 ? made[pass] : nil;
}

// `clamp_draws` of the same library, for the batches `single_draws` takes; nil where the device cannot run it.
static id<MTLComputePipelineState> clamp_draws_made;
static id<MTLComputePipelineState> clamp_batch_pipeline(void)
{
    static id<MTLComputePipelineState> made;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSError *e = nil;
        // HAYT_METAL_MESH_N00=1: a mesh record whose first
        // count is not zero runs as (n, 1, 1). The title writes such records as (n, 0, 0), which the clamp of the other two
        // counts to at most 1 left at no groups at all: the sand next to the camera drew black. (0, y, z) stays empty.
        MTLCompileOptions *co = nil;
        const char *n00 = getenv("HAYT_METAL_MESH_N00");
        const char *fast = getenv("HAYT_METAL_SINGLE_CLAMP");
        NSMutableDictionary *macros = [NSMutableDictionary dictionary];
        if (fast && !strcmp(fast, "1")) macros[@"FAST_SINGLE_RECORD"] = @1;
        if (n00 && atoi(n00)) {
            macros[@"MESH_N00"] = @1;
            fprintf(stderr, "hayt_metal: mesh records (n, 0, 0) run as (n, 1, 1) (HAYT_METAL_MESH_N00)\n");
        }
        if (macros.count) {
            co = [MTLCompileOptions new];
            co.preprocessorMacros = macros;
        }
        id<MTLLibrary> l = [device newLibraryWithSource:[NSString stringWithUTF8String:CLAMP_SOURCE] options:co error:&e];
        id<MTLFunction> f = [l newFunctionWithName:@"clamp_batch"];
        made = f ? [device newComputePipelineStateWithFunction:f error:&e] : nil;
        if (!made) fprintf(stderr, "hayt_metal: indirect clamp did not build: %s\n", e.localizedDescription.UTF8String ?: "?");
        f = [l newFunctionWithName:@"clamp_draws"];
        clamp_draws_made = f ? [device newComputePipelineStateWithFunction:f error:&e] : nil;
        if (clamp_draws_made && (clamp_draws_made.threadExecutionWidth > 32 || clamp_draws_made.maxTotalThreadsPerThreadgroup < 64))
            clamp_draws_made = nil;
    });
    return made;
}

// The vertices one primitive of Metal primitive type `p` takes. A draw of fewer makes nothing, as on D3D12, and one
// with millions of instances is said to hang an Apple GPU (kIOGPUCommandBufferCallbackErrorHang, seen in macbox-gdk):
// such direct draws are not submitted, and such indirect records run empty.
static uint32_t draw_least(u64 p)
{
    return p == 1 || p == 2 ? 2 : p == 3 || p == 4 ? 3 : 1; // a line and its strip; a triangle and its strip
}
// A clamp job's `vertices` for the operands `c` of a K_INDIRECT: a geometry draw's vertices a group; of a plain or
// indexed draw, `draw_least` above whether it draws rectangles.
static uint32_t clamp_vertices(const u64 *c)
{
    if (c[0] >= 4) return (uint32_t)c[8];
    if (c[0] > 1) return 0;
    return draw_least(c[8]) << 4 | (c[0] == 0 && c[9]);
}

struct clamp_job {
    u64 in_gpu;
    u64 count_gpu;
    uint32_t out_off, kind, stride, records, counted, widest, vertices, budget;
};
_Static_assert(sizeof(struct clamp_job) == 48, "clamp_job must match MSL ClampJob (48 bytes)");

// Each command list has a budget of its own in a command buffer that holds many (clamp-source.h). A list's indirect
// commands carry its number in the high half of their `widest` operand; the first list's budget word is the
// scratch's first, and each change of list takes 16 fresh bytes of the scratch (the sizing pass allows for one a
// command). Word 1 counts the records cut.
struct clamp_budget { u64 list; uint32_t word, seen; };
static uint32_t clamp_budget_word(struct clamp_budget *b, u64 widest, id<MTLBuffer> scratch, u64 *scratch_used)
{
    const u64 list = widest >> 32;
    if (b->seen && list != b->list) {
        memset((uint8_t *)scratch.contents + *scratch_used, 0, 16);
        b->word = (uint32_t)(*scratch_used / 4);
        *scratch_used += 16;
    }
    b->list = list;
    b->seen = 1;
    return b->word;
}
// (The GPU has finished with a buffer taken again.)
static void clamp_cuts_note(id<MTLBuffer> scratch)
{
    atomic_fetch_add(&clamp_cut, ((const uint32_t *)scratch.contents)[1]);
}

// Keep the sizing pass and the encoder on the same direct path. The input
// starts at the first operand after the K_INDIRECT header.
static inline int direct_dispatch(const u64 *o, int mode)
{
    return mode > 0 && o[0] == 2 && o[1] && o[4] == 1 && !o[5];
}

// The first indirect dispatch behind a K_DRAIN keeps its clamped copy: HAYT_DRAIN_BEFORE names the program whose stale
// group count makes far scenery blink, and read by the GPU's front end it can still be the old one after the commit. A
// copy made by a dispatch is not. `drained` is set by K_DRAIN and taken by the next indirect dispatch that has records.
static inline int direct_behind(const u64 *o, int mode, int drained)
{
    return !drained && direct_dispatch(o, mode);
}
static inline int takes_drain(const u64 *o) { return o[0] == 2 && o[4]; }

enum indirect_fence { IND_NONE, IND_BARRIER, IND_SWITCH };
static inline enum indirect_fence indirect_fence_for(int mode, int barrier, int changed, u64 previous, u64 buffer)
{
    if (mode != 2 && mode != 3 && mode != 4) return IND_NONE;
    if (barrier) return IND_BARRIER;
    if (changed && (mode == 2 || (mode == 4 && previous != buffer))) return IND_SWITCH;
    return IND_NONE;
}

static inline u64 clamp_bytes(const u64 *o, int mode, int drained)
{
    if (direct_behind(o, mode, drained)) return 0;
    u64 stride = o[0] >= 4 ? 32 : 20;
    return ((o[4] * stride + 15) & ~15ull) + sizeof(struct clamp_job);
}

// Whether every job is a draw of one uncounted record (`clamp_draws`).
static int single_draws(const struct clamp_job *j, u64 n)
{
    for (u64 i = 0; i < n; i++)
        if (j[i].records != 1 || j[i].counted || j[i].kind == 2 || j[i].kind == 3) return 0;
    return 1;
}

// Dispatches `n_jobs` clamp_job entries written at `scratch + jobs_off`.
static void dispatch_clamp_batch(id<MTLComputeCommandEncoder> compute, id<MTLBuffer> scratch, u64 jobs_off, u64 n_jobs)
{
    id<MTLComputePipelineState> p = clamp_batch_pipeline();
    if (!p || !scratch || !n_jobs) return;
    const int one = clamp_draws_made && single_draws((const struct clamp_job *)((const uint8_t *)scratch.contents + jobs_off), n_jobs);
    [compute setComputePipelineState:one ? clamp_draws_made : p];
    [compute setBuffer:scratch offset:jobs_off atIndex:0];
    [compute setBuffer:scratch offset:0 atIndex:1];
    [compute setBuffer:scratch offset:0 atIndex:2];
    if (one) [compute dispatchThreads:MTLSizeMake(n_jobs, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    else [compute dispatchThreadgroups:MTLSizeMake(n_jobs, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
}

// Lean draw metadata read by fused mesh stages at buffer 5 (16 bytes).
struct draw_info {
    uint32_t index_type;
    uint32_t _pad;
    uint64_t index_buffer;
};
_Static_assert(sizeof(struct draw_info) == 16, "fused mesh draw_info is 16 bytes");

static float as_float(u64 bits)
{
    uint32_t b = (uint32_t)bits;
    float f;
    memcpy(&f, &b, 4);
    return f;
}

// The stages a fence or barrier waits for or covers in a render pass.
static const MTLRenderStages ALL_RENDER = MTLRenderStageVertex | MTLRenderStageFragment | MTLRenderStageObject | MTLRenderStageMesh;

// Report the first few command buffers that caused GPU errors (not the victims
// of an earlier fault, code 1).
// HAYT_METAL_ERROR_ENCODERS=1 (a diagnostic, off unless set): command buffers keep each encoder's state for a
// failed one's error, encoders are labelled with a letter (C compute, D the structure inputs' decode passes, B blit,
// R render, A structure builds), the stream word that began them and that command's kind, and a failed command
// buffer's line is followed by its encoders that faulted or were affected, with what the bridge noted for them
// (`notes`: a structure encoder's builds, a decode encoder's passes).
static int error_encoders(void)
{
    static int on = -1;
    if (on < 0) { const char *v = getenv("HAYT_METAL_ERROR_ENCODERS"); on = v && v[0] && strcmp(v, "0") != 0; }
    return on;
}
static void report_error(id<MTLCommandBuffer> done, u64 serial, NSDictionary<NSString *, NSString *> *notes)
{
    NSError *e = done.error;
    if (!should_report_error(e)) return;
    say_memory("a GPU error");
    fprintf(stderr, "hayt_metal: command buffer %llu failed: code %ld, %s\n", serial, (long)e.code,
            e.localizedDescription.UTF8String ?: "?");
    if (!error_encoders() || e.code == 1) return;
    NSArray<id<MTLCommandBufferEncoderInfo>> *infos = e.userInfo[MTLCommandBufferEncoderInfoErrorKey];
    u64 states[5] = {0};
    for (id<MTLCommandBufferEncoderInfo> info in infos) {
        MTLCommandEncoderErrorState st = info.errorState;
        if ((u64)st < 5) states[st]++;
        if (st != MTLCommandEncoderErrorStateFaulted && st != MTLCommandEncoderErrorStateAffected) continue;
        NSString *note = notes[info.label];
        fprintf(stderr, "hayt_metal: command buffer %llu: encoder %s %s%s%s\n", serial, info.label.UTF8String ?: "(no label)",
                st == MTLCommandEncoderErrorStateFaulted ? "FAULTED" : "affected", note ? ": " : "", note ? note.UTF8String : "");
    }
    fprintf(stderr, "hayt_metal: command buffer %llu: %lu encoders: %llu unknown, %llu completed, %llu affected, %llu pending, %llu faulted\n",
            serial, (unsigned long)infos.count, states[0], states[1], states[2], states[3], states[4]);
}

// HAYT_METAL_RT: Metal acceleration structures beside the console's (crates/hayt-gpu/src/metal/rt.rs). Unlike
// D3D12 structures, which live at card addresses, a Metal structure is an object, built here from stream commands in
// the order the title's list has them.
//
// A bottom level's geometry, 13 words: vertex buffer, offset, stride, MTLAttributeFormat, index buffer, offset, index
// type (0 none, 1 16-bit, 2 32-bit), triangles, opaque, transform buffer (0: none), offset (48 bytes, row-major), the
// bytes the build reads of the vertex buffer from its offset, and of the index buffer.
//
// A geometry's buffers are title memory, resolved when its list is submitted. Title memory that is no longer mapped by
// then resolves to the layer's 1 MiB scratch buffer (`unmapped`, its handle; 0 where none is told): a build would read
// a whole vertex range out of it, or whatever indices lie in it. Such a geometry, and one whose buffer is shorter than
// what the build reads, is built with no triangle (it keeps its place, and so its index) and counted.
#define RT_GEOMETRY_WORDS 13
// No more than eight bottom levels are built from nothing side by side, four on a Mac with 16 GB or less: an M3 Max
// never got done with an order that built 256 at once, where the world is loaded, and more than eight hang the
// builder (also seen in Florida Driving Sim). Refits are not counted. `rt_side_break`: whether a barrier (or the end
// of a Metal 3 structure encoder) comes before this build, `fresh` counting the fresh builds since the last one.
static int rt_side_limit(u64 memory) { return memory <= (16ull << 30) ? 4 : 8; }
static int rt_side_break(int *fresh, int is_new, int limit)
{
    if (!is_new) return 0;
    const int full = *fresh >= limit;
    *fresh = full ? 1 : *fresh + 1;
    return full;
}
static int rt_side(void)
{
    static int limit;
    if (!limit) limit = rt_side_limit(NSProcessInfo.processInfo.physicalMemory);
    return limit;
}
static _Atomic u64 rt_emptied;
static MTLPrimitiveAccelerationStructureDescriptor *rt_bottom(const u64 *g, u64 n, u64 usage, u64 unmapped)
{
    NSMutableArray *list = [NSMutableArray arrayWithCapacity:n];
    for (u64 i = 0; i < n; i++, g += RT_GEOMETRY_WORDS) {
        MTLAccelerationStructureTriangleGeometryDescriptor *d = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
        u64 triangles = g[7];
        if (triangles) {
            int gone = unmapped && (g[0] == unmapped || (g[6] && g[4] == unmapped));
            __unsafe_unretained id<MTLBuffer> vb = g[0] ? OBJ(g[0]) : nil, ib = (g[6] && g[4]) ? OBJ(g[4]) : nil;
            int vshort = !vb || g[1] + g[11] > vb.length, ishort = g[6] && (!ib || g[5] + g[12] > ib.length);
            // (Usage bit 9: the descriptor is for the device's sizes alone and may name no buffer.)
            if (!(usage & 0x200) && (gone || vshort || ishort)) {
                u64 k = atomic_fetch_add(&rt_emptied, 1);
                if (k < 20 || k % 1000 == 0)
                    fprintf(stderr, "hayt_metal: a structure build's geometry is built with no triangle (%llu so far): %s (%llu triangles; "
                            "vertices: %llu bytes from %llu of %lu; indices: %llu bytes from %llu of %lu)\n", k + 1,
                            gone ? "its title memory is no longer mapped" : vshort ? "its vertex buffer is shorter than the build reads"
                            : "its index buffer is shorter than the build reads", triangles, g[11], g[1], (unsigned long)vb.length,
                            g[12], g[5], (unsigned long)ib.length);
                triangles = 0;
            }
        }
        d.vertexBuffer = g[0] ? OBJ(g[0]) : nil;
        d.vertexBufferOffset = g[1];
        d.vertexStride = g[2];
        d.vertexFormat = (MTLAttributeFormat)g[3];
        if (g[6]) {
            d.indexBuffer = g[4] ? OBJ(g[4]) : nil;
            d.indexBufferOffset = g[5];
            d.indexType = g[6] == 2 ? MTLIndexTypeUInt32 : MTLIndexTypeUInt16;
        }
        d.triangleCount = triangles;
        d.opaque = g[8] != 0;
        if (g[9]) {
            d.transformationMatrixBuffer = OBJ(g[9]);
            d.transformationMatrixBufferOffset = g[10];
            d.transformationMatrixLayout = MTLMatrixLayoutRowMajor;
        }
        [list addObject:d];
    }
    MTLPrimitiveAccelerationStructureDescriptor *p = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
    p.geometryDescriptors = list;
    p.usage = (MTLAccelerationStructureUsage)(usage & 0xff);
    return p;
}
// A top level of indirect instances: 72-byte records that name their bottom level by resource ID, 3x4 transforms
// row-major as D3D12 has them, the count read from a buffer when the build runs.
static MTLIndirectInstanceAccelerationStructureDescriptor *rt_top(u64 instances, u64 instances_at, u64 count, u64 count_at, u64 most, u64 usage)
{
    MTLIndirectInstanceAccelerationStructureDescriptor *d = [MTLIndirectInstanceAccelerationStructureDescriptor descriptor];
    d.instanceDescriptorBuffer = instances ? OBJ(instances) : nil;
    d.instanceDescriptorBufferOffset = instances_at;
    d.instanceDescriptorStride = sizeof(MTLIndirectAccelerationStructureInstanceDescriptor);
    d.maxInstanceCount = most;
    d.instanceCountBuffer = count ? OBJ(count) : nil;
    d.instanceCountBufferOffset = count_at;
    d.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeIndirect;
    d.instanceTransformationMatrixLayout = MTLMatrixLayoutRowMajor;
    d.usage = (MTLAccelerationStructureUsage)usage;
    return d;
}
// The builds of one submission take their scratch from one private buffer, each a range of its own (rounded to 256
// bytes); a submission that needs more than RT_SCRATCH_MOST ends its encoder (a fence) and starts at 0 again.
#define RT_SCRATCH_MOST (64ull << 20)

// HAYT_METAL_RT_VIEW: a map of a top level. One ray a texel straight down (-z) from `top`, over a square
// of `span` to each side of the centre; a hit's colour is its instance's (a hash of the user ID) made brighter with
// its height between `low` and `high`, a miss is dark. `counts` gets the rays that hit and the sum of the hit
// instances' user IDs, for the test that compares them with a ray-triangle loop on the CPU.
struct rt_view_args { float cx, cy, span, top, low, high; uint32_t width, height; };
static const char *const RT_VIEW_SOURCE =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "using namespace raytracing;\n"
    "struct Args { float cx, cy, span, top, low, high; uint width, height; };\n"
    "kernel void rt_view(texture2d<float, access::write> out [[texture(0)]],\n"
    "                    instance_acceleration_structure scene [[buffer(0)]],\n"
    "                    constant Args &a [[buffer(1)]],\n"
    "                    device atomic_uint *counts [[buffer(2)]],\n"
    "                    uint2 at [[thread_position_in_grid]]) {\n"
    "    if (at.x >= a.width || at.y >= a.height) return;\n"
    "    float2 uv = (float2(at) + 0.5f) / float2(a.width, a.height) * 2.0f - 1.0f;\n"
    "    ray r;\n"
    "    r.origin = float3(a.cx + uv.x * a.span, a.cy - uv.y * a.span, a.top);\n"
    "    r.direction = float3(0.0f, 0.0f, -1.0f);\n"
    "    r.min_distance = 0.0f;\n"
    "    r.max_distance = INFINITY;\n"
    "    intersection_params params;\n"
    "    params.assume_geometry_type(geometry_type::triangle);\n"
    "    params.force_opacity(forced_opacity::opaque);\n"
    "    params.accept_any_intersection(false);\n"
    "    intersection_query<instancing, triangle_data> q;\n"
    "    q.reset(r, scene, 0xFFu, params);\n"
    "    q.next();\n"
    "    float4 colour = float4(0.02f, 0.02f, 0.04f, 1.0f);\n"
    "    if (q.get_committed_intersection_type() == intersection_type::triangle) {\n"
    "        uint id = q.get_committed_user_instance_id() & 0xFFFFFFu;\n"
    "        float z = a.top - q.get_committed_distance();\n"
    "        float h = saturate((z - a.low) / max(a.high - a.low, 1e-3f));\n"
    "        uint x = id * 2654435761u + 0x9e3779b9u;\n"
    "        x ^= x >> 15; x *= 2246822519u; x ^= x >> 13;\n"
    "        float3 tint = float3(float(x & 255u), float((x >> 8) & 255u), float((x >> 16) & 255u)) / 255.0f;\n"
    "        colour = float4((0.35f + 0.65f * tint) * (0.25f + 0.75f * h), 1.0f);\n"
    "        atomic_fetch_add_explicit(&counts[0], 1u, memory_order_relaxed);\n"
    "        atomic_fetch_add_explicit(&counts[1], id, memory_order_relaxed);\n"
    "    }\n"
    "    out.write(colour, at);\n"
    "}\n";
// Where a run of the view with no counts buffer counts (its texture, `rt_view_tex`, is drawn by `draw_panels`).
static id<MTLBuffer> rt_view_counts;
static id<MTLComputePipelineState> rt_view_pipeline(void)
{
    static id<MTLComputePipelineState> made;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSError *e = nil;
        id<MTLLibrary> l = [device newLibraryWithSource:[NSString stringWithUTF8String:RT_VIEW_SOURCE] options:nil error:&e];
        if (!l) fprintf(stderr, "hayt_metal: the structure view's library failed: %s\n", e.localizedDescription.UTF8String ?: "?");
        id<MTLFunction> f = [l newFunctionWithName:@"rt_view"];
        made = f ? [device newComputePipelineStateWithFunction:f error:&e] : nil;
        if (!made) fprintf(stderr, "hayt_metal: the structure view's pipeline failed: %s\n", e.localizedDescription.UTF8String ?: "?");
        rt_view_counts = [device newBufferWithLength:16 options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
        if (rt_view_counts) make_resident(rt_view_counts);
    });
    return made;
}
// A view of another size replaces the texture; the old one is kept in `keep` (the submission's, held until it has
// run): work encoded earlier may still name it, and command buffers retain nothing. (The game asks one size; the
// tests ask two, and one's texture was released under another's trace: an Invalid Resource error.)
static id<MTLTexture> rt_view_texture(NSUInteger w, NSUInteger h, NSMutableArray * __strong *keep)
{
    if (rt_view_tex && rt_view_tex.width == w && rt_view_tex.height == h) return rt_view_tex;
    if (rt_view_tex) {
        if (!*keep) *keep = [NSMutableArray new];
        [*keep addObject:rt_view_tex];
        defer_unresident(rt_view_tex);
    }
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:w height:h mipmapped:NO];
    d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    d.storageMode = MTLStorageModePrivate;
    d.hazardTrackingMode = MTLHazardTrackingModeUntracked;
    rt_view_tex = [device newTextureWithDescriptor:d];
    if (rt_view_tex) make_resident(rt_view_tex);
    return rt_view_tex;
}

// rt.rs allocates a private decode buffer per build call and a separate
// position pool. Only consecutive writes to the same private output can
// overlap in time. Keep a bounding interval for ALL writes since the last
// barrier, so a backwards allocation cannot overlap an earlier dispatch.
struct rt_write_run { u64 pass, buffer, lo, hi; };
static inline int rt_independent(struct rt_write_run *run, u64 pass, u64 buffer,
                                 u64 start, u64 end, int aliases)
{
    if (aliases || end <= start) {
        run->buffer = 0;
        return 0;
    }
    if (run->buffer == buffer && run->pass == pass && (start >= run->hi || end <= run->lo)) {
        if (start < run->lo) run->lo = start;
        if (end > run->hi) run->hi = end;
        return 1;
    }
    *run = (struct rt_write_run){pass, buffer, start, end};
    return 0;
}

static int rt_overlap_on(void)
{
    static int enabled;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        const char *v = getenv("HAYT_METAL_RT_OVERLAP");
        enabled = !v || strcmp(v, "0") != 0;
    });
    return enabled;
}

// HAYT_METAL_RT_DECODE: the console's two input formats no Metal build takes, decoded by a compute pass ahead of the
// build (K_RT_DECODE). The kernels are the HLSL passes DECODE and POSITIONS of a D3D12 builder in Metal shading
// language, thread for thread and store for store. Added here: a read past the source's `limit` words gives
// 0 (the source is title memory, and a block number or a count out of a damaged buffer must not read past its wrap),
// and an index of `most` or more makes its triangle 0 0 0 (the build must not read past the vertices; 0: none is).
//  - rt_indices: index format 53 as 16-bit indices, a pair of triangles a thread, 12 bytes a pair. At `bias` bytes:
//    a 12-byte header (dword 0 bits 16:0 the block records, dword 1 the triangle dwords), the 16-byte block records,
//    a dword a triangle (corners in bits 6:0, 13:7, 20:14, block in 31:21), then the 16-bit indices; a block's base
//    in indices is its record's dword 0 bit 14 << 16 | dword 1 bits 15:0. `arg`: corners 0 and 2 change places.
//  - rt_positions: vertex format 16 as packed float3, a vertex a thread. At `bias` bytes the 32-byte header (offset,
//    a mode dword, scale), then the vertices `arg` bytes apart: two dwords d0, d1; a = d0 >> 8, b = (d1 & 0xFFFF) << 8
//    | (d0 & 0xFF), c = d1 >> 16; p = (a, b, c) * scale + offset; the mode orders them: 0 (p2, p1, p0), 1 (p1, p2,
//    p0), any other (p0, p1, p2). The multiply and the add stay two operations, as the CPU reference has them.
struct rt_decode_args { uint32_t count, arg, bias, limit, most; };
static const char *const RT_DECODE_SOURCE =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "#pragma METAL fp contract(off)\n"
    "struct Args { uint count, arg, bias, limit, most; };\n"
    "static inline uint word(const device uint *src, constant Args &a, uint byte) {\n"
    "    uint i = (a.bias + byte) >> 2;\n"
    "    return i < a.limit ? src[i] : 0u;\n"
    "}\n"
    "static inline uint u16at(const device uint *src, constant Args &a, uint o) {\n"
    "    uint abs_b = a.bias + o;\n"
    "    uint i = abs_b >> 2;\n"
    "    uint w = i < a.limit ? src[i] : 0u;\n"
    "    return (w >> ((abs_b & 2u) * 8u)) & 0xFFFFu;\n"
    "}\n"
    "static uint3 corners(const device uint *src, constant Args &a, uint t, uint first, uint words, device atomic_uint *diag) {\n"
    "    if (t >= a.count || t >= words) return uint3(0u);\n"
    "    uint tri = word(src, a, first + 4u * t);\n"
    "    uint rec = 12u + 16u * (tri >> 21);\n"
    "    uint base = (((word(src, a, rec) >> 14) & 1u) << 16) | (word(src, a, rec + 4u) & 0xFFFFu);\n"
    "    uint at = first + 4u * words;\n"
    "    uint c0 = tri & 0x7Fu, c1 = (tri >> 7) & 0x7Fu, c2 = (tri >> 14) & 0x7Fu;\n"
    "    if (a.arg != 0u) { uint c = c0; c0 = c2; c2 = c; }\n"
    "    uint3 i = uint3(u16at(src, a, at + 2u * (base + c0)), u16at(src, a, at + 2u * (base + c1)), u16at(src, a, at + 2u * (base + c2)));\n"
    "    if (a.most != 0u && any(i >= uint3(a.most))) {\n"
    "        atomic_fetch_add_explicit(&diag[3], 1u, memory_order_relaxed);\n"
    "        return uint3(0u);\n"
    "    }\n"
    "    return i;\n"
    "}\n"
    "kernel void rt_indices(const device uint *src [[buffer(0)]], device uint *out [[buffer(1)]],\n"
    "                       constant Args &a [[buffer(2)]], device atomic_uint *diag [[buffer(3)]],\n"
    "                       uint p [[thread_position_in_grid]]) {\n"
    "    if (2u * p >= a.count) return;\n"
    "    uint blocks = word(src, a, 0u) & 0x1FFFFu;\n"
    "    uint words = word(src, a, 4u);\n"
    "    uint first = 12u + 16u * blocks;\n"
    "    uint3 x = corners(src, a, 2u * p, first, words, diag);\n"
    "    uint3 y = corners(src, a, 2u * p + 1u, first, words, diag);\n"
    "    out[3u * p] = x.x | (x.y << 16);\n"
    "    out[3u * p + 1u] = x.z | (y.x << 16);\n"
    "    out[3u * p + 2u] = y.y | (y.z << 16);\n"
    "}\n"
    "kernel void rt_positions(const device uint *src [[buffer(0)]], device uint *out [[buffer(1)]],\n"
    "                         constant Args &a [[buffer(2)]], device atomic_uint *diag [[buffer(3)]],\n"
    "                         uint v [[thread_position_in_grid]]) {\n"
    "    if (v >= a.count) return;\n"
    "    float3 offset = float3(as_type<float>(word(src, a, 0u)), as_type<float>(word(src, a, 4u)), as_type<float>(word(src, a, 8u)));\n"
    "    uint mode = word(src, a, 12u);\n"
    "    float3 scale = float3(as_type<float>(word(src, a, 16u)), as_type<float>(word(src, a, 20u)), as_type<float>(word(src, a, 24u)));\n"
    "    uint d0 = word(src, a, 32u + a.arg * v), d1 = word(src, a, 36u + a.arg * v);\n"
    "    float3 q = float3(float(d0 >> 8), float(((d1 & 0xFFFFu) << 8) | (d0 & 0xFFu)), float(d1 >> 16));\n"
    "    float3 m = q * scale;\n"
    "    float3 p = m + offset;\n"
    "    float3 o = mode == 0u ? p.zyx : (mode == 1u ? p.yzx : p);\n"
    "    if (!all(isfinite(o)) || any(abs(o) > 100000.0f)) {\n"
    "        atomic_fetch_add_explicit(&diag[2], 1u, memory_order_relaxed);\n"
    "        out[3u * v] = 0x7FC00000u;\n"
    "        out[3u * v + 1u] = 0x7FC00000u;\n"
    "        out[3u * v + 2u] = 0x7FC00000u;\n"
    "    } else {\n"
    "        out[3u * v] = as_type<uint>(o.x);\n"
    "        out[3u * v + 1u] = as_type<uint>(o.y);\n"
    "        out[3u * v + 2u] = as_type<uint>(o.z);\n"
    "    }\n"
    "}\n"
    "static uint3 plain16_tri(const device uint *src, constant Args &a, uint t, device atomic_uint *diag) {\n"
    "    if (t >= a.count) return uint3(0u);\n"
    "    uint o = 6u * t;\n"
    "    uint3 i = uint3(u16at(src, a, o), u16at(src, a, o + 2u), u16at(src, a, o + 4u));\n"
    "    if (a.most != 0u && any(i >= uint3(a.most))) {\n"
    "        atomic_fetch_add_explicit(&diag[0], 1u, memory_order_relaxed);\n"
    "        return uint3(0u);\n"
    "    }\n"
    "    return i;\n"
    "}\n"
    "kernel void rt_plain_indices16(const device uint *src [[buffer(0)]], device uint *out [[buffer(1)]],\n"
    "                               constant Args &a [[buffer(2)]], device atomic_uint *diag [[buffer(3)]],\n"
    "                               uint p [[thread_position_in_grid]]) {\n"
    "    if (2u * p >= a.count) return;\n"
    "    uint3 x = plain16_tri(src, a, 2u * p, diag);\n"
    "    uint3 y = plain16_tri(src, a, 2u * p + 1u, diag);\n"
    "    out[3u * p] = x.x | (x.y << 16);\n"
    "    out[3u * p + 1u] = x.z | (y.x << 16);\n"
    "    out[3u * p + 2u] = y.y | (y.z << 16);\n"
    "}\n"
    "kernel void rt_plain_indices32(const device uint *src [[buffer(0)]], device uint *out [[buffer(1)]],\n"
    "                               constant Args &a [[buffer(2)]], device atomic_uint *diag [[buffer(3)]],\n"
    "                               uint t [[thread_position_in_grid]]) {\n"
    "    if (t >= a.count) return;\n"
    "    uint o = 12u * t;\n"
    "    uint3 i = uint3(word(src, a, o), word(src, a, o + 4u), word(src, a, o + 8u));\n"
    "    if (a.most != 0u && any(i >= uint3(a.most))) {\n"
    "        atomic_fetch_add_explicit(&diag[1], 1u, memory_order_relaxed);\n"
    "        i = uint3(0u);\n"
    "    }\n"
    "    out[3u * t] = i.x;\n"
    "    out[3u * t + 1u] = i.y;\n"
    "    out[3u * t + 2u] = i.z;\n"
    "}\n"
    "kernel void rt_float3_positions(const device uint *src [[buffer(0)]], device uint *out [[buffer(1)]],\n"
    "                                constant Args &a [[buffer(2)]], device atomic_uint *diag [[buffer(3)]],\n"
    "                                uint v [[thread_position_in_grid]]) {\n"
    "    if (v >= a.count) return;\n"
    "    uint base = a.arg * v;\n"
    "    uint ux = word(src, a, base);\n"
    "    uint uy = word(src, a, base + 4u);\n"
    "    uint uz = word(src, a, base + 8u);\n"
    "    float3 p = float3(as_type<float>(ux), as_type<float>(uy), as_type<float>(uz));\n"
    "    if (!all(isfinite(p)) || any(abs(p) > 100000.0f)) {\n"
    "        atomic_fetch_add_explicit(&diag[4], 1u, memory_order_relaxed);\n"
    "        out[3u * v] = 0x7FC00000u;\n"
    "        out[3u * v + 1u] = 0x7FC00000u;\n"
    "        out[3u * v + 2u] = 0x7FC00000u;\n"
    "    } else {\n"
    "        out[3u * v] = ux;\n"
    "        out[3u * v + 1u] = uy;\n"
    "        out[3u * v + 2u] = uz;\n"
    "    }\n"
    "}\n";
#define HAYT_HAVE_RT_DIAG 1
static id<MTLBuffer> rt_diag_buffer(void)
{
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        rt_diag_buf = [device newBufferWithLength:64 options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
        if (rt_diag_buf) {
            memset(rt_diag_buf.contents, 0, 64);
            make_resident(rt_diag_buf);
        }
    });
    return rt_diag_buf;
}
static id<MTLComputePipelineState> rt_decode_pipeline(u64 pass)
{
    static id<MTLComputePipelineState> made[5];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSError *e = nil;
        MTLCompileOptions *opts = [MTLCompileOptions new];
        opts.mathMode = MTLMathModeSafe;
        id<MTLLibrary> l = [device newLibraryWithSource:[NSString stringWithUTF8String:RT_DECODE_SOURCE] options:opts error:&e];
        if (!l) fprintf(stderr, "hayt_metal: the structure inputs' decode library failed: %s\n", e.localizedDescription.UTF8String ?: "?");
        static const char *const names[5] = { "rt_indices", "rt_positions", "rt_plain_indices16", "rt_plain_indices32", "rt_float3_positions" };
        for (int i = 0; i < 5; i++) {
            id<MTLFunction> f = [l newFunctionWithName:[NSString stringWithUTF8String:names[i]]];
            made[i] = f ? [device newComputePipelineStateWithFunction:f error:&e] : nil;
            if (!made[i]) fprintf(stderr, "hayt_metal: the decode pipeline %s failed: %s\n", names[i], e.localizedDescription.UTF8String ?: "?");
        }
    });
    return pass < 5 ? made[pass] : nil;
}

// HAYT_METAL_RT_POSITIONS_MB: a bottom level's copy of its triangles' positions for the replacements that read the
// hit triangle's vertices (K_RT_POSITIONS; crates/hayt-gpu/src/metal/rt.rs, the positions' pool). The kernel is
// the HLSL pass TRIANGLES of a D3D12 builder in Metal shading language: a thread a triangle (the HLSL pass's
// threads step over them), 36 bytes each at `area` + 36 (`first` + t) of the copy: its three vertices' float3 in the
// order of its indices, after the geometry's 3x4 transform. A vertex is decoded as the build reads its format (here
// by MTLAttributeFormat, the number the build is given): UNORM n / (2^b - 1), SNORM max(n / (2^(b-1) - 1), -1), a
// two-component format's z 0. An index past the vertices reads the last vertex. Added here: the copy's header is
// written on the CPU by the caller, and a read past a source's `limit` words gives 0 (as rt_decode).
struct rt_positions_args { uint32_t triangles, first, area, format, stride, vertices, vbias, vlimit, index_size, ibias, ilimit, transform; };
static const char *const RT_POSITIONS_SOURCE =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "#pragma METAL fp contract(off)\n"
    "struct Args { uint triangles, first, area, format, stride, vertices, vbias, vlimit, index_size, ibias, ilimit, transform; };\n"
    "static inline uint vword(const device uint *vb, constant Args &a, uint byte) {\n"
    "    uint i = (a.vbias + byte) >> 2;\n"
    "    return i < a.vlimit ? vb[i] : 0u;\n"
    "}\n"
    "static inline uint half_at(const device uint *vb, constant Args &a, uint b) { return (vword(vb, a, b & ~3u) >> ((b & 2u) * 8u)) & 0xFFFFu; }\n"
    "static inline uint byte_at(const device uint *vb, constant Args &a, uint b) { return (vword(vb, a, b & ~3u) >> ((b & 3u) * 8u)) & 0xFFu; }\n"
    "static inline float hf(uint h) { return float(as_type<half>(ushort(h))); }\n"
    "static inline float unorm16(uint h) { return float(h) / 65535.0f; }\n"
    "static inline float snorm16(uint h) { return max(float(int(h << 16) >> 16) / 32767.0f, -1.0f); }\n"
    "static inline float unorm8(uint b) { return float(b) / 255.0f; }\n"
    "static inline float snorm8(uint b) { return max(float(int(b << 24) >> 24) / 127.0f, -1.0f); }\n"
    "static float3 vertex_at(const device uint *vb, constant Args &a, uint v) {\n"
    "    uint b = a.stride * min(v, a.vertices - 1u);\n"
    "    switch (a.format) {\n"
    "    case 30u: return float3(as_type<float>(vword(vb, a, b)), as_type<float>(vword(vb, a, b + 4u)), as_type<float>(vword(vb, a, b + 8u)));\n"
    "    case 27u: return float3(hf(half_at(vb, a, b)), hf(half_at(vb, a, b + 2u)), hf(half_at(vb, a, b + 4u)));\n"
    "    case 25u: return float3(hf(half_at(vb, a, b)), hf(half_at(vb, a, b + 2u)), 0.0f);\n"
    "    case 24u: return float3(snorm16(half_at(vb, a, b)), snorm16(half_at(vb, a, b + 2u)), snorm16(half_at(vb, a, b + 4u)));\n"
    "    case 22u: return float3(snorm16(half_at(vb, a, b)), snorm16(half_at(vb, a, b + 2u)), 0.0f);\n"
    "    case 21u: return float3(unorm16(half_at(vb, a, b)), unorm16(half_at(vb, a, b + 2u)), unorm16(half_at(vb, a, b + 4u)));\n"
    "    case 19u: return float3(unorm16(half_at(vb, a, b)), unorm16(half_at(vb, a, b + 2u)), 0.0f);\n"
    "    case 41u: { uint w = vword(vb, a, b); return float3(float(w & 0x3FFu), float((w >> 10) & 0x3FFu), float((w >> 20) & 0x3FFu)) / 1023.0f; }\n"
    "    case 9u: return float3(unorm8(byte_at(vb, a, b)), unorm8(byte_at(vb, a, b + 1u)), unorm8(byte_at(vb, a, b + 2u)));\n"
    "    case 12u: return float3(snorm8(byte_at(vb, a, b)), snorm8(byte_at(vb, a, b + 1u)), snorm8(byte_at(vb, a, b + 2u)));\n"
    "    case 7u: return float3(unorm8(byte_at(vb, a, b)), unorm8(byte_at(vb, a, b + 1u)), 0.0f);\n"
    "    case 10u: return float3(snorm8(byte_at(vb, a, b)), snorm8(byte_at(vb, a, b + 1u)), 0.0f);\n"
    "    }\n"
    "    return float3(0.0f);\n"
    "}\n"
    "static uint index_of(const device uint *ib, constant Args &a, uint k) {\n"
    "    if (a.index_size == 0u) return k;\n"
    "    uint b = a.ibias + a.index_size * k, i = b >> 2;\n"
    "    uint w = i < a.ilimit ? ib[i] : 0u;\n"
    "    return a.index_size == 2u ? (w >> ((b & 2u) * 8u)) & 0xFFFFu : w;\n"
    "}\n"
    "kernel void rt_positions(const device uint *vb [[buffer(0)]], const device uint *ib [[buffer(1)]], const device float *tf [[buffer(2)]],\n"
    "                         device uint *out [[buffer(3)]], constant Args &a [[buffer(4)]], device atomic_uint *diag [[buffer(5)]],\n"
    "                         uint t [[thread_position_in_grid]]) {\n"
    "    if (t >= a.triangles) return;\n"
    "    uint at = (a.area + 36u * (a.first + t)) >> 2;\n"
    "    for (uint c = 0u; c < 3u; c++) {\n"
    "        float3 p = vertex_at(vb, a, index_of(ib, a, 3u * t + c));\n"
    "        if (a.transform != 0u) {\n"
    "            float3 q;\n"
    "            q.x = dot(float3(tf[0], tf[1], tf[2]), p) + tf[3];\n"
    "            q.y = dot(float3(tf[4], tf[5], tf[6]), p) + tf[7];\n"
    "            q.z = dot(float3(tf[8], tf[9], tf[10]), p) + tf[11];\n"
    "            p = q;\n"
    "        }\n"
    "        if (any(isinf(p)) || any(abs(p) > 100000.0f)) {\n"
    "            atomic_fetch_add_explicit(&diag[5], 1u, memory_order_relaxed);\n"
    "        }\n"
    "        out[at + 3u * c] = as_type<uint>(p.x);\n"
    "        out[at + 3u * c + 1u] = as_type<uint>(p.y);\n"
    "        out[at + 3u * c + 2u] = as_type<uint>(p.z);\n"
    "    }\n"
    "}\n";
static id<MTLComputePipelineState> rt_positions_pipeline(void)
{
    static id<MTLComputePipelineState> made;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSError *e = nil;
        MTLCompileOptions *opts = [MTLCompileOptions new];
        opts.mathMode = MTLMathModeSafe;
        id<MTLLibrary> l = [device newLibraryWithSource:[NSString stringWithUTF8String:RT_POSITIONS_SOURCE] options:opts error:&e];
        id<MTLFunction> f = [l newFunctionWithName:@"rt_positions"];
        made = f ? [device newComputePipelineStateWithFunction:f error:&e] : nil;
        if (!made) fprintf(stderr, "hayt_metal: the triangles' positions pipeline failed: %s\n", e.localizedDescription.UTF8String ?: "?");
    });
    return made;
}

// 7: encodes one stream into one command buffer and commits it. `serial`
// gets the number the completion word reaches when the GPU has finished it.
// `bad` names the word where decoding stopped, when it did.
struct submit_args { u64 stream, words, ok, serial, bad, waited; };        // waited: how long it stood in line, in ns
struct wait_args { u64 serial, timeout_ms, done; };
static id<MTLCounterSet> gt_set;
// HAYT_METAL_GPU_TIMES=1: GPU timestamps at the start and end of every
// compute and render encoder, summed per kind and printed every 5 s with the
// five longest encoders (their dispatch or draw count, the first dispatch's
// groups and threads, a pass's size). For finding what the GPU time is spent
// on; off by default (a counter sample buffer is made for every submission).
#define GT_MAX 1024
struct gt_rec { uint32_t kind, calls, w, h, gx, gy, gz, tx, ty, tz; u64 pipe; uint32_t pipes; u64 last_pipe;
                // What was encoded untimed since the encoder ahead: buffer copies, fills, texture copies (uploads, downloads), and the buffers' bytes.
                uint32_t pre_copies, pre_fills, pre_tex; u64 pre_bytes; uint32_t survey; /* tile-kinds.h */ };
#include "tile-kinds.h"
static int gt_env_level(void)
{
    static int lvl = -1;
    if (lvl < 0) {
        const char *e = getenv("HAYT_METAL_GPU_TIMES");
        lvl = (e && e[0]) ? atoi(e) : 0;
        if (lvl < 0) lvl = 0;
    }
    return lvl;
}
static int gt_enabled(void)
{
    static int on = -1;
    if (on < 0) {
        on = 0;
        if (gt_env_level() > 0 && [device supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) {
            for (id<MTLCounterSet> cs in device.counterSets)
                if ([cs.name isEqualToString:MTLCommonCounterSetTimestamp]) { gt_set = cs; on = 1; }
        }
        fprintf(stderr, "hayt_metal: GPU timestamps per encoder %s\n", on ? "on" : "off (HAYT_METAL_GPU_TIMES unset or not supported)");
    }
    return on;
}
static os_unfair_lock gt_lock = OS_UNFAIR_LOCK_INIT;
static struct {
    int clock_set; u64 cpu0, gpu0; double ns_per_tick;
    double ms[2]; u64 enc[2], calls[2], submits, last_ns;
    double top_ms[5]; struct gt_rec top[5];
    // Render passes summed per size (the top five hide how many small ones add up).
    struct { uint32_t w, h; u64 passes, draws; double ms; } sz[12];
    // Compute encoders summed by their first pipeline: encoders, dispatches, those with more than one pipeline, ms.
    struct { u64 pipe, enc, calls, mixed; double ms; uint32_t gx, gy, gz, tx, ty, tz; } pp[2048];
} gt;
static void gt_account_timestamps(const uint64_t *t, const struct gt_rec *rec, int n, int raw_ticks)
{
    if (!t || n <= 0) return;
    MTLTimestamp cpu = 0, gpu = 0;
    if (!raw_ticks) [device sampleTimestamps:&cpu gpuTimestamp:&gpu];
    os_unfair_lock_lock(&gt_lock);
    double ns_per_tick = 0;
    if (raw_ticks) {
        static double gt_mtl4_ns_per_tick = 0;
        if (gt_mtl4_ns_per_tick <= 0) {
            if (@available(macOS 26.0, *)) {
                if ([device respondsToSelector:@selector(queryTimestampFrequency)]) {
                    uint64_t freq = [device queryTimestampFrequency];
                    if (freq > 0) gt_mtl4_ns_per_tick = 1e9 / (double)freq;
                }
            }
        }
        ns_per_tick = gt_mtl4_ns_per_tick > 0 ? gt_mtl4_ns_per_tick : gt.ns_per_tick;
    } else {
        if (!gt.clock_set) { gt.clock_set = 1; gt.cpu0 = cpu; gt.gpu0 = gpu; }
        else if (cpu > gt.cpu0 + 200000000ull && gpu > gt.gpu0) {
            gt.ns_per_tick = (double)(cpu - gt.cpu0) / (double)(gpu - gt.gpu0);
        }
        ns_per_tick = gt.ns_per_tick;
    }
    if (ns_per_tick > 0) {
        for (int j = 0; j < n; j++) {
            const uint64_t a = t[2 * j], b = t[2 * j + 1];
            if (rec[j].survey && a && a != ~0ull && b != ~0ull && b > a)
                tile_survey_account(rec[j].survey, rec[j].w, rec[j].h, (double)(b - a) * ns_per_tick / 1e6);
        }
        // HAYT_METAL_GPU_TIMES=4: every encoder of a submission with its start and length on the GPU's clock, in
        // the order encoded, and what was encoded untimed ahead of it, for four submissions of 60 encoders or more
        // (the 300th, 600th, 900th and 1,200th). For seeing whose time an interval is: the encoders run one after
        // another, each starting where the one ahead ended.
        { static int line_on = -1; static unsigned seen;
          if (line_on < 0) { const char *e = getenv("HAYT_METAL_GPU_TIMES"); line_on = e && atoi(e) == 4; }
          if (line_on && n >= 60) {
              unsigned k = ++seen;
              if (k == 300 || k == 600 || k == 900 || k == 1200) {
                  uint64_t base = ~0ull;
                  double sum = 0, hi = 0;
                  for (int j = 0; j < n; j++) { uint64_t a = t[2 * j], b = t[2 * j + 1]; if (!a || a == ~0ull || b == ~0ull || b < a) continue;
                      sum += (double)(b - a); if (a < base) base = a; if ((double)b > hi) hi = (double)b; }
                  fprintf(stderr, "hayt_metal: timeline %u: %d encoders in the submission, their times add up to %.2f ms, first start to last end %.2f ms\n",
                          k, n, sum * ns_per_tick / 1e6, (hi - (double)base) * ns_per_tick / 1e6);
                  for (int j = 0; j < n; j++) {
                      uint64_t a = t[2 * j], b = t[2 * j + 1];
                      if (rec[j].pre_copies || rec[j].pre_fills || rec[j].pre_tex)
                          fprintf(stderr, "hayt_metal:     untimed ahead of %d: %u buffer copies, %u fills (%.2f MiB together), %u texture copies\n",
                                  j, rec[j].pre_copies, rec[j].pre_fills, (double)rec[j].pre_bytes / 1048576.0, rec[j].pre_tex);
                      if (!a || a == ~0ull || b == ~0ull) { fprintf(stderr, "hayt_metal:   %d: no sample\n", j); continue; }
                      double at = ((double)a - (double)base) * ns_per_tick / 1e3, len = ((double)b - (double)a) * ns_per_tick / 1e3;
                      if (rec[j].kind == 0) fprintf(stderr, "hayt_metal:   %d: compute start %.0f us, %.0f us long, %u dispatches, first %ux%ux%u of %ux%ux%u, pipeline %#llx\n",
                                                    j, at, len, rec[j].calls, rec[j].gx, rec[j].gy, rec[j].gz, rec[j].tx, rec[j].ty, rec[j].tz, rec[j].pipe);
                      else fprintf(stderr, "hayt_metal:   %d: render %ux%u start %.0f us, %.0f us long, %u draws\n", j, rec[j].w, rec[j].h, at, len, rec[j].calls);
                  }
              }
          } }
        for (int i = 0; i < n; i++) {
            uint64_t a = t[2 * i], b = t[2 * i + 1];
            if (a == ~0ull || b == ~0ull || b < a) continue;
            double ms = (double)(b - a) * ns_per_tick / 1e6;
            int k = rec[i].kind;
            gt.ms[k] += ms; gt.enc[k]++; gt.calls[k] += rec[i].calls;
            if (k == 1) {
                int b = -1;
                for (int j = 0; j < 12; j++) if (gt.sz[j].passes && gt.sz[j].w == rec[i].w && gt.sz[j].h == rec[i].h) { b = j; break; }
                if (b < 0) for (int j = 0; j < 12; j++) if (!gt.sz[j].passes) { b = j; gt.sz[j].w = rec[i].w; gt.sz[j].h = rec[i].h; break; }
                if (b >= 0) { gt.sz[b].passes++; gt.sz[b].draws += rec[i].calls; gt.sz[b].ms += ms; }
            }
            if (k == 0 && rec[i].pipe) {
                int b = -1;
                for (unsigned j = 0, at = (unsigned)((rec[i].pipe >> 4) * 0x9E3779B1u) & 2047; j < 2048; j++, at = (at + 1) & 2047) {
                    // A mixed encoder's first pipeline does not own its whole time.
                    // Keep separate rows so an unsplit run still has usable samples.
                    if (!gt.pp[at].pipe || (gt.pp[at].pipe == rec[i].pipe &&
                        (gt.pp[at].mixed != 0) == (rec[i].pipes > 1))) { b = (int)at; break; }
                }
                if (b >= 0) {
                    if (!gt.pp[b].pipe) { gt.pp[b].pipe = rec[i].pipe; gt.pp[b].gx = rec[i].gx; gt.pp[b].gy = rec[i].gy; gt.pp[b].gz = rec[i].gz;
                                          gt.pp[b].tx = rec[i].tx; gt.pp[b].ty = rec[i].ty; gt.pp[b].tz = rec[i].tz; }
                    gt.pp[b].enc++; gt.pp[b].calls += rec[i].calls; gt.pp[b].ms += ms; if (rec[i].pipes > 1) gt.pp[b].mixed++;
                }
            }
            int worst = 0;
            for (int j = 1; j < 5; j++) if (gt.top_ms[j] < gt.top_ms[worst]) worst = j;
            if (ms > gt.top_ms[worst]) { gt.top_ms[worst] = ms; gt.top[worst] = rec[i]; }
        }
    }
    gt.submits++;
    u64 now = now_ns();
    if (now - gt.last_ns > 5000000000ull) {
        if (gt.last_ns) {
            fprintf(stderr, "hayt_metal: gpu times (5 s, %llu submits): compute %.0f ms in %llu encoders (%llu dispatches), render %.0f ms in %llu passes (%llu draws)\n",
                    gt.submits, gt.ms[0], gt.enc[0], gt.calls[0], gt.ms[1], gt.enc[1], gt.calls[1]);
            for (int j = 0; j < 5; j++) {
                const struct gt_rec *r = &gt.top[j];
                if (gt.top_ms[j] <= 0) continue;
                if (r->kind == 0) fprintf(stderr, "hayt_metal:   %6.2f ms compute, %u dispatches, first %ux%ux%u groups of %ux%ux%u, first pipeline %#llx\n", gt.top_ms[j], r->calls, r->gx, r->gy, r->gz, r->tx, r->ty, r->tz, r->pipe);
                else fprintf(stderr, "hayt_metal:   %6.2f ms render %ux%u, %u draws\n", gt.top_ms[j], r->w, r->h, r->calls);
            }
        }
        if (gt.last_ns) {
            char line[400]; int n = snprintf(line, sizeof line, "hayt_metal: render passes by size (5 s):");
            for (int j = 0; j < 12; j++) if (gt.sz[j].passes && n < (int)sizeof line - 70)
                n += snprintf(line + n, sizeof line - n, " %ux%u %llu passes %llu draws %.0f ms;", gt.sz[j].w, gt.sz[j].h, gt.sz[j].passes, gt.sz[j].draws, gt.sz[j].ms);
            fprintf(stderr, "%s\n", line);
        }
        if (gt.last_ns) {
            // The forty first pipelines whose encoders took most, for telling which programs the compute time is
            // (HAYT_METAL_GPU_TIMES_ROWS=<n>: that many, and tenths of a millisecond, for a program far down).
            static int gt_rows = 0;
            if (!gt_rows) { const char *v = getenv("HAYT_METAL_GPU_TIMES_ROWS"); gt_rows = v && atoi(v) > 0 ? atoi(v) : 40; }
            for (int shown = 0; shown < gt_rows; shown++) {
                int best = -1;
                for (int j = 0; j < 2048; j++) if (gt.pp[j].pipe && (best < 0 || gt.pp[j].ms > gt.pp[best].ms)) best = j;
                if (best < 0 || gt.pp[best].ms <= 0) break;
                fprintf(stderr, "hayt_metal:   by pipeline %#llx: %.*f ms in %llu encoders (%llu with other pipelines too), %llu dispatches, first %ux%ux%u groups of %ux%ux%u\n",
                        gt.pp[best].pipe, gt_rows == 40 ? 0 : 1, gt.pp[best].ms, gt.pp[best].enc, gt.pp[best].mixed, gt.pp[best].calls,
                        gt.pp[best].gx, gt.pp[best].gy, gt.pp[best].gz, gt.pp[best].tx, gt.pp[best].ty, gt.pp[best].tz);
                gt.pp[best].ms = 0;
            }
        }
        memset(gt.pp, 0, sizeof gt.pp);
        memset(gt.sz, 0, sizeof gt.sz);
        memset(gt.ms, 0, sizeof gt.ms); memset(gt.enc, 0, sizeof gt.enc); memset(gt.calls, 0, sizeof gt.calls);
        memset(gt.top_ms, 0, sizeof gt.top_ms); gt.submits = 0; gt.last_ns = now;
    }
    os_unfair_lock_unlock(&gt_lock);
}
static void gt_account(id<MTLCounterSampleBuffer> sb, const struct gt_rec *rec, int n)
{
    NSData *data = [sb resolveCounterRange:NSMakeRange(0, 2 * (NSUInteger)n)];
    if (!data || data.length < 16 * (NSUInteger)n) return;
    gt_account_timestamps((const uint64_t *)data.bytes, rec, n, 0);
}

static int bindings_enabled(void)
{
    static dispatch_once_t once;
    static int enabled;
    dispatch_once(&once, ^{
        const char *setting = getenv("HAYT_BIND_REUSE");
        enabled = setting && !strcmp(setting, "1");
    });
    return enabled;
}

struct bound_args {
    const uint8_t *bytes;
    u64 length;
};

static inline bool same_args(struct bound_args bound, const void *bytes, u64 length, u64 limit)
{
    return length && length <= limit && bound.length == length && !memcmp(bound.bytes, bytes, length);
}

static inline void bind_compute_args(id<MTLComputeCommandEncoder> encoder, const void *bytes, u64 length,
                                     id<MTLBuffer> tlab, uint8_t *base, u64 capacity, u64 *used,
                                     int *bound, struct bound_args *cache)
{
    if (cache && *bound && same_args(*cache, bytes, length, 1024)) return;
    if (base && length && *used + length <= capacity) {
        u64 offset = *used;
        memcpy(base + offset, bytes, length);
        if (cache) *cache = (struct bound_args){base + offset, length};
        *used += (length + 15) & ~15ull;
        if (*bound) [encoder setBufferOffset:offset atIndex:2];
        else [encoder setBuffer:tlab offset:offset atIndex:2];
        *bound = 1;
    } else {
        [encoder setBytes:bytes length:length atIndex:2];
        *bound = 0;
    }
}

