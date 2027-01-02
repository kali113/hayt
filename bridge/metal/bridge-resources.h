// Part of Hayt's ARM64 Metal bridge (bridge-resources.h); included in order by bridge.m.
#pragma once
#include "env-switch.h"
#include "tex-census.h"
#include "heap-pools.h"

// 21: the title's alias pool as a placement heap (HAYT_METAL_ALIAS_SHARE=1, hayt-gpu metal/poolheap.rs). By `op`:
// 0: the size and alignment a private texture of the description takes in a heap (`size`, `align` out; size 0: not
//    one a heap can hold);
// 1: a private placement heap of `size` bytes, made resident (`handle` out), given back when its handle and the
//    handles of every texture in it are released;
// 2: a texture of the description placed in `heap` at `offset` (`handle`, `resource_id` out). Metal has two textures
//    whose ranges overlap share that memory ("implicitly aliased"): what one holds is undefined once the other is
//    written. The caller keeps the offset on `align` and the range inside the heap.
static int format_supports_shader_atomic(MTLPixelFormat fmt)
{
    switch (fmt) {
    case MTLPixelFormatR32Uint:
    case MTLPixelFormatR32Sint:
        return 1;
    case MTLPixelFormatRG32Uint:
    case MTLPixelFormatRG32Sint:
        return hayt_family(device) >= 1009;
    default:
        return 0;
    }
}

static MTLTextureUsage sanitize_texture_usage(MTLTextureUsage u, MTLPixelFormat fmt, NSUInteger samples)
{
    const MTLTextureUsage kAtomic = (MTLTextureUsage)0x20;
    if (u & kAtomic) {
        int ok_atomic = 0;
        if (@available(macOS 14.0, *)) {
            ok_atomic = samples == 1 && format_supports_shader_atomic(fmt);
        }
        if (!ok_atomic) u &= ~kAtomic;
    }
    return u;
}

#include "plain-textures.h"

static NTSTATUS placed(void *p)
{
    struct placed_args *a = p;
    @autoreleasepool {
        if (!device) return 0;
        if (a->op >= 3) { direct_textures(a); return 0; }
        if (a->op == 1) {
            MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
            hd.type = MTLHeapTypePlacement;
            hd.storageMode = MTLStorageModePrivate;
            hd.cpuCacheMode = MTLCPUCacheModeDefaultCache;
            hd.hazardTrackingMode = MTLHazardTrackingModeUntracked;
            hd.size = a->size;
            id<MTLHeap> h = [device newHeapWithDescriptor:hd];
            if (!h) return 0;
            h.label = @"alias pool";
            atomic_fetch_add(&placed_heaps, 1);
            atomic_fetch_add(&placed_heap_bytes, (long long)h.size);
            make_resident(h);
            a->size = h.size;
            a->handle = hand_out(h);
            a->ok = 1;
            return 0;
        }
        MTLTextureDescriptor *d = [MTLTextureDescriptor new];
        d.textureType = (MTLTextureType)a->type;
        d.pixelFormat = (MTLPixelFormat)a->format;
        d.width = a->width;
        d.height = a->height;
        d.depth = a->depth ? a->depth : 1;
        d.arrayLength = a->layers ? a->layers : 1;
        d.mipmapLevelCount = a->levels ? a->levels : 1;
        d.sampleCount = a->samples ? a->samples : 1;
        d.usage = sanitize_texture_usage((MTLTextureUsage)a->usage, d.pixelFormat, d.sampleCount);
        tex_plain_apply(d);
        d.storageMode = MTLStorageModePrivate;
        d.cpuCacheMode = MTLCPUCacheModeDefaultCache;
        d.hazardTrackingMode = MTLHazardTrackingModeUntracked;
        MTLSizeAndAlign sa = [device heapTextureSizeAndAlignWithDescriptor:d];
        a->size = sa.size;
        a->align = sa.align;
        if (a->op == 0) { a->ok = sa.size != 0; return 0; }
        if (a->op != 2 || !a->heap || sa.size == 0 || sa.align == 0) return 0;
        id<MTLHeap> h = OBJ(a->heap);
        if (h.type != MTLHeapTypePlacement || a->offset % sa.align || a->offset + sa.size > h.size) return 0;
        id<MTLTexture> t = [h newTextureWithDescriptor:d offset:a->offset];
        if (!t) return 0;
        a->resource_id = t.gpuResourceID._impl;
        a->handle = hand_out(t);
        a->ok = 1;
    }
    return 0;
}

// 9: a texture, made resident. `usage` and `storage` are MTLTextureUsage and
// MTLStorageMode values; `resource_id` is its gpuResourceID for heap entries.
// `place`: alloc_private_texture's; for 2 (a move) a texture in a heap that is there, or none.
struct texture_args { u64 type, format, width, height, depth, layers, levels, samples, usage, storage, ok, handle, resource_id, place; };

static NTSTATUS make_texture(void *p)
{
    struct texture_args *a = p;
    @autoreleasepool {
        MTLTextureDescriptor *d = [MTLTextureDescriptor new];
        d.textureType = (MTLTextureType)a->type;
        d.pixelFormat = (MTLPixelFormat)a->format;
        d.width = a->width;
        d.height = a->height;
        d.depth = a->depth ? a->depth : 1;
        d.arrayLength = a->layers ? a->layers : 1;
        d.mipmapLevelCount = a->levels ? a->levels : 1;
        d.sampleCount = a->samples ? a->samples : 1;
        const MTLTextureUsage kAtomic = (MTLTextureUsage)0x20;
        d.usage = sanitize_texture_usage((MTLTextureUsage)a->usage, d.pixelFormat, d.sampleCount);
        tex_plain_apply(d);
        d.storageMode = (MTLStorageMode)a->storage;
        d.cpuCacheMode = MTLCPUCacheModeDefaultCache;
        d.hazardTrackingMode = MTLHazardTrackingModeUntracked;
        id<MTLTexture> t = nil;
        int pooled = 0;
        if (a->storage == MTLStorageModePrivate) {
            t = alloc_private_texture(d, a->place);
            pooled = (t != nil);
        }
        if (!t && a->place == 2) return 0;
        if (!t) t = [device newTextureWithDescriptor:d];
        if (!t && (d.usage & kAtomic)) {
            static _Atomic uint32_t atomic_fb_warn = 0;
            if (atomic_fetch_add(&atomic_fb_warn, 1) < 8) {
                fprintf(stderr, "hayt_metal: make_texture rejected ShaderAtomic fmt=%lu type=%lu %lux%lu; retrying without\n",
                        (unsigned long)d.pixelFormat, (unsigned long)d.textureType,
                        (unsigned long)d.width, (unsigned long)d.height);
            }
            d.usage &= ~kAtomic;
            if (a->storage == MTLStorageModePrivate) {
                t = alloc_private_texture(d, a->place);
                pooled = (t != nil);
            }
            if (!t) t = [device newTextureWithDescriptor:d];
        }
        if (!t) return 0;
        if (!pooled) { make_resident(t); atomic_fetch_add(&mem_tex, (long long)t.allocatedSize); }
        tex_census_note(t, pooled);
        a->resource_id = t.gpuResourceID._impl;
        a->handle = hand_out(t);
        a->ok = 1;
    }
    return 0;
}

// 10: a sampler that heaps can hold. Filters, address modes and the compare
// function are MTLSampler* values; LOD clamps are float bits.
struct sampler_args { u64 min, mag, mip, u, v, w, compare, reduction, anisotropy, lod_min, lod_max, lod_bias, border, normalized, ok, handle, resource_id; };
static NTSTATUS make_sampler(void *p)
{
    struct sampler_args *a = p;
    @autoreleasepool {
        MTLSamplerDescriptor *d = [MTLSamplerDescriptor new];
        d.minFilter = (MTLSamplerMinMagFilter)a->min;
        d.magFilter = (MTLSamplerMinMagFilter)a->mag;
        d.mipFilter = (MTLSamplerMipFilter)a->mip;
        d.sAddressMode = (MTLSamplerAddressMode)a->u;
        d.tAddressMode = (MTLSamplerAddressMode)a->v;
        d.rAddressMode = (MTLSamplerAddressMode)a->w;
        d.compareFunction = (MTLCompareFunction)a->compare;
        if (a->reduction) {
            if (@available(macOS 26.0, *)) {
                d.reductionMode = (MTLSamplerReductionMode)a->reduction;
            }
        }
        d.maxAnisotropy = a->anisotropy ? a->anisotropy : 1;
        float lod_min, lod_max;
        uint32_t bits = (uint32_t)a->lod_min;
        memcpy(&lod_min, &bits, 4);
        bits = (uint32_t)a->lod_max;
        memcpy(&lod_max, &bits, 4);
        if (!(lod_min >= 0.0f)) lod_min = 0.0f;
        if (!(lod_max >= lod_min)) lod_max = lod_min;
        d.lodMinClamp = lod_min;
        d.lodMaxClamp = lod_max;
#if HAYT_HAVE_MTL4
        if (native_lod_bias_on() && a->lod_bias) {
            if (@available(macOS 26.0, *)) {
                float lb = 0.0f;
                uint32_t lb_bits = (uint32_t)a->lod_bias;
                memcpy(&lb, &lb_bits, 4);
                if (isfinite(lb)) {
                    if (lb < -16.0f) lb = -16.0f;
                    else if (lb > 15.999f) lb = 15.999f;
                    d.lodBias = lb;
                }
            }
        }
#endif
        d.borderColor = (MTLSamplerBorderColor)a->border;
        d.normalizedCoordinates = a->normalized != 0;
        d.supportArgumentBuffers = YES;
        id<MTLSamplerState> s = [device newSamplerStateWithDescriptor:d];
        if (!s) return 0;
        a->resource_id = s.gpuResourceID._impl;
        a->handle = hand_out(s);
        a->ok = 1;
    }
    return 0;
}

// 11: copies bytes between PE memory and a region of a shared texture on the
// CPU: `write` 1 uploads from `memory`, 0 reads into it. For tests and shots;
// the GPU must not be using the texture.
struct region_args { u64 texture, write, level, slice, x, y, z, width, height, depth, memory, row_bytes, image_bytes, ok; };
static NTSTATUS texture_region(void *p)
{
    struct region_args *a = p;
    @autoreleasepool {
        id<MTLTexture> t = OBJ(a->texture);
        MTLRegion r = MTLRegionMake3D(a->x, a->y, a->z, a->width, a->height, a->depth ? a->depth : 1);
        if (a->write)
            [t replaceRegion:r mipmapLevel:a->level slice:a->slice withBytes:(const void *)(uintptr_t)a->memory
                 bytesPerRow:a->row_bytes bytesPerImage:a->image_bytes];
        else
            [t getBytes:(void *)(uintptr_t)a->memory bytesPerRow:a->row_bytes bytesPerImage:a->image_bytes
                fromRegion:r mipmapLevel:a->level slice:a->slice];
        a->ok = 1;
    }
    return 0;
}

// 14: a view of a texture in another format, type, range of levels and
// slices, or channel order (`swizzle`: MTLTextureSwizzle red, green, blue,
// alpha in bytes 0-3; 0 keeps the identity).
struct view_args { u64 texture, format, type, level, levels, slice, slices, swizzle, ok, handle, resource_id; };
static NTSTATUS make_view(void *p)
{
    struct view_args *a = p;
    @autoreleasepool {
        id<MTLTexture> t = OBJ(a->texture);
        MTLTextureSwizzleChannels s = MTLTextureSwizzleChannelsDefault;
        if (a->swizzle)
            s = MTLTextureSwizzleChannelsMake(a->swizzle & 0xff, a->swizzle >> 8 & 0xff, a->swizzle >> 16 & 0xff, a->swizzle >> 24 & 0xff);
        id<MTLTexture> v = [t newTextureViewWithPixelFormat:(MTLPixelFormat)a->format textureType:(MTLTextureType)a->type
                                                     levels:NSMakeRange(a->level, a->levels)
                                                     slices:NSMakeRange(a->slice, a->slices)
                                                    swizzle:s];
        if (!v) return 0;
        if (validating()) make_resident(v); // see validating()
        a->resource_id = v.gpuResourceID._impl;
        a->handle = hand_out(v);
        a->ok = 1;
    }
    return 0;
}

// 15: a typed buffer view: a texture buffer of `width` texels of `format`
// over `buffer` from byte `offset` (16-byte aligned), read and written by
// shaders. The converter takes a typed view's heap entry as {address,
// the texture buffer's resource id, length}; it applies no element offset
// of its own, so the view starts where the title's does.
struct buffer_view_args { u64 buffer, offset, width, format, bytes_per_texel, ok, handle, resource_id; };
static NTSTATUS make_buffer_view(void *p)
{
    struct buffer_view_args *a = p;
    @autoreleasepool {
        id<MTLBuffer> b = OBJ(a->buffer);
        MTLTextureUsage usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        const MTLTextureUsage kAtomic = (MTLTextureUsage)0x20;
        if (@available(macOS 14.0, *)) {
            if (format_supports_shader_atomic((MTLPixelFormat)a->format))
                usage |= kAtomic;
        }
        MTLTextureDescriptor *d = [MTLTextureDescriptor textureBufferDescriptorWithPixelFormat:(MTLPixelFormat)a->format
                                                                                         width:a->width
                                                                               resourceOptions:b.resourceOptions
                                                                                         usage:usage];
        id<MTLTexture> t = [b newTextureWithDescriptor:d offset:a->offset bytesPerRow:a->width * a->bytes_per_texel];
        if (!t && (usage & kAtomic)) {
            d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
            t = [b newTextureWithDescriptor:d offset:a->offset bytesPerRow:a->width * a->bytes_per_texel];
        }
        if (!t) return 0;
        if (validating()) make_resident(t); // see validating()
        a->resource_id = t.gpuResourceID._impl;
        a->handle = hand_out(t);
        a->ok = 1;
    }
    return 0;
}

// Shared buffer heap pool for PhysicalHeap sections, staging chunks, and
// shadow slabs <= 32 MiB (64 KiB aligned). Smaller buffer heaps fragment
// less and empty out sooner when pager steps or idle staging chunks are
// released. HAYT_METAL_BUF_HEAP_MB overrides (default 256, clamped 32..256).
static const NSUInteger BUF_HEAP_MAX_ALLOC = 32ull << 20;
static NSUInteger buf_heap_bytes(void)
{
    static NSUInteger v;
    if (!v) {
        int mb = 256;
#ifdef HAYT_BRIDGE_CONFIG_VERSION
        if (g_bridge_cfg_set && g_bridge_cfg.buf_heap_mb > 0) {
            mb = (int)g_bridge_cfg.buf_heap_mb;
        } else
#endif
        {
            const char *e = getenv("HAYT_METAL_BUF_HEAP_MB");
            mb = e ? atoi(e) : 256;
        }
        if (mb <= 0) mb = 256;
        v = (NSUInteger)(mb < 32 ? 32 : mb > 256 ? 256 : mb) << 20;
    }
    return v;
}

// 16: allocates a shared, untracked Metal buffer of `len` bytes (zeroed) for
// backing a physical-page section, made resident (directly or via its heap).
// With `ok` 2 on the way in (HAYT_METAL_ALIAS_LAZY, as call 4 has it for wraps): a buffer of its own, in no
// heap and not resident, so that a page of it nothing writes does not exist; call 17 makes it resident.
// With ok=3 the GPU writes all consumed bytes before use. Older bridges
// treat this as an ordinary resident buffer and still clear it.
struct new_buffer_args { u64 len, ok, handle, gpu, cpu; };
static NTSTATUS make_buffer(void *p)
{
    struct new_buffer_args *a = p;
    @autoreleasepool {
        if (a->len == 0) return 0;
        int deferred = a->ok == 2;
        int blit_scratch = a->ok == 3;
        a->ok = 0;
        MTLResourceOptions opts = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
        id<MTLBuffer> b = nil;
        int pooled = 0;
        // Suballocate 64 KiB-multiple sections up to 32 MiB from shared heaps
        // (256 MiB default, configurable via HAYT_METAL_BUF_HEAP_MB); verify
        // 16 KiB page alignment required by mach_vm_remap.
        if (!deferred && a->len <= BUF_HEAP_MAX_ALLOC && (a->len & 0xffffull) == 0) {
            NSUInteger heap_bytes = buf_heap_bytes();
            MTLSizeAndAlign sa = [device heapBufferSizeAndAlignWithLength:a->len options:opts];
            if (sa.size > 0 && sa.size <= heap_bytes) {
                os_unfair_lock_lock(&buf_heap_lock);
                if (!buf_heaps) buf_heaps = [NSMutableArray new];
                NSUInteger count = buf_heaps.count;
                for (NSUInteger k = 0; k < count; k++) {
                    id<MTLHeap> h = buf_heaps[k];
                    if ([h maxAvailableSizeWithAlignment:sa.align] >= sa.size) {
                        id<MTLBuffer> cand = [h newBufferWithLength:a->len options:opts];
                        if (cand && ((uintptr_t)cand.contents & 0x3fffull) == 0) {
                            b = cand;
                            pooled = 1;
                            break;
                        }
                    }
                }
                if (!b) {
                    { NSUInteger kp[3]; keep_heaps(kp); prune_heap_pool_locked(buf_heaps, kp[2]); }
                    MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
                    hd.type = MTLHeapTypeAutomatic;
                    hd.storageMode = MTLStorageModeShared;
                    hd.cpuCacheMode = MTLCPUCacheModeDefaultCache;
                    hd.hazardTrackingMode = MTLHazardTrackingModeUntracked;
                    hd.size = heap_bytes;
                    id<MTLHeap> h = [device newHeapWithDescriptor:hd];
                    if (h) {
                        make_resident(h);
                        [buf_heaps addObject:h];
                        id<MTLBuffer> cand = [h newBufferWithLength:a->len options:opts];
                        if (cand && ((uintptr_t)cand.contents & 0x3fffull) == 0) {
                            b = cand;
                            pooled = 1;
                        }
                    }
                }
                os_unfair_lock_unlock(&buf_heap_lock);
            }
        }
        if (pooled) {
            // Reused heap regions are not guaranteed zeroed by Metal.
            if (!blit_scratch) memset(b.contents, 0, a->len);
        } else {
            b = [device newBufferWithLength:a->len options:opts];
            if (!b) return 0;
            atomic_fetch_add(&mem_buf, (long long)a->len);
            if (!deferred) make_resident(b);
        }
        a->handle = hand_out(b);
        a->gpu = b.gpuAddress;
        a->cpu = (u64)(uintptr_t)b.contents;
        a->ok = 1;
    }
    return 0;
}

// HAYT_METAL_CPU_TIMES=1: the time every call into this library takes on the calling thread, summed per
// entry and printed every 5 s with the call counts (threads overlap, so the sums can pass the wall time).
// For finding where a frame's CPU time goes when the GPU time does not explain it; off by default.
#define CT_N 19
static const char *const ct_names[CT_N] = { "init", "nop", "layer", "present", "wrap", "release", "pipeline", "submit", "wait", "texture", "sampler",
    "tex_region", "graphics", "depth", "view", "buffer_view", "buffer", "resident", "panel" };
static _Atomic u64 ct_ns[CT_N], ct_calls[CT_N], ct_last;
static void ct_note_n(int i, u64 ns, u64 count)
{
    atomic_fetch_add(&ct_ns[i], ns);
    atomic_fetch_add(&ct_calls[i], count);
    u64 now = now_ns(), last = atomic_load(&ct_last);
    if (!last) { atomic_compare_exchange_strong(&ct_last, &last, now); return; }
    if (now - last < 5000000000ull || !atomic_compare_exchange_strong(&ct_last, &last, now)) return;
    char line[4096]; int n = snprintf(line, sizeof line, "hayt_metal: cpu in calls (5 s):");
    for (int k = 0; k < CT_N; k++) {
        u64 t = atomic_exchange(&ct_ns[k], 0), c = atomic_exchange(&ct_calls[k], 0);
        if (c && k != 8 && n < (int)sizeof line - 60) n += snprintf(line + n, sizeof line - n, " %s %llu ms/%llu", ct_names[k], t / 1000000, c);
        else if (c && k == 8 && n < (int)sizeof line - 60) n += snprintf(line + n, sizeof line - n, " (wait %llu ms/%llu)", t / 1000000, c);
    }
    n += snprintf(line + n, sizeof line - n, " | wrap split: protect %llu ms newbuffer %llu ms resident %llu ms",
                  atomic_exchange(&wrap_split_ns[0], 0) / 1000000, atomic_exchange(&wrap_split_ns[1], 0) / 1000000, atomic_exchange(&wrap_split_ns[2], 0) / 1000000);
    n += snprintf(line + n, sizeof line - n, " | residency: lock wait %llu ms/%llu add %llu ms/%llu commit %llu ms/%llu bg commit %llu ms/%llu",
                  atomic_exchange(&rs_ns[0], 0) / 1000000, atomic_exchange(&rs_n[0], 0), atomic_exchange(&rs_ns[1], 0) / 1000000, atomic_exchange(&rs_n[1], 0),
                  atomic_exchange(&rs_ns[2], 0) / 1000000, atomic_exchange(&rs_n[2], 0),
                  atomic_exchange(&rs_ns[3], 0) / 1000000, atomic_exchange(&rs_n[3], 0));
    n += snprintf(line + n, sizeof line - n, " | dispatches %llu barriers sent %llu skipped %llu at a pipeline change %llu | direct-air binds skipped %llu",
                  atomic_exchange(&disp_n, 0), atomic_exchange(&bar_sent, 0), atomic_exchange(&bar_skipped, 0), atomic_exchange(&bar_auto, 0),
                  atomic_exchange(&direct_air_binds_skipped, 0));
    n += snprintf(line + n, sizeof line - n, " | indirect dispatches: direct %llu clamped %llu in %llu clamp batches, %llu encoders ended for a direct one (%llu switch only), zero %llu/%llu skipped %llu",
                  atomic_exchange(&ind_direct, 0), atomic_exchange(&ind_clamped, 0), atomic_exchange(&ind_clamp_batches, 0), atomic_exchange(&ind_direct_splits, 0),
                  atomic_exchange(&ind_switch_splits, 0),
                  atomic_exchange(&ind_zero_seen, 0), atomic_exchange(&ind_nonzero_seen, 0), atomic_exchange(&ind_zero_skipped, 0));
    n += snprintf(line + n, sizeof line - n, " | encoders: compute %llu blit %llu (copy %llu fill %llu upload %llu copytex %llu download %llu clearuav %llu)",
                  atomic_exchange(&enc_compute, 0), atomic_exchange(&enc_blit, 0), atomic_exchange(&cmd_copy, 0), atomic_exchange(&cmd_fill, 0),
                  atomic_exchange(&cmd_upload, 0), atomic_exchange(&cmd_copytex, 0), atomic_exchange(&cmd_download, 0), atomic_exchange(&cmd_clearuav, 0));
    n += snprintf(line + n, sizeof line - n, " | passes %llu adjacent %llu same-targets %llu mergeable %llu (barrier between %llu: same-targets %llu mergeable %llu)",
                  atomic_exchange(&bp_passes, 0), atomic_exchange(&bp_pairs, 0), atomic_exchange(&bp_same, 0), atomic_exchange(&bp_merge, 0), atomic_exchange(&bp_bar, 0),
                  atomic_exchange(&bp_bar_same, 0), atomic_exchange(&bp_bar_merge, 0));
    n += snprintf(line + n, sizeof line - n, " | tbdr: dc_color %llu dc_depth %llu merged %llu clamp_merged %llu preclamp_skip %llu",
                  atomic_exchange(&tbdr_dc_color, 0), atomic_exchange(&tbdr_dc_depth, 0),
                  atomic_exchange(&tbdr_pass_merged, 0), atomic_exchange(&tbdr_clamp_merged, 0),
                  atomic_exchange(&tbdr_preclamp_skipped, 0));
    u64 _gbusy = atomic_exchange(&gap_busy_ns, 0) / 1000000;
    u64 _gidle = atomic_exchange(&gap_idle_ns, 0) / 1000000;
    double _gpct = (_gbusy + _gidle) ? (100.0 * (double)_gidle / (double)(_gbusy + _gidle)) : 0.0;
    n += snprintf(line + n, sizeof line - n, " | gpu busy %llu ms idle %llu ms (%.1f%%, gaps>1ms %llu ms/%llu) in %llu CBs",
                  _gbusy, _gidle, _gpct,
                  atomic_exchange(&gap_big_ns, 0) / 1000000, atomic_exchange(&gap_big_n, 0), atomic_exchange(&gap_cbs, 0));
    snprintf(line + n, sizeof line - n, " (before commit %llu ms) | indirect scratch skipped %llu submits, %llu KiB avoided | indirect records cut %llu",
             atomic_exchange(&gap_late_ns, 0) / 1000000, atomic_exchange(&scratch_skips, 0), atomic_exchange(&scratch_saved, 0) / 1024,
             atomic_exchange(&clamp_cut, 0));
    fprintf(stderr, "%s\n", line);
}
static void ct_note(int i, u64 ns) { ct_note_n(i, ns, 1); }
// HAYT_METAL_COMMIT_LOG=1 (with HAYT_METAL_HITCH_MS): a line for each call of 5 ms or more but the wait for a
// serial (its number, ms, when it ended in the commits' clock, its thread), to set beside the long commits.
static int call_log_on(void)
{
    static int on = -1;
    if (on < 0) on = commit_lines_on() && hayt_env_on("HAYT_METAL_COMMIT_LOG");
    return on;
}
#define CT(i, fn) static NTSTATUS fn##_ct(void *p) { int lg = call_log_on(); if (!ct_on() && !lg && !(i == 5 && pace_on())) return fn(p); u64 t = now_ns(); NTSTATUS r = fn(p); \
    u64 d = now_ns() - t; if (ct_on()) ct_note(i, d); if (i == 5 && pace_on()) pace_note(&pace_release, d); \
    if (lg && i != 8 && d >= 5000000ull) fprintf(stderr, "hayt_metal: call %d %.2f %.2f %u\n", i, d / 1e6, tl_now() * 1e3, pthread_mach_thread_np(pthread_self())); \
    return r; }
CT(0, init) CT(1, nop) CT(2, make_layer) CT(3, present) CT(4, wrap) CT(5, release_handle) CT(6, make_pipeline) CT(7, submit) CT(8, wait_serial)
CT(9, make_texture) CT(10, make_sampler) CT(11, texture_region) CT(12, make_graphics) CT(13, make_depth) CT(14, make_view) CT(15, make_buffer_view)
CT(16, make_buffer) CT(17, resident) CT(18, panel)

static NTSTATUS release_handle_batch_ct(void *p)
{
    int lg = call_log_on();
    if (!ct_on() && !lg && !pace_on()) return release_handle_batch(p);
    struct release_batch_args *a = p;
    u64 n = a ? a->count : 0;
    u64 t = now_ns();
    NTSTATUS r = release_handle_batch(p);
    u64 d = now_ns() - t;
    if (ct_on() && n) ct_note_n(5, d, n);
    if (pace_on()) pace_note(&pace_release, d);
    if (lg && d >= 5000000ull) fprintf(stderr, "hayt_metal: call 34 %.2f %.2f %u\n", d / 1e6, tl_now() * 1e3, pthread_mach_thread_np(pthread_self()));
    return r;
}

struct thread_qos_args {
    u64 qos_class;
    u64 relative;
    u64 rt_period_ns;
    u64 rt_comp_ns;
    u64 rt_constraint_ns;
    u64 ok;
    u64 qos_rc;
    u64 rt_kr;
};

static int hayt_qos_rank(qos_class_t qc)
{
    switch (qc) {
    case QOS_CLASS_USER_INTERACTIVE: return 5;
    case QOS_CLASS_USER_INITIATED: return 4;
    case QOS_CLASS_DEFAULT: return 3;
    case QOS_CLASS_UTILITY: return 2;
    case QOS_CLASS_BACKGROUND: return 1;
    default: return 0;
    }
}

static int hayt_qos_fallback_importance(qos_class_t qc, int rel)
{
    if (qc == QOS_CLASS_USER_INTERACTIVE) {
        if (rel >= 0) return 31;
        if (rel <= -6) return 14;
        return 20;
    }
    if (qc > QOS_CLASS_DEFAULT) return 14;
    if (qc <= QOS_CLASS_BACKGROUND) return -31;
    return -15;
}

static NTSTATUS set_thread_qos(void *p)
{
    struct thread_qos_args *a = p;
    qos_class_t before_qos = QOS_CLASS_UNSPECIFIED;
    int before_rel = 0;
    pthread_get_qos_class_np(pthread_self(), &before_qos, &before_rel);
    thread_act_t mt = pthread_mach_thread_np(pthread_self());
    thread_precedence_policy_data_t before_prec = {0};
    mach_msg_type_number_t cnt = THREAD_PRECEDENCE_POLICY_COUNT;
    boolean_t get_default = FALSE;
    kern_return_t gkr = thread_policy_get(
        mt,
        THREAD_PRECEDENCE_POLICY,
        (thread_policy_t)&before_prec,
        &cnt,
        &get_default
    );
    int before_imp = (gkr == KERN_SUCCESS) ? before_prec.importance : -999;

    // Explicit Mach THREAD_PRECEDENCE_POLICY override path (qos_class == 0, relative != 0).
    if (a->qos_class == 0 && a->rt_period_ns == 0 && a->relative != 0) {
        int target = (int)(int64_t)a->relative;
        if (target < -31) target = -31;
        if (target > 30) target = 30;
        a->qos_rc = (u64)(int64_t)before_imp;
        // Calling THREAD_PRECEDENCE_POLICY clears pthread QoS TSD (_pthread_clear_qos_tsd);
        // never strip QOS_CLASS_USER_INTERACTIVE (base pri 47) for a lower/equal precedence (< 17).
        if (before_qos == QOS_CLASS_USER_INTERACTIVE && target < 17) {
            fprintf(stderr,
                    "hayt_metal: thread qos: before(qos=0x%02x rel=%d imp=%d) -> keep-ui req(prec=%d)\n",
                    (unsigned)before_qos, before_rel, before_imp, target);
            a->rt_kr = 0;
            a->ok = 1;
            return 0;
        }
        if (gkr == KERN_SUCCESS && (before_prec.importance >= target || before_prec.importance < 0)) {
            fprintf(stderr,
                    "hayt_metal: thread qos: before(qos=0x%02x rel=%d imp=%d) -> keep-prec req(prec=%d)\n",
                    (unsigned)before_qos, before_rel, before_imp, target);
            a->rt_kr = 0;
            a->ok = 1;
            return 0;
        }
        thread_precedence_policy_data_t prec;
        prec.importance = target;
        kern_return_t kr = thread_policy_set(
            mt,
            THREAD_PRECEDENCE_POLICY,
            (thread_policy_t)&prec,
            THREAD_PRECEDENCE_POLICY_COUNT
        );
        qos_class_t after_qos = QOS_CLASS_UNSPECIFIED;
        int after_rel = 0;
        pthread_get_qos_class_np(pthread_self(), &after_qos, &after_rel);
        thread_precedence_policy_data_t after_prec = {0};
        mach_msg_type_number_t acnt = THREAD_PRECEDENCE_POLICY_COUNT;
        boolean_t agd = FALSE;
        kern_return_t agkr = thread_policy_get(
            mt,
            THREAD_PRECEDENCE_POLICY,
            (thread_policy_t)&after_prec,
            &acnt,
            &agd
        );
        int after_imp = (agkr == KERN_SUCCESS) ? after_prec.importance : -999;
        fprintf(stderr,
                "hayt_metal: thread qos: before(qos=0x%02x rel=%d imp=%d) -> after(qos=0x%02x rel=%d imp=%d) req(prec=%d) kr=%d\n",
                (unsigned)before_qos, before_rel, before_imp,
                (unsigned)after_qos, after_rel, after_imp,
                target, (int)kr);
        a->rt_kr = (u64)(int64_t)kr;
        a->ok = (kr == KERN_SUCCESS) ? 1 : 0;
        return 0;
    }

    qos_class_t req_qos = (qos_class_t)a->qos_class;
    int req_rel = (int)(int64_t)a->relative;
    if (req_rel < QOS_MIN_RELATIVE_PRIORITY) req_rel = QOS_MIN_RELATIVE_PRIORITY;
    if (req_rel > 0) req_rel = 0;
    int before_rank = hayt_qos_rank(before_qos);
    int req_rank = hayt_qos_rank(req_qos);
    int fallback_imp = hayt_qos_fallback_importance(req_qos, req_rel);

    // Keep pthread QoS monotonic: never demote a thread already at equal or higher QoS
    // (or equal or higher explicit Mach precedence when QoS is unspecified).
    if (a->rt_period_ns == 0 && req_qos != QOS_CLASS_UNSPECIFIED) {
        if (before_rank > req_rank
            || (before_rank == req_rank && before_rank > 0 && before_rel >= req_rel)) {
            fprintf(stderr,
                    "hayt_metal: thread qos: before(qos=0x%02x rel=%d imp=%d) -> keep-qos req(qos=0x%02x rel=%d)\n",
                    (unsigned)before_qos, before_rel, before_imp,
                    (unsigned)req_qos, req_rel);
            a->qos_rc = 0;
            a->rt_kr = 0;
            a->ok = 1;
            return 0;
        }
        if (before_qos == QOS_CLASS_UNSPECIFIED
            && gkr == KERN_SUCCESS
            && (before_prec.importance >= fallback_imp || before_prec.importance < 0)) {
            fprintf(stderr,
                    "hayt_metal: thread qos: before(qos=0x%02x rel=%d imp=%d) -> keep-prec req(qos=0x%02x rel=%d fallback_imp=%d)\n",
                    (unsigned)before_qos, before_rel, before_imp,
                    (unsigned)req_qos, req_rel, fallback_imp);
            a->qos_rc = 0;
            a->rt_kr = 0;
            a->ok = 1;
            return 0;
        }
    }

    int rc = pthread_set_qos_class_self_np(req_qos, req_rel);
    a->qos_rc = (u64)(int64_t)rc;
    a->rt_kr = 0;
    int ok = (rc == 0);
    if (a->rt_period_ns > 0) {
        mach_timebase_info_data_t tb;
        mach_timebase_info(&tb);
        double ns_to_abs = (double)tb.denom / (double)tb.numer;
        thread_time_constraint_policy_data_t tc;
        tc.period = (uint32_t)((double)a->rt_period_ns * ns_to_abs);
        tc.computation = (uint32_t)((double)a->rt_comp_ns * ns_to_abs);
        tc.constraint = (uint32_t)((double)a->rt_constraint_ns * ns_to_abs);
        tc.preemptible = 1;
        kern_return_t kr = thread_policy_set(
            mt,
            THREAD_TIME_CONSTRAINT_POLICY,
            (thread_policy_t)&tc,
            THREAD_TIME_CONSTRAINT_POLICY_COUNT
        );
        a->rt_kr = (u64)(int64_t)kr;
        if (kr == KERN_SUCCESS) ok = 1;
    } else if (!ok && req_qos != QOS_CLASS_UNSPECIFIED && req_qos != QOS_CLASS_DEFAULT) {
        // Fallback strictly for fixed-priority runtimes (e.g. Wine) where pthread QoS fails.
        if (gkr == KERN_SUCCESS && (before_prec.importance >= fallback_imp || before_prec.importance < 0)) {
            ok = 1;
        } else {
            thread_precedence_policy_data_t prec;
            prec.importance = fallback_imp;
            kern_return_t kr = thread_policy_set(
                mt,
                THREAD_PRECEDENCE_POLICY,
                (thread_policy_t)&prec,
                THREAD_PRECEDENCE_POLICY_COUNT
            );
            a->rt_kr = (u64)(int64_t)kr;
            if (kr == KERN_SUCCESS) ok = 1;
        }
    }
    qos_class_t after_qos = QOS_CLASS_UNSPECIFIED;
    int after_rel = 0;
    pthread_get_qos_class_np(pthread_self(), &after_qos, &after_rel);
    thread_precedence_policy_data_t after_prec = {0};
    mach_msg_type_number_t acnt = THREAD_PRECEDENCE_POLICY_COUNT;
    boolean_t agd = FALSE;
    kern_return_t agkr = thread_policy_get(
        mt,
        THREAD_PRECEDENCE_POLICY,
        (thread_policy_t)&after_prec,
        &acnt,
        &agd
    );
    int after_imp = (agkr == KERN_SUCCESS) ? after_prec.importance : -999;
    fprintf(stderr,
            "hayt_metal: thread qos: before(qos=0x%02x rel=%d imp=%d) -> after(qos=0x%02x rel=%d imp=%d) req(qos=0x%02x rel=%d rt=%llu) rc=%d kr=%d\n",
            (unsigned)before_qos, before_rel, before_imp,
            (unsigned)after_qos, after_rel, after_imp,
            (unsigned)req_qos, req_rel, (unsigned long long)a->rt_period_ns,
            rc, (int)(int64_t)a->rt_kr);
    a->ok = ok ? 1 : 0;
    return 0;
}

// 22: Metal acceleration structures (HAYT_METAL_RT, crates/hayt-gpu/src/metal/rt.rs). Original Mac work.
//   op 0: the sizes of `count` descriptions at `descs` (struct rt_desc each: a bottom level's `count` geometries of
//         RT_GEOMETRY_WORDS words at `geometries`, or a top level of at most `count` indirect instances): the
//         structure's bytes, its build's scratch and a refit's scratch. `ok` 0 on a device with no ray tracing.
//   op 1: a structure of `size` bytes, of its own (in no heap) and resident: `handle` and its `resource_id`, which an
//         indirect instance or a shader's header names it by. It is released by entry 5 like any handle.
struct rt_desc { u64 top, count, geometries, usage, size, scratch, refit_scratch; };
struct structure_args { u64 op, count, descs, size, ok, handle, resource_id; };
static NTSTATUS structure(void *p)
{
    struct structure_args *a = p;
    a->ok = 0;
    @autoreleasepool {
        if (!device || !device.supportsRaytracing) return 0;
        if (a->op == 0) {
            struct rt_desc *d = (struct rt_desc *)(uintptr_t)a->descs;
            for (u64 i = 0; i < a->count; i++) {
                MTLAccelerationStructureSizes sizes;
#if HAYT_HAVE_MTL4
                if (!mtl4_rt_sizes_try(d[i].top, d[i].count, (const u64 *)(uintptr_t)d[i].geometries, d[i].usage, &sizes))
#endif
                {
                    MTLAccelerationStructureDescriptor *desc = d[i].top
                        ? (MTLAccelerationStructureDescriptor *)rt_top(0, 0, 0, 0, d[i].count, d[i].usage)
                        : (MTLAccelerationStructureDescriptor *)rt_bottom((const u64 *)(uintptr_t)d[i].geometries, d[i].count, d[i].usage | 0x200, 0);
                    sizes = [device accelerationStructureSizesWithDescriptor:desc];
                }
                d[i].size = sizes.accelerationStructureSize;
                d[i].scratch = sizes.buildScratchBufferSize;
                d[i].refit_scratch = sizes.refitScratchBufferSize;
            }
            a->ok = 1;
        } else if (a->op == 1 && a->size) {
            id<MTLAccelerationStructure> made = alloc_private_as(a->size);
            if (!made) {
                made = [device newAccelerationStructureWithSize:a->size];
                if (!made) return 0;
                make_resident(made);
            }
            a->resource_id = made.gpuResourceID._impl;
            a->handle = hand_out(made);
            a->ok = 1;
        }
    }
    return 0;
}

// 23: the mouse look's input since the last call (`install_mouse_monitor_main`): relative
// motion and scroll summed, buttons held or pressed since (bit 0 left, 1 right, 2 middle), whether the cursor is
// captured; and the click's trackpad pressure (HAYT_TRACKPAD_PRESSURE): its last pressure 0..1 and stage, and
// `pressure_seen` 1 once this click had a pressure event, `pressure_capable` 1 when its mouse down came from a pressure
// device. `ok` 0 until the window's monitor is in.
struct poll_mouse_args { double dx, dy, scroll_y, pressure; u64 buttons, captured, stage, pressure_seen, pressure_capable, ok; };
static NTSTATUS poll_mouse(void *p)
{
    struct poll_mouse_args *a = p;
    os_unfair_lock_lock(&mouse_lock);
    a->dx = mouse_dx;
    a->dy = mouse_dy;
    a->scroll_y = mouse_scroll_y;
    a->buttons = (u64)(mouse_held | mouse_pressed);
    a->captured = (u64)mouse_captured;
    a->pressure = press_pressure;
    a->stage = (u64)(press_stage > 0 ? press_stage : 0);
    a->pressure_seen = (u64)press_seen;
    a->pressure_capable = (u64)press_capable;
    mouse_dx = 0.0;
    mouse_dy = 0.0;
    mouse_scroll_y = 0.0;
    mouse_pressed = 0;
    os_unfair_lock_unlock(&mouse_lock);
    a->ok = mouse_monitor_installed ? 1 : 0;
    return 0;
}

// Entry 24, called after offline pipeline workers have joined.
static NTSTATUS flush_archive(void *p)
{
    @autoreleasepool {
        u64 *out = p;
        flush_all_archives();
        u64 air_ok = atomic_load(&direct_air_ok);
        u64 air_fail = atomic_load(&direct_air_fail);
        u64 air_us = atomic_load(&direct_air_us);
        if (air_ok || air_fail) {
            fprintf(stderr, "hayt_metal: direct AIR: ok=%llu fail=%llu avg=%llu us\n",
                    air_ok, air_fail, air_ok ? air_us / air_ok : 0);
        }
        u64 hits = atomic_load(&archive_hits);
        u64 added = atomic_load(&archive_added);
        u64 failed = atomic_load(&archive_add_failures) + atomic_load(&archive_save_failures) + atomic_load(&archive_rename_failures);
        u64 shards = atomic_load(&archive_shards_written);
        out[0] = hits;
        out[1] = added;
        out[2] = failed;
        out[3] = (hits > 0 || shards > 0 || (added > 0 && failed == 0)) ? 1 : 0;
    }
    return 0;
}

// Entry 25: binary archive and compiler summary (optional flush).
struct archive_stats_args { u64 flush, enabled, hits, misses, shards_loaded, shards_written, add_failures, save_failures, rename_failures, compiler_mtl4; };
static NTSTATUS archive_stats(void *p)
{
    @autoreleasepool {
        struct archive_stats_args *a = p;
        if (a->flush) flush_all_archives();
        a->enabled = archive_write_enabled();
        a->hits = atomic_load(&archive_hits);
        a->misses = atomic_load(&archive_misses);
        a->shards_loaded = atomic_load(&archive_shards_loaded);
        a->shards_written = atomic_load(&archive_shards_written);
        a->add_failures = atomic_load(&archive_add_failures);
        a->save_failures = atomic_load(&archive_save_failures);
        a->rename_failures = atomic_load(&archive_rename_failures);
        a->compiler_mtl4 = mtl4_compiler_active ? 1 : 0;
    }
    return 0;
}

static NTSTATUS configure_ct(void *p)
{
    hayt_bridge_cfg_apply((struct hayt_bridge_config *)p);
    return 0;
}

#include "read-ahead.h"

// 33: page-aligned mlock (op 0) / munlock (op 1) for hot host metadata tables.
struct pin_memory_args { u64 op, addr, len, ok, err; };
static NTSTATUS pin_memory(void *p)
{
    struct pin_memory_args *a = p;
    a->ok = 0;
    a->err = 0;
    if (!a->addr || !a->len) {
        a->ok = 1;
        return 0;
    }
    long ps = sysconf(_SC_PAGESIZE);
    if (ps <= 0) ps = 16384;
    uintptr_t page = (uintptr_t)ps;
    uintptr_t addr = (uintptr_t)a->addr;
    uintptr_t len = (uintptr_t)a->len;
    if (addr > UINTPTR_MAX - len) {
        a->err = (u64)EINVAL;
        return 0;
    }
    uintptr_t raw_end = addr + len;
    if (raw_end > UINTPTR_MAX - (page - 1)) {
        a->err = (u64)EINVAL;
        return 0;
    }
    uintptr_t start = addr & ~(page - 1);
    uintptr_t end = (raw_end + (page - 1)) & ~(page - 1);
    size_t span = (size_t)(end - start);
    int rc = (a->op == 1) ? munlock((void *)start, span) : mlock((void *)start, span);
    if (rc == 0) {
        a->ok = 1;
    } else {
        a->err = (u64)(uint32_t)errno;
    }
    return 0;
}

#include "scene-capture.h"

__attribute__((visibility("default"))) const void *__wine_unix_call_funcs[] = {
    sc_init,
    nop_ct,
    make_layer_ct,
    sc_present,
    sc_wrap,
    sc_release,
    sc_make_pipeline,
    sc_submit,
    wait_serial_ct,
    sc_make_texture,
    sc_make_sampler,
    sc_texture_region,
    sc_make_graphics,
    sc_make_depth,
    sc_make_view,
    sc_make_buffer_view,
    sc_make_buffer,
    sc_resident,
    panel_ct,
    set_thread_qos,
    memory,
    sc_placed,
    sc_structure,
    poll_mouse,
    flush_archive,
    wm_dualsense_call,
    archive_stats,
    bridge_vm_remap,
    vm_detach,
    host_memory,
    hdr_display,
    sc_configure,
    window_display,
    pin_memory,
    sc_release_batch,
    anti_lag,
    read_ahead_off,
    heap_empty,
    queue_overlap,
};

static int32_t hayt_mast_metal_call(uint32_t code, void *args)
{
    const uint32_t count = (uint32_t)(sizeof(__wine_unix_call_funcs) / sizeof(__wine_unix_call_funcs[0]));
    if (code >= count) return HAYT_MBI_FAILED;
    NTSTATUS (*fn)(void *) = (NTSTATUS (*)(void *))__wine_unix_call_funcs[code];
    return fn ? (int32_t)fn(args) : HAYT_MBI_FAILED;
}

static hayt_mbi_status hayt_mast_process_attach(const hayt_mbi_host *host)
{
    if (!host || host->abi_version != HAYT_MBI_ABI_VERSION) return HAYT_MBI_FAILED;
    if (host->size < offsetof(hayt_mbi_host, mac_path) + sizeof(host->mac_path)) return HAYT_MBI_FAILED;
    g_mast_host = host;
    return HAYT_MBI_OK;
}

static void hayt_mast_process_detach(void)
{
    g_mast_host = NULL;
    g_mast_hwnd = 0;
}

static const hayt_mbi_export hayt_mast_exports[] = {
    { "hayt_metal_call", (void *)hayt_mast_metal_call, "iIp", NULL, 0 },
};

static const hayt_mbi_module hayt_mast_modules[] = {
    { "hayt_metal_mast.dll", hayt_mast_exports, sizeof(hayt_mast_exports) / sizeof(hayt_mast_exports[0]), "1.0.0.0" },
};

static const hayt_mbi_bridge hayt_mast_bridge_desc = {
    HAYT_MBI_ABI_VERSION,
    (uint32_t)sizeof(hayt_mbi_bridge),
    "hayt-metal",
    "1.0.0",
    "GPL-3.0-or-later",
    hayt_mast_modules,
    sizeof(hayt_mast_modules) / sizeof(hayt_mast_modules[0]),
    NULL,
    0,
    hayt_mast_process_attach,
    hayt_mast_process_detach,
    NULL,
    0,
};

__attribute__((visibility("default"))) const hayt_mbi_bridge *mbi_bridge_entry(void)
{
    return &hayt_mast_bridge_desc;
}
