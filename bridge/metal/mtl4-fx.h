// Inline Metal 4 FX (`MTL4FXTemporalScaler`, `MTL4FXSpatialScaler`,
// `MTL4FXFrameInterpolator`) and native Metal 4 presentation (`present_mtl4_body`).
//
// Included by tools/macos/build-metal-bridge.sh between mtl4-cmd-state.h and
// mtl4-cmd-submit.h. All macOS 26+ APIs are guarded by HAYT_HAVE_MTL4FX and
// @available(macOS 26.0, *) so both x86_64 and arm64 compile cleanly at 15.0.
#include "env-switch.h"

#if HAYT_HAVE_MTL4 && __has_include(<MetalFX/MTL4FXTemporalScaler.h>) && __has_include(<MetalFX/MTL4FXFrameInterpolator.h>)
#define HAYT_HAVE_MTL4FX 1
#else
#define HAYT_HAVE_MTL4FX 0
#endif

#if HAYT_HAVE_MTL4FX

#include "fg-on-step-show.h"

static void mtl4_sync_before_fx(id<MTL4CommandBuffer> cb) API_AVAILABLE(macos(26.0))
{
    if (!cb || !mtl4_fence) return;
    if (!mtl4_rfence_armed && !mtl4_need_queue_bar && !atomic_load(&mtl4_post_fault_bar)) return;
    id<MTL4ComputeCommandEncoder> ce = [cb computeCommandEncoder];
    if (!ce) return;
    const MTLStages ce_all = MTLStageDispatch | MTLStageBlit | MTLStageAccelerationStructure;
    [ce waitForFence:mtl4_fence beforeEncoderStages:ce_all];
    if (mtl4_rfence_armed && mtl4_rfence) [ce waitForFence:mtl4_rfence beforeEncoderStages:ce_all];
    if (mtl4_need_queue_bar || atomic_exchange(&mtl4_post_fault_bar, 0)) {
        [ce barrierAfterQueueStages:MTLStageAll beforeStages:ce_all
                  visibilityOptions:MTL4VisibilityOptionDevice | MTL4VisibilityOptionResourceAlias];
        mtl4_need_queue_bar = 0;
    }
    [ce updateFence:rl_next(&mtl4_fence, 0) afterEncoderStages:ce_all];
    [ce endEncoding];
    mtl4_rfence_armed = 0;
    rl_adjacent = 0;
}

#ifndef GT_MFX_TEMPORAL
#define GT_MFX_TEMPORAL 0x4F7000ull
#define GT_MFX_SPATIAL  0x4F7100ull
#define GT_MFX_FG       0x4F7200ull
#define GT_PRESENT      0x4F7300ull
#endif

enum {
    MTL4_PRES_RING = 32,
    MTL4_PRES_UBUF_BYTES = 65536,
};

static int mtl4_fx_is_ready = 0;
static __strong id mtl4_fx_compiler;
static id<MTLFence> mtl4_disp_fence;
static int mtl4_disp_fence_armed = 0;

static _Atomic uint32_t mtl4_fg_gen = 1;
static _Atomic uint64_t mtl4_fg_recover_pending = 0;
static unsigned mtl4_fg_replaces = 0;
static int mtl4_fg_init_tried = 0;

static __strong id mtl4_pres_alloc[MTL4_PRES_RING];
static __strong id mtl4_pres_cb[MTL4_PRES_RING];
static dispatch_semaphore_t mtl4_pres_sem[MTL4_PRES_RING];
static id<MTLBuffer> mtl4_pres_ubuf[MTL4_PRES_RING];
static u64 mtl4_pres_idx = 0;

static __strong id mtl4_at_pres_v;
static __strong id mtl4_at_pres_f;
static __strong id mtl4_at_pres_c;

static id<MTLBuffer> mtl4_proj_res_map, mtl4_proj_res_cam;
static id<MTLTexture> mtl4_proj_res_d, mtl4_proj_res_m;

// `HAYT_MTL4_PRESENT_WHEN_DONE=1` (off unless set): a present goes to the display queue only when the frame it shows is
// done on the main queue.
//
// It used to be committed at once, behind a wait for the main queue's event. In every 4 s freeze looked at (15 in five
// logs, 20 to 23 Dec 2026, Apple M5 Pro, macOS 27) such a present stood waiting while the submission it waited for stood
// still inside MetalFX's temporal scaler. The present's wait ran out exactly 4.0 s after its commit, and the scaler then
// finished within 2 to 14 ms: each kept the other from going on. With the present held back there is no wait on the GPU
// for the scaler to meet. The event is still waited for there, so the order is the same; it has only happened already.
static int present_when_done(void)
{
    static int on = -1;
    if (on < 0) {
#ifdef HAYT_BRIDGE_CONFIG_VERSION
        if (g_bridge_cfg_set) {
            on = g_bridge_cfg.mtl4_present_when_done != 0 ? 1 : 0;
        } else
#endif
        {
            on = hayt_env_is_1("HAYT_MTL4_PRESENT_WHEN_DONE");
        }
        if (on) fprintf(stderr, "hayt_metal: presents wait for their frame before they go to the GPU (HAYT_MTL4_PRESENT_WHEN_DONE)\n");
    }
    return on;
}

// Runs `show` on a thread of its own once `ev` has reached `value`, one after the other in the order asked for. After
// `limit_s` seconds it runs all the same, as a present did before.
static void present_in_turn(id<MTLSharedEvent> ev, u64 value, int limit_s, void (^show)(void)) API_AVAILABLE(macos(12.0))
{
    static dispatch_queue_t line;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        line = dispatch_queue_create("hayt.present", dispatch_queue_attr_make_with_qos_class(
            DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, 0));
    });
    dispatch_async(line, ^{
        @autoreleasepool {
            if (ev) [ev waitUntilSignaledValue:value timeoutMS:(u64)limit_s * 1000ull];
            show();
        }
    });
}

static BOOL mtl4_fg_present_available(void)
{
    // The existing deferred-submit option can have not-yet-enqueued display work.
    // Keep its ordering independent of the drawable acquisition path.
    return mtl4_fx_is_ready && (mfx_fg_mtl4_ok || mfx_redstone_enabled) && !present_when_done();
}

// Presenting thread only: whether the settle step made the last frame's picture or pictures.
static BOOL fg_settled_last;
// HAYT_METALFX_FG_FACTOR=3: whether this frame has room for two made pictures. MetalFX makes the middle one only, so both
// come from the settle step (Apple families 9 and 10; the source of this measured it on family 10, an M5 Pro, only).
static BOOL mtl4_fg_thirds_now(void)
{
    if (!mtl4_fg_present_available() || !fg_settle_third_pso || fg_settle_mode() != 1) return NO;
    return fg_present_thirds_room(fg_settled_last, fg_ema_dt);
}

static id<MTLTexture> fg_later_out; // the second made picture, under submit_lock
static u64 fg_later_w, fg_later_h, fg_later_fmt, fg_later_usage;
static void fg_flow_release(void);
static void mtl4_fg_project_release(void)
{
    if (fg_later_out) { defer_unresident(fg_later_out); fg_later_out = nil; }
    fg_flow_release();
    if (mtl4_proj_res_map) { defer_unresident(mtl4_proj_res_map); mtl4_proj_res_map = nil; }
    if (mtl4_proj_res_cam) { defer_unresident(mtl4_proj_res_cam); mtl4_proj_res_cam = nil; }
    if (mtl4_proj_res_d) { defer_unresident(mtl4_proj_res_d); mtl4_proj_res_d = nil; }
    if (mtl4_proj_res_m) { defer_unresident(mtl4_proj_res_m); mtl4_proj_res_m = nil; }
}

static void mtl4_fg_project_sync_residency(void)
{
    if (mtl4_proj_res_map != fg_project_map) {
        if (mtl4_proj_res_map) defer_unresident(mtl4_proj_res_map);
        mtl4_proj_res_map = fg_project_map;
        if (mtl4_proj_res_map) make_resident(mtl4_proj_res_map);
    }
    if (mtl4_proj_res_cam != fg_project_camera) {
        if (mtl4_proj_res_cam) defer_unresident(mtl4_proj_res_cam);
        mtl4_proj_res_cam = fg_project_camera;
        if (mtl4_proj_res_cam) make_resident(mtl4_proj_res_cam);
    }
    if (mtl4_proj_res_d != fg_project_depth) {
        if (mtl4_proj_res_d) defer_unresident(mtl4_proj_res_d);
        mtl4_proj_res_d = fg_project_depth;
        if (mtl4_proj_res_d) make_resident(mtl4_proj_res_d);
    }
    if (mtl4_proj_res_m != fg_project_motion) {
        if (mtl4_proj_res_m) defer_unresident(mtl4_proj_res_m);
        mtl4_proj_res_m = fg_project_motion;
        if (mtl4_proj_res_m) make_resident(mtl4_proj_res_m);
    }
    residency_commit_dirty(NULL);
}

static __strong id mfx4_temporal;
static struct mfx_temporal_key mfx4_temporal_k;

static __strong id mfx4_spatial;
static struct mfx_spatial_key mfx4_spatial_k;

static __strong id fx4_scaler;
static id<MTLTexture> fx4_in, fx4_out;
static NSUInteger fx4_iw, fx4_ih, fx4_ow, fx4_oh;
static MTLPixelFormat fx4_ifmt, fx4_ofmt;
static int fx4_failed = 0;

static struct mfx_fg_entry mfx_fg4_cache[MFX_FG_CACHE_CAP];
static u64 mfx_fg4_use_clock = 0;

static int mtl4_fx_enabled(void)
{
    static int on = -1;
    if (on < 0) {
#ifdef HAYT_BRIDGE_CONFIG_VERSION
        if (g_bridge_cfg_set) {
            on = g_bridge_cfg.mtl4_fx != 0 ? 1 : 0;
        } else
#endif
        {
            on = hayt_env_unless_off("HAYT_MTL4_FX");
        }
    }
    return on && mtl4_fx_is_ready;
}

static void mtl4_detach_disp_residency(void)
{
    if (@available(macOS 26.0, *)) {
        if (mtl4_disp_queue) residency_detach_m4_queue((id<MTL4CommandQueue>)mtl4_disp_queue);
        if (mtl4_fg_queue) residency_detach_m4_queue((id<MTL4CommandQueue>)mtl4_fg_queue);
    }
}

static void mtl4_refresh_stuck_pres_slots(void)
{
    if (@available(macOS 26.0, *)) {
        int made_ubuf = 0;
        for (int i = 0; i < MTL4_PRES_RING; i++) {
            if (mtl4_pres_sem[i] && dispatch_semaphore_wait(mtl4_pres_sem[i], DISPATCH_TIME_NOW) == 0) {
                dispatch_semaphore_signal(mtl4_pres_sem[i]);
                continue;
            }
            id<MTL4CommandAllocator> na = [device newCommandAllocator];
            id<MTL4CommandBuffer> nc = [device newCommandBuffer];
            dispatch_semaphore_t ns = dispatch_semaphore_create(1);
            id<MTLBuffer> nu = [device newBufferWithLength:MTL4_PRES_UBUF_BYTES
                                                    options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
            if (na && nc && ns && nu) {
                if (mtl4_pres_sem[i] && mtl4_retired_queues) {
                    [mtl4_retired_queues addObject:mtl4_pres_sem[i]];
                }
                if (mtl4_pres_ubuf[i] && mtl4_retired_queues) {
                    [mtl4_retired_queues addObject:mtl4_pres_ubuf[i]];
                }
                make_resident(nu);
                mtl4_pres_alloc[i] = na;
                mtl4_pres_cb[i] = nc;
                mtl4_pres_sem[i] = ns;
                mtl4_pres_ubuf[i] = nu;
                made_ubuf = 1;
            }
        }
        if (made_ubuf) residency_commit_dirty(NULL);
    }
}

static void mtl4_fx_init(void)
{
    if (!device) return;
#ifdef HAYT_BRIDGE_CONFIG_VERSION
    if (g_bridge_cfg_set) {
        if (!g_bridge_cfg.mtl4_fx) return;
    } else
#endif
    {
        if (!hayt_env_unless_off("HAYT_MTL4_FX")) return;
    }
    if (@available(macOS 26.0, *)) {
        NSError *err = nil;
        MTL4CompilerDescriptor *cd = [MTL4CompilerDescriptor new];
        id<MTL4Compiler> comp = [device newCompilerWithDescriptor:cd error:&err];
        if (!comp) {
            fprintf(stderr, "hayt_metal: mtl4 fx compiler creation failed: %s\n",
                    err.localizedDescription.UTF8String ?: "?");
            return;
        }
        for (int i = 0; i < MTL4_PRES_RING; i++) {
            mtl4_pres_alloc[i] = [device newCommandAllocator];
            mtl4_pres_cb[i] = [device newCommandBuffer];
            mtl4_pres_sem[i] = dispatch_semaphore_create(1);
            mtl4_pres_ubuf[i] = [device newBufferWithLength:MTL4_PRES_UBUF_BYTES
                                                    options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
            if (!mtl4_pres_alloc[i] || !mtl4_pres_cb[i] || !mtl4_pres_sem[i] || !mtl4_pres_ubuf[i]) {
                fprintf(stderr, "hayt_metal: mtl4 present ring init failed at slot %d\n", i);
                return;
            }
            make_resident(mtl4_pres_ubuf[i]);
        }
        mtl4_at_pres_v = mtl4_make_arg_table(2, 0, 0, NO);
        mtl4_at_pres_f = mtl4_make_arg_table(4, 8, 0, NO);
        mtl4_at_pres_c = mtl4_make_arg_table(7, 9, 0, NO);
        if (!mtl4_at_pres_v || !mtl4_at_pres_f || !mtl4_at_pres_c) return;

        id<MTL4CommandQueue> dq4 = [device newMTL4CommandQueue];
        id<MTLFence> df4 = [device newFence];
        id<MTLSharedEvent> dev_disp_ev = [device newSharedEvent];
        if (!dq4 || !df4 || !dev_disp_ev) {
            fprintf(stderr, "hayt_metal: mtl4 display queue creation failed\n");
            return;
        }
        residency_attach_m4_queue(dq4);

        mtl4_fx_compiler = comp;
        mtl4_disp_queue = dq4;
        mtl4_detach_disp_residency_fn = mtl4_detach_disp_residency;
        mtl4_refresh_pres_ring_fn = mtl4_refresh_stuck_pres_slots;
        mtl4_disp_fence = df4;
        mtl4_disp_ev = dev_disp_ev;
        atomic_store_explicit(&mtl4_disp_val, 0, memory_order_release);
        mtl4_disp_fence_armed = 0;
        mtl4_disp_done_val = 0;
        mtl4_fg_queue = nil;
        mtl4_fg_ev = nil;
        atomic_store_explicit(&mtl4_fg_val, 0, memory_order_release);
        mtl4_fg_done_val = 0;
        mtl4_fg_init_tried = 0;
        mtl4_fx_is_ready = 1;
    }
}

static int mtl4_prewarm_want_fx4(void)
{
    return mtl4_cmd_active() && mtl4_fx_enabled() && mtl4_fx_compiler != nil;
}

static id mtl4_make_prewarm_temporal(id<MTLDevice> dev, MTLFXTemporalScalerDescriptor *desc)
{
    if (@available(macOS 26.0, *)) {
        if (!dev || !desc || !mtl4_fx_compiler) return nil;
        if (![MTLFXTemporalScalerDescriptor supportsMetal4FX:dev]) return nil;
        return [desc newTemporalScalerWithDevice:dev compiler:(id<MTL4Compiler>)mtl4_fx_compiler];
    }
    return nil;
}

static id<MTLSharedEvent> mtl4_ensure_fg_event_locked(void) API_AVAILABLE(macos(26.0))
{
    if (!mtl4_fg_ev) {
        mtl4_fg_ev = [device newSharedEvent];
        atomic_store_explicit(&mtl4_fg_val, 0, memory_order_release);
        mtl4_fg_done_val = 0;
    }
    return mtl4_fg_ev;
}

static id<MTL4CommandQueue> mtl4_ensure_fg_queue_locked(void) API_AVAILABLE(macos(26.0))
{
    if (!mtl4_fg_async_q_on()) return nil;
    if (mtl4_fg_queue) return (id<MTL4CommandQueue>)mtl4_fg_queue;
    if (mtl4_fg_init_tried) return nil;
    mtl4_fg_init_tried = 1;
    id<MTL4CommandQueue> fgq = [device newMTL4CommandQueue];
    id<MTLSharedEvent> fgev = mtl4_ensure_fg_event_locked();
    if (fgq && fgev) {
        residency_attach_m4_queue(fgq);
        mtl4_fg_queue = fgq;
        fprintf(stderr, "hayt_metal: mtl4 async FG queue active (lazy init)\n");
        return fgq;
    }
    fprintf(stderr, "hayt_metal: mtl4 async FG queue creation failed; keeping FG on main queue\n");
    return nil;
}

static void mtl4_note_fg_fault_gen(const char *where, u64 serial, uint32_t fgen, NSError *err) API_AVAILABLE(macos(26.0))
{
    if (!err) return;
    uint32_t cur_gen = atomic_load_explicit(&mtl4_fg_gen, memory_order_acquire);
    if (fgen != 0 && fgen < cur_gen) return;
    uint32_t arm_gen = fgen ? fgen : cur_gen;
    long code = (long)err.code;
    long iogpu = mtl4_iogpu_err_code(err, 0);
    if (iogpu == 5) return;
    fg_present_stop(NO);
    u64 logged = atomic_fetch_add(&mtl4_fault_logged, 1);
    if (logged < 16) {
        say_memory("a Metal 4 GPU error");
        fprintf(stderr, "hayt_metal: mtl4 %s serial %llu failed: domain=%s code=%ld iogpu=%ld (%s)\n",
                where ?: "?", serial, err.domain.UTF8String ?: "?", code, iogpu,
                err.localizedDescription.UTF8String ?: "?");
    }
    int fatal = (code == (long)MTL4CommandQueueErrorAccessRevoked || iogpu == 4 || iogpu == 11);
    int is_timeout = (code == (long)MTL4CommandQueueErrorTimeout || iogpu == 2 || iogpu == 3);
    if ((fatal || is_timeout) && mtl4_queue_recovery_on()) {
        mtl4_arm_recover(&mtl4_fg_recover_pending, arm_gen, fatal ? 2u : 1u);
    }
}

static void mtl4_check_fg_queue_health_locked(void) API_AVAILABLE(macos(26.0))
{
    int fp = mtl4_take_recover(&mtl4_fg_recover_pending,
                               atomic_load_explicit(&mtl4_fg_gen, memory_order_acquire));
    if (fp <= 0 || !mtl4_queue_recovery_on()) return;
    fg_present_stop(NO);
    if (mtl4_fg_replaces >= MTL4_MAX_QUEUE_REPLACES) {
        fprintf(stderr,
                "hayt_metal: mtl4 async FG queue recovery limit (%u) reached; falling back to main queue\n",
                (unsigned)MTL4_MAX_QUEUE_REPLACES);
        u64 fv = atomic_load_explicit(&mtl4_fg_val, memory_order_acquire);
        if (fp >= 2 && mtl4_fg_ev && fv > mtl4_fg_ev.signaledValue) {
            mtl4_fg_ev.signaledValue = fv;
        }
        if (mtl4_fg_queue && mtl4_retired_queues) [mtl4_retired_queues addObject:mtl4_fg_queue];
        mtl4_fg_queue = nil;
        mtl4_fg_done_val = 0;
        return;
    }
    id<MTL4CommandQueue> new_fgq = [device newMTL4CommandQueue];
    if (!new_fgq) {
        fprintf(stderr, "hayt_metal: mtl4 failed to recreate async FG queue; falling back to main queue\n");
        u64 fv = atomic_load_explicit(&mtl4_fg_val, memory_order_acquire);
        if (fp >= 2 && mtl4_fg_ev && fv > mtl4_fg_ev.signaledValue) {
            mtl4_fg_ev.signaledValue = fv;
        }
        if (mtl4_fg_queue && mtl4_retired_queues) [mtl4_retired_queues addObject:mtl4_fg_queue];
        mtl4_fg_queue = nil;
        mtl4_fg_done_val = 0;
        return;
    }
    residency_attach_m4_queue(new_fgq);
    u64 fv = atomic_load_explicit(&mtl4_fg_val, memory_order_acquire);
    if (fp >= 2 && mtl4_fg_ev && fv > mtl4_fg_ev.signaledValue) {
        mtl4_fg_ev.signaledValue = fv;
    }
    if (mtl4_fg_queue && mtl4_retired_queues) [mtl4_retired_queues addObject:mtl4_fg_queue];
    mtl4_fg_queue = new_fgq;
    mtl4_fg_done_val = 0;
    atomic_fetch_add_explicit(&mtl4_fg_gen, 1, memory_order_acq_rel);
    atomic_store_explicit(&mtl4_fg_recover_pending, 0, memory_order_release);
    unsigned rep_num = ++mtl4_fg_replaces;
    fprintf(stderr, "hayt_metal: mtl4 replaced async FG queue (attempt %u/%u)\n",
            rep_num, (unsigned)MTL4_MAX_QUEUE_REPLACES);
}

static id mtl4_get_temporal_scaler(
    struct mfx_temporal_key want, NSMutableArray **cb_retain, int *just_created) API_AVAILABLE(macos(26.0))
{
    if (!mtl4_fx_is_ready || !mtl4_fx_compiler) return nil;
    if (![MTLFXTemporalScalerDescriptor supportsMetal4FX:device]) return nil;
    if (mfx4_temporal && memcmp(&mfx4_temporal_k, &want, sizeof(want)) == 0) {
        if (just_created) *just_created = 0;
        return mfx4_temporal;
    }
    if (mfx4_temporal) {
        if (!*cb_retain) *cb_retain = [NSMutableArray new];
        [*cb_retain addObject:mfx4_temporal];
        mfx4_temporal = nil;
    }
    id<MTL4FXTemporalScaler> s4 = (id<MTL4FXTemporalScaler>)mfx_take_prewarmed4(want);
    if (!s4) {
        MTLFXTemporalScalerDescriptor *md = mfx_descriptor(want);
        s4 = [md newTemporalScalerWithDevice:device compiler:(id<MTL4Compiler>)mtl4_fx_compiler];
    }
    if (s4) {
        mfx4_temporal = s4;
        mfx4_temporal_k = want;
        if (just_created) *just_created = 1;
        mfx_remember(want);
        fprintf(stderr, "hayt_metal: MetalFX 4 temporal scaler created %lux%lu -> %lux%lu (cfmt=%lu dfmt=%lu mfmt=%lu rfmt=%lu)\n",
                (unsigned long)want.in_w, (unsigned long)want.in_h,
                (unsigned long)want.out_w, (unsigned long)want.out_h,
                (unsigned long)want.color_fmt, (unsigned long)want.depth_fmt,
                (unsigned long)want.motion_fmt, (unsigned long)want.reactive_fmt);
    } else {
        fprintf(stderr, "hayt_metal: MetalFX 4 temporal scaler unsupported for %lux%lu -> %lux%lu; falling back\n",
                (unsigned long)want.in_w, (unsigned long)want.in_h,
                (unsigned long)want.out_w, (unsigned long)want.out_h);
    }
    return s4;
}

static id mtl4_get_spatial_scaler(
    struct mfx_spatial_key want, NSMutableArray **cb_retain) API_AVAILABLE(macos(26.0))
{
    if (!mtl4_fx_is_ready || !mtl4_fx_compiler) return nil;
    if (![MTLFXSpatialScalerDescriptor supportsMetal4FX:device]) return nil;
    if (mfx4_spatial && memcmp(&mfx4_spatial_k, &want, sizeof(want)) == 0) return mfx4_spatial;
    if (mfx4_spatial) {
        if (!*cb_retain) *cb_retain = [NSMutableArray new];
        [*cb_retain addObject:mfx4_spatial];
        mfx4_spatial = nil;
    }
    MTLFXSpatialScalerDescriptor *sd = [MTLFXSpatialScalerDescriptor new];
    sd.colorTextureFormat = want.color_fmt;
    sd.outputTextureFormat = MTLPixelFormatRGBA16Float;
    sd.inputWidth = want.in_w;
    sd.inputHeight = want.in_h;
    sd.outputWidth = want.out_w;
    sd.outputHeight = want.out_h;
    sd.colorProcessingMode = want.mode;
    id<MTL4FXSpatialScaler> s4 = [sd newSpatialScalerWithDevice:device compiler:(id<MTL4Compiler>)mtl4_fx_compiler];
    if (s4) {
        mfx4_spatial = s4;
        mfx4_spatial_k = want;
        fprintf(stderr, "hayt_metal: MetalFX 4 spatial scaler created %lux%lu -> %lux%lu\n",
                (unsigned long)want.in_w, (unsigned long)want.in_h,
                (unsigned long)want.out_w, (unsigned long)want.out_h);
    }
    return s4;
}

static id<MTLTexture> mtl4_fx4_prepare(
    id<MTLTexture> plane, MTLPixelFormat format, NSUInteger width, NSUInteger height,
    NSMutableArray **cb_retain) API_AVAILABLE(macos(26.0))
{
    if (fx4_failed || !mtl4_fx_is_ready || !mtl4_fx_compiler || plane.width > width || plane.height > height) return nil;
    if (fx4_scaler && fx4_iw == plane.width && fx4_ih == plane.height && fx4_ow == width && fx4_oh == height
        && fx4_ifmt == plane.pixelFormat && fx4_ofmt == format)
        return fx4_out;
    if (fx4_scaler || fx4_in || fx4_out) {
        if (!*cb_retain) *cb_retain = [NSMutableArray new];
        if (fx4_scaler) [*cb_retain addObject:fx4_scaler];
        if (fx4_in) { defer_unresident(fx4_in); [*cb_retain addObject:fx4_in]; }
        if (fx4_out) { defer_unresident(fx4_out); [*cb_retain addObject:fx4_out]; }
        fx4_scaler = nil; fx4_in = nil; fx4_out = nil;
    }
    if (![MTLFXSpatialScalerDescriptor supportsMetal4FX:device]) { fx4_failed = 1; return nil; }
    MTLFXSpatialScalerDescriptor *d = [MTLFXSpatialScalerDescriptor new];
    d.inputWidth = plane.width; d.inputHeight = plane.height;
    d.outputWidth = width; d.outputHeight = height;
    d.colorTextureFormat = plane.pixelFormat; d.outputTextureFormat = format;
    d.colorProcessingMode = MTLFXSpatialScalerColorProcessingModePerceptual;
    id<MTL4FXSpatialScaler> s = [d newSpatialScalerWithDevice:device compiler:(id<MTL4Compiler>)mtl4_fx_compiler];
    if (!s) { fx4_failed = 1; return nil; }
    MTLTextureDescriptor *ti = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:plane.pixelFormat
                                                                                  width:plane.width height:plane.height mipmapped:NO];
    ti.storageMode = MTLStorageModePrivate;
    ti.hazardTrackingMode = MTLHazardTrackingModeUntracked;
    ti.usage = s.colorTextureUsage | MTLTextureUsageShaderRead;
    MTLTextureDescriptor *to = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
                                                                                  width:width height:height mipmapped:NO];
    to.storageMode = MTLStorageModePrivate;
    to.hazardTrackingMode = MTLHazardTrackingModeUntracked;
    to.usage = s.outputTextureUsage | MTLTextureUsageShaderRead;
    fx4_in = [device newTextureWithDescriptor:ti];
    fx4_out = [device newTextureWithDescriptor:to];
    if (!fx4_in || !fx4_out) { fx4_failed = 1; fx4_in = nil; fx4_out = nil; return nil; }
    make_resident(fx4_in);
    make_resident(fx4_out);
    fx4_scaler = s;
    fx4_iw = plane.width; fx4_ih = plane.height;
    fx4_ow = width; fx4_oh = height;
    fx4_ifmt = plane.pixelFormat; fx4_ofmt = format;
    return fx4_out;
}

static int mtl4_fg_link_scaler_on(void)
{
    static int v = -1;
    if (v < 0) {
        v = (hayt_env_is_1("HAYT_METALFX_FG_LINK_SCALER")) ? 1 : 0;
    }
    return v;
}

static int mtl4_fg_internal_prev_on(void)
{
    static int v = -1;
    if (v < 0) {
        v = (hayt_env_is_1("HAYT_METALFX_FG_INTERNAL_PREV")) ? 1 : 0;
    }
    return v;
}

static struct {
    uintptr_t scaler_ptr;
    int internal_prev;
    int eff_internal_prev;
} mfx_fg4_extra[MFX_FG_CACHE_CAP];

static id mtl4_get_frame_interpolator(
    MTLPixelFormat color_fmt, MTLPixelFormat depth_fmt, MTLPixelFormat motion_fmt,
    MTLPixelFormat ui_fmt, MTLPixelFormat output_fmt,
    NSUInteger in_w, NSUInteger in_h, NSUInteger out_w, NSUInteger out_h,
    id<MTLFXFrameInterpolatableScaler> link_scaler, int internal_prev,
    int *used_internal_prev) API_AVAILABLE(macos(26.0))
{
    if (used_internal_prev) *used_internal_prev = 0;
    if (!mtl4_fx_is_ready || !mtl4_fx_compiler || !mfx_fg_mtl4_ok || !in_w || !in_h || !out_w || !out_h) return nil;
    uintptr_t sptr = (uintptr_t)(__bridge void *)link_scaler;
    int victim = 0;
    u64 oldest = ~0ull;
    for (int i = 0; i < MFX_FG_CACHE_CAP; i++) {
        struct mfx_fg_entry *e = &mfx_fg4_cache[i];
        if (e->used && e->color_fmt == (u64)color_fmt && e->depth_fmt == (u64)depth_fmt
            && e->motion_fmt == (u64)motion_fmt && e->ui_fmt == (u64)ui_fmt
            && e->output_fmt == (u64)output_fmt
            && e->in_w == (u64)in_w && e->in_h == (u64)in_h
            && e->out_w == (u64)out_w && e->out_h == (u64)out_h
            && mfx_fg4_extra[i].scaler_ptr == sptr
            && mfx_fg4_extra[i].internal_prev == internal_prev) {
            e->last_use = ++mfx_fg4_use_clock;
            if (used_internal_prev) *used_internal_prev = mfx_fg4_extra[i].eff_internal_prev;
            return e->failed ? nil : e->interp;
        }
        if (!e->used) { victim = i; oldest = 0; }
        else if (e->last_use < oldest) { oldest = e->last_use; victim = i; }
    }
    MTLFXFrameInterpolatorDescriptor *d = [MTLFXFrameInterpolatorDescriptor new];
    d.colorTextureFormat = color_fmt;
    d.outputTextureFormat = output_fmt;
    d.depthTextureFormat = depth_fmt;
    d.motionTextureFormat = motion_fmt;
    if (ui_fmt != MTLPixelFormatInvalid) d.uiTextureFormat = ui_fmt;
    d.inputWidth = in_w;
    d.inputHeight = in_h;
    d.outputWidth = out_w;
    d.outputHeight = out_h;
    if (link_scaler) d.scaler = link_scaler;
    int eff_int = 0;
    if (internal_prev) {
        if (@available(macOS 27.0, *)) {
            if ([d respondsToSelector:@selector(setRequiresPrevColorTexture:)]) {
                ((void (*)(id, SEL, BOOL))objc_msgSend)(d, @selector(setRequiresPrevColorTexture:), NO);
                eff_int = 1;
            }
        }
    }
    id<MTL4FXFrameInterpolator> fg4 = [d newFrameInterpolatorWithDevice:device compiler:(id<MTL4Compiler>)mtl4_fx_compiler];
    if (!fg4 && (link_scaler || eff_int)) {
        static dispatch_once_t opt_fb_once;
        dispatch_once(&opt_fb_once, ^{
            fprintf(stderr, "hayt_metal: MTL4FXFrameInterpolator opt-in (scaler=%d, internal_prev=%d) fell back to standard descriptor\n",
                    link_scaler != nil, eff_int);
        });
        d.scaler = nil;
        if (eff_int) {
            if (@available(macOS 27.0, *)) {
                if ([d respondsToSelector:@selector(setRequiresPrevColorTexture:)])
                    ((void (*)(id, SEL, BOOL))objc_msgSend)(d, @selector(setRequiresPrevColorTexture:), YES);
            }
            eff_int = 0;
        }
        fg4 = [d newFrameInterpolatorWithDevice:device compiler:(id<MTL4Compiler>)mtl4_fx_compiler];
    }
    struct mfx_fg_entry *slot = &mfx_fg4_cache[victim];
    slot->used = 1;
    slot->failed = (fg4 == nil) ? 1 : 0;
    slot->color_fmt = (u64)color_fmt;
    slot->depth_fmt = (u64)depth_fmt;
    slot->motion_fmt = (u64)motion_fmt;
    slot->ui_fmt = (u64)ui_fmt;
    slot->output_fmt = (u64)output_fmt;
    slot->in_w = (u64)in_w;
    slot->in_h = (u64)in_h;
    slot->out_w = (u64)out_w;
    slot->out_h = (u64)out_h;
    slot->last_use = ++mfx_fg4_use_clock;
    slot->interp = fg4;
    mfx_fg4_extra[victim].scaler_ptr = sptr;
    mfx_fg4_extra[victim].internal_prev = internal_prev;
    mfx_fg4_extra[victim].eff_internal_prev = fg4 ? eff_int : 0;
    if (used_internal_prev) *used_internal_prev = mfx_fg4_extra[victim].eff_internal_prev;
    if (!fg4) {
        fprintf(stderr, "hayt_metal: MTL4FXFrameInterpolator creation failed (%lux%lu c=%lu d=%lu mv=%lu ui=%lu -> %lux%lu o=%lu)\n",
                (unsigned long)in_w, (unsigned long)in_h, (unsigned long)color_fmt,
                (unsigned long)depth_fmt, (unsigned long)motion_fmt, (unsigned long)ui_fmt,
                (unsigned long)out_w, (unsigned long)out_h, (unsigned long)output_fmt);
    }
    return fg4;
}

static inline uint64_t mtl4_pres_push(
    id<MTLBuffer> ubuf, size_t *used, const void *bytes, size_t len,
    NSMutableArray *retain, NSMutableArray **unres)
{
    if (!bytes || !len) return ubuf ? ubuf.gpuAddress : 0;
    size_t aligned = (len + 15u) & ~(size_t)15u;
    if (ubuf && *used + aligned <= ubuf.length) {
        size_t off = *used;
        memcpy((uint8_t *)ubuf.contents + off, bytes, len);
        *used = off + aligned;
        return ubuf.gpuAddress + (uint64_t)off;
    }
    size_t alloc_len = aligned < 256u ? 256u : aligned;
    id<MTLBuffer> tmp = [device newBufferWithLength:alloc_len
                                            options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
    if (!tmp) return 0;
    memcpy(tmp.contents, bytes, len);
    make_resident(tmp);
    if (retain) [retain addObject:tmp];
    if (unres) {
        if (!*unres) *unres = [NSMutableArray new];
        [*unres addObject:tmp];
    }
    return tmp.gpuAddress;
}

static void mtl4_draw_panels(
    id<MTL4RenderCommandEncoder> renc, id<MTL4ArgumentTable> at_v, id<MTL4ArgumentTable> at_f,
    id<MTLBuffer> ubuf, size_t *uused, MTLViewport viewport,
    NSMutableArray *retain, NSMutableArray **unres) API_AVAILABLE(macos(26.0))
{
    if (!panel_pipeline) return;
    id<MTLTexture> snap[PANELS];
    u64 pplace[PANELS], pinset[PANELS];
    int shown = 0;
    os_unfair_lock_lock(&panel_lock);
    shown = panels_shown;
    if (shown) {
        for (int i = 0; i < PANELS; i++) {
            snap[i] = panel_tex[i];
            pplace[i] = panel_place[i];
            pinset[i] = panel_inset[i];
        }
    }
    os_unfair_lock_unlock(&panel_lock);
    if (!shown && !rt_view_tex) return;
    for (int i = 0; i <= PANELS; i++) {
        id<MTLTexture> t = i < PANELS ? (shown ? snap[i] : nil) : rt_view_tex;
        if (!t) continue;
        if (retain) [retain addObject:t];
        float tw = (float)viewport.width, th = (float)viewport.height;
        float w = (float)t.width, h = (float)t.height;
        float inset = i < PANELS ? (float)pinset[i] : 16.0f;
        struct fps_hud_uniform u;
        memset(&u, 0, sizeof(u));
        u64 place = i < PANELS ? pplace[i] : 1;
        u.rect[0] = place == 1 ? inset : floorf((tw - w) * 0.5f);
        u.rect[1] = place == 0 ? floorf((th - h) * 0.5f) : inset;
        u.rect[2] = w;
        u.rect[3] = h;
        u.inv_target[0] = tw > 0.0f ? 1.0f / tw : 0.0f;
        u.inv_target[1] = th > 0.0f ? 1.0f / th : 0.0f;
        uint64_t ua = mtl4_pres_push(ubuf, uused, &u, sizeof(u), retain, unres);
        if (!ua) continue;
        [renc setRenderPipelineState:panel_pipeline];
        [at_v setAddress:ua atIndex:0];
        [at_f setTexture:t.gpuResourceID atIndex:0];
        [renc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
    }
}

static int fg_pass_capture_mtl4(
    id<MTLTexture> color, id<MTL4CommandQueue> q4, u64 frame_id) API_AVAILABLE(macos(26.0))
{
    struct fg_pass_targets *t = fg_temporal_seen ? NULL : fg_pass_find_targets(color);
    if (!t || !t->depth || !t->motion) return 0;
    id<MTLComputePipelineState> spso = mfx_fg_snap_pipeline(0);
    if (!spso) return 0;

    NSUInteger w = t->width, h = t->height;
    NSMutableArray *cap_retain = [NSMutableArray new];
    id<MTLTexture> snap_d = mfx_ensure_private_tex(
        &fg_depth_r32f, &fg_depth_w, &fg_depth_h, &fg_depth_fmt, &fg_depth_usage,
        w, h, MTLPixelFormatR32Float, MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite, cap_retain);
    id<MTLTexture> snap_m = mfx_ensure_private_tex(
        &fg_motion_snap, &fg_mv_w, &fg_mv_h, &fg_mv_fmt, &fg_mv_usage,
        w, h, t->motion.pixelFormat, MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite, cap_retain);
    if (!snap_d || !snap_m) return 0;

    int cap_slot = (int)(mtl4_pres_idx++ & (MTL4_PRES_RING - 1));
    if (!mtl4_wait_sem(mtl4_pres_sem[cap_slot], "present_fg_pass_cap")) return 0;

    residency_commit_dirty(NULL);

    int ov = fg_pass_reverse_z_override();
    int rev = (ov >= 0) ? ov : (t->depth_reversed == 1 ? 1 : 0);
    float smv_sx = fg_mv_scale_custom ? fg_mv_sx : 1.0f;
    float smv_sy = fg_mv_scale_custom ? fg_mv_sy : 1.0f;
    struct fg_snap_args sa = {
        (uint32_t)w, (uint32_t)h, smv_sx, smv_sy, (uint32_t)(rev ? 1u : 0u),
        fg_pass_clean_mode(),
    };

    id<MTL4CommandAllocator> calloc4 = (id<MTL4CommandAllocator>)mtl4_pres_alloc[cap_slot];
    id<MTL4CommandBuffer> cb_cap4 = (id<MTL4CommandBuffer>)mtl4_pres_cb[cap_slot];
    id<MTLBuffer> cubuf = mtl4_pres_ubuf[cap_slot];
    id<MTL4ArgumentTable> at_c = (id<MTL4ArgumentTable>)mtl4_at_pres_c;
    size_t cuused = 0;

    [calloc4 reset];
    [cb_cap4 beginCommandBufferWithAllocator:calloc4];

    id<MTL4ComputeCommandEncoder> ce = [cb_cap4 computeCommandEncoder];
    if (!ce) {
        [cb_cap4 endCommandBuffer];
        dispatch_semaphore_signal(mtl4_pres_sem[cap_slot]);
        return 0;
    }
    [ce waitForFence:mtl4_fence beforeEncoderStages:MTLStageDispatch];
    if (mtl4_rfence_armed) [ce waitForFence:mtl4_rfence beforeEncoderStages:MTLStageDispatch];
    if (mtl4_need_queue_bar || atomic_exchange(&mtl4_post_fault_bar, 0)) {
        [ce barrierAfterQueueStages:MTLStageAll beforeStages:MTLStageDispatch
                  visibilityOptions:MTL4VisibilityOptionDevice | MTL4VisibilityOptionResourceAlias];
        mtl4_need_queue_bar = 0;
    }
    [ce setArgumentTable:at_c];
    [ce setComputePipelineState:spso];
    [at_c setTexture:t->depth.gpuResourceID atIndex:0];
    [at_c setTexture:t->motion.gpuResourceID atIndex:1];
    [at_c setTexture:snap_d.gpuResourceID atIndex:2];
    [at_c setTexture:snap_m.gpuResourceID atIndex:3];
    NSMutableArray *cap_unres = nil;
    [at_c setAddress:mtl4_pres_push(cubuf, &cuused, &sa, sizeof(sa), cap_retain, &cap_unres) atIndex:0];
    [ce dispatchThreadgroups:MTLSizeMake((w + 15) / 16, (h + 15) / 16, 1)
       threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    int has_risk = 0;
    __strong id<MTLBuffer> risk_buf = nil;
    size_t risk_off = 0;
    if (fg_project_enabled && !fg_project_failed && fg_risk_pso) {
        [ce barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch
                     visibilityOptions:MTL4VisibilityOptionDevice];
        uint32_t zero_risk = 0;
        float rscale[2] = { sa.mv_sx, sa.mv_sy };
        size_t pre_off = cuused;
        uint64_t rbuf_addr = mtl4_pres_push(cubuf, &cuused, &zero_risk, sizeof(zero_risk), cap_retain, &cap_unres);
        if (rbuf_addr && rbuf_addr == cubuf.gpuAddress + (uint64_t)pre_off) {
            risk_buf = cubuf;
            risk_off = pre_off;
        } else if (rbuf_addr && cap_unres.count) {
            risk_buf = (id<MTLBuffer>)cap_unres.lastObject;
            risk_off = 0;
        }
        uint64_t rscale_addr = mtl4_pres_push(cubuf, &cuused, rscale, sizeof(rscale), cap_retain, &cap_unres);
        if (risk_buf && rscale_addr) {
            [ce setComputePipelineState:fg_risk_pso];
            [at_c setTexture:snap_m.gpuResourceID atIndex:0];
            [at_c setAddress:rscale_addr atIndex:0];
            [at_c setAddress:rbuf_addr atIndex:1];
            [ce dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            has_risk = 1;
        } else {
            fg_motion_result(YES);
        }
    }
    [ce updateFence:rl_next(&mtl4_fence, 0) afterEncoderStages:MTLStageDispatch];
    [ce endEncoding];
    [cb_cap4 endCommandBuffer];
    mtl4_rfence_armed = 0;
    mtl4_last_was_render = 0;
    rl_adjacent = 0;

    [cap_retain addObject:t->depth];
    [cap_retain addObject:t->motion];
    [cap_retain addObject:snap_d];
    [cap_retain addObject:snap_m];
    dispatch_semaphore_t csem = mtl4_pres_sem[cap_slot];
    MTL4CommitOptions *copts = [MTL4CommitOptions new];
    u64 al_cap = 0;
    AL_PART_M4(al_cap, copts);
    uint32_t cap_qgen = atomic_load_explicit(&mtl4_queue_gen, memory_order_relaxed);
    [copts addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
        (void)cap_retain;
        if (cap_unres) { for (id<MTLAllocation> al in cap_unres) unresident(al); }
        if (fb.error) {
            if (error_word) atomic_fetch_add(error_word, 1);
            mtl4_note_fault_gen("present_fg_pass_cap", frame_id, cap_qgen, fb.error);
        }
        if (has_risk) {
            BOOL ok = fb.error == nil && risk_buf;
            fg_motion_word(ok, ok ? *(const uint32_t *)((const uint8_t *)risk_buf.contents + risk_off) : 0);
        }
        dispatch_semaphore_signal(csem);
    }];
    if (mtl4_fg_done_val > 0 && mtl4_fg_ev) {
        if (mtl4_fg_ev.signaledValue < mtl4_fg_done_val) {
            hg_wait(q4, mtl4_fg_ev, mtl4_fg_done_val);
        }
        mtl4_fg_done_val = 0;
    }
    hg_hand(q4, cb_cap4, copts);
    mtl4_last_on_m3 = 0;

    fg_pass_populate_snap_meta(t, rev);
    fg_pass_log_once("m4-present", t->depth, t->motion, rev, smv_sx, smv_sy, sa.clean);
    return 1;
}

#include "fg-settle.h"
#include "fg-scene.h"

// Whether anybody asks how fast the picture moves: the fast gate does, the settle step takes fast motion too (`risky` below).
static BOOL fg_risk_wanted(void) { return fg_fast_gate_on() || !(fg_settle_mode() == 1 && fg_settle_now()); }

// With `second` (the settle step only) `dst` is the picture at one third of the way and that one the picture at two thirds;
// else `dst` is the middle one.
static BOOL fg_project_encode_mtl4(
    id<MTL4CommandBuffer> cb_fg4, id<MTL4ArgumentTable> at_c, id<MTLBuffer> ubuf, size_t *uused,
    id<MTLTexture> current, id<MTLTexture> previous, id<MTLTexture> ui, id<MTLTexture> dst,
    id<MTLTexture> depth, id<MTLTexture> mv, float sx, float sy, float fov, BOOL reverse,
    BOOL reset, NSMutableArray *fg_retain, int fg_async, BOOL settle, BOOL unsplit, BOOL layered,
    id<MTLTexture> second) API_AVAILABLE(macos(26.0))
{
    BOOL valid = fg_project_ready && !reset;
    fg_project_ready = NO;
    NSUInteger w = depth.width, h = depth.height, outW = dst.width, outH = dst.height;
    MTLPixelFormat fmt = dst ? dst.pixelFormat : MTLPixelFormatInvalid;
    if (!fg_project_color_format(fmt)) return NO;
    MTLTextureUsage read = MTLTextureUsageShaderRead;
    if (!cb_fg4 || !at_c || !ubuf || !isfinite(fov) || fov < 5.0f || fov > 150.0f
        || !fg_project_size(w, h, outW, outH)
        || !isfinite(sx) || !isfinite(sy) || fabsf(sx) > w || fabsf(sy) > h || !sx || !sy
        || previous == current || previous == dst || dst == current || dst == ui || ui == current
        || previous == ui || !fg_project_match(current, fmt, outW, outH, read)
        || !fg_project_match(previous, fmt, outW, outH, read)
        || !fg_project_match(ui, fmt, outW, outH, read)
        || !fg_project_match(dst, fmt, outW, outH, read | MTLTextureUsageShaderWrite)
        || !fg_project_match(depth, MTLPixelFormatR32Float, w, h, read)
        || (mv.pixelFormat != MTLPixelFormatRG16Float && mv.pixelFormat != MTLPixelFormatRG32Float)
        || !fg_project_match(mv, mv.pixelFormat, w, h, read)
        || (second && (!settle || second == dst || second == current || second == previous || second == ui
                       || !fg_project_match(second, fmt, outW, outH, read | MTLTextureUsageShaderWrite))))
        return NO;
    if (!fg_project_init(device, depth, mv) || (settle && !fg_flow_init(outW, outH, w * h))) return NO;
    if (second && !fg_settle_third_pso) return NO;
    mtl4_fg_project_sync_residency();

    valid = valid && fg_project_previous.w == w && fg_project_previous.h == h
        && fg_project_previous.outW == outW && fg_project_previous.outH == outH
        && fg_project_previous.reverse == (uint32_t)reverse && fg_project_previous.sx == sx
        && fg_project_previous.sy == sy;
    float focal = 0.5f * h / tanf(fov * (float)(M_PI / 360.0));
    if (fabsf(focal - fg_project_previous.f) > 0.05f * focal || (!settle && fg_project_no_depth)) valid = NO;
    FGProjectParams args = {
        (uint32_t)w, (uint32_t)h, (uint32_t)outW, (uint32_t)outH,
        sx, sy, (uint32_t)reverse, (valid ? 1u : 0u) | (settle ? 2u : 0u),
        focal, 1.0f / focal, (float)(outW * h) / (float)(outH * w), second ? 1.0f / 6.0f : 0.0f
    };

    id<MTL4ComputeCommandEncoder> ce = [cb_fg4 computeCommandEncoder];
    if (!ce) return NO;
    if (!fg_async) {
        [ce waitForFence:mtl4_fence beforeEncoderStages:(MTLStageBlit | MTLStageDispatch)];
        if (mtl4_rfence_armed) [ce waitForFence:mtl4_rfence beforeEncoderStages:(MTLStageBlit | MTLStageDispatch)];
        if (mtl4_need_queue_bar || atomic_exchange(&mtl4_post_fault_bar, 0)) {
            [ce barrierAfterQueueStages:MTLStageAll beforeStages:(MTLStageBlit | MTLStageDispatch)
                      visibilityOptions:MTL4VisibilityOptionDevice | MTL4VisibilityOptionResourceAlias];
            mtl4_need_queue_bar = 0;
        }
    } else {
        [ce barrierAfterQueueStages:MTLStageAll beforeStages:(MTLStageBlit | MTLStageDispatch)
                  visibilityOptions:MTL4VisibilityOptionDevice];
    }
    [ce fillBuffer:fg_project_map range:NSMakeRange(0, w * h * (settle ? 4 : 8)) value:0];
    [ce barrierAfterEncoderStages:MTLStageBlit beforeEncoderStages:MTLStageDispatch
                visibilityOptions:MTL4VisibilityOptionDevice];
    [ce setArgumentTable:at_c];
    const uint64_t numbers = mtl4_pres_push(ubuf, uused, &args, sizeof(args), fg_retain, NULL);
    MTLSize shape = MTLSizeMake(16, 8, 1);
    void (^bind)(void) = ^{
        [at_c setTexture:depth.gpuResourceID atIndex:0];
        [at_c setTexture:mv.gpuResourceID atIndex:1];
        [at_c setTexture:(valid && !fg_project_no_depth ? fg_project_depth : depth).gpuResourceID atIndex:6];
        [at_c setTexture:(valid ? fg_project_motion : mv).gpuResourceID atIndex:7];
        [at_c setAddress:fg_project_map.gpuAddress atIndex:0];
        [at_c setAddress:numbers atIndex:1];
        [at_c setAddress:fg_project_camera.gpuAddress atIndex:2];
    };
    void (^camera)(void) = ^{
        [ce setComputePipelineState:fg_camera_pso];
        bind();
        [ce dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    };
    void (^land)(void) = ^{
        [ce setComputePipelineState:fg_project_pso];
        bind();
        [ce dispatchThreads:MTLSizeMake(w, h, 1) threadsPerThreadgroup:shape];
    };
    if (settle) {
        float to[2] = { sx, sy };
        u64 to_addr = mtl4_pres_push(ubuf, uused, to, sizeof(to), fg_retain, NULL);
        const float back = 0.5f + args.shift;
        u64 back_addr = mtl4_pres_push(ubuf, uused, &back, sizeof(back), fg_retain, NULL);
        void (^around)(void) = ^{
            [ce setComputePipelineState:fg_around_pso];
            bind();
            [at_c setAddress:fg_flow_around.gpuAddress atIndex:3];
            [ce dispatchThreads:MTLSizeMake(w, h, 1) threadsPerThreadgroup:shape];
        };
        void (^const beside[FG_BESIDE])(void) = { camera, land, around };
        fg_flow_encode(ce, at_c, current, previous, mv, to_addr, back_addr, beside);
        bind();
        [at_c setAddress:fg_flow_around.gpuAddress atIndex:0];
    } else {
        camera();
        [ce barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch
                    visibilityOptions:MTL4VisibilityOptionDevice];
        land();
        [ce barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch
                    visibilityOptions:MTL4VisibilityOptionDevice];
    }
    BOOL has_prev_ui = NO;
    id<MTLTexture> prev_ui_tex = nil;
    if (settle && !layered && !unsplit && ui) {
        prev_ui_tex = fg_prev_ui_ensure(outW, outH, fmt);
        has_prev_ui = valid && fg_prev_ui_valid && prev_ui_tex != nil
            && fg_ui_track_pso != nil && fg_ui_splat_pso != nil && fg_ui_vel != nil && fg_hud_tiles != nil;
    } else if (settle) {
        fg_prev_ui_valid = NO;
    }
    if (settle) {
        // Flow blocks across and down, luma's scale, and what is on: the flow, the scene check, the swap mode's dot, the
        // HUD being in the picture, the HUD's cover beside a scene without it (fg-scene.h), or prev_ui for moving world icons.
        int32_t flow[4] = { (int32_t)fg_flow_vec[0][0].width, (int32_t)fg_flow_vec[0][0].height, (int32_t)fg_flow_div(), (fg_settle_mode() == 2 ? 7 : 3) | (unsplit ? 8 : 0) | (layered ? 16 : fg_shadow_checks() ? 32 : 0) | (has_prev_ui ? 64 : 0) };
        [at_c setAddress:fg_flow_field.gpuAddress atIndex:3];
        [at_c setAddress:fg_flow_scene.gpuAddress atIndex:4];
        [at_c setAddress:mtl4_pres_push(ubuf, uused, flow, sizeof(flow), fg_retain, NULL) atIndex:5];
    }
    [at_c setTexture:current.gpuResourceID atIndex:2];
    [at_c setTexture:previous.gpuResourceID atIndex:3];
    if (settle) {
        [at_c setAddress:fg_hud_tiles.gpuAddress atIndex:6];
        [at_c setTexture:(layered ? fg_scene_cover : has_prev_ui ? prev_ui_tex : ui).gpuResourceID atIndex:8];
        if (layered && fg_retain) [fg_retain addObject:fg_scene_cover];
        if (prev_ui_tex && fg_retain) [fg_retain addObject:prev_ui_tex];
    }
    [at_c setTexture:ui.gpuResourceID atIndex:4];
    [at_c setTexture:dst.gpuResourceID atIndex:5];
    if (unsplit) fg_hud_encode(ce, at_c, outW, outH);
    if (has_prev_ui) {
        MTLSize ui_tiles = MTLSizeMake((outW + 7) / 8, (outH + 7) / 8, 1), eight = MTLSizeMake(8, 8, 1);
        [ce fillBuffer:fg_hud_tiles range:NSMakeRange(0, fg_hud_tiles.length) value:0];
        fg_hud_fresh = YES;
        [ce setComputePipelineState:fg_ui_track_pso];
        [at_c setAddress:fg_ui_vel.gpuAddress atIndex:6];
        [ce dispatchThreads:ui_tiles threadsPerThreadgroup:eight];
        [ce barrierAfterEncoderStages:(MTLStageBlit | MTLStageDispatch) beforeEncoderStages:MTLStageDispatch
                    visibilityOptions:MTL4VisibilityOptionDevice];
        [ce setComputePipelineState:fg_ui_splat_pso];
        [at_c setAddress:fg_ui_vel.gpuAddress atIndex:0];
        [at_c setAddress:fg_hud_tiles.gpuAddress atIndex:6];
        [ce dispatchThreads:ui_tiles threadsPerThreadgroup:eight];
        [ce barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch
                    visibilityOptions:MTL4VisibilityOptionDevice];
        [at_c setAddress:fg_flow_around.gpuAddress atIndex:0];
    }
    [ce setComputePipelineState:!settle ? fg_synthesize_pso : second ? fg_settle_third_pso : fg_settle_pso];
    [ce dispatchThreads:MTLSizeMake(outW, outH, 1) threadsPerThreadgroup:shape];
    if (second) {
        // The second picture: the same flow, camera, light and HUD, with the motion landed at its own time.
        FGProjectParams later = args;
        later.shift = -args.shift;
        const float back = 0.5f + later.shift;
        const uint64_t numbers2 = mtl4_pres_push(ubuf, uused, &later, sizeof(later), fg_retain, NULL);
        const u64 back_addr = mtl4_pres_push(ubuf, uused, &back, sizeof(back), fg_retain, NULL);
        [ce barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageBlit
                    visibilityOptions:MTL4VisibilityOptionDevice];
        [ce fillBuffer:fg_project_map range:NSMakeRange(0, w * h * 4) value:0];
        if (has_prev_ui) [ce fillBuffer:fg_hud_tiles range:NSMakeRange(0, fg_hud_tiles.length) value:0];
        fg_flow_field_at(ce, at_c, back_addr);
        [ce setComputePipelineState:fg_project_pso];
        bind();
        [at_c setAddress:numbers2 atIndex:1];
        [ce dispatchThreads:MTLSizeMake(w, h, 1) threadsPerThreadgroup:shape];
        [ce barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch
                    visibilityOptions:MTL4VisibilityOptionDevice];
        [ce setComputePipelineState:fg_around_pso];
        [at_c setAddress:fg_flow_around.gpuAddress atIndex:3];
        [ce dispatchThreads:MTLSizeMake(w, h, 1) threadsPerThreadgroup:shape];
        if (has_prev_ui) {
            // The icons' motion is the same; they land at this picture's time.
            [ce setComputePipelineState:fg_ui_splat_pso];
            [at_c setAddress:fg_ui_vel.gpuAddress atIndex:0];
            [ce dispatchThreads:MTLSizeMake((outW + 7) / 8, (outH + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        }
        [ce barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch
                    visibilityOptions:MTL4VisibilityOptionDevice];
        // (buffers 4 to 6 and texture 8 are still those of the first)
        [ce setComputePipelineState:fg_settle_third_pso];
        [at_c setAddress:fg_flow_around.gpuAddress atIndex:0];
        [at_c setAddress:fg_flow_field.gpuAddress atIndex:3];
        [at_c setTexture:current.gpuResourceID atIndex:2];
        [at_c setTexture:previous.gpuResourceID atIndex:3];
        [at_c setTexture:ui.gpuResourceID atIndex:4];
        [at_c setTexture:second.gpuResourceID atIndex:5];
        [ce dispatchThreads:MTLSizeMake(outW, outH, 1) threadsPerThreadgroup:shape];
    }
    [ce barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageBlit
                visibilityOptions:MTL4VisibilityOptionDevice];
    fg_project_no_depth = NO;
    [ce copyFromTexture:depth toTexture:fg_project_depth];
    [ce copyFromTexture:mv toTexture:fg_project_motion];
    if (settle && !layered && !unsplit && prev_ui_tex && ui) {
        [ce copyFromTexture:ui toTexture:prev_ui_tex];
        fg_prev_ui_valid = YES;
    }
    if (!fg_async) {
        [ce updateFence:rl_next(&mtl4_fence, 0) afterEncoderStages:(MTLStageBlit | MTLStageDispatch)];
        rl_adjacent = 0;
    }
    [ce endEncoding];

    if (fg_retain) {
        [fg_retain addObject:fg_project_map];
        [fg_retain addObject:fg_project_camera];
        [fg_retain addObject:fg_project_depth];
        [fg_retain addObject:fg_project_motion];
        if (settle) {
            for (int i = 0; i < 2; i++) {
                [fg_retain addObject:fg_flow_pic[i]];
                for (int k = 0; k < fg_flow_levels(); k++) { [fg_retain addObject:fg_flow_level[i][k]]; [fg_retain addObject:fg_flow_vec[i][k]]; }
            }
            [fg_retain addObject:fg_flow_field];
            [fg_retain addObject:fg_flow_scene];
            [fg_retain addObject:fg_flow_bins];
            [fg_retain addObject:fg_hud_tiles];
            if (fg_ui_vel) [fg_retain addObject:fg_ui_vel];
            [fg_retain addObject:fg_flow_around];
        }
    }
    if (!fg_async) {
        mtl4_rfence_armed = 0;
        mtl4_last_was_render = 0;
        mtl4_need_queue_bar = 0;
    }
    fg_project_previous = args;
    fg_project_ready = YES;
    return YES;
}

static BOOL present_mtl4_body_impl(
    struct present_args *a, id<CAMetalDrawable> drawable, id<CAMetalDrawable> drawable_interp,
    id<MTLTexture> target, BOOL fit, MTLViewport viewport, id<MTLRenderPipelineState> pipeline,
    u64 start, u64 before_fg, u64 before_real, u64 real_ns, HaytFGPresent *job, BOOL want_fg) API_AVAILABLE(macos(26.0))
{
    if (!mtl4_fx_is_ready || !mtl4_disp_queue) return NO;
    mtl4_check_queue_health_locked();
    mtl4_check_disp_queue_health_locked(&mtl4_disp_queue, &mtl4_disp_fence, &mtl4_disp_fence_armed, &mtl4_disp_done_val);
    mtl4_check_fg_queue_health_locked();
    if (atomic_load(&mtl4_gpu_halted) || (job && !fg_present_live(job))) {
        pthread_mutex_unlock(&submit_lock);
        a->width = target.width;
        a->height = target.height;
        a->cpu_ns = now_ns() - start;
        a->ok = 1;
        return YES;
    }

    id<MTL4CommandQueue> q4 = (id<MTL4CommandQueue>)mtl4_queue;
    id<MTL4CommandQueue> dq4 = (id<MTL4CommandQueue>)mtl4_disp_queue;
    id<MTL4ArgumentTable> at_v = (id<MTL4ArgumentTable>)mtl4_at_pres_v;
    id<MTL4ArgumentTable> at_f = (id<MTL4ArgumentTable>)mtl4_at_pres_f;
    u64 frame_id = a->frame;
#ifdef HAYT_PGO_GEN
    if (frame_id >= 1200 && ((frame_id - 1200) % 1000) == 0) {
        extern void __llvm_profile_set_filename(const char *name);
        extern int __llvm_profile_write_file(void);
        __llvm_profile_set_filename("/tmp/hayt-pgo/bridge/bridge.profraw");
        int prc = __llvm_profile_write_file();
        fprintf(stderr, "hayt_metal: flushed PGO bridge profile frame=%llu rc=%d\n",
                (unsigned long long)frame_id, prc);
    }
#endif

    id<MTLTexture> src = a->texture ? OBJ(a->texture) : nil;
    int filter = pipeline ? present_filter() : 0;
    id<MTLTexture> present_src = src;
    BOOL split = fg_composite_target && src && fg_curr_color
        && (fg_composite_target == src
            || ((fg_composite_target.parentTexture ?: fg_composite_target) == (src.parentTexture ?: src)
                && fg_composite_target.width == src.width && fg_composite_target.height == src.height
                && fg_composite_target.pixelFormat == src.pixelFormat));
    if (before_fg && mfx_fg_enabled && mfx_fg_ok && !(a->frame % 120))
        fprintf(stderr, "pace32 projection frame=%llu enabled=%d failed=%d captured=%d split=%d overlay=%d\n",
                a->frame, (int)fg_project_enabled, (int)fg_project_failed, fg_composite_target != nil, (int)split, !!a->overlay);
    // The scene was taken before its HUD went over it: fg_curr_color has it, fg_scene_cover the HUD's alpha (fg-scene.h).
    BOOL layered = split && fg_scene_shown;
    fg_scene_next(src, a->pq != 0);
    fg_composite_target = nil;
    if (mfx_fg_enabled) fg_ui_note_present(src, split || a->overlay);

    int fg_seeded_this_frame = 0;
    int rs_history_advanced = 0;
    int fg_paced_real = 0;
    __block double fg_pace_dt = 0.0;
    id<MTLTexture> fg_seed_dst = nil;

    int fg_disp_ready = 0;
    int disp_fg_kind = HUD_FG_NONE;
    int fg_async_committed = 0;
    int disp_ip_slot = -1;
    id<MTLTexture> disp_cur_c = nil;
    id<MTLTexture> disp_out_c = nil;
    id<MTLTexture> disp_later = nil; // the second made picture
    id<MTLTexture> disp_prev_c = nil;
    id<MTLTexture> disp_depth_tex = nil;
    id<MTLTexture> disp_motion_tex = nil;
    BOOL disp_reset_fg = NO;
    BOOL disp_risky = NO;
    BOOL disp_projected = NO;
    BOOL disp_settled = NO;
    float disp_mv_sx = 1.0f, disp_mv_sy = 1.0f;
    int disp_depth_rev = 0;
    __block double disp_half_dt = 0.0;
    int disp_bail_hold = 0;
    BOOL disp_use_row = NO;
    int disp_made_count = 0;
    id<MTLTexture> disp_out_row[FG_PRESENT_MAX_MADE] = { nil, nil, nil };
    double disp_made_at[FG_PRESENT_MAX_MADE] = { 0.0, 0.0, 0.0 };
    double disp_made_last[FG_PRESENT_MAX_MADE] = { 0.0, 0.0, 0.0 };
    double disp_real_at = 0.0;
    FGPair disp_plan_pair = { 0 };
    BOOL rs_row_attempted = NO;
    BOOL rs_ane_async = NO;
    HaytNeuralAbortBox *disp_ane_abort = nil;
    static u64 rs_stat_no_snap = 0, rs_stat_no_prev = 0, rs_stat_hitch = 0;
    static u64 rs_stat_hud_lrn = 0, rs_stat_ane_busy = 0, rs_stat_rs_rst = 0, rs_stat_ane_fb = 0;

    id<MTLTexture> made_target = job ? (want_fg ? job->picture[FG_PRESENT_MADE] : nil)
                                     : drawable_interp.texture;

    // Stage 1: offscreen FG interpolation / seeding on q4 (never blocks q4 on drawables).
    if (__builtin_expect((mfx_fg_enabled && mfx_fg_ok && mfx_fg_mtl4_ok) || mfx_redstone_enabled, 0)) {
        int has_snap = atomic_exchange_explicit(&fg_snap_valid, 0, memory_order_acq_rel);
        if (fg_pass_capture_enabled()) {
            if (!has_snap && src && pipeline) has_snap = fg_pass_capture_mtl4(src, q4, frame_id);
            fg_pass_reset_frame();
        }
        if (fg_history_from_pass != fg_snap_from_pass) {
            fg_need_reset = 1;
            fg_history_from_pass = fg_snap_from_pass;
        }
        NSUInteger snap_w = fg_snap_w, snap_h = fg_snap_h;
        fg_snap_w = 0;
        fg_snap_h = 0;
        id<MTLTexture> sun_now = nil, sun_before = nil; // the title's mask of the sun's shadow of both pictures (fg-sun.h)
        fg_sun_take(&sun_now, &sun_before);
        id<MTLTexture> wire_near = fg_wire_take(); // where this frame's wires are (fg-wires.h)
        if (sun_now && (sun_now.width != snap_w || sun_now.height != snap_h)) sun_now = sun_before = nil;
        BOOL rs_handled = NO;
        if (mfx_redstone_enabled && !has_snap) rs_stat_no_snap++;
        if (mfx_redstone_enabled && has_snap && src && pipeline && rs_depth[rs_turn] && rs_motion[rs_motion_turn]) {
            NSUInteger in_w = snap_w, in_h = snap_h;
            NSUInteger out_w = src.width, out_h = src.height;
            MTLPixelFormat rs_net_fmt = rs_hud_net_format(src.pixelFormat);
            char rs_why[256] = "";
            int rs_st = (rs_net_fmt == MTLPixelFormatInvalid)
                ? -1
                : (!rs_hud_init(&rs_hud, device) ? -1
                   : redstone_ready(rs_net_fmt, out_w, out_h, in_w, in_h, rs_why, sizeof rs_why));
            hud_note_rs_building(rs_st == 0);
            if (rs_st < 0) {
                if (rs_net_fmt == MTLPixelFormatInvalid)
                    snprintf(rs_why, sizeof rs_why, "unsupported pixel format %lu", (unsigned long)src.pixelFormat);
                else if (!rs_hud.ok)
                    snprintf(rs_why, sizeof rs_why, "HUD shader compilation failed");
                fprintf(stderr, "hayt_metal: AMD Redstone unavailable for %lux%lu (%s); falling back to MetalFX\n",
                        (unsigned long)out_w, (unsigned long)out_h, rs_why);
                mfx_redstone_ok = 0;
                mfx_redstone_enabled = 0;
            } else if (rs_st == 0) {
                rs_handled = YES;
                made_target = nil;
            } else {
                rs_handled = YES;
                RsHudMode rs_hud_mode = rs_hud_present_mode(src, a->overlay && overlay_pipeline ? OBJ(a->overlay) : nil,
                                                           layered && fg_scene_cover != nil);
                BOOL rs_layered = rs_hud_mode == RS_HUD_LAYER;
                BOOL rs_need_conv = (rs_net_fmt != src.pixelFormat);
                MTLTextureUsage rs_col_u = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
                id<MTLTexture> rs_prev = fg_prev_color;
                int rs_prev_ok = atomic_load_explicit(&fg_prev_ready, memory_order_acquire)
                    && rs_prev != nil && fg_prev_w == (u64)out_w && fg_prev_h == (u64)out_h
                    && fg_prev_fmt == (u64)src.pixelFormat;
                BOOL rs_mode_changed = rs_hud_mode_changed(&rs_hud, rs_prev_hud_mode, rs_hud_mode);
                int rs_pair_reset = fg_need_reset || fg_snap_reset || rs_mode_changed;
                if (!rs_prev_ok || !made_target) {
                    rs_stat_no_prev++;
                    id<MTLTexture> seed = mfx_ensure_private_tex(
                        &fg_prev_color, &fg_prev_w, &fg_prev_h, &fg_prev_fmt, &fg_prev_usage,
                        out_w, out_h, src.pixelFormat, rs_col_u, nil);
                    if (seed) {
                        fg_seed_dst = seed;
                        fg_seeded_this_frame = 1;
                        atomic_store_explicit(&fg_prev_ready, 1, memory_order_release);
                        fg_need_reset = 1;
                        rs_need_history_reset = 1;
                        rs_work_prev_valid = 0;
                        rs_prev_hud_mode = rs_hud_mode;
                        fg_timing_seed();
                    }
                    made_target = nil;
                } else {
                    u64 now_fg = now_ns();
                    double elapsed_s = (fg_prev_time_ns > 0 && now_fg > fg_prev_time_ns)
                        ? (double)(now_fg - fg_prev_time_ns) * 1e-9 : (1.0 / 30.0);
                    double prev_ema = fg_ema_dt > 0.0 ? fg_ema_dt : (1.0 / 30.0);
                    fg_prev_time_ns = now_fg;
                    double gpu_s = fg_sample_gpu_s();
                    if (elapsed_s > 0.25) {
                        fg_need_reset = 1;
                        rs_pair_reset = 1;
                        fg_ema_dt = 1.0 / 30.0;
                        spacing_load_reset(&fg_spacing_load);
                    } else {
                        double clamped_e = elapsed_s < 0.008 ? 0.008 : (elapsed_s > 0.125 ? 0.125 : elapsed_s);
                        fg_ema_dt = 0.85 * fg_ema_dt + 0.15 * clamped_e;
                    }
                    int hitch_skip = fg_hitch_skip_on();
                    int skip_interp = (hitch_skip && elapsed_s > prev_ema * 2.0 && elapsed_s > 0.080) || fg_too_fast();
                    int bail_hold = hitch_skip && elapsed_s > prev_ema * 1.35 && elapsed_s > 0.050;
                    if (skip_interp) {
                        rs_stat_hitch++;
                        fg_seed_dst = fg_prev_color;
                        fg_seeded_this_frame = 1;
                        fg_need_reset = 1;
                        rs_need_history_reset = 1;
                        rs_work_prev_valid = 0;
                        rs_prev_hud_mode = rs_hud_mode;
                        made_target = nil;
                    } else {
                    // The network needs a reset after repeating frames while the HUD learns.
                    // The HUD can still learn from a valid pair of real frames.
                    int rs_reset = rs_pair_reset || rs_need_history_reset;
                    if (rs_pair_reset) spacing_load_reset(&fg_spacing_load);
                    else spacing_load_update(&fg_spacing_load, elapsed_s, (double)a->waited_ns * 1e-9, gpu_s);
                    NSMutableArray *rs_retain = [NSMutableArray new];
                    id<MTLTexture> rs_cur = mfx_ensure_private_tex(
                        &fg_curr_color, &fg_curr_w, &fg_curr_h, &fg_curr_fmt, &fg_curr_usage,
                        out_w, out_h, src.pixelFormat, rs_col_u, rs_retain);
                    id<MTLTexture> rs_dst = mfx_ensure_private_tex(
                        &rs_out, &rs_out_w, &rs_out_h, &rs_out_fmt, &rs_out_usage,
                        out_w, out_h, src.pixelFormat, rs_col_u | MTLTextureUsageRenderTarget, rs_retain);
                    id<MTLTexture> rs_wcur = rs_cur, rs_wprev = rs_prev, rs_wout = rs_dst;
                    if (rs_need_conv) {
                        rs_wcur = mfx_ensure_private_tex(
                            &rs_work_cur, &rs_work_cw, &rs_work_ch, &rs_work_cfmt, &rs_work_cusage,
                            out_w, out_h, rs_net_fmt, rs_col_u, rs_retain);
                        rs_wprev = mfx_ensure_private_tex(
                            &rs_work_prev, &rs_work_pw, &rs_work_ph, &rs_work_pfmt, &rs_work_pusage,
                            out_w, out_h, rs_net_fmt, rs_col_u, rs_retain);
                        rs_wout = mfx_ensure_private_tex(
                            &rs_work_out, &rs_work_ow, &rs_work_oh, &rs_work_ofmt, &rs_work_ousage,
                            out_w, out_h, rs_net_fmt, rs_col_u, rs_retain);
                        if (!rs_work_prev_valid) rs_reset = 1;
                    }
                    id<MTLTexture> rs_net_out = rs_wout;
                    if (!rs_need_conv) {
                        // Separate destination for Redstone so rs_hud_put_* reads made != dst.
                        rs_net_out = mfx_ensure_private_tex(
                            &rs_work_out, &rs_work_ow, &rs_work_oh, &rs_work_ofmt, &rs_work_ousage,
                            out_w, out_h, rs_net_fmt, rs_col_u, rs_retain);
                    }
                    int ip_slot = (int)(mtl4_pres_idx++ & (MTL4_PRES_RING - 1));
                    id<MTLCommandQueue> rs_q = hayt_rs_queue_ensure(device) ?: queue;
                    if (rs_cur && rs_dst && rs_wcur && rs_wprev && rs_net_out && rs_q
                        && mtl4_wait_sem(mtl4_pres_sem[ip_slot], "present_rs_disp")) {
                        id<MTLSharedEvent> rs_fg_ev = mtl4_ensure_fg_event_locked();
                        int rs_async = (rs_fg_ev != nil);
                        u64 rs_disp_wait = 0;
                        if (mtl4_disp_done_val > 0) {
                            if (mtl4_disp_ev && mtl4_disp_ev.signaledValue < mtl4_disp_done_val) {
                                if (rs_async) rs_disp_wait = mtl4_disp_done_val;
                                else hg_wait(q4, mtl4_disp_ev, mtl4_disp_done_val);
                            }
                            mtl4_disp_done_val = 0;
                        }
                        residency_commit_dirty(NULL);
                        u64 rs_sync = ++mtl4_xval;
                        hg_tell(q4, mtl4_xev, rs_sync);
                        id<MTLCommandBuffer> rcb = [rs_q commandBuffer];
                        if (rs_disp_wait > 0) [rcb encodeWaitForEvent:mtl4_disp_ev value:rs_disp_wait];
                        hayt_fn_encode_turn_wait(rcb);
                        [rcb encodeWaitForEvent:mtl4_xev value:rs_sync];
                        void (^commit_rs_cb)(id<MTLCommandBuffer>) = ^(id<MTLCommandBuffer> cb) {
                            if (rs_disp_wait > 0 && mtl4_disp_ev) hg_rs_wait(mtl4_disp_ev, rs_disp_wait);
                            if (mtl4_xev) hg_rs_wait(mtl4_xev, rs_sync);
                            hg_rs_commit(cb);
                        };
                        if (!rs_layered) {
                            id<MTLBlitCommandEncoder> rbe = [rcb blitCommandEncoder];
                            [rbe copyFromTexture:src toTexture:rs_cur];
                            [rbe updateFence:rs_hud.fence];
                            [rbe endEncoding];
                        }
                        if (rs_need_conv) {
                            rs_hud_encode_copy(&rs_hud, rcb, rs_hud.fence, rs_cur, rs_wcur);
                            if (!rs_work_prev_valid) {
                                rs_hud_encode_copy(&rs_hud, rcb, rs_hud.fence, rs_prev, rs_wprev);
                                rs_work_prev_valid = 1;
                            }
                        }
                        BOOL rs_hud_ready = rs_hud_mode != RS_HUD_LEARNT
                            || rs_hud_encode_learn(&rs_hud, rcb, rs_hud.fence, rs_cur, rs_prev, rs_motion[rs_motion_turn], rs_pair_reset);
                        id<MTLTexture> r_depth = rs_depth[rs_turn];
                        int r_prev_turn = (rs_turn + 3) % 4;
                        id<MTLTexture> r_old = (!rs_reset && rs_depth_no[r_prev_turn] == rs_depth_used)
                            ? rs_depth[r_prev_turn] : nil;
                        id<MTLTexture> r_motion = rs_motion[rs_motion_turn];
                        id<MTLTexture> rs_cover = rs_layered ? fg_scene_cover : nil;
                        id<MTLBuffer> wbuf = nil;
                        int made = 0;
                        int ane_cb0_committed = 0;
                        int ane_turn_busy = 0;
                        int n_want = 1;
                        float want_parts[FG_PRESENT_MAX_MADE] = { 0.5f, 0.5f, 0.5f };
                        static int fg_extrap_mode = -1;
                        if (fg_extrap_mode < 0) {
                            fg_extrap_mode = hayt_env_is_1("HAYT_FG_EXTRAPOLATE");
                            if (fg_extrap_mode)
                                fprintf(stderr, "hayt_metal: AMD Redstone 6-DOF extrapolation enabled (HAYT_FG_EXTRAPOLATE=1, 0-frame holdback)\n");
                        }
                        BOOL use_extrap = (fg_extrap_mode == 1);
                        BOOL use_paced_row = (job != nil && job->paced_redstone);
                        int rs_mult_eff = 2;
                        if (use_paced_row && use_extrap) {
                            disp_plan_pair = (FGPair){0};
                            n_want = 1;
                            want_parts[0] = 0.5f;
                            disp_real_at = 0.0;
                            disp_made_at[0] = 0.0;
                            disp_made_last[0] = 0.0;
                            disp_use_row = YES;
                            rs_row_attempted = YES;
                        } else if (use_paced_row) {
                            int rs_mult_req = redstone_multiplier();
                            int bt_st = (rs_mult_req >= 2) ? redstone_times_ready(rs_net_fmt, out_w, out_h) : 0;
                            rs_mult_eff = (rs_mult_req >= 3 && bt_st == 1) ? fg_present_factor(job, rs_mult_req) : 2;
                            hud_note_rs_multiplier(rs_mult_eff);
                            double least_s = 0.0, fine_s = 0.0;
                            fg_present_surface_rates(&least_s, &fine_s);
                            os_unfair_lock_lock(&rs_fg_plan_lock);
                            if (least_s > 0.0 && (fabs(rs_fg_plan.least - least_s) > 1e-6 || fabs(rs_fg_plan.fine - fine_s) > 1e-6)) {
                                rs_fg_plan = (FGPlan){ .least = least_s, .fine = fine_s, .own = 1 };
                            }
                            rs_fg_plan.own = 1;
                            rs_fg_plan.any = (bt_st == 1) ? 1 : 0;
                            rs_fg_plan.adaptive = (bt_st == 1 && redstone_adaptive()) ? 1 : 0;
                            rs_fg_plan.most = (rs_mult_eff >= 3) ? (rs_mult_eff - 1) : 1;
                            unsigned lim_fps = hayt_cfg_frame_rate();
                            unsigned cap_fps = hayt_cfg_fps_cap();
                            rs_fg_plan.limit = (lim_fps >= 10u) ? (1.0 / (double)lim_fps) : 0.0;
                            rs_fg_plan.cap = (cap_fps >= 10u) ? (1.0 / (double)cap_fps) : 0.0;
                            double ane_sure = hayt_fn_estimate_ready(job->called_s, CACurrentMediaTime());
                            if (ane_sure > 0.0) {
                                rs_fg_plan.sure = ane_sure;
                                rs_fg_plan.sure_took = (rs_fg_plan.by_chip && rs_fg_plan.pair > 0.004) ? rs_fg_plan.pair
                                    : (rs_fg_plan.took > 0.004 ? rs_fg_plan.took
                                       : (fg_ema_dt > 0.004 ? fg_ema_dt : (1.0 / 30.0)));
                            } else {
                                rs_fg_plan.sure = 0.0;
                                rs_fg_plan.sure_took = 0.0;
                            }
                            int ask_many = plan_many(&rs_fg_plan, job->called_s);
                            disp_plan_pair = (FGPair){ .many = ask_many };
                            int planned = plan_pair(&rs_fg_plan, &disp_plan_pair, job->called_s, job->held_s, 0, rs_pair_reset);
                            if (planned && disp_plan_pair.row) {
                                n_want = disp_plan_pair.n;
                                for (int ri = 0; ri < n_want && ri < FG_PRESENT_MAX_MADE; ri++) {
                                    want_parts[ri] = (float)disp_plan_pair.part[ri];
                                    disp_made_at[ri] = plan_ask(&disp_plan_pair, disp_plan_pair.at[ri]);
                                    disp_made_last[ri] = plan_last(&rs_fg_plan,
                                        ri + 1 < n_want ? disp_plan_pair.at[ri + 1] : disp_plan_pair.real);
                                }
                                disp_real_at = plan_ask(&disp_plan_pair, disp_plan_pair.real);
                            } else if (planned) {
                                n_want = 1;
                                want_parts[0] = 0.5f;
                                disp_made_at[0] = plan_ask(&disp_plan_pair, disp_plan_pair.made);
                                disp_made_last[0] = 0.0;
                                disp_real_at = plan_ask(&disp_plan_pair, disp_plan_pair.real);
                            } else {
                                n_want = (ask_many > 0) ? 1 : 0;
                                want_parts[0] = 0.5f;
                                disp_made_at[0] = 0.0;
                                disp_made_last[0] = 0.0;
                                disp_real_at = 0.0;
                            }
                            os_unfair_lock_unlock(&rs_fg_plan_lock);
                            disp_use_row = YES;
                            rs_row_attempted = YES;
                        }
                        if (src) [rs_retain addObject:src];
                        if (rs_prev) [rs_retain addObject:rs_prev];
                        if (rs_cur) [rs_retain addObject:rs_cur];
                        if (rs_wprev) [rs_retain addObject:rs_wprev];
                        if (rs_wcur) [rs_retain addObject:rs_wcur];
                        if (rs_net_out) [rs_retain addObject:rs_net_out];
                        if (rs_dst) [rs_retain addObject:rs_dst];
                        if (r_depth) [rs_retain addObject:r_depth];
                        if (r_old) [rs_retain addObject:r_old];
                        if (r_motion) [rs_retain addObject:r_motion];
                        if (rs_cover) [rs_retain addObject:rs_cover];
                        if (!rs_hud_ready) {
                            // Advance the real-frame history while HUD learning is still in progress.
                            rs_stat_hud_lrn++;
                            rs_need_history_reset = 1;
                        } else {
                            wbuf = (rs_wires_valid && rs_wires && rs_wires_w == (u64)out_w && rs_wires_h == (u64)out_h) ? rs_wires : nil;
                            rs_wires_valid = 0;
                            if (wbuf) [rs_retain addObject:wbuf];
                            struct redstone_picture rp = {
                                .now = rs_wcur, .before = rs_wprev, .depth = r_depth, .depth_before = r_old,
                                .motion = r_motion, .out = rs_net_out, .fence = rs_hud.fence,
                                .fov = fg_snap_fov, .reset = rs_reset, .wires = wbuf,
                            };
                            rp.take = redstone_take_args((uint32_t)r_depth.width, (uint32_t)r_depth.height,
                                                         1, 1, fg_snap_near, fg_snap_far, fg_snap_depth_rev);
                            // Ahead of the networks: the search reads what the title draws to again meanwhile.
                            const BOOL rs_marks = use_paced_row && rs_mult_eff >= 3 && rs_layered && !a->pq
                                && rs_marks_find(rcb, rs_hud.fence, src, rs_cur, r_motion, frame_id, rs_reset);
                            const float *want_parts_p = want_parts;
                            id<MTLTexture> __strong *out_row_p = disp_out_row;
                            double *made_at_p = disp_made_at;
                            double *made_last_p = disp_made_last;
                            FGPair *pair_p = &disp_plan_pair;
                            int *made_count_p = &disp_made_count;
                            BOOL rs_pq = (a->pq != 0);
                            MTLPixelFormat src_fmt = src.pixelFormat;
                            id<MTLTexture> rs_real_hud = rs_layered ? src : rs_cur;
                            int (^encode_post)(id<MTLCommandBuffer>, id<MTLFence>, int) = ^int(id<MTLCommandBuffer> post_cb, id<MTLFence> post_fence, int from_neural) {
                                if (!use_paced_row) {
                                    rs_hud_encode_output(&rs_hud, post_cb, post_fence, rs_hud_mode, rs_net_out,
                                                         rs_real_hud, rs_cur, rs_cover, rs_dst, rs_pq);
                                    out_row_p[0] = rs_dst;
                                    *made_count_p = 1;
                                    return 1;
                                }
                                int out_n = 0;
                                int b_slot = 0;
                                for (int ri = 0; ri < n_want && out_n < FG_PRESENT_MAX_MADE; ri++) {
                                    float part_t = want_parts_p[ri];
                                    id<MTLTexture> src_net = rs_net_out;
                                    if (fabsf(part_t - 0.5f) > 0.01f) {
                                        if (b_slot >= FG_PRESENT_MAX_MADE) {
                                            src_net = rs_net_out;
                                            part_t = 0.5f;
                                        } else {
                                            id<MTLTexture> bt = mfx_ensure_private_tex(
                                                &rs_between_net[b_slot], &rs_between_w[b_slot], &rs_between_h[b_slot],
                                                &rs_between_fmt[b_slot], &rs_between_usage[b_slot],
                                                out_w, out_h, rs_net_fmt, rs_col_u, rs_retain);
                                            char bt_why[200] = "";
                                            if (!bt || !redstone_times_ex(post_cb, part_t, rs_wprev, rs_wcur, rs_net_out, bt, post_fence, from_neural, bt_why, sizeof bt_why)) {
                                                static int bt_warned = 0;
                                                if (bt_warned++ < 4)
                                                    fprintf(stderr, "hayt_metal: Redstone skipped intermediate frame t=%.2f: %s\n", part_t, bt_why[0] ? bt_why : "alloc failed");
                                                continue;
                                            }
                                            src_net = bt;
                                            b_slot++;
                                        }
                                    }
                                    id<MTLTexture> dst_tex = (out_n == 0) ? rs_dst : mfx_ensure_private_tex(
                                        &rs_out_extra[out_n - 1], &rs_out_extra_w[out_n - 1], &rs_out_extra_h[out_n - 1],
                                        &rs_out_extra_fmt[out_n - 1], &rs_out_extra_usage[out_n - 1],
                                        out_w, out_h, src_fmt, rs_col_u | MTLTextureUsageRenderTarget, rs_retain);
                                    if (!dst_tex) continue;
                                    if (rs_marks) {
                                        rs_marks_put(post_cb, post_fence, src_net, src, rs_cur, rs_cover, dst_tex, part_t);
                                    } else {
                                        rs_hud_encode_output(&rs_hud, post_cb, post_fence, rs_hud_mode, src_net,
                                                             rs_real_hud, rs_cur, rs_cover, dst_tex, rs_pq);
                                    }
                                    out_row_p[out_n] = dst_tex;
                                    made_at_p[out_n] = made_at_p[ri];
                                    made_last_p[out_n] = made_last_p[ri];
                                    if (pair_p->row) {
                                        pair_p->at[out_n] = pair_p->at[ri];
                                        pair_p->part[out_n] = part_t;
                                    }
                                    out_n++;
                                }
                                *made_count_p = out_n;
                                if (pair_p->row) pair_p->n = out_n;
                                if (out_n > 0) residency_commit_dirty(NULL);
                                return out_n;
                            };
                            char make_why[256] = "";
                            int ane_tried = 0;
                            if (!use_extrap && redstone_neural_asked() && redstone_neural() && rs_async) {
                                ane_tried = 1;
                                u64 ane_done = atomic_fetch_add_explicit(&mtl4_fg_val, 1, memory_order_acq_rel) + 1;
                                HaytNeuralAbortBox *ane_abort = [HaytNeuralAbortBox new];
                                double took_s = fg_ema_dt > 0.0 ? fg_ema_dt : (1.0 / 30.0);
                                double deadline_s = (use_paced_row && n_want > 0 && disp_made_last[n_want - 1] > 0.0)
                                    ? disp_made_last[n_want - 1] : 0.0;
                                double called_s = job ? job->called_s : CACurrentMediaTime();
                                int ane_got = hayt_fn_submit_async(
                                    device, rcb, &rp, called_s, took_s, deadline_s, job != nil,
                                    rs_fg_ev, ane_done, ane_abort, rs_retain, error_word,
                                    ^int(id<MTLCommandBuffer> act2_cb, id<MTLFence> act2_fence) {
                                        return encode_post(act2_cb, act2_fence, 1);
                                    },
                                    commit_rs_cb,
                                    &ane_cb0_committed, &ane_turn_busy, make_why, sizeof make_why);
                                if (ane_got == -2) {
                                    rs_stat_ane_fb++;
                                    ane_tried = 0;
                                } else if (ane_got == 1) {
                                    made = 1;
                                    rs_ane_async = YES;
                                    rs_need_history_reset = 0;
                                    mtl4_fg_done_val = ane_done;
                                    fg_async_committed = 1;
                                    disp_ane_abort = ane_abort;
                                } else {
                                    made = ane_got;
                                    if (ane_turn_busy) { rs_stat_ane_busy++; rs_need_history_reset = 1; }
                                    else if (made == 0) { rs_stat_rs_rst++; rs_need_history_reset = 0; }
                                }
                            }
                            if (!ane_tried) {
                                if (use_extrap) {
                                    made = redstone_extrapolate(rcb, &rp, 0.5f, make_why, sizeof make_why);
                                } else {
                                    made = redstone_make(rcb, &rp, make_why, sizeof make_why);
                                }
                                if (made >= 0) {
                                    rs_need_history_reset = 0;
                                    if (made == 0) rs_stat_rs_rst++;
                                    if (made > 0) encode_post(rcb, rs_hud.fence, 0);
                                }
                            }
                            if (made < 0) {
                                fprintf(stderr, "hayt_metal: AMD Redstone failed (%s); falling back to MetalFX\n", make_why);
                                mfx_redstone_ok = 0;
                                mfx_redstone_enabled = 0;
                                hud_note_rs_building(0);
                                dispatch_semaphore_signal(mtl4_pres_sem[ip_slot]);
                                made_target = nil;
                                disp_use_row = NO;
                            }
                        }
                        if (made >= 0 && ane_turn_busy) {
                            dispatch_semaphore_signal(mtl4_pres_sem[ip_slot]);
                            made_target = nil;
                        } else if (made >= 0) {
                            rs_history_advanced = 1;
                            rs_depth_used = rs_depth_no[rs_turn];
                            BOOL rs_have_out = (made > 0 && disp_made_count > 0);
                            if (!ane_cb0_committed) {
                                if (rs_async) {
                                    u64 rs_done = atomic_fetch_add_explicit(&mtl4_fg_val, 1, memory_order_acq_rel) + 1;
                                    [rcb encodeSignalEvent:rs_fg_ev value:rs_done];
                                    [rcb addCompletedHandler:^(id<MTLCommandBuffer> done) {
                                        (void)rs_retain;
                                        if (done.status == MTLCommandBufferStatusError && error_word)
                                            atomic_fetch_add(error_word, 1);
                                    }];
                                    commit_rs_cb(rcb);
                                    mtl4_fg_done_val = rs_done;
                                    fg_async_committed = rs_have_out ? 1 : 0;
                                } else {
                                    u64 rs_done = ++mtl4_xval;
                                    [rcb encodeSignalEvent:mtl4_xev value:rs_done];
                                    [rcb addCompletedHandler:^(id<MTLCommandBuffer> done) {
                                        (void)rs_retain;
                                        if (done.status == MTLCommandBufferStatusError && error_word)
                                            atomic_fetch_add(error_word, 1);
                                    }];
                                    commit_rs_cb(rcb);
                                    hg_wait(q4, mtl4_xev, rs_done);
                                }
                            }
                            if (rs_have_out) {
                                fg_disp_ready = 1;
                                disp_fg_kind = HUD_FG_REDSTONE;
                                disp_ip_slot = ip_slot;
                                disp_cur_c = rs_cur;
                                disp_out_c = disp_out_row[0];
                                disp_prev_c = rs_prev;
                                disp_depth_tex = r_depth;
                                disp_motion_tex = r_motion;
                                disp_reset_fg = rs_reset;
                                disp_risky = NO;
                                disp_projected = NO;
                                disp_settled = YES;
                                double half_dt = fg_ema_dt * 0.35;
                                if (half_dt < 0.004) half_dt = 0.004;
                                if (half_dt > 0.014) half_dt = 0.014;
                                disp_half_dt = half_dt;
                                disp_bail_hold = bail_hold;
                                fg_paced_real = (use_paced_row || bail_hold) ? 0 : 1;
                                fg_pace_dt = (use_paced_row || bail_hold) ? 0.0 : half_dt;
                                fg_interp_count += (u64)disp_made_count;
                                static dispatch_once_t rs_active_once;
                                dispatch_once(&rs_active_once, ^{
                                    int ane_mode = (redstone_neural_asked() && redstone_neural()) ? redstone_neural_asked() : 0;
                                    const char *ane_str = ane_mode == 3 ? ", ane=worker"
                                        : ane_mode == 2 ? ", ane=force"
                                        : ane_mode == 1 ? ", ane=on" : "";
                                    fprintf(stderr, "hayt_metal: AMD Redstone active (%lux%lu -> %lux%lu, %s, hud=%s%s, mult=%dx, pacing=%s%s)\n",
                                            (unsigned long)in_w, (unsigned long)in_h,
                                            (unsigned long)out_w, (unsigned long)out_h, redstone_way(),
                                            rs_layered ? "layer" : rs_hud_mode == RS_HUD_PLANE ? "plane" : "learnt",
                                            a->pq ? ", HDR10" : ", SDR",
                                            rs_mult_eff, use_paced_row ? "even" : "legacy", ane_str);
                                });
                            } else {
                                dispatch_semaphore_signal(mtl4_pres_sem[ip_slot]);
                                made_target = nil;
                            }
                            fg_need_reset = 0;
                            rs_prev_hud_mode = rs_hud_mode;
                            if (redstone_neural_asked() && redstone_neural()) {
                                id<MTLTexture> old_prev = fg_prev_color;
                                u64 op_w = fg_prev_w, op_h = fg_prev_h, op_f = fg_prev_fmt, op_u = fg_prev_usage;
                                fg_prev_color = fg_curr_color; fg_prev_w = fg_curr_w; fg_prev_h = fg_curr_h; fg_prev_fmt = fg_curr_fmt; fg_prev_usage = fg_curr_usage;
                                fg_curr_color = fg_spare_color; fg_curr_w = fg_spare_w; fg_curr_h = fg_spare_h; fg_curr_fmt = fg_spare_fmt; fg_curr_usage = fg_spare_usage;
                                fg_spare_color = fg_spare2_color; fg_spare_w = fg_spare2_w; fg_spare_h = fg_spare2_h; fg_spare_fmt = fg_spare2_fmt; fg_spare_usage = fg_spare2_usage;
                                fg_spare2_color = old_prev; fg_spare2_w = op_w; fg_spare2_h = op_h; fg_spare2_fmt = op_f; fg_spare2_usage = op_u;
                                if (rs_need_conv) {
                                    id<MTLTexture> ow_prev = rs_work_prev;
                                    u64 wp_w = rs_work_pw, wp_h = rs_work_ph, wp_f = rs_work_pfmt, wp_u = rs_work_pusage;
                                    rs_work_prev = rs_work_cur; rs_work_pw = rs_work_cw; rs_work_ph = rs_work_ch; rs_work_pfmt = rs_work_cfmt; rs_work_pusage = rs_work_cusage;
                                    rs_work_cur = rs_work_spare; rs_work_cw = rs_work_sw; rs_work_ch = rs_work_sh; rs_work_cfmt = rs_work_sfmt; rs_work_cusage = rs_work_susage;
                                    rs_work_spare = ow_prev; rs_work_sw = wp_w; rs_work_sh = wp_h; rs_work_sfmt = wp_f; rs_work_susage = wp_u;
                                }
                                if (rs_layered) {
                                    id<MTLTexture> old_cov = fg_scene_cover;
                                    u64 oc_w = fg_scene_cw, oc_h = fg_scene_ch, oc_f = fg_scene_cfmt, oc_u = fg_scene_cusage;
                                    fg_scene_cover = fg_scene_cover_spare; fg_scene_cw = fg_scene_csw; fg_scene_ch = fg_scene_csh; fg_scene_cfmt = fg_scene_csfmt; fg_scene_cusage = fg_scene_csusage;
                                    fg_scene_cover_spare = fg_scene_cover_spare2; fg_scene_csw = fg_scene_cs2w; fg_scene_csh = fg_scene_cs2h; fg_scene_csfmt = fg_scene_cs2fmt; fg_scene_csusage = fg_scene_cs2usage;
                                    fg_scene_cover_spare2 = old_cov; fg_scene_cs2w = oc_w; fg_scene_cs2h = oc_h; fg_scene_cs2fmt = oc_f; fg_scene_cs2usage = oc_u;
                                }
                            } else {
                                id<MTLTexture> tmp_t = fg_prev_color; fg_prev_color = fg_curr_color; fg_curr_color = tmp_t;
                                u64 tmp_u;
                                tmp_u = fg_prev_w; fg_prev_w = fg_curr_w; fg_curr_w = tmp_u;
                                tmp_u = fg_prev_h; fg_prev_h = fg_curr_h; fg_curr_h = tmp_u;
                                tmp_u = fg_prev_fmt; fg_prev_fmt = fg_curr_fmt; fg_curr_fmt = tmp_u;
                                tmp_u = fg_prev_usage; fg_prev_usage = fg_curr_usage; fg_curr_usage = tmp_u;
                                if (rs_need_conv) {
                                    tmp_t = rs_work_prev; rs_work_prev = rs_work_cur; rs_work_cur = tmp_t;
                                    tmp_u = rs_work_pw; rs_work_pw = rs_work_cw; rs_work_cw = tmp_u;
                                    tmp_u = rs_work_ph; rs_work_ph = rs_work_ch; rs_work_ch = tmp_u;
                                    tmp_u = rs_work_pfmt; rs_work_pfmt = rs_work_cfmt; rs_work_cfmt = tmp_u;
                                    tmp_u = rs_work_pusage; rs_work_pusage = rs_work_cusage; rs_work_cusage = tmp_u;
                                }
                            }
                        }
                    } else {
                        made_target = nil;
                    }
                    }
                }
            }
        }
        if (!rs_handled && mfx_fg_enabled && mfx_fg_ok && mfx_fg_mtl4_ok && has_snap && src && pipeline && fg_depth_r32f && fg_motion_snap) {
            NSUInteger in_w = snap_w, in_h = snap_h;
            NSUInteger out_w = src.width, out_h = src.height;
            BOOL mfx_split = split && !layered; // the settle step puts this HUD on top
            id<MTLFXFrameInterpolatableScaler> link_scaler = nil;
            if (mtl4_fg_link_scaler_on() && mfx4_temporal && !fg_snap_from_pass
                && mfx4_temporal_k.in_w == (u64)in_w && mfx4_temporal_k.in_h == (u64)in_h
                && mfx4_temporal_k.out_w == (u64)out_w && mfx4_temporal_k.out_h == (u64)out_h) {
                link_scaler = (id<MTLFXFrameInterpolatableScaler>)mfx4_temporal;
            }
            BOOL proj_possible = fg_project_enabled && !fg_project_failed;
            int want_int_prev = (mtl4_fg_internal_prev_on() && mfx_split && !proj_possible) ? 1 : 0;
            int use_int_prev = 0;
            id<MTL4FXFrameInterpolator> fg4 = (id<MTL4FXFrameInterpolator>)mtl4_get_frame_interpolator(
                src.pixelFormat, MTLPixelFormatR32Float, fg_motion_snap.pixelFormat,
                mfx_split ? src.pixelFormat : MTLPixelFormatInvalid, src.pixelFormat,
                in_w, in_h, out_w, out_h, link_scaler, want_int_prev, &use_int_prev);
            if (fg4) fg_ui_color_extra_usage |= fg4.colorTextureUsage;
            if (mfx_split && (!fg4 || (src.usage & fg4.uiTextureUsage) != fg4.uiTextureUsage
                              || (fg_curr_color.usage & fg4.colorTextureUsage) != fg4.colorTextureUsage
                              || (fg_depth_r32f.usage & fg4.depthTextureUsage) != fg4.depthTextureUsage
                              || (fg_motion_snap.usage & fg4.motionTextureUsage) != fg4.motionTextureUsage)) {
                static dispatch_once_t m4_split_fb_once;
                dispatch_once(&m4_split_fb_once, ^{
                    fprintf(stderr, "hayt_metal: FG UI split fallback (mtl4): fg4=%d src_u=0x%lx/0x%lx cur_u=0x%lx/0x%lx\n",
                            fg4 != nil, (unsigned long)src.usage, (unsigned long)(fg4 ? fg4.uiTextureUsage : 0),
                            (unsigned long)fg_curr_color.usage, (unsigned long)(fg4 ? fg4.colorTextureUsage : 0));
                });
                BOOL keep_proj_split = fg_project_enabled && !fg_project_failed && fg_split_refusals < 8 && fg4
                    && fg_project_color_format(src.pixelFormat)
                    && (fg_curr_color.usage & fg4.colorTextureUsage) == fg4.colorTextureUsage
                    && (fg_depth_r32f.usage & fg4.depthTextureUsage) == fg4.depthTextureUsage
                    && (fg_motion_snap.usage & fg4.motionTextureUsage) == fg4.motionTextureUsage;
                mfx_split = NO;
                if (!keep_proj_split) split = NO;
                use_int_prev = 0;
                fg4 = (id<MTL4FXFrameInterpolator>)mtl4_get_frame_interpolator(
                    src.pixelFormat, MTLPixelFormatR32Float, fg_motion_snap.pixelFormat,
                    MTLPixelFormatInvalid, src.pixelFormat, in_w, in_h, out_w, out_h,
                    link_scaler, 0, NULL);
                if (fg4) fg_ui_color_extra_usage |= fg4.colorTextureUsage;
            }
            if (fg4
                && (fg_depth_r32f.usage & fg4.depthTextureUsage) == fg4.depthTextureUsage
                && (fg_motion_snap.usage & fg4.motionTextureUsage) == fg4.motionTextureUsage) {
                MTLTextureUsage col_u = MTLTextureUsageShaderRead | fg4.colorTextureUsage;
                MTLTextureUsage out_u = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget | fg4.outputTextureUsage;
                if (layered && ((fg_curr_color.usage & col_u) != col_u || !fg_settle_now())) layered = split = NO;
                BOOL fmt_ok = fg_project_color_format(src.pixelFormat);
                BOOL separate = fg_project_enabled && !fg_project_failed && a->overlay && overlay_pipeline
                    && fg_project_size(in_w, in_h, out_w, out_h)
                    && fmt_ok && fg_project_match(src, src.pixelFormat, out_w, out_h, MTLTextureUsageShaderRead);
                BOOL project = fg_project_enabled && !fg_project_failed && fmt_ok
                    && ((split && fg_project_size(in_w, in_h, out_w, out_h)
                         && fg_project_match(src, src.pixelFormat, out_w, out_h, MTLTextureUsageShaderRead))
                        || separate);
                // No HUD pass found: the settle step can keep the HUD still by itself, MetalFX moves it with the scene.
                BOOL unsplit = !project && !split && !a->overlay && fg_settle_unsplit_on() && fg_settle_now()
                    && fg_project_enabled && !fg_project_failed && fmt_ok && fg_project_size(in_w, in_h, out_w, out_h)
                    && fg_project_match(src, src.pixelFormat, out_w, out_h, MTLTextureUsageShaderRead);
                if (!project && !split && !a->overlay && !unsplit)
                    fg_settle_unsplit_missed(fmt_ok, fg_project_size(in_w, in_h, out_w, out_h),
                                             fg_project_match(src, src.pixelFormat, out_w, out_h, MTLTextureUsageShaderRead));
                project = project || unsplit;
                if (project) out_u |= MTLTextureUsageShaderWrite;
                BOOL cut = project && (fg_snap_reset || fg_snap_dt > 0.180f
                    || (fg_prev_time_ns && now_ns() - fg_prev_time_ns > 180000000ull));
                if (project) use_int_prev = 0;
                int prev_matches = atomic_load_explicit(&fg_prev_ready, memory_order_acquire)
                    && fg_prev_split == split && !cut
                    && fg_prev_color != nil
                    && fg_prev_w == (u64)out_w && fg_prev_h == (u64)out_h
                    && fg_prev_fmt == (u64)src.pixelFormat
                    && (fg_prev_usage & (u64)col_u) == (u64)col_u;
                fg_prev_split = split;
                if (!prev_matches || !made_target) {
                    fg_project_ready = fg_was_projected = NO;
                    fg_prev_ui_valid = NO;
                    id<MTLTexture> seed = mfx_ensure_private_tex(
                        &fg_prev_color, &fg_prev_w, &fg_prev_h, &fg_prev_fmt, &fg_prev_usage,
                        out_w, out_h, src.pixelFormat, col_u, nil);
                    if (seed) {
                        fg_seed_dst = seed;
                        fg_seeded_this_frame = 1;
                        atomic_store_explicit(&fg_prev_ready, 1, memory_order_release);
                        fg_need_reset = 1;
                        fg_timing_seed();
                    } else {
                        atomic_store_explicit(&fg_prev_ready, 0, memory_order_release);
                        fg_need_reset = 1;
                    }
                    made_target = nil;
                } else {
                    u64 now_fg = now_ns();
                    double elapsed_s = (fg_prev_time_ns > 0 && now_fg > fg_prev_time_ns)
                        ? (double)(now_fg - fg_prev_time_ns) * 1e-9 : (1.0 / 30.0);
                    double prev_ema = fg_ema_dt > 0.0 ? fg_ema_dt : (1.0 / 30.0);
                    fg_prev_time_ns = now_fg;
                    double gpu_s = fg_sample_gpu_s();
                    if (elapsed_s > 0.25) {
                        fg_need_reset = 1;
                        fg_ema_dt = 1.0 / 30.0;
                        spacing_load_reset(&fg_spacing_load);
                    } else {
                        double clamped_e = elapsed_s < 0.008 ? 0.008 : (elapsed_s > 0.125 ? 0.125 : elapsed_s);
                        fg_ema_dt = 0.85 * fg_ema_dt + 0.15 * clamped_e;
                    }
                    int hitch_skip = fg_hitch_skip_on();
                    int skip_interp = (hitch_skip && elapsed_s > prev_ema * 2.0 && elapsed_s > 0.080) || fg_too_fast();
                    int bail_hold = hitch_skip && elapsed_s > prev_ema * 1.35 && elapsed_s > 0.050;
                    if (skip_interp) {
                        fg_seed_dst = fg_prev_color;
                        fg_seeded_this_frame = 1;
                        fg_need_reset = 1;
                        fg_prev_ui_valid = NO;
                        made_target = nil;
                    } else {
                        if (fg_need_reset || fg_snap_reset) spacing_load_reset(&fg_spacing_load);
                        else spacing_load_update(&fg_spacing_load, elapsed_s, (double)a->waited_ns * 1e-9, gpu_s);
                        NSMutableArray *fg_retain = [NSMutableArray new];
                        id<MTLTexture> cur_c = mfx_ensure_private_tex(
                            &fg_curr_color, &fg_curr_w, &fg_curr_h, &fg_curr_fmt, &fg_curr_usage,
                            out_w, out_h, src.pixelFormat, col_u, fg_retain);
                        id<MTLTexture> out_c = mfx_ensure_private_tex(
                            &fg_interp_out, &fg_out_w, &fg_out_h, &fg_out_fmt, &fg_out_usage,
                            out_w, out_h, src.pixelFormat, out_u, fg_retain);
                        id<MTLTexture> later_c = job && job->thirds && project && fg_settle_now()
                            ? mfx_ensure_private_tex(&fg_later_out, &fg_later_w, &fg_later_h, &fg_later_fmt, &fg_later_usage,
                                                     out_w, out_h, src.pixelFormat, out_u, fg_retain) : nil;
                        int fg_slot = (int)(mtl4_pres_idx++ & (MTL4_PRES_RING - 1));
                        int ip_slot = (int)(mtl4_pres_idx++ & (MTL4_PRES_RING - 1));
                        int slots_ok = 0;
                        if (cur_c && out_c && mtl4_wait_sem(mtl4_pres_sem[fg_slot], "present_fg")) {
                            if (mtl4_wait_sem(mtl4_pres_sem[ip_slot], "present_fg_disp")) {
                                slots_ok = 1;
                            } else {
                                dispatch_semaphore_signal(mtl4_pres_sem[fg_slot]);
                            }
                        }
                        q4 = (id<MTL4CommandQueue>)mtl4_queue; // a failed wait may have replaced it
                        if (slots_ok) {
                            id<MTL4CommandQueue> async_fgq = mtl4_ensure_fg_queue_locked();
                            int fg_async = (async_fgq != nil && mtl4_fg_ev != nil);
                            int snap_slot = -1;
                            if (fg_async && !split) {
                                snap_slot = (int)(mtl4_pres_idx++ & (MTL4_PRES_RING - 1));
                                if (!mtl4_wait_sem(mtl4_pres_sem[snap_slot], "present_fg_snap")) {
                                    fg_async = 0;
                                    snap_slot = -1;
                                }
                                q4 = (id<MTL4CommandQueue>)mtl4_queue;
                            }
                            id<MTL4CommandQueue> fgq = fg_async ? async_fgq : q4;
                            if (mtl4_disp_done_val > 0) {
                                if (mtl4_disp_ev && mtl4_disp_ev.signaledValue < mtl4_disp_done_val) {
                                    if (fg_async && split) {
                                        hg_wait(fgq, mtl4_disp_ev, mtl4_disp_done_val);
                                    } else {
                                        hg_wait(q4, mtl4_disp_ev, mtl4_disp_done_val);
                                    }
                                }
                                mtl4_disp_done_val = 0;
                            }
                            residency_commit_dirty(NULL);

                            if (fg_async) {
                                if (mtl4_fg_done_val > 0 && mtl4_fg_ev) {
                                    if (mtl4_fg_ev.signaledValue < mtl4_fg_done_val) {
                                        hg_wait(q4, mtl4_fg_ev, mtl4_fg_done_val);
                                    }
                                    mtl4_fg_done_val = 0;
                                }
                                if (!split) {
                                    id<MTL4CommandAllocator> snalloc = (id<MTL4CommandAllocator>)mtl4_pres_alloc[snap_slot];
                                    id<MTL4CommandBuffer> cb_sn4 = (id<MTL4CommandBuffer>)mtl4_pres_cb[snap_slot];
                                    [snalloc reset];
                                    [cb_sn4 beginCommandBufferWithAllocator:snalloc];
                                    id<MTL4ComputeCommandEncoder> bce = [cb_sn4 computeCommandEncoder];
                                    [bce waitForFence:mtl4_fence beforeEncoderStages:MTLStageBlit];
                                    if (mtl4_rfence_armed) [bce waitForFence:mtl4_rfence beforeEncoderStages:MTLStageBlit];
                                    if (mtl4_need_queue_bar || atomic_exchange(&mtl4_post_fault_bar, 0)) {
                                        [bce barrierAfterQueueStages:MTLStageAll beforeStages:MTLStageBlit
                                                   visibilityOptions:MTL4VisibilityOptionDevice | MTL4VisibilityOptionResourceAlias];
                                        mtl4_need_queue_bar = 0;
                                    }
                                    [bce copyFromTexture:src sourceSlice:0 sourceLevel:0
                                            sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(out_w, out_h, 1)
                                               toTexture:cur_c destinationSlice:0 destinationLevel:0
                                       destinationOrigin:MTLOriginMake(0, 0, 0)];
                                    [bce updateFence:rl_next(&mtl4_fence, 0) afterEncoderStages:MTLStageBlit];
                                    [bce endEncoding];
                                    mtl4_rfence_armed = 0;
                                    mtl4_last_was_render = 0;
                                    rl_adjacent = 0;
                                    [cb_sn4 endCommandBuffer];
                                    NSMutableArray *sn_retain = [NSMutableArray new];
                                    if (src) [sn_retain addObject:src];
                                    [sn_retain addObject:cur_c];
                                    dispatch_semaphore_t snsem = mtl4_pres_sem[snap_slot];
                                    uint32_t sn_qgen = atomic_load_explicit(&mtl4_queue_gen, memory_order_relaxed);
                                    MTL4CommitOptions *snopts = [MTL4CommitOptions new];
                                    u64 al_sn = 0;
                                    AL_PART_M4(al_sn, snopts);
                                    [snopts addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
                                        (void)sn_retain;
                                        if (fb.error) {
                                            if (error_word) atomic_fetch_add(error_word, 1);
                                            mtl4_note_fault_gen("present_fg_snap", frame_id, sn_qgen, fb.error);
                                        }
                                        dispatch_semaphore_signal(snsem);
                                    }];
                                    hg_hand(q4, cb_sn4, snopts);
                                    mtl4_last_on_m3 = 0;
                                }
                                u64 fg_handoff_val = ++mtl4_xval;
                                hg_tell(q4, mtl4_xev, fg_handoff_val);
                                hg_wait(fgq, mtl4_xev, fg_handoff_val);
                            } else if (mtl4_fg_done_val > 0 && mtl4_fg_ev) {
                                if (mtl4_fg_ev.signaledValue < mtl4_fg_done_val) {
                                    hg_wait(q4, mtl4_fg_ev, mtl4_fg_done_val);
                                }
                                mtl4_fg_done_val = 0;
                            }

                            int clean = fg_clean();
                            float dt = (clean && fg_snap_dt > 0.0f && isfinite(fg_snap_dt)) ? fg_snap_dt : (float)elapsed_s;
                            if (dt < 0.004f) dt = 0.004f;
                            if (dt > 0.25f) dt = 0.25f;
                            double half_dt = fg_ema_dt * 0.35;
                            if (half_dt < 0.004) half_dt = 0.004;
                            if (half_dt > 0.014) half_dt = 0.014;

                            float mv_sx = fg_mv_scale_custom ? fg_mv_sx : fg_snap_mv_sx;
                            float mv_sy = fg_mv_scale_custom ? fg_mv_sy : fg_snap_mv_sy;
                            float near_p = (clean && isfinite(fg_snap_near) && fg_snap_near > 0.0f) ? fg_snap_near : 0.1f;
                            float far_p = (clean && isfinite(fg_snap_far) && fg_snap_far > near_p) ? fg_snap_far : 1000.0f;
                            float fov_d = (clean && isfinite(fg_snap_fov) && fg_snap_fov > 0.0f && fg_snap_fov < 180.0f) ? fg_snap_fov : 60.0f;

                            id<MTL4CommandAllocator> fgalloc = (id<MTL4CommandAllocator>)mtl4_pres_alloc[fg_slot];
                            id<MTL4CommandBuffer> cb_fg4 = (id<MTL4CommandBuffer>)mtl4_pres_cb[fg_slot];
                            [fgalloc reset];
                            [cb_fg4 beginCommandBufferWithAllocator:fgalloc];

                            id fg_gth = mtl4_gt_acquire(1500);
                            struct gt_rec fg_gtr[2];
                            int fg_gtn = 0;

                            if (!fg_async && !split) {
                                id<MTL4ComputeCommandEncoder> bce = [cb_fg4 computeCommandEncoder];
                                [bce waitForFence:mtl4_fence beforeEncoderStages:MTLStageBlit];
                                if (mtl4_rfence_armed) [bce waitForFence:mtl4_rfence beforeEncoderStages:MTLStageBlit];
                                if (mtl4_need_queue_bar || atomic_exchange(&mtl4_post_fault_bar, 0)) {
                                    [bce barrierAfterQueueStages:MTLStageAll beforeStages:MTLStageBlit
                                               visibilityOptions:MTL4VisibilityOptionDevice | MTL4VisibilityOptionResourceAlias];
                                    mtl4_need_queue_bar = 0;
                                }
                                [bce copyFromTexture:src sourceSlice:0 sourceLevel:0
                                        sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(out_w, out_h, 1)
                                           toTexture:cur_c destinationSlice:0 destinationLevel:0
                                   destinationOrigin:MTLOriginMake(0, 0, 0)];
                                [bce updateFence:rl_next(&mtl4_fence, 0) afterEncoderStages:MTLStageBlit];
                                [bce endEncoding];
                                mtl4_rfence_armed = 0;
                                rl_adjacent = 0;
                            }

                            BOOL reset_fg = fg_need_reset || fg_snap_reset;
                            BOOL settle = unsplit || (project && fg_settle_now()); // it takes fast motion too, so the motion guard does not count
                            // With the HUD in the picture MetalFX is no way out of a reset. None is needed: a cut never gets
                            // here (`cut`), and after a gap both pictures are real ones, so the step only goes without older motion.
                            BOOL risky = project && !unsplit && !layered && (reset_fg || (!settle && atomic_load(&fg_motion_hold)));
                            if (project) {
                                static int last_risk = -1;
                                static unsigned notices;
                                if (risky != last_risk && notices < 24) {
                                    fprintf(stderr, "hayt_metal: motion guard frame=%llu %s\n", frame_id,
                                            risky ? "MetalFX (motion or reset)" : "projection eligible");
                                    ++notices;
                                }
                                last_risk = risky;
                            }
                            id<MTLTexture> prev_c = fg_prev_color;
                            id<MTLBuffer> fgubuf = mtl4_pres_ubuf[fg_slot];
                            size_t fguused = 0;
                            if (fg_gth) {
                                [cb_fg4 writeTimestampIntoHeap:(id<MTL4CounterHeap>)fg_gth atIndex:0];
                                memset(&fg_gtr[0], 0, sizeof(fg_gtr[0]));
                                fg_gtr[0].kind = 0; fg_gtr[0].calls = 1;
                                fg_gtr[0].pipe = GT_MFX_FG; fg_gtr[0].pipes = 1; fg_gtr[0].last_pipe = GT_MFX_FG;
                            }
                            if (wire_near && project && settle && !risky) {
                                size_t *used = &fguused;
                                const float focal = 0.5f * (float)in_h / tanf(fov_d * (float)(M_PI / 360.0));
                                if (fg_wire_encode(cb_fg4, (id<MTL4ArgumentTable>)mtl4_at_pres_c, fg_depth_r32f, fg_motion_snap, wire_near,
                                                   mv_sx, mv_sy, focal, (float)(out_w * in_h) / (float)(out_h * in_w), fg_snap_depth_rev != 0,
                                                   ^u64(const void *bytes, size_t length) { return mtl4_pres_push(fgubuf, used, bytes, length, fg_retain, NULL); },
                                                   fg_async ? nil : mtl4_fence))
                                    [fg_retain addObject:wire_near];
                            }
                            BOOL projected = project && !risky && fg_project_encode_mtl4(
                                cb_fg4, (id<MTL4ArgumentTable>)mtl4_at_pres_c, fgubuf, &fguused,
                                cur_c, prev_c, src, out_c, fg_depth_r32f, fg_motion_snap,
                                mv_sx, mv_sy, fov_d, fg_snap_depth_rev != 0, reset_fg, fg_retain, fg_async, settle, unsplit, layered,
                                settle && !reset_fg ? later_c : nil);
                            BOOL repeated = !projected && ((split && !mfx_split) || (unsplit && fg_split_refusals < 8));
                            if (reset_fg) fg_split_refusals_reset();
                            fg_split_refused(((split && !mfx_split) || unsplit) && !reset_fg && !risky, projected);
                            fg_made_note(projected ? FG_MADE_HERE : repeated ? FG_MADE_REPEATED : FG_MADE_METALFX);
                            if (repeated) {
                                // MetalFX cannot take the HUD apart here, or would move it with the scene: show the picture again.
                                fg_project_ready = NO;
                                id<MTL4ComputeCommandEncoder> again = [cb_fg4 computeCommandEncoder];
                                if (!fg_async) {
                                    [again waitForFence:mtl4_fence beforeEncoderStages:MTLStageBlit];
                                    if (mtl4_rfence_armed) [again waitForFence:mtl4_rfence beforeEncoderStages:MTLStageBlit];
                                    if (mtl4_need_queue_bar || atomic_exchange(&mtl4_post_fault_bar, 0)) {
                                        [again barrierAfterQueueStages:MTLStageAll beforeStages:MTLStageBlit
                                                     visibilityOptions:MTL4VisibilityOptionDevice | MTL4VisibilityOptionResourceAlias];
                                        mtl4_need_queue_bar = 0;
                                    }
                                }
                                [again copyFromTexture:src toTexture:out_c];
                                if (!fg_async) {
                                    [again updateFence:rl_next(&mtl4_fence, 0) afterEncoderStages:MTLStageBlit];
                                    mtl4_rfence_armed = 0;
                                    mtl4_last_was_render = 0;
                                    rl_adjacent = 0;
                                }
                                [again endEncoding];
                            } else if (!projected) {
                                fg_project_ready = NO;
                                fg4.colorTexture = cur_c;
                                fg4.prevColorTexture = use_int_prev ? nil : prev_c;
                                fg4.depthTexture = fg_depth_r32f;
                                fg4.motionTexture = fg_motion_snap;
                                // The cache keys on UI format. Unsplit entries never bind UI.
                                if (mfx_split) {
                                    fg4.uiTexture = src;
                                    fg4.uiTextureComposited = YES;
                                }
                                fg4.outputTexture = out_c;
                                fg4.motionVectorScaleX = mv_sx;
                                fg4.motionVectorScaleY = mv_sy;
                                fg4.jitterOffsetX = 0.0f;
                                fg4.jitterOffsetY = 0.0f;
                                fg4.deltaTime = dt;
                                fg4.nearPlane = near_p;
                                fg4.farPlane = far_p;
                                fg4.fieldOfView = fov_d;
                                fg4.aspectRatio = (float)out_w / (float)out_h;
                                fg4.shouldResetHistory = reset_fg || fg_was_projected;
                                fg4.depthReversed = fg_snap_depth_rev ? YES : NO;
                                if (!fg_async) mtl4_sync_before_fx(cb_fg4);
                                fg4.fence = fg_async ? nil : mtl4_fence;
                                [fg4 encodeToCommandBuffer:cb_fg4];
                                fg4.colorTexture = nil; fg4.prevColorTexture = nil;
                                fg4.depthTexture = nil; fg4.motionTexture = nil;
                                if (mfx_split) fg4.uiTexture = nil;
                                fg4.outputTexture = nil;
                                if (!fg_async) {
                                    mtl4_need_queue_bar = 1;
                                    mtl4_rfence_armed = 0;
                                    mtl4_last_was_render = 0;
                                    rl_adjacent = 0;
                                }
                            } else if (settle) {
                                if (unsplit || layered) fg_ui_note_play();
                                static BOOL scene_said;
                                if (layered) ++fg_made_layered;
                                if (layered && !scene_said) {
                                    scene_said = YES;
                                    fprintf(stderr, "hayt_metal: FG scene: frames are made without the HUD, which goes on top (%lux%lu)\n", (unsigned long)out_w, (unsigned long)out_h);
                                }
                                static dispatch_once_t m4_settle_notice;
                                dispatch_once(&m4_settle_notice, ^{
                                    fprintf(stderr, "hayt_metal: FG settle active (mtl4, %lux%lu to %lux%lu%s%s)\n", (unsigned long)in_w, (unsigned long)in_h,
                                            (unsigned long)out_w, (unsigned long)out_h, fg_settle_mode() == 2 ? ", swapped every 8 s" : "", unsplit ? ", HUD kept still in the picture" : "");
                                });
                            } else if (!fg_was_projected) {
                                static dispatch_once_t m4_proj_notice;
                                dispatch_once(&m4_proj_notice, ^{
                                    fprintf(stderr, "hayt_metal: projected interpolation active (mtl4, %lux%lu to %lux%lu)\n",
                                            (unsigned long)in_w, (unsigned long)in_h,
                                            (unsigned long)out_w, (unsigned long)out_h);
                                });
                            }
                            // The car's shadow, over whatever made the picture. Not where it is a real one shown again.
                            if (sun_now && !repeated && !reset_fg && !cut) {
                                const BOOL thirds = projected && settle && later_c;
                                const FGSunPass sun = {
                                    .current = cur_c, .previous = prev_c, .ui = split && !layered ? src : nil, .motion = fg_motion_snap,
                                    .now = sun_now, .before = sun_before, .cover = layered ? fg_scene_cover : nil,
                                    .cut = projected && settle ? fg_flow_scene : nil, .sx = mv_sx, .sy = mv_sy,
                                };
                                size_t *used = &fguused;
                                u64 (^push)(const void *, size_t) = ^u64(const void *bytes, size_t length) {
                                    return mtl4_pres_push(fgubuf, used, bytes, length, fg_retain, NULL);
                                };
                                id<MTL4ArgumentTable> table = (id<MTL4ArgumentTable>)mtl4_at_pres_f;
                                id<MTLFence> wait = fg_async ? nil : mtl4_fence;
                                fg_sun_encode(cb_fg4, table, &sun, out_c, thirds ? 2.0f / 3.0f : 0.5f, push, wait);
                                if (thirds) fg_sun_encode(cb_fg4, table, &sun, later_c, 1.0f / 3.0f, push, wait);
                                [fg_retain addObject:sun_now];
                                [fg_retain addObject:sun_before];
                            }
                            if (fg_gth) {
                                [cb_fg4 writeTimestampIntoHeap:(id<MTL4CounterHeap>)fg_gth atIndex:1];
                                fg_gtn = 1;
                            }
                            fg_was_projected = projected || repeated; // MetalFX starts afresh after either
                            fg_need_reset = 0;


                            [cb_fg4 endCommandBuffer];
                            [fg_retain addObject:fg4];
                            [fg_retain addObject:cur_c];
                            [fg_retain addObject:out_c];
                            if (later_c) [fg_retain addObject:later_c];
                            if (prev_c) [fg_retain addObject:prev_c];
                            if (src) [fg_retain addObject:src];
                            if (fg_depth_r32f) [fg_retain addObject:fg_depth_r32f];
                            if (fg_motion_snap) [fg_retain addObject:fg_motion_snap];

                            u64 pace_id = before_fg ? frame_id : 0;
                            int pace_projected = projected ? 1 : 0;
                            dispatch_semaphore_t fgsem = mtl4_pres_sem[fg_slot];
                            struct gt_rec *fg_gtr_copy = NULL;
                            if (fg_gth && fg_gtn > 0) {
                                fg_gtr_copy = malloc(sizeof(fg_gtr[0]));
                                if (fg_gtr_copy) memcpy(fg_gtr_copy, &fg_gtr[0], sizeof(fg_gtr[0]));
                            }
                            uint32_t fg_qgen = fg_async
                                ? atomic_load_explicit(&mtl4_fg_gen, memory_order_relaxed)
                                : atomic_load_explicit(&mtl4_queue_gen, memory_order_relaxed);
                            MTL4CommitOptions *fgopts = [MTL4CommitOptions new];
                            u64 al_fg = 0;
                            AL_PART_M4(al_fg, fgopts);
                            [fgopts addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
                                (void)fg_retain;
                                if (fb.error) {
                                    if (error_word) atomic_fetch_add(error_word, 1);
                                    if (fg_async) {
                                        mtl4_note_fg_fault_gen("present_fg", frame_id, fg_qgen, fb.error);
                                    } else {
                                        mtl4_note_fault_gen("present_fg", frame_id, fg_qgen, fb.error);
                                    }
                                    step_marks_say(fg_gth, fg_gtr_copy, fg_gtr_copy ? 1 : 0, "made frame", frame_id, fb.error);
                                } else if (gpu_word && fb.GPUEndTime > fb.GPUStartTime && (fb.GPUEndTime - fb.GPUStartTime) < 60.0) {
                                    u64 cb_ns = (u64)((fb.GPUEndTime - fb.GPUStartTime) * 1e9);
                                    if (pace_id) fprintf(stderr, "pace32 interp frame=%llu projected=%d gpu_ns=%llu\n", pace_id, pace_projected, cb_ns);
                                    atomic_fetch_add(gpu_word, cb_ns);
                                }
                                if (fg_gth) mtl4_gt_account_and_release(fg_gth, fg_gtr_copy, fg_gtr_copy ? fg_gtn : 0);
                                free(fg_gtr_copy);
                                dispatch_semaphore_signal(fgsem);
                            }];
                            hg_hand(fgq, cb_fg4, fgopts);
                            if (fg_async) {
                                u64 fg_done = atomic_fetch_add_explicit(&mtl4_fg_val, 1, memory_order_acq_rel) + 1;
                                hg_tell(fgq, mtl4_fg_ev, fg_done);
                                mtl4_fg_done_val = fg_done;
                                fg_async_committed = 1;
                            } else {
                                mtl4_last_on_m3 = 0;
                            }

                            u64 fg_seq = ++fg_interp_count;
                            if (fg_seq == 1) {
                                fprintf(stderr, "hayt_metal: %s 4 Frame Generation active (world=%lux%lu fmt=%lu, mv/depth=%lux%lu, ui_split=%d, drawable=%lux%lu)\n",
                                        projected ? "Projected" : "MetalFX",
                                        (unsigned long)out_w, (unsigned long)out_h, (unsigned long)src.pixelFormat,
                                        (unsigned long)in_w, (unsigned long)in_h, (int)split,
                                        (unsigned long)made_target.width, (unsigned long)made_target.height);
                            }
                            if (mfx_split && !projected) {
                                static dispatch_once_t m4_ui_split_once;
                                dispatch_once(&m4_ui_split_once, ^{
                                    fprintf(stderr, "hayt_metal: FG single-plane UI split active (mtl4, %lux%lu fmt=%lu)\n",
                                            (unsigned long)out_w, (unsigned long)out_h, (unsigned long)src.pixelFormat);
                                });
                            }

                            fg_disp_ready = 1;
                            disp_fg_kind = HUD_FG_METALFX;
                            disp_ip_slot = ip_slot;
                            disp_cur_c = cur_c;
                            disp_out_c = out_c;
                            disp_later = projected && settle && !reset_fg ? later_c : nil;
                            if (disp_later) {
                                disp_out_row[0] = out_c;
                                disp_out_row[1] = disp_later;
                                disp_made_count = 2;
                                static dispatch_once_t m4_thirds_notice;
                                dispatch_once(&m4_thirds_notice, ^{
                                    fprintf(stderr, "hayt_metal: FG factor 3 active (mtl4, %lux%lu to %lux%lu)\n",
                                            (unsigned long)in_w, (unsigned long)in_h, (unsigned long)out_w, (unsigned long)out_h);
                                });
                            }
                            disp_prev_c = prev_c;
                            disp_depth_tex = fg_depth_r32f;
                            disp_motion_tex = fg_motion_snap;
                            disp_reset_fg = reset_fg;
                            disp_risky = risky;
                            disp_projected = projected;
                            disp_settled = projected && settle;
                            disp_mv_sx = mv_sx;
                            disp_mv_sy = mv_sy;
                            disp_depth_rev = fg_snap_depth_rev;
                            disp_half_dt = half_dt;
                            disp_bail_hold = bail_hold;

                            present_src = split ? src : cur_c;
                            id<MTLTexture> tmp_t = fg_prev_color; fg_prev_color = fg_curr_color; fg_curr_color = tmp_t;
                            u64 tmp_u;
                            tmp_u = fg_prev_w; fg_prev_w = fg_curr_w; fg_curr_w = tmp_u;
                            tmp_u = fg_prev_h; fg_prev_h = fg_curr_h; fg_curr_h = tmp_u;
                            tmp_u = fg_prev_fmt; fg_prev_fmt = fg_curr_fmt; fg_curr_fmt = tmp_u;
                            tmp_u = fg_prev_usage; fg_prev_usage = fg_curr_usage; fg_curr_usage = tmp_u;
                            fg_paced_real = bail_hold ? 0 : 1;
                            fg_pace_dt = bail_hold ? 0.0 : half_dt;
                        } else {
                            made_target = nil;
                        }
                    }
                }
            } else {
                made_target = nil;
            }
        } else if (!rs_handled) {
            atomic_store_explicit(&fg_prev_ready, 0, memory_order_release);
            fg_need_reset = 1;
            made_target = nil;
        }
    }
    // Redstone can advance its history without presenting an interpolated frame.
    // The shorter hitch hold also keeps the frame that was made.
    if (fg_project_enabled && !rs_history_advanced && !fg_seeded_this_frame && !fg_paced_real && !disp_bail_hold) {
        fg_drop_projection();
        atomic_store_explicit(&fg_prev_ready, 0, memory_order_release);
        fg_need_reset = 1;
    }

    if (mfx_fg_enabled && !fg_disp_ready) fg_made_note(FG_MADE_NONE);
    fg_settled_last = disp_settled;

    if (__builtin_expect(fg_seeded_this_frame && fg_seed_dst != nil && present_src != nil, 0)) {
        int seed_slot = (int)(mtl4_pres_idx++ & (MTL4_PRES_RING - 1));
        if (mtl4_wait_sem(mtl4_pres_sem[seed_slot], "present_fg_seed")) {
            if (mtl4_disp_done_val > 0) {
                if (mtl4_disp_ev && mtl4_disp_ev.signaledValue < mtl4_disp_done_val) {
                    hg_wait(q4, mtl4_disp_ev, mtl4_disp_done_val);
                }
                mtl4_disp_done_val = 0;
            }
            if (mtl4_fg_done_val > 0) {
                if (mtl4_fg_ev && mtl4_fg_ev.signaledValue < mtl4_fg_done_val) {
                    hg_wait(q4, mtl4_fg_ev, mtl4_fg_done_val);
                }
                mtl4_fg_done_val = 0;
            }
            residency_commit_dirty(NULL);

            id<MTLTexture> seed_src = split ? fg_curr_color : present_src;
            id<MTL4CommandAllocator> salloc = (id<MTL4CommandAllocator>)mtl4_pres_alloc[seed_slot];
            id<MTL4CommandBuffer> cb_seed4 = (id<MTL4CommandBuffer>)mtl4_pres_cb[seed_slot];
            [salloc reset];
            [cb_seed4 beginCommandBufferWithAllocator:salloc];

            id<MTL4ComputeCommandEncoder> sce = [cb_seed4 computeCommandEncoder];
            [sce waitForFence:mtl4_fence beforeEncoderStages:MTLStageBlit];
            if (mtl4_rfence_armed) [sce waitForFence:mtl4_rfence beforeEncoderStages:MTLStageBlit];
            if (mtl4_need_queue_bar || atomic_exchange(&mtl4_post_fault_bar, 0)) {
                [sce barrierAfterQueueStages:MTLStageAll beforeStages:MTLStageBlit
                           visibilityOptions:MTL4VisibilityOptionDevice | MTL4VisibilityOptionResourceAlias];
                mtl4_need_queue_bar = 0;
            }
            [sce copyFromTexture:seed_src sourceSlice:0 sourceLevel:0
                    sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(present_src.width, present_src.height, 1)
                       toTexture:fg_seed_dst destinationSlice:0 destinationLevel:0
               destinationOrigin:MTLOriginMake(0, 0, 0)];
            [sce updateFence:rl_next(&mtl4_fence, 0) afterEncoderStages:MTLStageBlit];
            [sce endEncoding];
            mtl4_rfence_armed = 0;
            mtl4_last_was_render = 0;
            rl_adjacent = 0;

            [cb_seed4 endCommandBuffer];
            NSMutableArray *seed_retain = [NSMutableArray new];
            if (seed_src) [seed_retain addObject:seed_src];
            [seed_retain addObject:fg_seed_dst];
            dispatch_semaphore_t ssem = mtl4_pres_sem[seed_slot];
            uint32_t seed_qgen = atomic_load_explicit(&mtl4_queue_gen, memory_order_relaxed);
            MTL4CommitOptions *sopts = [MTL4CommitOptions new];
            u64 al_seed = 0;
            AL_PART_M4(al_seed, sopts);
            [sopts addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
                (void)seed_retain;
                if (fb.error) {
                    if (error_word) atomic_fetch_add(error_word, 1);
                    mtl4_note_fault_gen("present_fg_seed", frame_id, seed_qgen, fb.error);
                }
                dispatch_semaphore_signal(ssem);
            }];
            hg_hand(q4, cb_seed4, sopts);
            mtl4_last_on_m3 = 0;
        }
    }

    // Stage 2: cross-queue handoff from q4 (render + FG compute) to dq4 (display queue).
    q4 = (id<MTL4CommandQueue>)mtl4_queue; // a wait for a slot above may have replaced it
    u64 handoff_val = ++mtl4_xval;
    hg_tell(q4, mtl4_xev, handoff_val);
    // With frame generation its two presents are handed over together.
    const int in_turn = !job && present_when_done();
    const u64 fg_wait_val = (fg_async_committed && mtl4_fg_done_val > 0 && mtl4_fg_ev) ? mtl4_fg_done_val : 0;
    __block void (^show_made)(id<MTL4CommandQueue>) = nil;

    // Stage 3a: compose the generated picture(s) on the display queue.
    // A row: Redstone's, or MetalFX's two (HAYT_METALFX_FG_FACTOR=3; disp_later is only there with a job that has room for it).
    const BOOL disp_in_row = disp_use_row || disp_later != nil;
    int made_count_eff = (job && disp_in_row) ? disp_made_count : (fg_disp_ready && made_target ? 1 : 0);
    NSString *paired_shot_path = (visual_shot_fg_enabled() && fg_disp_ready && made_target && made_count_eff > 0 && pipeline)
        ? visual_shot_next_path() : nil;
    BOOL made_submitted = fg_disp_ready && made_target && made_count_eff > 0;
    BOOL ane_real_first = (rs_ane_async && job != nil && made_submitted);
    if (!in_turn) {
        hg_wait(dq4, mtl4_xev, handoff_val);
        if (fg_wait_val > 0 && !ane_real_first) hg_wait(dq4, mtl4_fg_ev, fg_wait_val);
    }

    id<MTLTexture> __strong *disp_out_row_p = disp_out_row;
    void (^submit_made_cb)(void) = ^{
        id<MTL4CommandAllocator> ialloc = (id<MTL4CommandAllocator>)mtl4_pres_alloc[disp_ip_slot];
        id<MTL4CommandBuffer> cb_i4 = (id<MTL4CommandBuffer>)mtl4_pres_cb[disp_ip_slot];
        id<MTLBuffer> iubuf = mtl4_pres_ubuf[disp_ip_slot];
        size_t iuused = 0;
        NSMutableArray *disp_i_retain = [NSMutableArray new];
        if (disp_out_c) [disp_i_retain addObject:disp_out_c];
        if (disp_in_row) {
            for (int ri = 0; ri < made_count_eff; ri++)
                if (disp_out_row_p[ri]) [disp_i_retain addObject:disp_out_row_p[ri]];
        }
        if (disp_cur_c) [disp_i_retain addObject:disp_cur_c];
        if (disp_prev_c) [disp_i_retain addObject:disp_prev_c];
        if (split && src) [disp_i_retain addObject:src];

        [ialloc reset];
        [cb_i4 beginCommandBufferWithAllocator:ialloc];
        if (job) [cb_i4 useResidencySet:job->residency];

        NSMutableArray *disp_i_unres = nil;
        id<MTLTexture> vshot_i_tex = nil;
        NSString *vshot_i_path = paired_shot_path ? visual_shot_fg_path_for(paired_shot_path) : nil;
        for (int row_i = 0; row_i < made_count_eff; row_i++) {
            id<MTLTexture> row_src = (disp_in_row && disp_out_row_p[row_i]) ? disp_out_row_p[row_i] : disp_out_c;
            id<MTLTexture> itarget = (job && disp_in_row) ? job->picture[fg_present_made_slot((unsigned)row_i)] : made_target;
            MTLViewport iviewport = picture_viewport(itarget.width, itarget.height, fit, row_src.width, row_src.height);
            id<MTLTexture> iscaled = (filter == 2)
                ? mtl4_fx4_prepare(row_src, itarget.pixelFormat, (NSUInteger)iviewport.width, (NSUInteger)iviewport.height, &disp_i_retain)
                : nil;
            if (iscaled) {
                residency_commit_dirty(NULL);
                id<MTL4ComputeCommandEncoder> sbc = [cb_i4 computeCommandEncoder];
                if (mtl4_disp_fence_armed) [sbc waitForFence:mtl4_disp_fence beforeEncoderStages:MTLStageBlit];
                [sbc copyFromTexture:row_src toTexture:fx4_in];
                [sbc updateFence:mtl4_disp_fence afterEncoderStages:MTLStageBlit];
                [sbc endEncoding];
                id<MTL4FXSpatialScaler> ss4 = (id<MTL4FXSpatialScaler>)fx4_scaler;
                ss4.colorTexture = fx4_in;
                ss4.outputTexture = fx4_out;
                ss4.inputContentWidth = fx4_iw;
                ss4.inputContentHeight = fx4_ih;
                ss4.fence = mtl4_disp_fence;
                [ss4 encodeToCommandBuffer:cb_i4];
                ss4.colorTexture = nil; ss4.outputTexture = nil;
            }

            MTL4RenderPassDescriptor *ipass = [MTL4RenderPassDescriptor new];
            ipass.colorAttachments[0].texture = itarget;
            ipass.colorAttachments[0].storeAction = MTLStoreActionStore;
            ipass.colorAttachments[0].loadAction = fit ? MTLLoadActionClear : MTLLoadActionDontCare;
            if (fit) ipass.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
            id<MTL4RenderCommandEncoder> ienc = [cb_i4 renderCommandEncoderWithDescriptor:ipass];
            if (fit) {
                [ienc setViewport:iviewport];
                [ienc setScissorRect:(MTLScissorRect){ (NSUInteger)iviewport.originX, (NSUInteger)iviewport.originY,
                                                       (NSUInteger)iviewport.width, (NSUInteger)iviewport.height }];
            }
            if (iscaled) {
                [ienc barrierAfterQueueStages:MTLStageAll beforeStages:MTLStageFragment
                            visibilityOptions:MTL4VisibilityOptionDevice];
            }
            [ienc setArgumentTable:at_v atStages:MTLRenderStageVertex];
            [ienc setArgumentTable:at_f atStages:MTLRenderStageFragment];
            id<MTLRenderPipelineState> guard_pso = split ? fg_guard_split_pipeline : fg_guard_pipeline;
            id<MTLRenderPipelineState> edge_pso = split ? fg_edge_split_pipeline : fg_edge_pipeline;
            uint64_t linear_addr = 0;
            uint64_t params_addr = 0;
            if (guard_pso && disp_prev_c && !disp_reset_fg && !disp_settled && (!split || src)) {
                BOOL edge = edge_pso && disp_risky && !disp_projected && disp_depth_tex && disp_motion_tex;
                uint32_t linear = (filter == 1);
                [ienc setRenderPipelineState:edge ? edge_pso : guard_pso];
                if (edge) {
                    float params[4] = { disp_mv_sx, disp_mv_sy, (float)disp_depth_rev, 0.0f };
                    [at_f setTexture:disp_motion_tex.gpuResourceID atIndex:3];
                    [at_f setTexture:disp_depth_tex.gpuResourceID atIndex:4];
                    if (split) [at_f setTexture:src.gpuResourceID atIndex:5];
                    params_addr = mtl4_pres_push(iubuf, &iuused, params, sizeof(params), disp_i_retain, &disp_i_unres);
                    [at_f setAddress:params_addr atIndex:1];
                    [disp_i_retain addObject:disp_depth_tex];
                    [disp_i_retain addObject:disp_motion_tex];
                    static dispatch_once_t m4_edge_notice;
                    dispatch_once(&m4_edge_notice, ^{
                        fprintf(stderr, "hayt_metal: FG motion edge guard active (mtl4)\n");
                    });
                } else if (split) {
                    [at_f setTexture:src.gpuResourceID atIndex:3];
                }
                [at_f setTexture:disp_prev_c.gpuResourceID atIndex:1];
                [at_f setTexture:disp_cur_c.gpuResourceID atIndex:2];
                linear_addr = mtl4_pres_push(iubuf, &iuused, &linear, sizeof(linear), disp_i_retain, &disp_i_unres);
                [at_f setAddress:linear_addr atIndex:0];
            } else {
                [ienc setRenderPipelineState:(filter == 1 && present_linear_pipeline) ? present_linear_pipeline : pipeline];
            }
            [at_f setTexture:(iscaled ?: row_src).gpuResourceID atIndex:0];
            [ienc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            if (a->overlay && overlay_pipeline) {
                id<MTLTexture> ov = OBJ(a->overlay);
                if (ov) [disp_i_retain addObject:ov];
                [ienc setRenderPipelineState:overlay_pipeline];
                [at_f setTexture:ov.gpuResourceID atIndex:0];
                [ienc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            }
            if (fps_overlay_enabled() && fps_hud_pipeline && fg_hud_saved && fg_hud_tex) {
                [disp_i_retain addObject:fg_hud_tex];
                fit_fps_hud_rect(&fg_hud_last, fg_hud_tex, itarget.width, iviewport.width, iviewport.height);
                uint64_t ha = mtl4_pres_push(iubuf, &iuused, &fg_hud_last, sizeof(fg_hud_last), disp_i_retain, &disp_i_unres);
                if (ha) {
                    [ienc setRenderPipelineState:fps_hud_pipeline];
                    [at_v setAddress:ha atIndex:0];
                    [at_f setTexture:fg_hud_tex.gpuResourceID atIndex:0];
                    [ienc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
                }
            }
            mtl4_draw_panels(ienc, at_v, at_f, iubuf, &iuused, iviewport, disp_i_retain, &disp_i_unres);
            if (iscaled) {
                [ienc updateFence:mtl4_disp_fence afterEncoderStages:MTLStageFragment];
                mtl4_disp_fence_armed = 1;
            }
            [ienc endEncoding];
            if (row_i == (made_count_eff / 2) && vshot_i_path && (iscaled || row_src)) {
                id<MTLTexture> isrc = iscaled ?: row_src;
                vshot_i_tex = visual_shot_make_tex(device, isrc.width, isrc.height);
                if (vshot_i_tex) {
                    make_resident(vshot_i_tex);
                    [disp_i_retain addObject:vshot_i_tex];
                    if (!disp_i_unres) disp_i_unres = [NSMutableArray new];
                    [disp_i_unres addObject:vshot_i_tex];
                    MTL4RenderPassDescriptor *ispass = [MTL4RenderPassDescriptor new];
                    ispass.colorAttachments[0].texture = vshot_i_tex;
                    ispass.colorAttachments[0].loadAction = MTLLoadActionDontCare;
                    ispass.colorAttachments[0].storeAction = MTLStoreActionStore;
                    id<MTL4RenderCommandEncoder> isenc = [cb_i4 renderCommandEncoderWithDescriptor:ispass];
                    if (isenc) {
                        [isenc setArgumentTable:at_v atStages:MTLRenderStageVertex];
                        [isenc setArgumentTable:at_f atStages:MTLRenderStageFragment];
                        // Re-bind all fragment inputs explicitly; fps_hud_pipeline, overlay, and panels in ienc overwrite at_f.
                        [at_f setTexture:isrc.gpuResourceID atIndex:0];
                        if (guard_pso && disp_prev_c && !disp_reset_fg && !disp_settled && (!split || src)) {
                            BOOL edge = edge_pso && disp_risky && !disp_projected && disp_depth_tex && disp_motion_tex;
                            [isenc setRenderPipelineState:edge ? edge_pso : guard_pso];
                            [at_f setTexture:disp_prev_c.gpuResourceID atIndex:1];
                            [at_f setTexture:disp_cur_c.gpuResourceID atIndex:2];
                            [at_f setAddress:linear_addr atIndex:0];
                            if (edge) {
                                [at_f setTexture:disp_motion_tex.gpuResourceID atIndex:3];
                                [at_f setTexture:disp_depth_tex.gpuResourceID atIndex:4];
                                if (split) [at_f setTexture:src.gpuResourceID atIndex:5];
                                [at_f setAddress:params_addr atIndex:1];
                            } else if (split) {
                                [at_f setTexture:src.gpuResourceID atIndex:3];
                            }
                        } else {
                            [isenc setRenderPipelineState:(filter == 1 && present_linear_pipeline) ? present_linear_pipeline : pipeline];
                        }
                        [isenc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                        if (a->overlay && overlay_pipeline) {
                            id<MTLTexture> ov = OBJ(a->overlay);
                            [isenc setRenderPipelineState:overlay_pipeline];
                            [at_f setTexture:ov.gpuResourceID atIndex:0];
                            [isenc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                        }
                        [isenc endEncoding];
                    }
                    residency_commit_dirty(NULL);
                }
            }
        }
        [cb_i4 endCommandBuffer];

        dispatch_semaphore_t isem = mtl4_pres_sem[disp_ip_slot];
        __block uint32_t idisp_gen = atomic_load_explicit(&mtl4_disp_gen, memory_order_relaxed);
        MTL4CommitOptions *iopts = [MTL4CommitOptions new];
        u64 al_i = 0;
        // Not one that waits for the Neural Engine behind the title's own picture: that wait is not the chip's.
        const BOOL al_counts = !ane_real_first;
        if (al_counts) AL_PART_M4(al_i, iopts);
        __block u64 interp_commit_ns = now_ns();
        BOOL fb_use_row = disp_use_row;
        int fb_made_count = made_count_eff;
        FGPair fb_pair = disp_plan_pair;
        HaytNeuralAbortBox *fb_ane_abort = disp_ane_abort;
        if (fb_use_row) fb_pair.given = CACurrentMediaTime();
        [iopts addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
            (void)disp_i_retain;
            BOOL ane_aborted = (fb_ane_abort && atomic_load_explicit(&fb_ane_abort->aborted, memory_order_acquire) != 0);
            visual_shot_finish(vshot_i_tex, vshot_i_path, frame_id, fb.error == nil && !ane_aborted);
            mtl4_slow_note("present of a made frame", interp_commit_ns, 0, 0, fb.GPUStartTime, fb.GPUEndTime);
            if (disp_i_unres) { for (id<MTLAllocation> al in disp_i_unres) unresident(al); }
            if (fb.error) {
                if (error_word) atomic_fetch_add(error_word, 1);
                mtl4_note_fault_gen("present_fg_disp", frame_id, idisp_gen, fb.error);
            }
            if (al_counts) al_pair_over('g', frame_id, fb.GPUStartTime, fb.GPUEndTime, !fb.error);
            if (fb_use_row && !ane_aborted && fb.error == nil && fb.GPUEndTime > 0) {
                FGPair dp = fb_pair;
                dp.begun = fb.GPUStartTime > 0 ? fb.GPUStartTime : dp.given;
                dp.ready = fb.GPUEndTime;
                if (job) {
                    job->gpu_given_s = dp.given;
                    job->gpu_begun_s = dp.begun;
                    job->gpu_ready_s = dp.ready;
                }
                os_unfair_lock_lock(&rs_fg_plan_lock);
                plan_done(&rs_fg_plan, &dp);
                os_unfair_lock_unlock(&rs_fg_plan_lock);
            }
            if (job) {
                for (int ri = 0; ri < fb_made_count; ri++)
                    fg_present_composed(job, fg_present_made_slot((unsigned)ri), fb.error == nil && !ane_aborted);
            }
            dispatch_semaphore_signal(isem);
        }];
        if (!job && !disp_bail_hold && spacing_enabled()) {
            int was_slow = spacing_slow;
            int vrr_high = spacing_display_vrr_high_hz();
            spacing_slow = spacing_load_active(&fg_spacing_load, was_slow && !disp_reset_fg, vrr_high);
            if (spacing_slow) {
                spacing_note_active(vrr_high);
                disp_half_dt = spacing_pair(drawable_interp, drawable, frame_id, fg_ema_dt, disp_reset_fg || !was_slow);
                fg_pace_dt = disp_half_dt;
            } else if (was_slow) {
                os_unfair_lock_lock(&spacing_lock);
                spacing_delay(&spacing, 0, 1);
                os_unfair_lock_unlock(&spacing_lock);
            }
        } else if (spacing_slow && !spacing_enabled()) {
            spacing_slow = 0;
            os_unfair_lock_lock(&spacing_lock);
            spacing_delay(&spacing, 0, 1);
            os_unfair_lock_unlock(&spacing_lock);
        }
        if (al_counts) al_sends(frame_id, 0);
        if (job) {
            for (int ri = 0; ri < made_count_eff; ri++)
                dispatch_group_enter(job->users);
            hg_hand(dq4, cb_i4, iopts);
        } else {
            if (before_fg) pace_display(drawable_interp, frame_id, 1);
            id<CAMetalDrawable> made = drawable_interp;
            void (^show_it)(id<MTL4CommandQueue>) = ^(id<MTL4CommandQueue> to) {
                interp_commit_ns = now_ns();
                idisp_gen = atomic_load_explicit(&mtl4_disp_gen, memory_order_relaxed);
                const double when = in_turn ? on_step_show(made, frame_id) : 0;
                hg_picture(to, made);
                hg_hand(to, cb_i4, iopts);
                hg_show(to, made, 0, when, nil, 0);
            };
            if (in_turn) show_made = show_it;
            else show_it(dq4);
        }
        for (int ri = 0; !disp_use_row && ri < made_count_eff; ri++)
            fg_note_shown_kind(disp_fg_kind ? disp_fg_kind : HUD_FG_METALFX);
    };

    if (made_submitted && !ane_real_first) {
        submit_made_cb();
    } else if (!made_submitted && fg_disp_ready) {
        dispatch_semaphore_signal(mtl4_pres_sem[disp_ip_slot]);
    }

    // Stage 3b: compose the rendered picture on the display queue.
    int rp_slot = (int)(mtl4_pres_idx++ & (MTL4_PRES_RING - 1));
    if (!mtl4_wait_sem(mtl4_pres_sem[rp_slot], "present_real")) {
        if (ane_real_first) {
            dispatch_semaphore_signal(mtl4_pres_sem[disp_ip_slot]);
        } else if (job && made_submitted) {
            u64 disp_done = atomic_fetch_add_explicit(&mtl4_disp_val, 1, memory_order_acq_rel) + 1;
            mtl4_disp_done_val = disp_done;
            hg_tell(dq4, mtl4_disp_ev, disp_done);
        }
        if (show_made)
            present_in_turn((id<MTLSharedEvent>)mtl4_xev, handoff_val, mtl4_wait_secs(), ^{
                pthread_mutex_lock(&mtl4_disp_commit_lock);
                id<MTL4CommandQueue> to = (id<MTL4CommandQueue>)mtl4_disp_queue;
                hg_wait(to, mtl4_xev, handoff_val);
                if (fg_wait_val > 0 && mtl4_fg_ev) hg_wait(to, mtl4_fg_ev, fg_wait_val);
                show_made(to);
                pthread_mutex_unlock(&mtl4_disp_commit_lock);
            });
        pthread_mutex_unlock(&submit_lock);
        a->width = target.width; a->height = target.height;
        a->cpu_ns = now_ns() - start; a->ok = 1;
        return YES;
    }
    id<MTL4CommandAllocator> ralloc = (id<MTL4CommandAllocator>)mtl4_pres_alloc[rp_slot];
    id<MTL4CommandBuffer> cb_r4 = (id<MTL4CommandBuffer>)mtl4_pres_cb[rp_slot];
    id<MTLBuffer> rubuf = mtl4_pres_ubuf[rp_slot];
    size_t ruused = 0;
    NSMutableArray *real_retain = [NSMutableArray new];
    if (present_src) [real_retain addObject:present_src];
    [ralloc reset];
    [cb_r4 beginCommandBufferWithAllocator:ralloc];
    if (job) [cb_r4 useResidencySet:job->residency];

#ifdef HAYT_HAVE_FSR4
    if (fsr4_requested() && atomic_fetch_add(&fsr4_presents, 1) == 1799 && !atomic_load(&fsr4_encoded))
        fprintf(stderr, "hayt_metal: FSR 4 requested but no neural frame encoded in 1800 presents; check the temporal input path\n");
#endif

    id<MTLTexture> plane = pipeline ? present_src : nil;
    id<MTLTexture> scaled = (filter == 2 && plane)
        ? mtl4_fx4_prepare(plane, target.pixelFormat, (NSUInteger)viewport.width, (NSUInteger)viewport.height, &real_retain)
        : nil;
    if (scaled) {
        residency_commit_dirty(NULL);
        id<MTL4ComputeCommandEncoder> fbc = [cb_r4 computeCommandEncoder];
        if (mtl4_disp_fence_armed) [fbc waitForFence:mtl4_disp_fence beforeEncoderStages:MTLStageBlit];
        [fbc copyFromTexture:plane toTexture:fx4_in];
        [fbc updateFence:mtl4_disp_fence afterEncoderStages:MTLStageBlit];
        [fbc endEncoding];
        id<MTL4FXSpatialScaler> ss4 = (id<MTL4FXSpatialScaler>)fx4_scaler;
        ss4.colorTexture = fx4_in;
        ss4.outputTexture = fx4_out;
        ss4.inputContentWidth = fx4_iw;
        ss4.inputContentHeight = fx4_ih;
        ss4.fence = mtl4_disp_fence;
        [ss4 encodeToCommandBuffer:cb_r4];
        ss4.colorTexture = nil; ss4.outputTexture = nil;
    }

    MTL4RenderPassDescriptor *rpass = [MTL4RenderPassDescriptor new];
    rpass.colorAttachments[0].texture = target;
    rpass.colorAttachments[0].storeAction = MTLStoreActionStore;
    if (fit) {
        rpass.colorAttachments[0].loadAction = MTLLoadActionClear;
        rpass.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
    } else if (pipeline) {
        rpass.colorAttachments[0].loadAction = MTLLoadActionDontCare;
    } else {
        double f = (double)(frame_id % 240) / 240.0;
        rpass.colorAttachments[0].loadAction = MTLLoadActionClear;
        rpass.colorAttachments[0].clearColor = MTLClearColorMake(0.1 + 0.5 * f, 0.25, 0.6 - 0.5 * f, 1.0);
    }

    NSMutableArray *real_unres = nil;
    id<MTL4RenderCommandEncoder> renc = [cb_r4 renderCommandEncoderWithDescriptor:rpass];
    if (fit) {
        [renc setViewport:viewport];
        [renc setScissorRect:(MTLScissorRect){ (NSUInteger)viewport.originX, (NSUInteger)viewport.originY,
                                               (NSUInteger)viewport.width, (NSUInteger)viewport.height }];
    }
    if (scaled) {
        [renc barrierAfterQueueStages:MTLStageAll beforeStages:MTLStageFragment
                    visibilityOptions:MTL4VisibilityOptionDevice];
    }
    [renc setArgumentTable:at_v atStages:MTLRenderStageVertex];
    [renc setArgumentTable:at_f atStages:MTLRenderStageFragment];
    if (pipeline) {
        [renc setRenderPipelineState:(filter == 1 && present_linear_pipeline && !scaled) ? present_linear_pipeline : pipeline];
        [at_f setTexture:(scaled ?: plane).gpuResourceID atIndex:0];
        [renc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        if (a->overlay && overlay_pipeline) {
            id<MTLTexture> ov = OBJ(a->overlay);
            if (ov) [real_retain addObject:ov];
            [renc setRenderPipelineState:overlay_pipeline];
            [at_f setTexture:ov.gpuResourceID atIndex:0];
            [renc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        }
    }
    if (fps_overlay_enabled() && fps_hud_pipeline) {
        struct fps_hud_uniform hud;
        int fg_hud_kind = mfx_redstone_enabled ? HUD_FG_REDSTONE
            : ((mfx_fg_enabled && mfx_fg_ok && mfx_fg_mtl4_ok) ? HUD_FG_METALFX : HUD_FG_NONE);
        id<MTLTexture> hud_out = scaled ?: plane;
        uint32_t hud_pw = plane ? (uint32_t)plane.width : 0u;
        uint32_t hud_ph = plane ? (uint32_t)plane.height : 0u;
        uint32_t hud_ow = hud_out ? (uint32_t)hud_out.width : 0u;
        uint32_t hud_oh = hud_out ? (uint32_t)hud_out.height : 0u;
        id<MTLTexture> htex = update_fps_hud(&hud, fg_hud_kind, scaled != nil, a->pq != 0,
                                             hud_pw, hud_ph, hud_ow, hud_oh,
                                             target.width, viewport.width, viewport.height);
        if (htex) {
            [real_retain addObject:htex];
            fg_hud_last = hud;
            fg_hud_tex = htex;
            fg_hud_saved = 1;
            uint64_t ha = mtl4_pres_push(rubuf, &ruused, &hud, sizeof(hud), real_retain, &real_unres);
            if (ha) {
                [renc setRenderPipelineState:fps_hud_pipeline];
                [at_v setAddress:ha atIndex:0];
                [at_f setTexture:htex.gpuResourceID atIndex:0];
                [renc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
            }
        }
    }
    mtl4_draw_panels(renc, at_v, at_f, rubuf, &ruused, viewport, real_retain, &real_unres);
    if (scaled) {
        [renc updateFence:mtl4_disp_fence afterEncoderStages:MTLStageFragment];
        mtl4_disp_fence_armed = 1;
    }
    [renc endEncoding];
    id<MTLTexture> vshot_tex = nil;
    NSString *vshot_path = nil;
    int watch_slot = -1;
    uint64_t watch_seq = 0;
    if (pipeline && (scaled || plane)) {
        id<MTLTexture> ov_shot = (a->overlay && overlay_pipeline) ? OBJ(a->overlay) : nil;
        if (paired_shot_path) {
            visual_shot_encode_mtl4_path(cb_r4, at_v, at_f, scaled ?: plane,
                (filter == 1 && present_linear_pipeline && !scaled) ? present_linear_pipeline : pipeline,
                ov_shot, overlay_pipeline,
                frame_id, paired_shot_path, real_retain, &real_unres, &vshot_tex, &vshot_path);
        } else {
            visual_shot_encode_mtl4(cb_r4, at_v, at_f, scaled ?: plane,
                (filter == 1 && present_linear_pipeline && !scaled) ? present_linear_pipeline : pipeline,
                ov_shot, overlay_pipeline,
                frame_id, real_retain, &real_unres, &vshot_tex, &vshot_path);
        }
        watch_slot = flash_watch_encode_mtl4(cb_r4, at_v, at_f, scaled ?: plane,
            (filter == 1 && present_linear_pipeline && !scaled) ? present_linear_pipeline : pipeline,
            ov_shot, overlay_pipeline, target.pixelFormat, frame_id, real_retain, &watch_seq);
    }

    residency_commit_dirty(NULL);

    [cb_r4 endCommandBuffer];
    dispatch_semaphore_t rsem = mtl4_pres_sem[rp_slot];
    __block uint32_t rdisp_gen = atomic_load_explicit(&mtl4_disp_gen, memory_order_relaxed);
    NSMutableArray<id<MTLAllocation>> *real_defer_unres = defer_unresident_take();
    MTL4CommitOptions *ropts = [MTL4CommitOptions new];
    u64 al_r = 0;
    AL_PART_M4(al_r, ropts);
    __block u64 real_commit_ns = now_ns();
    al_sends(frame_id, 1);
    [ropts addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
        al_pair_over('p', frame_id, fb.GPUStartTime, fb.GPUEndTime, !fb.error);
        (void)real_retain;
        visual_shot_finish(vshot_tex, vshot_path, frame_id, fb.error == nil);
        flash_watch_finish(watch_slot, watch_seq, fb.error == nil);
        defer_unresident_drain(real_defer_unres);
        mtl4_slow_note("present", real_commit_ns, 0, 0, fb.GPUStartTime, fb.GPUEndTime);
        if (real_unres) { for (id<MTLAllocation> al in real_unres) unresident(al); }
        if (fb.error) {
            if (error_word) atomic_fetch_add(error_word, 1);
            mtl4_note_fault_gen("present_real", frame_id, rdisp_gen, fb.error);
        }
        if (job && !made_submitted && fb.error == nil && fb.GPUEndTime > 0 && job->gpu_ready_s <= 0.0) {
            job->gpu_given_s = job->called_s;
            job->gpu_begun_s = fb.GPUStartTime > 0 ? fb.GPUStartTime : fb.GPUEndTime;
            job->gpu_ready_s = fb.GPUEndTime;
        }
        if (job) fg_present_composed(job, FG_PRESENT_REAL, fb.error == nil);
        dispatch_semaphore_signal(rsem);
    }];

    if (!fg_paced_real && spacing_slow) {
        spacing_slow = 0;
        os_unfair_lock_lock(&spacing_lock);
        spacing_delay(&spacing, 0, 1);
        os_unfair_lock_unlock(&spacing_lock);
    }
    if (!job && before_fg) pace_display(drawable, frame_id, 0);
    u64 disp_done = atomic_fetch_add_explicit(&mtl4_disp_val, 1, memory_order_acq_rel) + 1;
    mtl4_disp_done_val = disp_done;
    void (^show)(id<MTL4CommandQueue>) = ^(id<MTL4CommandQueue> to) {
        hg_picture(to, drawable);
        hg_hand(to, cb_r4, ropts);
        hg_show(to, drawable, fg_paced_real ? (double)fg_pace_dt : 0, 0, mtl4_disp_ev, disp_done);
        mtl4_capture_scope_frame_boundary();
    };
    if (drawable) [drawable addPresentedHandler:^(id<MTLDrawable> d) { al_shown(frame_id, 1, d.presentedTime); }];
    if (drawable_interp) [drawable_interp addPresentedHandler:^(id<MTLDrawable> d) { al_shown(frame_id, 0, d.presentedTime); }];
    if (job) {
        dispatch_group_enter(job->users);
        hg_hand(dq4, cb_r4, ropts);
        if (ane_real_first) {
            if (fg_wait_val > 0 && mtl4_fg_ev) hg_wait(dq4, mtl4_fg_ev, fg_wait_val);
            submit_made_cb();
        }
        // This event protects FG inputs consumed by composition on dq4.
        // Output slot reuse is separately protected through the last copy.
        hg_tell(dq4, mtl4_disp_ev, disp_done);
        mtl4_capture_scope_frame_boundary();
        dispatch_group_enter(job->users);
        double hold = fg_paced_real ? fg_pace_dt : 0;
        if (disp_use_row && rs_row_attempted) {
            int row_n = made_submitted ? made_count_eff : 0;
            double at0 = disp_made_at[0], at1 = disp_made_at[1], at2 = disp_made_at[2];
            double last0 = disp_made_last[0], last1 = disp_made_last[1], last2 = disp_made_last[2];
            double real_at_val = disp_real_at;
            FGPair row_pair = disp_plan_pair;
            if (row_pair.row) row_pair.n = row_n;
            static u64 rs_row_log_ns = 0, rs_row_reals = 0, rs_row_mades = 0, rs_row_prev_dropped = 0;
            rs_row_reals++;
            rs_row_mades += (u64)row_n;
            u64 now_stat = now_ns();
            if (!rs_row_log_ns) rs_row_log_ns = now_stat;
            if (now_stat - rs_row_log_ns >= 5000000000ull) {
                u64 dropped_now = atomic_load_explicit(&fg_present_row_dropped_late, memory_order_relaxed);
                u64 dropped_delta = dropped_now - rs_row_prev_dropped;
                rs_row_prev_dropped = dropped_now;
                double avg_made = rs_row_reals ? (double)rs_row_mades / (double)rs_row_reals : 0.0;
                int mult_cfg = redstone_multiplier();
                static int stats_on = -1;
                if (stats_on < 0) {
                    stats_on = hayt_env_on("HAYT_METAL_STATS");
                }
                if (stats_on) {
                    u64 sk_drop = atomic_exchange_explicit(&rs_stat_slot_drop, 0, memory_order_relaxed);
                    char sk_buf[160] = "";
                    if (sk_drop || rs_stat_no_snap || rs_stat_no_prev || rs_stat_hitch
                        || rs_stat_hud_lrn || rs_stat_ane_busy || rs_stat_rs_rst || rs_stat_ane_fb) {
                        snprintf(sk_buf, sizeof sk_buf,
                                 " sk=[drop=%llu snap=%llu prev=%llu hitch=%llu hud=%llu busy=%llu rst=%llu fb=%llu]",
                                 (unsigned long long)sk_drop, (unsigned long long)rs_stat_no_snap,
                                 (unsigned long long)rs_stat_no_prev, (unsigned long long)rs_stat_hitch,
                                 (unsigned long long)rs_stat_hud_lrn, (unsigned long long)rs_stat_ane_busy,
                                 (unsigned long long)rs_stat_rs_rst, (unsigned long long)rs_stat_ane_fb);
                    }
                    os_unfair_lock_lock(&rs_fg_plan_lock);
                    const char *why = plan_why(&rs_fg_plan, job->called_s);
                    int known_now = rs_fg_plan.known;
                    int missed_now = rs_fg_plan.missed;
                    os_unfair_lock_unlock(&rs_fg_plan_lock);
                    fprintf(stderr, "hayt_metal: Redstone paced FG (5 s): mult=%dx avg_made=%.2f dropped_late=%llu reals=%llu known=%d missed=%d%s%s%s\n",
                            mult_cfg, avg_made, (unsigned long long)dropped_delta, (unsigned long long)rs_row_reals,
                            known_now, missed_now, sk_buf,
                            why ? " note=" : "", why ?: "");
                } else {
                    atomic_store_explicit(&rs_stat_slot_drop, 0, memory_order_relaxed);
                }
                rs_stat_no_snap = rs_stat_no_prev = rs_stat_hitch = 0;
                rs_stat_hud_lrn = rs_stat_ane_busy = rs_stat_rs_rst = rs_stat_ane_fb = 0;
                rs_row_log_ns = now_stat;
                rs_row_reals = 0;
                rs_row_mades = 0;
            }
            double row_fallback_hold = disp_bail_hold ? 0.0 : disp_half_dt;
            present_in_turn(nil, 0, 0, ^{
                const double at_buf[FG_PRESENT_MAX_MADE] = { at0, at1, at2 };
                const double last_buf[FG_PRESENT_MAX_MADE] = { last0, last1, last2 };
                BOOL rf = hayt_env_is_1("HAYT_FG_EXTRAPOLATE");
                fg_present_row_ordered(job, row_n, at_buf, last_buf, real_at_val, row_fallback_hold, rf, row_pair,
                               ^{ fg_note_shown_kind(HUD_FG_REDSTONE); },
                               ^(const FGPair *done_p) {
                                   if (!rf && done_p->shown_real > 0.0) {
                                       os_unfair_lock_lock(&rs_fg_plan_lock);
                                       plan_shown(&rs_fg_plan, done_p);
                                       os_unfair_lock_unlock(&rs_fg_plan_lock);
                                   }
                               });
            });
        } else {
            double each = fg_ema_dt;
            BOOL thirds = job->thirds, fresh = disp_reset_fg;
            unsigned thirds_made = made_submitted ? (unsigned)made_count_eff : 0;
            present_in_turn(nil, 0, 0, ^{
                if (thirds) fg_present_thirds(job, thirds_made, each, fresh);
                else fg_present_pair(job, made_submitted, hold);
            });
        }
    } else if (in_turn) {
        present_in_turn((id<MTLSharedEvent>)mtl4_xev, handoff_val, mtl4_wait_secs(), ^{
            // The queue as it is now: a fault may have replaced it since.
            pthread_mutex_lock(&mtl4_disp_commit_lock);
            id<MTL4CommandQueue> to = (id<MTL4CommandQueue>)mtl4_disp_queue;
            rdisp_gen = atomic_load_explicit(&mtl4_disp_gen, memory_order_relaxed);
            real_commit_ns = now_ns();
            hg_wait(to, mtl4_xev, handoff_val);
            if (fg_wait_val > 0 && mtl4_fg_ev) hg_wait(to, mtl4_fg_ev, fg_wait_val);
            if (show_made) show_made(to);
            show(to);
            pthread_mutex_unlock(&mtl4_disp_commit_lock);
        });
    } else {
        show(dq4);
    }

    pthread_mutex_unlock(&submit_lock);
    a->width = target.width;
    a->height = target.height;
    a->cpu_ns = now_ns() - start;
    a->ok = 1;
    if (before_fg) pace_frame(a->frame, a->pipes_left, job ? 0 : before_real - before_fg, real_ns, 1);
    return YES;
}

static BOOL present_mtl4_body(
    struct present_args *a, id<CAMetalDrawable> drawable, id<CAMetalDrawable> drawable_interp,
    id<MTLTexture> target, BOOL fit, MTLViewport viewport, id<MTLRenderPipelineState> pipeline,
    u64 start, u64 before_fg, u64 before_real, u64 real_ns, HaytFGPresent *job, BOOL want_fg)
{
    if (@available(macOS 26.0, *)) {
        return present_mtl4_body_impl(a, drawable, drawable_interp, target, fit, viewport,
                                      pipeline, start, before_fg, before_real, real_ns, job, want_fg);
    }
    return NO;
}

#else

static int mtl4_fx_enabled(void) { return 0; }
static BOOL mtl4_fg_present_available(void) { return NO; }
static BOOL mtl4_fg_thirds_now(void) { return NO; }
static BOOL fg_risk_wanted(void) { return YES; }
static void mtl4_fx_init(void) {}
static void mtl4_fg_project_release(void) {}
#include "fg-scene.h" // Redstone takes the scene without its HUD on the Metal 3 presenter too
static BOOL present_mtl4_body(
    struct present_args *a, id<CAMetalDrawable> drawable, id<CAMetalDrawable> drawable_interp,
    id<MTLTexture> target, BOOL fit, MTLViewport viewport, id<MTLRenderPipelineState> pipeline,
    u64 start, u64 before_fg, u64 before_real, u64 real_ns, HaytFGPresent *job, BOOL want_fg)
{
    (void)a; (void)drawable; (void)drawable_interp; (void)target; (void)fit; (void)viewport;
    (void)pipeline; (void)start; (void)before_fg; (void)before_real; (void)real_ns; (void)job; (void)want_fg;
    return NO;
}

#endif
