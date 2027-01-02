// Part of Hayt's ARM64 Metal bridge (bridge-preamble.h); included in order by bridge.m.
#pragma once
// The unix side of Hayt's Metal backend. Wine calls these entries from
// hayt.exe through ntdll's __wine_unix_call with one argument pointer, on
// the calling thread's unix stack (1 MiB). Every argument struct holds only
// 64-bit words and byte arrays, so Win64 and SysV lay it out alike; the Rust
// side (crates/hayt-gpu/src/metal/bridge.rs) declares the same structs.
//
// Objects are handed to the PE side as handles: a retained pointer as a
// 64-bit word, released by the release entry. Both halves share one address
// space, so the PE side's memory (command streams, argument bytes, uploads)
// is read here in place.
#include "env-switch.h"
#import <AppKit/AppKit.h>
#include "dualsense.h"
#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>
#include "redstone.h"
#ifdef HAYT_HAVE_FSR4
#include "hayt_fsr4.h"
#endif
#if __has_include(<MetalFX/MTLFXFrameInterpolator.h>)
#define HAYT_HAVE_MFX_FG 1
#else
#define HAYT_HAVE_MFX_FG 0
#endif
#ifndef HAYT_HAVE_MTL4
#if __has_include(<Metal/MTL4Compiler.h>)
#define HAYT_HAVE_MTL4 1
#else
#define HAYT_HAVE_MTL4 0
#endif
#endif
#import <objc/message.h>
#import <objc/runtime.h>
#include "tools/metal/fg-projection/projected.h"
#import <QuartzCore/QuartzCore.h>
#import <QuartzCore/CAMetalLayer.h>
#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <mach/mach.h>
#include <math.h>
#include <mach/mach_time.h>
#include <mach/mach_vm.h>
#include <os/lock.h>
#include <pthread.h>
#include <signal.h>
#include <spawn.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/socket.h>
#include <sys/sysctl.h>
#include <sys/un.h>
#include <errno.h>
#include <limits.h>
#include <time.h>
#include <sys/wait.h>
#include <unistd.h>
#include <dirent.h>

typedef uint32_t NTSTATUS;
typedef uint64_t u64;

// Raised whenever an entry, an argument struct or a stream command changes.
#include "bridge-config.h"
#define ABI HAYT_BRIDGE_ABI_VERSION

static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static id<MTLSharedEvent> event;
// Opt-in GPU-only inter-CB sync on K_DRAIN without CPU wait (`HAYT_DRAIN_GPU=shared`).
// Measured on Apple family 9 (M4 Max) only; off by default.
static id<MTLSharedEvent> drain_shared_ev;
static _Atomic u64 drain_ev_seq;
static os_unfair_lock drain_ev_lock = OS_UNFAIR_LOCK_INIT;
static void drain_shared_wake_all(void)
{
    if (!drain_shared_ev) return;
    u64 seq = atomic_load_explicit(&drain_ev_seq, memory_order_acquire);
    if (!seq) return;
    os_unfair_lock_lock(&drain_ev_lock);
    if (drain_shared_ev.signaledValue < seq) drain_shared_ev.signaledValue = seq;
    os_unfair_lock_unlock(&drain_ev_lock);
}
static int drain_gpu_shared_env(const char *v)
{
    return v && (strcmp(v, "shared") == 0 || strcmp(v, "1") == 0);
}
static int drain_gpu_shared_enabled(void)
{
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("HAYT_DRAIN_GPU");
        cached = drain_gpu_shared_env(v);
        if (cached)
            fprintf(stderr, "hayt_metal: K_DRAIN GPU-only MTLSharedEvent sync active (HAYT_DRAIN_GPU=%s)\n", v);
    }
    return cached;
}
// Every resource is untracked, so Metal orders nothing by itself: every
// encoder waits for this fence when it starts and updates it when it ends,
// which keeps all work on the queue in order (to be relaxed later).
static id<MTLFence> fence;
// HAYT_METALFX_FG: MetalFX frame interpolation is on and this Mac has it.
static int mfx_fg_enabled;
static int mfx_redstone_enabled;
static int mfx_redstone_ok;
// Immutable after device setup. Pipeline creation can run on worker threads.
static BOOL fg_project_enabled;
static BOOL fg_ui_split_enabled;
static char fg_composite_tag;
static char fg_ui_blend_key; // on a pipeline: its first target's blend word (graphics_args)
static void fg_ui_note_present(id<MTLTexture> src, BOOL split); // fg-ui-split.h
static BOOL fg_ui_split_env(BOOL proj, const char *uopt)
{
    // Opt-in: on main the split ran only with M5 projection. Unset stays off on every chip until it is
    // measured per Apple family (an FG-on run on M5, family 10, was 0.8 fps slower with it on by default).
    if (proj) return YES;
    if (!uopt || !uopt[0]) return NO;
    return strcmp(uopt, "1") == 0 || strcasecmp(uopt, "on") == 0 || strcasecmp(uopt, "true") == 0;
}
#ifdef HAYT_HAVE_FSR4
// mac: HAYT_FSR4=1 or 412 (in a bridge built with HAYT_BUILD_FSR4=1): FSR 4.1.2 INT8 Lite upscales in MetalFX
// temporal's place, from the same color, depth, motion and jitter (bridge/fsr4/README.md). Runtime opt-in is
// separate from build support. A frame the adapter refuses goes to MetalFX temporal as before.
static _Atomic int fsr4_failed;
static _Atomic u64 fsr4_presents, fsr4_encoded;
static int fsr4_requested(void)
{
    static dispatch_once_t once;
    static int wanted;
    dispatch_once(&once, ^{
        const char *e = getenv("HAYT_FSR4");
        wanted = e && (!strcmp(e, "1") || !strcmp(e, "412"));
    });
    return wanted;
}
#endif
static id<MTLResidencySet> residency;
static void residency_totals(u64 *out_bytes, u64 *out_count);
#include "mtl4-pipeline.h"
static id<MTLBuffer> ambient_cells, ambient_points;
static BOOL ambient_unroll_ao;
#include "ambient-cache.h"
static BOOL ambient_large_groups; // initialized by ambient_pipeline's dispatch_once
// Serials are taken and committed under this lock, so they rise in the
// queue's order.
static pthread_mutex_t submit_lock = PTHREAD_MUTEX_INITIALIZER;
static u64 last_serial;
// PE memory: the last serial the GPU finished, and how many command buffers
// ended in an error.
static _Atomic u64 *completion_word;
// Metal 3 command buffers keep nothing alive. The event, and with it the title's fence, says a serial is done before
// Metal has completed its command buffer, so what is let go of in between is held for the completed handler.
static _Atomic u64 m3_committed, m3_handled;
static os_unfair_lock held_lock = OS_UNFAIR_LOCK_INIT;
static NSMutableArray *held_objects;
static NSMutableArray<NSNumber *> *held_serials; // rising, beside `held_objects`

static void hold_until_handled(id object)
{
    const u64 done = event.signaledValue;
    if (!object || done <= atomic_load(&m3_handled) || done > atomic_load(&m3_committed)) return;
    os_unfair_lock_lock(&held_lock);
    if (!held_objects) { held_objects = [NSMutableArray new]; held_serials = [NSMutableArray new]; }
    [held_objects addObject:object];
    [held_serials addObject:@(MAX(done, held_serials.lastObject.unsignedLongLongValue))];
    os_unfair_lock_unlock(&held_lock);
}

// From the completed handler of `serial`'s command buffer.
static void held_drain(u64 serial)
{
    atomic_store(&m3_handled, serial);
    NSArray *dead = nil; // deallocated outside the lock
    os_unfair_lock_lock(&held_lock);
    NSUInteger n = 0;
    while (n < held_serials.count && held_serials[n].unsignedLongLongValue <= serial) n++;
    if (n) {
        dead = [held_objects subarrayWithRange:NSMakeRange(0, n)];
        [held_objects removeObjectsInRange:NSMakeRange(0, n)];
        [held_serials removeObjectsInRange:NSMakeRange(0, n)];
    }
    os_unfair_lock_unlock(&held_lock);
    (void)dead;
}
// HAYT_METAL_CPU_TIMES=1: GPU busy time and the idle gaps between one command buffer's end and the next one's start.
static os_unfair_lock gap_lock = OS_UNFAIR_LOCK_INIT;
static double gap_last_end;
static _Atomic u64 gap_busy_ns, gap_idle_ns, gap_big_ns, gap_big_n, gap_cbs, gap_late_ns;
static _Atomic u64 scratch_skips, scratch_saved, clamp_cut;
// Barriers the title asked for inside compute encoders: sent / left out (HAYT_METAL_SERIAL_NO_BARRIER), and dispatches.
static _Atomic u64 bar_sent, bar_skipped, disp_n;
// Direct-AIR argument-buffer binds skipped because the pipeline does not declare them.
static _Atomic u64 direct_air_binds_skipped;
static char direct_air_bind_key;
// A compute pipeline that traces rays (ray-start.h): asked for with this flag in its `kind`
// (crates/hayt-metal-bridge/src/bridge.rs has the same), and kept as this bit beside its direct_air_bind_key.
#define TRACES_RAYS (1ull << 38)
#define RAYS_BIND_BIT 0x100u
// Barriers the bridge sent of itself at a change of pipeline (HAYT_METAL_SERIAL_COMPUTE=pipeline or direct).
static _Atomic u64 bar_auto;
// Indirect compute dispatches run from the title's own arguments (HAYT_METAL_DIRECT_INDIRECT_COMPUTE), those run from
// clamped copies, the clamp dispatches made for them, and the encoders ended for a direct one (`=2`).
static _Atomic u64 ind_direct, ind_clamped, ind_clamp_batches, ind_direct_splits, ind_switch_splits;
static _Atomic u64 ind_zero_seen, ind_nonzero_seen, ind_zero_skipped;
// Render passes that follow one another with nothing between: all / same targets / same targets and no clear (one pass would do).
static _Atomic u64 bp_pairs, bp_same, bp_merge, bp_bar, bp_passes;
// Of the pairs with only barriers between: same targets / same targets and no clear.
static _Atomic u64 bp_bar_same, bp_bar_merge;
// Phase B TBDR & Metal 4 pass-graph lookahead counters.
static _Atomic u64 tbdr_dc_color, tbdr_dc_depth, tbdr_pass_merged, tbdr_clamp_merged, tbdr_preclamp_skipped;
// Encoders made, and the blit-type commands behind the blit ones.
static _Atomic u64 enc_compute, enc_blit, cmd_copy, cmd_fill, cmd_upload, cmd_copytex, cmd_download, cmd_clearuav;
// HAYT_METAL_TIMELINE=1: every 20 s the last 40 command buffers (commit, GPU start and end, completed handler) and the
// presents between them, in ms from the first commit: where a frame waits.
struct tl_ev { u64 serial; double commit, gs, ge, hdl; unsigned ne_c, nd, ne_r, ndraw; };
static struct tl_ev tl_ring[64];
static unsigned tl_head;
static double tl_pres[32];
static unsigned tl_phead;
static os_unfair_lock tl_lock = OS_UNFAIR_LOCK_INIT;
static double tl_last_dump;
static int tl_slow;      // a present came more than 45 ms after the one before: dump at the next completed buffer
static double tl_slow_at;
static double tl_now(void)
{
    static mach_timebase_info_data_t base;
    if (!base.denom) mach_timebase_info(&base);
    return (double)mach_absolute_time() * base.numer / base.denom / 1e9;
}
static int tl_on(void)
{
    static int on = -1;
    if (on < 0) on = hayt_env_on("HAYT_METAL_TIMELINE");
    return on;
}
static void tl_dump(void)
{
    unsigned n = tl_head < 40 ? tl_head : 40, first = tl_head - n;
    double t0 = tl_ring[first % 64].commit;
    for (unsigned i = 0; i < n; i++) {
        struct tl_ev *e = &tl_ring[(first + i) % 64];
        double prev = i ? tl_ring[(first + i - 1) % 64].commit : t0 - 1;
        for (unsigned k = 0; k < 32 && k < tl_phead; k++) {
            double pt = tl_pres[k];
            if (pt > prev && pt <= e->commit) fprintf(stderr, "hayt_metal: timeline PRESENT +%.2f\n", (pt - t0) * 1e3);
        }
        fprintf(stderr, "hayt_metal: timeline s%llu commit +%.2f gpu +%.2f..+%.2f (%.2f ms) handler +%.2f | %u compute enc %u dispatches, %u passes %u draws\n", e->serial,
                (e->commit - t0) * 1e3, (e->gs - t0) * 1e3, (e->ge - t0) * 1e3, (e->ge - e->gs) * 1e3, (e->hdl - t0) * 1e3, e->ne_c, e->nd, e->ne_r, e->ndraw);
    }
}
static _Atomic u64 *error_word;
// Nanoseconds the GPU spent running command buffers, summed.
static _Atomic u64 *gpu_word;

static u64 now_ns(void)
{
    static mach_timebase_info_data_t base;
    if (!base.denom) mach_timebase_info(&base);
    return mach_absolute_time() * base.numer / base.denom;
}

#define SAY(field, ...) snprintf(field, sizeof(field), __VA_ARGS__)
#define OBJ(handle) ((__bridge id)(void *)(uintptr_t)(handle))

static u64 hand_out(id object) { return (u64)(uintptr_t)(__bridge_retained void *)object; }

// Bytes held outside the heap pools, by kind: wrapped title memory, standalone
// buffers and standalone textures. Printed by say_memory.
static _Atomic long long mem_wrap, mem_buf, mem_tex;
static NSMutableArray<id<MTLHeap>> *tex_heaps, *mip_heaps, *rt_heaps, *buf_heaps;
// The heap of mip_heaps (streamed textures) in which nothing is placed until it is empty (heap-empty.h); 0: none.
// Written with tex_heap_lock held.
static _Atomic uintptr_t emptying;
// tex_heap_lock guards tex_heaps, mip_heaps and rt_heaps, buf_heap_lock buf_heaps. say_memory reads the pools under them
// too: unlocked, its enumeration raced a prune on another thread and the process ended with an uncaught
// NSGenericException ("Collection was mutated while being enumerated").
static os_unfair_lock tex_heap_lock = OS_UNFAIR_LOCK_INIT;
static os_unfair_lock buf_heap_lock = OS_UNFAIR_LOCK_INIT;
// The pool's size in GiB; its count in *n and its used bytes in GiB in *used. Call with the pool's lock held.
static double pool_gib(NSMutableArray<id<MTLHeap>> *pool, int *n, double *used)
{
    double t = 0, u = 0;
    *n = (int)pool.count;
    for (id<MTLHeap> h in pool) { t += h.size; u += h.usedSize; }
    *used = u / 1073741824.0;
    return t / 1073741824.0;
}

// GPU memory and residency summary, reported on GPU errors and refused wraps.
// Placement heaps alive now by purpose: alias pool (entry 21; HAYT_METAL_ALIAS_SHARE)
// and direct-texture slabs (direct-textures.h; HAYT_DIRECT_TEXTURES).
static _Atomic long long placed_heaps, placed_heap_bytes;
static _Atomic long long direct_tex_heaps, direct_tex_heap_bytes;
static id<MTLBuffer> rt_diag_buf;
static _Atomic u64 rt_index_batches_n, rt_index_jobs_batched;
static _Atomic u64 rt_index_packed_batches_n, rt_index_packed_jobs_batched, rt_index_pass0_scalar_n;
static _Atomic int rl_due;
static _Atomic u64 rl_n[4]; // encoders beside, marked parts, waits, empty spacers
static _Atomic u64 rt_side_waits; // intra-encoder barriers from HAYT_M4_RT_SIDE
static void say_memory(const char *when)
{
    int nt = 0, nm = 0, nr = 0, nb = 0;
    double gt, ut = 0, gm, um = 0, gr, ur = 0, gb, ub = 0;
    os_unfair_lock_lock(&tex_heap_lock);
    gt = pool_gib(tex_heaps, &nt, &ut); gm = pool_gib(mip_heaps, &nm, &um); gr = pool_gib(rt_heaps, &nr, &ur);
    os_unfair_lock_unlock(&tex_heap_lock);
    os_unfair_lock_lock(&buf_heap_lock);
    gb = pool_gib(buf_heaps, &nb, &ub);
    os_unfair_lock_unlock(&buf_heap_lock);
    fprintf(stderr, "hayt_metal: by kind: wraps %.2f GiB, buffers %.2f GiB, textures %.2f GiB, tex heaps %d (%.2f GiB, %.2f used), rt heaps %d (%.2f GiB, %.2f used), buf heaps %d (%.2f GiB, %.2f used)\n",
            mem_wrap / 1073741824.0, mem_buf / 1073741824.0, mem_tex / 1073741824.0, nt + nm, gt + gm, ut + um, nr, gr, ur, nb, gb, ub);
    if (atomic_load(&placed_heaps))
        fprintf(stderr, "hayt_metal: alias pool heaps %lld (%.2f GiB)\n", atomic_load(&placed_heaps), atomic_load(&placed_heap_bytes) / 1073741824.0);
    if (atomic_load(&direct_tex_heaps))
        fprintf(stderr, "hayt_metal: direct texture heaps %lld (%.2f GiB)\n", atomic_load(&direct_tex_heaps), atomic_load(&direct_tex_heap_bytes) / 1073741824.0);
    u64 resident = 0, count = 0;
    residency_totals(&resident, &count);
    fprintf(stderr, "hayt_metal: memory at %s: device %.1f GiB allocated of %.1f GiB working set; residency set %.1f GiB in %llu allocations\n",
            when, device.currentAllocatedSize / 1073741824.0, device.recommendedMaxWorkingSetSize / 1073741824.0,
            resident / 1073741824.0, count);
    if (ir_cache) {
        os_unfair_lock_lock(&ir_cache_lock);
        NSUInteger ir_n = ir_cache.count;
        os_unfair_lock_unlock(&ir_cache_lock);
        fprintf(stderr, "hayt_metal: ir_cache=%lu evicted=%llu\n",
                (unsigned long)ir_n, (unsigned long long)atomic_load(&ir_cache_evicted));
    }
    if (rt_diag_buf) {
        const uint32_t *rd = (const uint32_t *)rt_diag_buf.contents;
        if (rd[0] || rd[1] || rd[2] || rd[3] || rd[4] || rd[5]) {
            fprintf(stderr, "hayt_metal: rt sanitize (total): plain16_oob=%u plain32_oob=%u bad_quant=%u packed_oob=%u bad_float3=%u bad_tri_inf_huge=%u\n",
                    rd[0], rd[1], rd[2], rd[3], rd[4], rd[5]);
        }
    }
    u64 rib = atomic_load(&rt_index_batches_n);
    u64 rip_scalar = atomic_load(&rt_index_pass0_scalar_n);
    if (rib || rip_scalar) {
        u64 rij = atomic_load(&rt_index_jobs_batched);
        u64 ripb = atomic_load(&rt_index_packed_batches_n);
        u64 ripj = atomic_load(&rt_index_packed_jobs_batched);
        fprintf(stderr,
                "hayt_metal: rt index batch (total): batches=%llu jobs=%llu saved_dispatches=%llu "
                "(packed: batches=%llu jobs=%llu, pass0_scalar=%llu)\n",
                (unsigned long long)rib, (unsigned long long)rij,
                (unsigned long long)(rij - rib),
                (unsigned long long)ripb, (unsigned long long)ripj,
                (unsigned long long)rip_scalar);
    }
    u64 rl_enc = atomic_load(&rl_n[0]);
    u64 rl_parts = atomic_load(&rl_n[1]);
    u64 rl_waits = atomic_load(&rl_n[2]);
    u64 rl_empty_n = atomic_load(&rl_n[3]);
    if (rl_enc || rl_parts || rl_waits || rl_empty_n) {
        fprintf(stderr,
                "hayt_metal: rt lane (total): encoders=%llu parts=%llu waits=%llu empty=%llu\n",
                (unsigned long long)rl_enc, (unsigned long long)rl_parts,
                (unsigned long long)rl_waits, (unsigned long long)rl_empty_n);
    }
    u64 rsw = atomic_load(&rt_side_waits);
    if (rsw) {
        fprintf(stderr, "hayt_metal: rt fresh-build side barriers: waits=%llu\n",
                (unsigned long long)rsw);
    }
}

// HAYT_METAL_CPU_TIMES=1: time spent waiting for the residency lock and adding in make_resident, and committing the set in submit.
static _Atomic u64 rs_ns[4], rs_n[4];
static int ct_on(void)
{
    static dispatch_once_t once;
    static int on;
    dispatch_once(&once, ^{ on = hayt_env_on("HAYT_METAL_CPU_TIMES"); });
    return on;
}

#include "frame-pace.h"
#include "fg-spacing.h"

#define HAYT_HAVE_FG_DISPLAY_VRR_ATOM 1
static _Atomic int fg_display_vrr_high_hz;

static FGSpacing spacing;
static int spacing_slow; // presenting thread, under submit_lock
static os_unfair_lock spacing_lock = OS_UNFAIR_LOCK_INIT;

static int spacing_display_vrr_high_hz(void)
{
    return atomic_load_explicit(&fg_display_vrr_high_hz, memory_order_relaxed) != 0;
}

// 0 = off, 1 = on, 2 = auto (on when display is VRR or >= 115 Hz).
static int spacing_mode(void)
{
    static dispatch_once_t once;
    static int mode;
    dispatch_once(&once, ^{
#ifdef HAYT_BRIDGE_CONFIG_VERSION
        if (g_bridge_cfg_set) {
            mode = (g_bridge_cfg.fg_spacing <= 2) ? (int)g_bridge_cfg.fg_spacing : 1;
        } else
#endif
        {
            const char *v = getenv("HAYT_METALFX_FG_SPACING");
            if (!v || !strcasecmp(v, "auto") || !strcmp(v, "2")) mode = 2;
            else if (!*v || !strcmp(v, "0") || !strcasecmp(v, "false") || !strcasecmp(v, "off")) mode = 0;
            else mode = 1;
        }
    });
    return mode;
}

static BOOL spacing_enabled(void)
{
    int mode = spacing_mode();
    return mode == 1 || (mode == 2 && spacing_display_vrr_high_hz());
}

static void spacing_note_active(int vrr_high_hz)
{
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        fprintf(stderr, "hayt_metal: FG spacing active (%s, closed-loop 50/50 cadence)\n",
                vrr_high_hz ? "VRR/high-Hz display" : "low-FPS display");
    });
}

// Handlers may arrive out of order. Each pair owns its timestamps and
// neither handler retains a drawable. Only the second callback updates state.
static double spacing_pair(id<MTLDrawable> generated, id<MTLDrawable> real, u64 frame, double dt, BOOL reset)
{
    double target = fmin(0.030, fmax(0.004, dt * 0.5));
    os_unfair_lock_lock(&spacing_lock);
    double delay = spacing_delay(&spacing, target, reset);
    u64 epoch = spacing.epoch;
    os_unfair_lock_unlock(&spacing_lock);
    __block double first = 0, second = 0;
    void (^sample)(double, BOOL) = ^(double time, BOOL is_real) {
        os_unfair_lock_lock(&spacing_lock);
        if (is_real) second = time; else first = time;
        if (first && second) spacing_sample(&spacing, epoch, frame, target, first, second);
        os_unfair_lock_unlock(&spacing_lock);
    };
    [generated addPresentedHandler:^(id<MTLDrawable> d) { sample(d.presentedTime, NO); }];
    [real addPresentedHandler:^(id<MTLDrawable> d) { sample(d.presentedTime, YES); }];
    return delay;
}

static void al_sleep(double seconds)
{
    static mach_timebase_info_data_t base;
    static dispatch_once_t once;
    dispatch_once(&once, ^{ mach_timebase_info(&base); });
    mach_wait_until(mach_absolute_time() + (u64)(seconds * 1e9 * base.denom / base.numer));
}
// Anti-lag: the title looks at the controller later.
#include "switch-in-play.h"
#include "anti-lag.h"
#include "anti-lag-glue.h"
// HAYT_METAL_ASYNC_RESIDENCY=1: new allocations are committed to the residency set by a background thread about 2 ms after
// they were added (several adds share one commit), so submit usually finds the set committed. A commit costs per added
// allocation (about 0.35 ms for wrapped memory in the 160-185 s scene change of the boat run) and ran on the submit
// thread with the residency lock held. 1 by default (run_config.rs); the bridge reads unset as off.
// HAYT_METAL_RESIDENCY_QUEUE=1: threads that add or remove an allocation put it on a pending list under a lock of
// its own instead of taking the residency lock, which a commit holds for as long as it runs. In the city streaming
// bursts of a 24 GB M5 Pro, commits held it 775 ms in 5 s and the threads mapping new title memory waited 692 ms on
// it (46 ms in smooth windows). Whoever commits (submit, or the worker with HAYT_METAL_ASYNC_RESIDENCY=1) moves
// the pending changes into the set first, with the residency lock held, so a submission still finds every allocation
// added before it. An allocation removed before its add was moved is simply dropped from the list.
// 1 by default (run_config.rs); the bridge reads unset as off.
static int res_queue_on(void)
{
    static int on = -1;
    if (on < 0) { on = hayt_env_is_1("HAYT_METAL_RESIDENCY_QUEUE"); }
    return on;
}
// HAYT_METAL_HITCH_MS set: what the commit that follows a drain takes in (allocations added, their bytes,
// allocations removed), for the line a commit of 20 ms or more writes (commit_took).
static unsigned long drained_adds, drained_removes; static unsigned long long drained_bytes;
// With HAYT_METAL_COMMIT_LOG=1 too: the submissions the GPU has not finished, and when the last was handed over and
// the last finished, as a commit begins (whether the long commits are the ones that meet GPU work).
static _Atomic int cb_inflight; static _Atomic u64 cb_last_commit_ns, cb_last_done_ns;
static int began_inflight; static u64 began_since_commit, began_since_done;
static int commit_lines_on(void)
{
    static int on = -1;
    if (on < 0) { const char *e = getenv("HAYT_METAL_HITCH_MS"); on = e && atoi(e) > 0; }
    return on;
}
// HAYT_METAL_RESIDENCY_KEEP=1: the set is asked to be resident again after each commit, and with a number of
// milliseconds above 1 also by a thread of its own that often. The one request at init was made of an empty set.
// macOS's GPU driver has a collector of wired memory (sysctl iogpu.disable_wired_collector, iogpu.wired_lwm_mb): above
// its low water mark each submission's prepare tries to free wired memory (the kernel log's "FAILED To Free" lines,
// one a submission here), and when nothing in flight holds the set it does: 8 to 12 GiB unwired, which the next
// submission wires again for 100 to 240 ms with the GPU idle, and a commit of the set waits for that. Off by default.
static int keep_ms(void)
{
    static int ms = -1;
    if (ms < 0) { const char *e = getenv("HAYT_METAL_RESIDENCY_KEEP"); ms = e ? atoi(e) : 0; if (ms < 0) ms = 0; }
    return ms;
}
// Metal's shader validation counts a resource as resident only when it is in a set attached to the queue or command
// buffer, or (for a texture view or typed buffer view of a heap texture or a buffer) is in that set itself; what it
// does not count it reports as "not resident" and drops: reads give 0. A set that is only asked to be resident
// (HAYT_METAL_RESIDENCY_DETACH) and a view covered by its heap are both read correctly by the GPU without validation.
// So under MTL_SHADER_VALIDATION the set is attached and make_view's views are added to it, so that what validation
// still reports is an allocation that is in no set.
static int validating(void)
{
    static dispatch_once_t once;
    static int on;
    dispatch_once(&once, ^{
        on = hayt_env_on("MTL_SHADER_VALIDATION");
        if (on)
            fprintf(stderr, "hayt_metal: MTL_SHADER_VALIDATION: residency set attached to the queue whatever "
                            "HAYT_METAL_RESIDENCY_DETACH says, and texture views added to it\n");
    });
    return on;
}
// HAYT_METAL_RESIDENCY_DETACH=1: the set is not attached to the queue; it is asked to be resident after each of
// its commits instead. The driver's prepare of a submission tries to free wired memory when what is wired plus what
// the submission requires passes its limit (17.8 GiB on a 24 GB Mac), and with the set attached every submission
// requires all of it, wired or not: from 8.9 GiB in the set on, that is every submission.
// 1 by default (run_config.rs); the bridge reads unset as off.
static int detach_on(void)
{
    static int on = -1;
    if (validating()) return 0;
    if (on < 0) {
#ifdef HAYT_BRIDGE_CONFIG_VERSION
        if (g_bridge_cfg_set) {
            on = g_bridge_cfg.residency_detach != 0 ? 1 : 0;
        } else
#endif
        {
            on = hayt_env_on("HAYT_METAL_RESIDENCY_DETACH");
        }
    }
    return on;
}
static _Atomic u64 keep_ns, keep_n, keep_worst;
static void keep_resident_all(void);
static void *keep_worker(void *arg)
{
    (void)arg;
    pthread_setname_np("hayt-resident");
    u64 said = now_ns();
    for (;;) {
        usleep((useconds_t)keep_ms() * 1000);
        @autoreleasepool {
            keep_resident_all();
        }
        if (commit_lines_on() && now_ns() - said > 5000000000ull) {
            said = now_ns();
            u64 n = atomic_exchange(&keep_n, 0), ns = atomic_exchange(&keep_ns, 0), w = atomic_exchange(&keep_worst, 0);
            fprintf(stderr, "hayt_metal: residency requests (5 s): %llu, %.1f ms in all, longest %.1f ms\n", n, ns / 1e6, w / 1e6);
        }
    }
    return NULL;
}
// Called with residency_lock held, before a commit: when it began (0 with the lines off).
static u64 commit_begin(void)
{
    if (!commit_lines_on()) return 0;
    u64 now = now_ns();
    began_inflight = atomic_load(&cb_inflight);
    began_since_commit = now - atomic_load(&cb_last_commit_ns);
    began_since_done = now - atomic_load(&cb_last_done_ns);
    return now;
}
// Called with residency_lock held, after a commit that began at `began`: a line for a long one.
static void commit_took(u64 began, const char *where)
{
    if (!commit_lines_on()) return;
    u64 ns = now_ns() - began;
    // HAYT_METAL_COMMIT_LOG=1: every commit, in a short form (ms, added, their KiB, removed, in the set, s or b).
    static int all = -1;
    if (all < 0) all = hayt_env_on("HAYT_METAL_COMMIT_LOG");
    if (all)
        fprintf(stderr, "hayt_metal: rc %.2f %lu %llu %lu %lu %c %d %.1f %.1f %d %.2f\n", ns / 1e6, drained_adds, drained_bytes >> 10, drained_removes,
                (unsigned long)residency.allocationCount, where[0], began_inflight, began_since_commit / 1e6, began_since_done / 1e6,
                atomic_load(&cb_inflight), tl_now() * 1e3);
    if (ns >= 20000000ull)
        fprintf(stderr, "hayt_metal: residency commit %.0f ms (%s): %lu added (%.1f MiB), %lu removed, %lu in the set\n", ns / 1e6, where,
                drained_adds, drained_bytes / 1048576.0, drained_removes, (unsigned long)residency.allocationCount);
    drained_adds = drained_removes = 0; drained_bytes = 0;
}
#include "residency-sets.h"

// Set when init's probe of gradient samples fails: the shader then adds every bias, right on any GPU.
static int native_lod_bias_unproven;

static int native_lod_bias_on(void)
{
#if HAYT_HAVE_MTL4
    static int v = -1;
    if (v < 0) {
        if (@available(macOS 26.0, *)) {
            const char *e = getenv("HAYT_METAL_NATIVE_LOD_BIAS");
            v = (e && e[0]) ? hayt_env_on("HAYT_METAL_NATIVE_LOD_BIAS") : (gpu_family >= 1009 ? 1 : 0);
        } else {
            v = 0;
        }
    }
    return v && !native_lod_bias_unproven;
#else
    return 0;
#endif
}

static int mtl4_cmd_active(void);
static void mtl4_cmd_init(void);
static void mtl4_atexit_cleanup(void);
static int mtl4_fx_enabled(void);
static void mtl4_fg_project_release(void);
static void mtl4_sync_to_m3(id<MTLCommandBuffer> m3_cb);
static u64 mtl4_sync_from_m3(id<MTLCommandBuffer> m3_cb);
struct present_args;
@class HaytFGPresent;
static BOOL mtl4_fg_present_available(void);
static BOOL mtl4_fg_thirds_now(void);
static BOOL present_mtl4_body(
    struct present_args *a, id<CAMetalDrawable> drawable, id<CAMetalDrawable> drawable_interp,
    id<MTLTexture> target, BOOL fit, MTLViewport viewport, id<MTLRenderPipelineState> pipeline,
    u64 start, u64 before_fg, u64 before_real, u64 real_ns, HaytFGPresent *job, BOOL want_fg);

// 0: the device, its queue, the completion event and the residency set,
// made once. `completion` and `errors` are PE words this library writes.
// `cache`: the folder for the shader cache (a POSIX path; empty: none unless the environment names one).
struct init_args { u64 abi, ok, completion, errors, gpu_ns, max_buffer, working_set, unified, max_samplers, flags, host_flags; char name[64]; char err[128]; char cache[512]; };
