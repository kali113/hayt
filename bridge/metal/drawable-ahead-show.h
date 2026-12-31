// drawable-ahead-show.h: the window's drawables fetched off the presenting thread with frame generation off
// (HAYT_METAL_DRAWABLE_AHEAD, on unless 0; Metal 4 presenter, every chip). The end of fg-presenter.h; the rules are in
// drawable-ahead.h, the slots, the copy and the epochs that end stale work are the presenter's own.
//
// nextDrawable is only ever called on da_fetcher. da_worker presents what was held back and copies late frames; neither
// blocks the other, so a present never waits behind nextDrawable. Everything below is guarded by fg_present_lock.
#pragma once
#include "drawable-ahead.h"

_Static_assert((int)DA_SLOTS == (int)FG_PRESENT_SLOTS, "one entry a slot");
enum { DA_CALM = 600 }; // so many straight frames in a row give the presenter's pictures back

static DrawableAhead da;
static HaytFGPresent *da_job[DA_SLOTS];           // until its copy is over or it is dropped
static id<CAMetalDrawable> da_back[DA_HELD_BACK]; // of da.back, by place
static id<CAMetalDrawable> da_held;               // the one fetched ahead
static u64 da_held_epoch, da_turn;
static BOOL da_on, da_fetching;
static id<MTLRenderPipelineState> da_pipeline;
static MTLPixelFormat da_pipeline_format;
static dispatch_queue_t da_fetcher, da_worker;
static dispatch_semaphore_t da_came;
static _Atomic BOOL da_there;
static unsigned da_calm;                          // presenting thread only, like the next
static u64 da_frame;                              // this present's frame when it is a straight one, else 0

static BOOL da_wanted(void)
{
    static dispatch_once_t once;
    static BOOL on;
    dispatch_once(&once, ^{
        const char *e = getenv("HAYT_METAL_DRAWABLE_AHEAD");
        on = !e || strcmp(e, "0") != 0;
    });
    return on;
}

static void da_was_shown(u64 nr);
static BOOL da_copy_out(HaytFGPresent *job, id<CAMetalDrawable> to, void (^done)(void))
{
    const u64 nr = job->ahead;
#if __has_include(<Metal/MTL4CommandQueue.h>)
    if (@available(macOS 26.0, *)) return fg_present_copy_mtl4(job, FG_PRESENT_REAL, to, 0, 0, ^(double time) { (void)time; da_was_shown(nr); }, done);
#endif
    return NO;
}
#ifndef DA_COPY // the test has its own
#define DA_COPY da_copy_out
#define DA_PIPELINE fg_present_ready_to_copy
#endif

// Takes the jobs of `slots` out under the lock; da_let_go gives them up outside it.
static void da_take_out_locked(unsigned slots, HaytFGPresent *__strong gone[DA_SLOTS])
{
    for (int i = 0; i < DA_SLOTS; i++) {
        if (!(slots >> i & 1)) continue;
        gone[i] = da_job[i];
        da_job[i] = nil;
    }
}
static void da_let_go(HaytFGPresent *__strong gone[DA_SLOTS])
{
    for (int i = 0; i < DA_SLOTS; i++) if (gone[i]) dispatch_group_leave(gone[i]->users);
}

static void da_run(void);
static void da_kick(void)
{
    if (atomic_load_explicit(&da_there, memory_order_acquire)) dispatch_async(da_worker, ^{ da_run(); });
}

static void da_fetch(CAMetalLayer *camera)
{
    os_unfair_lock_lock(&fg_present_lock);
    const BOOL need = da_on && !da_fetching && !da_held;
    if (need) da_fetching = YES;
    const u64 turn = da_turn, epoch = fg_present_epoch;
    os_unfair_lock_unlock(&fg_present_lock);
    if (!need) return;
    dispatch_async(da_fetcher, ^{
        // One that is not kept goes back to the layer at once.
        @autoreleasepool {
            id<CAMetalDrawable> got = [camera nextDrawable];
            id<MTLTexture> into = got.texture;
            const NSUInteger w = into.width, h = into.height;
            const MTLPixelFormat format = into.pixelFormat;
            HaytFGPresent *waits = nil;
            os_unfair_lock_lock(&fg_present_lock);
            da_fetching = NO;
            if (da_on && turn == da_turn && epoch == fg_present_epoch) {
                const struct fg_present_surface *s = &fg_present_surface;
                if (into && w == s->width && h == s->height && format == s->format) {
                    da_held = got;
                    da_held_epoch = epoch;
                } else {
                    const int slot = da_next(&da);
                    if (slot >= 0) waits = da_job[slot];
                    if (into) { // Another size than was asked for: until the surface is looked at again, the old way.
                        fg_present_epoch++;
                        fg_present_surface.supported = fg_present_surface.vrr_supported = NO;
                    }
                }
            }
            os_unfair_lock_unlock(&fg_present_lock);
            if (waits && !into) fg_present_fail_job(waits, @"could not acquire a drawable", NO);
        }
        dispatch_semaphore_signal(da_came);
        da_kick();
    });
}

// The display has shown frame `nr` (a presented handler).
static void da_was_shown(u64 nr)
{
    os_unfair_lock_lock(&fg_present_lock);
    da_seen(&da, nr);
    os_unfair_lock_unlock(&fg_present_lock);
    dispatch_semaphore_signal(da_came);
}
// The copy of a late frame is over on the GPU, or it never went there.
static void da_over(HaytFGPresent *job, BOOL well)
{
    os_unfair_lock_lock(&fg_present_lock);
    if (well) da_done(&da, job->ahead, CACurrentMediaTime());
    const int slot = da_slot_of(&da, job->ahead);
    da_end(&da, job->ahead);
    if (slot >= 0) da_job[slot] = nil;
    os_unfair_lock_unlock(&fg_present_lock);
    da_kick();
}

// On da_worker: presents and copies all that can go now.
static void da_run(void)
{
    for (;;) @autoreleasepool {
        id<CAMetalDrawable> stale = nil, to = nil;
        HaytFGPresent *job = nil, *gone[DA_SLOTS] = {};
        os_unfair_lock_lock(&fg_present_lock);
        if (da_held && (!da_on || da_held_epoch != fg_present_epoch)) {
            stale = da_held;
            da_held = nil;
        }
        // Presented under the lock, so that a newer straight frame cannot slip in between.
        while (da_due(&da)) {
            [da_back[0] present];
            for (int i = 0; i + 1 < DA_HELD_BACK; i++) da_back[i] = da_back[i + 1];
            da_back[DA_HELD_BACK - 1] = nil;
        }
        unsigned dead = 0;
        for (int i = 0; i < DA_SLOTS; i++)
            if (da.late[i].state == DA_READY && !fg_present_live_locked(da_job[i])) {
                da.late[i].state = DA_FREE;
                dead |= 1u << i;
            }
        da_take_out_locked(dead, gone);
        const int slot = dead ? -1 : da_next(&da);
        if (slot >= 0) {
            job = da_job[slot];
            to = da_held;
            da_held = nil;
            if (to) da_copying(&da, slot);
        }
        os_unfair_lock_unlock(&fg_present_lock);
        (void)stale;
        da_let_go(gone);
        if (dead) continue; // a straight frame may have waited for it
        if (!job) return;
        CAMetalLayer *camera = job->surface;
        if (to) {
            HaytFGPresent *copied = job;
            if (!DA_COPY(job, to, ^{ da_over(copied, YES); })) da_over(job, NO);
            dispatch_group_leave(job->users);
        }
        da_fetch(camera);
        if (!to) return;
    }
}

// The GPU is done with drawing a late frame (fg_present_composed).
static void da_composed(HaytFGPresent *job, BOOL ok)
{
    HaytFGPresent *gone[DA_SLOTS] = {};
    os_unfair_lock_lock(&fg_present_lock);
    da_take_out_locked(da_made(&da, job->ahead, ok), gone);
    os_unfair_lock_unlock(&fg_present_lock);
    da_let_go(gone);
    da_kick();
}
// The present ended before its picture went to the GPU.
static void da_given_up(HaytFGPresent *job)
{
    HaytFGPresent *gone[DA_SLOTS] = {};
    os_unfair_lock_lock(&fg_present_lock);
    const int slot = da_slot_of(&da, job->ahead);
    da_end(&da, job->ahead);
    if (slot >= 0) da_take_out_locked(1u << slot, gone);
    os_unfair_lock_unlock(&fg_present_lock);
    da_let_go(gone);
    da_kick();
}
// The GPU is done with drawing a straight frame.
static void da_straight_over(u64 nr, BOOL ok)
{
    HaytFGPresent *gone[DA_SLOTS] = {};
    os_unfair_lock_lock(&fg_present_lock);
    if (ok) da_done(&da, nr, CACurrentMediaTime());
    da_take_out_locked(da_straight_made(&da, nr), gone);
    os_unfair_lock_unlock(&fg_present_lock);
    da_let_go(gone);
    da_kick();
}
// A straight frame's commands and signalDrawable are with the queue: present it, now or after the older late one.
static void da_show(u64 nr, id<CAMetalDrawable> drawable)
{
    os_unfair_lock_lock(&fg_present_lock);
    if (da_present(&da, nr)) [drawable present];
    else da_back[da.backs - 1] = drawable;
    os_unfair_lock_unlock(&fg_present_lock);
}

// Frame generation is on, or something else presents: late frames without a drawable are dropped, the held one goes back.
static void da_leave(void)
{
    os_unfair_lock_lock(&fg_present_lock);
    const BOOL was = da_on;
    da_on = NO;
    if (was) {
        da_turn++;
        fg_present_epoch++;
    }
    os_unfair_lock_unlock(&fg_present_lock);
    if (was) da_kick();
}

static void da_enter(CAMetalLayer *camera, MTLPixelFormat format)
{
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        dispatch_queue_attr_t how = dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, 0);
        da_fetcher = dispatch_queue_create("hayt.drawable-fetch", how);
        da_worker = dispatch_queue_create("hayt.drawable-show", how);
        da_came = dispatch_semaphore_create(0);
        atomic_store_explicit(&da_there, YES, memory_order_release);
        fprintf(stderr, "hayt_metal: drawables are fetched ahead of the frame (HAYT_METAL_DRAWABLE_AHEAD=0 turns it off)\n");
    });
    os_unfair_lock_lock(&fg_present_lock);
    da_on = YES;
    da_turn++;
    const BOOL make = !da_pipeline || da_pipeline_format != format;
    if (make) da_pipeline = nil;
    os_unfair_lock_unlock(&fg_present_lock);
    da_calm = 0;
    da_fetch(camera);
    if (!make) return;
    dispatch_async(da_fetcher, ^{
        id<MTLRenderPipelineState> made = DA_PIPELINE(format);
        os_unfair_lock_lock(&fg_present_lock);
        da_pipeline = made;
        da_pipeline_format = format;
        if (!made) fg_present_failed = YES;
        os_unfair_lock_unlock(&fg_present_lock);
    });
}

static void da_say(void)
{
    static int on = -1;
    static u64 last;
    static unsigned long long was[3];
    if (on < 0) { const char *e = getenv("HAYT_METAL_STATS"); on = e && strcmp(e, "0") != 0; }
    if (!on || (last && now_ns() - last < 5000000000ull)) return;
    os_unfair_lock_lock(&fg_present_lock);
    const unsigned long long is[3] = { da.straights, da.copies, da.drops };
    os_unfair_lock_unlock(&fg_present_lock);
    if (last) fprintf(stderr, "hayt_metal: drawables ahead (5 s): %llu frames straight, %llu copied, %llu dropped for a newer one\n",
                      is[0] - was[0], is[1] - was[1], is[2] - was[2]);
    memcpy(was, is, sizeof was);
    last = now_ns();
}

// This frame's place, before submit_lock. A drawable that is there already (`straight`), or a job for a picture of our
// own; neither: with `drop` the frame is skipped, without it this way is not open and the caller presents as before.
static HaytFGPresent *da_take(CAMetalLayer *camera, MTLPixelFormat format, u64 frame, BOOL trace,
                              id<CAMetalDrawable> *straight, BOOL *drop)
{
    const double called_s = CACurrentMediaTime(), until = called_s + FG_SLOT_WAIT_MS * 1e-3;
    da_say();
    for (BOOL first = YES;; first = NO) {
        os_unfair_lock_lock(&fg_present_lock);
        const struct fg_present_surface geometry = fg_present_surface;
        const u64 epoch = fg_present_epoch;
        const BOOL open = geometry.vrr_supported && !fg_present_failed && geometry.format == format, on = da_on;
        id<CAMetalDrawable> got = nil;
        BOOL calm = NO;
        if (open && on && da_held && da_held_epoch == epoch && !da_has_ready(&da)) {
            got = da_held;
            da_held = nil;
            da_frame = da_straight(&da);
            calm = ++da_calm >= DA_CALM && fg_present_active;
            for (int i = 0; i < FG_PRESENT_SLOTS; i++) calm = calm && !fg_present_slots[i].busy;
            if (calm) fg_present_active = NO;
        }
        const BOOL room = da_may_late(&da, CACurrentMediaTime());
        id<MTLRenderPipelineState> copy = da_pipeline_format == format ? da_pipeline : nil;
        os_unfair_lock_unlock(&fg_present_lock);
        if (!open) {
            da_leave();
            *drop = geometry.suspended;
            return nil;
        }
        if (!on) { // The presents of before have to be out first.
            if (!fg_present_stop(NO)) {
                *drop = YES;
                return nil;
            }
            da_enter(camera, format);
            continue;
        }
        if (got) {
            if (calm) fg_present_retire_unused();
            fg_present_exhausted_since = 0;
            da_fetch(camera);
            *straight = got;
            return nil;
        }
        da_fetch(camera);
        if (room && copy && dispatch_semaphore_wait(fg_present_available, DISPATCH_TIME_NOW) == 0) {
            fg_present_exhausted_since = 0;
            HaytFGPresent *job = fg_present_fill(camera, format, frame, 0, trace, geometry, epoch, copy,
                                                 called_s, CACurrentMediaTime() - called_s, drop);
            if (!job) {
                if (!*drop) da_leave();
                return nil;
            }
            dispatch_group_enter(job->users); // until its copy is committed, or it is dropped
            os_unfair_lock_lock(&fg_present_lock);
            job->ahead = da_late(&da, (unsigned)job->slot);
            da_job[job->slot] = job;
            os_unfair_lock_unlock(&fg_present_lock);
            da_calm = 0;
            return job;
        }
        if (first) { // what came for earlier frames
            while (dispatch_semaphore_wait(da_came, DISPATCH_TIME_NOW) == 0) {}
            continue;
        }
        if (CACurrentMediaTime() >= until) break;
        dispatch_semaphore_wait(da_came, dispatch_time(DISPATCH_TIME_NOW, NSEC_PER_MSEC));
    }
    // As fg_present_acquire_n: a window that gives nothing for long has its waiting frames cancelled.
    if (!fg_present_exhausted_since) fg_present_exhausted_since = now_ns();
    if (now_ns() - fg_present_exhausted_since >= FG_PRESENTER_STALL_MS * NSEC_PER_MSEC) {
        fg_present_stop(NO);
        fg_present_exhausted_since = 0;
    }
    *drop = YES;
    return nil;
}
