// SPDX-License-Identifier: GPL-3.0-or-later
// Self-contained async Apple Neural Engine coordinator for AMD Redstone in Hayt.
// Drives redstone-turn.h (RT_ACT0 -> RT_NET1 -> RT_ACT1 -> RT_NET2 -> RT_ACT2)
// on a dedicated Metal command queue (hayt.neural) and real-time worker thread
// (rs_deadline(3, 10)). Included only when HAYT_REDSTONE_NEURAL != 0 is active.
#pragma once
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#include "redstone.h"
#include "redstone-deadline.h"
#include "redstone-turn.h"
#include <dispatch/dispatch.h>
#include <errno.h>
#include <mach/mach_time.h>
#include <os/lock.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

@interface HaytNeuralAbortBox : NSObject { @public
    _Atomic int aborted;
}
@end
@implementation HaytNeuralAbortBox
@end

@interface HaytNeuralJob : NSObject { @public
    struct rt_job job;
    struct redstone_ahead *way;
    id<MTLCommandBuffer> acts[2];
    id<MTLFence> fence;
    id<MTLSharedEvent> done_event;
    uint64_t event_base;
    id<MTLSharedEvent> fg_ev;
    uint64_t fg_done_val;
    uint64_t turn_seq;
    HaytNeuralAbortBox *abort_box;
    id retain_bag;
    _Atomic uint64_t *error_word;
    _Atomic int act2_committed;
    _Atomic int fg_ev_done;
    _Atomic int worker_started;
    _Atomic int deferred_abort_fg_ev;
    os_unfair_lock timer_lock;
    dispatch_source_t deadline_timer;
    uint64_t sent_ns[3];
    double sent_media[3];
    double from[3], to[3];
    _Atomic int back[3];
    _Atomic int parts;
    void (^on_complete)(int shown, id<MTLCommandBuffer> act2);
}
@end
@implementation HaytNeuralJob
@end

enum { HAYT_FN_MAX_INFLIGHT = 2 };
static struct rt hayt_fn_turn = RT_INIT;
static os_unfair_lock hayt_fn_lock = OS_UNFAIR_LOCK_INIT;
static os_unfair_lock hayt_fn_ev_lock = OS_UNFAIR_LOCK_INIT;
static pthread_mutex_t hayt_fn_free_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t hayt_fn_free_cv = PTHREAD_COND_INITIALIZER;
static _Atomic int hayt_fn_in_flight = 0;
static __strong HaytNeuralJob *hayt_fn_ring[HAYT_FN_MAX_INFLIGHT] = { nil, nil };
static unsigned hayt_fn_head = 0, hayt_fn_tail = 0, hayt_fn_count = 0;
static dispatch_semaphore_t hayt_fn_sem = nil;
static id<MTLCommandQueue> hayt_fn_queue = nil;
static id<MTLSharedEvent> hayt_fn_event = nil;
static id<MTLSharedEvent> hayt_fn_turn_ev = nil;
static uint64_t hayt_fn_event_val = 0;
static uint64_t hayt_fn_turn_seq = 0;
static double hayt_fn_last_deadline = 0.0;
static _Atomic int hayt_fn_lost = 0;
static int hayt_fn_thread_state = 0;

static double hayt_fn_now(void)
{
    return CACurrentMediaTime();
}

static void hayt_fn_log(const char *line)
{
    if (line && line[0]) fprintf(stderr, "hayt_metal: %s\n", line);
}

static void hayt_fn_cancel_timer(HaytNeuralJob *a)
{
    os_unfair_lock_lock(&a->timer_lock);
    dispatch_source_t t = a->deadline_timer;
    a->deadline_timer = nil;
    os_unfair_lock_unlock(&a->timer_lock);
    if (t) dispatch_source_cancel(t);
}

static void hayt_fn_signal_fg_ev_if_needed(HaytNeuralJob *a, int mark_aborted)
{
    if (atomic_exchange_explicit(&a->fg_ev_done, 1, memory_order_acq_rel) != 0) return;
    if (mark_aborted && a->abort_box)
        atomic_store_explicit(&a->abort_box->aborted, 1, memory_order_release);
    if (a->fg_ev) {
        os_unfair_lock_lock(&hayt_fn_ev_lock);
        if (a->fg_ev.signaledValue < a->fg_done_val)
            a->fg_ev.signaledValue = a->fg_done_val;
        os_unfair_lock_unlock(&hayt_fn_ev_lock);
    }
}

static void hayt_fn_finish_part(HaytNeuralJob *a)
{
    if (atomic_fetch_sub(&a->parts, 1) > 1) return;
    hayt_fn_cancel_timer(a);
    double act[3] = { 0, 0, 0 };
    for (int i = 0; i < 3; i++) act[i] = a->to[i] > a->from[i] ? a->to[i] - a->from[i] : 0;
    double act1_wait = (a->from[1] > 0 && a->sent_media[1] > 0 && a->from[1] > a->sent_media[1])
        ? (a->from[1] - a->sent_media[1]) : 0.0;
    char line[900] = "";
    rt_told_wait(&hayt_fn_turn, &a->job, a->from[0], act, act1_wait, hayt_fn_now(), line, sizeof line);
    hayt_fn_log(line);
    if (a->way) { redstone_let_go(a->way); a->way = NULL; }
    a->on_complete = nil;
    a->retain_bag = nil;
}

static void hayt_fn_on_back(HaytNeuralJob *a, int act, id<MTLCommandBuffer> done)
{
    int well = done.status == MTLCommandBufferStatusCompleted;
    a->from[act] = done.GPUStartTime;
    a->to[act] = done.GPUEndTime;
    if (!well) {
        if (a->error_word) atomic_fetch_add(a->error_word, 1);
        if (act > 0) {
            atomic_store(&hayt_fn_lost, 1);
            fprintf(stderr, "hayt_metal: ANE act %d failed: %s\n",
                    act + 1, done.error.localizedDescription.UTF8String ?: "?");
        }
        if (act == 2) hayt_fn_signal_fg_ev_if_needed(a, 1);
    }
    atomic_store(&a->back[act], well ? 1 : -1);
    hayt_fn_finish_part(a);
}

static int hayt_fn_reached(void *who, int act, double until)
{
    HaytNeuralJob *a = (__bridge HaytNeuralJob *)who;
    uint64_t target = a->event_base + (uint64_t)act;
    for (;;) {
        for (int i = 0; i <= act; i++) if (atomic_load(&a->back[i]) < 0) return -1;
        if (atomic_load(&a->back[act])) return 1;
        if (a->done_event.signaledValue >= target) return 1;
        double now = hayt_fn_now();
        double left = until > 0 ? until - now : 1.0;
        if (left <= 0) return 0;
        uint64_t wait_ms = left > 0.004 ? 4 : (left > 0.001 ? (uint64_t)(left * 1e3) : 1);
        [a->done_event waitUntilSignaledValue:target timeoutMS:wait_ms];
    }
}

static int hayt_fn_calculates(void *who, int network, char *why, size_t room)
{
    HaytNeuralJob *a = (__bridge HaytNeuralJob *)who;
    return redstone_network(a->way, network, why, room);
}

static void hayt_fn_gives(void *who, int act)
{
    HaytNeuralJob *a = (__bridge HaytNeuralJob *)who;
    id<MTLCommandBuffer> cb = a->acts[act - 1];
    atomic_fetch_add(&a->parts, 1);
    a->sent_ns[act] = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    a->sent_media[act] = CACurrentMediaTime();
    if (act == 2) atomic_store_explicit(&a->act2_committed, 1, memory_order_release);
    [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
        hayt_fn_on_back(a, act, done);
    }];
    [cb commit];
}

static void hayt_fn_made(void *who, int shows)
{
    HaytNeuralJob *a = (__bridge HaytNeuralJob *)who;
    hayt_fn_cancel_timer(a);
    if (!atomic_load_explicit(&a->act2_committed, memory_order_acquire)) {
        if (atomic_load_explicit(&a->worker_started, memory_order_seq_cst)) {
            hayt_fn_signal_fg_ev_if_needed(a, 1);
        } else {
            if (a->abort_box)
                atomic_store_explicit(&a->abort_box->aborted, 1, memory_order_release);
            atomic_store_explicit(&a->deferred_abort_fg_ev, 1, memory_order_seq_cst);
            if (atomic_load_explicit(&a->worker_started, memory_order_seq_cst))
                hayt_fn_signal_fg_ev_if_needed(a, 1);
        }
    }
    if (a->on_complete) a->on_complete(shows, a->acts[1]);
}

static void hayt_fn_real(void *who)
{
    (void)who;
}

static const struct rt_hands hayt_fn_hands = {
    hayt_fn_now, hayt_fn_reached, hayt_fn_calculates, hayt_fn_gives, hayt_fn_made, hayt_fn_real
};

static void *hayt_fn_worker(void *unused)
{
    (void)unused;
    pthread_setname_np("hayt-neural");
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    if (!rs_deadline(3, 10))
        fprintf(stderr, "hayt_metal: HAYT_REDSTONE_NEURAL: macOS declined RT deadline policy\n");
    for (;;) {
        dispatch_semaphore_wait(hayt_fn_sem, DISPATCH_TIME_FOREVER);
        @autoreleasepool {
            os_unfair_lock_lock(&hayt_fn_lock);
            HaytNeuralJob *a = nil;
            if (hayt_fn_count > 0) {
                a = hayt_fn_ring[hayt_fn_head];
                hayt_fn_ring[hayt_fn_head] = nil;
                hayt_fn_head = (hayt_fn_head + 1) % HAYT_FN_MAX_INFLIGHT;
                hayt_fn_count--;
            }
            os_unfair_lock_unlock(&hayt_fn_lock);
            if (!a) continue;

            atomic_store_explicit(&a->worker_started, 1, memory_order_seq_cst);
            if (atomic_load_explicit(&a->deferred_abort_fg_ev, memory_order_seq_cst))
                hayt_fn_signal_fg_ev_if_needed(a, 1);

            char line[700] = "";
            os_unfair_lock_lock(&hayt_fn_turn.lock);
            int skip_run = hayt_fn_turn.never;
            os_unfair_lock_unlock(&hayt_fn_turn.lock);
            if (atomic_load(&hayt_fn_turn.at) == RT_GONE || skip_run) {
                hayt_fn_cancel_timer(a);
                hayt_fn_signal_fg_ev_if_needed(a, 1);
                if (a->on_complete) a->on_complete(0, nil);
            } else {
                rt_begins(&hayt_fn_turn, &a->job);
                rt_run(&hayt_fn_turn, &a->job, &hayt_fn_hands, (__bridge void *)a, line, sizeof line);
                hayt_fn_log(line);
            }
            a->acts[0] = a->acts[1] = nil;
            if (hayt_fn_turn_ev && a->turn_seq > 0 && hayt_fn_turn_ev.signaledValue < a->turn_seq)
                hayt_fn_turn_ev.signaledValue = a->turn_seq;
            pthread_mutex_lock(&hayt_fn_free_mu);
            atomic_fetch_sub_explicit(&hayt_fn_in_flight, 1, memory_order_acq_rel);
            pthread_cond_broadcast(&hayt_fn_free_cv);
            pthread_mutex_unlock(&hayt_fn_free_mu);
            hayt_fn_finish_part(a);
        }
    }
    return NULL;
}

static int hayt_fn_ensure(id<MTLDevice> dev)
{
    if (atomic_exchange(&hayt_fn_lost, 0)) hayt_fn_queue = nil;
    if (!hayt_fn_queue) {
        hayt_fn_queue = [dev newCommandQueueWithMaxCommandBufferCount:16];
        hayt_fn_queue.label = @"hayt.neural";
    }
    if (!hayt_fn_event) hayt_fn_event = [dev newSharedEvent];
    if (!hayt_fn_turn_ev) hayt_fn_turn_ev = [dev newSharedEvent];
    if (!hayt_fn_thread_state) {
        pthread_t th;
        hayt_fn_sem = dispatch_semaphore_create(0);
        hayt_fn_thread_state = (hayt_fn_sem && !pthread_create(&th, NULL, hayt_fn_worker, NULL)) ? 1 : -1;
        if (hayt_fn_thread_state > 0) pthread_detach(th);
    }
    return hayt_fn_thread_state > 0 && hayt_fn_queue && hayt_fn_event && hayt_fn_turn_ev;
}

static void hayt_fn_encode_turn_wait(id<MTLCommandBuffer> cb)
{
    if (cb && hayt_fn_turn_ev && hayt_fn_turn_seq > 0
        && hayt_fn_turn_ev.signaledValue < hayt_fn_turn_seq) {
        [cb encodeWaitForEvent:hayt_fn_turn_ev value:hayt_fn_turn_seq];
    }
}

static void hayt_fn_enqueue(HaytNeuralJob *a)
{
    atomic_fetch_add_explicit(&hayt_fn_in_flight, 1, memory_order_acq_rel);
    os_unfair_lock_lock(&hayt_fn_lock);
    hayt_fn_ring[hayt_fn_tail] = a;
    hayt_fn_tail = (hayt_fn_tail + 1) % HAYT_FN_MAX_INFLIGHT;
    hayt_fn_count++;
    os_unfair_lock_unlock(&hayt_fn_lock);
    dispatch_semaphore_signal(hayt_fn_sem);
}

// Returns the 95th-percentile estimated completion timestamp (CACurrentMediaTime seconds)
// for a new ANE frame submitted at `now` for a present called at `called_s`, or 0.0 when
// ANE is inactive or has fewer than 2 measured frames. Feeds FGPlan.sure (fg-pacing.h)
// so 3x/4x even pacing accounts for ANE p50->p95 latency spread.
static double hayt_fn_estimate_ready(double called_s, double now)
{
    if (!redstone_neural_asked() || !redstone_neural()) return 0.0;
    os_unfair_lock_lock(&hayt_fn_turn.lock);
    unsigned f = hayt_fn_turn.fronts, b = hayt_fn_turn.behinds;
    int usable = !hayt_fn_turn.never && !hayt_fn_turn.tight && now >= hayt_fn_turn.again;
    os_unfair_lock_unlock(&hayt_fn_turn.lock);
    if (!usable || f < 2 || b < 2) return 0.0;
    // room=0.0 uses full p95 front+behind + 1 ms; add 1 ms for MTL4 display compose.
    return rt_done(&hayt_fn_turn, called_s, now, 0.0, RT_MOST) + 0.001;
}

static void hayt_fn_wait_slot(double max_wait_s)
{
    if (!(max_wait_s > 0.0) || !redstone_neural_asked() || !redstone_neural()) return;
    if (atomic_load_explicit(&hayt_fn_in_flight, memory_order_acquire) < HAYT_FN_MAX_INFLIGHT)
        return;
    double now = hayt_fn_now();
    double until = rt_until(&hayt_fn_turn);
    double wait_s = (until > now) ? fmin(max_wait_s, until - now) : max_wait_s;
    if (!(wait_s > 0.0002)) return;
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    int64_t add_ns = (int64_t)(wait_s * 1e9);
    ts.tv_sec += add_ns / 1000000000LL;
    ts.tv_nsec += add_ns % 1000000000LL;
    if (ts.tv_nsec >= 1000000000L) { ts.tv_sec++; ts.tv_nsec -= 1000000000L; }
    pthread_mutex_lock(&hayt_fn_free_mu);
    while (atomic_load_explicit(&hayt_fn_in_flight, memory_order_acquire) >= HAYT_FN_MAX_INFLIGHT) {
        if (pthread_cond_timedwait(&hayt_fn_free_cv, &hayt_fn_free_mu, &ts) == ETIMEDOUT)
            break;
    }
    pthread_mutex_unlock(&hayt_fn_free_mu);
}

// Non-blocking async submission for Metal 4 (mtl4-fx.h).
// Encodes Act 0 onto `cb0`, prepares Act 1 and Act 2 (+ `encode_post_act2` for redstone_times
// and HUD put + `fg_ev` signal) on `hayt.neural`, commits `cb0`, and hands the job to the
// `hayt-neural` RT thread without stalling the caller.
// Returns:
//    1: async ANE job launched (`cb0` committed, `fg_ev` will be signaled by Act 2 or on abort)
//    0: reset frame or ANE turn busy (inspect `*out_cb0_committed` and `*out_turn_busy`)
//   -2: cleanly fall back to GPU Redstone (`cb0` untouched)
//   -1: hard Redstone failure
static int hayt_fn_submit_async(
    id<MTLDevice> dev, id<MTLCommandBuffer> cb0, const struct redstone_picture *rp,
    double called_s, double took_s, double deadline_s, int late_present,
    id<MTLSharedEvent> fg_ev, uint64_t fg_done_val, HaytNeuralAbortBox *abort_box,
    id retain_bag, _Atomic uint64_t *error_word,
    int (^encode_post_act2)(id<MTLCommandBuffer> act2_cb, id<MTLFence> act2_fence),
    void (^commit_cb0)(id<MTLCommandBuffer> cb0),
    int *out_cb0_committed, int *out_turn_busy, char *why, size_t room)
{
    if (out_cb0_committed) *out_cb0_committed = 0;
    if (out_turn_busy) *out_turn_busy = 0;
    if (!redstone_neural_asked() || !redstone_neural()) return -2;
    if (!hayt_fn_ensure(dev)) return -2;

    os_unfair_lock_lock(&hayt_fn_turn.lock);
    hayt_fn_turn.late = late_present ? 1 : 0;
    os_unfair_lock_unlock(&hayt_fn_turn.lock);

    double now = hayt_fn_now();
    char line[300] = "";
    if (atomic_load_explicit(&hayt_fn_in_flight, memory_order_acquire) >= HAYT_FN_MAX_INFLIGHT) {
        int was_gone = (atomic_load(&hayt_fn_turn.at) == RT_GONE);
        int free_now = rt_free(&hayt_fn_turn, now, line, sizeof line);
        hayt_fn_log(line);
        if (!was_gone && atomic_load(&hayt_fn_turn.at) == RT_GONE && hayt_fn_turn_ev
            && hayt_fn_turn_ev.signaledValue < hayt_fn_turn_seq) {
            hayt_fn_turn_ev.signaledValue = hayt_fn_turn_seq;
        }
        if (atomic_load(&hayt_fn_turn.at) == RT_GONE) return -2;
        if (!free_now || atomic_load_explicit(&hayt_fn_in_flight, memory_order_acquire) >= HAYT_FN_MAX_INFLIGHT) {
            if (out_turn_busy) *out_turn_busy = 1;
            return 0;
        }
    }

    double needs = (redstone_neural_asked() == 2) ? 0.0 : redstone_neural_takes();
    if (!rt_can_queue(&hayt_fn_turn, now, needs, took_s, line, sizeof line)) {
        hayt_fn_log(line);
        return -2;
    }
    hayt_fn_log(line);

    struct redstone_ahead *way = NULL;
    int got = redstone_ahead(cb0, rp, &way, why, room);
    if (got <= 0) return got;

    HaytNeuralJob *a = [HaytNeuralJob new];
    a->way = way;
    a->acts[0] = [hayt_fn_queue commandBuffer];
    a->acts[1] = [hayt_fn_queue commandBuffer];
    a->fence = [dev newFence];
    a->timer_lock = OS_UNFAIR_LOCK_INIT;
    if (!a->acts[0] || !a->acts[1] || !a->fence ||
        !redstone_act(way, 1, a->acts[0], nil, why, room) ||
        !redstone_act(way, 2, a->acts[1], a->fence, why, room)) {
        redstone_let_go(way);
        return -1;
    }
    int out_n = encode_post_act2 ? encode_post_act2(a->acts[1], a->fence) : 1;
    if (out_n <= 0) {
        redstone_let_go(way);
        [cb0 addCompletedHandler:^(id<MTLCommandBuffer> done) {
            (void)retain_bag;
            if (done.status == MTLCommandBufferStatusError && error_word)
                atomic_fetch_add(error_word, 1);
        }];
        if (commit_cb0) commit_cb0(cb0); else [cb0 commit];
        if (out_cb0_committed) *out_cb0_committed = 1;
        return 0;
    }

    a->done_event = hayt_fn_event;
    a->event_base = hayt_fn_event_val + 1;
    hayt_fn_event_val += 3;
    a->fg_ev = fg_ev;
    a->fg_done_val = fg_done_val;
    a->abort_box = abort_box;
    a->retain_bag = retain_bag;
    a->error_word = error_word;
    [cb0 encodeSignalEvent:a->done_event value:a->event_base];
    [a->acts[0] encodeSignalEvent:a->done_event value:a->event_base + 1];
    [a->acts[1] encodeSignalEvent:a->done_event value:a->event_base + 2];
    if (fg_ev) [a->acts[1] encodeSignalEvent:fg_ev value:fg_done_val];

    now = hayt_fn_now();
    double frame_s = took_s > 0.0 ? took_s : (1.0 / 30.0);
    double front_s = fmax(rt_front(&hayt_fn_turn), fmin(frame_s, 0.120) * 0.85);
    double fallback_budget = front_s + fmin(RT_MOST, fmax(frame_s * 0.55, 0.025));
    double last_s = (deadline_s > now)
        ? fmin(fmax(deadline_s, now + 0.015), now + 0.250)
        : fmin(now + fallback_budget, now + 0.250);
    if (atomic_load_explicit(&hayt_fn_in_flight, memory_order_acquire) > 0
        && last_s < hayt_fn_last_deadline + 0.001) {
        last_s = hayt_fn_last_deadline + 0.001;
    }
    hayt_fn_last_deadline = last_s;
    a->job.asked = called_s > 0.0 ? called_s : now;
    a->job.given = now;
    a->job.last = last_s;
    a->turn_seq = ++hayt_fn_turn_seq;
    a->sent_ns[0] = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    a->sent_media[0] = now;
    atomic_store(&a->parts, 2);

    dispatch_source_t timer = dispatch_source_create(
        DISPATCH_SOURCE_TYPE_TIMER, 0, 0,
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0));
    if (timer) {
        double delay_s = fmax(0.005, last_s - now);
        dispatch_source_set_timer(timer, dispatch_time(DISPATCH_TIME_NOW, (int64_t)(delay_s * 1e9)),
                                  DISPATCH_TIME_FOREVER, 1000000ULL);
        dispatch_source_set_event_handler(timer, ^{
            hayt_fn_cancel_timer(a);
            rt_time_is_up(&a->job, &hayt_fn_hands, (__bridge void *)a);
        });
        os_unfair_lock_lock(&a->timer_lock);
        a->deadline_timer = timer;
        os_unfair_lock_unlock(&a->timer_lock);
        dispatch_resume(timer);
    }

    [cb0 addCompletedHandler:^(id<MTLCommandBuffer> d) { hayt_fn_on_back(a, 0, d); }];
    if (commit_cb0) commit_cb0(cb0); else [cb0 commit];
    if (out_cb0_committed) *out_cb0_committed = 1;
    hayt_fn_enqueue(a);
    return 1;
}

// Synchronous helper for Hayt's legacy Metal 3 present path when HAYT_REDSTONE_NEURAL != 0.
static int hayt_fn_run_split(id<MTLDevice> dev, id<MTLCommandBuffer> cb0,
                             const struct redstone_picture *rp, double budget_s,
                             char *why, size_t room)
{
    if (!redstone_neural_asked() || !redstone_neural()) return -2;
    if (!hayt_fn_ensure(dev)) {
        if (why && room) snprintf(why, room, "ANE worker queue unavailable");
        return -1;
    }
    os_unfair_lock_lock(&hayt_fn_turn.lock);
    hayt_fn_turn.late = 0;
    os_unfair_lock_unlock(&hayt_fn_turn.lock);
    char line[300] = "";
    if (atomic_load_explicit(&hayt_fn_in_flight, memory_order_acquire) > 0
        || !rt_free(&hayt_fn_turn, hayt_fn_now(), line, sizeof line)) {
        hayt_fn_log(line);
        return 0;
    }
    hayt_fn_log(line);
    double needs = (redstone_neural_asked() == 2) ? 0.0 : redstone_neural_takes();
    if (!rt_takes(&hayt_fn_turn, hayt_fn_now(), needs, budget_s, line, sizeof line)) {
        hayt_fn_log(line);
        return -2; // fall back to GPU Redstone cleanly
    }
    hayt_fn_log(line);
    hayt_fn_encode_turn_wait(cb0);
    struct redstone_ahead *way = NULL;
    int got = redstone_ahead(cb0, rp, &way, why, room);
    if (got <= 0) return got;

    HaytNeuralJob *a = [HaytNeuralJob new];
    a->way = way;
    a->acts[0] = [hayt_fn_queue commandBuffer];
    a->acts[1] = [hayt_fn_queue commandBuffer];
    a->fence = [dev newFence];
    a->timer_lock = OS_UNFAIR_LOCK_INIT;
    if (!a->acts[0] || !a->acts[1] || !a->fence ||
        !redstone_act(way, 1, a->acts[0], nil, why, room) ||
        !redstone_act(way, 2, a->acts[1], a->fence, why, room)) {
        redstone_let_go(way);
        return -1;
    }
    a->done_event = hayt_fn_event;
    a->event_base = hayt_fn_event_val + 1;
    hayt_fn_event_val += 3;
    [cb0 encodeSignalEvent:a->done_event value:a->event_base];
    [a->acts[0] encodeSignalEvent:a->done_event value:a->event_base + 1];
    [a->acts[1] encodeSignalEvent:a->done_event value:a->event_base + 2];
    double now = hayt_fn_now();
    a->job.asked = now;
    a->job.given = now;
    a->job.last = now + (budget_s > 0.008 ? budget_s : 0.030);
    a->turn_seq = ++hayt_fn_turn_seq;
    a->sent_ns[0] = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    a->sent_media[0] = now;
    atomic_store(&a->parts, 2);
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    __block int shown = 0;
    a->on_complete = ^(int s, id<MTLCommandBuffer> act2) {
        (void)act2;
        shown = s;
        dispatch_semaphore_signal(done);
    };
    [cb0 addCompletedHandler:^(id<MTLCommandBuffer> d) { hayt_fn_on_back(a, 0, d); }];
    [cb0 commit];
    hayt_fn_enqueue(a);
    dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
    return shown ? 1 : 0;
}
