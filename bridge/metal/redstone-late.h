// SPDX-License-Identifier: GPL-3.0-or-later
// AMD Redstone's pictures in between with both networks on the Neural Engine, while the title goes on with its next picture. HardwarePolicy allows it on Apple 9 (M3, M4) and newer, and Setup's test on
// that very Mac has to have found it right. What is decided when, and what happens to a picture that is late, is in redstone-turn.h. Here are its hands: the orders of the graphics chip, and what
// present() and the Metal 4 presenter (mtl4-fx.h) ask. The Metal 3 presenter leaves both networks to the graphics chip. Not measured by Hayt on any chip.
// Adapted from earlier GPL-3.0-or-later projects (see NOTICE).
//
// The first act goes into the order that held all of Redstone before, behind the same events and fences, and the title's queue waits for that one alone. The other two, the HUD's return behind the third,
// and the drawing on the display queue are written down at once as well, but handed over later. The first two go to a queue that nothing else uses: no order of it waits for anything on the chip, and
// nothing waits there for one of it. A thread looks, on the processor, whether what comes before is over. So one that is not wanted any more is thrown away.
//
// The presents' own thread (present_in_turn) is the clock: it waits for a made picture until its time is up and no longer, then shows the title's own. All that is read late is out of the title's way: its
// depth and motion are read by the first act (or copied behind it), what it draws to is copied, and the two pictures it goes between change places with a third (rl_turns_round).
#pragma once
#include "redstone-turn.h"
#include "redstone-deadline.h"

enum { RL_MORE = 2 };                               // made pictures beside the first, with HAYT_REDSTONE_FG_FACTOR=3 or 4 (fg-rows.h)
enum { RL_WHOLE, RL_COVER, RL_OVERLAY, RL_DEPTH, RL_DEPTH_BEFORE, RL_MOTION, RL_COPIES };
// What a picture on its way has for itself. Two of them take turns: the title's own picture may still be drawn from the one when the next picture begins.
struct rl_place {
    id<MTLTexture> made;                            // what the window gets, with the HUD
    u64 w, h, format, usage;                        // of that, for mfx_ensure_private_tex
    id<MTLTexture> more[RL_MORE];                   // and the ones that show behind it
    u64 more_is[RL_MORE][4];
    id<MTLTexture> copy[RL_COPIES];
    _Atomic int drawn;                              // how many of its pictures the display queue is not through with
    double since;
};
static struct rl_place rl_places[2];
static int rl_at;                                   // the last one given away. These under submit_lock, or by the title's own thread in present()

@interface HaytAhead : NSObject { @public
    struct rt_job job;
    struct redstone_ahead *way;
    struct rl_place *place;
    id<MTLCommandBuffer> acts[2];                   // the second act, and the third with the HUD
    id<MTLFence> fence, draws;                      // within the third act, and within its drawing. Of its own: an update that was never handed over would hold up who waits for it later
    dispatch_semaphore_t settled;                   // it is known what becomes of it
    u64 value;                                      // of rl_event when the first act is done
    int more;                                       // so many made pictures behind the first
    double from[3], to[3];                          // of the acts, on the graphics chip
    _Atomic int back[3], shows, parts;              // back: 1 an act is over, -1 it was lost. parts: who still has to do with it
}
@end
@implementation HaytAhead
@end

static struct rt rl_turn = RT_INIT;
static struct rt_work rl_work = { .lock = OS_UNFAIR_LOCK_INIT };
static os_unfair_lock rl_lock = OS_UNFAIR_LOCK_INIT;
static __strong HaytAhead *rl_next;                 // the one for the thread, rl_lock held
static dispatch_semaphore_t rl_comes;
static id<MTLCommandQueue> rl_queue;                // these under submit_lock
static id<MTLSharedEvent> rl_event;
static u64 rl_value;
static int rl_in_turn;                              // a picture went this way: from now on every present of the Metal 4 presenter goes through present_in_turn, so none overtakes another
static int rl_broken;                               // an act was refused: the graphics chip keeps both networks
static _Atomic int rl_lost;                         // the chip lost an order of its queue: macOS may run nothing more of that one
static _Atomic int rl_anew;                         // and the history has to begin anew
static _Atomic int rl_watches;                      // this way is there, so what the chip does counts
static _Atomic u64 rl_shown;                        // when the last made picture went to the window, for the counter
static _Atomic int rl_shown_more;                   // and how many went with it
static int rl_own;                                  // the next one is drawn to textures of the presenter's own (fg-presenter.h): no picture of the window waits for it. Said by who asks rl_takes, under submit_lock
static double rl_pace = 1 / 30.0;                   // how long the title takes for a picture of its own (s), without what the window held it up for longer than the chip had work (rt_paced)
static double rl_every;                             // and from one of its pictures to the next, 0: not known

static double rl_now(void) { return now_ns() * 1e-9; }
static void rl_says(const char *line) { if (line[0]) fprintf(stderr, "hayt_metal: %s\n", line); }
static int rl_on(void) { return mfx_redstone_enabled && !rl_broken && redstone_neural(); }

// ---- The hands ---------------------------------------------------------------------------------------------------------------
static int rl_reached(void *who, int act, double until)
{
    HaytAhead *const a = (__bridge HaytAhead *)who;
    for (double came = 0;;) {
        // The event comes ahead of the order's report, and it may come for an order that was lost. So a lost one before this act counts as well: by now it has been reported.
        for (int i = 0; i <= act; i++) if (atomic_load(&a->back[i]) < 0) return -1;
        if (atomic_load(&a->back[act])) return 1;
        const double now = rl_now();
        if (rl_event.signaledValue >= a->value + (u64)act) {
            // Behind the last act the window shows what it made. So that one's report is given two milliseconds, if the picture has that time: it comes at once unless the processor is very busy.
            if (!came) came = now;
            if (act < 2 || now > fmin(came + 0.002, a->job.last - 0.0003)) return 1;
            usleep(20);
            continue;
        }
        const double left = until > 0 ? until - now : 1;
        if (left <= 0) return 0;
        // After an error it may not come at all: that is why it is not waited for in one go.
        [rl_event waitUntilSignaledValue:a->value + (u64)act timeoutMS:left > 0.004 ? 4 : left > 0.001 ? (u64)(left * 1e3) : 1];
    }
}
static int rl_calculates(void *who, int network, char *why, size_t room) { return redstone_network(((__bridge HaytAhead *)who)->way, network, why, room); }
static void rl_part(HaytAhead *a);
static void rl_back(HaytAhead *a, int act, id<MTLCommandBuffer> done)
{
    const int well = done.status == MTLCommandBufferStatusCompleted;
    a->from[act] = done.GPUStartTime;
    a->to[act] = done.GPUEndTime;
    if (!well) {
        if (error_word) atomic_fetch_add(error_word, 1);
        atomic_store(&rl_anew, 1);
        if (act) atomic_store(&rl_lost, 1);
        static _Atomic int said;
        if (atomic_fetch_add(&said, 1) < 4)
            fprintf(stderr, "hayt_metal: act %d of a made picture failed: code %ld, %s\n", act + 1, (long)done.error.code, done.error.localizedDescription.UTF8String ?: "?");
    }
    atomic_store(&a->back[act], well ? 1 : -1);
    rl_part(a);
}
static void rl_gives(void *who, int act)
{
    HaytAhead *const a = (__bridge HaytAhead *)who;
    id<MTLCommandBuffer> const cb = a->acts[act - 1];
    atomic_fetch_add(&a->parts, 1);
    [cb addCompletedHandler:^(id<MTLCommandBuffer> done) { rl_back(a, act, done); }];
    [cb commit];
}
static void rl_made(void *who, int shows) { if (shows) atomic_store(&((__bridge HaytAhead *)who)->shows, 1); }
static void rl_real(void *who) { dispatch_semaphore_signal(((__bridge HaytAhead *)who)->settled); }
static const struct rt_hands rl_hands = { rl_now, rl_reached, rl_calculates, rl_gives, rl_made, rl_real };

// Every order the chip is done with: from when to when it was at it (s).
static void rl_works(double from, double to) { if (atomic_load_explicit(&rl_watches, memory_order_relaxed)) rt_works(&rl_work, from, to); }

// One who had to do with it is through. The last one tells the turn and the log how it went.
static void rl_part(HaytAhead *a)
{
    if (atomic_fetch_sub(&a->parts, 1) > 1) return;
    double act[3], all = 0;
    for (int i = 0; i < 3; i++) {
        all += act[i] = a->to[i] > a->from[i] ? a->to[i] - a->from[i] : 0;
        rl_works(a->from[i], a->to[i]);
    }
    if (gpu_word) atomic_fetch_add(gpu_word, (u64)(all * 1e9));
    char line[900];
    rt_told(&rl_turn, &a->job, a->from[0], act, rl_now(), line, sizeof line);
    rl_says(line);
}
static void *rl_thread(void *none)
{
    (void)none;
    pthread_setname_np("hayt-neural");
    if (!rs_deadline(3, 10)) {
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
        fprintf(stderr, "hayt_metal: AMD Redstone over the Neural Engine: macOS gives its thread no deadline, so more of the made pictures may be late\n");
    }
    for (;;) {
        dispatch_semaphore_wait(rl_comes, DISPATCH_TIME_FOREVER);
        @autoreleasepool {
            os_unfair_lock_lock(&rl_lock);
            HaytAhead *const a = rl_next;
            rl_next = nil;
            os_unfair_lock_unlock(&rl_lock);
            if (!a) continue;
            char line[700];
            rt_run(&rl_turn, &a->job, &rl_hands, (__bridge void *)a, line, sizeof line);
            rl_says(line);
            a->acts[0] = a->acts[1] = nil;
            redstone_let_go(a->way);
            a->way = NULL;
            rl_part(a);
        }
    }
    return NULL;
}

// ---- What present() asks, on the title's own thread --------------------------------------------------------------------------
// Whether a picture can be made ahead of the next one. While the last one is on its way the title waits for that, but never longer than that may take: the window has nothing to draw to for it before either.
static int rl_free(void)
{
    const u64 at = atomic_exchange(&rl_shown, 0);
    for (int i = at ? atomic_load(&rl_shown_more) : -1; i >= 0; i--) {
        const unsigned slot = fg_shown_head++ & 63u;
        fg_shown_ts[slot] = at;
        fg_shown_kind[slot] = HUD_FG_REDSTONE;
    }
    double until;
    while ((until = rt_until(&rl_turn)) > 0) {
        const double left = until - rl_now();
        if (left <= 0) break;
        usleep((useconds_t)(fmin(left, 0.0002) * 1e6) + 1);
    }
    char line[300];
    const int free = rt_free(&rl_turn, rl_now(), line, sizeof line);
    rl_says(line);
    return free;
}
// With every picture, whoever makes one ahead of it, once the window gave its own. Both in ns: when the title called, and how long it had nothing from the window then.
static void rl_paced(u64 called, u64 held)
{
    static struct rt_pace own = { .takes = 1 / 30.0 };
    atomic_store(&rl_watches, 1);
    rl_pace = rt_paced(&rl_turn, &own, called * 1e-9, held * 1e-9, rt_worked(&rl_work));
    rl_every = own.every;
}

// ---- What the Metal 4 presenter asks, submit_lock held -----------------------------------------------------------------------
static int rl_drawing(const struct rl_place *p) { return atomic_load(&p->drawn) > 0 && rl_now() - p->since < 1; }       // after a second the display queue is broken, and is replaced
// Whether somebody still reads the two pictures that the last one goes between: then nobody writes there.
static int rl_reads(void)
{
    const int at = atomic_load(&rl_turn.at);
    return (at != RT_FREE && at != RT_GONE) || rl_drawing(&rl_places[rl_at]);
}
// Whether this picture goes over the Neural Engine: it is there for this size, there is time for it, it was not late too often, and all that this needs is at hand. The place it gets, or NULL.
static struct rl_place *rl_takes(void)
{
    if (!rl_on() || visual_shot_fg_enabled()) return NULL;
    struct rl_place *const p = &rl_places[!rl_at];
    if (rl_drawing(p)) return NULL;
    char line[300];
    rl_turn.late = rl_own;
    const int takes = rt_takes(&rl_turn, rl_now(), redstone_neural_takes(), rl_pace, line, sizeof line);
    rl_says(line);
    if (!takes) return NULL;
    if (atomic_exchange(&rl_lost, 0)) rl_queue = nil;
    if (!rl_queue) { rl_queue = [device newCommandQueueWithMaxCommandBufferCount:16]; rl_queue.label = @"hayt.neural"; }
    if (!rl_event) rl_event = [device newSharedEvent];
    static int thread;
    if (!thread) {
        pthread_t th;
        rl_comes = dispatch_semaphore_create(0);
        thread = rl_comes && !pthread_create(&th, NULL, rl_thread, NULL) ? 1 : -1;
        if (thread > 0) pthread_detach(th);
        else { rl_broken = 1; fprintf(stderr, "hayt_metal: AMD Redstone stays on the graphics chip: the thread for the Neural Engine cannot be made\n"); }
    }
    return thread > 0 && rl_queue && rl_event ? p : NULL;
}
// A texture like this one, for a copy of it that is drawn from on another queue. nil: no memory
static id<MTLTexture> rl_like(struct rl_place *p, int which, id<MTLTexture> of)
{
    id<MTLTexture> const have = p->copy[which];
    const MTLTextureSwizzleChannels s = of.swizzle;
    if (have) {
        const MTLTextureSwizzleChannels h = have.swizzle;
        if (have.width == of.width && have.height == of.height && have.pixelFormat == of.pixelFormat && h.red == s.red && h.green == s.green && h.blue == s.blue && h.alpha == s.alpha) return have;
        defer_unresident(have);
        p->copy[which] = nil;
    }
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:of.pixelFormat width:of.width height:of.height mipmapped:NO];
    d.storageMode = MTLStorageModePrivate;
    d.hazardTrackingMode = MTLHazardTrackingModeUntracked;
    d.usage = MTLTextureUsageShaderRead;
    d.swizzle = s;
    id<MTLTexture> const t = [device newTextureWithDescriptor:d];
    if (t) make_resident(t);
    return p->copy[which] = t;
}
// Copies what there is of these `n` into the place, with the first act. 0: no memory, and nothing was put in.
static int rl_keeps(struct rl_place *p, id<MTLCommandBuffer> cb, id<MTLFence> behind, const int *which, __unsafe_unretained id<MTLTexture> const *of, int n)
{
    int any = 0;
    for (int i = 0; i < n; i++) if (of[i]) { any = 1; if (!rl_like(p, which[i], of[i])) return 0; }
    if (!any) return 1;
    id<MTLBlitCommandEncoder> const b = [cb blitCommandEncoder];
    if (!b) return 0;
    [b waitForFence:behind];
    for (int i = 0; i < n; i++) if (of[i])
        [b copyFromTexture:of[i] sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(of[i].width, of[i].height, 1) toTexture:p->copy[which[i]] destinationSlice:0
          destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
    [b updateFence:behind];
    [b endEncoding];
    return 1;
}
// The three acts of a picture, the first of them into `cb`. As redstone_make: 1 and `*to` has it, 0 there is none this time, -1 nothing was put in.
static int rl_begin(struct rl_place *p, id<MTLCommandBuffer> cb, const struct redstone_picture *r, HaytAhead *__strong *to, char *why, size_t room)
{
    HaytAhead *const a = [HaytAhead new];
    const int made = redstone_ahead(cb, r, &a->way, why, room);
    if (made <= 0) return made;
    for (int i = 0; i < 2; i++) a->acts[i] = [rl_queue commandBuffer];
    a->fence = [device newFence];
    a->draws = [device newFence];
    a->settled = dispatch_semaphore_create(0);
    a->place = p;
    int good = a->acts[0] && a->acts[1] && a->fence && a->draws && a->settled;
    if (!good) snprintf(why, room, "no memory");
    if (good && redstone_ahead_looks(a->way)) {
        static const int which[3] = { RL_DEPTH, RL_DEPTH_BEFORE, RL_MOTION };
        const __unsafe_unretained id<MTLTexture> of[3] = { r->depth, r->depth_before, r->motion };
        good = rl_keeps(p, cb, r->fence, which, of, 3);
        if (good) redstone_ahead_keeps(a->way, p->copy[RL_DEPTH], r->depth_before ? p->copy[RL_DEPTH_BEFORE] : nil, p->copy[RL_MOTION]);
        else snprintf(why, room, "no memory");
    }
    if (good && redstone_act(a->way, 1, a->acts[0], nil, why, room) && redstone_act(a->way, 2, a->acts[1], a->fence, why, room)) {
        *to = a;
        return 1;
    }
    // Its first act is written down, so the history has moved on. Only this picture is missing, and the next ones are the graphics chip's.
    redstone_let_go(a->way);
    a->way = NULL;
    rl_broken = 1;
    fprintf(stderr, "hayt_metal: AMD Redstone stays on the graphics chip: %s\n", why);
    return 0;
}
// Right before the commit of the first act, which `cb` is. `called`: when the title did (ns). From here on the turn is this picture's.
static void rl_goes(HaytAhead *a, id<MTLCommandBuffer> cb, u64 called)
{
    a->value = rl_value + 1;
    rl_value += 3;
    atomic_store(&a->parts, 2);                     // this act, and the thread
    [cb encodeSignalEvent:rl_event value:a->value];
    for (int i = 0; i < 2; i++) [a->acts[i] encodeSignalEvent:rl_event value:a->value + 1 + (u64)i];
    [cb addCompletedHandler:^(id<MTLCommandBuffer> done) { rl_back(a, 0, done); }];
    a->job.asked = called * 1e-9;
    a->job.given = rl_now();
    // The title's own picture shows half a picture behind the made one, so nobody waits longer than that behind the first act. With textures of our own all of them show later: then it only has to be over
    // before the next one begins.
    a->job.last = rt_done(&rl_turn, a->job.asked, a->job.given, 0, (rl_own ? 0.8 : 0.5) * rl_pace);
    a->place->since = a->job.given;
    atomic_store(&a->place->drawn, 2 + a->more);
    rl_at = (int)(a->place - rl_places);
    rl_in_turn = 1;
    rt_begins(&rl_turn, &a->job);
}
// And right behind it
static void rl_gone(HaytAhead *a)
{
    os_unfair_lock_lock(&rl_lock);
    rl_next = a;
    os_unfair_lock_unlock(&rl_lock);
    dispatch_semaphore_signal(rl_comes);
}
// The graphics chip makes this one by itself, and `cb` is its order: when it began with it says how long the title's own work took.
static void rl_left(id<MTLCommandBuffer> cb, u64 called)
{
    if (!rl_on()) return;
    const double asked = called * 1e-9, given = rl_now();
    [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
        if (done.status != MTLCommandBufferStatusCompleted || !(done.GPUStartTime > 0)) return;
        rt_chip(&rl_turn, asked, given, done.GPUStartTime);
        rl_works(done.GPUStartTime, done.GPUEndTime);
    }];
}
// The picture that was just shown becomes the one before the next, as ever. But the one that was before it is still read by the third act, so it goes to a place of its own, and what lay there comes back.
// The scene without its HUD is taken into the free one while the title draws its next picture. `which`: 0 the pictures shown, 1 the same in the network's format.
static void rl_turns_round(int which, __strong id<MTLTexture> *prev, u64 *const prev_is[4], __strong id<MTLTexture> *curr, u64 *const curr_is[4])
{
    static id<MTLTexture> spare[2];
    static u64 spare_is[2][4];
    id<MTLTexture> const before = *prev;
    *prev = *curr;
    *curr = spare[which];
    spare[which] = before;
    for (int i = 0; i < 4; i++) {
        const u64 x = *prev_is[i];
        *prev_is[i] = *curr_is[i];
        *curr_is[i] = spare_is[which][i];
        spare_is[which][i] = x;
    }
}

// ---- What the presents' own thread asks --------------------------------------------------------------------------------------
// What becomes of it: 1 the made picture is there and is shown now, 0 it is left out. Back when its time is up at the latest, however long the Neural Engine takes.
static int rl_settled(HaytAhead *a)
{
    const double left = a->job.last - rl_now();
    if (dispatch_semaphore_wait(a->settled, left > 0 ? dispatch_time(DISPATCH_TIME_NOW, (int64_t)(left * 1e9)) : DISPATCH_TIME_NOW)) {
        rt_time_is_up(&a->job, &rl_hands, (__bridge void *)a);
        dispatch_semaphore_wait(a->settled, DISPATCH_TIME_FOREVER);            // by now, or whoever was faster says so at once
    }
    const int shows = atomic_load(&a->shows);
    if (shows) { atomic_store(&rl_shown_more, a->more); atomic_store(&rl_shown, now_ns()); }
    return shows;
}
static void rl_drawn(HaytAhead *a) { if (a) atomic_fetch_sub(&a->place->drawn, 1); }
