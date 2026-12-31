// handoff-gate.h: no queue waits on the GPU for another one; an order goes there when all it waits for is there.
//
// The game's work runs on two queues of Metal 4, the picture, a made picture and MetalFX's upscaler on the old queue, and events let them take turns: the picture waits for the
// frame, the next frame for the picture. All of them used to wait on the GPU, and now and then they do not come loose again: the GPU has nothing to do, an order of the old queue
// lies there although the event has come, and only four seconds later, when macOS gives up on the wait of the other queue, it goes on.
//
// Always on, every chip. What each queue gets (waits, signals, orders) keeps its order. As long as nothing in front of it waits, the thread that brings it hands it over
// itself, as ever. A wait whose value has not come yet, and all behind it, stays in a row here, one row for each queue, until the value is there. Every wait is still given to
// its queue, ahead of what it is there for; it is only over already. If a value does not come within half a second, its wait is handed over all the same and lasts on the GPU.
//
// Each row has a thread of its own, so none holds up another. It waits for the event itself, and reads it every HG_LOOK all the same, should macOS forget to wake it.
#include <pthread.h>

static int hg_mode(void) { return 2; }
#ifndef HG_LIMIT
#define HG_LIMIT 500000000ull
#endif
enum { HG_LOOK = 2 };
enum { HG_ROOM = 512 };
enum { HG_MAIN, HG_FG, HG_DQ, HG_RS, HG_ROWS };
static const char *const hg_name[HG_ROWS] = { "main queue", "fg queue", "display queue", "redstone queue" };
enum { HG_WAIT, HG_TELL, HG_HAND, HG_PICTURE, HG_SHOW, HG_COMMIT_M3 };
// One step. event, value: what HG_WAIT waits for, what HG_TELL signals; what: the order, the residency set or the drawable;
// number: ms of presentAfterMinimumDuration (0: present), time: presentAtTime (0: not). may_hold: whether the step waits on the GPU.
struct hg_step { int kind, may_hold; id queue, what, options; id<MTLSharedEvent> event, tell_event; u64 value, tell_value; double number, time; };
static struct hg_step hg_row[HG_ROWS][HG_ROOM];
static _Atomic u64 hg_in[HG_ROWS], hg_out[HG_ROWS];
static _Atomic u64 hg_orders[HG_ROWS];
static _Atomic u64 hg_late;
static _Atomic(const void *) hg_handing[HG_ROWS];
static dispatch_semaphore_t hg_there[HG_ROWS];       // something came into this row, which was empty

static int hg_committing(id order)
{
    for (int r = 0; r < HG_ROWS; r++) if (atomic_load(&hg_handing[r]) == (__bridge const void *)order) return 1;
    return 0;
}
// Whether `event` comes as far as `value` within `limit` ns. Many short waits, and after each the event is read.
static int hg_reached(id<MTLSharedEvent> event, u64 value, u64 limit)
{
    const u64 from = now_ns();
    while (event.signaledValue < value) {
        if (now_ns() - from > limit) return 0;
        [event waitUntilSignaledValue:value timeoutMS:2];
    }
    return 1;
}
static void hg_do(const struct hg_step *s) API_AVAILABLE(macos(26.0))
{
    switch (s->kind) {
        case HG_WAIT: if (s->queue) [(id<MTL4CommandQueue>)s->queue waitForEvent:s->event value:s->value]; break;
        case HG_TELL: [(id<MTL4CommandQueue>)s->queue signalEvent:s->event value:s->value]; break;
        case HG_HAND: {
            const id<MTL4CommandBuffer> one[1] = { s->what };
            [(id<MTL4CommandQueue>)s->queue commit:one count:1 options:s->options];
            break;
        }
        case HG_PICTURE: [(id<MTL4CommandQueue>)s->queue waitForDrawable:s->what]; break;
        case HG_SHOW: {
            const id<MTLDrawable> picture = s->what;
            [(id<MTL4CommandQueue>)s->queue signalDrawable:picture];
            if (s->tell_event) [(id<MTL4CommandQueue>)s->queue signalEvent:s->tell_event value:s->tell_value];
            if (s->options) ((void (^)(void))s->options)();   // hg_show_by: this presents it
            else if (s->time > 0) [picture presentAtTime:(CFTimeInterval)s->time];
            else if (s->number > 0) [picture presentAfterMinimumDuration:(CFTimeInterval)s->number];
            else [picture present];
            break;
        }
        case HG_COMMIT_M3: [(id<MTLCommandBuffer>)s->what commit]; break;
    }
}
static int hg_waits(const struct hg_step *s) { return s->kind == HG_WAIT && s->may_hold && s->value && s->event.signaledValue < s->value; }
// A step of row `r` was held back for `took` ns. Only the row's own thread comes here.
static void hg_count(int r, u64 took, u64 now)
{
    static struct { u64 n, sum, most, told; } rows[HG_ROWS];
    typeof(*rows) *const s = &rows[r];
    if (!s->told) s->told = now;
    s->n++;
    s->sum += took;
    if (took > s->most) s->most = took;
    if (now - s->told < 60000000000ull) return;
    const double each = s->sum / 1e6 / (double)s->n, most = s->most / 1e6;
    fprintf(stderr, "hayt_metal: handoff gate (60 s): held back instead of waiting on the GPU: the %s %llu times, %.1f ms on average, %.1f ms at most; %llu went without it since the start\n",
            hg_name[r], s->n, each, most, (unsigned long long)atomic_load(&hg_late));
    *s = (typeof(*rows)){ .told = now };
}
static void hg_hold(int r, const struct hg_step *s)
{
    const u64 from = now_ns();
    while (hg_waits(s)) {
        const u64 now = now_ns();
        if (now - from >= HG_LIMIT) {
            if (atomic_fetch_add(&hg_late, 1) < 8)
                fprintf(stderr, "hayt_metal: handoff gate: what the %s waits for was not there after %.0f ms (the event is at %llu, it waits for %llu): it waits on the GPU from here on\n",
                        hg_name[r], (now - from) / 1e6, (unsigned long long)s->event.signaledValue, (unsigned long long)s->value);
            break;
        }
        [s->event waitUntilSignaledValue:s->value timeoutMS:HG_LOOK];
    }
    hg_count(r, now_ns() - from, now_ns());
}
static void hg_serve(int r) API_AVAILABLE(macos(26.0))
{
    for (u64 at = atomic_load(&hg_out[r]); at != atomic_load(&hg_in[r]); atomic_store(&hg_out[r], ++at)) { @autoreleasepool {
        struct hg_step *const s = &hg_row[r][at % HG_ROOM];
        if (hg_waits(s)) hg_hold(r, s);
        if (s->kind == HG_HAND) atomic_fetch_sub(&hg_orders[r], 1);
        if (s->kind == HG_HAND) atomic_store(&hg_handing[r], (__bridge const void *)s->what);
        hg_do(s);
        atomic_store(&hg_handing[r], NULL);
        // A held step keeps what it carries alive until its commit has gone to the queue.
        if (s->queue) CFRelease((__bridge CFTypeRef)s->queue);
        if (s->what) CFRelease((__bridge CFTypeRef)s->what);
        if (s->options) CFRelease((__bridge CFTypeRef)s->options);
        if (s->event) CFRelease((__bridge CFTypeRef)s->event);
        if (s->tell_event) CFRelease((__bridge CFTypeRef)s->tell_event);
        *s = (struct hg_step){0};
    } }
}
static void *hg_thread(void *arg) API_AVAILABLE(macos(26.0))
{
    const int r = (int)(intptr_t)arg;
    char name[64];
    snprintf(name, sizeof name, "hayt-handoff, %s", hg_name[r]);
    pthread_setname_np(name);
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    for (;;) {
        dispatch_semaphore_wait(hg_there[r], DISPATCH_TIME_FOREVER);
        hg_serve(r);
    }
    return NULL;
}
static int hg_runs(int r)                            // whether the thread of row `r` is there; the first who needs it makes it
{
    static int thread[HG_ROWS], said;
    if (!thread[r]) {
        pthread_t th;
        hg_there[r] = dispatch_semaphore_create(0);
        thread[r] = -1;
        if (@available(macOS 26.0, *)) if (hg_there[r] && !pthread_create(&th, NULL, hg_thread, (void *)(intptr_t)r)) { thread[r] = 1; pthread_detach(th); }
        if (thread[r] < 0) fprintf(stderr, "hayt_metal: handoff gate: off for the %s, its thread cannot be made\n", hg_name[r]);
        else if (!said++) fprintf(stderr, "hayt_metal: handoff gate: no queue waits on the GPU for another one, what waits is held back here\n");
    }
    return thread[r] > 0;
}
// Does a step at once if nothing is in front of it and it waits for nothing, or puts it into row `r`. submit_lock is held, and all that these queues get comes through here, in its order.
static void hg_give(int r, struct hg_step s) API_AVAILABLE(macos(26.0))
{
    const int order = s.kind == HG_HAND;
    const u64 in = atomic_load(&hg_in[r]);
    if ((in == atomic_load(&hg_out[r]) && !hg_waits(&s)) || !hg_runs(r)) { hg_do(&s); return; }
    while (in - atomic_load(&hg_out[r]) >= HG_ROOM) usleep(200);
    // A held command buffer and its allocator are not released while the step is still in the row.
    if (s.queue) CFRetain((__bridge CFTypeRef)s.queue);
    if (s.what) CFRetain((__bridge CFTypeRef)s.what);
    if (s.options) CFRetain((__bridge CFTypeRef)s.options);
    if (s.event) CFRetain((__bridge CFTypeRef)s.event);
    if (s.tell_event) CFRetain((__bridge CFTypeRef)s.tell_event);
    if (order) atomic_fetch_add(&hg_orders[r], 1);
    hg_row[r][in % HG_ROOM] = s;
    atomic_store(&hg_in[r], in + 1);
    if (atomic_load(&hg_out[r]) == in) dispatch_semaphore_signal(hg_there[r]);
}
static int hg_row_of(id queue) { return queue == (id)mtl4_queue ? HG_MAIN : queue == (id)mtl4_fg_queue ? HG_FG : HG_DQ; }
// A wait for the queue's own signal is never held on the CPU: it is handed over at once, in its row's order.
static void hg_wait_own(id queue, id<MTLSharedEvent> event, u64 value) API_AVAILABLE(macos(26.0))
{
    if (@available(macOS 26.0, *)) hg_give(hg_row_of(queue), (struct hg_step){ .kind = HG_WAIT, .queue = queue, .event = event, .value = value });
}
static void hg_wait(id queue, id<MTLSharedEvent> event, u64 value) API_AVAILABLE(macos(26.0))
{
    if (@available(macOS 26.0, *)) hg_give(hg_row_of(queue), (struct hg_step){ .kind = HG_WAIT, .may_hold = 1, .queue = queue, .event = event, .value = value });
}
static void hg_tell(id queue, id<MTLSharedEvent> event, u64 value) API_AVAILABLE(macos(26.0))
{
    if (@available(macOS 26.0, *)) hg_give(hg_row_of(queue), (struct hg_step){ .kind = HG_TELL, .queue = queue, .event = event, .value = value });
}
static void hg_hand(id queue, id<MTL4CommandBuffer> order, MTL4CommitOptions *options) API_AVAILABLE(macos(26.0))
{
    if (@available(macOS 26.0, *)) hg_give(hg_row_of(queue), (struct hg_step){ .kind = HG_HAND, .queue = queue, .what = order, .options = options });
}
static void hg_picture(id queue, id<MTLDrawable> picture) API_AVAILABLE(macos(26.0))
{
    if (@available(macOS 26.0, *)) hg_give(hg_row_of(queue), (struct hg_step){ .kind = HG_PICTURE, .queue = queue, .what = picture });
}
static void hg_show(id queue, id<MTLDrawable> picture, double least_s, double at_time, id<MTLSharedEvent> tell, u64 tell_value) API_AVAILABLE(macos(26.0))
{
    if (@available(macOS 26.0, *)) hg_give(hg_row_of(queue), (struct hg_step){ .kind = HG_SHOW, .queue = queue, .what = picture, .number = least_s > 0 ? least_s : 0, .time = at_time, .tell_event = tell, .tell_value = tell_value });
}
// The same, but `present` presents the picture, now or later.
static void hg_show_by(id queue, id<MTLDrawable> picture, void (^present)(void), id<MTLSharedEvent> tell, u64 tell_value) API_AVAILABLE(macos(26.0))
{
    if (@available(macOS 26.0, *)) hg_give(hg_row_of(queue), (struct hg_step){ .kind = HG_SHOW, .queue = queue, .what = picture, .options = [present copy], .tell_event = tell, .tell_value = tell_value });
}
static void hg_rs_wait(id<MTLSharedEvent> event, u64 value) API_AVAILABLE(macos(26.0))
{
    if (@available(macOS 26.0, *))
        hg_give(HG_RS, (struct hg_step){ .kind = HG_WAIT, .may_hold = 1, .event = event, .value = value });
}
static void hg_rs_commit(id<MTLCommandBuffer> cb) API_AVAILABLE(macos(26.0))
{
    if (@available(macOS 26.0, *))
        hg_give(HG_RS, (struct hg_step){ .kind = HG_COMMIT_M3, .what = cb });
}
// Waits until the row of queue `q` (when it is the main queue) has nothing left in it, for a queue about to be replaced.
static void hg_empty(id queue)
{
    const int r = hg_row_of(queue);
    for (int i = 0; i < 100000 && atomic_load(&hg_out[r]) != atomic_load(&hg_in[r]); i++) usleep(100);
}
// Whether the main queue has got all there was for it within `limit` ns. submit_lock held.
static int hg_through(u64 limit)
{
    const u64 from = now_ns();
    while (atomic_load(&hg_out[HG_MAIN]) != atomic_load(&hg_in[HG_MAIN])) {
        if (now_ns() - from > limit) return 0;
        usleep(100);
    }
    return 1;
}
