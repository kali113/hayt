#!/bin/sh
# When the bridge hands something over to the queues of the GPU (bridge/metal/handoff-gate.h): its own text
# with made-up queues, orders and events. No GPU is asked for anything.
set -eu
root="$(cd "$(dirname "$0")/../.." && pwd)"
tmp="$(mktemp -d "${TMPDIR:-/tmp}/hayt-gate.XXXXXX")"
trap 'rm -f "$tmp/check.m" "$tmp/check"; rmdir "$tmp"' EXIT

{
    cat <<'OBJC'
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <assert.h>
#include <pthread.h>
#include <stdatomic.h>
#include <unistd.h>
typedef unsigned long long u64;
static u64 now_ns(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }
static void hf_sag(const char *form, ...) { (void)form; }
static int hf_an(void) { return 0; }
static void hf_zurueck(int place, int yes) { (void)place; (void)yes; }
static void zt_zurueck(u64 line, int yes) { (void)line; (void)yes; }
static int hf_letzter(void) { return -1; }
static u64 zt_letzter(void) { return 0; }
static __strong id mtl4_queue, mtl4_fg_queue, mtl4_disp_queue;
static _Atomic u64 reached;
static _Atomic int deaf, waits;
@interface Event : NSObject
@end
@implementation Event
- (uint64_t)signaledValue { return atomic_load(&reached); }
- (BOOL)waitUntilSignaledValue:(uint64_t)value timeoutMS:(uint64_t)ms
{
    atomic_fetch_add(&waits, 1);
    const u64 until = now_ns() + ms * 1000000ull;
    while (now_ns() < until) {
        if (!atomic_load(&deaf) && atomic_load(&reached) >= value) return YES;
        usleep(50);
    }
    return NO;
}
@end
static _Atomic int committed, enqueued, gone;
enum { MOST = 4000 };
static int came[MOST];
static u64 at_value[MOST];
@interface Order : NSObject { @public int number, place, commits; void (^handler)(id); }
@end
@implementation Order
- (void)addCompletedHandler:(void (^)(id))block { assert(!handler && !commits); handler = block; }
- (void)commit
{
    assert(!commits++);
    const int n = atomic_load(&committed);
    came[n] = number;
    at_value[n] = atomic_load(&reached);
    if (handler) handler(self);
    atomic_store(&committed, n + 1);
}
- (void)dealloc { atomic_fetch_add(&gone, 1); }
@end
enum { LOG = 64 };
static _Atomic int log_n;
static char log_kind[LOG];
static int log_num[LOG];
@interface Queue : NSObject { @public int row; }
@end
@implementation Queue
- (void)note:(char)k n:(int)n { const int i = atomic_fetch_add(&log_n, 1); log_kind[i] = k; log_num[i] = n; }
- (void)waitForEvent:(id)e value:(u64)v { (void)e; (void)v; [self note:'w' n:0]; }
- (void)signalEvent:(id)e value:(u64)v { (void)e; (void)v; [self note:'t' n:0]; }
- (void)waitForDrawable:(id)d { (void)d; [self note:'p' n:0]; }
- (void)signalDrawable:(id)d { (void)d; [self note:'s' n:0]; }
- (void)commit:(const id *)orders count:(NSUInteger)n options:(id)o { (void)o; assert(n == 1); [self note:'c' n:((Order *)orders[0])->number]; [(Order *)orders[0] commit]; }
@end
static _Atomic int shown;
@interface Drawable : NSObject
@end
@implementation Drawable
- (void)present { atomic_fetch_add(&shown, 1); atomic_fetch_add(&log_n, 1); log_kind[atomic_load(&log_n) - 1] = 'P'; }
- (void)presentAfterMinimumDuration:(CFTimeInterval)t { (void)t; [self present]; }
- (void)presentAtTime:(CFTimeInterval)t { (void)t; [self present]; }
@end
OBJC
    cat "$root/bridge/metal/handoff-gate.h"
    cat <<'OBJC'
static int made;
static void order(u64 value)
{
    (void)value;
    @autoreleasepool {
        Order *o = [Order new];
        o->number = made++;
        MTL4CommitOptions *opts = [MTL4CommitOptions new];
        hg_hand(mtl4_queue, (id<MTL4CommandBuffer>)o, opts);
    }
}
static void settle(int n)
{
    for (int i = 0; i < 20000 && atomic_load(&committed) < n; i++) usleep(100);
    assert(atomic_load(&committed) == n);
}
int main(void)
{
    @autoreleasepool {
        Queue *q = [Queue new]; mtl4_queue = (id)q;
        mtl4_fg_queue = (id)[Queue new];
        mtl4_disp_queue = (id)[Queue new];
        // A wait that is already over and nothing in front: at once, on this thread, no thread made.
        atomic_store(&reached, 5);
        id<MTLSharedEvent> e = (id<MTLSharedEvent>)[Event new];
        hg_wait(mtl4_queue, e, 5);
        order(0);
        assert(atomic_load(&committed) == 1 && !hg_there[HG_MAIN]);
        // A wait that is not over: it and all behind it are held, and the row moves on when the value comes.
        hg_wait(mtl4_queue, e, 6);
        order(0);
        usleep(30000);
        assert(atomic_load(&committed) == 1 && atomic_load(&hg_orders[HG_MAIN]) == 1);
        atomic_store(&reached, 6);
        settle(2);
        assert(at_value[1] >= 6 && !atomic_load(&hg_orders[HG_MAIN]));
        // Nothing held any more.
        order(0);
        assert(atomic_load(&committed) == 3);
        usleep(20000);
        assert(atomic_load(&gone) == 3);
        // With one wait held, a signal, a commit and a present behind it all come out in that order.
        atomic_store(&log_n, 0);
        hg_wait(mtl4_queue, e, 17);
        hg_tell(mtl4_queue, e, 19);
        Order *o = [Order new]; o->number = 77;
        hg_hand(mtl4_queue, (id<MTL4CommandBuffer>)o, [MTL4CommitOptions new]);
        Drawable *pic = [Drawable new];
        hg_picture(mtl4_queue, (id<MTLDrawable>)pic);
        hg_show(mtl4_queue, (id<MTLDrawable>)pic, 0, 0, nil, 0);
        usleep(30000);
        assert(atomic_load(&committed) == 3 && atomic_load(&log_n) == 0);
        atomic_store(&reached, 17);
        settle(4);
        for (int i = 0; i < 1000 && atomic_load(&log_n) < 6; i++) usleep(100);
        assert(atomic_load(&log_n) == 6);
        assert(log_kind[0] == 'w' && log_kind[1] == 't' && log_kind[2] == 'c' && log_num[2] == 77 && log_kind[3] == 'p' && log_kind[4] == 's' && log_kind[5] == 'P');
        // A queue's wait for its own signal is not held on the CPU.
        atomic_store(&reached, 0);
        hg_tell(mtl4_queue, e, 30);
        hg_wait_own(mtl4_queue, e, 31);
        usleep(5000);
        assert(atomic_load(&committed) == 4);
        atomic_store(&reached, 31);
        printf("ok: handoff gate (%d orders)\n", atomic_load(&committed));
    }
    return 0;
}
OBJC
} > "$tmp/check.m"

/usr/bin/clang -Wall -Wno-unused-function -Wno-incomplete-implementation -fobjc-arc -mmacosx-version-min=26.0 \
    -framework Foundation -framework Metal "$tmp/check.m" -o "$tmp/check"
"$tmp/check"
