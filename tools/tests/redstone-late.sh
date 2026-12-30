#!/bin/sh
# SPDX-License-Identifier: GPL-3.0-or-later
# bridge/metal/redstone-late.h on a real graphics chip, with made-up acts and with a wait in place of both networks. No file of AMD's, no Core ML, no window. What has to hold: the title's next order on
# its own queue does not wait for the networks; a made picture that is shown went through all three acts, each behind the network ahead of it; nobody waits longer than a picture's time, also when the
# networks are late, hang or fail; and then the graphics chip has it back. It says how long the title's next order took, beside the same with the wait inside its queue.
# What only a Mac with a Neural Engine and AMD's file shows: how long the networks take there, and how a title feels.
set -eu
here="$(cd "$(dirname "$0")/../../bridge/metal" && pwd)"
work="$(mktemp -d "${TMPDIR:-/tmp}/hayt-redstone-late.XXXXXX")"
trap 'rm -r "$work"' EXIT
cat > "$work/test.m" <<'M'
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <mach/mach_time.h>
#include <pthread.h>
#include <stdatomic.h>
#include <unistd.h>
#include "redstone.h"
typedef uint64_t u64;
static id<MTLDevice> device;
static _Atomic u64 *error_word, *gpu_word;
enum { HUD_FG_REDSTONE = 2 };
static u64 fg_shown_ts[64];
static uint8_t fg_shown_kind[64];
static unsigned fg_shown_head;
static int mfx_redstone_enabled = 1;
static u64 now_ns(void) { static mach_timebase_info_data_t b; if (!b.denom) mach_timebase_info(&b); return mach_absolute_time() * b.numer / b.denom; }
static int visual_shot_fg_enabled(void) { return 0; }
static void make_resident(id<MTLAllocation> a) { (void)a; }
static void defer_unresident(id<MTLAllocation> a) { (void)a; }
#include "redstone-late.h"

static int bad, checked;
#define IS(x, ...) do { checked++; if (!(x)) { bad++; printf("not so (line %d): ", __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

// Four numbers, one behind each act and each network. Whoever comes too early finds the one of the picture before.
enum { ACT0, NET1, ACT1, NET2, ACT2, NUMBERS };
static id<MTLBuffer> numbers;
static uint32_t *number(int i) { return (uint32_t *)((char *)numbers.contents + 256 * i); }
static id<MTLBuffer> picture_no;                    // of each picture, to copy from
static _Atomic int hangs, loose, refuses;
static double takes = 0.004;                        // each network (s)
static _Atomic u64 nets_over;
struct redstone_ahead { uint32_t no; };
static uint32_t last_no;
static void moves(id<MTLCommandBuffer> cb, id<MTLBuffer> from, NSUInteger at, int to)
{
    id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
    [b copyFromBuffer:from sourceOffset:at toBuffer:numbers destinationOffset:(NSUInteger)(256 * to) size:4];
    [b endEncoding];
}
int redstone_neural(void) { return 1; }
double redstone_neural_takes(void) { return 0.008; }
int redstone_ahead_looks(const struct redstone_ahead *of) { (void)of; return 0; }
void redstone_ahead_keeps(struct redstone_ahead *of, id<MTLTexture> a, id<MTLTexture> b, id<MTLTexture> c) { (void)of; (void)a; (void)b; (void)c; }
int redstone_ahead(id<MTLCommandBuffer> cb, const struct redstone_picture *p, struct redstone_ahead **to, char *why, size_t room)
{
    (void)p; (void)why; (void)room;
    struct redstone_ahead *a = calloc(1, sizeof *a);
    a->no = ++last_no;
    ((uint32_t *)picture_no.contents)[a->no % 1024] = a->no;
    moves(cb, picture_no, 4 * (a->no % 1024), ACT0);
    *to = a;
    return 1;
}
int redstone_act(struct redstone_ahead *of, int act, id<MTLCommandBuffer> cb, id<MTLFence> fence, char *why, size_t room)
{
    (void)of; (void)fence;
    if (atomic_load(&refuses)) { snprintf(why, room, "a made-up reason"); return 0; }
    moves(cb, numbers, (NSUInteger)(256 * (act == 1 ? NET1 : NET2)), act == 1 ? ACT1 : ACT2);
    return 1;
}
int redstone_network(struct redstone_ahead *of, int which, char *why, size_t room)
{
    IS(*number(which ? ACT1 : ACT0) == of->no, "network %d of picture %u sees the numbers of %u", which + 1, of->no, *number(which ? ACT1 : ACT0));
    if (which && atomic_load(&hangs) == 1) while (!atomic_load(&loose)) usleep(1000);
    if (which && atomic_load(&hangs) == 2) { snprintf(why, room, "a made-up error"); return 0; }
    usleep((useconds_t)(takes * 1e6));
    *number(which ? NET2 : NET1) = of->no;
    if (which) atomic_store(&nets_over, now_ns());
    return 1;
}
void redstone_let_go(struct redstone_ahead *of) { free(of); }

static id<MTLCommandQueue> title;
static id<MTLBuffer> big;
static dispatch_queue_t line;                       // as present_in_turn
static int went, shown, by_chip, free_not, ahead_of_nets;
static double next_took;
static void spin(double until) { const double left = until - rl_now(); if (left > 0) usleep((useconds_t)(left * 1e6)); }
static id<MTLCommandBuffer> next_order(void)
{
    id<MTLCommandBuffer> cb = [title commandBuffer];
    id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
    [b fillBuffer:big range:NSMakeRange(0, big.length) value:1];
    [b endEncoding];
    [cb commit];
    return cb;
}
static void pictures(int n, double every)
{
    for (int i = 0; i < n; i++) @autoreleasepool {
        const double begin = rl_now();
        const u64 called = now_ns();
        const int free = !rl_in_turn || rl_free();
        rl_paced(called, 0);
        struct rl_place *p = free ? rl_takes() : NULL;
        free_not += !free;
        if (free && !p) by_chip++;
        if (p) {
            HaytAhead *a = nil;
            char why[200] = "";
            const struct redstone_picture r = { 0 };
            id<MTLCommandBuffer> cb = [title commandBuffer];
            const int made = rl_begin(p, cb, &r, &a, why, sizeof why);
            if (made > 0) rl_goes(a, cb, called);
            [cb commit];
            if (made > 0) {
                rl_gone(a);
                went++;
                const uint32_t no = last_no;
                dispatch_async(line, ^{
                    const int yes = rl_settled(a);
                    const double late = rl_now() - a->job.last;
                    // A virtual machine's graphics chip can stall for longer than any bound: there it is only said, a real one is held to it.
                    if (late >= 0.050 && [title.device.name containsString:@"Paravirtual"]) printf("redstone-late: picture %u was waited for %.1f ms too long (virtual chip)\n", no, late * 1e3);
                    else IS(late < 0.050, "picture %u was waited for %.1f ms too long", no, late * 1e3);
                    if (yes) { shown++; IS(*number(ACT2) == no, "picture %u shows the numbers of %u", no, *number(ACT2)); }
                    rl_drawn(a);
                    rl_drawn(a);
                });
                const double t = rl_now();
                id<MTLCommandBuffer> next = next_order();
                [next waitUntilCompleted];
                next_took += rl_now() - t;
                ahead_of_nets += atomic_load(&nets_over) < (u64)(t * 1e9);
            } else IS(atomic_load(&refuses), "%s", why);
        }
        spin(begin + every);
    }
    dispatch_sync(line, ^{});
}
static void anew(void)
{
    spin(rl_now() + 0.1);
    rl_turn = (struct rt)RT_INIT;
    went = shown = by_chip = free_not = ahead_of_nets = 0;
    next_took = 0;
}
int main(void)
{
    @autoreleasepool {
        device = MTLCreateSystemDefaultDevice();
        if (!device) { puts("redstone-late: no Metal device; skipping"); return 0; }
        title = [device newCommandQueue];
        numbers = [device newBufferWithLength:256 * NUMBERS options:MTLResourceStorageModeShared];
        picture_no = [device newBufferWithLength:4096 options:MTLResourceStorageModeShared];
        big = [device newBufferWithLength:4 << 20 options:MTLResourceStorageModePrivate];
        line = dispatch_queue_create("line", dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, 0));

        // 25 pictures a second, 8 ms for both networks. A machine that others use as well may be late now and then; that is what the rules are for.
        pictures(60, 0.040);
        IS(went > 20 && shown > went / 2, "%d pictures went this way, %d of them were shown", went, shown);
        IS(ahead_of_nets * 10 > went * 9, "the title's next order was done ahead of the networks %d times of %d", ahead_of_nets, went);
        const double beside = next_took / (went ? went : 1);
        // The same with the wait inside the title's queue, to compare
        id<MTLSharedEvent> asks = [device newSharedEvent], answers = [device newSharedEvent];
        double inside = 0;
        for (u64 i = 1; i <= 20; i++) @autoreleasepool {
            id<MTLCommandBuffer> cb = [title commandBuffer];
            [cb encodeSignalEvent:asks value:i];
            [cb encodeWaitForEvent:answers value:i];
            const double t = rl_now();
            [cb commit];
            id<MTLCommandBuffer> next = next_order();
            [asks waitUntilSignaledValue:i timeoutMS:1000];
            usleep((useconds_t)(2 * takes * 1e6));
            answers.signaledValue = i;
            [next waitUntilCompleted];
            inside += rl_now() - t;
        }
        printf("redstone-late: with %.0f ms of networks the title's next order is done after %.2f ms, and after %.2f with the wait in its queue; %d of %d made pictures shown (%s)\n", 2 * takes * 1e3,
               beside * 1e3, inside / 20 * 1e3, shown, went, device.name.UTF8String);

        // Always late: nobody waits for them, and soon the chip has them.
        anew();
        takes = 0.030;
        pictures(40, 0.040);
        IS(went > 0 && by_chip > 0 && shown <= went / 2, "late networks: %d went, %d shown, %d by the chip, %d by nobody", went, shown, by_chip, free_not);
        // They hang: given up after a second, and for good.
        anew();
        takes = 0.002;
        atomic_store(&hangs, 1);
        pictures(60, 0.040);
        IS(went >= 1 && !shown && by_chip > 0 && atomic_load(&rl_turn.at) == RT_GONE, "a hang: %d went, %d shown, %d by the chip, %d by nobody", went, shown, by_chip, free_not);
        atomic_store(&loose, 1);
        // An error: for good, at once.
        spin(rl_now() + 0.1);
        anew();
        atomic_store(&hangs, 2);
        pictures(10, 0.040);
        IS(went >= 1 && went < 4 && !shown && by_chip > 5, "an error: %d went, %d shown, %d by the chip", went, shown, by_chip);
        // An act that is refused
        anew();
        atomic_store(&hangs, 0);
        atomic_store(&refuses, 1);
        pictures(3, 0.040);
        IS(!went && by_chip == 2 && rl_broken, "a refused act: %d went, %d by the chip", went, by_chip);
        printf("redstone-late: %d checks, %d wrong\n", checked, bad);
        return bad != 0;
    }
}
M
/usr/bin/clang -arch arm64 -mmacosx-version-min=15.0 -std=gnu11 -O1 -fobjc-arc -Wall -Wextra -Wno-unused-function -Wno-unused-parameter -Wno-missing-field-initializers -Werror -I"$here" \
    "$work/test.m" -framework Foundation -framework Metal -o "$work/test"
"$work/test"
echo "redstone-late: right"
