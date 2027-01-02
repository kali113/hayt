#!/bin/sh
# bridge/metal/queue-overlap.h: every encoder gets its time and says whose work is in it, an encoder with two pieces in
# it says how many commands each has, work of two queues runs one behind the other, and the file is kept, begun anew and
# added to. Ends with what the marks cost. Apple Silicon, macOS 26; no window.
# BRIDGE_DYLIB: a built bridge. BEFORE_DYLIB: one without the marks, to compare the cost and what the GPU wrote.
set -eu

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
TMP=$(mktemp -d "${TMPDIR:-/tmp}/hayt-queue-overlap.XXXXXX")
trap 'rm -rf "$TMP"' EXIT

grep -q 'QueueOverlap = 38,' "$ROOT/crates/hayt-metal-bridge/src/bridge.rs"

{
    cat <<'HDR'
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dlfcn.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
typedef uint64_t u64;
HDR
    sed -n '/^#define HAYT_BRIDGE_ABI_VERSION /p; /^#define ABI /p; /^struct init_args /p; /^struct submit_args /p; /^struct wait_args /p; /^struct texture_args /p; /^struct new_buffer_args /p; /^struct memory_args /p; /^struct view_args /p; /^struct buffer_view_args /p' \
        "$ROOT"/bridge/metal/bridge-*.h "$ROOT/bridge/metal/heap-pools.h"
    sed -n '/^struct qo_[a-z]* {.*};/p' "$ROOT/bridge/metal/queue-overlap.h"
    cat <<'OBJC'
#define CHECK(c, ...) do { if (!(c)) { fprintf(stderr, "queue-overlap: %s: ", #c); fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); return 1; } } while (0)
enum { TEXTURES = 6, SIDE = 4096, BYTES = 64 << 20 };
static uint32_t (**calls)(void *);
static _Atomic u64 comp, errs, gpu_ns;
static u64 s[4096], n;
static struct qo_mark marks[64];
static uint32_t marked;
static u64 textures[TEXTURES], buffer, *cpu;

static void piece(uint32_t node) { marks[marked++] = (struct qo_mark){ (uint32_t)n, node }; }
static void barrier(void) { s[n++] = 2ull | (1ull << 16); }
static void fill(u64 at, u64 bytes, u64 value) { const u64 c[] = { 4ull | (5ull << 16), buffer, at, bytes, value }; memcpy(s + n, c, sizeof(c)); n += 5; }
static void clear_pass(int t)                       // a pass that only clears
{
    memset(s + n, 0, 53 * 8);
    s[n] = 5ull | (53ull << 16);
    s[n + 1] = textures[t]; s[n + 3] = 1;
    s[n + 49] = s[n + 50] = SIDE; s[n + 51] = 1; s[n + 52] = 1;
    n += 53;
    s[n++] = 6ull | (1ull << 16);
}
static void clear_rect(int t)                       // a pass that draws
{
    const u64 c[10] = { 44ull | (10ull << 16), textures[t], 0, 0, 1, 0, 0, (SIDE / 2) | ((u64)(SIDE / 2) << 32), 0x3f800000, 0x3f80000000000000ull };
    memcpy(s + n, c, sizeof(c)); n += 10;
}
static u64 submit(uint32_t id)
{
    if (id) { struct qo_args a = { .op = 0, .at = (u64)(uintptr_t)marks, .count = marked, .id = id }; calls[38](&a); }
    struct submit_args sa = { .stream = (u64)(uintptr_t)s, .words = n };
    if (calls[7](&sa) || !sa.ok) { fprintf(stderr, "submit stopped at word %llu\n", sa.bad); return 0; }
    n = marked = 0;
    return sa.serial;
}
static int done(u64 serial)
{
    struct wait_args wa = { .serial = serial, .timeout_ms = 5000 };
    return serial && !calls[8](&wa) && wa.done >= serial;
}
static struct qo_row rows[4096];
static u64 take(void) { struct qo_args a = { .op = 1, .at = (u64)(uintptr_t)rows, .count = 4096 }; calls[38](&a); return a.count; }
// The time of `node`: where it starts and ends, and its rows.
static int span(u64 count, uint32_t node, u64 *from, u64 *to)
{
    int found = 0;
    *from = ~0ull; *to = 0;
    for (u64 i = 0; i < count; i++) if (rows[i].kind != 15 && rows[i].node == node) {
        found++;
        if (rows[i].start < *from) *from = rows[i].start;
        if (rows[i].end > *to) *to = rows[i].end;
    }
    return found;
}
static int cmp(const void *a, const void *b) { const double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y; }

int main(int argc, char **argv)
{
    @autoreleasepool {
        void *lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
        CHECK(lib && (calls = dlsym(lib, "__wine_unix_call_funcs")), "%s", dlerror());
        const int with = argc > 2;
        struct init_args ia = { .abi = ABI, .completion = (u64)(uintptr_t)&comp, .errors = (u64)(uintptr_t)&errs, .gpu_ns = (u64)(uintptr_t)&gpu_ns };
        CHECK(!calls[0](&ia) && ia.ok, "%s", ia.err);
        struct new_buffer_args ba = { .len = BYTES };
        CHECK(!calls[16](&ba) && ba.ok, "no buffer");
        buffer = ba.handle; cpu = (u64 *)(uintptr_t)ba.cpu;
        for (int t = 0; t < TEXTURES; t++) {
            struct texture_args ta = { .type = 2, .format = 70, .width = SIDE, .height = SIDE, .depth = 1, .layers = 1, .levels = 1, .samples = 1, .usage = 7, .storage = 2 };
            CHECK(!calls[9](&ta) && ta.ok, "no texture");
            textures[t] = ta.handle;
        }
        if (with) {
            struct qo_args about = { .op = 2 };
            calls[38](&about);
            if (!about.ok) { printf("queue-overlap: skipped, no Metal 4 command path here (%s)\n", about.text); return 0; }
            CHECK(strstr(about.text, "Apple") && strstr(about.text, "macOS "), "%s", about.text);
            // Pieces 1 and 3 on the graphics queue, 2 and 4 on a compute queue, 5 cut in two by a drain.
            piece(0); fill(0, 1 << 20, 1); barrier();
            piece(1); clear_pass(0); clear_rect(0);
            piece(2); barrier(); fill(0, BYTES, 2); barrier(); fill(0, BYTES, 3);
            piece(3); barrier(); clear_pass(1);
            const u64 first = submit(7);
            piece(4); fill(0, BYTES / 2, 4); fill(BYTES / 2, BYTES / 4, 4);
            piece(5); fill(BYTES / 4 * 3, BYTES / 4, 5); barrier();
            s[n++] = 42ull | (2ull << 16); s[n++] = 0;
            fill(0, BYTES, 6);
            const u64 second = submit(8);
            fill(0, 4096, 7);                       // a submission of Hayt's own, with no marks
            const u64 third = submit(0);
            CHECK(done(first) && done(second) && done(third), "the GPU did not finish");
            u64 count = 0;
            for (int i = 0, last = 0; i < 1000 && last < 2; i++, usleep(1000)) {
                struct qo_args a = { .op = 1, .at = (u64)(uintptr_t)(rows + count), .count = 4096 - count };
                calls[38](&a);
                for (u64 k = count; k < count + a.count; k++) last += rows[k].kind == 15 && rows[k].ops && rows[k].submission != 7;
                count += a.count;
            }
            for (u64 i = 0; i < count; i++)
                printf("  submission %u encoder %u piece %u kind %u commands %u: %.3f ms from %.3f\n", rows[i].submission, rows[i].encoder, rows[i].node,
                       rows[i].kind, rows[i].ops, (rows[i].end - rows[i].start) / 1e6, (double)(int64_t)(rows[i].start - rows[0].start) / 1e6);
            u64 from[6], to[6];
            const int want[6] = { 3, 2, 1, 1, 1, 2 };   // 0: with the mark of the GPU trail
            for (uint32_t p = 0; p < 6; p++) {
                const int found = span(count, p, &from[p], &to[p]);
                CHECK(found == want[p], "piece %u: %d rows, not %d", p, found, want[p]);
                CHECK(from[p] && from[p] != ~0ull && to[p] > from[p], "piece %u has no time", p);
            }
            // Every moment of one queue's work comes behind the other's: 1 graphics, 2 compute, 3 graphics, 4 compute.
            for (int p = 1; p < 4; p++) CHECK(from[p + 1] >= to[p], "piece %d began before %d was over", p + 1, p);
            int over = 0, shared = 0;
            for (u64 i = 0; i < count; i++) {
                const struct qo_row *r = rows + i;
                if (r->kind == 15) over += r->submission == 7 ? r->ops == 1 : r->submission == 8 ? (r->ops == 2) * 10 + (r->ops == 0) * 100 : 0;
                if (i && r->encoder == r[-1].encoder && r->kind == 0 && r[-1].kind == 0 && r[-1].node == 4 && r->node == 5) shared += r[-1].ops == 2 && r->ops == 1 && r->start == r[-1].start;
                if (r->kind == 1) CHECK(r->node == 1 || r->node == 3, "a pass of piece %u", r->node);
            }
            CHECK(over == 111, "command buffers: %d", over);
            // The encoders of a command buffer add up to what Metal says it took.
            for (u64 i = 0, at = 0, sum = 0; i < count; i++) {
                const struct qo_row *r = rows + i;
                if (r->kind == 15) {
                    const u64 whole = r->end - r->start;
                    printf("  command buffer of %u: %.3f ms, its encoders %.3f ms\n", r->submission, whole / 1e6, sum / 1e6);
                    CHECK(sum <= whole + 2000 && sum + whole / 20 + 100000 >= whole, "%llu of %llu ns", sum, whole);
                    at = sum = 0;
                } else if (r->end > at) { sum += r->end - (r->start > at ? r->start : at); at = r->end; }
            }
            CHECK(shared == 1, "the encoder of pieces 4 and 5");
            CHECK(!take(), "rows came twice");
            // Many in flight, each of them in six command buffers: all find a place for their marks.
            u64 last = 0;
            for (int i = 0; i < 40; i++) {
                for (int k = 0; k < 6; k++) { piece((uint32_t)(20 + k)); fill(0, BYTES, (u64)k); if (k < 5) { s[n++] = 42ull | (2ull << 16); s[n++] = 0; } }
                last = submit((uint32_t)(100 + i));
            }
            CHECK(done(last), "the GPU did not finish");
            u64 timed = 0, untimed = 0, ends = 0;
            for (int i = 0; i < 2000 && ends < 40; i++, usleep(1000)) {
                count = take();
                for (u64 k = 0; k < count; k++) {
                    if (rows[k].kind == 15) ends += rows[k].ops == 6;
                    else if (rows[k].start) timed++;
                    else untimed++;
                }
            }
            printf("  240 command buffers: %llu with times, %llu without\n", timed, untimed);
            CHECK(ends == 40 && timed + untimed == 240 && timed == 240, "%llu submissions came back, %llu command buffers without times", ends, untimed);

            // The file.
            struct qo_args f = { .op = 3, .at = (u64)(uintptr_t)argv[2], .count = 10 };
            NSString *path = [@(argv[2]) stringByAppendingPathComponent:@"queue-overlap.txt"];
            calls[38](&f);
            CHECK(f.ok && !f.count, "a new file");
            struct qo_args w = { .op = 4, .at = (u64)(uintptr_t)"12345678", .count = 8 };
            CHECK(!calls[38](&w) && w.ok, "not written");
            f.count = 10; calls[38](&f);
            CHECK(f.ok && f.count == 8, "a small file stays: %llu", f.count);
            calls[38](&w);
            CHECK([[NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:nil] isEqual:@"1234567812345678"], "added to its end");
            f.count = 10; calls[38](&f);
            CHECK(f.ok && !f.count && [NSData dataWithContentsOfFile:path].length == 0, "a large one begins anew");
        }
        // What it costs: 200 submissions of 40 encoders, CPU time to encode and GPU time. Passes overlap each other.
        double cpu_us[200], gpu_us[200];
        for (int i = 0; i < 220; i++) {
            for (int k = 0; k < 10; k++) {
                piece((uint32_t)(100 + k)); clear_pass(k % TEXTURES); clear_rect((k + 1) % TEXTURES); clear_rect((k + 2) % TEXTURES); barrier(); fill((u64)k << 20, 1 << 20, (u64)k); barrier();
            }
            const u64 g = atomic_load(&gpu_ns), t = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
            const u64 serial = submit(with ? (uint32_t)(1000 + i) : 0);
            const double took = (double)(clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - t) / 1e3;
            CHECK(done(serial), "the GPU did not finish");
            for (int j = 0; j < 200 && atomic_load(&comp) < serial; j++) usleep(200);
            if (i >= 20) { cpu_us[i - 20] = took; gpu_us[i - 20] = (double)(atomic_load(&gpu_ns) - g) / 1e3; }
        }
        CHECK(!atomic_load(&errs), "GPU errors");
        u64 sum = 0;
        for (int i = 0; i < (10 << 20) / 8; i++) sum = sum * 31 + cpu[i];
        qsort(cpu_us, 200, 8, cmp); qsort(gpu_us, 200, 8, cmp);
        printf("queue-overlap: %s: 40 encoders: %.1f us to encode, %.1f us on the GPU (middle of 200), memory %016llx\n",
               with ? "marks" : "no marks", cpu_us[100], gpu_us[100], sum);
        return 0;
    }
}
OBJC
} > "$TMP/check.m"

DYLIB="${BRIDGE_DYLIB:-}"
if [ ! -f "$DYLIB" ]; then
    sh "$ROOT/tools/macos/build-metal-bridge.sh" "$TMP/out" none
    DYLIB="$TMP/out/arm64-unix/hayt_metal.dylib"
fi
/usr/bin/clang -arch arm64 -mmacosx-version-min=26.0 -O2 -fobjc-arc -Wall -Werror -Wno-unused-function "$TMP/check.m" \
    -framework Foundation -framework Metal -o "$TMP/check"
mkdir "$TMP/file"
export HAYT_METAL4_CMD=1
"$TMP/check" "$DYLIB" "$TMP/file" 2> "$TMP/err" || { cat "$TMP/err" >&2; exit 1; }
if [ -f "${BEFORE_DYLIB:-}" ]; then
    for _ in 1 2; do
        "$TMP/check" "$BEFORE_DYLIB" 2> "$TMP/err" || { cat "$TMP/err" >&2; exit 1; }
        "$TMP/check" "$DYLIB" "$TMP/file" 2> "$TMP/err" | tail -1
    done
fi
echo "queue-overlap: ok"
