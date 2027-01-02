// How long each encoder took on the GPU, and whose work was in it: the times behind crates/hayt-gpu/src/queue_overlap.rs,
// which works out how much of the title's compute could run beside its graphics. Measuring only. Metal 4 command path.
//
// The caller says ahead of a submission which words of the stream belong to which piece of the title's lists (a table
// beside the stream: the stream is what it was). Every encoder gets two time marks of its own, in the coarse way that
// Metal takes at the encoder's ends: no encoder is split for one, and no barrier goes in. An encoder with the work of
// several pieces has one time for all of them, and says how many commands each had.
//
// These marks see dispatches and draws. Copies, fills and ray structures they do not see, and MetalFX makes encoders of
// its own. Every encoder waits for the one before it (mtl4_fence), so what such an encoder took is what lies between
// its neighbours: it lasts until the next one begins, or until the command buffer is over. That counts a pause between
// the two (some us) as its time.
//
// Measured on an Apple 10 (M5 Pro) only: passes and dispatches that overlap take as long with these marks as without.
// Two other kinds are not used, as they change what is measured: marks inside an encoder in the fine way made short
// dispatches four times as long, and marks between encoders made copies beside dispatches a fifth longer.
//
// 38: by `op`:
// 0: the next submission of this thread is number `id`, and its marks are the `count` at `at`.
// 1: takes up to `count` rows to `at`; `count` out, `lost`: rows there was no room for; `now`: the clock of the rows.
// 2: `text`: the chip and the macOS version; `ok` 0: no Metal 4 command path, no times.
// 3: opens the file for a run, in the folder `at` (0: the fixed one): what an earlier run wrote stays if it is at most
//    `count` bytes, else the file begins anew. `count` out: its bytes.
// 4: adds the `count` bytes at `at` to the file. `ok` 0: that failed.
// For crates/hayt-gpu/src/switch_in_play.rs:
// 5: `id`: the bits of switch-in-play.h from now on; `count`: the percentage to show + 1, 0: as it is. `now`: the
//    processor time of this process in ns.
// 6: the `count` bytes at `at` are the whole of switch-in-play.txt from now on, in the folder `id` (0: the fixed one): a
//    file beside it takes its place once it is written, so a run that is killed leaves the old one or the new one.
// 7: up to `count` bytes of that file to `at`; `count` out.
// 8: up to `count` compute pipelines to `at`, the one of `pipe` 2 first; `count` out: how many there are.
#pragma once
#include <fcntl.h>
#include <sys/stat.h>

// One row as Rust reads it (`Row`). `start`, `end`: ns on the clock of mach_absolute_time, both 0: no time.
// kind: 0 compute encoder, 1 render, 2 upscaler, 3 compute encoder with ray structures in it, 15: a command buffer of `submission` is over, and it had `ops` of them
// (0: not the last one); its times are then those of the command buffer.
// pipe: what those commands were: 0 no dispatch of the title's (draws, copies, fills), 1 ray structures, from 2 on the
// compute pipeline with this number (op 8).
struct qo_row { uint64_t start, end; uint32_t submission, encoder, node, kind, ops, pipe; };
_Static_assert(sizeof(struct qo_row) == 40, "a row as Rust lays it out");
struct qo_mark { uint32_t word, node; };        // from this word on it is the work of this piece
struct qo_args { uint64_t op, at, count, id, now, lost, ok; char text[256]; };
enum { QO_BUFFER = 15 };

// A process gets 32 counter heaps of at most 4096 marks (Apple 10, macOS 27), and others want some too: a few heaps,
// each cut into places for several command buffers.
enum { QO_ENCODERS = 512, QO_SHARES = 4096, QO_HEAPS = 9, QO_CUTS = 4, QO_PLACES = QO_HEAPS * QO_CUTS, QO_ROWS = 65536 };
static os_unfair_lock qo_lock = OS_UNFAIR_LOCK_INIT;
static struct qo_row *qo_ring;
static uint64_t qo_in, qo_out, qo_lost;
static _Atomic uint32_t qo_number;
static __thread struct { const struct qo_mark *marks; uint32_t count, id; } qo_next;
static char qo_path[1024];

static void qo_put(const struct qo_row *rows, int n)
{
    os_unfair_lock_lock(&qo_lock);
    if (!qo_ring) qo_ring = malloc(QO_ROWS * sizeof(*qo_ring));
    for (int i = 0; i < n; i++) {
        if (!qo_ring || qo_in - qo_out >= QO_ROWS) { qo_lost++; continue; }
        qo_ring[qo_in++ % QO_ROWS] = rows[i];
    }
    os_unfair_lock_unlock(&qo_lock);
}

// Whether a command of the stream gives the GPU something to do, and not only a state to the next one.
static int qo_works(uint64_t kind)
{
    switch (kind) {
        case K_BARRIER: case K_END_PASS: case K_RENDER_PIPELINE: case K_RASTER: case K_VIEWPORTS: case K_SCISSORS:
        case K_BLEND_COLOR: case K_STENCIL_REF: case K_ARGS: case K_VERTEX_BUFFERS: case K_DISCARD: case K_DRAIN:
        case K_RT_LANE: case K_RT_JOIN: case K_DEPTH_BOUNDS: return 0;
        default: return 1;
    }
}

// What is noted for one command buffer.
struct qo_buffer {
    int place;                                  // where its marks go, -1: no place was free
    int encoders, shares, open, pending;        // open: the encoder commands go to now, -1: none
    uint32_t submission, node, pipe;            // node, pipe: of the command at hand
    uint64_t over;                              // encoders past QO_ENCODERS
    // blind: copies or ray structures in it; seen: dispatches or draws; until: ray structures that run beside what
    // follows last at most until this encoder begins, which waits for them.
    struct { uint32_t kind, opener; uint8_t blind, seen, lane; int32_t until; } encoder[QO_ENCODERS];
    struct { uint32_t encoder, node, ops, pipe; } share[QO_SHARES];
};

static void qo_share(struct qo_buffer *b, int encoder, uint32_t node)
{
    if (encoder < 0) return;
    const int last = b->shares - 1;
    if (last >= 0 && b->share[last].encoder == (uint32_t)encoder && b->share[last].node == node && b->share[last].pipe == b->pipe) { b->share[last].ops++; return; }
    if (b->shares == QO_SHARES) return;
    b->share[b->shares].encoder = (uint32_t)encoder;
    b->share[b->shares].node = node;
    b->share[b->shares].pipe = b->pipe;
    b->share[b->shares++].ops = 1;
}

// The next command, of `kind` and piece `node`. Only now is it known which encoder the one before went to.
static void qo_command(struct qo_buffer *b, uint64_t kind, uint32_t node)
{
    if (!b) return;
    if (b->pending) qo_share(b, b->open >= 0 ? b->open : b->encoders - 1, b->node);
    b->node = node;
    b->pipe = 0;
    b->pending = qo_works(kind);
}

// The numbers of the compute pipelines, by their handle. submit_lock.
enum { QO_PIPES = 16384 };
static uint64_t qo_pipes[QO_PIPES];             // in the order they came
static uint32_t qo_pipe_at[2 * QO_PIPES];       // their number + 1 by hash, 0: free
static _Atomic uint32_t qo_pipe_n;

static void qo_pipe(struct qo_buffer *b, uint64_t handle)
{
    if (!b) return;
    uint32_t at = (uint32_t)((handle >> 4) * 0x9e3779b97f4a7c15ull >> 49);      // 15 bits
    for (; qo_pipe_at[at]; at = (at + 1) % (2 * QO_PIPES))
        if (qo_pipes[qo_pipe_at[at] - 1] == handle) { b->pipe = qo_pipe_at[at] + 1; return; }
    const uint32_t n = atomic_load_explicit(&qo_pipe_n, memory_order_relaxed);
    if (n == QO_PIPES) return;
    qo_pipes[n] = handle;
    qo_pipe_at[at] = n + 1;
    atomic_store_explicit(&qo_pipe_n, n + 1, memory_order_release);
    b->pipe = n + 2;
}

static uint32_t qo_node(const struct qo_mark *marks, uint32_t count, uint32_t *at, uint64_t word)
{
    if (!count) return 0;
    if (*at >= count || marks[*at].word > word) *at = 0;    // the ray lane reads on further ahead and comes back
    while (*at + 1 < count && marks[*at + 1].word <= word) ++*at;
    return marks[*at].word <= word ? marks[*at].node : 0;
}

// An encoder begins: the number of its marks, -1: it gets none.
static int qo_open(struct qo_buffer *b, uint32_t kind)
{
    if (!b) return -1;
    if (b->encoders == QO_ENCODERS) { b->open = -1; b->over++; return -1; }
    b->open = b->encoders++;
    b->encoder[b->open].kind = kind;
    b->encoder[b->open].blind = kind == 2;
    b->encoder[b->open].seen = kind == 1;
    b->encoder[b->open].lane = 0;
    b->encoder[b->open].until = -1;
    b->encoder[b->open].opener = b->node;
    return b->place < 0 ? -1 : b->open;
}

static int qo_close(struct qo_buffer *b)
{
    if (!b || b->open < 0) return -1;
    const int e = b->open;
    // An encoder a command begins and ends by itself.
    if (b->pending && (!b->shares || b->share[b->shares - 1].encoder != (uint32_t)e)) qo_share(b, e, b->node);
    b->open = -1;
    return b->place < 0 ? -1 : e;
}

static void qo_blind(struct qo_buffer *b) { if (b && b->open >= 0) b->encoder[b->open].blind = 1; }
static void qo_rays(struct qo_buffer *b) { if (b && b->open >= 0) { b->encoder[b->open].kind = 3; b->pipe = 1; } }
static void qo_seen(struct qo_buffer *b) { if (b && b->open >= 0) b->encoder[b->open].seen = 1; }
// The open encoder runs beside what follows; `joined`: it waits for the last one that did.
static void qo_lane(struct qo_buffer *b, int lane, int joined)
{
    if (!b || b->open < 0) return;
    for (int e = b->open - 1; joined && e >= 0; e--) if (b->encoder[e].lane) {
        if (b->encoder[e].until < 0) b->encoder[e].until = b->open;
        break;
    }
    b->encoder[b->open].lane = lane != 0;
}

// When each encoder began and ended, in ns, from its marks and its neighbours. `t`: two for each; both 0: not known.
static void qo_times(const struct qo_buffer *b, uint64_t *t, uint64_t began, uint64_t ended)
{
    uint64_t before = began;                                    // the end of what the next one waits for
    for (int e = 0; e < b->encoders; e++) {
        if (b->encoder[e].lane) continue;
        if (!b->encoder[e].blind) {
            if (t[2 * e + 1] > before) before = t[2 * e + 1];
            continue;
        }
        // All blind ones up to the next that is not, one after the other: no mark lies between them.
        int next = e + 1, run = 1;
        uint64_t to = ended;
        for (; next < b->encoders; next++) {
            if (b->encoder[next].lane) continue;
            if (b->encoder[next].seen && t[2 * next]) { to = t[2 * next]; break; }
            run++;
        }
        uint64_t from = b->encoder[e].seen && t[2 * e] ? t[2 * e] : before;
        if (from && to < from) to = from;
        for (int i = e, k = 0; i < next; i++) {
            if (b->encoder[i].lane) continue;
            const uint64_t a = from + (to - from) / (uint64_t)run * (uint64_t)k, z = ++k == run ? to : from + (to - from) / (uint64_t)run * (uint64_t)k;
            const uint64_t own = b->encoder[i].seen ? t[2 * i + 1] : 0;
            t[2 * i] = from ? a : 0;
            t[2 * i + 1] = from ? (own > z ? own : z) : 0;
        }
        if (to > before) before = to;
        e = next - 1;
    }
    for (int e = 0; e < b->encoders; e++) {
        const int u = b->encoder[e].lane ? b->encoder[e].until : -1;
        if (u >= 0 && t[2 * e] && t[2 * u] > t[2 * e + 1]) t[2 * e + 1] = t[2 * u];
    }
}

// The rows of a command buffer whose marks are `ticks` (NULL: none), then the row that it is over.
static void qo_rows(const struct qo_buffer *b, const uint64_t *ticks, double ns_per_tick, uint32_t of, uint64_t began, uint64_t ended)
{
    struct qo_row *rows = calloc((size_t)(b->encoders + b->shares) + 1, sizeof(*rows));
    uint64_t *t = calloc(2 * (size_t)b->encoders + 1, sizeof(*t));
    if (!rows || !t) { free(rows); free(t); return; }
    for (int e = 0; ticks && e < b->encoders; e++) {
        // A mark the GPU did not write is an old one of another command buffer: it lies outside of this one. (Making
        // the places invalid in between would say so too, but it also wiped marks next to them that were under way.)
        const uint64_t from = (uint64_t)((double)ticks[2 * e] * ns_per_tick), to = (uint64_t)((double)ticks[2 * e + 1] * ns_per_tick);
        if (from + 20000 < began || to > ended + 20000 || to < from) continue;
        t[2 * e] = from;
        t[2 * e + 1] = to;
    }
    if (ticks) qo_times(b, t, began, ended);
    const uint32_t first = atomic_fetch_add(&qo_number, (uint32_t)b->encoders + 1);
    int n = 0, s = 0;
    for (int e = 0; e < b->encoders; e++) {
        struct qo_row r = { t[2 * e], t[2 * e + 1], b->submission, first + (uint32_t)e, b->encoder[e].opener, b->encoder[e].kind, 1, b->encoder[e].kind == 3 };
        if (s >= b->shares || b->share[s].encoder != (uint32_t)e) rows[n++] = r;
        for (; s < b->shares && b->share[s].encoder == (uint32_t)e; s++) {
            r.node = b->share[s].node;
            r.ops = b->share[s].ops;
            r.pipe = b->share[s].pipe;
            rows[n++] = r;
        }
    }
    rows[n++] = (struct qo_row){ .start = began, .end = ended, .submission = b->submission, .kind = QO_BUFFER, .ops = of };
    qo_put(rows, n);
    free(rows);
    free(t);
    if (b->over) { os_unfair_lock_lock(&qo_lock); qo_lost += b->over; os_unfair_lock_unlock(&qo_lock); }
}

#ifndef QO_TEST
#if HAYT_HAVE_MTL4
static __strong id qo_heaps[QO_HEAPS];
static int qo_free[QO_PLACES], qo_free_n, qo_made;
#define QO_HEAP(b) ((id<MTL4CounterHeap>)qo_heaps[(b)->place / QO_CUTS])
#define QO_AT(b, i) ((NSUInteger)((b)->place % QO_CUTS * 2 * QO_ENCODERS + (i)))

static struct qo_buffer *qo_begin(uint32_t submission) API_AVAILABLE(macos(26.0))
{
    struct qo_buffer *b = malloc(sizeof(*b));
    if (!b) return NULL;
    b->place = -1;
    b->encoders = b->shares = b->pending = 0;
    b->open = -1;
    b->submission = submission;
    b->node = b->pipe = 0;
    b->over = 0;
    os_unfair_lock_lock(&qo_lock);
    if (qo_free_n) b->place = qo_free[--qo_free_n];
    else if (qo_made < QO_PLACES) b->place = qo_made++;
    os_unfair_lock_unlock(&qo_lock);
    if (b->place >= 0 && !qo_heaps[b->place / QO_CUTS]) {
        MTL4CounterHeapDescriptor *d = [MTL4CounterHeapDescriptor new];
        d.type = MTL4CounterHeapTypeTimestamp;
        d.count = 2 * QO_ENCODERS * QO_CUTS;
        NSError *error = nil;                       // the driver writes to it unasked: nil in its place is a crash
        id<MTL4CounterHeap> heap = [device newCounterHeapWithDescriptor:d error:&error];
        [heap invalidateCounterRange:NSMakeRange(0, d.count)];
        qo_heaps[b->place / QO_CUTS] = heap;
        if (!heap) b->place = -1;                   // not given back: no second try for every submission
    }
    return b;
}

// The command buffer goes on in another one (a submission of several).
static struct qo_buffer *qo_begin_next(const struct qo_buffer *b, uint32_t submission) API_AVAILABLE(macos(26.0))
{
    struct qo_buffer *next = qo_begin(submission);
    if (next && b) { next->node = b->node; next->pipe = b->pipe; next->pending = b->pending; }
    return next;
}

static void qo_give_back(struct qo_buffer *b) API_AVAILABLE(macos(26.0))
{
    if (!b) return;
    if (b->place >= 0) {
        os_unfair_lock_lock(&qo_lock);
        qo_free[qo_free_n++] = b->place;
        os_unfair_lock_unlock(&qo_lock);
    }
    free(b);
}

// The GPU is through with it. `of`: the command buffers of its submission, 0: more follow. began, ended: in seconds.
static void qo_over(struct qo_buffer *b, uint32_t of, double began, double ended) API_AVAILABLE(macos(26.0))
{
    if (!b) return;
    static double ns_per_tick;
    if (ns_per_tick == 0) { const uint64_t f = [device queryTimestampFrequency]; ns_per_tick = f ? 1e9 / (double)f : 1; }
    NSData *d = b->place >= 0 && b->encoders ? [QO_HEAP(b) resolveCounterRange:NSMakeRange(QO_AT(b, 0), 2 * (NSUInteger)b->encoders)] : nil;
    qo_rows(b, d.length >= (NSUInteger)b->encoders * 16 ? d.bytes : NULL, ns_per_tick, of,
            (uint64_t)(began * 1e9), (uint64_t)(ended * 1e9));
    qo_give_back(b);
}

#define QO_OPEN_C(b, e) do { \
    const int _q = qo_open(b, 0); \
    if (_q >= 0) [e writeTimestampWithGranularity:MTL4TimestampGranularityRelaxed intoHeap:QO_HEAP(b) atIndex:QO_AT(b, 2 * _q)]; \
} while (0)
#define QO_CLOSE_C(b, e) do { \
    const int _q = qo_close(b); \
    if (_q >= 0) [e writeTimestampWithGranularity:MTL4TimestampGranularityRelaxed intoHeap:QO_HEAP(b) atIndex:QO_AT(b, 2 * _q + 1)]; \
} while (0)
#define QO_OPEN_R(b, e) do { \
    const int _q = qo_open(b, 1); \
    if (_q >= 0) [e writeTimestampWithGranularity:MTL4TimestampGranularityRelaxed afterStage:MTLRenderStageVertex intoHeap:QO_HEAP(b) atIndex:QO_AT(b, 2 * _q)]; \
} while (0)
#define QO_CLOSE_R(b, e) do { \
    const int _q = qo_close(b); \
    if (_q >= 0) [e writeTimestampWithGranularity:MTL4TimestampGranularityRelaxed afterStage:MTLRenderStageFragment intoHeap:QO_HEAP(b) atIndex:QO_AT(b, 2 * _q + 1)]; \
} while (0)
#endif // HAYT_HAVE_MTL4

// ~/Library/Logs/Hayt/switch-in-play.txt, or in `folder`.
static NSString *sip_path(const char *folder)
{
    NSString *in = folder ? @(folder) : [NSHomeDirectory() stringByAppendingPathComponent:@"Library/Logs/Hayt"];
    return [in stringByAppendingPathComponent:@"switch-in-play.txt"];
}

static NTSTATUS queue_overlap(void *p)
{
    struct qo_args *a = p;
    a->ok = 1;
    switch (a->op) {
        case 0:
            qo_next.marks = (const struct qo_mark *)(uintptr_t)a->at;
            qo_next.count = (uint32_t)a->count;
            qo_next.id = (uint32_t)a->id;
            break;
        case 1: {
            struct qo_row *to = (struct qo_row *)(uintptr_t)a->at;
            uint64_t n = 0;
            os_unfair_lock_lock(&qo_lock);
            while (n < a->count && qo_out < qo_in) to[n++] = qo_ring[qo_out++ % QO_ROWS];
            a->lost = qo_lost;
            qo_lost = 0;
            os_unfair_lock_unlock(&qo_lock);
            a->count = n;
            a->now = now_ns();
            break;
        }
        case 2: @autoreleasepool {
            const NSOperatingSystemVersion v = NSProcessInfo.processInfo.operatingSystemVersion;
            SAY(a->text, "%s, macOS %ld.%ld.%ld", device.name.UTF8String ?: "?", (long)v.majorVersion, (long)v.minorVersion, (long)v.patchVersion);
            a->ok = mtl4_cmd_active();
            break;
        }
        case 3: @autoreleasepool {
            if (a->at && *(const char *)(uintptr_t)a->at != '/') { a->ok = 0; break; }
            NSString *folder = a->at ? @((const char *)(uintptr_t)a->at) : [NSHomeDirectory() stringByAppendingPathComponent:@"Library/Logs/Hayt"];
            [NSFileManager.defaultManager createDirectoryAtPath:folder withIntermediateDirectories:YES attributes:nil error:nil];
            SAY(qo_path, "%s", [folder stringByAppendingPathComponent:@"queue-overlap.txt"].fileSystemRepresentation);
            struct stat s;
            const int there = stat(qo_path, &s) == 0;
            const int keep = there && (uint64_t)s.st_size <= a->count;
            const int fd = open(qo_path, O_WRONLY | O_CREAT | O_CLOEXEC | (keep ? 0 : O_TRUNC), 0644);
            a->ok = fd >= 0;
            a->count = fd >= 0 && keep ? (uint64_t)s.st_size : 0;
            if (fd >= 0) close(fd);
            break;
        }
        case 4: {
            // Opened for each write, so a run that is killed has lost nothing that was handed over.
            const int fd = qo_path[0] ? open(qo_path, O_WRONLY | O_APPEND | O_CREAT | O_CLOEXEC, 0644) : -1;
            a->ok = fd >= 0 && write(fd, (const void *)(uintptr_t)a->at, (size_t)a->count) == (ssize_t)a->count;
            if (fd >= 0) close(fd);
            break;
        }
        case 5:
            atomic_store_explicit(&sip_wanted, (uint32_t)a->id, memory_order_relaxed);
            if (a->count) atomic_store_explicit(&sip_percent, (int)a->count - 1, memory_order_relaxed);
            a->now = clock_gettime_nsec_np(CLOCK_PROCESS_CPUTIME_ID);
            break;
        case 6: @autoreleasepool {
            NSString *path = sip_path((const char *)(uintptr_t)a->id);
            [NSFileManager.defaultManager createDirectoryAtPath:path.stringByDeletingLastPathComponent withIntermediateDirectories:YES attributes:nil error:nil];
            NSData *all = [NSData dataWithBytesNoCopy:(void *)(uintptr_t)a->at length:(NSUInteger)a->count freeWhenDone:NO];
            a->ok = [all writeToFile:path options:NSDataWritingAtomic error:nil];
            break;
        }
        case 7: @autoreleasepool {
            NSData *all = [NSData dataWithContentsOfFile:sip_path((const char *)(uintptr_t)a->id)];
            a->count = all.length < a->count ? all.length : a->count;
            if (a->count) memcpy((void *)(uintptr_t)a->at, all.bytes, (size_t)a->count);
            break;
        }
        case 8: {
            const uint64_t room = a->count;
            a->count = atomic_load_explicit(&qo_pipe_n, memory_order_acquire);
            memcpy((void *)(uintptr_t)a->at, qo_pipes, (size_t)(a->count < room ? a->count : room) * 8);
            break;
        }
        default: a->ok = 0;
    }
    return 0;
}
#endif // QO_TEST
