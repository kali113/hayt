// Runs a captured scene (bridge/metal/scene-capture.h) again, without the title, Wine or a window, through the real
// bridge: through one build of it, or through two in turns to compare them. See docs/scene-replay.md. Original Mac work.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <CoreGraphics/CoreGraphics.h>
#import <ImageIO/ImageIO.h>
#include <fcntl.h>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <objc/runtime.h>
#include <stdatomic.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <time.h>
#include <unistd.h>
#include "../../../bridge/metal/scene-format.h"

typedef uint64_t u64;
typedef uint32_t (*entry)(void *);
#define DIE(...) do { fprintf(stderr, "scene-replay: " __VA_ARGS__); fputc('\n', stderr); exit(1); } while (0)
static u64 now_ns(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }
static const u64 SLOT = 0x8000;      // what the addresses of two allocations differ by at least: 16 KiB steps and a page between

// --- A table from a number to a number ---------------------------------------------------------------------------------
struct table { u64 *key, *value; size_t n, room; };
static void table_put(struct table *t, u64 key, u64 value)
{
    if (t->n * 2 >= t->room) {
        struct table big = { calloc(t->room ? t->room * 2 : 4096, 8), calloc(t->room ? t->room * 2 : 4096, 8), 0, t->room ? t->room * 2 : 4096 };
        for (size_t i = 0; i < t->room; i++) if (t->key[i]) table_put(&big, t->key[i], t->value[i]);
        free(t->key); free(t->value);
        *t = big;
    }
    size_t k = scene_mix(key, 0x9e3779b97f4a7c15ull) & (t->room - 1);
    while (t->key[k] && t->key[k] != key) k = (k + 1) & (t->room - 1);
    if (!t->key[k]) { t->key[k] = key; t->n++; }
    t->value[k] = value;
}
static u64 table_get(const struct table *t, u64 key)
{
    if (!t->room) return 0;
    size_t k = scene_mix(key, 0x9e3779b97f4a7c15ull) & (t->room - 1);
    while (t->key[k] && t->key[k] != key) k = (k + 1) & (t->room - 1);
    return t->key[k] ? t->value[k] : 0;
}

// --- The capture as it is on disk --------------------------------------------------------------------------------------
struct list { u64 *at; size_t n, room; };       // offsets of records in the log
static void push(struct list *l, u64 v)
{
    if (l->n == l->room) { l->room = l->room ? l->room * 2 : 256; l->at = realloc(l->at, l->room * 8); }
    l->at[l->n++] = v;
}
static const uint8_t *g_log, *g_programs;
static size_t g_log_n, g_programs_n;
static int g_data_fd;
static struct list g_rec[SR_END + 1], g_first, g_events;      // all of a kind; the first look's contents; what follows in order
static const struct scene_head *g_head;
static const struct scene_end *g_end;
#define REC(type, offset) ((const struct type *)(g_log + (offset)))

static const uint8_t *map_file(NSString *dir, const char *name, size_t *n)
{
    NSString *p = [dir stringByAppendingPathComponent:@(name)];
    int fd = open(p.fileSystemRepresentation, O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st)) DIE("%s cannot be read", p.UTF8String);
    *n = (size_t)st.st_size;
    const void *m = *n ? mmap(NULL, *n, PROT_READ, MAP_PRIVATE, fd, 0) : "";
    close(fd);
    return m == MAP_FAILED ? NULL : m;
}
static void load_log(NSString *dir)
{
    g_log = map_file(dir, "log.bin", &g_log_n);
    g_programs = map_file(dir, "programs.bin", &g_programs_n);
    g_data_fd = open([dir stringByAppendingPathComponent:@"data.bin"].fileSystemRepresentation, O_RDONLY);
    if (g_data_fd < 0) DIE("no data.bin");
    for (u64 at = 0; at + sizeof(struct scene_rec) <= g_log_n;) {
        const struct scene_rec *r = (const void *)(g_log + at);
        u64 body = at + sizeof *r;
        if (!r->kind || r->kind > SR_END || body + r->bytes > g_log_n) DIE("the log is damaged at %llu", at);
        push(&g_rec[r->kind], body);
        if (r->kind == SR_DATA && !g_rec[SR_SUBMIT].n) push(&g_first, body);
        else if (r->kind == SR_DATA || r->kind == SR_SUBMIT || r->kind == SR_REGION || r->kind == SR_PRESENT) push(&g_events, body);
        at = body + ((r->bytes + 7) & ~7ull);
    }
    if (!g_rec[SR_HEAD].n || !g_rec[SR_END].n) DIE("the capture is not whole");
    g_head = REC(scene_head, g_rec[SR_HEAD].at[0]);
    g_end = REC(scene_end, g_rec[SR_END].at[0]);
    if (g_head->magic != SCENE_MAGIC || g_head->version != SCENE_VERSION) DIE("not a capture this program reads");
}
static u64 rec_kind(u64 body) { return ((const struct scene_rec *)(g_log + body - sizeof(struct scene_rec)))->kind; }
static u64 rec_bytes(u64 body) { return ((const struct scene_rec *)(g_log + body - sizeof(struct scene_rec)))->bytes; }

// --- Objects at the addresses and under the ids they had ------------------------------------------------------------------
static id<MTLDevice> g_device;
static id<MTLResidencySet> g_set;
static struct scene_mover g_mover;
static struct table g_objects;          // a handle of the capture: the object here
static NSMutableArray *g_keep;
static u64 g_off;                        // objects that did not get their address or id
static void off(const char *what, u64 want, u64 got)
{
    if (g_off++ < 12) fprintf(stderr, "scene-replay: %s: 0x%llx wanted, 0x%llx got\n", what, want, got);
}

struct span { u64 from, bytes, to; };    // a run of addresses of the capture, and where it is here
static struct span *g_cpu, *g_gpu; static size_t g_cpu_n, g_gpu_n;
static int span_order(const void *a, const void *b) { u64 x = ((const struct span *)a)->from, y = ((const struct span *)b)->from; return x < y ? -1 : x > y; }
static u64 span_find(const struct span *s, size_t n, u64 a)
{
    size_t lo = 0, hi = n;
    while (lo < hi) { size_t m = (lo + hi) / 2; if (s[m].from <= a) lo = m + 1; else hi = m; }
    return lo && a < s[lo - 1].from + s[lo - 1].bytes ? s[lo - 1].to + (a - s[lo - 1].from) : 0;
}

static char *g_dummy;                    // address space for buffers that only keep a place
static id<MTLBuffer> dummy(u64 length)
{
    return [g_device newBufferWithBytesNoCopy:g_dummy length:length options:MTLResourceHazardTrackingModeUntracked deallocator:nil];
}
struct place { u64 gpu, bytes; int shared, wrapped; __unsafe_unretained id<MTLHeap> heap; __unsafe_unretained id<MTLBuffer> all; u64 handle; };
static int place_order(const void *a, const void *b) { u64 x = ((const struct place *)a)->gpu, y = ((const struct place *)b)->gpu; return x < y ? -1 : x > y; }

// The driver gives an allocation the lowest hole it fits. So from the lowest address up: what lands too low is a hole,
// which a buffer that keeps its place fills; then the next try lands higher.
static id steer(u64 want, NSMutableArray *fill, id (^make)(u64 *at))
{
    for (int tries = 0; tries < 4096; tries++) {
        u64 at = 0;
        @autoreleasepool {
            id made = make(&at);
            if (at == want) return made;
            if (!made || at > want) return nil;
            made = nil;
        }
        u64 gap = want - at, length = gap > SLOT ? gap - SLOT / 2 : SLOT / 2;
        for (;;) @autoreleasepool {
            id<MTLBuffer> f = dummy(length);
            if (f.gpuAddress == at && f.gpuAddress + length + SLOT / 2 <= want) { [fill addObject:f]; break; }
            if (length <= SLOT / 2) return nil;
            length = (length / 2 + SLOT / 2 - 1) & ~(SLOT / 2 - 1);
        }
    }
    return nil;
}

// Which memory here stands for an object's pages.
struct own { u64 object, offset, bytes, at; };
static struct own *g_own; static size_t g_own_n;
static int own_order(const void *a, const void *b)
{
    const struct own *x = a, *y = b;
    return x->object != y->object ? x->object < y->object ? -1 : 1 : x->offset != y->offset ? x->offset < y->offset ? -1 : 1 : 0;
}
// The address of a page of an object and how far it goes on from there. Metal's own memory (the first `metal`) goes first.
static u64 own_find(size_t metal, u64 object, u64 offset, u64 *rest)
{
    u64 until = ~0ull;
    for (int part = 0; part < 2; part++) {
        size_t lo = part ? metal : 0, hi = part ? g_own_n : metal, low = lo;
        while (lo < hi) { size_t q = (lo + hi) / 2; if (g_own[q].object < object || (g_own[q].object == object && g_own[q].offset <= offset)) lo = q + 1; else hi = q; }
        for (size_t k = lo; k > low && g_own[k - 1].object == object; k--)
            if (offset < g_own[k - 1].offset + g_own[k - 1].bytes) { *rest = MIN(g_own[k - 1].offset + g_own[k - 1].bytes - offset, until); return g_own[k - 1].at + (offset - g_own[k - 1].offset); }
        if (!part && lo < metal && g_own[lo].object == object) until = g_own[lo].offset - offset;      // (Metal's begins further on)
    }
    return 0;
}

static void make_memory(void)
{
    NSMutableArray *fill = [NSMutableArray new];
    size_t nb = g_rec[SR_BUFFER].n, ns = g_rec[SR_STRUCTURE].n, n = 0;
    struct place *p = calloc(nb + ns + 1, sizeof *p), *joined = calloc(nb + ns + 1, sizeof *p);
    for (size_t i = 0; i < nb; i++) {
        const struct scene_buffer *b = REC(scene_buffer, g_rec[SR_BUFFER].at[i]);
        p[n++] = b->wrapped ? (struct place){ b->gpu, b->length, 1, 1, nil, nil, b->handle }
                            : (struct place){ b->gpu & ~(SLOT - 1), b->length + (b->gpu & (SLOT - 1)), b->shared != 0, 0, nil, nil, 0 };
    }
    for (size_t i = 0; i < ns; i++) {
        const struct scene_structure *s = REC(scene_structure, g_rec[SR_STRUCTURE].at[i]);
        p[n++] = (struct place){ s->gpu & ~(SLOT - 1), s->bytes + (s->gpu & (SLOT - 1)), 0, 0, nil, nil, 0 };
    }
    qsort(p, n, sizeof *p, place_order);
    size_t m = 0;
    for (size_t i = 0; i < n; i++) {
        struct place *q = m ? &joined[m - 1] : NULL;
        if (q && !q->wrapped && !p[i].wrapped && q->shared == p[i].shared && p[i].gpu < q->gpu + q->bytes + SLOT) {
            u64 end = MAX(q->gpu + q->bytes, p[i].gpu + p[i].bytes);
            q->bytes = end - q->gpu;
        } else joined[m++] = p[i];
    }
    u64 most = 1ull << 30;
    for (size_t i = 0; i < m; i++) { joined[i].bytes = (joined[i].bytes + SCENE_PAGE - 1) & ~(u64)(SCENE_PAGE - 1); }
    if (m) most = MAX(most, joined[m - 1].gpu + joined[m - 1].bytes - joined[0].gpu + (1ull << 32));
    most = MIN(most, (u64)g_device.maxBufferLength);
    g_dummy = mmap(NULL, most, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE | MAP_NORESERVE, -1, 0);
    if (g_dummy == MAP_FAILED) DIE("no address space for %llu bytes", most);

    NSMutableArray *held = [NSMutableArray new];     // a wrap's place until its memory is there
    for (size_t i = 0; i < m; i++) {
        struct place *q = &joined[i];
        id got = steer(q->gpu, fill, ^id(u64 *at) {
            if (q->wrapped) { id<MTLBuffer> b = dummy(q->bytes); *at = b.gpuAddress; return b; }
            MTLHeapDescriptor *d = [MTLHeapDescriptor new];
            d.type = MTLHeapTypePlacement;
            d.size = q->bytes;
            d.storageMode = q->shared ? MTLStorageModeShared : MTLStorageModePrivate;
            d.hazardTrackingMode = MTLHazardTrackingModeUntracked;
            id<MTLHeap> h = [g_device newHeapWithDescriptor:d];
            id<MTLBuffer> all = [h newBufferWithLength:q->bytes options:(q->shared ? MTLResourceStorageModeShared : MTLResourceStorageModePrivate) | MTLResourceHazardTrackingModeUntracked offset:0];
            *at = all.gpuAddress;
            return h ? @[h, all ?: (id)NSNull.null] : nil;
        });
        if (!got) { off(q->wrapped ? "a wrapped buffer's address" : "a heap's address", q->gpu, 0); [held addObject:NSNull.null]; continue; }
        if (q->wrapped) { [held addObject:got]; continue; }
        [held addObject:NSNull.null];
        [g_keep addObject:got];
        q->heap = got[0]; q->all = got[1];
        [g_set addAllocation:q->heap];
    }

    // The memory behind shared buffers. What a heap of Metal's holds is there already; the rest is made here, each
    // object's pages once, and a wrap that shows several runs, or memory of Metal's, shows the same pages.
    g_cpu = calloc(m + 1, sizeof *g_cpu);
    size_t sn = g_rec[SR_SEGMENT].n;
    g_own = calloc(sn * 2 + 1, sizeof *g_own);
    struct span *wraps = calloc(nb + 1, sizeof *wraps); size_t wn = 0;
    for (size_t i = 0; i < nb; i++) { const struct scene_buffer *b = REC(scene_buffer, g_rec[SR_BUFFER].at[i]); if (b->wrapped) wraps[wn++] = (struct span){ b->gpu, b->length, i }; }
    qsort(wraps, wn, sizeof *wraps, span_order);
    for (size_t k = 0; k < m; k++) if (joined[k].all && joined[k].shared) g_cpu[g_cpu_n++] = (struct span){ joined[k].gpu, joined[k].bytes, (u64)(uintptr_t)joined[k].all.contents };
    qsort(g_cpu, g_cpu_n, sizeof *g_cpu, span_order);
    for (size_t i = 0; i < sn; i++) {
        const struct scene_segment *s = REC(scene_segment, g_rec[SR_SEGMENT].at[i]);
        u64 at = span_find(g_cpu, g_cpu_n, s->gpu);
        if (at) g_own[g_own_n++] = (struct own){ s->object, s->offset, s->length, at };
    }
    qsort(g_own, g_own_n, sizeof *g_own, own_order);
    size_t metal_n = g_own_n, left_n = 0;
    struct own *left = calloc(sn + 1, sizeof *left);
    for (size_t i = 0; i < sn; i++) {
        const struct scene_segment *s = REC(scene_segment, g_rec[SR_SEGMENT].at[i]);
        if (!span_find(g_cpu, g_cpu_n, s->gpu)) left[left_n++] = (struct own){ s->object, s->offset, s->length, 0 };
    }
    qsort(left, left_n, sizeof *left, own_order);
    for (size_t i = 0; i < left_n;) {
        struct own one = left[i++];
        for (; i < left_n && left[i].object == one.object && left[i].offset <= one.offset + one.bytes; i++) one.bytes = MAX(one.bytes, left[i].offset + left[i].bytes - one.offset);
        void *at = mmap(NULL, one.bytes, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE | MAP_NORESERVE, -1, 0);
        if (at == MAP_FAILED) DIE("no memory for %llu bytes", one.bytes);
        one.at = (u64)(uintptr_t)at;
        g_own[g_own_n++] = one;
    }
    free(left);
    // (Metal's come first in the order where both have a page.)
    struct list *parts = calloc(wn + 1, sizeof *parts);       // the segments of each wrap, in order
    for (size_t i = 0; i < sn; i++) {
        const struct scene_segment *s = REC(scene_segment, g_rec[SR_SEGMENT].at[i]);
        size_t lo = 0, hi = wn;
        while (lo < hi) { size_t q = (lo + hi) / 2; if (wraps[q].from <= s->gpu) lo = q + 1; else hi = q; }
        if (lo && s->gpu < wraps[lo - 1].from + wraps[lo - 1].bytes) push(&parts[lo - 1], g_rec[SR_SEGMENT].at[i]);
    }
    u64 again = 0, unmapped = 0;
    size_t cpu_metal = g_cpu_n;
    g_cpu = realloc(g_cpu, (g_cpu_n + wn + 1) * sizeof *g_cpu);
    for (size_t i = 0; i < wn; i++) {
        struct piece { u64 at, to, bytes; } *pieces = NULL; size_t pn = 0, proom = 0; u64 pos = 0;
        for (size_t k = 0; k < parts[i].n; k++) {
            const struct scene_segment *s = REC(scene_segment, parts[i].at[k]);
            for (u64 x = 0; x < s->length;) {
                u64 rest = 0, at = own_find(metal_n, s->object, s->offset + x, &rest);
                if (!at) DIE("a buffer's memory is not in the capture");
                u64 take = MIN(rest, s->length - x);
                if (pn && pieces[pn - 1].at + pieces[pn - 1].bytes == at) pieces[pn - 1].bytes += take;
                else {
                    if (pn == proom) { proom = proom ? proom * 2 : 8; pieces = realloc(pieces, proom * sizeof *pieces); }
                    pieces[pn++] = (struct piece){ at, pos, take };
                }
                pos += take; x += take;
            }
        }
        u64 at = pn == 1 ? pieces[0].at : 0;
        if (pn != 1) {       // (none: a wrap not looked at, whose memory the GPU never had)
            void *room = mmap(NULL, MAX(wraps[i].bytes, pos), PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE | MAP_NORESERVE, -1, 0);
            if (room == MAP_FAILED) DIE("no address space");
            at = (u64)(uintptr_t)room;
            if (!pn) unmapped++;
        }
        for (size_t k = 0; pn > 1 && k < pn; k++) {
            mach_vm_address_t to = at + pieces[k].to; vm_prot_t a, b;
            if (mach_vm_remap(mach_task_self(), &to, pieces[k].bytes, 0, VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE, mach_task_self(), pieces[k].at, FALSE, &a, &b, VM_INHERIT_COPY) != KERN_SUCCESS) off("memory shown twice", pieces[k].at, 0);
            again += pieces[k].bytes;
        }
        free(pieces); free(parts[i].at);
        g_cpu[g_cpu_n++] = (struct span){ wraps[i].from, wraps[i].bytes, at };
    }
    free(parts);
    (void)cpu_metal;
    qsort(g_cpu, g_cpu_n, sizeof *g_cpu, span_order);

    struct table by_gpu = {0};
    for (size_t i = 0; i < wn; i++) table_put(&by_gpu, wraps[i].from, g_rec[SR_BUFFER].at[wraps[i].to] + 1);
    for (size_t i = 0; i < m; i++) @autoreleasepool {
        if (!joined[i].wrapped || held[i] == NSNull.null) continue;
        const struct scene_buffer *b = REC(scene_buffer, table_get(&by_gpu, joined[i].gpu) - 1);
        held[i] = NSNull.null;
        id<MTLBuffer> w = [g_device newBufferWithBytesNoCopy:(void *)(uintptr_t)span_find(g_cpu, g_cpu_n, b->gpu) length:b->length
                                                     options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked deallocator:nil];
        if (w.gpuAddress != b->gpu) { off("a wrapped buffer's own address", b->gpu, w.gpuAddress); continue; }
        [g_keep addObject:w];
        if (b->live) [g_set addAllocation:w];
        table_put(&g_objects, b->handle, (u64)(uintptr_t)(__bridge void *)w);
    }
    free(wraps); free(by_gpu.key); free(by_gpu.value);
    for (size_t i = 0; i < nb; i++) {
        const struct scene_buffer *b = REC(scene_buffer, g_rec[SR_BUFFER].at[i]);
        for (size_t k = 0; !b->wrapped && k < m; k++) if (joined[k].heap && b->gpu >= joined[k].gpu && b->gpu < joined[k].gpu + joined[k].bytes) {
            id<MTLBuffer> w = [joined[k].heap newBufferWithLength:b->length options:(b->shared ? MTLResourceStorageModeShared : MTLResourceStorageModePrivate) | MTLResourceHazardTrackingModeUntracked offset:b->gpu - joined[k].gpu];
            if (w.gpuAddress != b->gpu) { off("a buffer's address", b->gpu, w.gpuAddress); break; }
            [g_keep addObject:w];
            table_put(&g_objects, b->handle, (u64)(uintptr_t)(__bridge void *)w);
            break;
        }
    }

    // Ray structures: at their addresses in those heaps, and under their ids (the lowest free one is given).
    u64 top = 0;
    for (size_t i = 0; i < ns; i++) top = MAX(top, REC(scene_structure, g_rec[SR_STRUCTURE].at[i])->id);
    if (ns) {
        MTLHeapDescriptor *d = [MTLHeapDescriptor new];
        d.type = MTLHeapTypePlacement; d.size = 1 << 16; d.storageMode = MTLStorageModePrivate;
        id<MTLHeap> small = [g_device newHeapWithDescriptor:d];
        NSMutableDictionary<NSNumber *, id> *ids = [NSMutableDictionary new];
        for (u64 k = 0; k < top + 16; k++) @autoreleasepool {
            id<MTLAccelerationStructure> x = [small newAccelerationStructureWithSize:1024 offset:0];
            ids[@(x.gpuResourceID._impl)] = x;
            if (x.gpuResourceID._impl >= top) break;
        }
        for (size_t i = 0; i < ns; i++) @autoreleasepool {
            const struct scene_structure *s = REC(scene_structure, g_rec[SR_STRUCTURE].at[i]);
            ids[@(s->id)] = nil;
            id<MTLAccelerationStructure> x = nil;
            for (size_t k = 0; k < m; k++) if (joined[k].heap && !joined[k].shared && s->gpu >= joined[k].gpu && s->gpu < joined[k].gpu + joined[k].bytes) {
                x = [joined[k].heap newAccelerationStructureWithSize:s->bytes offset:s->gpu - joined[k].gpu];
                break;
            }
            if (!x || x.gpuResourceID._impl != s->id || scene_address(x) != s->gpu) { off("a ray structure's id", s->id, x.gpuResourceID._impl); continue; }
            [g_keep addObject:x];
            table_put(&g_objects, s->handle, (u64)(uintptr_t)(__bridge void *)x);
            g_gpu[g_gpu_n++] = (struct span){ s->gpu, s->bytes, s->gpu };
        }
    }
    printf("memory: %zu buffers and %zu ray structures in %zu places, %lu holes filled, %.1f MiB shown through more than one run, %llu wraps without memory\n",
           nb, ns, m, (unsigned long)fill.count, again / 1048576.0, unmapped);
    free(p); free(joined);
}

static id<MTLTexture> make_texture(const struct scene_texture *t)
{
    MTLTextureDescriptor *d = [MTLTextureDescriptor new];
    if (t->parent) {
        id<MTLTexture> up = (__bridge id)(void *)(uintptr_t)table_get(&g_objects, t->parent);
        MTLTextureSwizzleChannels w = { t->swizzle & 255, t->swizzle >> 8 & 255, t->swizzle >> 16 & 255, t->swizzle >> 24 & 255 };
        NSUInteger slices = t->type == MTLTextureTypeCube || t->type == MTLTextureTypeCubeArray ? t->layers * 6 : t->layers;
        return [up newTextureViewWithPixelFormat:(MTLPixelFormat)t->format textureType:(MTLTextureType)t->type
                                          levels:NSMakeRange(t->parent_level, t->levels) slices:NSMakeRange(t->parent_slice, slices) swizzle:w];
    }
    d.textureType = (MTLTextureType)t->type; d.pixelFormat = (MTLPixelFormat)t->format;
    d.width = t->width; d.height = t->height; d.depth = t->depth; d.arrayLength = t->layers;
    d.mipmapLevelCount = t->levels; d.sampleCount = t->samples; d.usage = (MTLTextureUsage)t->usage;
    d.storageMode = (MTLStorageMode)t->storage; d.hazardTrackingMode = MTLHazardTrackingModeUntracked;
    d.allowGPUOptimizedContents = t->optimised != 0;
    if (t->buffer) {
        id<MTLBuffer> b = (__bridge id)(void *)(uintptr_t)table_get(&g_objects, t->buffer);
        return [b newTextureWithDescriptor:d offset:t->offset bytesPerRow:t->row];
    }
    if (t->heap) {
        id<MTLHeap> h = (__bridge id)(void *)(uintptr_t)table_get(&g_objects, t->heap);
        return [h newTextureWithDescriptor:d offset:t->heap_offset];
    }
    return [g_device newTextureWithDescriptor:d];
}

static void make_textures(void)
{
    for (size_t i = 0; i < g_rec[SR_HEAP].n; i++) {
        const struct scene_heap *s = REC(scene_heap, g_rec[SR_HEAP].at[i]);
        MTLHeapDescriptor *d = [MTLHeapDescriptor new];
        d.type = MTLHeapTypePlacement; d.size = s->bytes; d.storageMode = MTLStorageModePrivate; d.hazardTrackingMode = MTLHazardTrackingModeUntracked;
        id<MTLHeap> h = [g_device newHeapWithDescriptor:d];
        id<MTLBuffer> all = [h newBufferWithLength:SCENE_PAGE options:MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked offset:0];
        if (!all) { off("a placement heap", s->gpu, 0); continue; }
        [g_keep addObject:h];
        [g_set addAllocation:h];
        table_put(&g_objects, s->handle, (u64)(uintptr_t)(__bridge void *)h);
        g_gpu[g_gpu_n++] = (struct span){ s->gpu, s->bytes, all.gpuAddress };
    }
    // A texture placed in a shared heap names the heap of the buffer over it.
    for (size_t i = 0; i < g_rec[SR_BUFFER].n; i++) {
        const struct scene_buffer *b = REC(scene_buffer, g_rec[SR_BUFFER].at[i]);
        id<MTLBuffer> w = (__bridge id)(void *)(uintptr_t)table_get(&g_objects, b->handle);
        if (b->heap && w.heap && w.heapOffset == 0 && !table_get(&g_objects, b->heap)) table_put(&g_objects, b->heap, (u64)(uintptr_t)(__bridge void *)w.heap);
    }
    size_t n = g_rec[SR_TEXTURE].n;
    u64 top = 0;
    for (size_t i = 0; i < n; i++) top = MAX(top, REC(scene_texture, g_rec[SR_TEXTURE].at[i])->id);
    id<MTLBuffer> tiny = [g_device newBufferWithLength:SCENE_PAGE options:0];
    MTLTextureDescriptor *td = [MTLTextureDescriptor textureBufferDescriptorWithPixelFormat:MTLPixelFormatR32Uint width:64 resourceOptions:0 usage:MTLTextureUsageShaderRead];
    NSMutableArray *ids = [NSMutableArray arrayWithCapacity:top + 1];
    for (u64 k = 0; k <= top; k++) [ids addObject:NSNull.null];
    for (u64 k = 0; n && k <= top; k++) @autoreleasepool {
        id<MTLTexture> x = [tiny newTextureWithDescriptor:td offset:0 bytesPerRow:256];
        u64 at = x.gpuResourceID._impl;
        if (!x || at > top) break;
        ids[at] = x;
    }
    u64 bytes = 0;
    for (size_t i = 0; i < n; i++) @autoreleasepool {
        const struct scene_texture *t = REC(scene_texture, g_rec[SR_TEXTURE].at[i]);
        ids[t->id] = NSNull.null;
        id<MTLTexture> x = make_texture(t);
        if (!x || x.gpuResourceID._impl != t->id) { off(x ? "a texture's id" : "a texture", t->id, x.gpuResourceID._impl); if (x) ids[t->id] = x; continue; }
        [g_keep addObject:x];
        table_put(&g_objects, t->handle, (u64)(uintptr_t)(__bridge void *)x);
        if (t->parent || t->buffer || t->heap) continue;
        if (x.allocatedSize < t->bytes) off("a texture's size", t->bytes, x.allocatedSize);
        [g_set addAllocation:x];
        bytes += t->bytes;
        g_gpu[g_gpu_n++] = (struct span){ t->gpu, t->bytes, scene_address(x) };
    }
    printf("textures: %zu with views (%.2f GiB), %zu heaps\n", n, bytes / 1073741824.0, g_rec[SR_HEAP].n);
}

// --- Contents ----------------------------------------------------------------------------------------------------------
static scene_codec g_decode;
static void read_piece(const struct scene_data *d, void *out)
{
    static _Thread_local uint8_t *packed;
    if (!d->stored) { memset(out, 0, d->length); return; }
    if (d->stored == d->length) { if (pread(g_data_fd, out, d->length, (off_t)d->at) != (ssize_t)d->length) DIE("data.bin is short"); return; }
    if (!packed) packed = malloc(SCENE_PIECE);
    if (pread(g_data_fd, packed, d->stored, (off_t)d->at) != (ssize_t)d->stored) DIE("data.bin is short");
    if (g_decode(out, d->length, packed, d->stored, NULL, SCENE_LZ4) != d->length) DIE("data.bin is damaged");
}
static id<MTLBuffer> g_staging;
enum { STAGING = 128 << 20 };
// Puts the contents the records name where they belong: memory the processor sees by the processor, the rest by the GPU.
static void put_all(const u64 *at, size_t n)
{
    dispatch_queue_t side = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply(n, side, ^(size_t i) {
        const struct scene_data *d = REC(scene_data, at[i]);
        if (d->space != SCENE_SHARED) return;
        u64 to = span_find(g_cpu, g_cpu_n, d->address);
        if (to) read_piece(d, (void *)(uintptr_t)to);
    });
    if (!g_staging) g_staging = [g_device newBufferWithLength:STAGING options:0];
    struct scene_span *s = malloc(8192 * sizeof *s);
    const struct scene_data **of = malloc(8192 * sizeof *of);
    for (size_t i = 0; i < n;) @autoreleasepool {
        size_t k = 0; u64 used = 0;
        for (; i < n && k < 8192 && used + SCENE_PIECE <= STAGING; i++) {
            const struct scene_data *d = REC(scene_data, at[i]);
            u64 to = d->space == SCENE_PRIVATE ? span_find(g_gpu, g_gpu_n, d->address) : 0;
            if (!to) continue;
            of[k] = d;
            s[k++] = (struct scene_span){ to, used, d->length };
            used += (d->length + 255) & ~255ull;
        }
        if (!k) continue;
        uint8_t *bytes = g_staging.contents;
        dispatch_apply(k, side, ^(size_t q) { read_piece(of[q], bytes + s[q].staging); });
        if (!scene_move(&g_mover, 1, g_staging, s, k)) DIE("private memory could not be written");
    }
    free(s); free(of);
}

// Between two runs: every page that is not as the first look found it, and the private memory the frames may write.
static u64 *g_page_hash; static size_t g_pages; static u64 *g_page_at;
static u64 *g_written; static size_t g_written_n;      // private contents to put back
static struct table g_data_of_page;                    // page here -> record plus 1
static void hash_pages(u64 *out)
{
    dispatch_apply((g_pages + 15) / 16, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
        for (size_t k = i * 16; k < g_pages && k < i * 16 + 16; k++)
            out[k] = scene_hash((const void *)(uintptr_t)span_find(g_cpu, g_cpu_n, g_page_at[k]), SCENE_PAGE);
    });
}
static void remember(void)
{
    for (size_t i = 0; i < g_cpu_n; i++) g_pages += g_cpu[i].bytes / SCENE_PAGE;
    g_page_at = malloc((g_pages + 1) * 8); g_page_hash = malloc((g_pages + 1) * 8);
    size_t n = 0;
    struct table seen = {0};       // each page of memory once
    for (size_t i = 0; i < g_cpu_n; i++) for (u64 p = 0; p < g_cpu[i].bytes; p += SCENE_PAGE) {
        if (table_get(&seen, g_cpu[i].to + p)) continue;
        table_put(&seen, g_cpu[i].to + p, 1);
        g_page_at[n++] = g_cpu[i].from + p;
    }
    g_pages = n;
    free(seen.key); free(seen.value);
    hash_pages(g_page_hash);
    struct table written = {0};
    for (size_t i = 0; i < g_rec[SR_CHECK].n; i++) {
        const struct scene_check *c = REC(scene_check, g_rec[SR_CHECK].at[i]);
        if (c->space == SCENE_PRIVATE) table_put(&written, c->address, c->length);
    }
    struct span *w = malloc((written.n + 1) * sizeof *w); size_t wn = 0;
    for (size_t i = 0; i < written.room; i++) if (written.key[i]) w[wn++] = (struct span){ written.key[i], written.value[i], 1 };
    qsort(w, wn, sizeof *w, span_order);
    g_written = malloc((g_first.n + 1) * 8);
    for (size_t i = 0; i < g_first.n; i++) {
        const struct scene_data *d = REC(scene_data, g_first.at[i]);
        if (d->space == SCENE_PRIVATE) { if (span_find(w, wn, d->address)) g_written[g_written_n++] = g_first.at[i]; continue; }
        for (u64 p = 0; p < d->length; p += SCENE_PAGE) table_put(&g_data_of_page, span_find(g_cpu, g_cpu_n, d->address + p), g_first.at[i] + 1);
    }
    free(w); free(written.key); free(written.value);
}
static void restore(void)
{
    u64 *now = malloc((g_pages + 1) * 8);
    hash_pages(now);
    struct list again = {0}; struct table said = {0};
    for (size_t i = 0; i < g_pages; i++) {
        if (now[i] == g_page_hash[i]) continue;
        u64 rec = table_get(&g_data_of_page, span_find(g_cpu, g_cpu_n, g_page_at[i]));
        if (!rec) { memset((void *)(uintptr_t)span_find(g_cpu, g_cpu_n, g_page_at[i]), 0, SCENE_PAGE); continue; }
        if (table_get(&said, rec)) continue;
        table_put(&said, rec, 1);
        push(&again, rec - 1);
    }
    put_all(again.at, again.n);
    put_all(g_written, g_written_n);
    free(again.at); free(said.key); free(said.value); free(now);
}

// --- A build of the bridge ----------------------------------------------------------------------------------------------
struct side {
    const char *name; char path[1024]; entry *call;
    _Atomic u64 completion, errors, gpu_ns;
    struct table states;
    u64 **words; size_t *count; uint8_t **blobs;
    char **set; int set_n;             // switches of this side alone: NAME, value
    double *ms;                        // [loop][submission]
    u64 pictures[16]; int picture_n; int left_out;
};
static struct side g_sides[2]; static int g_side_n;
static int g_loops = 20, g_kinds;
static double *g_live;

static void side_environment(struct side *on)
{
    for (int s = 0; s < 2; s++) for (int i = 0; i < g_sides[s].set_n; i++) {
        const char *name = g_sides[s].set[i * 2];
        const char *was = NULL;
        for (size_t k = 0; k < g_rec[SR_ENV].n; k++) {
            const char *e = (const char *)g_log + g_rec[SR_ENV].at[k];
            if (!strncmp(e, name, strlen(name)) && e[strlen(name)] == '=') was = e + strlen(name) + 1;
        }
        if (was) setenv(name, was, 1); else unsetenv(name);
    }
    for (int i = 0; i < on->set_n; i++) setenv(on->set[i * 2], on->set[i * 2 + 1], 1);
}

// Every queue a build makes gets the scene's residency set: then nothing has to be made resident by the build.
static void (*g_none)(void);
static id queue_with_set(id q) { if (q && g_set) [(id<MTLCommandQueue>)q addResidencySet:g_set]; return q; }
static void watch_queues(void)
{
    (void)g_none;
    Class c = object_getClass(g_device);
#define WATCH0(name) do { SEL s = sel_registerName(name); Method m = class_getInstanceMethod(c, s); if (m) { \
        id (*old)(id, SEL) = (void *)method_getImplementation(m); \
        class_replaceMethod(c, s, imp_implementationWithBlock(^id(id me) { return queue_with_set(old(me, s)); }), method_getTypeEncoding(m)); } } while (0)
    SEL n = @selector(newCommandQueueWithMaxCommandBufferCount:), d = @selector(newCommandQueueWithDescriptor:), f = sel_registerName("newMTL4CommandQueueWithDescriptor:error:");
    Method mn = class_getInstanceMethod(c, n), md = class_getInstanceMethod(c, d), mf = class_getInstanceMethod(c, f);
    WATCH0("newCommandQueue");
    WATCH0("newMTL4CommandQueue");
    if (mn) { id (*old)(id, SEL, NSUInteger) = (void *)method_getImplementation(mn);
        class_replaceMethod(c, n, imp_implementationWithBlock(^id(id me, NSUInteger k) { return queue_with_set(old(me, n, k)); }), method_getTypeEncoding(mn)); }
    if (md) { id (*old)(id, SEL, id) = (void *)method_getImplementation(md);
        class_replaceMethod(c, d, imp_implementationWithBlock(^id(id me, id x) { return queue_with_set(old(me, d, x)); }), method_getTypeEncoding(md)); }
    if (mf) { id (*old)(id, SEL, id, NSError **) = (void *)method_getImplementation(mf);
        class_replaceMethod(c, f, imp_implementationWithBlock(^id(id me, id x, NSError **e) { return queue_with_set(old(me, f, x, e)); }), method_getTypeEncoding(mf)); }
}

static NSString *g_folder, *g_shaders[2];
static const uint8_t *program(int side, u64 at, u64 *length, NSMutableArray *keep)
{
    if (!at) { *length = 0; return NULL; }
    memcpy(length, g_programs + at - 1, 8);
    const uint8_t *p = g_programs + at + 7;
    if (g_shaders[side]) {      // another translation of the same program: <hash of the one captured>.bin
        NSData *d = [NSData dataWithContentsOfFile:[g_shaders[side] stringByAppendingFormat:@"/%016llx.bin", scene_hash(p, *length)]];
        if (d) { @synchronized (keep) { [keep addObject:d]; } *length = d.length; return d.bytes; }
    }
    return p;
}

static NSMutableDictionary<NSNumber *, id> *g_sampler_ids;
static void hold_sampler_ids(void)
{
    u64 top = 0;
    for (size_t i = 0; i < g_rec[SR_STATE].n; i++) { const struct scene_state *s = REC(scene_state, g_rec[SR_STATE].at[i]); if (s->entry == SCENE_SAMPLER) top = MAX(top, s->id); }
    g_sampler_ids = [NSMutableDictionary new];
    for (int k = 0; top && k < 4096; k++) @autoreleasepool {
        MTLSamplerDescriptor *d = [MTLSamplerDescriptor new];
        d.supportArgumentBuffers = YES;
        d.lodMaxClamp = 100.0f + (float)k;
        id<MTLSamplerState> s = [g_device newSamplerStateWithDescriptor:d];
        if (!s) break;
        if (s.gpuResourceID._impl <= top) g_sampler_ids[@(s.gpuResourceID._impl)] = s;
        if (s.gpuResourceID._impl >= top) break;
    }
}

static void side_open(struct side *s, int index)
{
    side_environment(s);
    void *lib = dlopen(s->path, RTLD_NOW | RTLD_LOCAL);
    if (!lib) DIE("%s: %s", s->path, dlerror());
    s->call = dlsym(lib, "__wine_unix_call_funcs");
    if (!s->call) DIE("%s is no build of the bridge", s->path);
    if (g_rec[SR_CONFIG].n) {
        NSMutableData *c = [NSMutableData dataWithBytes:g_log + g_rec[SR_CONFIG].at[0] length:rec_bytes(g_rec[SR_CONFIG].at[0])];
        [c increaseLengthBy:1024];
        s->call[31](c.mutableBytes);
    }
    struct { u64 abi, ok, completion, errors, gpu_ns, max_buffer, working_set, unified, max_samplers, flags, host_flags; char name[64], err[128], cache[512], room[1024]; } a;
    u64 abi = g_head->abi;
    struct stat st; stat(s->path, &st);
    NSString *cache = [g_folder.stringByDeletingLastPathComponent stringByAppendingFormat:@"/.replay-cache/%016llx", scene_hash((u64[]){ (u64)st.st_size, (u64)st.st_mtimespec.tv_sec, (u64)index }, 24)];
    [NSFileManager.defaultManager createDirectoryAtPath:cache withIntermediateDirectories:YES attributes:@{ NSFilePosixPermissions: @0700 } error:nil];
    for (int tries = 0; tries < 2; tries++) {
        memset(&a, 0, sizeof a);
        a.abi = abi; a.completion = (u64)(uintptr_t)&s->completion; a.errors = (u64)(uintptr_t)&s->errors; a.gpu_ns = (u64)(uintptr_t)&s->gpu_ns;
        a.flags = g_head->init_flags;
        strlcpy(a.cache, cache.UTF8String, sizeof a.cache);
        s->call[0](&a);
        if (a.ok || a.abi == abi) break;
        printf("%s: its ABI is %llu, the capture's %llu\n", s->name, a.abi, abi);
        abi = a.abi;
    }
    if (!a.ok) DIE("%s: %s", s->path, a.err);

    // Samplers once for both (their ids are in the heaps); depth states and pipelines by each build itself.
    size_t n = g_rec[SR_STATE].n;
    u64 *made = calloc(n + 1, 8);
    u64 t0 = now_ns();
    NSMutableArray *keep = [NSMutableArray new];
    [g_keep addObject:keep];
    __block _Atomic int failed = 0;
    for (size_t i = 0; i < n; i++) @autoreleasepool {
        const struct scene_state *d = REC(scene_state, g_rec[SR_STATE].at[i]);
        if (d->entry != SCENE_SAMPLER) continue;
        if (index) { made[i] = table_get(&g_sides[0].states, d->handle); continue; }
        u64 w[64] = {0};
        memcpy(w, d + 1, d->bytes);
        g_sampler_ids[@(d->id)] = nil;
        s->call[SCENE_SAMPLER](w);
        if (!w[14] || w[16] != d->id) off("a sampler's id", d->id, w[16]);
        made[i] = w[15];
    }
    dispatch_apply(n, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
        @autoreleasepool {
            const struct scene_state *d = REC(scene_state, g_rec[SR_STATE].at[i]);
            u64 w[512] = {0};
            if (d->entry == SCENE_DEPTH) { memcpy(w, d + 1, d->bytes); s->call[SCENE_DEPTH](w); made[i] = w[13] ? w[14] : 0; }
            else if (d->entry == SCENE_COMPUTE) {
                memcpy(w, d + 1, d->bytes);
                w[1] = (u64)(uintptr_t)program(index, d->program[0], &w[2], keep);
                s->call[SCENE_COMPUTE](w);
                made[i] = w[3] == 1 ? w[4] : 0;
                if (!made[i]) fprintf(stderr, "scene-replay: %s: a compute pipeline failed: %.200s\n", s->name, (const char *)(w + 10));
            } else if (d->entry == SCENE_GRAPHICS) {
                memcpy(w, d + 1, d->bytes);
                for (int k = 0; k < 3; k++) w[1 + 2 * k] = (u64)(uintptr_t)program(index, d->program[k], &w[2 + 2 * k], keep);
                s->call[SCENE_GRAPHICS](w);
                made[i] = w[189] == 1 ? w[190] : 0;
                if (!made[i]) fprintf(stderr, "scene-replay: %s: a render pipeline failed: %.200s\n", s->name, (const char *)(w + 196));
            }
            if (!made[i]) atomic_fetch_add(&failed, 1);
        }
    });
    for (size_t i = 0; i < n; i++) if (made[i]) table_put(&s->states, REC(scene_state, g_rec[SR_STATE].at[i])->handle, made[i]);
    u64 flush[16] = {0};
    s->call[24](flush);         // (the next replay finds them compiled)
    free(made);
    if (failed) DIE("%s: %d states or pipelines could not be made", s->name, failed);
    printf("%s: %s: %zu states and pipelines in %.1f s\n", s->name, s->path, n, (now_ns() - t0) / 1e9);

    // The streams with this side's handles.
    size_t ns = g_rec[SR_SUBMIT].n;
    s->words = calloc(ns, sizeof *s->words); s->count = calloc(ns, sizeof *s->count);
    for (size_t i = 0; i < ns; i++) {
        const struct scene_submit *b = REC(scene_submit, g_rec[SR_SUBMIT].at[i]);
        const u64 *w = (const u64 *)(b + 1), *blob = w + b->words;
        const uint8_t *bytes = (const uint8_t *)(blob + b->blobs * 3);
        u64 *out = malloc(b->words * 8 + 8), *from = malloc(b->words * 8 + 8); size_t k = 0;
        for (u64 at = 0; at < b->words;) {
            u64 kind = w[at] & 0xffff, len = (w[at] >> 16) & 0xffff;
            if (kind == 55 && abi < 45) { at += MAX(len, 1ull); s->left_out++; continue; }      // K_DEPTH_BOUNDS: a build from before it
            out[k] = w[at]; from[k++] = at;
            for (u64 q = at + 1; q < at + len && q < b->words; q++) {
                u64 v = w[q] > 0xffff ? table_get(&g_objects, w[q]) : 0;
                if (!v && w[q] > 0xffff) v = table_get(&s->states, w[q]);
                if (!v && w[q] && (scene_handle_operands(kind) >> (q - at - 1) & 1) && q - at - 1 < 64)
                    DIE("submission %zu: a command of kind %llu names an object that is not in the capture (operand %llu)", i, kind, q - at - 1);
                out[k] = v ? v : w[q]; from[k++] = q;
            }
            at += MAX(len, 1ull);
        }
        for (u64 q = 0, x = 0; q < b->blobs; q++) {
            while (x < k && from[x] < blob[q * 3]) x++;
            if (x < k && from[x] == blob[q * 3]) out[x] = (u64)(uintptr_t)(bytes + blob[q * 3 + 1]);
        }
        free(from);
        s->words[i] = out; s->count[i] = k;
    }
    if (s->left_out) printf("%s: %d depth-bounds commands left out (this build has none): its picture and times are of less work\n", s->name, s->left_out);
}

// --- Running ------------------------------------------------------------------------------------------------------------
static void write_png(NSData *d, id<MTLTexture> t, NSString *path)
{
    size_t w = t.width, h = t.height; const uint8_t *p = d.bytes;
    NSMutableData *out = [NSMutableData dataWithLength:w * h * 4]; uint8_t *o = out.mutableBytes;
    for (size_t i = 0; i < w * h; i++, o += 4) {
        uint32_t v = 0; o[3] = 255;
        switch (t.pixelFormat) {
        case MTLPixelFormatRGBA16Float: { const __fp16 *f = (const __fp16 *)p + i * 4; for (int k = 0; k < 3; k++) { float x = f[k]; o[k] = (uint8_t)(255 * powf(x > 0 ? x < 1 ? x : 1 : 0, 1 / 2.2f)); } break; }
        case MTLPixelFormatRGB10A2Unorm: memcpy(&v, p + i * 4, 4); o[0] = v >> 2; o[1] = v >> 12; o[2] = v >> 22; break;
        case MTLPixelFormatBGR10A2Unorm: memcpy(&v, p + i * 4, 4); o[2] = v >> 2; o[1] = v >> 12; o[0] = v >> 22; break;
        case MTLPixelFormatBGRA8Unorm: case MTLPixelFormatBGRA8Unorm_sRGB: o[0] = p[i * 4 + 2]; o[1] = p[i * 4 + 1]; o[2] = p[i * 4]; break;
        default: memcpy(o, p + i * 4, 3);
        }
    }
    CGColorSpaceRef c = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    CGDataProviderRef from = CGDataProviderCreateWithCFData((CFDataRef)out);
    CGImageRef im = CGImageCreate(w, h, 8, 32, w * 4, c, (CGBitmapInfo)kCGImageAlphaNoneSkipLast, from, NULL, false, kCGRenderingIntentDefault);
    CGImageDestinationRef to = CGImageDestinationCreateWithURL((CFURLRef)[NSURL fileURLWithPath:path], CFSTR("public.png"), 1, NULL);
    if (to) { CGImageDestinationAddImage(to, im, NULL); CGImageDestinationFinalize(to); CFRelease(to); }
    CGImageRelease(im); CGDataProviderRelease(from); CGColorSpaceRelease(c);
}

// What an address of the capture belongs to.
static void say_where(struct side *s, const struct scene_check *c)
{
    for (size_t i = 0; c->space == SCENE_SHARED && i < g_rec[SR_BUFFER].n; i++) {
        const struct scene_buffer *b = REC(scene_buffer, g_rec[SR_BUFFER].at[i]);
        if (c->address + c->length > b->gpu && c->address < b->gpu + b->length) {
            printf("  %s: differs: a page at 0x%llx of a %s buffer of 0x%llx bytes\n", s->name, c->address > b->gpu ? c->address - b->gpu : 0, b->wrapped ? "wrapped" : "Metal", b->length);
            return;
        }
    }
    for (size_t i = 0; c->space == SCENE_PRIVATE && i < g_rec[SR_TEXTURE].n; i++) {
        const struct scene_texture *t = REC(scene_texture, g_rec[SR_TEXTURE].at[i]);
        if (!t->parent && c->address >= t->gpu && c->address < t->gpu + t->bytes) {
            printf("  %s: differs: bytes at 0x%llx of a texture, format %llu, %llux%llu, usage %llu, samples %llu\n", s->name, c->address - t->gpu, t->format, t->width, t->height, t->usage, t->samples);
            return;
        }
    }
    for (size_t i = 0; c->space == SCENE_PRIVATE && i < g_rec[SR_STRUCTURE].n; i++) {
        const struct scene_structure *t = REC(scene_structure, g_rec[SR_STRUCTURE].at[i]);
        if (c->address >= t->gpu && c->address < t->gpu + t->bytes) { printf("  %s: differs: a ray structure of 0x%llx bytes\n", s->name, t->bytes); return; }
    }
    printf("  %s: differs: 0x%llx, of a heap\n", s->name, c->address);
}

// A page wholly in buffers of the capture; in others Metal keeps small buffers of the library's own beside ours.
static int page_is_ours(u64 page)
{
    u64 at = page;
    for (int again = 1; again && at < page + SCENE_PAGE;) {
        again = 0;
        for (size_t i = 0; i < g_rec[SR_BUFFER].n; i++) {
            const struct scene_buffer *b = REC(scene_buffer, g_rec[SR_BUFFER].at[i]);
            if (b->gpu <= at && b->gpu + b->length > at) { at = b->gpu + b->length; again = 1; }
        }
    }
    return at >= page + SCENE_PAGE;
}
static void check_memory(struct side *s)
{
    size_t n = g_rec[SR_CHECK].n, count[3] = {0}, bad[3] = {0};
    id<MTLBuffer> room = nil;
    for (size_t i = 0; i < n; i++) @autoreleasepool {
        const struct scene_check *c = REC(scene_check, g_rec[SR_CHECK].at[i]);
        int kind = c->space == SCENE_SHARED ? 0 : 1, differs;
        if (!kind) {
            u64 at = span_find(g_cpu, g_cpu_n, c->address);
            differs = !at || scene_page_hash((const void *)(uintptr_t)at) != c->hash;
            if (differs && !page_is_ours(c->address)) continue;
        } else {
            for (size_t k = 0; k < g_rec[SR_STRUCTURE].n && kind == 1; k++) {
                const struct scene_structure *t = REC(scene_structure, g_rec[SR_STRUCTURE].at[k]);
                if (c->address >= t->gpu && c->address < t->gpu + t->bytes) kind = 2;
            }
            if (room.length < c->length + 8) room = [g_device newBufferWithLength:c->length + 8 options:0];
            struct scene_span m = { span_find(g_gpu, g_gpu_n, c->address), 0, c->length };
            differs = !m.gpu || !scene_move(&g_mover, 0, room, &m, 1) || scene_hash(room.contents, c->length) != c->hash;
        }
        count[kind]++;
        if (differs && bad[kind]++ < 4) say_where(s, c);
    }
    printf("%s: memory at the end against the capture's: %zu of %zu changed pages, %zu of %zu pieces of textures, %zu of %zu of ray structures differ\n",
           s->name, bad[0], count[0], bad[1], count[1], bad[2], count[2]);
}

// What a run's memory already holds is not put there again: a page both the title's GPU and this one wrote is in the capture
// too. Found out once, by the first build's first run.
static uint8_t *g_needless; static int g_settled; static size_t g_needed;
static void put_changes(size_t from, size_t to)
{
    if (!g_settled) dispatch_apply(to - from, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
        static _Thread_local uint8_t *bytes;
        const struct scene_data *d = REC(scene_data, g_events.at[from + i]);
        u64 at = d->space == SCENE_SHARED ? span_find(g_cpu, g_cpu_n, d->address) : 0;
        if (!at) return;
        if (!bytes) bytes = malloc(SCENE_PIECE);
        read_piece(d, bytes);
        g_needless[from + i] = !memcmp(bytes, (const void *)(uintptr_t)at, d->length);
    });
    struct list l = {0};
    for (size_t i = from; i < to; i++) if (!g_needless[i]) push(&l, g_events.at[i]);
    if (!g_settled) g_needed += l.n;
    if (l.n) put_all(l.at, l.n);
    free(l.at);
}

// The frames once. `look`: also the pictures' hashes (and a PNG of the last), and what memory holds at the end.
static void run(struct side *s, double *ms, int look, NSString *png)
{
    side_environment(s);
    size_t sub = 0;
    s->picture_n = look ? 0 : s->picture_n;
    for (size_t i = 0; i < g_events.n;) @autoreleasepool {
        u64 at = g_events.at[i], kind = rec_kind(at);
        if (kind == SR_DATA) {
            size_t k = i;
            while (k < g_events.n && rec_kind(g_events.at[k]) == SR_DATA) k++;
            put_changes(i, k);
            i = k;
            continue;
        }
        i++;
        if (kind == SR_REGION) {
            u64 w[14];
            memcpy(w, g_log + at, sizeof w);
            w[0] = table_get(&g_objects, w[0]);
            w[10] = (u64)(uintptr_t)(g_log + at + sizeof w);
            if (w[0]) s->call[11](w);
        } else if (kind == SR_SUBMIT) {
            struct { u64 stream, words, ok, serial, bad, waited, room[8]; } a = { (u64)(uintptr_t)s->words[sub], s->count[sub], 0, 0, 0, 0, {0} };
            u64 before = atomic_load(&s->gpu_ns), errors = atomic_load(&s->errors);
            s->call[7](&a);
            if (!a.ok) DIE("%s: submission %zu was refused at word %llu", s->name, sub, a.bad);
            struct { u64 serial, timeout, done, room[4]; } w = { a.serial, 30000, 0, {0} };
            s->call[8](&w);
            if (w.done < a.serial) DIE("%s: submission %zu did not end", s->name, sub);
            u64 spent = scene_gpu_time(&s->gpu_ns, before);
            if (atomic_load(&s->errors) != errors) fprintf(stderr, "scene-replay: %s: the GPU reported an error in submission %zu\n", s->name, sub);
            if (ms) ms[sub] = spent / 1e6;
            sub++;
        } else if (kind == SR_PRESENT && look) {
            const struct scene_present *p = REC(scene_present, at);
            id<MTLTexture> t = (__bridge id)(void *)(uintptr_t)table_get(&g_objects, p->texture);
            NSData *d = scene_picture(&g_mover, t);
            u64 h = d ? scene_hash(d.bytes, d.length) : 0;
            if (s->picture_n < 16) s->pictures[s->picture_n++] = h;
            if (ms != g_live) printf("%s: picture %d: %016llx, %s\n", s->name, s->picture_n, h, !p->hash ? "none to compare with" : h == p->hash ? "the captured one" : "NOT the captured one");
            if (png && d) write_png(d, t, png);
        }
    }
    g_settled = 1;
    if (look) check_memory(s);
}

static int number_order(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y; }
static double middle(double *v, int n, double at) { qsort(v, (size_t)n, sizeof *v, number_order); double x = at * (n - 1); int k = (int)x; return k + 1 < n ? v[k] + (x - k) * (v[k + 1] - v[k]) : v[k]; }

static void usage(void)
{
    puts("scene-replay CAPTURE --bridge BUILD [--against BUILD] [--loops N] [--set NAME=V] [--set-against NAME=V]\n"
         "             [--shaders DIR] [--shaders-against DIR] [--png FILE] [--kinds] [--programs DIR] | CAPTURE --info");
    exit(2);
}

int main(int argc, char **argv)
{
    @autoreleasepool {
        setvbuf(stdout, NULL, _IOLBF, 0);
        NSString *png = nil, *programs = nil; int info = 0;
        if (argc < 3) usage();
        g_folder = [@(argv[1]) stringByStandardizingPath];
        if (!g_folder.absolutePath) g_folder = [NSFileManager.defaultManager.currentDirectoryPath stringByAppendingPathComponent:g_folder];
        g_sides[0].name = "A"; g_sides[1].name = "B";
        for (int i = 2; i < argc; i++) {
            const char *o = argv[i];
            if (!strcmp(o, "--info")) { info = 1; continue; }
            if (!strcmp(o, "--kinds")) { g_kinds = 1; continue; }
            if (++i >= argc) usage();
            int against = strstr(o, "against") != NULL;
            struct side *s = &g_sides[against];
            if (!strcmp(o, "--bridge") || !strcmp(o, "--against")) { if (!realpath(argv[i], s->path)) DIE("%s is not there", argv[i]); g_side_n = MAX(g_side_n, against + 1); }
            else if (!strcmp(o, "--loops")) g_loops = atoi(argv[i]);
            else if (!strncmp(o, "--set", 5)) {
                char *e = strdup(argv[i]), *v = strchr(e, '=');
                if (!v) usage();
                *v++ = 0;
                s->set = realloc(s->set, (size_t)(s->set_n + 1) * 2 * sizeof *s->set);
                s->set[s->set_n * 2] = e; s->set[s->set_n++ * 2 + 1] = v;
            }
            else if (!strncmp(o, "--shaders", 9)) g_shaders[against] = @(argv[i]);
            else if (!strcmp(o, "--png")) png = @(argv[i]);
            else if (!strcmp(o, "--programs")) programs = @(argv[i]);
            else usage();
        }
        load_log(g_folder);
        size_t ns = g_rec[SR_SUBMIT].n, frames = g_rec[SR_PRESENT].n;
        if (ns && (!frames || g_rec[SR_SUBMIT].at[ns - 1] > g_rec[SR_PRESENT].at[frames - 1])) frames++;      // (its present came after the capture)
        g_live = calloc(ns + 1, sizeof *g_live);
        u64 commands[64] = {0}, words = 0; double live = 0;
        for (size_t i = 0; i < ns; i++) {
            const struct scene_submit *b = REC(scene_submit, g_rec[SR_SUBMIT].at[i]);
            const u64 *w = (const u64 *)(b + 1);
            for (u64 k = 0; k < b->words; k += MAX((w[k] >> 16) & 0xffff, 1ull)) commands[(w[k] & 0xffff) < 64 ? w[k] & 0xffff : 63]++;
            live += g_live[i] = b->gpu_ns / 1e6; words += b->words;
        }
        printf("capture: %s, system %s, ABI %llu: %llu frames, %zu submissions, %llu words, %.2f ms of GPU time as captured\n", g_head->device, g_head->system,
               g_head->abi, g_end->frames, ns, words, live);
        printf("contents: %.2f GiB looked at, %.2f GiB on disk, the title stood still %.1f s\ncommands:", g_end->raw_bytes / 1073741824.0, g_end->file_bytes / 1073741824.0, g_end->paused_ns / 1e9);
        for (int k = 0; k < 64; k++) if (commands[k]) printf(" %d:%llu", k, commands[k]);
        puts("");
        if (programs) {
            [NSFileManager.defaultManager createDirectoryAtPath:programs withIntermediateDirectories:YES attributes:@{ NSFilePosixPermissions: @0700 } error:nil];
            for (size_t at = 0; at + 8 <= g_programs_n;) {
                u64 len; memcpy(&len, g_programs + at, 8);
                [[NSData dataWithBytes:g_programs + at + 8 length:len] writeToFile:[programs stringByAppendingFormat:@"/%016llx.bin", scene_hash(g_programs + at + 8, len)] atomically:NO];
                at += 8 + ((len + 7) & ~7ull);
            }
        }
        if (info) return 0;
        if (!g_side_n || !g_sides[0].path[0] || g_loops < 1) usage();
        if (!strcmp(g_sides[0].path, g_sides[1].path)) {      // one build twice: a second copy, so that it is loaded twice
            NSString *copy = [NSTemporaryDirectory() stringByAppendingFormat:@"scene-replay-%d.dylib", getpid()];
            if (![NSFileManager.defaultManager copyItemAtPath:@(g_sides[1].path) toPath:copy error:nil]) DIE("no second copy of the build");
            strlcpy(g_sides[1].path, copy.UTF8String, sizeof g_sides[1].path);
        }

        for (size_t i = 0; i < g_rec[SR_ENV].n; i++) {
            char *e = strdup((const char *)g_log + g_rec[SR_ENV].at[i]), *v = strchr(e, '=');
            if (!v) continue;
            *v++ = 0;
            if (!strncmp(e, "HAYT_SCENE_CAPTURE", 18) || !strcmp(e, "HAYT_METAL_CACHE") || !strncmp(e, "HAYT_VISUAL_SHOT", 16)) continue;
            setenv(e, v, 1);
        }
        setenv("HAYT_SCENE_CAPTURE", "0", 1);
        if (g_kinds) setenv("HAYT_METAL_GPU_TIMES", "1", 1);

        g_device = MTLCreateSystemDefaultDevice();
        char here[64] = {0}; size_t hn = sizeof here - 1;
        sysctlbyname("kern.osversion", here, &hn, NULL, 0);
        if (strcmp(here, g_head->system) || strcmp(g_device.name.UTF8String, g_head->device)) printf("WARNING: this is %s on system %s: addresses, ids or layouts can differ from the capture's\n", g_device.name.UTF8String, here);
        g_keep = [NSMutableArray new];
        g_gpu = calloc(g_rec[SR_TEXTURE].n + g_rec[SR_STRUCTURE].n + g_rec[SR_HEAP].n + 1, sizeof *g_gpu);
        MTLResidencySetDescriptor *rd = [MTLResidencySetDescriptor new];
        rd.initialCapacity = 16384;
        NSError *e = nil;
        g_set = [g_device newResidencySetWithDescriptor:rd error:&e];
        g_decode = scene_codec_named("compression_decode_buffer");
        if (!g_set || !g_decode) DIE("no residency set or no decoder");
        u64 t0 = now_ns();
        make_memory();
        make_textures();
        hold_sampler_ids();
        qsort(g_gpu, g_gpu_n, sizeof *g_gpu, span_order);
        { size_t k = 0; for (size_t i = 0; i < g_gpu_n; i++) if (!k || g_gpu[i].from != g_gpu[k - 1].from) g_gpu[k++] = g_gpu[i]; g_gpu_n = k; }
        if (!scene_mover_make(&g_mover, g_device, 16)) DIE("no pipelines to write private memory with");
        [g_set commit];
        [g_set requestResidency];
        [g_mover.queue addResidencySet:g_set];
        put_all(g_first.at, g_first.n);
        remember();
        printf("loaded in %.1f s, %.2f GiB of GPU memory\n", (now_ns() - t0) / 1e9, g_device.currentAllocatedSize / 1073741824.0);
        watch_queues();
        for (int s = 0; s < g_side_n; s++) side_open(&g_sides[s], s);
        if (g_off) DIE("%llu objects are not at the address or under the id they had: nothing measured", g_off);

        g_needless = calloc(g_events.n + 1, 1);
        // Once without a clock: pipelines warm up, the pictures and memory are compared.
        for (int s = 0; s < g_side_n; s++) {
            if (s) restore();
            run(&g_sides[s], NULL, 1, s ? nil : png);
            g_sides[s].ms = calloc((size_t)g_loops * ns, sizeof(double));
        }
        if (g_side_n == 2) {
            int same = g_sides[0].picture_n == g_sides[1].picture_n;
            for (int i = 0; same && i < g_sides[0].picture_n; i++) same = g_sides[0].pictures[i] == g_sides[1].pictures[i];
            if (g_sides[0].picture_n) printf("pictures of A and B: %s\n", same ? "the same" : "DIFFERENT");
        }
        u64 back = 0;
        for (int l = 0; l < g_loops; l++) for (int k = 0; k < g_side_n; k++) {
            int s = g_side_n == 2 ? (l + k) & 1 : 0;       // AB, BA, AB
            u64 r0 = now_ns();
            restore();
            back += now_ns() - r0;
            scene_warm(&g_mover, g_staging, 30000000ull);
            run(&g_sides[s], g_sides[s].ms + (size_t)l * ns, 0, nil);
        }
        printf("between the submissions: %zu changes of the processor's in %zu kept\n", g_needed, g_rec[SR_DATA].n - g_first.n);
        printf("%d runs each, memory put back in %.0f ms a run\n", g_loops, back / 1e6 / (g_loops * g_side_n));

        // A frame's submissions are those before its present.
        int *frame = calloc(ns + 1, sizeof *frame); size_t sub = 0; int f = 0;
        for (size_t i = 0; i < g_events.n; i++) { u64 k = rec_kind(g_events.at[i]); if (k == SR_SUBMIT) frame[sub++] = f; else if (k == SR_PRESENT) f++; }
        double *v = calloc((size_t)g_loops, sizeof *v), *d = calloc((size_t)g_loops, sizeof *d);
        for (int q = -1; q < (int)frames; q++) {
            double was = 0;
            for (size_t i = 0; i < ns; i++) if (q < 0 || frame[i] == q) was += g_live[i];
            if (q < 0) printf("all: as captured %.2f ms", was); else printf("frame %d: as captured %.2f ms", q + 1, was);
            for (int s = 0; s < g_side_n; s++) {
                for (int l = 0; l < g_loops; l++) { v[l] = 0; for (size_t i = 0; i < ns; i++) if (q < 0 || frame[i] == q) v[l] += g_sides[s].ms[(size_t)l * ns + i]; if (!s) d[l] = -v[l]; else d[l] += v[l]; }
                double lo = middle(v, g_loops, 0.1), hi = middle(v, g_loops, 0.9);
                printf("; %s %.3f ms (%.3f to %.3f)", g_sides[s].name, middle(v, g_loops, 0.5), lo, hi);
            }
            if (g_side_n == 2) {      // the middle of the pairs' differences and how sure it is
                double m = middle(d, g_loops, 0.5), lo = middle(d, g_loops, 0.25), hi = middle(d, g_loops, 0.75);
                double sure = 1.57 * (hi - lo) / sqrt(g_loops);
                printf("; B - A %+.3f ms (+/- %.3f)%s", m, sure, fabs(m) > 2 * sure ? "" : ", no difference shown");
            }
            puts("");
        }
        if (g_side_n == 2) {
            double *by = calloc(ns, sizeof *by);
            for (size_t i = 0; i < ns; i++) { for (int l = 0; l < g_loops; l++) d[l] = g_sides[1].ms[(size_t)l * ns + i] - g_sides[0].ms[(size_t)l * ns + i]; by[i] = middle(d, g_loops, 0.5); }
            for (int k = 0; k < 5; k++) {
                size_t b = 0;
                for (size_t i = 1; i < ns; i++) if (fabs(by[i]) > fabs(by[b])) b = i;
                if (fabs(by[b]) < 0.02) break;
                printf("  submission %zu (frame %d): B - A %+.3f ms\n", b, frame[b] + 1, by[b]);
                by[b] = 0;
            }
        }
        fflush(stdout);
        if (strstr(g_sides[1].path, "scene-replay-")) unlink(g_sides[1].path);
        _exit(0);      // (the builds' own threads and exit handlers have nothing left to save)
    }
}
