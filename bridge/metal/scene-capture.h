// A few consecutive frames written down in play, to be run again without the title (docs/scene-replay.md; what is on
// disk: scene-format.h). Original Mac work. Included by bridge-resources.h ahead of the entries' table, whose functions
// it stands in front of: nothing else in the library knows of it.
//
// Always: the live handles are known, samplers, depth states and pipelines with the arguments they were made from, and
// each pipeline's programs are once in a file without a name that ends with the process.
// A capture starts at a present (F8, or by itself at a good moment). From then until its last present the submissions
// go one at a time, each waited for; before each, what the processor changed in the memory both sides see is written
// down; and handles the caller releases are let go only afterwards, so that no address or resource id is used twice.
#pragma once
#include "scene-format.h"
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/mount.h>
#include <sys/sysctl.h>
#include <dirent.h>
#include <removefile.h>

extern char **environ;

#define SC_GIB (1ull << 30)
static const u64 SC_KEPT = 48 * SC_GIB;        // all captures together
static const u64 SC_ONE = 20 * SC_GIB;         // one of them
static const u64 SC_FREE = 25 * SC_GIB;        // left free on the disk

_Static_assert(offsetof(struct pipeline_args, ok) == 3 * 8 && offsetof(struct pipeline_args, handle) == 4 * 8, "scene-replay reads these words");
_Static_assert(offsetof(struct graphics_args, ok) == 189 * 8 && offsetof(struct graphics_args, handle) == 190 * 8, "scene-replay reads these words");
_Static_assert(offsetof(struct sampler_args, ok) == 14 * 8 && offsetof(struct depth_args, ok) == 13 * 8, "scene-replay reads these words");

static int sc_on(void)
{
    static int on = -1;
    if (on < 0) on = hayt_env_unless_off("HAYT_SCENE_CAPTURE");
    return on && !prebuild_mode();
}

// --- What is alive -------------------------------------------------------------------------------------------------

enum { SC_BUFFER = 1, SC_TEXTURE, SC_STRUCTURE, SC_HEAP, SC_STATE };
struct sc_obj { struct sc_obj *next; u64 handle, id; uint32_t kind, entry; int live, used; uint32_t bytes; u64 program[3]; u64 args[]; };
#define SC_BUCKETS 65536u
static struct sc_obj *sc_table[SC_BUCKETS];
static os_unfair_lock sc_table_lock = OS_UNFAIR_LOCK_INIT;
static u64 sc_made;                            // moves when something is made or becomes resident
enum { SC_IDLE, SC_ARMED, SC_RUN };
static _Atomic int sc_state;
static _Atomic int sc_inside;                  // submissions that went the plain way and are not back
static pthread_mutex_t sc_gate = PTHREAD_MUTEX_INITIALIZER;
static u64 *sc_later; static size_t sc_later_n, sc_later_room;   // releases held until the capture is over

static inline unsigned sc_slot(u64 handle) { return (unsigned)((handle >> 4) * 0x9e3779b97f4a7c15ull >> 48); }
static struct sc_obj *sc_find_locked(u64 handle)
{
    for (struct sc_obj *o = sc_table[sc_slot(handle)]; o; o = o->next) if (o->handle == handle) return o;
    return NULL;
}
static void sc_note(u64 handle, uint32_t kind, uint32_t entry, int live, u64 id, const void *args, uint32_t bytes, const u64 *program)
{
    struct sc_obj *o = calloc(1, sizeof *o + bytes);
    if (!o) return;
    o->handle = handle; o->kind = kind; o->entry = entry; o->live = live; o->id = id; o->bytes = bytes;
    if (bytes) memcpy(o->args, args, bytes);
    if (program) memcpy(o->program, program, sizeof o->program);
    os_unfair_lock_lock(&sc_table_lock);
    o->next = sc_table[sc_slot(handle)];
    sc_table[sc_slot(handle)] = o;
    sc_made++;
    os_unfair_lock_unlock(&sc_table_lock);
}
// 1: the release waits for the end of the capture.
static int sc_forget(u64 handle)
{
    struct sc_obj *gone = NULL;
    os_unfair_lock_lock(&sc_table_lock);
    if (atomic_load(&sc_state) == SC_RUN) {
        if (sc_later_n == sc_later_room) {
            size_t room = sc_later_room ? sc_later_room * 2 : 4096;
            u64 *more = realloc(sc_later, room * 8);
            if (more) { sc_later = more; sc_later_room = room; }
        }
        int held = sc_later_n < sc_later_room;
        if (held) sc_later[sc_later_n++] = handle;
        os_unfair_lock_unlock(&sc_table_lock);
        return held;
    }
    for (struct sc_obj **at = &sc_table[sc_slot(handle)]; *at; at = &(*at)->next)
        if ((*at)->handle == handle) { gone = *at; *at = gone->next; break; }
    os_unfair_lock_unlock(&sc_table_lock);
    free(gone);
    return 0;
}

// --- Programs: each once, in a file without a name ------------------------------------------------------------------

static int sc_programs_fd = -1;
static u64 sc_programs_end, *sc_program_keys, *sc_program_at;
static size_t sc_program_n, sc_program_room;
static pthread_mutex_t sc_program_lock = PTHREAD_MUTEX_INITIALIZER;

static const char *sc_root(void)
{
    static char path[1024];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        const char *d = getenv("HAYT_SCENE_CAPTURE_DIR");
        if (d && d[0] == '/') snprintf(path, sizeof path, "%s", d);
        else snprintf(path, sizeof path, "%s/Library/Application Support/Hayt-captures", NSHomeDirectory().UTF8String);
    });
    return path;
}
// Offset in the file plus 1, or 0.
static u64 sc_program(u64 address, u64 length)
{
    if (!address || !length) return 0;
    const u64 key = scene_hash((const void *)(uintptr_t)address, length) | 1;
    u64 at = 0;
    pthread_mutex_lock(&sc_program_lock);
    if (sc_programs_fd == -1) {
        char name[1100];
        mkdir(sc_root(), 0700);
        snprintf(name, sizeof name, "%s/.programs-XXXXXX", sc_root());
        sc_programs_fd = mkstemp(name);
        if (sc_programs_fd < 0) sc_programs_fd = -2;
        else { unlink(name); fcntl(sc_programs_fd, F_SETFD, FD_CLOEXEC); }
    }
    if (sc_programs_fd < 0) goto done;
    if (sc_program_n * 2 >= sc_program_room) {
        size_t room = sc_program_room ? sc_program_room * 2 : 8192;
        u64 *keys = calloc(room, 8), *ats = calloc(room, 8);
        if (!keys || !ats) { free(keys); free(ats); goto done; }
        for (size_t i = 0; i < sc_program_room; i++) if (sc_program_keys[i]) {
            size_t k = sc_program_keys[i] & (room - 1);
            while (keys[k]) k = (k + 1) & (room - 1);
            keys[k] = sc_program_keys[i]; ats[k] = sc_program_at[i];
        }
        free(sc_program_keys); free(sc_program_at);
        sc_program_keys = keys; sc_program_at = ats; sc_program_room = room;
    }
    size_t k = (key >> 1) & (sc_program_room - 1);
    while (sc_program_keys[k] && sc_program_keys[k] != key) k = (k + 1) & (sc_program_room - 1);
    if (!sc_program_keys[k]) {
        u64 head = length;
        if (pwrite(sc_programs_fd, &head, 8, (off_t)sc_programs_end) != 8
            || pwrite(sc_programs_fd, (const void *)(uintptr_t)address, length, (off_t)sc_programs_end + 8) != (ssize_t)length) goto done;
        sc_program_keys[k] = key; sc_program_at[k] = sc_programs_end + 1;
        sc_programs_end += 8 + ((length + 7) & ~7ull);
        sc_program_n++;
    }
    at = sc_program_at[k];
done:
    pthread_mutex_unlock(&sc_program_lock);
    return at;
}

// --- The capture ----------------------------------------------------------------------------------------------------

// Memory the processor sees, in runs of pages that never overlap; `hash` a page, 0 for one that shows memory of a run
// before it (an alias).
struct sc_zone { u64 start, pages; u64 *hash; uint8_t *changed; };
static struct sc_zone *sc_zones; static size_t sc_zone_n, sc_zone_room;
static u64 *sc_phys; static size_t sc_phys_room, sc_phys_n;      // the physical pages seen
static u64 sc_zones_of;                                          // the value of `sc_made` the runs were made for
static NSMutableData *sc_log;
static os_unfair_lock sc_log_lock = OS_UNFAIR_LOCK_INIT;
static int sc_fd = -1;
static _Atomic u64 sc_file_at, sc_raw, sc_bad, sc_unread;
static char sc_path[1200];
static int sc_frames_left, sc_by_hand;
static u64 sc_submits, sc_frames, sc_t0, sc_scan_ns, sc_first_ns;
static struct scene_mover sc_mover;
static id<MTLBuffer> sc_warmer;
static scene_codec sc_encode;
static _Atomic u64 sc_words;                   // words submitted since the last present
static _Atomic u64 sc_compiled;                // when a pipeline was last built for real
static _Atomic int sc_key;
static struct { int set; u64 words[64]; size_t n; } sc_config;
static u64 sc_init_flags;

static void sc_append(u64 kind, const void *a, size_t an, const void *b, size_t bn)
{
    static const u64 pad = 0;
    struct scene_rec r = { kind, an + bn };
    os_unfair_lock_lock(&sc_log_lock);
    [sc_log appendBytes:&r length:sizeof r];
    if (an) [sc_log appendBytes:a length:an];
    if (bn) [sc_log appendBytes:b length:bn];
    if ((an + bn) & 7) [sc_log appendBytes:&pad length:8 - ((an + bn) & 7)];
    os_unfair_lock_unlock(&sc_log_lock);
}
// Contents from now on. Zeros are not written for the first look (`fresh`): a replay's memory starts as zeros.
static void sc_contents(u64 space, u64 address, const void *p, size_t n, int fresh)
{
    static _Thread_local uint8_t *packed;
    struct scene_data d = { space, address, n, 0, 0 };
    atomic_fetch_add(&sc_raw, n);
    if (scene_zero(p, n)) {
        if (!fresh) sc_append(SR_DATA, &d, sizeof d, NULL, 0);
        return;
    }
    const void *from = p;
    d.stored = n;
    if (!packed) packed = malloc(SCENE_PIECE);
    if (packed && sc_encode && n > 1024) {
        size_t k = sc_encode(packed, n - n / 8, p, n, NULL, SCENE_LZ4);
        if (k) { from = packed; d.stored = k; }
    }
    d.at = atomic_fetch_add(&sc_file_at, d.stored);
    if (d.at + d.stored > SC_ONE || pwrite(sc_fd, from, d.stored, (off_t)d.at) != (ssize_t)d.stored) atomic_fetch_add(&sc_bad, 1);
    sc_append(SR_DATA, &d, sizeof d, NULL, 0);
}

static int sc_phys_new(u64 key)
{
    if (sc_phys_n * 2 >= sc_phys_room) {
        size_t room = sc_phys_room ? sc_phys_room * 2 : 1u << 20;
        u64 *more = calloc(room, 8);
        if (!more) return 1;
        for (size_t i = 0; i < sc_phys_room; i++) if (sc_phys[i]) {
            size_t k = scene_mix(sc_phys[i], 0x9e3779b97f4a7c15ull) & (room - 1);
            while (more[k]) k = (k + 1) & (room - 1);
            more[k] = sc_phys[i];
        }
        free(sc_phys);
        sc_phys = more; sc_phys_room = room;
    }
    size_t k = scene_mix(key, 0x9e3779b97f4a7c15ull) & (sc_phys_room - 1);
    while (sc_phys[k] && sc_phys[k] != key) k = (k + 1) & (sc_phys_room - 1);
    if (sc_phys[k]) return 0;
    sc_phys[k] = key; sc_phys_n++;
    return 1;
}
static void sc_add_zone(u64 start, u64 end)
{
    if (sc_zone_n == sc_zone_room) {
        sc_zone_room = sc_zone_room ? sc_zone_room * 2 : 4096;
        sc_zones = realloc(sc_zones, sc_zone_room * sizeof *sc_zones);
    }
    struct sc_zone *z = &sc_zones[sc_zone_n++];
    z->start = start; z->pages = (end - start) / SCENE_PAGE;
    z->hash = malloc(z->pages * 8); z->changed = calloc(z->pages, 1);
    for (u64 i = 0; i < z->pages; i++) z->hash[i] = 1;      // never a page's hash: not looked at yet
    // Which physical memory it is: two addresses of one page are one page in a replay too.
    mach_vm_address_t at = start;
    while (at < end) {
        mach_vm_address_t region = at; mach_vm_size_t size = 0; natural_t depth = 64;
        vm_region_submap_info_data_64_t info; mach_msg_type_number_t count = VM_REGION_SUBMAP_INFO_COUNT_64;
        if (mach_vm_region_recurse(mach_task_self(), &region, &size, &depth, (vm_region_recurse_info_t)&info, &count) != KERN_SUCCESS) break;
        if (region >= end) break;
        u64 from = region > at ? region : at, to = region + size < end ? region + size : end;
        if (info.object_id_full) {
            struct scene_segment s = { from, to - from, info.object_id_full, info.offset + (from - region) };
            sc_append(SR_SEGMENT, &s, sizeof s, NULL, 0);
            for (u64 p = from; p < to; p += SCENE_PAGE)
                if (!sc_phys_new(scene_mix(s.object, 0xa0761d6478bd642full) ^ ((s.offset + (p - from)) / SCENE_PAGE + 1)))
                    z->hash[(p - start) / SCENE_PAGE] = 0;
        }
        at = to;
    }
}
static int sc_by_start(const void *a, const void *b) { u64 x = *(const u64 *)a, y = *(const u64 *)b; return x < y ? -1 : x > y; }

// The live buffers' memory that no run holds yet.
static void sc_update_zones(void)
{
    struct { u64 start, end; } *r; size_t n = 0, room = 0;
    os_unfair_lock_lock(&sc_table_lock);
    if (sc_zones_of == sc_made) { os_unfair_lock_unlock(&sc_table_lock); return; }
    sc_zones_of = sc_made;
    for (unsigned b = 0; b < SC_BUCKETS; b++) for (struct sc_obj *o = sc_table[b]; o; o = o->next) room += o->kind == SC_BUFFER && o->live;
    room += sc_zone_n;
    r = malloc((room + 1) * sizeof *r);
    for (unsigned b = 0; b < SC_BUCKETS; b++) for (struct sc_obj *o = sc_table[b]; o; o = o->next) {
        if (o->kind != SC_BUFFER || !o->live) continue;
        id<MTLBuffer> buf = OBJ(o->handle);
        u64 at = (u64)(uintptr_t)buf.contents;
        if (!at || !buf.length) continue;
        r[n].start = at & ~(u64)(SCENE_PAGE - 1);
        r[n++].end = (at + buf.length + SCENE_PAGE - 1) & ~(u64)(SCENE_PAGE - 1);
    }
    os_unfair_lock_unlock(&sc_table_lock);
    qsort(r, n, sizeof *r, sc_by_start);
    struct sc_zone *old = malloc((sc_zone_n + 1) * sizeof *old);
    size_t old_n = sc_zone_n, z = 0;
    memcpy(old, sc_zones, old_n * sizeof *old);
    qsort(old, old_n, sizeof *old, sc_by_start);
    for (size_t i = 0; i < n;) {
        u64 start = r[i].start, end = r[i].end;
        for (i++; i < n && r[i].start <= end; i++) if (r[i].end > end) end = r[i].end;
        while (z < old_n && old[z].start + old[z].pages * SCENE_PAGE <= start) z++;
        for (size_t k = z; start < end; k++) {
            u64 stop = k < old_n && old[k].start < end ? old[k].start : end;
            if (start < stop) sc_add_zone(start, stop);
            if (stop == end) break;
            u64 past = old[k].start + old[k].pages * SCENE_PAGE;
            start = past > start ? past : start;
        }
    }
    free(r); free(old);
}

// Looks at every page and writes down what is not as it was. `last`: says instead what each page that ever changed holds.
static void sc_scan(int last)
{
    const u64 t0 = now_ns();
    sc_update_zones();
    const u64 per = SCENE_PIECE / SCENE_PAGE;
    size_t n = 0;
    for (size_t i = 0; i < sc_zone_n; i++) n += (sc_zones[i].pages + per - 1) / per;
    struct piece { uint32_t zone; u64 page; } *todo = malloc((n + 1) * sizeof *todo);
    n = 0;
    for (size_t i = 0; i < sc_zone_n; i++) for (u64 p = 0; p < sc_zones[i].pages; p += per) { todo[n].zone = (uint32_t)i; todo[n++].page = p; }
    dispatch_apply(n, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
        static _Thread_local uint8_t *bytes;
        if (!bytes && posix_memalign((void **)&bytes, SCENE_PAGE, SCENE_PIECE)) { atomic_fetch_add(&sc_bad, 1); return; }
        struct sc_zone *z = &sc_zones[todo[i].zone];
        u64 first = todo[i].page, count = z->pages - first < per ? z->pages - first : per;
        u64 address = z->start + first * SCENE_PAGE;
        mach_vm_size_t got = 0;
        // (Read through the kernel: the title may unmap a page of a buffer it has released.)
        int whole = mach_vm_read_overwrite(mach_task_self(), address, count * SCENE_PAGE, (mach_vm_address_t)(uintptr_t)bytes, &got) == KERN_SUCCESS;
        u64 run = 0, from = 0; int fresh = 1;
        for (u64 k = 0; k <= count; k++) {
            int write = 0;
            if (k < count && z->hash[first + k]) {
                int ok = whole || mach_vm_read_overwrite(mach_task_self(), address + k * SCENE_PAGE, SCENE_PAGE,
                                                         (mach_vm_address_t)(uintptr_t)(bytes + k * SCENE_PAGE), &got) == KERN_SUCCESS;
                if (ok) {
                    u64 h = scene_hash(bytes + k * SCENE_PAGE, SCENE_PAGE) | 2, was = z->hash[first + k];
                    if (last) {
                        if (h != was || z->changed[first + k]) {
                            struct scene_check c = { SCENE_CPU, address + k * SCENE_PAGE, SCENE_PAGE, h };
                            sc_append(SR_CHECK, &c, sizeof c, NULL, 0);
                        }
                    } else if (h != was) {
                        write = 1;
                        if (was != 1) { fresh = 0; z->changed[first + k] = 1; }
                        z->hash[first + k] = h;
                    }
                } else atomic_fetch_add(&sc_unread, 1);
            }
            if (write) { if (!run) from = k; run++; }
            else if (run) { sc_contents(SCENE_CPU, address + from * SCENE_PAGE, bytes + from * SCENE_PAGE, run * SCENE_PAGE, fresh); run = 0; fresh = 1; }
        }
    });
    free(todo);
    sc_scan_ns += now_ns() - t0;
}

// Memory only the GPU sees: every private texture and ray structure, through a few staging buffers.
// `last`: what those the GPU may write hold now, without writing it.
#define SC_STAGING (64ull << 20)
static void sc_scan_private(int last)
{
    struct scene_span *s = NULL; size_t n = 0, room = 0;
#define SC_SPAN(a, b) do { if (n == room) { room = room ? room * 2 : 4096; s = realloc(s, room * sizeof *s); } s[n++] = (struct scene_span){ (a), 0, (b) }; } while (0)
    os_unfair_lock_lock(&sc_table_lock);
    for (unsigned b = 0; b < SC_BUCKETS; b++) for (struct sc_obj *o = sc_table[b]; o; o = o->next) {
        if (o->kind == SC_TEXTURE) {
            id<MTLTexture> t = OBJ(o->handle);
            while (t.parentTexture) t = t.parentTexture;   // (a view may outlive its texture's handle)
            if (t.buffer) continue;
            id<MTLHeap> h = t.heap;
            if (h && h.type == MTLHeapTypePlacement) continue;   // with its heap, or its buffer
            if (last && !(t.usage & (MTLTextureUsageRenderTarget | MTLTextureUsageShaderWrite))) continue;
            u64 a = scene_address(t);
            if (!a) { atomic_fetch_add(&sc_bad, 1); continue; }
            [sc_mover.set addAllocation:h ? (id<MTLAllocation>)h : t];
            SC_SPAN(a, t.allocatedSize);
        } else if (o->kind == SC_STRUCTURE) {
            id<MTLAccelerationStructure> t = OBJ(o->handle);
            u64 a = scene_address(t);
            if (!a) { atomic_fetch_add(&sc_bad, 1); continue; }
            [sc_mover.set addAllocation:t.heap ? (id<MTLAllocation>)t.heap : t];
            SC_SPAN(a, t.size);
        } else if (o->kind == SC_HEAP) {
            id<MTLHeap> h = OBJ(o->handle);
            id<MTLBuffer> all = [h newBufferWithLength:SCENE_PAGE options:MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked offset:0];
            if (!all.gpuAddress) { atomic_fetch_add(&sc_bad, 1); continue; }
            [sc_mover.set addAllocation:h];
            o->id = all.gpuAddress;
            SC_SPAN(all.gpuAddress, h.size);
        }
    }
    os_unfair_lock_unlock(&sc_table_lock);
    [sc_mover.set commit];
    // Each once, in pieces of at most a staging buffer.
    qsort(s, n, sizeof *s, sc_by_start);
    size_t m = 0;
    for (size_t i = 0; i < n; i++) if (!i || s[i].gpu != s[i - 1].gpu) s[m++] = s[i];
    n = m;
    dispatch_semaphore_t room4 = dispatch_semaphore_create(3);
    dispatch_group_t group = dispatch_group_create();
    dispatch_queue_t side = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    NSMutableArray<id<MTLBuffer>> *spare = [NSMutableArray new];
    size_t i = 0; u64 done = 0;
    while (i < n) @autoreleasepool {
        struct scene_span *batch = malloc(4096 * sizeof *batch); size_t k = 0; u64 used = 0;
        while (i < n && k < 4096 && used < SC_STAGING) {
            u64 left = s[i].bytes - done, take = MIN(left, SC_STAGING - used);
            batch[k++] = (struct scene_span){ s[i].gpu + done, used, take };
            used += (take + 255) & ~255ull;
            done += take;
            if (done >= s[i].bytes) { i++; done = 0; }
        }
        dispatch_semaphore_wait(room4, DISPATCH_TIME_FOREVER);
        id<MTLBuffer> staging;
        @synchronized (spare) { staging = spare.lastObject; if (staging) [spare removeLastObject]; }
        if (!staging) staging = [device newBufferWithLength:SC_STAGING + 4096 * 256 options:MTLResourceStorageModeShared];
        if (!staging || !scene_move(&sc_mover, 0, staging, batch, k)) atomic_fetch_add(&sc_bad, 1);
        dispatch_group_async(group, side, ^{
            const uint8_t *bytes = staging.contents;
            dispatch_apply(k, side, ^(size_t q) {
                if (last) {
                    struct scene_check c = { SCENE_GPU, batch[q].gpu, batch[q].bytes, scene_hash(bytes + batch[q].staging, batch[q].bytes) };
                    sc_append(SR_CHECK, &c, sizeof c, NULL, 0);
                    return;
                }
                dispatch_apply((batch[q].bytes + SCENE_PIECE - 1) / SCENE_PIECE, side, ^(size_t p) {
                    u64 at = p * SCENE_PIECE;
                    sc_contents(SCENE_GPU, batch[q].gpu + at, bytes + batch[q].staging + at, MIN(batch[q].bytes - at, SCENE_PIECE), 1);
                });
            });
            free(batch);
            @synchronized (spare) { if (staging) [spare addObject:staging]; }
            dispatch_semaphore_signal(room4);
        });
    }
    dispatch_group_wait(group, DISPATCH_TIME_FOREVER);
    free(s);
#undef SC_SPAN
}

static void sc_wait_idle(void)
{
    pthread_mutex_lock(&submit_lock);
    u64 serial = last_serial;
    pthread_mutex_unlock(&submit_lock);
    struct wait_args w = { serial, 20000, 0 };
    wait_serial(&w);
}

static void sc_flush_releases(void)
{
    for (;;) {
        os_unfair_lock_lock(&sc_table_lock);
        u64 *l = sc_later; size_t n = sc_later_n;
        sc_later = NULL; sc_later_n = sc_later_room = 0;
        os_unfair_lock_unlock(&sc_table_lock);
        if (!n) { free(l); return; }
        for (size_t i = 0; i < n; i++) sc_forget(l[i]);
        struct release_batch_args b = { (u64)(uintptr_t)l, n };
        release_handle_batch_ct(&b);
        free(l);
    }
}

static void sc_drop(const char *why)
{
    fprintf(stderr, "hayt_metal: scene capture given up: %s\n", why);
    if (sc_fd >= 0) close(sc_fd);
    sc_fd = -1;
    if (sc_path[0]) removefile(sc_path, NULL, REMOVEFILE_RECURSIVE);
}
static void sc_over(void)
{
    for (size_t i = 0; i < sc_zone_n; i++) { free(sc_zones[i].hash); free(sc_zones[i].changed); }
    free(sc_zones); sc_zones = NULL; sc_zone_n = sc_zone_room = 0;
    free(sc_phys); sc_phys = NULL; sc_phys_n = sc_phys_room = 0;
    sc_zones_of = 0;
    sc_log = nil;
    [sc_mover.queue removeResidencySet:sc_mover.set];
    sc_mover.device = nil;
    sc_mover.queue = nil; sc_mover.get = sc_mover.put = nil; sc_mover.set = nil; sc_warmer = nil;
    atomic_store(&sc_state, SC_IDLE);
    sc_flush_releases();
}

// Bytes of a capture's folder; with `oldest`, of all of them and the name of the oldest whole one.
static u64 sc_size(const char *dir)
{
    u64 sum = 0;
    DIR *d = opendir(dir);
    for (struct dirent *e; d && (e = readdir(d));) {
        if (e->d_name[0] == '.') continue;
        char p[1400]; struct stat st;
        snprintf(p, sizeof p, "%s/%s", dir, e->d_name);
        if (!lstat(p, &st)) sum += S_ISDIR(st.st_mode) ? sc_size(p) : (u64)st.st_blocks * 512;
    }
    if (d) closedir(d);
    return sum;
}
static int sc_oldest(char *out, size_t cap)
{
    out[0] = 0;
    DIR *d = opendir(sc_root());
    for (struct dirent *e; d && (e = readdir(d));) {
        if (strlen(e->d_name) < 15 || e->d_name[0] != '2' || e->d_name[8] != '-') continue;   // ours: 20270102-164012
        if (!out[0] || strcmp(e->d_name, out) < 0) snprintf(out, cap, "%s", e->d_name);
    }
    if (d) closedir(d);
    return out[0] != 0;
}
// Room for one more. A capture asked for by key takes the place of the oldest; one made by itself never does.
static int sc_room(int by_hand)
{
    struct statfs fs;
    for (int i = 0; i < 64; i++) {
        if (statfs(sc_root(), &fs)) return 0;
        u64 left = (u64)fs.f_bavail * fs.f_bsize;
        if (sc_size(sc_root()) + SC_ONE <= SC_KEPT && left >= SC_FREE + SC_ONE) return 1;
        char name[256], path[1400];
        if (!by_hand || !sc_oldest(name, sizeof name)) return 0;
        snprintf(path, sizeof path, "%s/%s", sc_root(), name);
        if (removefile(path, NULL, REMOVEFILE_RECURSIVE)) return 0;
    }
    return 0;
}

// What the run was set to: the library, its settings, the system.
static void sc_describe_run(void)
{
    struct scene_head h = { SCENE_MAGIC, SCENE_VERSION, ABI, sc_init_flags, (u64)hayt_family(device), {0}, {0} };
    size_t n = sizeof h.system - 1;
    strlcpy(h.device, device.name.UTF8String, sizeof h.device);
    sysctlbyname("kern.osversion", h.system, &n, NULL, 0);
    sc_append(SR_HEAD, &h, sizeof h, NULL, 0);
    for (char **e = environ; *e; e++) if (!strncmp(*e, "HAYT_", 5)) sc_append(SR_ENV, *e, strlen(*e) + 1, NULL, 0);
    if (sc_config.n) sc_append(SR_CONFIG, sc_config.words, sc_config.n, NULL, 0);
}

static int sc_begin(void)
{
    sc_t0 = now_ns();
    sc_submits = sc_frames = sc_scan_ns = 0;
    atomic_store(&sc_file_at, 0); atomic_store(&sc_raw, 0); atomic_store(&sc_bad, 0); atomic_store(&sc_unread, 0);
    sc_path[0] = 0;
    mkdir(sc_root(), 0700);
    if (!sc_room(sc_by_hand)) { sc_drop("no room (see docs/scene-replay.md)"); return 0; }
    time_t t = time(NULL); struct tm tm; char name[32];
    localtime_r(&t, &tm);
    strftime(name, sizeof name, "%Y%m%d-%H%M%S", &tm);
    snprintf(sc_path, sizeof sc_path, "%s/%s", sc_root(), name);
    if (mkdir(sc_path, 0700)) { sc_path[0] = 0; sc_drop("its folder cannot be made"); return 0; }
    char file[1300];
    snprintf(file, sizeof file, "%s/data.bin", sc_path);
    sc_fd = open(file, O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (sc_fd < 0) { sc_drop("its file cannot be made"); return 0; }
    fcntl(sc_fd, F_NOCACHE, 1);   // (the title needs the memory more than the disk's cache does)
    sc_log = [NSMutableData dataWithCapacity:16 << 20];
    sc_describe_run();
    sc_encode = scene_codec_named("compression_encode_buffer");
    if (!scene_mover_make(&sc_mover, device, 4096)) { sc_drop("no pipelines to read private memory with"); return 0; }
    sc_warmer = [device newBufferWithLength:16 << 20 options:MTLResourceStorageModeShared];
    [sc_mover.set addAllocation:sc_warmer];
    atomic_store(&sc_state, SC_RUN);        // releases wait from here on
    while (atomic_load(&sc_inside)) usleep(20);
    sc_wait_idle();
    sc_scan(0);
    sc_scan_private(0);
    sc_first_ns = now_ns() - sc_t0;
    return 1;
}

static void sc_describe_texture(id<MTLTexture> t, u64 handle, NSMutableSet *said)
{
    NSNumber *key = @(handle);
    if ([said containsObject:key]) return;
    [said addObject:key];
    id<MTLTexture> up = t.parentTexture;
    if (up) sc_describe_texture(up, (u64)(uintptr_t)(__bridge void *)up, said);
    MTLTextureSwizzleChannels w = t.swizzle;
    struct scene_texture d = {
        .handle = handle, .id = t.gpuResourceID._impl, .gpu = scene_address(t), .bytes = t.allocatedSize,
        .type = t.textureType, .format = t.pixelFormat, .width = t.width, .height = t.height, .depth = t.depth,
        .levels = t.mipmapLevelCount, .samples = t.sampleCount, .layers = t.arrayLength, .usage = t.usage,
        .storage = t.storageMode, .optimised = t.allowGPUOptimizedContents,
        .parent = (u64)(uintptr_t)(__bridge void *)up, .parent_level = t.parentRelativeLevel, .parent_slice = t.parentRelativeSlice,
        .swizzle = (u64)w.red | (u64)w.green << 8 | (u64)w.blue << 16 | (u64)w.alpha << 24,
        .buffer = (u64)(uintptr_t)(__bridge void *)t.buffer, .offset = t.bufferOffset, .row = t.bufferBytesPerRow,
    };
    if (!up && t.heap && t.heap.type == MTLHeapTypePlacement) {
        d.heap = (u64)(uintptr_t)(__bridge void *)t.heap;
        d.heap_offset = t.heapOffset;
    }
    sc_append(SR_TEXTURE, &d, sizeof d, NULL, 0);
}
static void sc_describe_buffer(id<MTLBuffer> b, u64 handle, int live, NSMutableSet *said)
{
    if ([said containsObject:@(handle)]) return;
    [said addObject:@(handle)];
    struct scene_buffer d = { handle, b.gpuAddress, (u64)(uintptr_t)b.contents, b.length, !b.heap && [b.label isEqualToString:@"w"],
                              b.storageMode == MTLStorageModeShared, (u64)(uintptr_t)(__bridge void *)b.heap, (u64)live };
    sc_append(SR_BUFFER, &d, sizeof d, NULL, 0);
}

static int sc_write_file(const char *name, const void *p, size_t n)
{
    char file[1300];
    snprintf(file, sizeof file, "%s/%s", sc_path, name);
    int fd = open(file, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600), ok = fd >= 0;
    for (size_t at = 0; ok && at < n;) {
        ssize_t k = write(fd, (const char *)p + at, MIN(n - at, (size_t)1 << 28));
        if (k <= 0) ok = 0; else at += (size_t)k;
    }
    if (fd >= 0) close(fd);
    return ok;
}

static void sc_finish(void)
{
    sc_wait_idle();
    sc_scan(1);
    sc_scan_private(1);
    const u64 paused = now_ns() - sc_t0;
    NSMutableSet *said = [NSMutableSet new];
    NSMutableData *programs = [NSMutableData new];
    NSMutableDictionary<NSNumber *, NSNumber *> *placed_at = [NSMutableDictionary new];
    u64 counts[6] = {0};
    size_t n = 0;
    os_unfair_lock_lock(&sc_table_lock);
    for (unsigned b = 0; b < SC_BUCKETS; b++) for (struct sc_obj *o = sc_table[b]; o; o = o->next) n++;
    struct sc_obj **all = malloc((n + 1) * sizeof *all);
    n = 0;
    for (unsigned b = 0; b < SC_BUCKETS; b++) for (struct sc_obj *o = sc_table[b]; o; o = o->next) all[n++] = o;
    os_unfair_lock_unlock(&sc_table_lock);
    // (Nothing leaves the table until the state changes, so the entries stand.)
    for (size_t i = 0; i < n; i++) @autoreleasepool {
        struct sc_obj *o = all[i];
        switch (o->kind) {
        case SC_BUFFER: sc_describe_buffer(OBJ(o->handle), o->handle, o->live, said); break;
        case SC_TEXTURE: {
            id<MTLTexture> t = OBJ(o->handle);
            if (t.buffer) sc_describe_buffer(t.buffer, (u64)(uintptr_t)(__bridge void *)t.buffer, 1, said);
            sc_describe_texture(t, o->handle, said);
            break;
        }
        case SC_STRUCTURE: {
            id<MTLAccelerationStructure> t = OBJ(o->handle);
            struct scene_structure d = { o->handle, t.gpuResourceID._impl, scene_address(t), t.size };
            sc_append(SR_STRUCTURE, &d, sizeof d, NULL, 0);
            break;
        }
        case SC_HEAP: {
            struct scene_heap d = { o->handle, o->id, ((id<MTLHeap>)OBJ(o->handle)).size };
            sc_append(SR_HEAP, &d, sizeof d, NULL, 0);
            break;
        }
        case SC_STATE: {
            if (!o->used && o->entry != SCENE_SAMPLER) continue;
            struct scene_state d = { o->handle, o->entry, o->id, o->bytes, { 0, 0, 0 } };
            for (int k = 0; k < 3; k++) {
                if (!o->program[k]) continue;
                NSNumber *have = placed_at[@(o->program[k])];
                if (!have) {
                    u64 len = 0;
                    if (pread(sc_programs_fd, &len, 8, (off_t)o->program[k] - 1) != 8 || len > 1u << 28) { atomic_fetch_add(&sc_bad, 1); continue; }
                    NSMutableData *one = [NSMutableData dataWithLength:8 + ((len + 7) & ~7ull)];
                    memcpy(one.mutableBytes, &len, 8);
                    if (pread(sc_programs_fd, (char *)one.mutableBytes + 8, len, (off_t)o->program[k] + 7) != (ssize_t)len) atomic_fetch_add(&sc_bad, 1);
                    have = @(programs.length + 1);
                    placed_at[@(o->program[k])] = have;
                    [programs appendData:one];
                }
                d.program[k] = have.unsignedLongLongValue;
            }
            sc_append(SR_STATE, &d, sizeof d, o->args, o->bytes);
            o->used = 0;
            break;
        }
        }
        counts[o->kind]++;
    }
    free(all);
    struct scene_end e = { sc_frames, sc_submits, atomic_load(&sc_raw), atomic_load(&sc_file_at), paused, atomic_load(&sc_unread) };
    sc_append(SR_END, &e, sizeof e, NULL, 0);
    int ok = sc_write_file("programs.bin", programs.bytes, programs.length) && sc_write_file("log.bin", sc_log.bytes, sc_log.length);
    if (!ok || atomic_load(&sc_bad)) { sc_drop(ok ? "part of it could not be read or written" : "its files cannot be written"); return; }
    close(sc_fd); sc_fd = -1;
    char notes[1024];
    int k = snprintf(notes, sizeof notes,
        "frames %llu, submissions %llu\nstood still %.2f s (the first look %.2f s, all looks at shared memory %.2f s)\n"
        "looked at and kept %.2f GiB, on disk %.2f GiB\nbuffers %llu, textures and views %llu, ray structures %llu, heaps %llu, states %llu\npages not readable %llu\n",
        sc_frames, sc_submits, paused / 1e9, sc_first_ns / 1e9, sc_scan_ns / 1e9, e.raw_bytes / (double)SC_GIB, e.file_bytes / (double)SC_GIB,
        counts[SC_BUFFER], counts[SC_TEXTURE], counts[SC_STRUCTURE], counts[SC_HEAP], counts[SC_STATE], e.missed);
    sc_write_file("notes.txt", notes, (size_t)k);
    fprintf(stderr, "hayt_metal: scene captured: %s: %llu frames, %llu submissions, %.2f GiB, stood still %.1f s\n",
            strrchr(sc_path, '/') + 1, sc_frames, sc_submits, e.file_bytes / (double)SC_GIB, paused / 1e9);
}

// --- In front of the entries ------------------------------------------------------------------------------------------

// HAYT_SCENE_CAPTURE_AT=<first>:<count>: these submissions of a program that presents nothing (tests).
static void sc_asked(u64 *first, u64 *count)
{
    static u64 f, c;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        const char *v = getenv("HAYT_SCENE_CAPTURE_AT");
        unsigned long long x = 0, y = 0;
        if (v && sscanf(v, "%llu:%llu", &x, &y) == 2) { f = x; c = y; }
    });
    *first = f; *count = c;
}

static NTSTATUS sc_submit(void *p)
{
    struct submit_args *a = p;
    if (!sc_on()) return submit_ct(p);
    static _Atomic u64 seen;
    u64 first, count;
    sc_asked(&first, &count);
    if (count && atomic_fetch_add(&seen, 1) == first) {
        int idle = SC_IDLE;
        sc_by_hand = 1; sc_frames_left = INT_MAX;
        atomic_compare_exchange_strong(&sc_state, &idle, SC_ARMED);
    }
    atomic_fetch_add_explicit(&sc_words, a->words, memory_order_relaxed);
    atomic_fetch_add(&sc_inside, 1);
    if (atomic_load(&sc_state) == SC_IDLE) {
        NTSTATUS r = submit_ct(p);
        atomic_fetch_sub(&sc_inside, 1);
        return r;
    }
    atomic_fetch_sub(&sc_inside, 1);
    pthread_mutex_lock(&sc_gate);
    NTSTATUS r = 0;
    @autoreleasepool {
        if (atomic_load(&sc_state) == SC_ARMED && !sc_begin()) sc_over();
        if (atomic_load(&sc_state) != SC_RUN) { r = submit_ct(p); pthread_mutex_unlock(&sc_gate); return r; }
        if (sc_submits) { sc_wait_idle(); sc_scan(0); }
        const u64 *w = (const u64 *)(uintptr_t)a->stream;
        NSMutableData *blobs = [NSMutableData new], *bytes = [NSMutableData new];
        for (u64 i = 0; i < a->words;) {
            u64 kind = w[i] & 0xffff, len = (w[i] >> 16) & 0xffff;
            int at = scene_pointer_operand(kind);
            if (!len || i + len > a->words) break;      // (the encoder refuses it where it stands)
            if (at >= 0 && (u64)at + 2 < len && w[i + 1 + at] && w[i + 2 + at]) {
                u64 b[3] = { i + 1 + (u64)at, bytes.length, w[i + 2 + at] };
                [blobs appendBytes:b length:sizeof b];
                [bytes appendBytes:(const void *)(uintptr_t)w[b[0]] length:b[2]];
                [bytes increaseLengthBy:(16 - (bytes.length & 15)) & 15];
            }
            i += len;
        }
        os_unfair_lock_lock(&sc_table_lock);
        for (u64 i = 0; i < a->words; i++) {
            struct sc_obj *o = w[i] > 0xffff ? sc_find_locked(w[i]) : NULL;
            if (o) o->used = 1;
        }
        os_unfair_lock_unlock(&sc_table_lock);
        struct scene_submit s = { a->words, blobs.length / 24, bytes.length, 0 };
        NSMutableData *body = [NSMutableData dataWithBytes:w length:a->words * 8];
        [body appendData:blobs];
        [body appendData:bytes];
        size_t where = sc_log.length + sizeof(struct scene_rec) + offsetof(struct scene_submit, gpu_ns);
        sc_append(SR_SUBMIT, &s, sizeof s, body.bytes, body.length);
        scene_warm(&sc_mover, sc_warmer, sc_submits ? 10000000ull : 30000000ull);
        u64 before = gpu_word ? atomic_load(gpu_word) : 0;
        r = submit_ct(p);
        sc_wait_idle();
        for (int i = 0; gpu_word && i < 1000 && atomic_load(gpu_word) == before; i++) usleep(20);   // (set by a handler, a little later)
        s.gpu_ns = gpu_word ? atomic_load(gpu_word) - before : 0;
        os_unfair_lock_lock(&sc_log_lock);
        [sc_log replaceBytesInRange:NSMakeRange(where, 8) withBytes:&s.gpu_ns];
        os_unfair_lock_unlock(&sc_log_lock);
        sc_submits++;
        if (count && sc_submits >= count) { sc_finish(); sc_over(); }
    }
    pthread_mutex_unlock(&sc_gate);
    return r;
}

// A good moment: the world drawn for ten seconds on end (long streams and a GPU at work), no pipeline made or asked for
// in that time. The first one, then another after at least five minutes, three in a run.
static int sc_good_moment(const struct present_args *a, u64 words)
{
    static u64 since, last, gpu_was; static int taken;
    const u64 now = now_ns(), gpu = gpu_word ? atomic_load(gpu_word) : 0, spent = gpu - gpu_was;
    gpu_was = gpu;
    if (words < 30000 || spent < 4000000ull || a->pipes_left || now - atomic_load(&sc_compiled) < 10000000000ull) { since = 0; return 0; }
    if (!since) since = now;
    if (taken >= 3 || now - since < 10000000000ull || (last && now - last < 300000000000ull)) return 0;
    last = now; taken++;
    return 1;
}

static NTSTATUS sc_present(void *p)
{
    struct present_args *a = p;
    if (!sc_on()) return present_ct(p);
    const u64 words = atomic_exchange_explicit(&sc_words, 0, memory_order_relaxed);
    if (atomic_load(&sc_state) == SC_IDLE) {
        const int key = atomic_exchange(&sc_key, 0);
        if (key || sc_good_moment(a, words)) {
            sc_by_hand = key;
            sc_frames_left = 3;
            if (key || sc_room(0)) atomic_store(&sc_state, SC_ARMED);
        }
        return present_ct(p);
    }
    pthread_mutex_lock(&sc_gate);
    if (atomic_load(&sc_state) == SC_RUN && sc_submits) @autoreleasepool {
        sc_wait_idle();
        struct scene_present d = { a->texture, 0, 0, 0, a->frame };
        id<MTLTexture> t = a->texture ? OBJ(a->texture) : nil;
        NSData *picture = scene_picture(&sc_mover, t);
        if (picture) { d.hash = scene_hash(picture.bytes, picture.length); d.width = t.width; d.height = t.height; }
        sc_append(SR_PRESENT, &d, sizeof d, NULL, 0);
        sc_frames++;
        if (--sc_frames_left <= 0) { sc_finish(); sc_over(); }
    }
    pthread_mutex_unlock(&sc_gate);
    return present_ct(p);
}

static NTSTATUS sc_release(void *p)
{
    struct release_args *a = p;
    if (sc_on() && a->handle && sc_forget(a->handle)) return 0;
    return release_handle_ct(p);
}
static NTSTATUS sc_release_batch(void *p)
{
    struct release_batch_args *a = p;
    if (!sc_on() || !a || !a->handles) return release_handle_batch_ct(p);
    const u64 *h = (const u64 *)(uintptr_t)a->handles;
    u64 held = 0;
    for (u64 i = 0; i < a->count; i++) {
        if (!h[i]) continue;
        if (sc_forget(h[i])) { held++; continue; }
        // (A capture that starts or ends in the middle of a batch: one at a time from here.)
        if (held) { struct release_args one = { h[i] }; release_handle_ct(&one); }
    }
    return held ? 0 : release_handle_batch_ct(p);
}

static NTSTATUS sc_wrap(void *p)
{
    struct wrap_args *a = p; const int later = a->ok == 2;
    NTSTATUS r = wrap_ct(p);
    if (sc_on() && a->ok && a->handle) sc_note(a->handle, SC_BUFFER, 4, !later, 0, NULL, 0, NULL);
    return r;
}
static NTSTATUS sc_make_buffer(void *p)
{
    struct new_buffer_args *a = p; const int later = a->ok == 2;
    NTSTATUS r = make_buffer_ct(p);
    if (sc_on() && a->ok && a->handle) sc_note(a->handle, SC_BUFFER, 16, !later, 0, NULL, 0, NULL);
    return r;
}
static NTSTATUS sc_resident(void *p)
{
    struct resident_args *a = p;
    NTSTATUS r = resident_ct(p);
    if (sc_on() && a->handle) {
        os_unfair_lock_lock(&sc_table_lock);
        struct sc_obj *o = sc_find_locked(a->handle);
        if (o && !o->live) { o->live = 1; sc_made++; }
        os_unfair_lock_unlock(&sc_table_lock);
    }
    return r;
}
#define SC_TEXTURE_ENTRY(name, type) static NTSTATUS sc_##name(void *p) { struct type *a = p; NTSTATUS r = name##_ct(p); \
    if (sc_on() && a->ok && a->handle) sc_note(a->handle, SC_TEXTURE, 9, 1, 0, NULL, 0, NULL); return r; }
SC_TEXTURE_ENTRY(make_texture, texture_args)
SC_TEXTURE_ENTRY(make_view, view_args)
SC_TEXTURE_ENTRY(make_buffer_view, buffer_view_args)
static NTSTATUS sc_placed(void *p)
{
    struct placed_args *a = p; const u64 op = a->op;
    NTSTATUS r = placed(p);
    if (sc_on() && a->ok && a->handle && op >= 1 && op <= 4)
        sc_note(a->handle, op == 1 ? SC_HEAP : op == 3 ? SC_BUFFER : SC_TEXTURE, 21, 1, 0, NULL, 0, NULL);
    return r;
}
static NTSTATUS sc_structure(void *p)
{
    struct structure_args *a = p; const u64 op = a->op;
    NTSTATUS r = structure(p);
    if (sc_on() && op == 1 && a->ok && a->handle) sc_note(a->handle, SC_STRUCTURE, 22, 1, 0, NULL, 0, NULL);
    return r;
}
static NTSTATUS sc_make_sampler(void *p)
{
    struct sampler_args *a = p;
    NTSTATUS r = make_sampler_ct(p);
    if (sc_on() && a->ok && a->handle) sc_note(a->handle, SC_STATE, SCENE_SAMPLER, 1, a->resource_id, a, offsetof(struct sampler_args, ok), NULL);
    return r;
}
static NTSTATUS sc_make_depth(void *p)
{
    struct depth_args *a = p;
    NTSTATUS r = make_depth_ct(p);
    if (sc_on() && a->ok && a->handle) sc_note(a->handle, SC_STATE, SCENE_DEPTH, 1, 0, a, offsetof(struct depth_args, ok), NULL);
    return r;
}
static NTSTATUS sc_make_pipeline(void *p)
{
    struct pipeline_args *a = p; const u64 kind = a->kind, t0 = now_ns();
    NTSTATUS r = make_pipeline_ct(p);
    if (!sc_on() || a->ok != 1 || !a->handle) return r;
    if (now_ns() - t0 > 3000000ull) atomic_store(&sc_compiled, now_ns());
    u64 words[3] = { kind & ~(ONLY_CACHED | WARM_IR_ONLY | WARM_IR_COMPUTE), 0, a->len }, programs[3] = { sc_program(a->dxil, a->len), 0, 0 };
    sc_note(a->handle, SC_STATE, SCENE_COMPUTE, 1, 0, words, sizeof words, programs);
    return r;
}
static NTSTATUS sc_make_graphics(void *p)
{
    struct graphics_args *a = p; const u64 kind = a->kind, t0 = now_ns();
    NTSTATUS r = make_graphics_ct(p);
    if (!sc_on() || a->ok != 1 || !a->handle) return r;
    if (now_ns() - t0 > 3000000ull) atomic_store(&sc_compiled, now_ns());
    u64 words[189];
    memcpy(words, a, sizeof words);
    words[0] = kind & ~ONLY_CACHED;
    words[1] = words[3] = words[5] = 0;
    u64 programs[3] = { sc_program(a->first, a->first_len), sc_program(a->geometry, a->geometry_len), sc_program(a->fragment, a->fragment_len) };
    u64 inputs = a->inputs > 16 ? 16 : a->inputs;
    sc_note(a->handle, SC_STATE, SCENE_GRAPHICS, 1, 0, words, (uint32_t)(offsetof(struct graphics_args, input) + inputs * sizeof(struct vertex_input)), programs);
    return r;
}
static NTSTATUS sc_texture_region(void *p)
{
    struct region_args *a = p;
    if (sc_on() && a->write && atomic_load(&sc_state) == SC_RUN) {
        u64 rows = a->height, bytes = a->image_bytes ? a->image_bytes * (a->depth ? a->depth : 1) : a->row_bytes * rows;
        sc_append(SR_REGION, a, sizeof *a, (const void *)(uintptr_t)a->memory, bytes);
    }
    return texture_region_ct(p);
}
static NTSTATUS sc_configure(void *p)
{
    memcpy(sc_config.words, p, sizeof(struct hayt_bridge_config));
    sc_config.n = sizeof(struct hayt_bridge_config);
    return configure_ct(p);
}
static NTSTATUS sc_init(void *p)
{
    struct init_args *a = p;
    sc_init_flags = a->flags;
    return init_ct(p);
}
static void sc_hotkey(void) { if (sc_on()) atomic_store(&sc_key, 1); }
