// The process bench.py times: it loads a built Metal bridge, starts it in prebuild mode as shader
// preparation does, and makes the pipelines of a folder of HAIR payloads from THREADS threads through the
// bridge's own entries. One JSON line on stdout. Struct declarations come from the bridge's headers
// (bench-types.h, extracted by the script).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dlfcn.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/resource.h>
#include <time.h>
typedef uint64_t u64;
#include "bench-types.h"

static uint32_t (**calls)(void *);
static NSMutableArray<NSData *> *vertex, *fragment, *compute;
static _Atomic u64 next_job, made, failed, build_us;
static u64 jobs;

static void *worker(void *unused)
{
    (void)unused;
    for (;;) {
        u64 i = atomic_fetch_add(&next_job, 1);
        if (i >= jobs) return NULL;
        @autoreleasepool {
            if (i < compute.count) {
                struct pipeline_args a = {.dxil = (u64)(uintptr_t)compute[i].bytes, .len = compute[i].length};
                calls[6](&a);
                if (a.ok == 1) {
                    atomic_fetch_add(&made, 1);
                    atomic_fetch_add(&build_us, a.build_us);
                } else if (atomic_fetch_add(&failed, 1) < 4) {
                    fprintf(stderr, "bench: compute %llu: %s\n", i, a.err);
                }
            } else {
                u64 r = i - compute.count;
                struct graphics_args a = {.kind = 1, .first = (u64)(uintptr_t)vertex[r].bytes, .first_len = vertex[r].length,
                    .fragment = (u64)(uintptr_t)fragment[r].bytes, .fragment_len = fragment[r].length,
                    .colors = {MTLPixelFormatRGBA16Float}, .blend = {(u64)MTLColorWriteMaskAll << 27},
                    .samples = 1, .topology = MTLPrimitiveTopologyClassTriangle};
                calls[12](&a);
                if (a.ok == 1) {
                    atomic_fetch_add(&made, 1);
                    atomic_fetch_add(&build_us, a.build_us);
                } else if (atomic_fetch_add(&failed, 1) < 4) {
                    fprintf(stderr, "bench: render %llu: %s\n", r, a.err);
                }
            }
        }
    }
}

static double seconds(void)
{
    return (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW) / 1e9;
}

static NSData *load(const char *dir, const char *kind, u64 i)
{
    return [NSData dataWithContentsOfFile:[NSString stringWithFormat:@"%s/%s-%llu.hair", dir, kind, i]];
}

int main(int argc, char **argv)
{
    @autoreleasepool {
        if (argc != 5) {
            fprintf(stderr, "usage: %s BRIDGE PAYLOAD_DIR PIPELINES THREADS\n", argv[0]);
            return 2;
        }
        jobs = strtoull(argv[3], NULL, 10);
        int threads = atoi(argv[4]);
        void *library = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
        if (!library || !(calls = dlsym(library, "__wine_unix_call_funcs"))) {
            fprintf(stderr, "bench: %s\n", dlerror());
            return 1;
        }
        vertex = [NSMutableArray new];
        fragment = [NSMutableArray new];
        compute = [NSMutableArray new];
        // Half compute, half render.
        for (u64 i = 0; i < jobs / 2; i++) {
            NSData *c = load(argv[2], "cs", i);
            if (!c) return 1;
            [compute addObject:c];
        }
        for (u64 i = 0; i < jobs - jobs / 2; i++) {
            NSData *v = load(argv[2], "vs", i), *f = load(argv[2], "fs", i);
            if (!v || !f) return 1;
            [vertex addObject:v];
            [fragment addObject:f];
        }
        u64 completion = 0, errors = 0, gpu_ns = 0;
        struct init_args init = {.abi = ABI, .completion = (u64)(uintptr_t)&completion,
            .errors = (u64)(uintptr_t)&errors, .gpu_ns = (u64)(uintptr_t)&gpu_ns, .flags = 2};
        calls[0](&init);
        if (!init.ok) {
            fprintf(stderr, "bench: init: %s\n", init.err);
            return 1;
        }
        // The same device object the bridge holds: what its compiler is now allowed.
        unsigned long tasks = (unsigned long)MTLCreateSystemDefaultDevice().maximumConcurrentCompilationTaskCount;
        pthread_t *pool = calloc((size_t)threads, sizeof *pool);
        double start = seconds();
        for (int t = 0; t < threads; t++)
            if (pthread_create(&pool[t], NULL, worker, NULL)) return 1;
        for (int t = 0; t < threads; t++) pthread_join(pool[t], NULL);
        double compiled = seconds();
        u64 flush[4] = {0};
        calls[24](flush);
        double flushed = seconds();
        struct archive_stats_args stats = {0};
        calls[26](&stats);
        struct rusage use;
        getrusage(RUSAGE_SELF, &use);
        double cpu = (double)(use.ru_utime.tv_sec + use.ru_stime.tv_sec)
            + (double)(use.ru_utime.tv_usec + use.ru_stime.tv_usec) / 1e6;
        printf("{\"made\":%llu,\"failed\":%llu,\"compile_s\":%.4f,\"wall_s\":%.4f,\"build_s\":%.4f,"
               "\"self_cpu_s\":%.3f,\"self_rss_mb\":%.1f,\"tasks\":%lu,\"mtl4\":%llu,\"shards\":%llu}\n",
               (unsigned long long)made, (unsigned long long)failed, compiled - start, flushed - start,
               (double)build_us / 1e6, cpu, (double)use.ru_maxrss / (1024 * 1024), tasks,
               stats.compiler_mtl4, stats.shards_written);
        fflush(stdout);
        return failed || made != jobs;
    }
}
