#!/bin/sh
# Exercise sharded Metal 3 binary archive batching/retry, external_cache_path
# guard, and Metal 4 MTL4Compiler + 4-slot MTL4Archive serialization/reload.
set -eu
cd "$(dirname "$0")/../.."
REPO="$PWD"
tmp=$(mktemp -d "${TMPDIR:-/tmp}/hayt-archive-m3.XXXXXXXX")
tmp2=$(mktemp -d "${TMPDIR:-/tmp}/hayt-archive-m4.XXXXXXXX")
tmp3=$(mktemp -d "${TMPDIR:-/tmp}/hayt-archive-play.XXXXXXXX")
trap 'rm -rf "$tmp" "$tmp2" "$tmp3"' EXIT

cat > "$tmp/check.m" <<'OBJC'
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/message.h>
#include <assert.h>
#include <errno.h>
#include <os/lock.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

typedef unsigned long long u64;
static id<MTLDevice> device;
static int hayt_family(id<MTLDevice> d)
{
    (void)d;
    return 1009;
}

#include "mtl4-pipeline.h"

int main(int argc, char **argv)
{
    assert(argc >= 4);
    const char *mode = argv[1];
    const char *cache_dir = argv[2];
    const char *repo_dir = argv[3];

    @autoreleasepool {
        device = MTLCreateSystemDefaultDevice();

        NSString *inside = [@(repo_dir) stringByAppendingPathComponent:@"target/should-not-write"];
        assert(!external_cache_path(inside));
        NSString *wine_cache = [@(repo_dir) stringByAppendingPathComponent:@"target/wineprefix-play/drive_c/users/crossover/AppData/Local/hayt/cache/metal"];
        assert(external_cache_path(wine_cache));
        NSString *wine_other = [@(repo_dir) stringByAppendingPathComponent:@"target/wineprefix-play/not-drive-c"];
        assert(!external_cache_path(wine_other));
        assert(external_cache_path(@(cache_dir)));

        // Nested .hayt-root checks: inner checkout's wineprefix drive_c is allowed,
        // while non-drive_c paths and clones inside drive_c are rejected.
        NSFileManager *fm = [NSFileManager defaultManager];
        NSString *nested_outer = [@(cache_dir) stringByAppendingPathComponent:@"nested-outer"];
        NSString *nested_inner = [nested_outer stringByAppendingPathComponent:@"nested-inner"];
        [fm createDirectoryAtPath:nested_inner withIntermediateDirectories:YES attributes:nil error:nil];
        [fm createFileAtPath:[nested_outer stringByAppendingPathComponent:@".hayt-root"] contents:[NSData data] attributes:nil];
        [fm createFileAtPath:[nested_inner stringByAppendingPathComponent:@".hayt-root"] contents:[NSData data] attributes:nil];
        NSString *nested_ok = [nested_inner stringByAppendingPathComponent:@"target/wineprefix-play/drive_c/users/crossover/AppData/Local/hayt/cache/metal"];
        assert(external_cache_path(nested_ok));
        assert(!external_cache_path([nested_inner stringByAppendingPathComponent:@"target/should-not-write"]));
        assert(!external_cache_path([nested_inner stringByAppendingPathComponent:@"cache"]));
        NSString *sneaky_repo = [nested_outer stringByAppendingPathComponent:@"target/wineprefix-play/drive_c/inner-repo"];
        [fm createDirectoryAtPath:sneaky_repo withIntermediateDirectories:YES attributes:nil error:nil];
        [fm createFileAtPath:[sneaky_repo stringByAppendingPathComponent:@".hayt-root"] contents:[NSData data] attributes:nil];
        assert(!external_cache_path([sneaky_repo stringByAppendingPathComponent:@"cache"]));

        // RAM-scaled compiler XPC concurrency defaults across 16 GB, 24 GB, and 64 GB tiers.
        assert(compiler_xpc_default_jobs(10, 16ull << 30, 10ull << 30, 0) == 3);
        assert(compiler_xpc_default_jobs(10, 16ull << 30, 10ull << 30, 1) == 4);
        assert(compiler_xpc_default_jobs(10, 24ull << 30, 16ull << 30, 0) == 5);
        assert(compiler_xpc_default_jobs(10, 24ull << 30, 16ull << 30, 1) == 7);
        assert(compiler_xpc_default_jobs(16, 64ull << 30, 51ull << 30, 0) == 8);
        assert(compiler_xpc_default_jobs(16, 64ull << 30, 51ull << 30, 1) == 12);

        if (!device || ![device supportsFamily:MTLGPUFamilyApple7]) {
            puts("archive-batch: no Apple Silicon Metal device (paravirtual/headless); path and XPC checks passed, skipping GPU archive tests");
            return 0;
        }
        NSError *err = nil;
        id<MTLLibrary> lib = [device newLibraryWithSource:@"kernel void basic() {}\nkernel void basic2(device int *a [[buffer(0)]]) { a[0] = 1; }\n" options:nil error:&err];
        assert(lib != nil);

        if (strcmp(mode, "m3") == 0) {
            init_cache(cache_dir, YES);
            assert(mtl4_compiler_active == 0);
            MTLComputePipelineDescriptor *desc = [MTLComputePipelineDescriptor new];
            desc.computeFunction = [lib newFunctionWithName:@"basic"];
            archive_fail_next_save = 1;
            enqueue_archive_add(ARCHIVE_KIND_COMPUTE, ^(id<MTLBinaryArchive> a, NSString *p) {
                (void)p;
                [a addComputePipelineFunctionsWithDescriptor:desc error:nil];
            });
            enqueue_archive_add(ARCHIVE_KIND_COMPUTE, ^(id<MTLBinaryArchive> a, NSString *p) {
                (void)p;
                [a addComputePipelineFunctionsWithDescriptor:desc error:nil];
            });
            flush_all_archives();
            assert(atomic_load(&archive_saved) >= 1);
            assert(atomic_load(&archive_shards_written) >= 1);
            NSString *shard0 = archive_shard_path(ARCHIVE_KIND_COMPUTE, 0);
            NSString *shard1 = archive_shard_path(ARCHIVE_KIND_COMPUTE, 1);
            assert(file_size_bytes(shard0) > 0);
            assert(file_size_bytes(shard1) == 0);
            return 0;
        }

        if (strcmp(mode, "m3_append") == 0) {
            init_cache(cache_dir, YES);
            assert(mtl4_compiler_active == 0);
            assert(atomic_load(&tail_shard_idx[ARCHIVE_KIND_COMPUTE]) == 0);
            MTLComputePipelineDescriptor *desc2 = [MTLComputePipelineDescriptor new];
            desc2.computeFunction = [lib newFunctionWithName:@"basic2"];
            enqueue_archive_add(ARCHIVE_KIND_COMPUTE, ^(id<MTLBinaryArchive> a, NSString *p) {
                (void)p;
                [a addComputePipelineFunctionsWithDescriptor:desc2 error:nil];
            });
            flush_all_archives();
            NSString *shard0 = archive_shard_path(ARCHIVE_KIND_COMPUTE, 0);
            NSString *shard1 = archive_shard_path(ARCHIVE_KIND_COMPUTE, 1);
            assert(file_size_bytes(shard0) > 0);
            assert(file_size_bytes(shard1) == 0);
            MTLBinaryArchiveDescriptor *bd = [MTLBinaryArchiveDescriptor new];
            bd.url = [NSURL fileURLWithPath:shard0];
            id<MTLBinaryArchive> check_a = [device newBinaryArchiveWithDescriptor:bd error:&err];
            assert(check_a != nil);
            MTLComputePipelineDescriptor *d1 = [MTLComputePipelineDescriptor new];
            d1.computeFunction = [lib newFunctionWithName:@"basic"];
            d1.binaryArchives = @[check_a];
            MTLComputePipelineDescriptor *d2 = [MTLComputePipelineDescriptor new];
            d2.computeFunction = [lib newFunctionWithName:@"basic2"];
            d2.binaryArchives = @[check_a];
            assert([device newComputePipelineStateWithDescriptor:d1 options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:&err] != nil);
            assert([device newComputePipelineStateWithDescriptor:d2 options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:&err] != nil);
            return 0;
        }

        if (strcmp(mode, "m3_preserve") == 0) {
            // With archives on disk: under MTL_SHADER_VALIDATION none is opened (Metal crashes on one written without it).
            init_cache(cache_dir, YES);
            if (getenv("MTL_SHADER_VALIDATION") && !mtl4_compiler_active) assert(atomic_load(&archive_shards_loaded) == 0);
            const char *asked = getenv("HAYT_METAL_MTL4_COMPILER");
            if (asked && !strcmp(asked, "0")) assert(mtl4_compiler_active == 0);
            // Apple families 9 and 10 move to Metal 4 where they can; families 7 and 8 keep the warm Metal 3 archive.
            else if (gpu_family >= 1009) assert(mtl4_compiler_active == mtl4_compiler_enabled());
            else assert(mtl4_compiler_active == 0);
            return 0;
        }

#if HAYT_HAVE_MTL4
        if (@available(macOS 26.0, *)) {
            if (![device supportsFamily:(MTLGPUFamily)5002]) return 0;

            MTL4LibraryFunctionDescriptor *lf = [MTL4LibraryFunctionDescriptor new];
            lf.library = lib;
            lf.name = @"basic";
            MTL4ComputePipelineDescriptor *d4 = [MTL4ComputePipelineDescriptor new];
            d4.computeFunctionDescriptor = lf;
            MTL4LibraryFunctionDescriptor *lf2 = [MTL4LibraryFunctionDescriptor new];
            lf2.library = lib;
            lf2.name = @"basic2";
            MTL4ComputePipelineDescriptor *d4b = [MTL4ComputePipelineDescriptor new];
            d4b.computeFunctionDescriptor = lf2;

            if (strcmp(mode, "m4_write") == 0) {
                init_cache(cache_dir, YES);
                assert(mtl4_compiler_active == 1);
                long expect_slots = compiler_xpc_default_jobs(sysconf(_SC_NPROCESSORS_ONLN), host_physical_mem_bytes(), (u64)device.recommendedMaxWorkingSetSize, 1);
                if (expect_slots < 1) expect_slots = 1;
                if (expect_slots > MTL4_SLOTS) expect_slots = MTL4_SLOTS;
                assert(mtl4_slot_count == (int)expect_slots);
                int slot = mtl4_acquire_slot_wrlock(ARCHIVE_KIND_COMPUTE);
                id<MTL4Compiler> comp = mtl4_compilers[ARCHIVE_KIND_COMPUTE][slot];
                id<MTLComputePipelineState> pso = [comp newComputePipelineStateWithDescriptor:d4 compilerTaskOptions:nil error:&err];
                assert(pso != nil);
                atomic_fetch_add_explicit(&mtl4_slot_dirty[ARCHIVE_KIND_COMPUTE][slot], 1, memory_order_acq_rel);
                pthread_rwlock_unlock(&mtl4_slot_rwlock[ARCHIVE_KIND_COMPUTE][slot]);
                int slot2 = mtl4_acquire_slot_wrlock(ARCHIVE_KIND_COMPUTE);
                int expect_slot2 = expect_slots > 1 ? (slot + 1) % (int)expect_slots : slot;
                assert(slot2 == expect_slot2);
                id<MTLComputePipelineState> pso2 = [mtl4_compilers[ARCHIVE_KIND_COMPUTE][slot2] newComputePipelineStateWithDescriptor:d4b compilerTaskOptions:nil error:&err];
                assert(pso2 != nil);
                atomic_fetch_add_explicit(&mtl4_slot_dirty[ARCHIVE_KIND_COMPUTE][slot2], 1, memory_order_acq_rel);
                pthread_rwlock_unlock(&mtl4_slot_rwlock[ARCHIVE_KIND_COMPUTE][slot2]);
                flush_all_archives();
                assert(atomic_load(&archive_shards_written) == (expect_slots > 1 ? 2 : 1));
                return 0;
            }

            // Play session killed after early timer save: 2 pipelines flush promptly,
            // revert to 64/120s at cap, and clean stale temp/truncated shards on reload.
            if (strcmp(mode, "m4_play_killed") == 0) {
                init_cache(cache_dir, YES);
                assert(mtl4_compiler_active == 1);
                int kind = ARCHIVE_KIND_COMPUTE;
                assert(mtl4_timer_min_pipelines(kind) == 1);
                assert(mtl4_save_delay_s(kind) == MTL4_EARLY_SAVE_DELAY_S);
                for (MTL4ComputePipelineDescriptor *d in @[d4, d4b]) {
                    int slot = mtl4_acquire_slot_wrlock(kind);
                    assert([mtl4_compilers[kind][slot] newComputePipelineStateWithDescriptor:d compilerTaskOptions:nil error:&err] != nil);
                    u64 dirty = atomic_fetch_add_explicit(&mtl4_slot_dirty[kind][slot], 1, memory_order_acq_rel) + 1;
                    pthread_rwlock_unlock(&mtl4_slot_rwlock[kind][slot]);
                    schedule_mtl4_archive_flush(kind, slot, dirty);
                    assert(atomic_load(&archive_save_scheduled) == 1);
                }
                dispatch_sync(archive_save_queue, ^{ save_archive_on_queue_ex(0); });
                assert(atomic_load(&archive_shards_written) == 2);
                assert(atomic_load(&mtl4_timer_saves[kind]) == 1);
                atomic_store(&mtl4_timer_saves[kind], MTL4_EARLY_SAVES);
                assert(mtl4_timer_min_pipelines(kind) == 64);
                assert(mtl4_save_delay_s(kind) == MTL4_ARCHIVE_SAVE_DELAY_S);
                atomic_store(&mtl4_timer_saves[kind], 0);
                atomic_store(&mtl4_next_shard_idx[kind], MTL4_EARLY_SAVE_MAX_SHARDS);
                assert(mtl4_timer_min_pipelines(kind) == 64);
                NSData *part = [[NSData dataWithContentsOfFile:archive_shard_path(kind, 0)] subdataWithRange:NSMakeRange(0, 100)];
                assert([part writeToFile:[archive_root stringByAppendingPathComponent:@".mtl4-tmp-1-0-1-1.metallib"] atomically:NO]);
                assert([part writeToFile:archive_shard_path(kind, 7) atomically:NO]);
                _exit(0);
            }

            if (strcmp(mode, "m4_read") == 0) {
                init_cache(cache_dir, NO);
                assert(mtl4_compiler_active == 1);
                assert(atomic_load(&archive_shards_loaded) == 2);
                assert(mtl4_lookup_compute_archive(d4) != nil);
                assert(mtl4_lookup_compute_archive(d4b) != nil);
                for (NSString *name in [fm contentsOfDirectoryAtPath:archive_root error:nil]) {
                    assert(![name hasPrefix:@".mtl4-tmp-"]);
                }
                if (file_size_bytes(archive_shard_path(ARCHIVE_KIND_COMPUTE, 7)) != 0) {
                    assert(!"truncated shard should have been removed");
                }
                return 0;
            }
        }
#endif
    }
    return 0;
}
OBJC

clang -fobjc-arc -DHAYT_HAVE_MTL4=1 -iquote bridge/metal \
    -framework Foundation -framework Metal "$tmp/check.m" -o "$tmp/check"

# Under MTL_SHADER_VALIDATION the layer saves an archive that it then cannot find its own pipeline in (a pipeline added
# and read back misses with MTLPipelineOptionFailOnBinaryArchiveMiss), so the bridge keeps no binary archive there. The
# runs that write and read archives go without that one variable; MTL_DEBUG_LAYER stays as given.
# (A prefix, not a function: sh keeps the assignments made before a function call for the lines after it.)
archives=
if [ -n "${MTL_SHADER_VALIDATION+x}" ]; then
    echo "archive-batch: NOT CHECKED under MTL_SHADER_VALIDATION: Metal 3 and Metal 4 archive writes and reads (the bridge turns archives off there); they run without it" >&2
    archives="env -u MTL_SHADER_VALIDATION"
fi

HAYT_METAL_MTL4_COMPILER=0 $archives "$tmp/check" m3 "$tmp" "$REPO"
HAYT_METAL_MTL4_COMPILER=0 $archives "$tmp/check" m3_append "$tmp" "$REPO"
HAYT_PREBUILD=1 HAYT_PREWARM=auto "$tmp/check" m3_preserve "$tmp" "$REPO"
HAYT_METAL_MTL4_COMPILER=0 HAYT_PREBUILD=1 HAYT_PREWARM=auto "$tmp/check" m3_preserve "$tmp" "$REPO"
HAYT_PREBUILD=1 HAYT_PREWARM=pipelines $archives "$tmp/check" m4_write "$tmp" "$REPO"
HAYT_PREBUILD=1 $archives "$tmp/check" m4_write "$tmp2" "$REPO"
$archives "$tmp/check" m4_read "$tmp2" "$REPO"
$archives "$tmp/check" m4_play_killed "$tmp3" "$REPO"
$archives "$tmp/check" m4_read "$tmp3" "$REPO"
