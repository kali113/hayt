#!/bin/sh
# The start's opening of pipeline archive shards (bridge/metal/mtl4-pipeline.h): every good shard is read, every
# damaged one removed, and what open_shards returns stays in order. Synthetic shards: one real archive copied under
# many names. Prints the time init_cache takes. `sh tools/tests/archive-open.sh [shards] [git revision]`: with the
# revision's mtl4-pipeline.h, for a time to compare with.
set -eu
cd "$(dirname "$0")/../.."
N="${1:-60}"
REV="${2:-}"
tmp=$(mktemp -d "${TMPDIR:-/tmp}/hayt-archive-open.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT
mkdir "$tmp/inc"
header=bridge/metal/mtl4-pipeline.h
if [ -n "$REV" ]; then
    header="$tmp/inc/mtl4-pipeline.h"
    git show "$REV:bridge/metal/mtl4-pipeline.h" > "$header"
fi
ORDER=
! grep -q open_shards "$header" || ORDER=-DORDER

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

#define KERNELS 64

int main(int argc, char **argv)
{
    assert(argc == 4);
    const int m4 = !strcmp(argv[1], "m4"), make = !strcmp(argv[3], "make");
    const int n = make ? 0 : atoi(argv[3]);
    @autoreleasepool {
        device = MTLCreateSystemDefaultDevice();
        if (!device || ![device supportsFamily:MTLGPUFamilyApple7]) return 77;
#ifdef ORDER
        NSArray *got = open_shards(200, ^id(int i, NSError **err) {
            (void)err;
            usleep((useconds_t)(i * 37 % 11) * 100);
            return i % 7 == 3 ? nil : @(i);
        });
        assert(got.count == 200);
        for (int i = 0; i < 200; i++) assert(i % 7 == 3 ? got[i] == [NSNull null] : [got[i] intValue] == i);
#endif
        if (make) {
            // One shard of the compute kind, through the cache's own writing.
            init_cache(argv[2], YES);
            assert(mtl4_compiler_active == m4);
            NSMutableString *s = [NSMutableString new];
            for (int i = 0; i < KERNELS; i++)
                [s appendFormat:@"kernel void k%d(device uint *a [[buffer(0)]], uint i [[thread_position_in_grid]]) "
                                 "{ for (uint j = 0; j < %d; j++) a[i] = a[i] * %du + j; }\n", i, i + 2, 2 * i + 3];
            id<MTLLibrary> lib = [device newLibraryWithSource:s options:nil error:nil];
            for (int i = 0; i < KERNELS; i++) {
                NSString *name = [NSString stringWithFormat:@"k%d", i];
#if HAYT_HAVE_MTL4
                if (m4) {
                    if (@available(macOS 26.0, *)) {
                        MTL4LibraryFunctionDescriptor *fd = [MTL4LibraryFunctionDescriptor new];
                        fd.library = lib;
                        fd.name = name;
                        MTL4ComputePipelineDescriptor *d = [MTL4ComputePipelineDescriptor new];
                        d.computeFunctionDescriptor = fd;
                        int slot = mtl4_acquire_slot_wrlock(ARCHIVE_KIND_COMPUTE);
                        assert([mtl4_compilers[ARCHIVE_KIND_COMPUTE][slot] newComputePipelineStateWithDescriptor:d compilerTaskOptions:nil error:nil]);
                        atomic_fetch_add(&mtl4_slot_dirty[ARCHIVE_KIND_COMPUTE][slot], 1);
                        pthread_rwlock_unlock(&mtl4_slot_rwlock[ARCHIVE_KIND_COMPUTE][slot]);
                    }
                    continue;
                }
#endif
                MTLComputePipelineDescriptor *d = [MTLComputePipelineDescriptor new];
                d.computeFunction = [lib newFunctionWithName:name];
                enqueue_archive_add(ARCHIVE_KIND_COMPUTE, ^(id<MTLBinaryArchive> a, NSString *p) {
                    (void)p;
                    [a addComputePipelineFunctionsWithDescriptor:d error:nil];
                });
            }
            flush_all_archives();
            // The shard it made, for the caller to copy.
            for (NSString *name in [NSFileManager.defaultManager contentsOfDirectoryAtPath:archive_root error:nil])
                if ([name hasPrefix:@"pipelines"] && [name hasSuffix:@".metallib"]) {
                    puts([archive_root stringByAppendingPathComponent:name].UTF8String);
                    break;
                }
            fflush(stdout);
            _exit(0);
        }
        u64 start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        init_cache(argv[2], NO);
        const double ms = (double)(clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - start) / 1e6;
        assert(mtl4_compiler_active == m4);
        assert(atomic_load(&archive_shards_loaded) == (u64)n);
        printf("%s: %d good shards opened in %.1f ms\n", argv[1], n, ms);
        fflush(stdout);
        _exit(0);
    }
}
OBJC

clang -fobjc-arc -DHAYT_HAVE_MTL4=1 $ORDER -iquote "$tmp/inc" -iquote bridge/metal \
    -framework Foundation -framework Metal "$tmp/check.m" -o "$tmp/check"

for m in m3 m4; do
    c=0
    [ "$m" = m3 ] || c=1
    mkdir "$tmp/$m-make" "$tmp/$m-run"
    # The bridge keeps and writes no archive under MTL_SHADER_VALIDATION (archive-batch.sh), so that part goes without it.
    archives=
    if [ -n "${MTL_SHADER_VALIDATION+x}" ]; then
        echo "archive-open: NOT CHECKED under MTL_SHADER_VALIDATION: Metal 3 and Metal 4 shards; they run without it" >&2
        archives="env -u MTL_SHADER_VALIDATION"
    fi
    rc=0
    one=$(HAYT_METAL_MTL4_COMPILER=$c HAYT_PREBUILD=1 $archives "$tmp/check" "$m" "$tmp/$m-make" make) || rc=$?
    [ "$rc" != 77 ] || { echo "archive-open: no Apple Silicon Metal device; skipping"; exit 0; }
    [ "$rc" = 0 ] && [ -s "$one" ] || { echo "archive-open: $m wrote no shard ($rc)"; exit 1; }
    # The same place under a second, empty cache, and every tenth shard cut short.
    sub=${one#*"$m-make"/}
    dir="$tmp/$m-run/$(dirname "$sub")"
    mkdir -p "$dir"
    stem=$(basename "$sub" .metallib | sed 's/-[0-9]*$//')
    i=0
    good=0
    while [ "$i" -lt "$N" ]; do
        to="$dir/$stem-$(printf %02d "$i").metallib"
        if [ $((i % 10)) = 9 ]; then
            head -c 100 "$one" > "$to"
        else
            cp "$one" "$to"
            good=$((good + 1))
        fi
        i=$((i + 1))
    done
    HAYT_METAL_MTL4_COMPILER=$c $archives "$tmp/check" "$m" "$tmp/$m-run" "$good" 2> "$tmp/$m.log" || { cat "$tmp/$m.log"; exit 1; }
    left=$(ls "$dir" | grep -c '\.metallib$')
    [ "$left" = "$good" ] || { echo "archive-open: $m left $left shards, wanted $good"; exit 1; }
done
echo "archive-open: good shards read, damaged ones removed"
