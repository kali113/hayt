#!/bin/sh
# A pipeline whose compile lost the compiler service is tried again alone, with its programs loaded again and no
# archive being saved (compile_with_retry). A stand-in plays the graphics device: needs macOS, but no Metal device.
set -eu
root=$(cd "$(dirname "$0")/../.." && pwd)
tmp=$(mktemp -d "${TMPDIR:-/tmp}/compile-retry.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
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
#include "mtl4-pipeline.h"

static int loads;
@interface FakeLibrary : NSObject
@end
@implementation FakeLibrary
- (id)newFunctionWithName:(NSString *)name { return [name isEqualToString:@"main0"] ? [NSObject new] : nil; }
@end
@interface FakeDevice : NSObject
@end
@implementation FakeDevice
- (uint64_t)recommendedMaxWorkingSetSize { return 32ull << 30; }
- (id)newLibraryWithData:(dispatch_data_t)data error:(NSError **)error
{
    (void)error;
    assert(dispatch_data_get_size(data) == 4);
    loads++;
    return [FakeLibrary new];
}
@end
@interface FakeDescriptor : NSObject
@property (strong) id vertexFunction, fragmentFunction;
@end
@implementation FakeDescriptor
@end

static NSError *failure(NSString *text)
{
    return [NSError errorWithDomain:@"check" code:1 userInfo:@{NSLocalizedDescriptionKey: text}];
}

int main(void) { @autoreleasepool {
    alarm(60);
    unsetenv("HAYT_METAL_COMPILE_RETRY");
    device = (id)[FakeDevice new];
    ir_cache = [NSMutableDictionary new];
    id lib = [FakeLibrary new], old = [NSObject new];
    ir_cache[@"k"] = @[lib, @"main0", @"json"];
    struct converted_fn vs = {.fn = old, .lib = lib, .entry = @"main0", .air = "AIR", .air_len = 4, .cache_key = @"k"};
    struct converted_fn none = {0};
    FakeDescriptor *desc = [FakeDescriptor new];
    desc.vertexFunction = old;
    static _Atomic int saved;
    __block int builds = 0;
    NSError *error = nil;
    {
        COMPILE_PROGRAMS(&vs, &none);
        // Fails until the program is another one, as a loaded function is reported to. A save waits for the retry.
        id made = compile_with_retry("check", &error, desc, ^id(NSError **e) {
            if (++builds == 1) {
                *e = failure(@"Compiler encountered an internal error: XPC_ERROR_CONNECTION_INTERRUPTED");
                return nil;
            }
            assert(desc.vertexFunction != old && compile_gate.alone == 1 && compile_gate.inside == 0);
            dispatch_async(dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0), ^{
                compile_gate_enter(&compile_gate);
                atomic_store(&saved, 1);
                compile_gate_leave(&compile_gate);
            });
            usleep(50000);
            assert(!atomic_load(&saved));
            return @1;
        });
        assert(made && builds == 2 && loads == 1);
        assert(vs.fn == desc.vertexFunction && vs.lib != lib && !desc.fragmentFunction);
        assert(ir_cache[@"k"][0] == vs.lib && [ir_cache[@"k"][2] isEqual:@"json"]); // later pipelines take it too
        // A descriptor copied before the retry follows.
        FakeDescriptor *other = [FakeDescriptor new];
        take_renewed_programs(other);
        assert(other.vertexFunction == vs.fn);
    }
    assert(!compile_programs.fn[0] && !compile_programs.renewed);
    while (!atomic_load(&saved)) usleep(1000);

    // A program that is itself at fault: two tries alone, then the failure is handed back.
    builds = 0;
    assert(!compile_with_retry("check", &error, desc, ^id(NSError **e) {
        builds++;
        *e = failure(@"Compiler service interrupted");
        return nil;
    }));
    assert(builds == 3 && is_transient_compiler_error(error));
    // An ordinary refusal is not tried again.
    builds = 0;
    assert(!compile_with_retry_bool("check", &error, desc, ^BOOL(NSError **e) {
        builds++;
        *e = failure(@"vertex output does not match");
        return NO;
    }));
    assert(builds == 1 && loads == 1);

    // The descriptors in use take the programs through the setters asked for.
    assert([[MTLComputePipelineDescriptor new] respondsToSelector:@selector(setComputeFunction:)]);
    assert([[MTLRenderPipelineDescriptor new] respondsToSelector:@selector(setVertexFunction:)]);
    assert([[MTLMeshRenderPipelineDescriptor new] respondsToSelector:@selector(setMeshFunction:)]);
    if (@available(macOS 26.0, *)) {
        assert([[MTL4ComputePipelineDescriptor new] respondsToSelector:@selector(setComputeFunctionDescriptor:)]);
        assert([[MTL4RenderPipelineDescriptor new] respondsToSelector:@selector(setVertexFunctionDescriptor:)]);
        assert([[MTL4RenderPipelineDescriptor new] respondsToSelector:@selector(setFragmentFunctionDescriptor:)]);
        assert([[MTL4MeshRenderPipelineDescriptor new] respondsToSelector:@selector(setMeshFunctionDescriptor:)]);
    }
    puts("compile-retry: PASS");
    return 0;
} }
OBJC
/usr/bin/clang -fobjc-arc -DHAYT_HAVE_MTL4=1 -Wall -Wno-unused-function -iquote "$root/bridge/metal" \
    -framework Foundation -framework Metal "$tmp/check.m" -o "$tmp/check"
"$tmp/check"
