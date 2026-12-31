#!/bin/sh
# Makes the contact shadow and sun ray pipelines on this Mac's graphics chip (GitHub's Macs have no ray tracing).
# Run from a checkout of ab/path-tracing. Never starts the game. Exit 1 if a pipeline cannot be made.
set -eu
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cd "$1"
cat > "$tmp/check.m" <<'C'
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "contact-source.h"
int main(void) {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (!device) { puts("no device"); return 2; }
    NSError *e = nil;
    id<MTLLibrary> l = [device newLibraryWithSource:[NSString stringWithUTF8String:CONTACT_SOURCE] options:nil error:&e];
    if (!l) { puts(e.localizedDescription.UTF8String); return 1; }
    for (NSString *name in @[@"contact_shade", @"contact_restore", @"sun_trace"]) {
        id<MTLComputePipelineState> p = [device newComputePipelineStateWithFunction:[l newFunctionWithName:name] error:&e];
        if (!p) { printf("%s: %s\n", name.UTF8String, e.localizedDescription.UTF8String); return 1; }
        printf("%s: ok\n", name.UTF8String);
    }
    printf("ray tracing on this device: %d\n", device.supportsRaytracing);
    return 0;
}
C
clang -fobjc-arc -Ibridge/metal "$tmp/check.m" -framework Foundation -framework Metal -o "$tmp/check"
"$tmp/check"
