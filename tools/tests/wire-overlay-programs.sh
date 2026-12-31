#!/bin/sh
# The programs that put the wires over the picture (bridge/metal/wire-overlay.h) are one text: one mistake in it and no wire is
# drawn, with no more than a line in the log. So Metal's own compiler reads both texts here. No GPU work is submitted.
set -eu
cd "$(dirname "$0")/../.."
work=$(mktemp -d)
trap 'rm -f "$work/test"; rmdir "$work"' EXIT
{
    printf '%s\n' '#import <Metal/Metal.h>' '#include <stdio.h>' '#include "bridge/metal/rgb9e5-source.h"'
    sed -n '/^static const char \*WIRE_OVERLAY_SOURCE =$/,/";$/p; /^static const char \*WIRE_RESOLVE_SOURCE =$/,/";$/p' bridge/metal/wire-overlay.h
    cat <<'OBJC'
int main(void)
{
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) { puts("skipped: no Metal device"); return 0; }
        MTLCompileOptions *o = [MTLCompileOptions new];
        o.languageVersion = MTLLanguageVersion3_1;
        NSError *e = nil;
        if (![device newLibraryWithSource:@(WIRE_OVERLAY_SOURCE) options:o error:&e]) { printf("coverage: %s\n", e.localizedDescription.UTF8String); return 1; }
        id<MTLLibrary> lib = [device newLibraryWithSource:@(WIRE_RESOLVE_SOURCE) options:nil error:&e];
        if (!lib) { printf("resolve: %s\n", e.localizedDescription.UTF8String); return 1; }
        for (NSString *name in @[ @"wire_resolve", @"wire_resolve_rgb9e5", @"wire_resolve_listed", @"wire_resolve_rgb9e5_listed", @"wires_begin" ])
            if (![lib newFunctionWithName:name]) { printf("no program %s\n", name.UTF8String); return 1; }
        puts("Wire overlay programs build");
    }
    return 0;
}
OBJC
} | clang -I. -fobjc-arc -framework Foundation -framework Metal -x objective-c - -o "$work/test"
"$work/test"
