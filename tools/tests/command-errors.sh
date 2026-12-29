#!/bin/sh
# Synthetic Metal errors on all Apple families.
set -eu
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/hayt-command-errors.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

/usr/bin/clang -x objective-c -arch arm64 -fobjc-arc -mmacosx-version-min=15.0 -Wall -Werror \
    -framework Foundation -framework Metal -I"$ROOT/bridge/metal" -o "$TMP/test" - <<'OBJC'
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <assert.h>
static BOOL fg_present_stop(BOOL failed) { (void)failed; return YES; }
#include "command-errors.h"

static NSError *failure(NSInteger code)
{
    return [NSError errorWithDomain:MTLCommandBufferErrorDomain code:code userInfo:nil];
}

int main(void)
{
    @autoreleasepool {
        NSError *hang = failure(MTLCommandBufferErrorTimeout);
        NSError *rejected = failure(MTLCommandBufferErrorAccessRevoked);
        assert(should_report_error(hang));
        assert(should_report_error(hang));
        for (int i = 0; i < 100; ++i) {
            assert(should_report_error(rejected) == (i < 4));
            assert(should_report_error(failure(1)) == (i < 4));
        }
        for (int i = 2; i <= 10; ++i)
            assert(should_report_error(hang) == (i < 10));

        unsetenv("HAYT_METAL_REVOKE_GUARD");
        note_present_error(rejected);
        setenv("HAYT_METAL_REVOKE_GUARD", "0", 1);
        note_present_error(rejected);
        setenv("HAYT_METAL_REVOKE_GUARD", "1", 1);
        note_present_error(nil);
        note_present_error(hang);
        note_present_error(failure(MTLCommandBufferErrorNotPermitted));
        note_present_error([NSError errorWithDomain:@"unrelated" code:4 userInfo:nil]);
        assert(!atomic_load(&present_revoked));
        note_present_error(rejected);
        note_present_error(rejected);
        assert(atomic_load(&present_revoked));
    }
}
OBJC
"$TMP/test" 2>"$TMP/log"
test "$(grep -c 'macOS revoked GPU access' "$TMP/log")" -eq 1
echo "command-errors: ok"
