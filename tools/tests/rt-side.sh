#!/bin/sh
# How many bottom-level ray structures are built from nothing side by side (`rt_side_break`, bridge-pipelines.h):
# eight, four on a Mac with 16 GB or less, refits not counted, and every route that builds asks: the Metal 3 submit,
# the Metal 4 one and its HAYT_MTL4_RT_M3 runs. The hang the limit is against cannot be shown by a test.
set -eu
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/hayt-rt-side.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT
calls() { grep -c "rt_side_break(&[a-z0-9_]*, .*, rt_side())" "$ROOT/bridge/metal/$1" || true; }
[ "$(calls bridge-submit.h)" = 1 ] || { echo "rt-side: the Metal 3 submit builds without asking" >&2; exit 1; }
[ "$(calls mtl4-cmd-submit.h)" = 2 ] || { echo "rt-side: a Metal 4 route builds without asking" >&2; exit 1; }
{
    printf '%s\n' '#include <assert.h>' '#include <stdint.h>' '#include <stdio.h>' 'typedef uint64_t u64;'
    sed -n '/^static int rt_side_limit(/p; /^static int rt_side_break(/,/^}/p' "$ROOT/bridge/metal/bridge-pipelines.h"
    cat <<'C'
int main(void)
{
    assert(rt_side_limit(8ull << 30) == 4 && rt_side_limit(16ull << 30) == 4);
    assert(rt_side_limit(18ull << 30) == 8 && rt_side_limit(64ull << 30) == 8);
    for (int limit = 4; limit <= 8; limit += 4) {
        // 100 builds, every third a refit: never more than `limit` fresh ones between barriers, and no barrier early.
        int fresh = 0, since = 0, breaks = 0, built = 0;
        for (int i = 0; i < 100; i++) {
            const int is_new = i % 3 != 2;
            if (rt_side_break(&fresh, is_new, limit)) { assert(since == limit); since = 0; breaks++; }
            since += is_new;
            built += is_new;
            assert(since <= limit);
        }
        assert(breaks == (built - 1) / limit);
    }
    puts("rt-side: PASS");
    return 0;
}
C
} > "$TMP/test.c"
cc -Wall -Wextra -Werror "$TMP/test.c" -o "$TMP/test"
"$TMP/test"
