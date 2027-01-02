#!/bin/sh
# How many bottom-level ray structures are built from nothing side by side: eight, four on a Mac with 16 GB or less,
# refits not counted, and every route that builds asks: the Metal 3 submit and the HAYT_MTL4_RT_M3 runs
# (`rt_side_break`, bridge-pipelines.h) and the Metal 4 encoder (`rt_side_should_barrier`, rt-side.h, which
# HAYT_M4_RT_SIDE can change). Also that parsing and the Metal 4 mid-CB scratch lifetime wiring. The hang the limit
# is against cannot be shown by a test.
set -eu
root="$(cd "$(dirname "$0")/../.." && pwd)"
tmp="$(mktemp -d "${TMPDIR:-/tmp}/hayt-rt-side.XXXXXX")"
trap 'rm -rf "$tmp"' EXIT

cat > "$tmp/check.c" <<'C'
#include <assert.h>
#include <stdio.h>
#include "rt-side.h"

int main(void)
{
    /* Limit parsing rules */
    assert(rt_side_limit_parse(NULL) == 8);
    assert(rt_side_limit_parse("") == 8);
    assert(rt_side_limit_parse("abc") == 8);
    assert(rt_side_limit_parse("8x") == 8);
    assert(rt_side_limit_parse("0") == 0);
    assert(rt_side_limit_parse("-3") == 0);
    assert(rt_side_limit_parse("1") == 1);
    assert(rt_side_limit_parse("8") == 8);
    assert(rt_side_limit_parse("32") == 32);
    assert(rt_side_limit_parse("999") == 256);

    /* Barrier predicate rules */
    assert(rt_side_should_barrier(1, 0, 8) == 0);
    assert(rt_side_should_barrier(1, 8, 8) == 0);
    assert(rt_side_should_barrier(1, 100, 8) == 0);
    assert(rt_side_should_barrier(0, 100, 0) == 0);
    assert(rt_side_should_barrier(0, 7, 8) == 0);
    assert(rt_side_should_barrier(0, 8, 8) == 1);
    assert(rt_side_should_barrier(0, 12, 8) == 1);

    /* Simulate 20 fresh BLAS builds interleaved with refits under limit 8. */
    int acc_fresh = 0, barriers = 0;
    for (int i = 0; i < 20; i++) {
        /* Interleaved refit must not trigger a barrier or advance acc_fresh. */
        if (rt_side_should_barrier(1, acc_fresh, 8)) { barriers++; acc_fresh = 0; }
        /* Fresh build */
        if (rt_side_should_barrier(0, acc_fresh, 8)) { barriers++; acc_fresh = 0; }
        acc_fresh++;
    }
    assert(barriers == 2); /* before fresh builds #9 and #17 */
    assert(acc_fresh == 4);

    printf("rt-side: parsing and barrier simulation passed\n");
    return 0;
}
C

cc -Wall -Wextra -Werror -I"$root/bridge/metal" "$tmp/check.c" -o "$tmp/check"
"$tmp/check"

submit="$root/bridge/metal/mtl4-cmd-submit.h"
preamble="$root/bridge/metal/bridge-preamble.h"

# Static wiring checks for submission-wide scratch lifetime across M4_FLUSH_MID_CB.
grep -q '#include "rt-side.h"' "$submit"
grep -q 'static _Atomic u64 rt_side_waits;' "$preamble"
grep -q 'NSMutableArray \*sub_retain = nil;' "$submit"
grep -q 'NSMutableArray \*sub_unres = nil;' "$submit"
grep -q '\[sub_retain addObject:scratch\];' "$submit"
grep -q '\[sub_unres addObject:scratch\];' "$submit"
grep -q '\[sub_retain addObject:rt_scratch\];' "$submit"
grep -q '\[sub_unres addObject:rt_scratch\];' "$submit"
grep -q 'rect_expand_scratch_buf(rect_scratch_bytes, &sub_retain);' "$submit"
grep -q 'if (mid_committed) defer_unresident(al);' "$submit"
grep -q 'if (sub_unres) { for (id<MTLAllocation> al in sub_unres) unresident(al); }' "$submit"

# Ensure M4_FLUSH_MID_CB itself never touches sub_retain or sub_unres.
if awk '/#define M4_FLUSH_MID_CB/,/} while \(0\)/' "$submit" | grep -q 'sub_retain\|sub_unres'; then
    echo "FAIL: M4_FLUSH_MID_CB must not release sub_retain/sub_unres" >&2
    exit 1
fi

# Every acc_n = 0 reset in mtl4-cmd-submit.h must have a matching acc_fresh = 0 reset.
acc_n_resets="$(grep -c 'acc_n = 0;' "$submit")"
acc_fresh_resets="$(grep -c 'acc_fresh = 0;' "$submit")"
if [ "$acc_n_resets" -ne "$acc_fresh_resets" ]; then
    echo "FAIL: acc_n = 0 count ($acc_n_resets) != acc_fresh = 0 count ($acc_fresh_resets)" >&2
    exit 1
fi

echo "rt-side: static wiring passed (acc_n resets = $acc_n_resets)"

# The limit the other routes share.
calls() { grep -c "rt_side_break(&[a-z0-9_]*, .*, rt_side())" "$root/bridge/metal/$1" || true; }
[ "$(calls bridge-submit.h)" = 1 ] || { echo "rt-side: the Metal 3 submit builds without asking" >&2; exit 1; }
[ "$(calls mtl4-cmd-submit.h)" = 1 ] || { echo "rt-side: a Metal 4 route builds without asking" >&2; exit 1; }
{
    printf '%s\n' '#include <assert.h>' '#include <stdint.h>' '#include <stdio.h>' 'typedef uint64_t u64;'
    sed -n '/^static int rt_side_limit(/p; /^static int rt_side_break(/,/^}/p' "$root/bridge/metal/bridge-pipelines.h"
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
} > "$tmp/test.c"
cc -Wall -Wextra -Werror "$tmp/test.c" -o "$tmp/test"
grep -q 'rt_side_should_barrier(is_refit, acc_fresh, rt_side_lim)' "$root/bridge/metal/mtl4-cmd-submit.h" \
    || { echo "rt-side: the Metal 4 encoder builds without asking" >&2; exit 1; }
"$tmp/test"
grep -q 'rt_side_should_barrier(is_refit, acc_fresh, rt_side_lim)' "$root/bridge/metal/mtl4-cmd-submit.h" \
    || { echo "rt-side: the Metal 4 encoder builds without asking" >&2; exit 1; }
