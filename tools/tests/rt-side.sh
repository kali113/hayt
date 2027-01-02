#!/bin/sh
# Verify HAYT_M4_RT_SIDE parsing, barrier batching, and Metal 4 mid-CB scratch lifetime wiring.
set -eu
root="$(cd "$(dirname "$0")/../.." && pwd)"
tmp="$(mktemp -d "${TMPDIR:-/tmp}/hayt-rt-side.XXXXXX")"
trap 'rm -f "$tmp/check.c" "$tmp/check"; rmdir "$tmp"' EXIT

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
