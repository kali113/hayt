#!/bin/sh
# Unit tests for transitive barrier-wait rules in bridge/metal/barrier-chains.h.
set -eu
root=$(cd "$(dirname "$0")/../.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cat > "$tmp/check.c" <<'C'
#include <assert.h>
#include <stdio.h>
#include <string.h>
typedef unsigned long long u64;
#include "barrier-chains.h"

enum { D = 1, B = 2, A = 4, R = 8, VIS = 256, CHAINED = 1024 };
#define TO(before, after) ((u64)(before) | (u64)(after) << 4)

int main(void)
{
    // dispatch -> render (read) -> dispatch: second dispatch waits for first dispatch.
    barrier_chains_reset();
    assert(barrier_chains(TO(D, R) | VIS) == (TO(D, R) | VIS));
    // A chained record asks only for the added transitive stages (D), not its read-only R.
    assert(barrier_chains(TO(R, D) | CHAINED) == (D | (D << 4) | VIS));
    // Already waited for that dispatch; no extra wait added: no barrier at all.
    assert(barrier_chains(TO(R, D) | CHAINED) == 0);
    // Newer work for render adds a new wait.
    assert(barrier_chains(TO(D, R)) == TO(D, R));
    assert(barrier_chains(TO(R, D) | CHAINED) == (D | (D << 4) | VIS));
    // Multi-hop: accel -> render -> blit.
    barrier_chains_reset();
    assert(barrier_chains(TO(A, R)) == TO(A, R));
    assert(barrier_chains(TO(R, B) | CHAINED) == (A | (B << 4) | VIS));
    // A pure read-to-read record with nothing before it needs no barrier.
    barrier_chains_reset();
    assert(barrier_chains(TO(D, B) | CHAINED) == 0);
    // Bit 9 (ResourceAlias visibility) is never touched.
    barrier_chains_reset();
    assert(barrier_chains(TO(A, R)) == TO(A, R));
    assert((barrier_chains(TO(R, D) | CHAINED) & 512ULL) == 0);
    barrier_chains_reset();
    assert(barrier_chains(TO(D, B) | CHAINED) == 0);
    assert(barrier_chains(TO(B, A) | CHAINED) == 0);
    puts("barrier-chains: PASS");
    return 0;
}
C
clang -Wall -Wextra -Werror -I"$root/bridge/metal" "$tmp/check.c" -o "$tmp/check"
"$tmp/check"
