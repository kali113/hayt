#!/bin/sh
# When the pictures count as suddenly slow (bridge/metal/slow-note.h). Plain C: no Metal, any host.
set -eu
cd "$(dirname "$0")/../.."
work=$(mktemp -d)
trap 'rm -f "$work/test"; rmdir "$work"' EXIT
"${CC:-clang}" -std=c11 -Wall -Werror -DSLOW_NOTE_TEST -Ibridge/metal -x c - -o "$work/test" <<'C'
#undef NDEBUG
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include "slow-note.h"
static struct slow_watch w;
static int run(int n, double ms) { int said = 0; while (n--) said += slow_watch_picture(&w, ms); return said; }
int main(void)
{
    assert(!run(100, 2) && w.n == 0);               // a menu says nothing of the title
    assert(!run(5, 45) && !run(20, 170));          // too few pictures to know what is usual
    w = (struct slow_watch){0};
    assert(!run(60, 45));
    assert(!run(8, 170));                           // slow, but not for 1.5 s yet
    assert(run(1, 170) == 1 && !run(200, 170));     // said once
    assert(!run(3, 45) && run(60, 170) == 1);       // over, and once more
    assert(!run(40, 45));
    for (int i = 0; i < 50; i++) assert(!run(4, 400) && !run(1, 45));       // a hitch now and then
    assert(!run(40, 45) && !run(100, 130));         // slower, but not three times as slow
    assert(!run(40, 20) && !run(100, 95));          // a picture under 100 ms is never slow
    puts("Slow pictures after a GPU error: checks passed");
    return 0;
}
C
"$work/test"
