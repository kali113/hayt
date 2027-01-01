#!/bin/sh
# Which step of a lost submission is named (bridge/metal/step-marks.h). Plain C: no Metal, any host.
set -eu
cd "$(dirname "$0")/../.."
work=$(mktemp -d)
trap 'rm -f "$work/test"; rmdir "$work"' EXIT
"${CC:-clang}" -std=c11 -Wall -Werror -DSTEP_MARKS_TEST -Ibridge/metal -x c - -o "$work/test" <<'C'
#undef NDEBUG
#include <assert.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include "step-marks.h"
int main(void)
{
    struct step_marks m;
    // 1 ms, 5 s, no end, never begun; a mark is 0 or all ones where the GPU wrote none.
    const uint64_t hung[] = { 1000000, 2000000, 2000000, 5002000000, 5002000000, 0, ~0ull, ~0ull };
    step_marks_read(&m, hung, 4, 1.0);
    assert(m.ended == 2 && m.first == 2);
    assert(m.longest[0] == 1 && m.ms[0] == 5000.0 && m.longest[1] == 0 && m.ms[1] == 1.0 && m.longest[2] == -1);
    // All ended: only the long ones, the longest first, and of equal ones the earlier.
    const uint64_t all[] = { 10, 20, 20, 50, 50, 60, 60, 100, 100, 120, 120, 121, 130, 130, 140, 135 };
    step_marks_read(&m, all, 8, 1e6);
    assert(m.ended == 8 && m.first == -1);
    assert(m.longest[0] == 3 && m.longest[1] == 1 && m.longest[2] == 4 && m.longest[3] == 0 && m.ms[3] == 10.0);
    // An end with no begin is an end, but no length.
    const uint64_t half[] = { 0, 9 };
    step_marks_read(&m, half, 1, 1.0);
    assert(m.ended == 1 && m.first == -1 && m.longest[0] == -1);
    step_marks_read(&m, half, 0, 1.0);
    assert(m.ended == 0 && m.first == -1);
    // Marks for a minute after each error, and none before the first.
    static struct step_marks_watch w;
    const uint64_t s = 1000000000ull;
    assert(!step_marks_due(&w, 0, 5 * s));
    assert(step_marks_due(&w, 1, 10 * s) && step_marks_due(&w, 1, 69 * s) && !step_marks_due(&w, 1, 70 * s));
    assert(step_marks_due(&w, 3, 200 * s) && !step_marks_due(&w, 3, 260 * s));
    puts("Steps of a lost submission: checks passed");
    return 0;
}
C
"$work/test"
