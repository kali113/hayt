#!/bin/sh
# tools/macos/patches-wine12/coreaudio-zz-sleep.patch: the event timer's wait, as the patch has it. A clock that
# jumped (the Mac slept) starts the schedule anew instead of ticking fast until it has caught up. No Wine and no
# game. Any Apple family: no GPU is used.
set -eu
root="$(cd "$(dirname "$0")/../.." && pwd)"
patch="$root/tools/macos/patches-wine12/coreaudio-zz-sleep.patch"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
{
    printf '#include <stdio.h>\ntypedef long long LONGLONG;\n'
    sed -n '/^+static LONGLONG timer_delay/,/^+}/s/^+//p' "$patch"
    cat <<'C'
static int failed;
#define CHECK(c) do { if (!(c)) { printf("FAIL: %s\n", #c); failed = 1; } } while (0)
int main(void)
{
    const LONGLONG period = 100000; /* 10 ms in 100 ns */
    LONGLONG next = period, now;
    /* On time, late by a little, early by a little. */
    CHECK(timer_delay(period, period, &next) == -period && next == 2 * period);
    now = next + period / 4;
    CHECK(timer_delay(now, period, &next) == -(period - period / 4) && next == 3 * period);
    now = next - period / 4;
    CHECK(timer_delay(now, period, &next) == -(period + period / 4) && next == 4 * period);
    /* A sleep of an hour: one ordinary period, and on from there. */
    now = next + 36000000000LL;
    CHECK(timer_delay(now, period, &next) == -period && next == now + period);
    for (int i = 0; i < 100; i++) {
        now += period;
        CHECK(timer_delay(now, period, &next) == -period);
    }
    if (!failed) printf("wine audio timer ok\n");
    return failed;
}
C
} > "$tmp/timer.c"
clang -Wall -O1 -o "$tmp/timer" "$tmp/timer.c"
"$tmp/timer"
