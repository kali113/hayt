#!/bin/sh
# HAYT_METAL_DRAWABLE_AHEAD=0 against the default on this Mac's display (tools/tests/drawable-bench.m): the bridge's real
# present path in a small window that takes no focus, no title files. Each case runs before, ahead, ahead, before, each
# run a process of its own; the table gives the median of the two runs and, in brackets, the two themselves' range.
# Run it on an idle Mac with the window left uncovered; about 2 minutes. Not a test: it passes no judgement.
#   sh tools/tests/drawable-bench.sh [quick]    quick: only shows that it works, its numbers mean nothing
#   BENCH_SCREEN=<n> picks the display (0: the main one); BENCH_FULL=1 covers the whole screen instead.
set -eu
root="$(cd "$(dirname "$0")/../.." && pwd)"
[ "$(uname -s)" = Darwin ] || { echo "drawable-bench: macOS only"; exit 0; }
os="$(sw_vers -productVersion)"
[ "${os%%.*}" -ge 26 ] || { echo "drawable-bench: needs macOS 26 or newer"; exit 0; }
warm=1.0
measure=3.0
if [ "${1:-}" = quick ]; then warm=0.5; measure=0.7; fi
# The caller's settings would change what is compared.
for v in $(env | sed -n 's/^\(HAYT_[A-Za-z0-9_]*\)=.*/\1/p'); do unset "$v"; done
tmp="$(mktemp -d "${TMPDIR:-/tmp}/hayt-drawable-bench.XXXXXX")"
trap 'rm -rf "$tmp"' EXIT
bridge="$root/bridge/metal"
/usr/bin/clang++ -arch arm64 -std=c++17 -O2 -fobjc-arc -mmacosx-version-min=15.0 \
    -I"$bridge" -x objective-c++ -c "$bridge/redstone-glue.h" -o "$tmp/redstone.o"
/usr/bin/clang -include "$bridge/hayt-family.h" -arch arm64 -mmacosx-version-min=26.0 -O2 -fobjc-arc -Wall \
    -Wno-unused-function -I"$bridge" -I"$root" -iquote "$root/tools/metal/frame-replay" \
    -DWM_USB_AUDIO_TRIAL -DWM_USB_SPEAKER "$bridge/dualsense.m" -x objective-c "$root/tools/tests/drawable-bench.m" \
    -x none "$tmp/redstone.o" -lc++ -framework IOKit -framework CoreAudio -framework GameController \
    -framework CoreHaptics -framework Metal -framework MetalFX -framework QuartzCore -framework Foundation \
    -framework AppKit -framework CoreText -framework IOSurface -o "$tmp/bench"

"$tmp/bench" display > "$tmp/display"
grep '^display:' "$tmp/display"
refresh="$(sed -n 's/^refresh_ms=//p' "$tmp/display")"
# name, CPU ms, GPU ms, jitter
{
    echo "gpu-45fps 3 22 0"
    echo "gpu-80fps 3 12.5 0"
    awk -v r="$refresh" 'BEGIN { printf "near-refresh 2 %.2f 0\nfaster-than-display 1 %.2f 0\n", r * 0.97, r * 0.4 }'
    echo "cpu-bound 20 5 0"
    echo "jitter 3 14 1"
} > "$tmp/cases"
: > "$tmp/results"
while read -r name cpu gpu jitter; do
    for mode in before ahead ahead before; do
        if [ "$mode" = before ]; then set -- env HAYT_METAL_DRAWABLE_AHEAD=0; else set -- env; fi
        # caffeinate: the display must not sleep under it.
        if ! "$@" caffeinate -d -i "$tmp/bench" "$name" "$cpu" "$gpu" "$jitter" "$warm" "$measure" \
                > "$tmp/run" 2> "$tmp/log" </dev/null || ! grep -q '^result ' "$tmp/run"; then
            echo "drawable-bench: $name $mode did not finish:"
            cat "$tmp/run"; tail -20 "$tmp/log"
            exit 1
        fi
        grep '^result ' "$tmp/run" >> "$tmp/results"
        grep -q 'status=ok' "$tmp/run" || echo "drawable-bench: $name $mode: $(sed -n 's/.*status=\([^ ]*\).*/\1/p' "$tmp/run")"
    done
done < "$tmp/cases"

awk '
{
    delete f
    for (i = 2; i <= NF; i++) { split($i, kv, "="); f[kv[1]] = kv[2] }
    key = f["case"] SUBSEP f["mode"]
    if (!(f["case"] in seen)) { seen[f["case"]] = 1; order[++cases] = f["case"] }
    if (f["status"] != "ok") { bad[key] = f["status"]; next }
    n[key]++
    for (k in f) v[key, k, n[key]] = f[k]
}
function cell(key, k,    i, x, lo, hi, sum) {
    lo = 1e30; hi = -1e30
    for (i = 1; i <= n[key]; i++) { x = v[key, k, i] + 0; sum += x; if (x < lo) lo = x; if (x > hi) hi = x }
    return sprintf("%.1f [%.1f-%.1f]", sum / n[key], lo, hi)
}
END {
    m = split("fps:shown a second|block:present() blocks, ms|block95:  95th percentile|limit:waiting for 2 frames in flight, ms|" \
              "sd:frame interval, std. dev. ms|p95:  95th percentile|p99:  99th percentile|lat:frame start to screen, ms|" \
              "lat95:  95th percentile|dropped:frames never shown|skipped:  of them never given a drawable|" \
              "straight:drawn straight|copied:copied late|replaced:replaced by a newer one|gpu:measured GPU time, ms|frames:frames", row, "|")
    for (c = 1; c <= cases; c++) {
        printf "\n%-40s %-22s %s\n", order[c], "before (=0)", "ahead (default)"
        a = order[c] SUBSEP "before"; b = order[c] SUBSEP "ahead"
        if (bad[a] != "" || bad[b] != "") printf "  INVALID, no numbers: %s %s\n", bad[a], bad[b]
        if (!n[a] || !n[b] || bad[a] != "" || bad[b] != "") continue
        for (i = 1; i <= m; i++) { split(row[i], r, ":"); printf "  %-38s %-22s %s\n", r[2], cell(a, r[1]), cell(b, r[1]) }
    }
}' "$tmp/results"
[ "${1:-}" != quick ] || echo "
drawable-bench: quick run: it works; do not use these numbers"
