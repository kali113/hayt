#!/bin/sh
# SPDX-License-Identifier: GPL-3.0-or-later
# The five Core ML models of AMD Redstone's two networks with made-up weights (bridge/redstone/pruefen/made_up.py), on this Mac: macOS has to compile and open them and to calculate with them, on the
# processor and where it wants to. No file of AMD's.
#   tools/tests/neural-bench.sh [SIZE] [SECONDS]
# On a Mac with a Neural Engine the times are those of the real models, for they have the same layers and sizes, and the numbers are held against the processor's. A machine in the cloud may have none:
# macOS then calculates on its processor without a word, bridge/redstone/neural.sh notices that, and here it only counts that all of it ran. How the pictures look, how long the graphics chip has, and
# whether a title runs better only shows on a real Mac with AMD's file: bridge/redstone/install.sh, and the log of a drive.
set -eu
repo="$(cd "$(dirname "$0")/../.." && pwd)"
size="${1:-1920x1080}"
seconds="${2:-2}"
work="$(mktemp -d "${TMPDIR:-/tmp}/hayt-neural-bench.XXXXXX")"
trap 'rm -r "$work"' EXIT
/usr/bin/python3 -I -B "$repo/bridge/redstone/pruefen/made_up.py" "$work/redstone"
echo "neural-bench: made-up weights, $size, $(sysctl -n machdep.cpu.brand_string), macOS $(sw_vers -productVersion)"
echo "on the processor alone:"
sh "$repo/bridge/redstone/neural.sh" "$work/redstone" --size "$size" --seconds "$seconds" --processor
echo "where macOS wants to:"
code=0
sh "$repo/bridge/redstone/neural.sh" "$work/redstone" --size "$size" --seconds "$seconds" > "$work/said" 2>&1 || code=$?
cat "$work/said"
[ "$code" = 0 ] && { echo "neural-bench: right, on the Neural Engine"; exit 0; }
# It ran, and only the verdict is no.
if grep -q "calculates them on the processor\|only time for" "$work/said"; then
    echo "neural-bench: it all ran, but the Neural Engine was not measured here"
    exit 0
fi
echo "neural-bench: failed" >&2
exit 1
