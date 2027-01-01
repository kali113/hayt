#!/bin/sh
# Plain against losslessly compressed private textures on this Mac's GPU (the rule of bridge/metal/plain-textures.h,
# its own copy here): compute-written 3D, read-only 3D and compute-written 2D textures, smooth and noisy contents.
# Makes no use of a title. Run it on a Mac with nothing else running; one to two minutes.
# QUICK=1: a few repetitions, to see that it runs (its times mean nothing). REPS=n, TARGET_MS=x: by hand.
set -e
root=$(cd "$(dirname "$0")/../.." && pwd)
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
clang -fobjc-arc -O2 -Wall -framework Foundation -framework Metal "$root/tools/metal/plain-textures/bench.m" -o "$dir/bench"
"$dir/bench"
