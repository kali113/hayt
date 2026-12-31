#!/bin/sh
# Measures Metal's intersector against the stepped ray query on this Mac, then
# checks on its GPU that Hayt's translated intersector finds the same hit as
# its ray query. Never starts a game. Needs Xcode Command Line Tools and Rust.
# A few minutes, most of it the Rust build.
set -eu
cd "$(dirname "$0")/../.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
echo "== Speed (synthetic scene) =="
swiftc -O tools/tests/intersect-bench.swift -o "$tmp/bench"
"$tmp/bench"
echo "== Same answer (translated shaders) =="
if sh tools/tests/air-direct.sh >"$tmp/air.log" 2>&1; then
    grep -E "tier3_ray|SKIP" "$tmp/air.log"
else
    tail -n 25 "$tmp/air.log"
    exit 1
fi
