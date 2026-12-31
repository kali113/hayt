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
swiftc -O tools/macos/intersect-bench.swift -o "$tmp/bench"
"$tmp/bench"
echo "== Same answer (translated shaders) =="
sh tools/tests/air-direct.sh 2>&1 | grep -E "tier3_ray|error|fail|Fatal|SKIP"
