#!/bin/sh
# Made-up wave64 programs run as two 32-lane halves against a lane-by-lane
# model of the console (hayt-shader emit::halves_fuzz_tests): races between
# the halves are free of them by the console's rules, so each result is the
# only right one. Skips without an Apple GPU.
#   halves-fuzz.sh [first seed] [seeds]
# HAYT_FUZZ_RUNS: dispatches a case (3). HAYT_FUZZ_DROP: statements to leave
# out, HAYT_FUZZ_SHOW=1: print the programs (with VERBOSE=1).
set -eu
cd "$(dirname "$0")/../.."

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

HAYT_FUZZ_FIRST="${1:-0}" HAYT_FUZZ_COUNT="${2:-60}" HAYT_AIR_DUMP_DIR="$tmp" cargo test -p hayt-shader --locked --lib emit::halves_fuzz_tests::writes_halves_fuzz_cases -- --ignored --exact --nocapture >"$tmp/dump.log" 2>&1 || { cat "$tmp/dump.log"; exit 1; }
[ -z "${VERBOSE:-}" ] || cat "$tmp/dump.log"
! grep "halves-fuzz: PANIC" "$tmp/dump.log"
swiftc -O -o "$tmp/check" tools/tests/halves-fuzz.swift
"$tmp/check" "$tmp" "${HAYT_FUZZ_RUNS:-3}"
