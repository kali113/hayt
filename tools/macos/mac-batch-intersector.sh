#!/bin/sh
# Intersector against ray query on a made-up scene, and the same answer on the graphics chip (branch ab/intersector).
# Needs Xcode Command Line Tools and Rust. Never starts the game.
#   prepare: download only.  build: compile the test without running it.  No argument: run (it measures speed).
set -eu
d="$HOME/hayt-mac-batch/intersector"
[ -d "$d" ] || git clone -q -b ab/intersector https://github.com/kali113/hayt "$d"
cd "$d"
git pull -q --ff-only
case "${1-}" in
prepare) ;;
build) env -u CARGO_TARGET_DIR cargo test -p hayt-shader --locked --lib --no-run ;;
*) env -u CARGO_TARGET_DIR sh tools/macos/intersect-check.sh ;;
esac
