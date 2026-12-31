#!/bin/sh
# Intersector against ray query on a made-up scene, and the same answer on the graphics chip (branch ab/intersector).
# Needs Xcode Command Line Tools and Rust. A few minutes. Never starts the game.
set -eu
d="$HOME/hayt-mac-batch/intersector"
[ -d "$d" ] || git clone -q -b ab/intersector https://github.com/kali113/hayt "$d"
cd "$d" && git pull -q --ff-only && env -u CARGO_TARGET_DIR sh tools/macos/intersect-check.sh
