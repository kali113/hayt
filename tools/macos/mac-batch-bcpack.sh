#!/bin/bash
# Measures: speed of the new NEON texture unpacking against the published decoder, after its tests (made-up data).
# Branch: kali113/hayt ab/bcpack-neon (7ba2251), cloned by this script. Needs git, curl, rustup.
# Also times the NEON changed-byte compare (ab/arm-fast-paths, ccbc66f) against ab/everything.
# Also times how fast the processor untiles textures (ab/everything).
# Takes about 10 minutes (estimate). Never starts the game, asks nothing.
set -euo pipefail
DIR="$HOME/hayt-mac-batch/bcpack"
OUT="$DIR/result.txt"
mkdir -p "$DIR" && cd "$DIR"
[ -d hayt ] || git clone -q --depth 1 --branch ab/bcpack-neon https://github.com/kali113/hayt hayt
git -C hayt pull -q --ff-only || true
[ -d fast-bcpack-0.2.0 ] || curl -sSfL https://static.crates.io/crates/fast-bcpack/fast-bcpack-0.2.0.crate | tar xz
export RUSTUP_TOOLCHAIN=1.98.1
{
  sysctl -n machdep.cpu.brand_string 2>/dev/null || uname -m
  echo "== tests (NEON)"
  (cd hayt/third-party/fast-bcpack && CARGO_TARGET_DIR="$DIR/target-neon" cargo test --release 2>&1 | grep -E "test result|FAILED|^error")
  echo "== speed with NEON"
  (cd hayt/third-party/fast-bcpack && CARGO_TARGET_DIR="$DIR/target-neon" cargo run -q --release --example synth_bench)
  echo "== speed of the published 0.2.0"
  (cd fast-bcpack-0.2.0 && CARGO_TARGET_DIR="$DIR/target-old" cargo run -q --release --example synth_bench)
  for branch in ab/arm-fast-paths ab/everything; do
    echo "== changed-byte compare on $branch"
    copy="fast-${branch#ab/}"
    [ -d "$copy" ] || git clone -q --depth 1 --branch "$branch" https://github.com/kali113/hayt "$copy"
    (cd "$copy" && CARGO_TARGET_DIR="$DIR/target-compare" cargo test --release -p hayt-formats --lib changed_runs -- --include-ignored --nocapture 2>&1 | grep -vE "^ *(Compiling|Downloaded|Downloading|Updating|Locking)")
  done
  echo "== texture untiling on the processor (ab/everything)"
  (cd fast-everything && CARGO_TARGET_DIR="$DIR/target-compare" cargo test --release -p hayt-formats --lib detile_throughput -- --ignored --nocapture 2>&1 | grep -E "MB/s|FAILED|^error")
} | tee "$OUT"
echo "Done. Result: $OUT"
