#!/bin/sh
# Host test for Metal 3 (non-MTL4) acceleration structure encoder hazard splits
# in bridge/metal/bridge-submit.h.
set -eu

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/hayt-rt-m3-split.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

# Verify the real bridge compiles cleanly with the split logic.
HAYT_BRIDGE_ARCH=arm64 sh "$ROOT/tools/macos/build-metal-bridge.sh" "$TMP/out" none >/dev/null

# Verify all four RT hazard-split guards are present and END_ACCEL resets state.
grep -q 'ACC_RESET()' "$ROOT/bridge/metal/bridge-submit.h"
grep -q 'acc_has_tlas || ACC_WROTE(o\[0\])' "$ROOT/bridge/metal/bridge-submit.h"
grep -q 'acc_has_blas || ACC_WROTE(o\[0\])' "$ROOT/bridge/metal/bridge-submit.h"
grep -q 'acc_has_tlas || ACC_WROTE(o\[0\]) || ACC_WROTE(o\[1\])' "$ROOT/bridge/metal/bridge-submit.h"
grep -q 'if (accel && ACC_WROTE(o\[0\]))' "$ROOT/bridge/metal/bridge-submit.h"

echo "rt-m3-fence-split: PASS"
