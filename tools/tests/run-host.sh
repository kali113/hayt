#!/bin/sh
# Unified Tier 3 macOS host regression suite for Hayt.
# Runs ARM64 Metal bridge build, Rust<->Obj-C BridgeConfig ABI parity, CLI config resolver,
# clean-room bench unit tests, Swift launcher unit tests + Xcode SwiftUI type-check, and
# synthetic Metal / host regression tests. No Wine, no title files, no network access.
set -eu

REPO="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO"

TMP="$(mktemp -d "${TMPDIR:-/tmp}/hayt-run-host.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

step() {
    printf '\n==> [tier3] %s\n' "$1"
}

step "Build native hayt host CLI (hayt-cli)"
CARGO_INCREMENTAL=0 cargo build -p hayt-cli
export CLI_BIN="$REPO/target/debug/hayt"

step "Build ARM64 Metal bridge"
sh tools/macos/build-metal-bridge.sh "$TMP/metal-arm64" none
test -f "$TMP/metal-arm64/aarch64-unix/hayt_metal.so"
test -f "$TMP/metal-arm64/arm64-unix/hayt_metal.dylib"
test -f "$TMP/metal-arm64/mast-bridges/hayt-metal/libhayt_metal_mast.dylib"
export BRIDGE_DYLIB="$TMP/metal-arm64/arm64-unix/hayt_metal.dylib"
export BRIDGE_MAST_DYLIB="$TMP/metal-arm64/mast-bridges/hayt-metal/libhayt_metal_mast.dylib"

step "Rust <-> Obj-C BridgeConfig ABI 45 parity"
sh tools/tests/bridge-abi-parity.sh

step "CLI config resolver & doctor --json"
sh tools/tests/config-resolver.sh

PYTHON_BIN=python3
for py in \
    python3 \
    /opt/homebrew/bin/python3.13 \
    /opt/homebrew/bin/python3.12 \
    /opt/homebrew/bin/python3.11 \
    /usr/local/bin/python3.13 \
    /usr/local/bin/python3.12 \
    /usr/local/bin/python3.11; do
    if command -v "$py" >/dev/null 2>&1 && "$py" -c "import tomllib" >/dev/null 2>&1; then
        PYTHON_BIN="$py"
        break
    fi
done

step "Clean-room benchmark suite unit tests"
PYTHONDONTWRITEBYTECODE=1 "$PYTHON_BIN" -m unittest discover -s tools/bench -p "test_*.py" -v

step "Redstone converter self-tests (no AMD file)"
"$PYTHON_BIN" -I -B bridge/redstone/pruefen/test_redstone.py
"$PYTHON_BIN" -I -B bridge/redstone/pruefen/test_neural.py

step "Bailout-safe live smoke harness self-tests"
PYTHONDONTWRITEBYTECODE=1 "$PYTHON_BIN" tools/tests/live-smoke.py --self-test

step "Swift launcher unit test suites (BindingTests, Updates, CommunityTests, Launcher, BenchmarkReportTests, TroubleshootTests)"
swiftc apps/launcher/Bindings.swift tools/tests/BindingTests.swift -o "$TMP/binding-tests"
"$TMP/binding-tests"
swiftc apps/launcher/Update.swift tools/tests/Updates.swift -o "$TMP/update-tests"
"$TMP/update-tests"
swiftc apps/launcher/Bindings.swift apps/launcher/Launch.swift apps/launcher/RunConfig.swift \
    apps/launcher/CommunityModel.swift tools/tests/CommunityTests.swift -o "$TMP/community-tests"
"$TMP/community-tests"
swiftc apps/launcher/Bindings.swift apps/launcher/Launch.swift apps/launcher/RunConfig.swift \
    tools/tests/Launcher.swift -o "$TMP/launcher-tests"
"$TMP/launcher-tests"
swiftc apps/launcher/Bindings.swift apps/launcher/Launch.swift apps/launcher/RunConfig.swift \
    apps/launcher/BenchmarkReport.swift tools/tests/BenchmarkReportTests.swift -o "$TMP/benchmark-report-tests"
"$TMP/benchmark-report-tests"
swiftc apps/launcher/Bindings.swift apps/launcher/Launch.swift apps/launcher/RunConfig.swift \
    apps/launcher/TroubleshootModel.swift tools/tests/TroubleshootTests.swift -o "$TMP/troubleshoot-tests"
"$TMP/troubleshoot-tests"

step "Full 17-file SwiftUI launcher type-check"
if [ -d "/Applications/Xcode.app/Contents/Developer" ]; then
    SWIFTC_CHECK="env DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer xcrun swiftc"
else
    SWIFTC_CHECK="swiftc"
fi
$SWIFTC_CHECK \
    -target arm64-apple-macosx15.0 -typecheck \
    apps/launcher/RunConfig.swift \
    apps/launcher/Launch.swift \
    apps/launcher/Bindings.swift \
    apps/launcher/Controls.swift \
    apps/launcher/Update.swift \
    apps/launcher/Session.swift \
    apps/launcher/Style.swift \
    apps/launcher/SetupGuide.swift \
    apps/launcher/DualSense.swift \
    apps/launcher/Displays.swift \
    apps/launcher/LauncherChrome.swift \
    apps/launcher/App.swift \
    apps/launcher/CommunityModel.swift \
    apps/launcher/Community.swift \
    apps/launcher/BenchmarkReport.swift \
    apps/launcher/TroubleshootModel.swift \
    apps/launcher/Troubleshoot.swift

for test_script in \
    tools/tests/bridge-config-apply.sh \
    tools/tests/window-display-abi.sh \
    tools/tests/fg-scene-latch.sh \
    tools/tests/residency-teardown.sh \
    tools/tests/visual-shot-roundtrip.sh \
    tools/tests/flash-watch.sh \
    tools/tests/present-in-turn.sh \
    tools/tests/fg-presenter.sh \
    tools/tests/fg-pacing.sh \
    tools/tests/point-sample.sh \
    tools/tests/redstone-times.sh \
    tools/tests/mtl4-cmd.sh \
    tools/tests/fg-settle.sh \
    tools/tests/fg-settle-hud.sh \
    tools/tests/fg-sun.sh \
    tools/tests/fg-projection.sh \
    tools/metal/fg-snapshot/run.sh \
    tools/tests/fg-on-step.sh \
    tools/tests/residency-partition.sh \
    tools/tests/fg-spacing.sh \
    tools/tests/fg-thirds.sh \
    tools/tests/fg-size.sh \
    tools/tests/fg-fast-gate.sh \
    tools/tests/temporal-prewarm.sh \
    tools/tests/archive-batch.sh \
    tools/tests/archive-open.sh \
    tools/tests/placed-atomic.sh \
    tools/tests/matmul-dispatch.sh \
    tools/tests/game-app.sh \
    tools/tests/picture-viewport.sh \
    tools/tests/indirect-scratch.sh \
    tools/tests/rt-overlap.sh \
    tools/tests/rt-index-batch.sh \
    tools/tests/rt-lane.sh \
    tools/tests/rt-lane-draw.sh \
    tools/tests/rt-side.sh \
    tools/tests/fg-drawable.sh \
    tools/tests/fg-ui-bindings.sh \
    tools/tests/fg-guard-ui-split.sh \
    tools/tests/fg-ui-split.sh \
    tools/tests/hdr-shadows.sh \
    tools/tests/hud-thermal.sh \
    tools/tests/release-batch.sh \
    tools/tests/thread-qos.sh \
    tools/tests/shadow-backoff.sh \
    tools/tests/tex-census.sh \
    tools/tests/env-switches.sh \
    tools/tests/frame-pace.sh \
    tools/tests/clamp-barrier.sh \
    tools/tests/indirect-compact.sh \
    tools/tests/indirect-budget.sh \
    tools/tests/empty-draws.sh \
    tools/tests/rect-indirect.sh \
    tools/tests/window-look.sh \
    tools/tests/drain-gpu-shared.sh \
    tools/tests/command-errors.sh \
    tools/tests/saves-folder.sh \
    tools/tests/ambient-smooth.sh \
    tools/tests/mfx-calm.sh \
    tools/tests/mfx-drops.sh \
    tools/tests/single-clamp.sh \
    tools/tests/air-direct.sh \
    tools/tests/mtl4-tbdr-polish.sh \
    tools/tests/mast-bridge-abi.sh \
    tools/tests/mast-native-abi.sh \
    tools/tests/hdr-present.sh \
    tools/tests/ambient-hold-cache.sh \
    tools/tests/ambient-far.sh \
    tools/tests/tile-kinds.sh \
    tools/tests/tile-race.sh \
    tools/tests/pass-race.sh \
    tools/tests/lamp-grid.sh \
    tools/tests/slow-note.sh \
    tools/tests/step-marks.sh \
    tools/tests/dualsense-sticks.sh \
    tools/tests/wire-overlay-programs.sh \
    tools/tests/cpu-tier.sh \
    tools/tests/metal-occlusion.sh \
    tools/tests/query-passes.sh \
    tools/tests/character-graph.sh \
    tools/tests/direct-textures.sh \
    tools/tests/barrier-chains.sh \
    tools/tests/slot-room.sh \
    tools/tests/compile-gate.sh \
    tools/tests/compile-retry.sh \
    tools/tests/heap-compact.sh \
    tools/tests/draw-runs.sh \
    tools/tests/redstone-marks.sh \
    tools/tests/depth-bounds.sh \
    tools/tests/icb-plan.sh \
    tools/tests/icb-draws.sh \
    tools/tests/queue-overlap.sh \
    tools/tests/switch-in-play.sh \
    tools/tests/scene-replay.sh \
    tools/tests/heap-translate.sh \
    tools/tests/handoff-gate.sh \
    tools/tests/redstone-net.sh \
    tools/tests/redstone-turn.sh \
    tools/tests/redstone-worker.sh \
    tools/tests/neural-bench.sh \
    tools/tests/redstone-camera.sh \
    tools/tests/redstone-hud.sh \
    tools/tests/sampler-lod-bias.sh \
    tools/tests/sample-lod.sh \
    tools/tests/semantics-metal.sh \
    tools/tests/as-heap.sh \
    tools/tests/arm64ec-mem.sh \
    tools/tests/wine-longjmp-masks.sh \
    tools/tests/wine-audio-timer.sh \
    tools/tests/pgo-build.sh
do
    step "$test_script"
    sh "$test_script"
done

printf '\n==> [tier3] ALL HOST TESTS PASSED\n'
