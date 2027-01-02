#!/bin/sh
set -eu
cd "$(dirname "$0")/../.."
check=$(mktemp "${TMPDIR:-/tmp}/hayt-spacing.XXXXXX")
trap 'rm -f "$check"' EXIT
clang -std=c11 -Wall -Werror -x c -o "$check" - <<'C'
#include <assert.h>
#include "bridge/metal/fg-spacing.h"
int main(void) {
    assert(!spacing_active(0, .037) && !spacing_active(0, .044));
    assert(spacing_active(0, .050) && spacing_active(1, .044));
    assert(!spacing_active(1, .040));
    assert(spacing_active_for(0, .033, 1) && spacing_active_for(0, .016, 1));
    assert(!spacing_active_for(0, .037, 0) && !spacing_active_for(0, .044, 0));
    assert(spacing_active_for(0, .050, 0) && spacing_active_for(1, .044, 0));
    assert(!spacing_active_for(1, .040, 0));
    FGSpacing s = {0};
    assert(spacing_delay(&s, .025, 1) == .025);
    // The display shows frames 8 ms earlier than requested.
    for (int i = 1; i <= 40; ++i) {
        double request = spacing_delay(&s, .025, 0);
        spacing_sample(&s, 1, i, .025, 1, 1 + request - .008);
        assert(fabs(spacing_delay(&s, .025, 0) - request) <= .001001);
    }
    assert(fabs(s.correction - .008) < .0005);
    double saved = s.correction;
    spacing_sample(&s, 1, 3, .025, 1, 1.010);
    spacing_sample(&s, 1, 41, .025, 0, .010);
    spacing_sample(&s, 1, 42, .025, 1, 1.090);
    assert(s.correction == saved);
    assert(spacing_delay(&s, .016, 1) == .016);
    spacing_sample(&s, 1, 43, .025, 1, 1.010);
    assert(s.correction == 0);
    for (int i = 1; i <= 100; i++) spacing_sample(&s, 2, i, .030, 1, 1.001);
    assert(spacing_delay(&s, .030, 0) == .035);
    for (int i = 101; i <= 200; i++) spacing_sample(&s, 2, i, .006, 1, 1.011);
    assert(spacing_delay(&s, .006, 0) == .004);

    // Uninitialized load defaults to 1/30s (does not activate on fixed 60 Hz).
    FGSpacingLoad l = {0};
    assert(fabs(spacing_load_interval(&l) - (1.0 / 30.0)) < 1e-9);
    assert(!spacing_active_for(0, spacing_load_interval(&l), 0));

    // False 15 FPS latch recovery: elevated load decays below 42 ms within 6 frames
    // when elapsed time is dominated by synchronous nextDrawable wait.
    l = (FGSpacingLoad){ .work_ema = 0.055, .gpu_ema = 0.055, .initialized = 1 };
    int active = 1;
    int off_at = -1;
    for (int i = 1; i <= 20; ++i) {
        double load = spacing_load_update(&l, 0.0667, 0.0601, 0.0287);
        active = spacing_active_for(active, load, 0);
        if (!active && off_at < 0) off_at = i;
    }
    assert(off_at > 0 && off_at <= 6 && !active);

    // Genuinely GPU-bound throttling activates and stays on without oscillation.
    spacing_load_reset(&l);
    active = 0;
    int on_at = -1;
    for (int i = 1; i <= 40; ++i) {
        double load = spacing_load_update(&l, 0.075, 0.033, 0.065);
        active = spacing_active_for(active, load, 0);
        if (active && on_at < 0) on_at = i;
        if (on_at > 0) assert(active);
    }
    assert(on_at > 0 && active);

    // Genuinely CPU-bound throttling activates and stays on, then recovers cleanly.
    spacing_load_reset(&l);
    active = 0;
    on_at = -1;
    for (int i = 1; i <= 40; ++i) {
        double load = spacing_load_update(&l, 0.055, 0.005, 0.029);
        active = spacing_active_for(active, load, 0);
        if (active && on_at < 0) on_at = i;
        if (on_at > 0) assert(active);
    }
    assert(on_at > 0 && active);
    for (int i = 1; i <= 30; ++i) {
        double load = spacing_load_update(&l, 0.050, 0.015, 0.028);
        active = spacing_active_for(active, load, 0);
    }
    assert(!active);

    // Async GPU callback bunching (0 ms / 60 ms alternating, true mean 30 ms).
    spacing_load_reset(&l);
    for (int i = 0; i < 40; ++i) {
        double gpu = (i % 2) ? 0.060 : 0.0;
        double load = spacing_load_update(&l, 0.0333, 0.015, gpu);
        assert(load < 0.036);
        assert(!spacing_active_for(0, load, 0));
    }

    // Large frame gap resets elevated load; explicit reset clears it too.
    l = (FGSpacingLoad){ .work_ema = 0.070, .gpu_ema = 0.070, .initialized = 1 };
    assert(spacing_load_update(&l, 0.400, 0.0, 0.200) < 0.042);
    l = (FGSpacingLoad){ .work_ema = 0.070, .gpu_ema = 0.070, .initialized = 1 };
    spacing_load_reset(&l);
    assert(fabs(spacing_load_interval(&l) - (1.0 / 30.0)) < 1e-9);

    // Fallback when GPU counter is unavailable (gpu_s < 0): tracks elapsed time.
    spacing_load_reset(&l);
    active = 0;
    for (int i = 1; i <= 20; ++i) {
        double load = spacing_load_update(&l, 0.060, 0.045, -1.0);
        active = spacing_active_for(active, load, 0);
    }
    assert(active);

    // VRR / high-refresh displays always enable spacing regardless of load.
    spacing_load_reset(&l);
    double fast = spacing_load_update(&l, 0.016, 0.001, 0.010);
    assert(spacing_active_for(0, fast, 1));

    // Async GPU callback bunching under sustained heavy load (47 ms mean, waited_s=48 ms):
    // neither alternating (0, 94 ms) nor bursty (0, 0, 141 ms) callbacks may drop spacing.
    spacing_load_reset(&l);
    active = 0;
    for (int i = 0; i < 20; ++i) {
        spacing_load_update(&l, 0.0667, 0.048, 0.047);
        active = spacing_load_active(&l, active, 0);
    }
    assert(active);
    for (int i = 0; i < 60; ++i) {
        double gpu = (i % 2) ? 0.094 : 0.0;
        spacing_load_update(&l, 0.0667, 0.048, gpu);
        active = spacing_load_active(&l, active, 0);
        assert(active);
    }
    for (int i = 0; i < 60; ++i) {
        double gpu = (i % 3 == 2) ? 0.141 : 0.0;
        spacing_load_update(&l, 0.0667, 0.048, gpu);
        active = spacing_load_active(&l, active, 0);
        assert(active);
    }
    // Recovery from sustained 47 ms GPU load down to 28 ms steady GPU (waited_s=38 ms)
    // cleanly exits spacing within 30 frames and stays off.
    off_at = -1;
    for (int i = 1; i <= 30; ++i) {
        spacing_load_update(&l, 0.050, 0.038, 0.028);
        active = spacing_load_active(&l, active, 0);
        if (!active && off_at < 0) off_at = i;
    }
    assert(off_at > 0 && off_at <= 30 && !active);
}
C
"$check"
echo 'Frame spacing checks passed'
