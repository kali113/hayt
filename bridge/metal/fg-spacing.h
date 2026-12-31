// The requested minimum is relative to presentation scheduling. The display
// can show a shorter gap, so correct it using the two actual presentation times.
#pragma once
#include <math.h>

typedef struct {
    double correction;
    unsigned long long epoch, last;
} FGSpacing;

// At higher rates a small adjustment can move a pair across a display
// refresh boundary. Keep stock pacing there, with hysteresis around 22 FPS.
static int spacing_active(int active, double interval)
{
    return interval >= (active ? 0.042 : 0.046);
}

// On VRR or high-refresh (>=115 Hz) displays, closed-loop spacing runs at
// all framerates to prevent 0.35x hold sawtooth without 60 Hz tick snapping.
// On fixed low-refresh displays, keep stock pacing above ~22 FPS.
static int spacing_active_for(int active, double interval, int vrr_or_high_hz)
{
    return vrr_or_high_hz ? 1 : spacing_active(active, interval);
}

static void spacing_sample(FGSpacing *s, unsigned long long epoch, unsigned long long frame,
                           double target, double generated, double real)
{
    double gap = real - generated;
    if (epoch != s->epoch || frame <= s->last || !(generated > 0 && gap > 0 && gap < 2 * target)) return;
    s->last = frame;
    // Limit changes to one millisecond per pair, and never add more
    // than half the desired gap or 10 ms. Ignore sub-millisecond jitter.
    double error = target - gap;
    if (fabs(error) < 0.0005) return;
    double step = fmax(-0.001, fmin(0.001, error * 0.2));
    s->correction = fmax(-0.004, fmin(fmin(0.010, target * 0.5), s->correction + step));
}

static double spacing_delay(FGSpacing *s, double target, int reset)
{
    if (reset) *s = (FGSpacing){ .epoch = s->epoch + 1 };
    return fmax(0.004, fmin(0.035, target + s->correction));
}

// Tracks unspaced per-frame render load (CPU work outside synchronous
// nextDrawable wait, and GPU busy time averaged over a 16-frame window)
// so low-FPS spacing on fixed low-refresh displays cannot latch onto its
// own 60 Hz presentation hold, and async GPU callback bunching cannot
// cause false exits during sustained heavy load.
enum { FG_SPACING_GPU_WIN = 16, FG_SPACING_OFF_HOLD = 8 };

typedef struct {
    double work_ema;
    double gpu_ema;
    double gpu_ring[FG_SPACING_GPU_WIN];
    double gpu_sum;
    int gpu_pos;
    int gpu_count;
    int off_streak;
    int initialized;
} FGSpacingLoad;

static void spacing_load_reset(FGSpacingLoad *l)
{
    for (int i = 0; i < FG_SPACING_GPU_WIN; i++) l->gpu_ring[i] = 0.0;
    l->gpu_sum = 0.0;
    l->gpu_pos = 0;
    l->gpu_count = 0;
    l->off_streak = 0;
    l->work_ema = 1.0 / 30.0;
    l->gpu_ema = 1.0 / 30.0;
    l->initialized = 1;
}

static double spacing_load_interval(const FGSpacingLoad *l)
{
    if (!l->initialized) return 1.0 / 30.0;
    return fmax(l->work_ema, l->gpu_ema);
}

// Feed one frame's wall-clock elapsed time, synchronous nextDrawable wait,
// and GPU busy delta (pass gpu_s < 0 when GPU timing is unavailable).
static double spacing_load_update(FGSpacingLoad *l, double elapsed_s, double waited_s, double gpu_s)
{
    if (!l->initialized || elapsed_s > 0.25) {
        spacing_load_reset(l);
        return spacing_load_interval(l);
    }
    double work_s = fmax(0.0, elapsed_s - fmax(0.0, waited_s));
    double clamped_work = fmax(0.004, fmin(0.125, work_s));
    l->work_ema = 0.85 * l->work_ema + 0.15 * clamped_work;
    if (gpu_s >= 0.0) {
        double clamped_gpu = fmin(0.250, gpu_s);
        if (l->gpu_count == FG_SPACING_GPU_WIN) l->gpu_sum -= l->gpu_ring[l->gpu_pos];
        else l->gpu_count++;
        l->gpu_ring[l->gpu_pos] = clamped_gpu;
        l->gpu_sum += clamped_gpu;
        l->gpu_pos = (l->gpu_pos + 1) % FG_SPACING_GPU_WIN;
        double win_avg = l->gpu_sum / (double)l->gpu_count;
        double w = (double)l->gpu_count / (double)FG_SPACING_GPU_WIN;
        l->gpu_ema = (1.0 - w) * (1.0 / 30.0) + w * win_avg;
    } else {
        double clamped_e = fmax(0.008, fmin(0.125, elapsed_s));
        l->gpu_ema = 0.85 * l->gpu_ema + 0.15 * clamped_e;
    }
    return spacing_load_interval(l);
}

static int spacing_load_active(FGSpacingLoad *l, int active, int vrr_or_high_hz)
{
    if (vrr_or_high_hz) {
        l->off_streak = 0;
        return 1;
    }
    double interval = spacing_load_interval(l);
    if (!active) {
        l->off_streak = 0;
        return spacing_active(0, interval);
    }
    if (spacing_active(1, interval)) {
        l->off_streak = 0;
        return 1;
    }
    if (++l->off_streak >= FG_SPACING_OFF_HOLD) {
        l->off_streak = 0;
        return 0;
    }
    return 1;
}
