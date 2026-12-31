//! Optional multi-tier adaptive render-scale control for the FidelityFX path.
//! Supports configurable target FPS and min/max scale bounds across output
//! resolutions (720p, 1080p, 1440p, etc.), keeping backwards-compatible
//! defaults (`58% <-> 50%` @ `30 FPS`, `[1120,624] <-> [960,544]` at 1080p).
//! A resize rebuilds targets, so brief spikes are ignored.
#![cfg_attr(not(windows), allow(dead_code))]

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Off,
    Observe,
    Adaptive,
}

fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("HAYT_FRAME_BUDGET").as_deref() {
        Ok("observe") => Mode::Observe,
        Ok("adaptive") => Mode::Adaptive,
        _ => Mode::Off,
    })
}

pub fn adaptive() -> bool {
    mode() == Mode::Adaptive
}
pub fn enabled() -> bool {
    mode() != Mode::Off
}

/// Round each side to the title's 16-pixel grid (matches `apps/hayt/src/hooks.rs`).
pub fn scaled_side(output: u32, percent: i32) -> u32 {
    (((u64::from(output) * percent.max(0) as u64 + 800) / 1600) * 16) as u32
}

/// Build a descending 1-to-3-tier ladder inside `[min_pct, max_pct]` (clamped to `40..=66`).
fn build_tiers(min_pct: i32, max_pct: i32) -> Vec<i32> {
    let lo = min_pct.clamp(40, 66);
    let hi = max_pct.clamp(lo, 66);
    if lo == hi {
        return vec![hi];
    }
    let span = hi - lo;
    if span >= 12 {
        let mid = lo + span / 2;
        if mid > lo && mid < hi {
            return vec![hi, mid, lo];
        }
    }
    vec![hi, lo]
}

fn parse_env_i32(name: &str) -> Option<i32> {
    std::env::var(name).ok().and_then(|v| v.trim().parse::<i32>().ok())
}

fn parse_env_f64(name: &str) -> Option<f64> {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite())
}

fn configured_target_fps() -> f64 {
    if let Some(fps) = parse_env_f64("HAYT_FRAME_BUDGET_TARGET_FPS") {
        return fps.clamp(15.0, 60.0);
    }
    if let Some(cap) = parse_env_f64("HAYT_FRAME_RATE")
        && (15.0..=60.0).contains(&cap)
    {
        return cap;
    }
    30.0
}

fn configured_bounds(start_percent: i32) -> (i32, i32) {
    let default_max = start_percent.clamp(40, 66);
    let min_pct = parse_env_i32("HAYT_FRAME_BUDGET_MIN_PCT")
        .unwrap_or(50)
        .clamp(40, 66);
    let max_pct = parse_env_i32("HAYT_FRAME_BUDGET_MAX_PCT")
        .unwrap_or(default_max)
        .clamp(min_pct, 66);
    (min_pct, max_pct)
}

#[derive(Debug)]
struct Control {
    output: (u32, u32),
    tiers: Vec<i32>,
    target_fps: f64,
    allocated: Option<usize>,
    target: usize,
    sent: bool,
    streak: u8,
}

impl Default for Control {
    fn default() -> Self {
        Self::new((1920, 1080), vec![58, 50], 30.0)
    }
}

impl Control {
    fn new(output: (u32, u32), tiers: Vec<i32>, target_fps: f64) -> Self {
        debug_assert!(!tiers.is_empty());
        Self {
            output,
            tiers,
            target_fps: target_fps.clamp(15.0, 60.0),
            allocated: None,
            target: 0,
            sent: false,
            streak: 0,
        }
    }

    fn ensure_configured(&mut self, output: (u32, u32), start_percent: i32) {
        if self.allocated.is_some() && self.output == output {
            return;
        }
        if self.output != output {
            self.output = output;
            let (min_pct, max_pct) = configured_bounds(start_percent);
            self.tiers = build_tiers(min_pct, max_pct);
            self.target_fps = configured_target_fps();
            self.allocated = None;
            self.sent = false;
            self.streak = 0;
            // Start at the tier nearest `start_percent`.
            self.target = self
                .tiers
                .iter()
                .enumerate()
                .min_by_key(|(_, p)| (*p - start_percent).abs())
                .map_or(0, |(idx, _)| idx);
        }
    }

    fn tier_dims(&self, idx: usize) -> (u32, u32) {
        let pct = self.tiers[idx];
        (scaled_side(self.output.0, pct), scaled_side(self.output.1, pct))
    }

    fn match_tier_index(&self, input: [u32; 2], output: [u32; 2]) -> Option<usize> {
        if (output[0], output[1]) != self.output {
            return None;
        }
        self.tiers.iter().enumerate().find_map(|(i, _)| {
            let (w, h) = self.tier_dims(i);
            (input == [w, h]).then_some(i)
        })
    }

    // Only the title's target allocator can commit a change. Ordinary size
    // queries feed shader constants and must agree with the live textures.
    fn size(&mut self, allocating: bool) -> (i32, bool) {
        if allocating {
            self.allocated = Some(self.target);
            self.sent = false;
            self.streak = 0;
        }
        let active = self.allocated.unwrap_or(self.target);
        let request = active != self.target && !self.sent;
        self.sent |= request;
        (self.tiers[active], request)
    }

    // Each report covers five seconds. Require actual temporal dispatches at
    // the allocated size. Loading screens and mixed windows break a streak.
    fn update(&mut self, frames: u32, counts: &[u32], gpu_ms: f64, fps: f64) {
        if self.tiers.len() <= 1 || self.allocated != Some(self.target) {
            self.streak = 0;
            return;
        }
        let active = self.target;
        let matched = counts.get(active).copied().unwrap_or(0);
        let other: u32 = counts
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != active)
            .map(|(_, &c)| c)
            .sum();
        let budget_ms = 1000.0 / self.target_fps;
        let (down_ratio, fps_drop) = if self.target_fps <= 25.0 {
            (0.88, 0.5)
        } else {
            (0.98, 0.1)
        };
        let down_pressure = gpu_ms > budget_ms * down_ratio && fps < self.target_fps - fps_drop;
        let up_headroom = gpu_ms > 0.0 && gpu_ms < budget_ms * 0.69 && fps >= self.target_fps - 0.1;
        let can_down = active + 1 < self.tiers.len();
        let can_up = active > 0;
        let (pressure, needed, next) = if can_down && down_pressure {
            (true, 2u8, active + 1)
        } else if can_up && up_headroom {
            (true, 6u8, active - 1)
        } else {
            (false, 0u8, active)
        };
        if !pressure || frames < 30 || other != 0 || matched.abs_diff(frames) > 3 {
            self.streak = 0;
            return;
        }
        self.streak += 1;
        if self.streak >= needed {
            self.target = next;
            self.streak = 0;
            tracing::info!(
                percent = self.tiers[next],
                tier = next,
                tiers = self.tiers.len(),
                target_fps = self.target_fps,
                gpu_ms,
                fps,
                "requesting render target resize"
            );
        }
    }
}

const MAX_TIERS: usize = 3;

static CONTROL: Mutex<Option<Control>> = Mutex::new(None);

fn with_control<R>(f: impl FnOnce(&mut Control) -> R) -> R {
    let mut guard = CONTROL.lock().unwrap_or_else(|e| e.into_inner());
    let ctrl = guard.get_or_insert_with(Control::default);
    f(ctrl)
}

/// Diagnostic: `HAYT_FRAME_BUDGET_TOGGLE=<n>` flips the tier every `n`
/// temporal dispatches, for timing a size change in a fixed scene.
fn toggle() -> u32 {
    static EVERY: OnceLock<u32> = OnceLock::new();
    *EVERY.get_or_init(|| {
        std::env::var("HAYT_FRAME_BUDGET_TOGGLE").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0)
    })
}

/// When the last resize was requested, and when the allocator took it.
static RESIZE: Mutex<Option<(std::time::Instant, Option<std::time::Instant>)>> = Mutex::new(None);

/// Called from the title's size hook on any verified adaptive output resolution.
pub fn adaptive_size(
    output: (u32, u32),
    start_percent: i32,
    allocating: bool,
    request: impl FnOnce(),
) -> i32 {
    let (percent, ask) = with_control(|c| {
        c.ensure_configured(output, start_percent);
        c.size(allocating)
    });
    if ask {
        *RESIZE.lock().unwrap_or_else(|e| e.into_inner()) = Some((std::time::Instant::now(), None));
        request();
    }
    if allocating {
        if let Some(r) = RESIZE.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            r.1 = Some(std::time::Instant::now());
        }
        tracing::info!(percent, width = output.0, height = output.1, "allocating render targets");
    }
    percent
}

/// Backwards-compatible wrapper for the original 1080p balanced hook.
pub fn balanced_size(allocating: bool, request: impl FnOnce()) -> i32 {
    adaptive_size((1920, 1080), 58, allocating, request)
}

static TIER_COUNTS: [AtomicU32; MAX_TIERS] = [const { AtomicU32::new(0) }; MAX_TIERS];
static SEEN: AtomicU32 = AtomicU32::new(0);

pub fn temporal(input: [u32; 2], output: [u32; 2]) {
    if !enabled() {
        return;
    }
    let idx = with_control(|c| c.match_tier_index(input, output));
    let Some(idx) = idx else { return };
    if idx < MAX_TIERS {
        TIER_COUNTS[idx].fetch_add(1, Ordering::Relaxed);
    }
    let every = toggle();
    if every != 0 && adaptive() {
        let n = SEEN.fetch_add(1, Ordering::Relaxed) + 1;
        if n.is_multiple_of(every) {
            with_control(|c| {
                if c.tiers.len() > 1 && c.allocated == Some(c.target) {
                    c.target = (c.target + 1) % c.tiers.len();
                    c.streak = 0;
                    tracing::info!(percent = c.tiers[c.target], n, "forced render target resize");
                }
            });
        }
    }
    let mut resize = RESIZE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((asked, Some(allocated))) = *resize {
        *resize = None;
        tracing::info!(
            since_request_ms = asked.elapsed().as_millis() as u64,
            since_allocation_ms = allocated.elapsed().as_millis() as u64,
            ?input,
            ?output,
            "first temporal dispatch after a resize"
        );
    }
}

#[derive(Default)]
pub struct Budget {
    pub intervals: Vec<u64>,
}
impl Budget {
    pub fn report(&mut self, frames: u32, gpu_ms: f64, fps: f64) {
        let counts: [u32; MAX_TIERS] = std::array::from_fn(|i| TIER_COUNTS[i].swap(0, Ordering::Relaxed));
        let (tier, percent, target_fps) = with_control(|c| {
            if adaptive() {
                c.update(frames, &counts[..c.tiers.len()], gpu_ms, fps);
            }
            (c.allocated.unwrap_or(c.target), c.tiers[c.allocated.unwrap_or(c.target)], c.target_fps)
        });
        self.intervals.sort_unstable();
        let percentile = |p: usize| {
            let rank = (self.intervals.len() * p).div_ceil(100);
            self.intervals
                .get(rank.saturating_sub(1))
                .copied()
                .unwrap_or(0)
                / 1000
        };
        tracing::info!(
            p50_us = percentile(50),
            p95_us = percentile(95),
            p99_us = percentile(99),
            over_40ms = self.intervals.iter().filter(|&&t| t > 40_000_000).count(),
            tier,
            percent,
            target_fps,
            tier0 = counts[0],
            tier1 = counts[1],
            tier2 = counts[2],
            "metal frame budget"
        );
        self.intervals.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ignore_startup_cpu_limits_and_mixed_sizes() {
        let mut c = Control::default();
        for _ in 0..4 {
            c.update(120, &[120, 0], 40., 24.);
        }
        assert_eq!(c.size(true), (58, false));
        for _ in 0..4 {
            c.update(120, &[120, 0], 30., 24.);
        }
        for _ in 0..4 {
            c.update(120, &[119, 1], 40., 24.);
        }
        for _ in 0..4 {
            c.update(150, &[150, 0], 34., 30.);
        }
        assert_eq!(c.size(false), (58, false));
    }

    #[test]
    fn waits_for_matching_passes_and_allocator() {
        let mut c = Control::default();
        c.size(true);
        for _ in 0..3 {
            c.update(125, &[125, 0], 39., 25.);
            c.update(125, &[0, 0], 39., 25.);
            c.update(125, &[125, 0], 28., 25.);
            assert_eq!(c.size(false), (58, false));
        }
        c.update(125, &[125, 0], 39., 25.);
        c.update(125, &[125, 0], 39., 25.);
        assert_eq!(c.size(false), (58, true));
        assert_eq!(c.size(false), (58, false));
        assert_eq!(c.size(true), (50, false));
        for _ in 0..6 {
            c.update(150, &[150, 0], 20., 30.);
        }
        for _ in 0..5 {
            c.update(150, &[0, 150], 20., 30.);
        }
        assert_eq!(c.size(false), (50, false));
        c.update(150, &[0, 150], 20., 30.);
        assert_eq!(c.size(false), (50, true));
        assert_eq!(c.size(true), (58, false));
    }

    #[test]
    fn seven_twenty_three_tier_ladder_and_thermal_steady_target() {
        assert_eq!(build_tiers(44, 58), vec![58, 51, 44]);
        assert_eq!(build_tiers(50, 58), vec![58, 50]);
        assert_eq!(build_tiers(50, 66), vec![66, 58, 50]);
        assert_eq!(build_tiers(50, 50), vec![50]);

        // Match apps/hayt/src/hooks.rs 16-pixel grid rounding.
        assert_eq!((scaled_side(1280, 58), scaled_side(720, 58)), (736, 416));
        assert_eq!((scaled_side(1280, 50), scaled_side(720, 50)), (640, 368));
        assert_eq!((scaled_side(1280, 44), scaled_side(720, 44)), (560, 320));
        assert_eq!((scaled_side(1920, 58), scaled_side(1080, 58)), (1120, 624));
        assert_eq!((scaled_side(1920, 50), scaled_side(1080, 50)), (960, 544));

        // 20 FPS thermal-steady target: budget = 50.0 ms, down > 44.0 ms & < 19.5 FPS, up < 34.5 ms.
        let mut c = Control::new((1280, 720), vec![58, 50, 44], 20.0);
        c.size(true);
        assert_eq!(c.match_tier_index([736, 416], [1280, 720]), Some(0));
        assert_eq!(c.match_tier_index([640, 368], [1280, 720]), Some(1));
        assert_eq!(c.match_tier_index([560, 320], [1280, 720]), Some(2));

        // 45 ms GPU at 19.5 FPS stays at 58% (not below 19.5).
        c.update(90, &[90, 0, 0], 45.0, 19.5);
        c.update(90, &[90, 0, 0], 45.0, 19.5);
        assert_eq!(c.size(false), (58, false));

        // Two hot windows > 44 ms and < 19.5 FPS step 58% -> 50%.
        c.update(85, &[85, 0, 0], 46.0, 18.9);
        c.update(85, &[85, 0, 0], 46.0, 18.9);
        assert_eq!(c.size(false), (58, true));
        assert_eq!(c.size(true), (50, false));

        // Two more step 50% -> 44%.
        c.update(85, &[0, 85, 0], 46.0, 18.5);
        c.update(85, &[0, 85, 0], 46.0, 18.5);
        assert_eq!(c.size(false), (50, true));
        assert_eq!(c.size(true), (44, false));

        // Six cool windows < 34.5 ms and >= 19.9 FPS step 44% -> 50%.
        for _ in 0..6 {
            c.update(100, &[0, 0, 100], 31.0, 20.0);
        }
        assert_eq!(c.size(false), (44, true));
        assert_eq!(c.size(true), (50, false));
    }
}
