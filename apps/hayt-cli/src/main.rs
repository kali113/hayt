//! `hayt`: unified native macOS host CLI for Hayt.
//!
//! Replaces sprawling shell launchers with a single typed front end backed by
//! `hayt_core::run_config`:
//! - `hayt run`: resolve profile/hardware policy, print `hayt-run:` manifest, launch ARM64 Wine
//! - `hayt config`: inspect effective config (`text|env|toml|json`), explain provenance, list profiles
//! - `hayt prewarm`: offline shader + Metal archive prebuild for a profile
//! - `hayt doctor`: host environment, ARM64 Wine/SDK/bridge, Low Power Mode, and Chromium checks
//! - `hayt perf-trace`: collect macOS's own Metal performance trace after a slow run
//! - `hayt bench`: clean-room `scenario.jsonl` benchmark runner, scorer, visual comparator, flicker check, and A/B harness
//! - `hayt test`: run Tier 1/2/3 regression test suites

mod boot_restart;

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;
use std::io::{IsTerminal, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand, ValueEnum};
use hayt_core::diagnose::{
    ActiveSnapSession, HostHealthSnapshot, SnapSessionSummary, SymptomCategory, WorkaroundsFile,
    analyze_session, default_active_snap_session_path, default_snaps_root,
    default_workarounds_path, github_issue_url, load_workarounds, parse_session_log,
    render_clean_room_issue, save_active_snap_session, save_workarounds, scan_latest_snap_session,
    trigger_flash_watch, trigger_snap_burst,
};
use hayt_core::ensure_outside_repo;
use hayt_core::run_config::{
    HostCaps, ResolveInput, ResolvedConfig, SafeMode, WineRuntime, collect_process_env,
    list_profiles, load_profile, parse_settings_ini, registry_spec, resolve,
    wine_loader_sdk_major, wine_loader_supports_crossarch,
};

#[derive(Parser)]
#[command(
    name = "hayt",
    version,
    about = "Native Apple Silicon ARM64/Metal compatibility layer CLI"
)]
struct Cli {
    #[command(subcommand)]
    command: TopCommand,
}

#[allow(clippy::large_enum_variant)]
#[derive(Subcommand)]
enum TopCommand {
    /// Launch a title under Native ARM64 Wine using a declarative profile & hardware policy.
    Run {
        /// Path to the title executable (macOS path or Wine Z:\ path).
        exe: PathBuf,
        /// Declarative profile name under profiles/*.toml or path to a TOML profile.
        #[arg(long, default_value = "default")]
        profile: String,
        /// Override output resolution (e.g. 1920x1080, 2560x1440, 3840x2160).
        #[arg(long)]
        output: Option<String>,
        /// Lighting / ray tracing mode: off, compute, hw.
        #[arg(long)]
        rays: Option<String>,
        /// Frame generation mode: on (metalfx), redstone, redstone/auto, redstone/3x, redstone/4x, or off.
        #[arg(long)]
        fg: Option<String>,
        /// Redstone frame generation multiplier: 2, 3, 4, or auto (also accepts 2x, 3x, 4x; auto adapts 1-3x to match display Hz).
        #[arg(long)]
        fg_multiplier: Option<String>,
        /// Redstone Apple Neural Engine offload mode: off, on, force, or worker.
        #[arg(long)]
        fg_ane: Option<String>,
        /// Low-latency 6-DOF Redstone frame extrapolation (0-frame holdback, experimental): on or off.
        #[arg(long)]
        fg_extrapolate: Option<String>,
        /// Target displayed frame-rate cap (10-240, uncapped, or off). Hayt coordinates frame generation automatically.
        #[arg(long, alias = "fps-cap")]
        fps: Option<String>,
        /// HDR10 toggle: on or off.
        #[arg(long)]
        hdr: Option<String>,
        /// Runtime / translator: crossarch, fex, or mast.
        #[arg(long)]
        runtime: Option<String>,
        /// Launch through a macOS app bundle to trigger macOS Game Mode (HAYT_APP=1).
        #[arg(long)]
        app: bool,
        /// Explicit KEY=VAL environment overrides (repeatable).
        #[arg(long = "set", value_name = "KEY=VAL")]
        overrides: Vec<String>,
        /// Permit an unregistered opt-in HAYT_* variable under --strict (repeatable).
        #[arg(long = "allow-var", value_name = "KEY")]
        allow_vars: Vec<String>,
        /// Fail on unknown variables or config conflicts.
        #[arg(long)]
        strict: bool,
        /// Print the resolved manifest and command without executing Wine.
        #[arg(long)]
        dry_run: bool,
        /// Skip automatic Cargo runtime and Metal bridge rebuilds.
        #[arg(long)]
        no_build: bool,
        /// Skip automatic offline shader prewarm before launch (sets HAYT_PREWARM=0).
        #[arg(long)]
        no_prewarm: bool,
        /// Launch in pure native FPS benchmark mode (FG off, stats enabled, 100 ms hitch threshold).
        #[arg(long)]
        benchmark: bool,
        /// Skip rolling session log capture and post-session MetalWatch summary.
        #[arg(long)]
        no_report: bool,
        /// Fast Safe Mode: revert active soaking runtime defaults without rebuilding shaders.
        #[arg(long)]
        safe: bool,
        /// Full Safe Mode: also revert Metal 4 and shader-compiler optimizations (rebuilds shaders).
        #[arg(long)]
        safe_full: bool,
        /// Test without the Metal shader/pipeline cache in an isolated temp folder (asks confirmation).
        #[arg(long)]
        reset_cache: bool,
        /// Confirm destructive or slow-recompile prompts non-interactively (e.g. --reset-cache, --safe-full).
        #[arg(short = 'y', long)]
        yes: bool,
        /// Ignore persistent saved workarounds from workarounds.toml for this launch.
        #[arg(long)]
        no_workarounds: bool,
        /// Arm zero-overhead local visual burst capture (trigger via `hayt snap`).
        #[arg(long)]
        snap: bool,
        /// Optional log file path for session output.
        #[arg(long)]
        log: Option<PathBuf>,
        /// Optional path to F10 settings.ini.
        #[arg(long)]
        settings_ini: Option<PathBuf>,
        /// Extra arguments forwarded verbatim to the title after `--`.
        #[arg(last = true)]
        title_args: Vec<String>,
    },

    /// Inspect effective run configuration, simulate hosts, or list declarative profiles.
    Config {
        #[command(subcommand)]
        sub: Option<ConfigSub>,
        /// Resolve and print the effective configuration.
        #[arg(long)]
        effective: bool,
        /// Profile name under profiles/*.toml or explicit path.
        #[arg(long, default_value = "default")]
        profile: String,
        /// Simulate a host (e.g. gpu=apple9,ram=16,macos=26,runtime=crossarch,fsr4=0).
        #[arg(long)]
        host: Option<String>,
        /// Optional path to F10 settings.ini.
        #[arg(long)]
        settings_ini: Option<PathBuf>,
        /// Output format.
        #[arg(long, value_enum, default_value_t = ConfigFormat::Text)]
        format: ConfigFormat,
        /// Annotate each setting with its precedence layer provenance.
        #[arg(long)]
        explain: bool,
        /// Fail with non-zero exit if any unknown variable or conflict is present.
        #[arg(long)]
        strict: bool,
        /// Permit an unregistered opt-in HAYT_* variable under --strict (repeatable).
        #[arg(long = "allow-var", value_name = "KEY")]
        allow_vars: Vec<String>,
        /// Explicit KEY=VAL overrides (repeatable).
        #[arg(long = "set", value_name = "KEY=VAL")]
        overrides: Vec<String>,
        /// Preview Fast Safe Mode effective configuration.
        #[arg(long)]
        safe: bool,
        /// Preview Full Safe Mode effective configuration.
        #[arg(long)]
        safe_full: bool,
        /// Ignore saved workarounds from workarounds.toml when resolving.
        #[arg(long)]
        no_workarounds: bool,
    },

    /// Prebuild translated shaders and Metal binary archives ahead of gameplay.
    Prewarm {
        /// Path to the title executable.
        exe: PathBuf,
        /// Declarative profile name under profiles/*.toml.
        #[arg(long, default_value = "default")]
        profile: String,
        /// Prewarm mode (`auto`, `only`, `recent`, `pipelines`, `all`).
        #[arg(long, default_value = "pipelines")]
        mode: String,
        /// Check whether the cache is already warm without opening Metal or building.
        /// Prints JSON on stdout and exits 0 if warm or 3 if cold.
        #[arg(long)]
        check: bool,
        /// Worker thread count forwarded to `hayt-rt translate --jobs`.
        #[arg(long)]
        jobs: Option<usize>,
        /// Runtime / translator: crossarch, fex, or mast.
        #[arg(long)]
        runtime: Option<String>,
        /// Simulate a host (e.g. gpu=apple10,ram=16,runtime=mast).
        #[arg(long)]
        host: Option<String>,
        /// Explicit KEY=VAL environment overrides (repeatable).
        #[arg(long = "set", value_name = "KEY=VAL")]
        overrides: Vec<String>,
        /// Skip automatic Cargo runtime and Metal bridge rebuilds.
        #[arg(long)]
        no_build: bool,
        /// Rebuild existing cached entries.
        #[arg(long)]
        force: bool,
        /// Prebuild compute pipelines only.
        #[arg(long)]
        compute_only: bool,
        /// Print the resolved prewarm plan without executing.
        #[arg(long)]
        dry_run: bool,
    },

    /// Install or upgrade a local component (`fsr4`, `redstone`, or `mast`).
    Install {
        /// Component to install or upgrade: `fsr4`, `redstone`, or `mast`.
        component: String,
        /// Print the installer script path without executing it.
        #[arg(long)]
        dry_run: bool,
    },

    /// Check Apple Silicon host, ARM64 Wine, SDK, Metal bridge, Low Power Mode, and Chromium contention.
    Doctor {
        /// Emit machine-readable JSON output.
        #[arg(long)]
        json: bool,
    },

    /// Analyze a session log, fold host health checks, suggest surgical fixes, or draft a clean-room issue.
    Diagnose {
        /// Optional path to a session log (defaults to ~/.cache/hayt/last-session.log).
        log: Option<PathBuf>,
        /// Profile context used when filtering candidates.
        #[arg(long, default_value = "default")]
        profile: String,
        /// Simulate a host (e.g. gpu=apple7,ram=16,macos=27,runtime=mast).
        #[arg(long)]
        host: Option<String>,
        /// Explicit KEY=VAL overrides to evaluate (repeatable).
        #[arg(long = "set", value_name = "KEY=VAL")]
        overrides: Vec<String>,
        /// Filter and rank visual/gameplay troubleshooting candidates by symptom:
        /// water, flicker, fg, stutter, crash, or memory.
        #[arg(long)]
        symptom: Option<String>,
        /// Emit machine-readable JSON output (used by the SwiftUI Launcher).
        #[arg(long)]
        json: bool,
        /// Print a clean-room, text-only GitHub issue draft and pre-filled URL.
        #[arg(long)]
        issue: bool,
        /// Open the pre-filled clean-room GitHub issue URL in the default browser.
        #[arg(long)]
        open_issue: bool,
        /// Record a confirmed workaround (e.g. HAYT_METAL_CANONICAL_SPANS=0) in the issue draft.
        #[arg(long, value_name = "KEY=VAL")]
        confirmed_workaround: Option<String>,
        /// Inspect local visual snap bursts and include numeric temporal flicker checks.
        #[arg(long)]
        snaps: bool,
        /// Ignore saved workarounds from workarounds.toml during diagnosis.
        #[arg(long)]
        no_workarounds: bool,
        /// Optional exit code from the session process (used by Launcher post-exit triage).
        #[arg(long)]
        exit_code: Option<i32>,
    },

    /// Trigger a local visual burst capture in a running `hayt run --snap` session.
    Snap {
        /// Number of consecutive frames to capture (1..=16).
        #[arg(long, default_value_t = 6)]
        frames: u32,
        /// Frame stride between captured frames (1..=60).
        #[arg(long, default_value_t = 1)]
        stride: u32,
        /// Optional burst label (defaults to snap-01, snap-02, ...).
        #[arg(long)]
        label: Option<String>,
        /// Instead of a burst: watch for things that flash or go black for 1 to 3 pictures and save the
        /// pictures around each, for this many minutes (5 without a number, at most 60; 0 ends it).
        /// Judges only while the camera is still or slow, and not with HDR.
        #[arg(
            long,
            value_name = "MINUTES",
            num_args = 0..=1,
            default_missing_value = "5",
            value_parser = clap::value_parser!(u32).range(0..=60),
            conflicts_with_all = ["frames", "stride", "label", "json"]
        )]
        watch: Option<u32>,
        /// Emit machine-readable JSON output.
        #[arg(long)]
        json: bool,
    },

    /// Collect macOS's own Metal performance trace after a slow run (macOS 27+).
    ///
    /// macOS records these metrics all the time, so run this after the slow run, not before it.
    /// The trace covers every Metal app of that time, stays on this Mac and is never uploaded.
    PerfTrace {
        /// How many hours to look back.
        #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..=168))]
        hours: u32,
        /// Folder for the trace (defaults to ~/.cache/hayt/perf-traces, beside the session log).
        #[arg(long)]
        out: Option<PathBuf>,
    },

    /// Manage shared persistent local troubleshooting workarounds (`workarounds.toml`).
    Workaround {
        #[command(subcommand)]
        sub: WorkaroundSub,
    },

    /// Manage local shader and Metal pipeline caches (with confirmation before reset).
    Cache {
        #[command(subcommand)]
        sub: CacheSub,
    },

    /// Inspect or clean up reclaimable one-time Wine/FEX/Rust build intermediates.
    Clean {
        /// Delete matching items (default is dry-run preview).
        #[arg(long)]
        apply: bool,
        /// Emit machine-readable JSON output (used by the SwiftUI Launcher).
        #[arg(long)]
        json: bool,
        /// Include Cargo compiler intermediates (preserves final release binaries).
        #[arg(long)]
        cargo: bool,
        /// Also remove the optional ARM64 Wine toolchain & runtime (preserves Mast and saves/prefixes).
        #[arg(long)]
        wine_runtime: bool,
        /// Clean both Wine/FEX build dirs and Cargo compiler intermediates (default when --apply has no scope flags).
        #[arg(long)]
        all_build: bool,
    },

    /// Clean-room standardized benchmarking, visual A/B, and temporal flicker checks.
    Bench {
        /// Subcommand: run, ab, score, report, compare, flicker.
        subcommand: String,
        /// Arguments forwarded directly to tools/bench/<subcommand>.py.
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },

    /// Run Hayt regression test tiers (Tier 1 static/unit, Tier 2 matrix/shader, Tier 3 macOS/Metal).
    Test {
        #[arg(long)]
        tier1: bool,
        #[arg(long)]
        tier2: bool,
        #[arg(long)]
        tier3: bool,
        #[arg(long)]
        all: bool,
    },
}

#[derive(Subcommand)]
enum ConfigSub {
    /// List available declarative profiles in profiles/*.toml.
    Profiles,
}

#[derive(Subcommand)]
enum WorkaroundSub {
    /// List active saved workarounds and last-known-good state.
    List {
        /// Emit machine-readable JSON output.
        #[arg(long)]
        json: bool,
    },
    /// Save a confirmed workaround (`KEY=VAL`) for both CLI and Launcher launches.
    Add {
        /// Override pair (`KEY=VAL`, must be a registered HAYT_* switch).
        pair: String,
        /// Optional human note describing what this workaround fixed.
        #[arg(long, default_value = "")]
        reason: String,
    },
    /// Remove a saved workaround by key.
    Remove {
        /// Switch key to remove (e.g. HAYT_METAL_CANONICAL_SPANS).
        key: String,
    },
    /// Clear all saved workarounds (asks confirmation unless --yes).
    Clear {
        /// Confirm clearing all workarounds non-interactively.
        #[arg(short = 'y', long)]
        yes: bool,
    },
}

#[derive(Subcommand)]
enum CacheSub {
    /// Reset local translated shader and Metal pipeline caches (asks confirmation unless --yes).
    Reset {
        /// Confirm cache deletion non-interactively.
        #[arg(short = 'y', long)]
        yes: bool,
        /// Optional cache directory override (defaults to HAYT_CACHE_DIR or ~/.cache/hayt/cache).
        #[arg(long)]
        dir: Option<PathBuf>,
        /// Show what would be removed without deleting anything.
        #[arg(long)]
        dry_run: bool,
    },
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum ConfigFormat {
    Text,
    Env,
    Toml,
    Json,
}

fn find_repo_root() -> Result<PathBuf> {
    if let Ok(env_root) = std::env::var("HAYT_REPO_ROOT") {
        let p = PathBuf::from(env_root);
        if p.join(".hayt-root").is_file() {
            return Ok(p);
        }
    }
    let mut cur = std::env::current_dir().context("reading current directory")?;
    loop {
        if cur.join(".hayt-root").is_file() {
            return Ok(cur);
        }
        if !cur.pop() {
            break;
        }
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(mut dir) = exe.parent().map(Path::to_path_buf)
    {
        loop {
            if dir.join(".hayt-root").is_file() {
                return Ok(dir);
            }
            if !dir.pop() {
                break;
            }
        }
    }
    bail!("could not locate repository root (.hayt-root); run inside a Hayt checkout or set HAYT_REPO_ROOT")
}

fn parse_kv_overrides(pairs: &[String]) -> Result<BTreeMap<String, String>> {
    let mut map = BTreeMap::new();
    for item in pairs {
        let Some((k, v)) = item.split_once('=') else {
            bail!("invalid --set '{item}' (expected KEY=VAL)");
        };
        map.insert(k.trim().to_owned(), v.trim().to_owned());
    }
    Ok(map)
}

fn parse_on_off(flag: &str, raw: &str) -> Result<&'static str> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "on" | "true" | "yes" => Ok("1"),
        "0" | "off" | "false" | "no" => Ok("0"),
        other => bail!("invalid --{flag} '{other}' (expected on or off)"),
    }
}

fn parse_fg_flag(raw: &str) -> Result<(&'static str, Option<&'static str>)> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "0" | "off" | "false" | "no" => Ok(("0", None)),
        "1" | "on" | "true" | "yes" | "metalfx" => Ok(("1", None)),
        "redstone" => Ok(("redstone", None)),
        "redstone/auto" => Ok(("redstone", Some("auto"))),
        "redstone/2" | "redstone/2x" => Ok(("redstone", Some("2"))),
        "redstone/3" | "redstone/3x" => Ok(("redstone", Some("3"))),
        "redstone/4" | "redstone/4x" => Ok(("redstone", Some("4"))),
        other => bail!(
            "invalid --fg '{other}' (expected on, metalfx, redstone, redstone/auto, redstone/2x, redstone/3x, redstone/4x, or off)"
        ),
    }
}

fn parse_fg_multiplier_flag(raw: &str) -> Result<&'static str> {
    let lower = raw.trim().to_ascii_lowercase();
    match lower.strip_suffix('x').unwrap_or(&lower) {
        "2" => Ok("2"),
        "3" => Ok("3"),
        "4" => Ok("4"),
        "auto" => Ok("auto"),
        _ => bail!("invalid --fg-multiplier '{raw}' (expected 2, 3, 4, or auto)"),
    }
}

fn parse_fg_ane_flag(raw: &str) -> Result<&'static str> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "0" | "off" | "false" => Ok("0"),
        "1" | "on" | "true" => Ok("1"),
        "2" | "force" => Ok("2"),
        "3" | "worker" => Ok("3"),
        other => bail!("invalid --fg-ane '{other}' (expected off, on, force, or worker)"),
    }
}

fn parse_fps_cap_flag(raw: &str) -> Result<String> {
    let trimmed = raw.trim();
    let lower = trimmed.to_ascii_lowercase();
    if matches!(lower.as_str(), "0" | "off" | "none" | "false" | "default") {
        return Ok("0".to_owned());
    }
    if lower == "uncapped" {
        return Ok("uncapped".to_owned());
    }
    match trimmed.parse::<u32>() {
        Ok(v) if (10..=240).contains(&v) => Ok(v.to_string()),
        _ => bail!("invalid --fps '{trimmed}' (expected 10..=240, uncapped, or off)"),
    }
}

#[allow(clippy::too_many_arguments)]
fn resolve_cli_config(
    repo_root: &Path,
    profile_name: &str,
    host_override: Option<&str>,
    settings_ini_path: Option<&Path>,
    cli_overrides: BTreeMap<String, String>,
    allow_vars: &[String],
    include_process_env: bool,
) -> Result<ResolvedConfig> {
    resolve_cli_config_with(
        repo_root,
        profile_name,
        host_override,
        settings_ini_path,
        cli_overrides,
        allow_vars,
        include_process_env,
        SafeMode::Off,
        false,
    )
}

fn load_active_workarounds(
    use_workarounds: bool,
    host_override: Option<&str>,
) -> WorkaroundsFile {
    if !use_workarounds || std::env::var("HAYT_NO_WORKAROUNDS").as_deref() == Ok("1") {
        return WorkaroundsFile::default();
    }
    // Keep `--host` simulations hermetic unless `HAYT_WORKAROUNDS_FILE` is explicitly set.
    let explicit_file = std::env::var_os("HAYT_WORKAROUNDS_FILE").is_some_and(|v| !v.is_empty());
    if host_override.is_some() && !explicit_file {
        return WorkaroundsFile::default();
    }
    let Some(path) = default_workarounds_path() else {
        return WorkaroundsFile::default();
    };
    load_workarounds(&path).unwrap_or_default()
}

#[allow(clippy::too_many_arguments)]
fn resolve_cli_config_with(
    repo_root: &Path,
    profile_name: &str,
    host_override: Option<&str>,
    settings_ini_path: Option<&Path>,
    cli_overrides: BTreeMap<String, String>,
    allow_vars: &[String],
    include_process_env: bool,
    safe_mode: SafeMode,
    use_workarounds: bool,
) -> Result<ResolvedConfig> {
    let mut host = HostCaps::detect(repo_root, None);
    let host_sets_runtime = host_override.is_some_and(|spec| {
        spec.split(',').any(|part| {
            part.split_once('=').is_some_and(|(k, _)| {
                matches!(
                    k.trim().to_ascii_lowercase().as_str(),
                    "runtime" | "rt" | "translator"
                )
            })
        })
    });
    if let Some(spec) = host_override {
        host = HostCaps::parse_override(spec, &host)?;
    }
    if !host_sets_runtime
        && let Some(raw) = cli_overrides.get("HAYT_ARM64_TRANSLATOR")
        && let Ok(parsed) = WineRuntime::parse(raw)
    {
        host.runtime = parsed;
    }
    let profile_file = if profile_name.is_empty() {
        None
    } else {
        Some(load_profile(repo_root, profile_name)?)
    };
    let settings_ini = match settings_ini_path {
        Some(p) => parse_settings_ini(p)?,
        None => BTreeMap::new(),
    };
    let mut explicit_env = if include_process_env {
        collect_process_env()
    } else {
        BTreeMap::new()
    };
    for (k, v) in cli_overrides {
        explicit_env.insert(k, v);
    }
    if !profile_name.is_empty() {
        explicit_env
            .entry("HAYT_PROFILE".to_owned())
            .or_insert_with(|| profile_name.to_owned());
    }
    let workarounds = load_active_workarounds(use_workarounds, host_override).to_override_map();
    let allow_unknown: BTreeSet<String> = allow_vars.iter().cloned().collect();
    Ok(resolve(&ResolveInput {
        host,
        profile_name: Some(profile_name.to_owned()),
        profile_file,
        settings_ini,
        workarounds,
        safe_mode,
        explicit_env,
        allow_unknown,
    }))
}

fn find_arm64_wine(repo_root: &Path) -> Option<PathBuf> {
    if let Ok(explicit) = std::env::var("HAYT_WINE_DIR") {
        let p = PathBuf::from(explicit).join("bin/wine");
        if p.is_file() {
            return Some(p);
        }
    }
    let home = std::env::var("HOME").unwrap_or_default();
    let candidates = [
        repo_root.join("target/wine-arm64/bin/wine"),
        PathBuf::from(&home).join("Library/Caches/hayt-macos-arm64/target/wine-arm64/bin/wine"),
    ];
    candidates.into_iter().find(|p| p.is_file())
}

fn find_arm64ec_sdk(repo_root: &Path) -> Option<PathBuf> {
    if let Ok(explicit) = std::env::var("HAYT_ARM64EC_SDK") {
        let p = PathBuf::from(explicit);
        if p.join("crt/lib/arm64ec/msvcrt.lib").is_file() {
            return Some(p);
        }
    }
    let home = std::env::var("HOME").unwrap_or_default();
    let candidates = [
        repo_root.join("target/arm64ec-sdk"),
        PathBuf::from(&home).join("Library/Caches/hayt-macos-arm64/arm64ec-sdk"),
    ];
    candidates
        .into_iter()
        .find(|p| p.join("crt/lib/arm64ec/msvcrt.lib").is_file())
}

const RECOMMENDED_MAST_VERSION: &str = "1.0.40";

fn recommended_mast_version(repo_root: &Path) -> String {
    let script = repo_root.join("tools/macos/install-mast.sh");
    if let Ok(text) = std::fs::read_to_string(&script) {
        for raw in text.lines() {
            let line = raw.trim();
            if let Some(rest) = line.strip_prefix("MAST_VERSION=") {
                let cleaned = rest.trim().trim_matches(|c| c == '"' || c == '\'').trim();
                if parse_numeric_version(cleaned).is_some() {
                    return cleaned.to_owned();
                }
            }
        }
    }
    RECOMMENDED_MAST_VERSION.to_owned()
}

fn parse_numeric_version(raw: &str) -> Option<Vec<u32>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let mut parts = Vec::new();
    for seg in trimmed.split('.') {
        if seg.is_empty() || !seg.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        parts.push(seg.parse::<u32>().ok()?);
    }
    Some(parts)
}

fn version_is_newer(candidate: &str, current: &str) -> bool {
    let Some(cand) = parse_numeric_version(candidate) else {
        return false;
    };
    let Some(curr) = parse_numeric_version(current) else {
        return true;
    };
    let max_len = cand.len().max(curr.len());
    for i in 0..max_len {
        let a = cand.get(i).copied().unwrap_or(0);
        let b = curr.get(i).copied().unwrap_or(0);
        if a != b {
            return a > b;
        }
    }
    false
}

fn plist_short_version(plist: &Path) -> Option<String> {
    if !plist.is_file() {
        return None;
    }
    #[cfg(target_os = "macos")]
    {
        if let Ok(out) = Command::new("/usr/libexec/PlistBuddy")
            .args(["-c", "Print :CFBundleShortVersionString"])
            .arg(plist)
            .output()
            && out.status.success()
        {
            let v = String::from_utf8_lossy(&out.stdout).trim().to_owned();
            if !v.is_empty() {
                return Some(v);
            }
        }
    }
    let text = std::fs::read_to_string(plist).ok()?;
    let key_idx = text.find("<key>CFBundleShortVersionString</key>")?;
    let rest = &text[key_idx + "<key>CFBundleShortVersionString</key>".len()..];
    let s_idx = rest.find("<string>")?;
    let after = &rest[s_idx + "<string>".len()..];
    let e_idx = after.find("</string>")?;
    let v = after[..e_idx].trim();
    (!v.is_empty()).then(|| v.to_owned())
}

fn mast_version_for_framework(fw: &Path) -> Option<String> {
    for anc in fw.ancestors() {
        if anc.extension().and_then(|e| e.to_str()) == Some("app")
            && let Some(v) = plist_short_version(&anc.join("Contents/Info.plist"))
        {
            return Some(v);
        }
    }
    plist_short_version(&fw.join("Resources/Info.plist"))
        .or_else(|| plist_short_version(&fw.join("Versions/Current/Resources/Info.plist")))
}

fn select_newest_mast_framework(candidates: &[PathBuf]) -> Option<PathBuf> {
    let mut best: Option<(PathBuf, Option<String>)> = None;
    for cand in candidates {
        if !mast_cli_bin(cand).is_file() {
            continue;
        }
        let ver = mast_version_for_framework(cand);
        match &best {
            None => best = Some((cand.clone(), ver)),
            Some((_, best_ver)) => {
                let newer = match (ver.as_deref(), best_ver.as_deref()) {
                    (Some(v), Some(b)) => version_is_newer(v, b),
                    (Some(v), None) => parse_numeric_version(v).is_some(),
                    _ => false,
                };
                if newer {
                    best = Some((cand.clone(), ver));
                }
            }
        }
    }
    best.map(|(p, _)| p)
}

fn find_mast_framework(repo_root: &Path) -> Option<PathBuf> {
    if let Ok(explicit) = std::env::var("HAYT_MAST_DIR")
        && !explicit.trim().is_empty()
    {
        let p = PathBuf::from(explicit.trim());
        if mast_cli_bin(&p).is_file() {
            return Some(p);
        }
        let nested = p.join("Contents/Frameworks/mast.framework");
        if mast_cli_bin(&nested).is_file() {
            return Some(nested);
        }
        let nested_fw = p.join("mast.framework");
        if mast_cli_bin(&nested_fw).is_file() {
            return Some(nested_fw);
        }
    }
    let local = repo_root.join("target/mast/mast.framework");
    if mast_cli_bin(&local).is_file() {
        return Some(local);
    }
    let home = std::env::var("HOME").unwrap_or_default();
    let app_candidates = [
        PathBuf::from("/Applications/Mast.app/Contents/Frameworks/mast.framework"),
        PathBuf::from(&home).join("Applications/Mast.app/Contents/Frameworks/mast.framework"),
    ];
    if let Some(best) = select_newest_mast_framework(&app_candidates) {
        return Some(best);
    }
    let sys_fw = PathBuf::from("/Library/Frameworks/mast.framework");
    mast_cli_bin(&sys_fw).is_file().then_some(sys_fw)
}

fn mast_cli_bin(fw: &Path) -> PathBuf {
    let current = fw.join("Versions/Current/Helpers/mast");
    if current.is_file() {
        return current;
    }
    fw.join("Helpers/mast")
}

fn mast_allows_external_bridges(repo_root: &Path, mast_fw: &Path) -> bool {
    let local_mast = repo_root.join("target/mast");
    if mast_fw.starts_with(&local_mast) {
        return true;
    }
    hayt_core::run_config::mast_framework_allows_external_bridges(mast_fw)
}

/// Fail-open version check for stock `Mast.app` installs: returns `Some(installed_ver)`
/// only when a non-custom, non-local Mast framework has a strictly numeric version
/// older than `RECOMMENDED_MAST_VERSION`.
fn stock_mast_upgrade_needed(repo_root: &Path, mast_fw: &Path) -> Option<String> {
    if std::env::var("HAYT_MAST_DIR")
        .ok()
        .is_some_and(|v| !v.trim().is_empty())
    {
        return None;
    }
    if mast_fw.starts_with(repo_root.join("target/mast")) {
        return None;
    }
    let ver = mast_version_for_framework(mast_fw)?;
    parse_numeric_version(&ver)?;
    let wanted = recommended_mast_version(repo_root);
    version_is_newer(&wanted, &ver).then_some(ver)
}

fn default_host_cache_dir() -> Option<PathBuf> {
    if let Some(xdg) = std::env::var_os("XDG_CACHE_HOME").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(xdg).join("hayt").join("cache"));
    }
    std::env::var_os("HOME")
        .filter(|v| !v.is_empty())
        .map(|h| PathBuf::from(h).join(".cache").join("hayt").join("cache"))
}

fn last_session_log_path_from<F>(get_env: F) -> Option<PathBuf>
where
    F: Fn(&str) -> Option<OsString>,
{
    if let Some(xdg) = get_env("XDG_CACHE_HOME").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(xdg).join("hayt").join("last-session.log"));
    }
    get_env("HOME")
        .filter(|v| !v.is_empty())
        .map(|h| PathBuf::from(h).join(".cache").join("hayt").join("last-session.log"))
}

fn default_last_session_log_path() -> Option<PathBuf> {
    last_session_log_path_from(|k| std::env::var_os(k))
}

/// The log a run went to, and whether the user named it.
type CapturedLog = Option<(PathBuf, bool)>;

/// [`run_child_once`], and again after a start whose GPU work stopped for good ([`boot_restart`]), where `restart` says how.
/// Each start has the log to itself; that of one that was ended is kept beside it.
fn run_child_with_session_log(
    cmd: &mut Command,
    manifest_line: &str,
    extra_header_lines: &[String],
    explicit_log: Option<&Path>,
    capture_rolling: bool,
    restart: Option<&boot_restart::BootRestart>,
    context_label: &str,
) -> Result<(std::process::ExitStatus, CapturedLog)> {
    for n in 0.. {
        let restart = restart.filter(|_| n < boot_restart::MOST);
        let (status, captured) =
            run_child_once(cmd, manifest_line, extra_header_lines, explicit_log, capture_rolling, restart, context_label)?;
        if let Some(status) = status {
            return Ok((status, captured));
        }
        if let Some((log, _)) = &captured {
            let kept = boot_restart::hung_log(log, n + 1);
            if std::fs::rename(log, &kept).is_ok() {
                eprintln!("hayt: the log of that start is {}", kept.display());
            }
        }
        eprintln!("hayt: starting the title again ({} of {})", n + 1, boot_restart::MOST);
    }
    unreachable!("the last start is not watched")
}

/// Runs the title once. No status: `restart` ended it.
fn run_child_once(
    cmd: &mut Command,
    manifest_line: &str,
    extra_header_lines: &[String],
    explicit_log: Option<&Path>,
    capture_rolling: bool,
    restart: Option<&boot_restart::BootRestart>,
    context_label: &str,
) -> Result<(Option<std::process::ExitStatus>, CapturedLog)> {
    let wait = |child: &mut std::process::Child, log: &Path| {
        match restart {
            Some(restart) => restart.wait(child, log),
            None => child.wait().map(Some),
        }
        .with_context(|| context_label.to_owned())
    };
    if let Some(log_path) = explicit_log {
        if let Some(parent) = log_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let mut file = std::fs::File::create(log_path)?;
        let _ = writeln!(file, "{manifest_line}");
        for line in extra_header_lines {
            let _ = writeln!(file, "{line}");
        }
        let _ = file.flush();
        let err_file = file.try_clone()?;
        cmd.stdout(file).stderr(err_file);
        let mut child = cmd.spawn().with_context(|| context_label.to_owned())?;
        let status = wait(&mut child, log_path)?;
        return Ok((status, Some((log_path.to_path_buf(), true))));
    }

    if capture_rolling
        && let Some(rolling_path) = default_last_session_log_path()
        && let Ok(()) = rolling_path
            .parent()
            .map(std::fs::create_dir_all)
            .transpose()
            .map(|_| ())
        && let Ok(mut file) = std::fs::File::create(&rolling_path)
    {
        let _ = writeln!(file, "{manifest_line}");
        for line in extra_header_lines {
            let _ = writeln!(file, "{line}");
        }
        let _ = file.flush();
        let shared = Arc::new(Mutex::new(file));
        cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
        let mut child = cmd.spawn().with_context(|| context_label.to_owned())?;

        let out_done = Arc::new(AtomicBool::new(false));
        let err_done = Arc::new(AtomicBool::new(false));

        if let Some(mut child_out) = child.stdout.take() {
            let shared_out = Arc::clone(&shared);
            let done = Arc::clone(&out_done);
            std::thread::spawn(move || {
                let mut buf = [0u8; 8192];
                let mut stdout = std::io::stdout();
                while let Ok(n) = child_out.read(&mut buf) {
                    if n == 0 {
                        break;
                    }
                    let _ = stdout.write_all(&buf[..n]);
                    let _ = stdout.flush();
                    if let Ok(mut f) = shared_out.lock() {
                        let _ = f.write_all(&buf[..n]);
                    }
                }
                done.store(true, Ordering::Release);
            });
        } else {
            out_done.store(true, Ordering::Release);
        }

        if let Some(mut child_err) = child.stderr.take() {
            let shared_err = Arc::clone(&shared);
            let done = Arc::clone(&err_done);
            std::thread::spawn(move || {
                let mut buf = [0u8; 8192];
                let mut stderr = std::io::stderr();
                while let Ok(n) = child_err.read(&mut buf) {
                    if n == 0 {
                        break;
                    }
                    let _ = stderr.write_all(&buf[..n]);
                    let _ = stderr.flush();
                    if let Ok(mut f) = shared_err.lock() {
                        let _ = f.write_all(&buf[..n]);
                    }
                }
                done.store(true, Ordering::Release);
            });
        } else {
            err_done.store(true, Ordering::Release);
        }

        let status = wait(&mut child, &rolling_path)?;
        // Drain final buffered bytes briefly without blocking on lingering background wineserver.
        for _ in 0..15 {
            if out_done.load(Ordering::Acquire) && err_done.load(Ordering::Acquire) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        if let Ok(mut f) = shared.lock() {
            let _ = f.flush();
        }
        return Ok((status, Some((rolling_path, false))));
    }

    let status = cmd.status().with_context(|| context_label.to_owned())?;
    Ok((Some(status), None))
}

fn print_metalwatch_summary(repo_root: &Path, log_path: &Path, explicit_log: bool) {
    let script = repo_root.join("tools/bench/report_bench.py");
    if !script.is_file() || !log_path.is_file() {
        return;
    }
    let python = resolve_bench_python(
        std::env::var("HAYT_BENCH_PYTHON").ok().as_deref(),
        |p| Path::new(p).is_file(),
    );
    let cmd_hint = if explicit_log {
        format!("hayt bench report \"{}\"", log_path.display())
    } else {
        "hayt bench report".to_owned()
    };
    let Ok(out) = Command::new(python)
        .arg(&script)
        .arg(log_path)
        .arg("--repo")
        .arg(repo_root)
        .arg("--summary-only")
        .arg("--cmd-hint")
        .arg(&cmd_hint)
        .output()
    else {
        return;
    };
    if out.status.success() && !out.stdout.is_empty() {
        eprint!("{}", String::from_utf8_lossy(&out.stdout));
    }
}

fn parse_mast_inspect_container_id(stdout: &str) -> Option<String> {
    for line in stdout.lines() {
        let trimmed = line.trim();
        let Some(rest) = trimmed.strip_prefix("container") else {
            continue;
        };
        if !rest.starts_with(char::is_whitespace) {
            continue;
        }
        let candidate = rest.trim();
        if (16..=64).contains(&candidate.len())
            && candidate.bytes().all(|b| b.is_ascii_hexdigit())
        {
            return Some(candidate.to_owned());
        }
    }
    None
}

fn bootstrap_mast_container(mast_bin: &Path, rt_exe: &Path) {
    let Ok(mut child) = Command::new(mast_bin)
        .arg("run")
        .arg(rt_exe)
        .arg("--help")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
    else {
        return;
    };
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    loop {
        if let Ok(Some(_)) = child.try_wait() {
            return;
        }
        if std::time::Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
}

fn find_mast_container_dir(
    mast_fw: &Path,
    rt_exe: Option<&Path>,
    allow_bootstrap: bool,
) -> Option<PathBuf> {
    let containers_root = mast_containers_root()?;
    find_mast_container_dir_in(mast_fw, rt_exe, allow_bootstrap, &containers_root)
}

fn mast_containers_root() -> Option<PathBuf> {
    let home = std::env::var_os("HOME").filter(|v| !v.is_empty())?;
    Some(PathBuf::from(home).join("Library/Application Support/Mast/Containers"))
}

fn inspect_mast_container_dir(
    mast_bin: &Path,
    rt_exe: &Path,
    allow_bootstrap: bool,
    containers_root: &Path,
) -> Result<Option<PathBuf>> {
    let inspect = || -> Result<Option<String>> {
        let out = Command::new(mast_bin).arg("inspect").arg(rt_exe).output()?;
        if !out.status.success() {
            bail!("mast inspect exited with {}", out.status);
        }
        Ok(parse_mast_inspect_container_id(&String::from_utf8_lossy(
            &out.stdout,
        )))
    };
    let mut cid = inspect()?;
    if cid.is_none() && allow_bootstrap {
        bootstrap_mast_container(mast_bin, rt_exe);
        cid = inspect().ok().flatten();
    }
    let Some(cid) = cid else {
        return Ok(None);
    };
    if let Ok(out) = Command::new(mast_bin)
        .args(["containers", "path", &cid])
        .output()
        && out.status.success()
    {
        let path = String::from_utf8_lossy(&out.stdout).trim().to_owned();
        if path.starts_with('/') {
            return Ok(Some(PathBuf::from(path)));
        }
    }
    Ok(Some(containers_root.join(cid)))
}

fn find_mast_container_dir_in(
    mast_fw: &Path,
    rt_exe: Option<&Path>,
    allow_bootstrap: bool,
    containers_root: &Path,
) -> Option<PathBuf> {
    let mast_bin = mast_cli_bin(mast_fw);
    if !mast_bin.is_file() {
        return None;
    }
    if let Some(exe) = rt_exe.filter(|p| p.is_file())
        && let Ok(container) =
            inspect_mast_container_dir(&mast_bin, exe, allow_bootstrap, containers_root)
    {
        // A successful inspect can also confirm this executable has no container yet.
        return container;
    }
    let out = Command::new(&mast_bin).arg("containers").output().ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    for line in text.lines() {
        if line.contains("hayt-rt.exe")
            && let Some(id) = line.split_whitespace().next()
        {
            let cand = containers_root.join(id);
            if cand.is_dir() {
                return Some(cand);
            }
        }
    }
    None
}

fn rewrite_mast_posix_path(val: &str, game_dir: &Path) -> Option<String> {
    let trimmed = val.trim();
    if !trimmed.starts_with('/') {
        return None;
    }
    let p = Path::new(trimmed);
    let rel = p.strip_prefix(game_dir).ok().map(Path::to_path_buf).or_else(|| {
        let dc = std::fs::canonicalize(game_dir).ok()?;
        let pc = std::fs::canonicalize(p).ok()?;
        pc.strip_prefix(&dc).ok().map(Path::to_path_buf)
    })?;
    let rel_win = rel.to_string_lossy().replace('/', "\\");
    if rel_win.is_empty() {
        Some(r"E:\".to_owned())
    } else {
        Some(format!(r"E:\{rel_win}"))
    }
}

#[cfg(any(target_os = "macos", test))]
fn parse_codesign_field(output: &str, field: &str) -> Option<String> {
    let prefix = format!("{field}=");
    output
        .lines()
        .find_map(|line| line.strip_prefix(&prefix))
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .map(str::to_owned)
}

#[cfg(target_os = "macos")]
fn codesign_field(path: &Path, field: &str) -> Option<String> {
    let out = Command::new("codesign")
        .args(["-dvv"])
        .arg(path)
        .output()
        .ok()?;
    let text = format!(
        "{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    parse_codesign_field(&text, field)
}

#[cfg(target_os = "macos")]
fn verify_or_resign_mast_bridges(mast_fw: &Path, bridge_dir: &Path) -> Result<()> {
    if hayt_core::run_config::mast_framework_allows_external_bridges(mast_fw) {
        return Ok(());
    }
    let mast_bin = [
        mast_fw.join("mast"),
        mast_fw.join("Versions/Current/mast"),
    ]
    .into_iter()
    .find(|p| p.is_file());
    let Some(mast_bin) = mast_bin else {
        return Ok(());
    };
    let Some(mast_team) = codesign_field(&mast_bin, "TeamIdentifier")
        .filter(|t| !t.eq_ignore_ascii_case("not set"))
    else {
        return Ok(());
    };
    let authority = codesign_field(&mast_bin, "Authority");
    for (rel, identifier) in [
        ("mast-bridges/hayt-metal/libhayt_metal_mast.dylib", None),
        ("mast-bridges/hayt-native/libhayt_native_mast.dylib", Some("hayt_native_mast")),
    ] {
        let dylib = bridge_dir.join(rel);
        if !dylib.is_file() {
            continue;
        }
        let dylib_team = codesign_field(&dylib, "TeamIdentifier");
        if dylib_team.as_deref() == Some(mast_team.as_str()) {
            continue;
        }
        let Some(ref sign_id) = authority else {
            bail!(
                "Mast bridge {} has TeamIdentifier={} but Mast requires TeamIdentifier={mast_team} and no signing Authority was found",
                dylib.display(),
                dylib_team.as_deref().unwrap_or("none")
            );
        };
        eprintln!(
            "hayt: re-signing {} to match Mast TeamIdentifier={mast_team}",
            dylib.display()
        );
        let mut cmd = Command::new("codesign");
        cmd.args(["--force", "--options", "runtime", "--timestamp=none"]);
        if let Some(id) = identifier {
            cmd.args(["--identifier", id]);
        }
        let status = cmd
            .args(["--sign", sign_id])
            .arg(&dylib)
            .status()
            .with_context(|| format!("re-signing {}", dylib.display()))?;
        if !status.success() {
            bail!(
                "failed to re-sign {} with '{sign_id}' to match Mast TeamIdentifier={mast_team}",
                dylib.display()
            );
        }
        let after = codesign_field(&dylib, "TeamIdentifier");
        if after.as_deref() != Some(mast_team.as_str()) {
            bail!(
                "Mast bridge {} TeamIdentifier mismatch after re-sign: got {}, expected {mast_team}",
                dylib.display(),
                after.as_deref().unwrap_or("none")
            );
        }
    }
    Ok(())
}

#[cfg(not(target_os = "macos"))]
fn verify_or_resign_mast_bridges(_mast_fw: &Path, _bridge_dir: &Path) -> Result<()> {
    Ok(())
}

fn stage_mast_bridge_folder(bridge_dir: &Path, mast_fw: &Path) -> Result<PathBuf> {
    verify_or_resign_mast_bridges(mast_fw, bridge_dir)?;
    let merged = bridge_dir.join("mast-bridges-merged");
    let _ = std::fs::remove_dir_all(&merged);
    std::fs::create_dir_all(&merged)?;

    let builtin_bridges = {
        let cur = mast_fw.join("Versions/Current/Bridges");
        if cur.is_dir() {
            cur
        } else {
            mast_fw.join("Bridges")
        }
    };
    if builtin_bridges.is_dir() {
        for entry in std::fs::read_dir(&builtin_bridges)?.flatten() {
            let name = entry.file_name();
            if name == "hayt-metal" || name == "hayt-native" {
                continue;
            }
            let dst = merged.join(&name);
            #[cfg(unix)]
            std::os::unix::fs::symlink(entry.path(), &dst).with_context(|| {
                format!("linking Mast built-in bridge {} -> {}", entry.path().display(), dst.display())
            })?;
        }
    }

    let hayt_plug = bridge_dir.join("mast-bridges/hayt-metal");
    if !hayt_plug.join("bridge.conf").is_file() {
        bail!(
            "Mast bridge plugin missing at {} (rebuild Metal bridge)",
            hayt_plug.display()
        );
    }
    #[cfg(unix)]
    std::os::unix::fs::symlink(&hayt_plug, merged.join("hayt-metal")).with_context(|| {
        format!("linking Hayt Mast bridge plugin {}", hayt_plug.display())
    })?;

    let native_plug = bridge_dir.join("mast-bridges/hayt-native");
    if native_plug.join("bridge.conf").is_file() {
        #[cfg(unix)]
        std::os::unix::fs::symlink(&native_plug, merged.join("hayt-native")).with_context(|| {
            format!("linking Hayt native Mast bridge plugin {}", native_plug.display())
        })?;
    }
    Ok(merged)
}

fn ensure_mast_native_bridge(repo_root: &Path, bridge_dir: &Path) -> Result<()> {
    let dylib = bridge_dir.join("mast-bridges/hayt-native/libhayt_native_mast.dylib");
    let conf = bridge_dir.join("mast-bridges/hayt-native/bridge.conf");
    let fresh = |p: &Path| std::fs::metadata(p).and_then(|m| m.modified()).ok();
    let mut src_paths = vec![
        repo_root.join("crates/hayt-mast-bridge/Cargo.toml"),
        repo_root.join("tools/macos/build-mast-native.sh"),
    ];
    if let Ok(entries) = std::fs::read_dir(repo_root.join("crates/hayt-mast-bridge/src")) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.extension().and_then(|e| e.to_str()) == Some("rs") {
                src_paths.push(p);
            }
        }
    }
    let up_to_date = match (fresh(&dylib), fresh(&conf)) {
        (Some(dt), Some(ct)) => {
            let built = dt.min(ct);
            src_paths.iter().all(|s| fresh(s).is_none_or(|st| st <= built))
        }
        _ => false,
    };
    if up_to_date {
        return Ok(());
    }
    eprintln!("hayt: building native ARM64 Mast bridge -> {}", dylib.display());
    let status = Command::new("sh")
        .arg(repo_root.join("tools/macos/build-mast-native.sh"))
        .arg(bridge_dir)
        .current_dir(repo_root)
        .status()
        .context("running tools/macos/build-mast-native.sh")?;
    if !status.success() || !dylib.is_file() || !conf.is_file() {
        bail!("failed to build native ARM64 Mast bridge at {}", dylib.display());
    }
    Ok(())
}

fn dir_has_newer_source(dir: &Path, built: std::time::SystemTime) -> bool {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        let name = entry.file_name();
        if name == "target" || name == ".git" {
            continue;
        }
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if ft.is_dir() {
            if dir_has_newer_source(&p, built) {
                return true;
            }
        } else if ft.is_file()
            && p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|ext| matches!(ext, "rs" | "toml" | "c" | "h"))
            && mtime(&p).is_some_and(|t| t > built)
        {
            return true;
        }
    }
    false
}

fn runtime_needs_rebuild(repo_root: &Path, bin_path: &Path) -> bool {
    let Some(built) = mtime(bin_path) else {
        return true;
    };
    for rel in ["Cargo.toml", "Cargo.lock", "bridge/metal/bridge-config.h"] {
        if mtime(&repo_root.join(rel)).is_some_and(|t| t > built) {
            return true;
        }
    }
    for rel_dir in ["crates", "apps/hayt"] {
        if dir_has_newer_source(&repo_root.join(rel_dir), built) {
            return true;
        }
    }
    false
}

fn parse_run_prewarm_action(raw: &str) -> Option<(&'static str, bool)> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "auto" => Some(("auto", false)),
        "0" | "off" | "false" | "no" | "skip" => None,
        "only" => Some(("only", true)),
        "1" => Some(("only", false)),
        "full" | "pipelines" | "all" => Some(("pipelines", false)),
        "recent" => Some(("recent", false)),
        _ => None,
    }
}

fn mast_c_drive_cache_path(path: &str) -> Option<PathBuf> {
    let [b'C' | b'c', b':', b'\\' | b'/', ..] = path.as_bytes() else {
        return None;
    };
    let mut relative = PathBuf::new();
    for part in path[3..].split(['\\', '/']) {
        match part {
            "" | "." => {}
            // Keep a rooted guest path on its drive when resolving `..`.
            ".." => {
                relative.pop();
            }
            _ => relative.push(part),
        }
    }
    Some(relative)
}

fn configure_mast_native_prewarm_cache(
    cmd: &mut Command,
    repo_root: &Path,
    resolved: &ResolvedConfig,
    check: bool,
    no_build: bool,
) -> Result<Option<&'static str>> {
    if resolved.host.runtime != WineRuntime::Arm64Mast {
        return Ok(None);
    }
    let cache = resolved.get("HAYT_CACHE_DIR");
    let is_default = cache.is_empty();
    let relative = if is_default {
        PathBuf::from("hayt/cache")
    } else if let Some(path) = mast_c_drive_cache_path(cache) {
        path
    } else {
        return Ok(None);
    };

    if (is_default || resolved.get("HAYT_METAL_CACHE").is_empty())
        && let Some(metal_cache) = default_host_cache_dir()
    {
        if !is_default {
            // Match the Mast host's archive root without letting the bridge
            // create a cache inside the checkout.
            hayt_core::policy::ensure_outside_repo(&repo_root.join(&metal_cache))?;
        } else if !check {
            let _ = std::fs::create_dir_all(&metal_cache);
        }
        cmd.env("HAYT_METAL_CACHE", metal_cache);
    }

    let Some(fw) = find_mast_framework(repo_root) else {
        if check {
            return Ok(Some("mast-not-found"));
        }
        if is_default {
            return Ok(None);
        }
        bail!("Mast framework not found while resolving prewarm cache {cache}");
    };
    let rt_exe = repo_root.join("target/x86_64-pc-windows-gnullvm/release/hayt-rt.exe");
    if !check && !no_build && !rt_exe.is_file() {
        ensure_x86_64_runtime(repo_root, &rt_exe)?;
    }
    let container = if is_default {
        find_mast_container_dir(&fw, Some(&rt_exe), !check)
    } else if rt_exe.is_file()
        && let Some(containers_root) = mast_containers_root()
    {
        // A named cache belongs to this guest, so require its inspected container ID.
        inspect_mast_container_dir(&mast_cli_bin(&fw), &rt_exe, !check, &containers_root)
            .ok()
            .flatten()
    } else {
        None
    };
    let Some(container) = container else {
        if check {
            return Ok(Some("mast-cache-not-initialized"));
        }
        if !is_default {
            bail!(
                "could not resolve Mast container for {} to prewarm cache {cache}",
                rt_exe.display()
            );
        }
        eprintln!(
            "hayt: warning: could not resolve Mast container for {}; prewarmed shaders will use the default host cache instead of Mast's C:\\hayt\\cache",
            rt_exe.display()
        );
        return Ok(None);
    };
    let host_cache = container.join(relative);
    if !check {
        eprintln!(
            "hayt: prewarming Mast shader cache -> {}",
            host_cache.display()
        );
    }
    // Every build of Hayt has a container, and so a cache, of its own: what earlier builds' sessions drew with, and
    // their translations, are in theirs, and in a folder all builds share.
    if is_default && let Some(shared) = default_host_cache_dir().map(|d| d.join("used")) {
        let others = container.parent().map(|root| earlier_mast_caches(root, &container)).unwrap_or_default();
        let caches: Vec<String> = std::iter::once(&shared)
            .chain(&others)
            .filter_map(|p| p.to_str().filter(|p| !p.contains(':')).map(str::to_owned))
            .collect();
        cmd.env("HAYT_EARLIER_CACHES", caches.join(":"));
        if !check {
            cmd.env("HAYT_SHARED_CACHE", shared);
        }
    }
    // `translate --cache` checks the asset policy before creating cache directories.
    cmd.env("HAYT_CACHE_DIR", host_cache);
    Ok(None)
}

/// The caches other builds of Hayt have in Mast's containers beside `own`, most recently used first. Only read.
fn earlier_mast_caches(containers_root: &Path, own: &Path) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(containers_root) else {
        return Vec::new();
    };
    let mut caches: Vec<(std::time::SystemTime, PathBuf)> = entries
        .filter_map(|e| Some(e.ok()?.path()))
        .filter(|container| container != own)
        .filter_map(|container| {
            let cache = container.join("hayt/cache");
            let used = cache.join("pipelines/early-pipelines.txt");
            let changed = used.metadata().or_else(|_| cache.join("shaders").metadata()).ok()?.modified().ok()?;
            Some((changed, cache))
        })
        .collect();
    caches.sort_by(|a, b| b.cmp(a));
    caches.into_iter().map(|(_, cache)| cache).collect()
}

#[allow(clippy::too_many_arguments)]
fn run_native_prewarm(
    repo_root: &Path,
    resolved: &ResolvedConfig,
    exe: &Path,
    mode: &str,
    jobs: Option<usize>,
    force: bool,
    compute_only: bool,
    no_build: bool,
    check: bool,
    dry_run: bool,
) -> Result<ExitCode> {
    let target = if exe.is_file()
        && exe
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("exe"))
    {
        exe.parent().unwrap_or(exe).to_path_buf()
    } else {
        exe.to_path_buf()
    };
    let host_rt = repo_root.join("target/release/hayt-rt");
    let bridge_override = std::env::var("BRIDGE_DIR").ok();
    let (bridge_dir, is_fsr4) =
        select_bridge_dir(repo_root, resolved, bridge_override.as_deref());
    let dylib = bridge_dir.join("arm64-unix/hayt_metal.dylib");
    if dry_run {
        println!(
            "prewarm: binary={} mode={} exe={} target={} profile={} force={} compute_only={} dylib={}",
            host_rt.display(),
            mode,
            exe.display(),
            target.display(),
            resolved.profile_name,
            force,
            compute_only,
            dylib.display(),
        );
        return Ok(ExitCode::SUCCESS);
    }
    if check {
        if !host_rt.is_file() {
            println!("{{\"warm\":false,\"mode\":\"auto\",\"reason\":\"runtime-not-built\",\"has_early_pipelines\":false}}");
            return Ok(ExitCode::from(3));
        }
        let mut cmd = Command::new(&host_rt);
        cmd.arg("translate")
            .arg("--cache")
            .arg("--check")
            .arg(&target)
            .current_dir(repo_root)
            .env("HAYT_HOST_CAPS", resolved.host.to_spec())
            .envs(resolved.env_map())
            .env("HAYT_PREWARM", "auto");
        if let Some(reason) =
            configure_mast_native_prewarm_cache(&mut cmd, repo_root, resolved, true, no_build)?
        {
            println!(
                "{{\"warm\":false,\"mode\":\"auto\",\"reason\":\"{reason}\",\"has_early_pipelines\":false}}"
            );
            return Ok(ExitCode::from(3));
        }
        let status = cmd.status().context("checking native shader cache warmness")?;
        return Ok(ExitCode::from(status.code().unwrap_or(3) as u8));
    }
    if !no_build {
        ensure_metal_bridge(repo_root, &bridge_dir, is_fsr4, false)?;
        ensure_host_runtime(repo_root, &host_rt)?;
    } else if !host_rt.is_file() {
        bail!(
            "native host runtime missing at {} (omit --no-build or run `cargo build --release -p hayt-runtime`)",
            host_rt.display()
        );
    }
    let effective_jobs = jobs.or_else(|| {
        let raw = resolved.get("HAYT_PREWARM_JOBS").trim();
        raw.parse::<usize>().ok().filter(|&n| n > 0)
    });
    let mut cmd = Command::new(&host_rt);
    cmd.arg("translate").arg("--cache");
    if matches!(mode, "pipelines" | "full" | "all" | "recent") {
        cmd.arg("--pipelines");
    }
    if let Some(n) = effective_jobs.filter(|&n| n > 0) {
        cmd.arg("--jobs").arg(n.to_string());
    }
    cmd.arg(&target)
        .current_dir(repo_root)
        .env("HAYT_METAL_DYLIB", &dylib)
        .env("HAYT_HOST_CAPS", resolved.host.to_spec())
        .envs(resolved.env_map())
        .env("HAYT_PREWARM", mode);
    if resolved.get("HAYT_PREWARM_WINDOW").is_empty() {
        cmd.env("HAYT_PREWARM_WINDOW", "0");
    }
    if force {
        cmd.env("HAYT_PREWARM_FORCE", "1");
    }
    if compute_only {
        cmd.env("HAYT_PREBUILD_COMPUTE_ONLY", "1");
    }
    if std::env::var_os("PTHREAD_YIELD_TO_ZERO").is_none() {
        cmd.env("PTHREAD_YIELD_TO_ZERO", "0");
    }
    configure_mast_native_prewarm_cache(&mut cmd, repo_root, resolved, false, no_build)?;
    let status = cmd.status().context("running native offline prewarm")?;
    if status.success() {
        if matches!(mode, "pipelines" | "full" | "all" | "recent") {
            eprintln!(
                "hayt: offline shader & pipeline prep finished. Some scene-specific effects may still cache once on first sight in game, then stay saved."
            );
        } else {
            eprintln!(
                "hayt: base shader prep finished. New areas and effects in game will cache their remaining pipelines once on first sight, then stay saved."
            );
        }
    }
    Ok(ExitCode::from(status.code().unwrap_or(1) as u8))
}

fn ensure_x86_64_runtime(repo_root: &Path, rt_exe: &Path) -> Result<()> {
    if !runtime_needs_rebuild(repo_root, rt_exe) {
        return Ok(());
    }
    eprintln!("hayt: building x86_64 runtime for Mast -> {}", rt_exe.display());
    let status = Command::new("cargo")
        .args([
            "build",
            "--release",
            "--target",
            "x86_64-pc-windows-gnullvm",
            "-p",
            "hayt-runtime",
        ])
        .current_dir(repo_root)
        .status()
        .context("building x86_64-pc-windows-gnullvm hayt-rt.exe (run `rustup target add x86_64-pc-windows-gnullvm` if missing)")?;
    if !status.success() || !rt_exe.is_file() {
        bail!(
            "failed to build x86_64 runtime at {} (ensure `rustup target add x86_64-pc-windows-gnullvm` is installed)",
            rt_exe.display()
        );
    }
    Ok(())
}

fn resolve_mast_game_paths(exe: &Path, hayt_game_dir: &str) -> (PathBuf, String) {
    let exe_parent = exe
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));
    let exe_name = exe
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "title.exe".to_owned());
    let fallback = (exe_parent, format!(r"E:\{exe_name}"));

    let trimmed = hayt_game_dir.trim();
    if trimmed.is_empty() {
        return fallback;
    }
    let posix = if let Some(rest) = trimmed
        .strip_prefix("Z:")
        .or_else(|| trimmed.strip_prefix("z:"))
    {
        rest.replace('\\', "/")
    } else if trimmed.starts_with('/') {
        trimmed.to_owned()
    } else {
        return fallback;
    };
    let dir = PathBuf::from(posix);
    if !dir.is_dir() {
        return fallback;
    }
    let rel_buf = exe.strip_prefix(&dir).ok().map(Path::to_path_buf).or_else(|| {
        let dc = std::fs::canonicalize(&dir).ok()?;
        let ec = std::fs::canonicalize(exe).ok()?;
        ec.strip_prefix(&dc).ok().map(Path::to_path_buf)
    });
    let Some(rel_path) = rel_buf else {
        return fallback;
    };
    let rel_win = rel_path.to_string_lossy().replace('/', "\\");
    if rel_win.is_empty() {
        return fallback;
    }
    (dir, format!(r"E:\{rel_win}"))
}

fn mast_guest_env(
    resolved: &ResolvedConfig,
    extra_vars: impl IntoIterator<Item = (String, String)>,
) -> BTreeMap<String, String> {
    let mut env = resolved.env_map();
    env.remove("HAYT_MAST_DIR");
    env.remove("HAYT_PYTHON");
    env.insert("HAYT_MAST".to_owned(), "1".to_owned());
    env.insert("HAYT_METAL_DLL".to_owned(), "hayt_metal_mast.dll".to_owned());
    env.insert("HAYT_HOST_CAPS".to_owned(), resolved.host.to_spec());

    let needs_win_path = |key: &str, m: &BTreeMap<String, String>| {
        m.get(key)
            .map(|v| {
                let t = v.trim();
                t.is_empty() || t.starts_with('/') || t.starts_with("Z:") || t.starts_with("z:")
            })
            .unwrap_or(true)
    };
    if needs_win_path("HAYT_GAME_DIR", &env) {
        env.insert("HAYT_GAME_DIR".to_owned(), r"E:\".to_owned());
    }
    if needs_win_path("HAYT_CACHE_DIR", &env) {
        env.insert("HAYT_CACHE_DIR".to_owned(), r"C:\hayt\cache".to_owned());
    }
    if needs_win_path("HAYT_DATA_DIR", &env) {
        env.insert("HAYT_DATA_DIR".to_owned(), r"C:\hayt\saves".to_owned());
    }
    if needs_win_path("HAYT_CONTROLS_FILE", &env) {
        env.insert(
            "HAYT_CONTROLS_FILE".to_owned(),
            r"C:\hayt\saves\controls.ini".to_owned(),
        );
    }

    for (key, val) in extra_vars {
        if val.is_empty() {
            continue;
        }
        if matches!(key.as_str(), "RUST_LOG" | "HAYT_REVISION")
            || key.starts_with("BENCHMARK_")
            || key.starts_with("VIRAGE_")
            || key.starts_with("HAYT_CPU_PROFILE")
        {
            env.insert(key, val);
        }
    }
    env
}

fn mast_run_args(
    game_dir: &Path,
    rt_exe: &Path,
    console: &str,
    guest_exe: &str,
    title_args: &[String],
    guest_env: &BTreeMap<String, String>,
) -> Vec<std::ffi::OsString> {
    use std::ffi::OsString;
    let mut args = vec![
        OsString::from("run"),
        OsString::from("--in"),
        game_dir.as_os_str().to_owned(),
    ];
    for (k, v) in guest_env {
        args.push(OsString::from("--env"));
        args.push(OsString::from(format!("{k}={v}")));
    }
    args.push(rt_exe.as_os_str().to_owned());
    args.push(OsString::from("run"));
    args.push(OsString::from("--execute"));
    args.push(OsString::from("--console"));
    args.push(OsString::from(console));
    args.push(OsString::from(guest_exe));
    if !title_args.is_empty() {
        args.push(OsString::from("--"));
        for a in title_args {
            args.push(OsString::from(a));
        }
    }
    args
}

fn find_wine_prefix(repo_root: &Path, runtime: WineRuntime) -> PathBuf {
    if let Ok(pfx) = std::env::var("WINEPREFIX")
        && !pfx.is_empty()
    {
        return PathBuf::from(pfx);
    }
    let suffix = match runtime {
        WineRuntime::Arm64CrossArch | WineRuntime::Arm64Mast => "wineprefix-arm64-play-crossarch",
        WineRuntime::Arm64Fex => "wineprefix-arm64-play",
    };
    let home = std::env::var("HOME").unwrap_or_default();
    for base in [
        repo_root.join("target"),
        PathBuf::from(&home).join("Library/Caches/hayt-macos-arm64/target"),
    ] {
        let cand = base.join(suffix);
        if cand.is_dir() {
            return cand;
        }
    }
    repo_root.join("target").join(suffix)
}

fn low_power_mode_on() -> Option<bool> {
    let out = Command::new("pmset").arg("-g").output().ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    for line in text.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("lowpowermode") {
            return Some(rest.trim() == "1");
        }
    }
    None
}

fn detect_chromium_gpu_helpers() -> Vec<String> {
    let Ok(out) = Command::new("ps").args(["-axo", "comm="]).output() else {
        return Vec::new();
    };
    let text = String::from_utf8_lossy(&out.stdout);
    let mut found = BTreeSet::new();
    for line in text.lines() {
        for name in ["Google Chrome Helper (GPU)", "Arc Helper (GPU)", "Brave Browser Helper (GPU)", "Microsoft Edge Helper (GPU)"] {
            if line.contains(name) {
                found.insert(name.to_owned());
            }
        }
    }
    found.into_iter().collect()
}

fn to_wine_path(path: &Path) -> String {
    let raw = path.to_string_lossy();
    let bytes = raw.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return raw.into_owned();
    }
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map(|cwd| cwd.join(path))
            .unwrap_or_else(|_| path.to_path_buf())
    };
    let mut out = String::from("Z:");
    out.push_str(&abs.to_string_lossy().replace('/', "\\"));
    out
}

fn find_llvm_mingw(repo_root: &Path) -> Option<PathBuf> {
    if let Ok(explicit) = std::env::var("HAYT_LLVM_MINGW") {
        let p = PathBuf::from(explicit);
        if p.join("bin/arm64ec-w64-mingw32-clang").is_file() {
            return Some(p);
        }
    }
    let home = std::env::var("HOME").unwrap_or_default();
    let candidates = [
        repo_root.join("target/llvm-mingw"),
        PathBuf::from(&home).join("Library/Caches/hayt-macos-arm64/target/llvm-mingw"),
    ];
    candidates
        .into_iter()
        .find(|p| p.join("bin/arm64ec-w64-mingw32-clang").is_file())
}

fn select_bridge_dir(repo_root: &Path, resolved: &ResolvedConfig, bridge_override: Option<&str>) -> (PathBuf, bool) {
    if let Some(raw) = bridge_override.filter(|s| !s.trim().is_empty()) {
        let p = PathBuf::from(raw.trim());
        let dir = if p.is_absolute() { p } else { repo_root.join("target").join(p) };
        let is_fsr4 = dir.to_string_lossy().contains("fsr4");
        return (dir, is_fsr4);
    }
    let want_fsr4 = matches!(resolved.get("HAYT_FSR4"), "1" | "412");
    if want_fsr4 && resolved.host.fsr4_installed {
        return (repo_root.join("target/metal-arm64-fsr4"), true);
    }
    (repo_root.join("target/metal-arm64"), false)
}

fn mtime(path: &Path) -> Option<std::time::SystemTime> {
    std::fs::metadata(path).ok()?.modified().ok()
}

fn bridge_needs_rebuild(repo_root: &Path, bridge_dir: &Path, require_wine_dll: bool) -> bool {
    let Some(dylib_t) = mtime(&bridge_dir.join("arm64-unix/hayt_metal.dylib")) else {
        return true;
    };
    let Some(mast_dylib_t) = mtime(&bridge_dir.join("mast-bridges/hayt-metal/libhayt_metal_mast.dylib")) else {
        return true;
    };
    let Some(mast_conf_t) = mtime(&bridge_dir.join("mast-bridges/hayt-metal/bridge.conf")) else {
        return true;
    };
    let mut built = dylib_t.min(mast_dylib_t).min(mast_conf_t);
    if require_wine_dll {
        let Some(so_t) = mtime(&bridge_dir.join("aarch64-unix/hayt_metal.so")) else {
            return true;
        };
        let Some(dll_t) = mtime(&bridge_dir.join("aarch64-windows/hayt_metal.dll")) else {
            return true;
        };
        built = built.min(so_t).min(dll_t);
    }
    for rel in [
        "tools/macos/build-metal-bridge.sh",
        "tools/metal/fg-projection/projected.h",
    ] {
        if mtime(&repo_root.join(rel)).is_some_and(|t| t > built) {
            return true;
        }
    }
    if let Ok(entries) = std::fs::read_dir(repo_root.join("bridge/metal")) {
        for entry in entries.flatten() {
            let p = entry.path();
            if let Some(ext) = p.extension().and_then(|e| e.to_str())
                && matches!(ext, "h" | "m" | "c")
                && mtime(&p).is_some_and(|t| t > built)
            {
                return true;
            }
        }
    }
    false
}

fn resolve_fsr4_root(
    repo_root: &Path,
    bridge_dir: &Path,
    resolved: Option<&ResolvedConfig>,
) -> Option<PathBuf> {
    if let Some(cfg) = resolved {
        let raw = cfg.get("HAYT_FSR4_ROOT").trim();
        if !raw.is_empty() {
            return Some(PathBuf::from(raw));
        }
    }
    if let Ok(raw) = std::env::var("HAYT_FSR4_ROOT")
        && !raw.trim().is_empty()
    {
        return Some(PathBuf::from(raw.trim()));
    }
    for note in [
        bridge_dir.join("fsr4-root"),
        repo_root.join("target/metal-arm64-fsr4/fsr4-root"),
    ] {
        if let Ok(text) = std::fs::read_to_string(&note)
            && let Some(line) = text.lines().next()
        {
            let trimmed = line.trim();
            if trimmed.starts_with('/') {
                let p = PathBuf::from(trimmed);
                if p.is_dir() {
                    return Some(p);
                }
            }
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let v53 = Path::new(&home).join("Library/Application Support/Hayt/fsr4-native-macos-v5.3");
        if v53.is_dir() {
            return Some(v53);
        }
    }
    None
}

fn ensure_metal_bridge(
    repo_root: &Path,
    bridge_dir: &Path,
    is_fsr4: bool,
    require_wine_dll: bool,
) -> Result<()> {
    if !bridge_needs_rebuild(repo_root, bridge_dir, require_wine_dll) {
        return Ok(());
    }
    let cc_arg: String = if require_wine_dll {
        let mingw = find_llvm_mingw(repo_root)
            .context("llvm-mingw (arm64ec-w64-mingw32-clang) not found; run ./setup.sh --wine or set HAYT_LLVM_MINGW")?;
        mingw.join("bin/arm64ec-w64-mingw32-clang").to_string_lossy().into_owned()
    } else if let Some(mingw) = find_llvm_mingw(repo_root) {
        mingw.join("bin/arm64ec-w64-mingw32-clang").to_string_lossy().into_owned()
    } else {
        "none".to_owned()
    };
    eprintln!("hayt: building ARM64 Metal bridge -> {}", bridge_dir.display());
    let mut cmd = Command::new("sh");
    cmd.arg(repo_root.join("tools/macos/build-metal-bridge.sh"))
        .arg(bridge_dir)
        .arg(&cc_arg)
        .current_dir(repo_root);
    if is_fsr4 {
        cmd.env("HAYT_BUILD_FSR4", "1");
        if let Some(fsr_root) = resolve_fsr4_root(repo_root, bridge_dir, None) {
            cmd.env("HAYT_FSR4_ROOT", &fsr_root);
        }
    }
    let status = cmd.status().context("building ARM64 Metal bridge")?;
    if !status.success() {
        bail!("ARM64 Metal bridge build failed (exit {:?})", status.code());
    }
    Ok(())
}

fn ensure_arm64ec_runtime(repo_root: &Path, rt_exe: &Path) -> Result<()> {
    if !runtime_needs_rebuild(repo_root, rt_exe) {
        return Ok(());
    }
    let mingw = find_llvm_mingw(repo_root)
        .context("llvm-mingw not found to build hayt-rt.exe; run ./setup.sh or set HAYT_LLVM_MINGW")?;
    let sdk = find_arm64ec_sdk(repo_root)
        .context("ARM64EC SDK not found to build hayt-rt.exe; run ./setup.sh or set HAYT_ARM64EC_SDK")?;
    eprintln!("hayt: building ARM64EC runtime -> {}", rt_exe.display());
    let status = Command::new("cargo")
        .args([
            "build",
            "--release",
            "--target",
            "arm64ec-pc-windows-msvc",
            "-p",
            "hayt-runtime",
        ])
        .current_dir(repo_root)
        .env("HAYT_LLVM_MINGW", &mingw)
        .env("HAYT_ARM64EC_SDK", &sdk)
        .status()
        .context("building arm64ec hayt-rt.exe")?;
    if !status.success() || !rt_exe.is_file() {
        bail!("failed to build ARM64EC runtime at {}", rt_exe.display());
    }
    Ok(())
}

fn ensure_host_runtime(repo_root: &Path, rt_bin: &Path) -> Result<()> {
    if !runtime_needs_rebuild(repo_root, rt_bin) {
        return Ok(());
    }
    eprintln!("hayt: building native host runtime for prewarm -> {}", rt_bin.display());
    let status = Command::new("cargo")
        .args(["build", "--release", "-p", "hayt-runtime"])
        .current_dir(repo_root)
        .status()
        .context("building native host hayt-rt")?;
    if !status.success() || !rt_bin.is_file() {
        bail!("failed to build native host runtime at {}", rt_bin.display());
    }
    Ok(())
}

fn arm64_wine_runtime_env(
    gpu_family: u32,
    existing: impl Fn(&str) -> Option<String>,
) -> Vec<(&'static str, String)> {
    const BASE_OVERRIDES: &str = "mscoree,mshtml=;winedbg.exe=d;d3d12,d3d12core,dxgi=b";
    let overrides = match existing("WINEDLLOVERRIDES") {
        Some(prev) if !prev.is_empty() => format!("{BASE_OVERRIDES};{prev}"),
        _ => BASE_OVERRIDES.to_owned(),
    };
    let mut env = vec![
        (
            "LMISXH_AKMOCL_EFLAGS",
            existing("LMISXH_AKMOCL_EFLAGS").unwrap_or_else(|| "0".to_owned()),
        ),
        (
            "WINEMSYNC",
            existing("WINEMSYNC").unwrap_or_else(|| "1".to_owned()),
        ),
        (
            "FEX_MULTIBLOCK",
            existing("FEX_MULTIBLOCK").unwrap_or_else(|| "1".to_owned()),
        ),
        (
            "FEX_DISKCACHE",
            existing("FEX_DISKCACHE").unwrap_or_else(|| "1".to_owned()),
        ),
        (
            "FEX_DISABLEL2CACHE",
            existing("FEX_DISABLEL2CACHE").unwrap_or_else(|| "1".to_owned()),
        ),
        (
            "FEX_DISKCACHEMAXFILESIZE",
            existing("FEX_DISKCACHEMAXFILESIZE").unwrap_or_else(|| "4294967296".to_owned()),
        ),
        (
            "WINEDEBUG",
            existing("WINEDEBUG").unwrap_or_else(|| "-all".to_owned()),
        ),
        ("WINEDLLOVERRIDES", overrides),
    ];
    // Without AFP the translator does not write FPCR each time the title calls native code. Apple family 9 (M3 and
    // M4); its author measured it on an M4 only. RPRES goes with it: its estimates of 1/x and 1/sqrt(x) have the 12 bits
    // that x86's have only in AFP's mode, else 8, and the translator would take those for good. It divides then, as on an
    // M1. A value of one's own wins.
    if gpu_family == 9 && existing("FEX_HOSTFEATURES").is_none() {
        env.push(("FEX_HOSTFEATURES", "disableafp,disablerpres".to_owned()));
    }
    env
}

fn collect_recent_mast_crash_logs(
    container: &Path,
    started_at: std::time::SystemTime,
) -> Vec<(String, PathBuf)> {
    let cutoff = started_at
        .checked_sub(std::time::Duration::from_secs(2))
        .unwrap_or(started_at);
    let saves_dir = container.join("hayt/saves");
    let mut out = Vec::new();
    let Ok(entries) = std::fs::read_dir(&saves_dir) else {
        return out;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let log = path.join("crashes.log");
        let Ok(meta) = std::fs::metadata(&log) else {
            continue;
        };
        if !meta.is_file() || meta.len() == 0 {
            continue;
        }
        let Ok(modified) = meta.modified() else {
            continue;
        };
        if modified >= cutoff {
            let title_id = entry.file_name().to_string_lossy().into_owned();
            out.push((title_id, log));
        }
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

fn report_mast_crash_logs(
    container: &Path,
    saves_root: Option<&Path>,
    started_at: std::time::SystemTime,
    log_path: Option<&Path>,
) {
    for (title_id, container_log) in collect_recent_mast_crash_logs(container, started_at) {
        let synced_log = saves_root
            .map(|root| root.join(&title_id).join("crashes.log"))
            .filter(|p| p.is_file())
            .unwrap_or_else(|| container_log.clone());
        let mut summary = format!(
            "hayt: guest crash log ({title_id}): {}\n",
            synced_log.display()
        );
        if let Ok(text) = std::fs::read_to_string(&container_log) {
            let lines: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
            let start = lines.len().saturating_sub(25);
            for line in &lines[start..] {
                summary.push_str("  ");
                summary.push_str(line);
                summary.push('\n');
            }
        }
        eprint!("{summary}");
        if let Some(path) = log_path {
            use std::io::Write;
            if let Ok(mut file) = std::fs::OpenOptions::new().append(true).open(path) {
                let _ = file.write_all(summary.as_bytes());
            }
        }
    }
}

fn same_dir(a: &Path, b: &Path) -> bool {
    match (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
        (Ok(ca), Ok(cb)) => ca == cb,
        _ => a == b,
    }
}

fn copy_dir_incremental(
    src: &Path,
    dst: &Path,
    overwrite: impl Fn(&std::fs::Metadata, &std::fs::Metadata) -> bool + Copy,
) -> std::io::Result<usize> {
    std::fs::create_dir_all(dst)?;
    let mut copied = 0usize;
    for entry in std::fs::read_dir(src)? {
        let entry = entry?;
        let ty = entry.file_type()?;
        let src_path = entry.path();
        let dst_path = dst.join(entry.file_name());
        if ty.is_dir() {
            copied += copy_dir_incremental(&src_path, &dst_path, overwrite)?;
        } else if ty.is_file() {
            let src_meta = entry.metadata()?;
            let should_copy = match std::fs::metadata(&dst_path) {
                Ok(dst_meta) => overwrite(&src_meta, &dst_meta),
                Err(_) => true,
            };
            if should_copy {
                std::fs::copy(&src_path, &dst_path)?;
                copied += 1;
            }
        }
    }
    Ok(copied)
}

fn clone_dir_cow_or_copy(src: &Path, dst: &Path) -> std::io::Result<usize> {
    if let Some(parent) = dst.parent() {
        std::fs::create_dir_all(parent)?;
    }
    #[cfg(target_os = "macos")]
    {
        if Command::new("/bin/cp")
            .args(["-cR"])
            .arg(src)
            .arg(dst)
            .status()
            .is_ok_and(|s| s.success())
        {
            return Ok(1);
        }
        let _ = std::fs::remove_dir_all(dst);
    }
    copy_dir_incremental(src, dst, |_, _| true)
}

fn sync_mast_cache_in(host_cache: &Path, container: &Path) -> usize {
    let guest_cache = container.join("hayt/cache");
    if !host_cache.is_dir() || same_dir(host_cache, &guest_cache) {
        return 0;
    }
    if std::fs::create_dir_all(&guest_cache).is_err() {
        return 0;
    }
    let mut synced = 0usize;
    let src_shaders = host_cache.join("shaders");
    if src_shaders.is_dir()
        && let Ok(entries) = std::fs::read_dir(&src_shaders)
    {
        let dst_shaders = guest_cache.join("shaders");
        let _ = std::fs::create_dir_all(&dst_shaders);
        for entry in entries.flatten() {
            if !entry.file_type().is_ok_and(|t| t.is_dir()) {
                continue;
            }
            let src_bucket = entry.path();
            let dst_bucket = dst_shaders.join(entry.file_name());
            let res = if dst_bucket.is_dir() {
                copy_dir_incremental(&src_bucket, &dst_bucket, |s, d| s.len() != d.len())
            } else {
                clone_dir_cow_or_copy(&src_bucket, &dst_bucket)
            };
            match res {
                Ok(n) => synced += n,
                Err(err) => eprintln!(
                    "hayt: warning: failed to sync shader bucket {} into Mast cache: {err}",
                    src_bucket.display()
                ),
            }
        }
    }
    let src_pipes = host_cache.join("pipelines");
    if src_pipes.is_dir() {
        let dst_pipes = guest_cache.join("pipelines");
        match copy_dir_incremental(&src_pipes, &dst_pipes, |s, d| {
            s.len() != d.len()
                || matches!((s.modified(), d.modified()), (Ok(sm), Ok(dm)) if sm > dm)
        }) {
            Ok(n) => synced += n,
            Err(err) => eprintln!("hayt: warning: failed to sync pipelines into Mast cache: {err}"),
        }
    }
    if synced > 0 {
        eprintln!(
            "hayt: synced Mast shader cache <- {} ({synced} items)",
            host_cache.display()
        );
    }
    synced
}

fn sync_mast_cache_out(container: &Path, host_cache: &Path) -> usize {
    let guest_cache = container.join("hayt/cache");
    if !guest_cache.is_dir() || same_dir(host_cache, &guest_cache) {
        return 0;
    }
    if std::fs::create_dir_all(host_cache).is_err() {
        return 0;
    }
    let mut synced = 0usize;
    let src_shaders = guest_cache.join("shaders");
    if src_shaders.is_dir()
        && let Ok(entries) = std::fs::read_dir(&src_shaders)
    {
        let dst_shaders = host_cache.join("shaders");
        let _ = std::fs::create_dir_all(&dst_shaders);
        for entry in entries.flatten() {
            if !entry.file_type().is_ok_and(|t| t.is_dir()) {
                continue;
            }
            let src_bucket = entry.path();
            let dst_bucket = dst_shaders.join(entry.file_name());
            let res = if dst_bucket.is_dir() {
                copy_dir_incremental(&src_bucket, &dst_bucket, |_, _| false)
            } else {
                clone_dir_cow_or_copy(&src_bucket, &dst_bucket)
            };
            match res {
                Ok(n) => synced += n,
                Err(err) => eprintln!(
                    "hayt: warning: failed to sync shader bucket {} out of Mast cache: {err}",
                    src_bucket.display()
                ),
            }
        }
    }
    let src_pipes = guest_cache.join("pipelines");
    if src_pipes.is_dir() {
        let dst_pipes = host_cache.join("pipelines");
        match copy_dir_incremental(&src_pipes, &dst_pipes, |s, d| {
            s.len() > d.len()
                || matches!((s.modified(), d.modified()), (Ok(sm), Ok(dm)) if sm > dm)
        }) {
            Ok(n) => synced += n,
            Err(err) => {
                eprintln!("hayt: warning: failed to sync pipelines out of Mast cache: {err}")
            }
        }
    }
    if synced > 0 {
        eprintln!(
            "hayt: synced Mast shader cache -> {} ({synced} items)",
            host_cache.display()
        );
    }
    synced
}

#[derive(Debug, Default, PartialEq, Eq)]
struct SavesSyncOutcome {
    saves_dir: Option<PathBuf>,
    notices: Vec<String>,
}

fn parse_saves_sync_output(stdout: &[u8], stderr: &[u8]) -> SavesSyncOutcome {
    let stdout_s = String::from_utf8_lossy(stdout);
    let trimmed = stdout_s.trim();
    let saves_dir = (!trimmed.is_empty()).then(|| PathBuf::from(trimmed));
    let notices = String::from_utf8_lossy(stderr)
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .map(str::to_owned)
        .collect();
    SavesSyncOutcome { saves_dir, notices }
}

fn format_saves_session_lines(
    outcome: &SavesSyncOutcome,
    guest_saves_dir: Option<&str>,
) -> Vec<String> {
    let mut lines = outcome.notices.clone();
    if let Some(dir) = &outcome.saves_dir {
        if let Some(guest) = guest_saves_dir {
            lines.push(format!("saves folder: {} (mirrored to {guest})", dir.display()));
        } else {
            lines.push(format!("saves folder: {}", dir.display()));
        }
    }
    lines
}

fn format_doctor_arm64ec_runtime(built: bool, mast_only: bool) -> &'static str {
    if built {
        "ok"
    } else if mast_only {
        "not built (not needed with Mast)"
    } else {
        "not built (auto-built on `hayt run`)"
    }
}

fn format_doctor_metal_bridge(
    so_ok: bool,
    dll_ok: bool,
    mast_ok: bool,
    mast_native_ok: bool,
    mast_only: bool,
) -> String {
    let suffix = if !dll_ok && mast_only {
        " (dll not needed with Mast)"
    } else {
        ""
    };
    format!(
        "so={} dll={} mast={} mast_native={}{suffix}",
        if so_ok { "ok" } else { "missing" },
        if dll_ok { "ok" } else { "missing" },
        if mast_ok { "ok" } else { "missing" },
        if mast_native_ok { "ok" } else { "missing" },
    )
}

fn sync_mast_saves(
    repo_root: &Path,
    resolved: &ResolvedConfig,
    container: &Path,
    action: &str,
) -> SavesSyncOutcome {
    if resolved.get("HAYT_SAVES_FOLDER") == "0" || !resolved.get("HAYT_DATA_DIR").is_empty() {
        return SavesSyncOutcome::default();
    }
    let script = repo_root.join("tools/macos/saves-folder.sh");
    if !script.is_file() {
        return SavesSyncOutcome::default();
    }
    let mast_saves = container.join("hayt/saves");
    match Command::new("sh")
        .arg(&script)
        .arg(action)
        .arg(&mast_saves)
        .current_dir(repo_root)
        .output()
    {
        Ok(out) if out.status.success() => parse_saves_sync_output(&out.stdout, &out.stderr),
        Ok(out) => {
            let msg = String::from_utf8_lossy(&out.stderr).trim().to_owned();
            eprintln!(
                "hayt: warning: saves-folder.sh {action} failed ({}): {msg}",
                out.status
            );
            SavesSyncOutcome::default()
        }
        Err(err) => {
            eprintln!("hayt: warning: could not run saves-folder.sh {action}: {err}");
            SavesSyncOutcome::default()
        }
    }
}

fn prepare_saves_folder(repo_root: &Path, resolved: &ResolvedConfig) -> SavesSyncOutcome {
    if resolved.get("HAYT_SAVES_FOLDER") == "0" || !resolved.get("HAYT_DATA_DIR").is_empty() {
        return SavesSyncOutcome::default();
    }
    let script = repo_root.join("tools/macos/saves-folder.sh");
    if !script.is_file() {
        return SavesSyncOutcome::default();
    }
    let Ok(out) = Command::new("sh")
        .arg(&script)
        .arg("prepare")
        .current_dir(repo_root)
        .output()
    else {
        return SavesSyncOutcome::default();
    };
    if !out.status.success() {
        return SavesSyncOutcome::default();
    }
    parse_saves_sync_output(&out.stdout, &out.stderr)
}

fn run_doctor(repo_root: &Path, as_json: bool) -> Result<()> {
    let host = HostCaps::detect(repo_root, None);
    let wine = find_arm64_wine(repo_root);
    let wine_dir = wine.as_deref().and_then(Path::parent).and_then(Path::parent);
    let arm64_wine_loader_sdk = wine_dir.and_then(wine_loader_sdk_major);
    let crossarch_compatible = wine_dir.is_some_and(|dir| {
        dir.join("lib/external/CrossArchitecture.framework").is_dir()
            && dir.join("lib/wine/aarch64-unix/libcrossarchitecture.so").is_file()
            && dir.join("lib/wine/aarch64-windows/libcrossarchitecture.dll").is_file()
            && wine_loader_supports_crossarch(dir)
    });
    let mast = find_mast_framework(repo_root);
    let sdk = find_arm64ec_sdk(repo_root);
    let mingw = find_llvm_mingw(repo_root);
    let rt_exe = repo_root.join("target/arm64ec-pc-windows-msvc/release/hayt-rt.exe");
    let x64_rt_exe = repo_root.join("target/x86_64-pc-windows-gnullvm/release/hayt-rt.exe");
    let bridge_so = repo_root.join("target/metal-arm64/aarch64-unix/hayt_metal.so");
    let bridge_dll = repo_root.join("target/metal-arm64/aarch64-windows/hayt_metal.dll");
    let mast_plug = repo_root.join("target/metal-arm64/mast-bridges/hayt-metal/libhayt_metal_mast.dylib");
    let mast_native_plug =
        repo_root.join("target/metal-arm64/mast-bridges/hayt-native/libhayt_native_mast.dylib");
    let mast_external_bridges_ok = mast
        .as_deref()
        .is_some_and(|fw| mast_allows_external_bridges(repo_root, fw));
    let mast_version = mast.as_deref().and_then(mast_version_for_framework);
    let mast_needs_upgrade = mast
        .as_deref()
        .and_then(|fw| stock_mast_upgrade_needed(repo_root, fw))
        .is_some();
    let low_power = low_power_mode_on();
    let chromium = detect_chromium_gpu_helpers();

    if as_json {
        let mast_ver_json = match &mast_version {
            Some(v) => format!("\"{}\"", json_escape(v)),
            None => "null".to_owned(),
        };
        let sdk_json = match arm64_wine_loader_sdk {
            Some(v) => v.to_string(),
            None => "null".to_owned(),
        };
        println!(
            "{{\n  \"host\": \"{}\",\n  \"gpu_family\": {},\n  \"chip_tier\": \"{}\",\n  \"fanless\": {},\n  \"ram_gb\": {},\n  \"macos_major\": {},\n  \"runtime\": \"{}\",\n  \"arm64_wine\": {},\n  \"arm64_wine_loader_sdk\": {},\n  \"crossarch_compatible\": {},\n  \"mast_framework\": {},\n  \"mast_external_bridges_ok\": {},\n  \"mast_version\": {},\n  \"mast_needs_upgrade\": {},\n  \"arm64ec_sdk\": {},\n  \"arm64ec_runtime\": {},\n  \"x86_64_runtime\": {},\n  \"llvm_mingw\": {},\n  \"bridge_so\": {},\n  \"bridge_dll\": {},\n  \"mast_bridge\": {},\n  \"mast_native_bridge\": {},\n  \"fsr4_installed\": {},\n  \"redstone_installed\": {},\n  \"low_power_mode\": {},\n  \"chromium_gpu_helpers\": {}\n}}",
            host.summary(),
            host.gpu_family,
            host.chip_tier.as_str(),
            host.fanless,
            host.ram_gb,
            host.macos_major,
            host.runtime.as_str(),
            wine.is_some(),
            sdk_json,
            crossarch_compatible,
            mast.is_some(),
            mast_external_bridges_ok,
            mast_ver_json,
            mast_needs_upgrade,
            sdk.is_some(),
            rt_exe.is_file(),
            x64_rt_exe.is_file(),
            mingw.is_some(),
            bridge_so.is_file(),
            bridge_dll.is_file(),
            mast_plug.is_file(),
            mast_native_plug.is_file(),
            host.fsr4_installed,
            host.redstone_installed,
            low_power.map(|b| b.to_string()).unwrap_or_else(|| "null".to_owned()),
            chromium.len(),
        );
        return Ok(());
    }

    let missing_wine_note = if mast.is_some() && mast_external_bridges_ok {
        "not installed (optional with Mast)"
    } else {
        "MISSING (run ./setup.sh --wine)"
    };
    println!("Hayt Doctor");
    println!("  host:            {}", host.summary());
    println!(
        "  arm64 wine:      {}",
        wine.as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| missing_wine_note.to_owned())
    );
    if wine.is_some() {
        let note = match (arm64_wine_loader_sdk, crossarch_compatible) {
            (Some(sdk), _) if sdk < 13 => format!(
                "incompatible with macOS SDK {sdk} loader (< 13.0; use --runtime mast or --runtime fex, or rebuild with an SDK 13+ signed loader)"
            ),
            (Some(sdk), true) => format!("ok (loader SDK {sdk})"),
            (Some(sdk), false) => format!("not staged (loader SDK {sdk} supports it)"),
            (None, true) => "ok".to_owned(),
            (None, false) => "not staged".to_owned(),
        };
        println!("  crossarch:       {note}");
    }
    println!(
        "  mast framework:  {}",
        mast.as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "not installed (run ./setup.sh or brew install --cask metalsharp/tap/mast)".to_owned())
    );
    if mast.is_some() {
        println!(
            "  mast bridges ok: {}",
            if mast_external_bridges_ok {
                "ok (disable-library-validation or local signed host)"
            } else {
                "needs upstream disable-library-validation or local dev signing"
            }
        );
        if let Some(ver) = &mast_version {
            let wanted = recommended_mast_version(repo_root);
            println!(
                "  mast version:    {}",
                if mast_needs_upgrade {
                    format!(
                        "{ver} (OUTDATED — run ./target/release/hayt install mast to upgrade to {wanted}+)"
                    )
                } else {
                    format!("{ver} (ok)")
                }
            );
        }
    }
    println!(
        "  arm64ec sdk:     {}",
        sdk.as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| missing_wine_note.to_owned())
    );
    println!(
        "  llvm-mingw:      {}",
        mingw
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| missing_wine_note.to_owned())
    );
    println!(
        "  shaders:         Direct-AIR 2.7 (built-in, no MSC required)"
    );
    let mast_only = mast.is_some() && mast_external_bridges_ok && wine.is_none();
    println!(
        "  arm64ec runtime: {}",
        format_doctor_arm64ec_runtime(rt_exe.is_file(), mast_only)
    );
    println!(
        "  x86_64 runtime:  {}",
        if x64_rt_exe.is_file() { "ok" } else { "not built (auto-built on `hayt run --runtime mast`)" }
    );
    println!(
        "  metal bridge:    {}",
        format_doctor_metal_bridge(
            bridge_so.is_file(),
            bridge_dll.is_file(),
            mast_plug.is_file(),
            mast_native_plug.is_file(),
            mast_only,
        )
    );
    println!(
        "  fsr4 runtime:    {}",
        if host.fsr4_installed {
            "installed"
        } else {
            "not installed (run ./target/release/hayt install fsr4)"
        }
    );
    println!(
        "  redstone fg:     {}",
        if host.redstone_installed {
            "installed"
        } else {
            "not installed (run ./target/release/hayt install redstone)"
        }
    );
    if let Some(lp) = low_power {
        println!(
            "  low power mode:  {}",
            if lp { "ON (disable for benchmarking)" } else { "off" }
        );
    }
    if !chromium.is_empty() {
        println!(
            "  warning:         active Chromium GPU helper(s) detected ({}) — close before A/B benchmarking",
            chromium.join(", ")
        );
    }
    Ok(())
}

fn bench_python_candidates() -> &'static [&'static str] {
    &[
        "python3",
        "/opt/homebrew/bin/python3.13",
        "/opt/homebrew/bin/python3.12",
        "/opt/homebrew/bin/python3.11",
        "/opt/homebrew/bin/python3",
        "/usr/local/bin/python3.13",
        "/usr/local/bin/python3.12",
        "/usr/local/bin/python3.11",
        "/usr/local/bin/python3",
    ]
}

fn python_is_311_or_newer(candidate: &str) -> bool {
    Command::new(candidate)
        .args(["-c", "import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

fn resolve_bench_python(override_val: Option<&str>, probe: impl Fn(&str) -> bool) -> OsString {
    if let Some(explicit) = override_val.map(str::trim).filter(|s| !s.is_empty()) {
        return OsString::from(explicit);
    }
    for candidate in bench_python_candidates() {
        if probe(candidate) {
            return OsString::from(candidate);
        }
    }
    OsString::from("python3")
}

fn find_bench_python() -> OsString {
    let explicit = std::env::var("HAYT_PYTHON").ok();
    resolve_bench_python(explicit.as_deref(), python_is_311_or_newer)
}

fn run_bench(repo_root: &Path, subcommand: &str, args: &[String]) -> Result<ExitCode> {
    let script = match subcommand {
        "run" => "run_bench.py",
        "ab" => "ab_pr.py",
        "score" => "score_log.py",
        "report" => "report_bench.py",
        "compare" => "compare_visuals.py",
        "flicker" => "check_burst_flicker.py",
        other => bail!(
            "unknown bench subcommand '{other}' (expected: run, ab, score, report, compare, flicker)"
        ),
    };
    let path = repo_root.join("tools/bench").join(script);
    if !path.is_file() {
        bail!("benchmark script missing at {}", path.display());
    }
    let python = find_bench_python();
    let status = Command::new(&python)
        .arg(&path)
        .args(args)
        .env("HAYT_REPO_ROOT", repo_root)
        .status()
        .with_context(|| format!("executing {} with {}", path.display(), python.to_string_lossy()))?;
    Ok(ExitCode::from(status.code().unwrap_or(1) as u8))
}

fn git_short_sha(repo_root: &Path) -> Option<String> {
    let out = Command::new("git")
        .args(["rev-parse", "--short", "HEAD"])
        .current_dir(repo_root)
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8_lossy(&out.stdout).trim().to_owned();
    (!s.is_empty()).then_some(s)
}

fn collect_host_health(repo_root: &Path) -> HostHealthSnapshot {
    let mast = find_mast_framework(repo_root);
    let mast_version = mast.as_deref().and_then(mast_version_for_framework);
    let mast_needs_upgrade = mast
        .as_deref()
        .and_then(|fw| stock_mast_upgrade_needed(repo_root, fw))
        .is_some();
    HostHealthSnapshot {
        hayt_version: env!("CARGO_PKG_VERSION").to_owned(),
        git_short_sha: git_short_sha(repo_root),
        low_power_mode: low_power_mode_on(),
        chromium_gpu_helpers: detect_chromium_gpu_helpers(),
        mast_version,
        mast_needs_upgrade,
        recommended_mast_version: Some(recommended_mast_version(repo_root)),
    }
}

fn confirm_action(prompt: &str, yes: bool) -> Result<bool> {
    if yes {
        return Ok(true);
    }
    if !std::io::stdin().is_terminal() {
        eprintln!("hayt: confirmation required: {prompt}");
        eprintln!("hayt: re-run interactively and type 'y', or pass --yes to confirm.");
        return Ok(false);
    }
    eprint!("{prompt} [y/N]: ");
    let _ = std::io::stderr().flush();
    let mut line = String::new();
    std::io::stdin()
        .read_line(&mut line)
        .context("reading confirmation response")?;
    let ans = line.trim().to_ascii_lowercase();
    Ok(matches!(ans.as_str(), "y" | "yes"))
}

fn resolve_safe_mode(safe: bool, safe_full: bool) -> SafeMode {
    if safe_full {
        SafeMode::Full
    } else if safe {
        SafeMode::Fast
    } else {
        SafeMode::Off
    }
}

#[cfg(any(target_os = "macos", test))]
const REDSTONE_SUPPORTED_SIZES: &[&str] = &[
    "1280x720",
    "1664x936",
    "1728x1080",
    "1920x1080",
    "2304x1440",
    "2560x1440",
    "2560x1600",
    "3440x1440",
    "3840x2160",
];

#[cfg(any(target_os = "macos", test))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RedstoneNeuralStatus {
    Ready,
    FailedThisHost,
    NeedsRebuild { stale_build: bool },
    UnsupportedSize,
}

#[cfg(any(target_os = "macos", test))]
fn inspect_redstone_neural_status(
    redstone_root: &Path,
    size: &str,
    chip: &str,
    build: &str,
) -> RedstoneNeuralStatus {
    if !REDSTONE_SUPPORTED_SIZES.contains(&size) {
        return RedstoneNeuralStatus::UnsupportedSize;
    }
    let dir = redstone_root.join("neural").join(size);
    let mark_path = dir.join("redstone.json");
    if !mark_path.is_file() || !dir.join("neural.metal").is_file() || !dir.join("plan.json").is_file()
    {
        return RedstoneNeuralStatus::NeedsRebuild { stale_build: false };
    }
    for part in ["look", "flow2", "flow3", "flow4", "blend"] {
        if !dir
            .join(format!("{part}.mlpackage"))
            .join("Manifest.json")
            .is_file()
        {
            return RedstoneNeuralStatus::NeedsRebuild { stale_build: false };
        }
    }
    let Ok(raw) = std::fs::read_to_string(&mark_path) else {
        return RedstoneNeuralStatus::NeedsRebuild { stale_build: false };
    };
    let Some(tested_body) = extract_json_object_body(&raw, "tested") else {
        return RedstoneNeuralStatus::NeedsRebuild { stale_build: false };
    };
    if tested_body.trim().is_empty() {
        return RedstoneNeuralStatus::NeedsRebuild { stale_build: false };
    }
    let t_chip = extract_json_string_field(tested_body, "chip").unwrap_or_default();
    let t_build = extract_json_string_field(tested_body, "build").unwrap_or_default();
    if t_chip != chip || t_build != build {
        return RedstoneNeuralStatus::NeedsRebuild { stale_build: true };
    }
    match extract_json_bool_field(tested_body, "ok") {
        Some(true) => {
            let paced_ok = extract_json_f64_field(tested_body, "paced").is_some_and(|ms| ms > 0.0);
            if paced_ok {
                RedstoneNeuralStatus::Ready
            } else {
                RedstoneNeuralStatus::NeedsRebuild { stale_build: false }
            }
        }
        Some(false) => RedstoneNeuralStatus::FailedThisHost,
        None => RedstoneNeuralStatus::NeedsRebuild { stale_build: false },
    }
}

#[cfg(any(target_os = "macos", test))]
fn extract_json_object_body<'a>(json: &'a str, key: &str) -> Option<&'a str> {
    let needle = format!("\"{key}\"");
    let pos = json.find(&needle)?;
    let rest = &json[pos + needle.len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    if !after.starts_with('{') {
        return None;
    }
    let mut depth = 0usize;
    let mut in_str = false;
    let mut esc = false;
    for (idx, ch) in after.char_indices() {
        if in_str {
            if esc {
                esc = false;
            } else if ch == '\\' {
                esc = true;
            } else if ch == '"' {
                in_str = false;
            }
            continue;
        }
        match ch {
            '"' => in_str = true,
            '{' => depth += 1,
            '}' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return Some(&after[1..idx]);
                }
            }
            _ => {}
        }
    }
    None
}

#[cfg(any(target_os = "macos", test))]
fn extract_json_field_rest<'a>(obj_body: &'a str, key: &str) -> Option<&'a str> {
    let needle = format!("\"{key}\"");
    let pos = obj_body.find(&needle)?;
    let rest = &obj_body[pos + needle.len()..];
    let colon = rest.find(':')?;
    Some(rest[colon + 1..].trim_start())
}

#[cfg(any(target_os = "macos", test))]
fn extract_json_string_field(obj_body: &str, key: &str) -> Option<String> {
    let after = extract_json_field_rest(obj_body, key)?;
    let inner = after.strip_prefix('"')?;
    let mut out = String::new();
    let mut esc = false;
    for ch in inner.chars() {
        if esc {
            out.push(ch);
            esc = false;
        } else if ch == '\\' {
            esc = true;
        } else if ch == '"' {
            return Some(out);
        } else {
            out.push(ch);
        }
    }
    None
}

#[cfg(any(target_os = "macos", test))]
fn extract_json_bool_field(obj_body: &str, key: &str) -> Option<bool> {
    let after = extract_json_field_rest(obj_body, key)?;
    if after.starts_with("true") {
        Some(true)
    } else if after.starts_with("false") {
        Some(false)
    } else {
        None
    }
}

#[cfg(any(target_os = "macos", test))]
fn extract_json_f64_field(obj_body: &str, key: &str) -> Option<f64> {
    let after = extract_json_field_rest(obj_body, key)?;
    let end = after
        .find(|c: char| !(c.is_ascii_digit() || matches!(c, '.' | '-' | '+' | 'e' | 'E')))
        .unwrap_or(after.len());
    after[..end].parse::<f64>().ok()
}

#[cfg(target_os = "macos")]
fn sysctl_trim(key: &str) -> Option<String> {
    let out = Command::new("/usr/sbin/sysctl")
        .args(["-n", key])
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8_lossy(&out.stdout).trim().to_owned();
    (!s.is_empty()).then_some(s)
}

#[cfg(target_os = "macos")]
fn ensure_redstone_neural_ready(repo_root: &Path, resolved: &ResolvedConfig) {
    if resolved.get("HAYT_METALFX_FG").trim() != "redstone" {
        return;
    }
    if matches!(resolved.get("HAYT_REDSTONE_NEURAL").trim(), "" | "0" | "off") {
        return;
    }
    let root_override = {
        let from_cfg = resolved.get("HAYT_REDSTONE_ROOT").trim();
        if from_cfg.starts_with('/') {
            Some(PathBuf::from(from_cfg))
        } else {
            std::env::var("HAYT_REDSTONE_ROOT")
                .ok()
                .filter(|v| v.starts_with('/'))
                .map(PathBuf::from)
        }
    };
    let redstone_root = match root_override {
        Some(p) => p,
        None => {
            let Ok(home) = std::env::var("HOME") else {
                return;
            };
            PathBuf::from(home).join("Library/Application Support/Hayt/redstone")
        }
    };
    if !redstone_root.join("plan.json").is_file() || !redstone_root.join("amd/model.bin").is_file() {
        return;
    }
    let size = resolved.get("HAYT_OUTPUT").trim();
    let (Some(chip), Some(build)) = (
        sysctl_trim("machdep.cpu.brand_string"),
        sysctl_trim("kern.osversion"),
    ) else {
        return;
    };
    match inspect_redstone_neural_status(&redstone_root, size, &chip, &build) {
        RedstoneNeuralStatus::Ready | RedstoneNeuralStatus::UnsupportedSize => {}
        RedstoneNeuralStatus::FailedThisHost => {
            eprintln!(
                "hayt: AMD Redstone ANE for {size} previously failed verification on this Mac/macOS build; using GPU Redstone"
            );
        }
        RedstoneNeuralStatus::NeedsRebuild { stale_build } => {
            let neural_sh = repo_root.join("bridge/redstone/neural.sh");
            if !neural_sh.is_file() {
                return;
            }
            eprintln!(
                "hayt: preparing AMD Redstone ANE models for {size} (one-time per resolution and macOS build)..."
            );
            let mut cmd = Command::new("/bin/sh");
            cmd.arg(&neural_sh)
                .arg(&redstone_root)
                .args(["--size", size, "--seconds", "3", "--fps", "30", "--record"]);
            if stale_build {
                cmd.arg("--again");
            }
            match cmd.status() {
                Ok(st) if st.success() => {}
                Ok(st) => {
                    eprintln!(
                        "hayt: AMD Redstone ANE verification for {size} exited with {st}; falling back to GPU Redstone"
                    );
                }
                Err(err) => {
                    eprintln!(
                        "hayt: could not run AMD Redstone ANE setup for {size} ({err}); falling back to GPU Redstone"
                    );
                }
            }
        }
    }
}

#[cfg(not(target_os = "macos"))]
fn ensure_redstone_neural_ready(repo_root: &Path, resolved: &ResolvedConfig) {
    let _ = (repo_root, resolved);
}

fn prepare_snap_session(
    manifest_line: &str,
    log_path: Option<&Path>,
) -> Result<(PathBuf, ActiveSnapSession, BTreeMap<String, String>)> {
    let snaps_root = default_snaps_root()
        .context("cannot determine local snaps directory (HOME / XDG_CACHE_HOME unset)")?;
    let session_file = default_active_snap_session_path()
        .context("cannot determine active snap session path")?;
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let snap_dir = snaps_root.join(format!("session-{ts}-{}", std::process::id()));
    let trigger_path = snap_dir.join("trigger");
    let session = ActiveSnapSession {
        snap_dir: snap_dir.clone(),
        trigger_path: trigger_path.clone(),
        log_path: log_path.map(Path::to_path_buf),
        manifest: manifest_line.to_owned(),
        started_at_unix: ts,
        next_seq: 0,
    };
    save_active_snap_session(&session_file, &session)?;
    let mut env = BTreeMap::new();
    env.insert(
        "HAYT_VISUAL_SHOT_DIR".to_owned(),
        snap_dir.display().to_string(),
    );
    env.insert(
        "HAYT_VISUAL_SHOT_TRIGGER".to_owned(),
        trigger_path.display().to_string(),
    );
    Ok((session_file, session, env))
}

#[allow(clippy::too_many_arguments)]
fn post_run_diagnose_and_record(
    repo_root: &Path,
    resolved: &ResolvedConfig,
    status: std::process::ExitStatus,
    captured_log: Option<&Path>,
    crash_tail: Option<&str>,
    safe_mode: SafeMode,
    reset_cache: bool,
    no_workarounds: bool,
) {
    let log_text = captured_log
        .and_then(|p| std::fs::read_to_string(p).ok())
        .unwrap_or_default();
    let exit_code = status.code();
    let summary = parse_session_log(&log_text, crash_tail, exit_code);

    // Update last_known_good after a clean normal gameplay session (>= ~60s, 0 GPU errors, low hitches).
    if status.success()
        && safe_mode == SafeMode::Off
        && !reset_cache
        && !no_workarounds
        && summary.gpu_errors_max == 0
        && !summary.mtl4_halted
        && !summary.mtl4_silent_stall
        && summary.mtl4_queue_replaces == 0
        && summary.handoff_gate_timeouts == 0
        && !summary.fg_presenter_timed_out
        && !summary.late_cb_max_ms.is_some_and(|ms| ms >= 2000)
        && summary.guest_crash_exception.is_none()
        && !summary.jetsam_sigkill
        && !summary.headless_window_error
        && !summary.oom_detected
        && summary.hitches_total < 3
        && summary.stutter_windows < 3
        && summary.gameplay_windows >= 12
        && let Some(path) = default_workarounds_path()
    {
        let mut wf = load_workarounds(&path).unwrap_or_default();
        let sha = git_short_sha(repo_root).unwrap_or_default();
        wf.record_last_known_good(env!("CARGO_PKG_VERSION"), &sha, resolved);
        let _ = save_workarounds(&path, &wf);
    }

    let failed = !status.success()
        || summary.gpu_errors_max > 0
        || summary.mtl4_halted
        || summary.mtl4_silent_stall
        || summary.handoff_gate_timeouts > 0
        || summary.fg_presenter_timed_out
        || summary.guest_crash_exception.is_some()
        || summary.jetsam_sigkill
        || summary.headless_window_error
        || summary.oom_detected
        || summary.access_revoked;
    if failed {
        let health = collect_host_health(repo_root);
        let wf = load_active_workarounds(!no_workarounds, None);
        let report = analyze_session(
            &log_text,
            crash_tail,
            exit_code,
            resolved,
            &health,
            &wf,
            None,
            None,
        );
        if let Some(banner) = report.format_exit_banner() {
            eprint!("{banner}");
        }
    }
}

fn scan_json_f64_values(text: &str, key_needle: &str) -> Vec<f64> {
    let mut out = Vec::new();
    let mut rest = text;
    while let Some(idx) = rest.find(key_needle) {
        let after = rest[idx + key_needle.len()..].trim_start();
        let num: String = after
            .chars()
            .take_while(|c| c.is_ascii_digit() || matches!(c, '.' | '-'))
            .collect();
        if let Ok(v) = num.parse::<f64>() {
            out.push(v);
        }
        rest = &rest[idx + key_needle.len()..];
    }
    out
}

fn enrich_snap_flicker_metrics(repo_root: &Path, summary: &mut SnapSessionSummary) {
    if summary.burst_count == 0 {
        return;
    }
    let script = repo_root.join("tools/bench/check_burst_flicker.py");
    if !script.is_file() {
        return;
    }
    let out_dir = Path::new(&summary.snap_dir_local).join("analysis");
    if ensure_outside_repo(&out_dir).is_err() {
        return;
    }
    let python = find_bench_python();
    let Ok(out) = Command::new(python)
        .arg(&script)
        .arg(&summary.snap_dir_local)
        .arg("--out")
        .arg(&out_dir)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .output()
    else {
        return;
    };
    if !out.status.success() {
        return;
    }
    let Ok(text) = std::fs::read_to_string(out_dir.join("blink-report.json")) else {
        return;
    };
    for v in scan_json_f64_values(&text, "\"worst_blink_tile_mean\":") {
        summary.worst_blink_tile = Some(summary.worst_blink_tile.map_or(v, |cur| cur.max(v)));
    }
    for v in scan_json_f64_values(&text, "\"min_adj_ssim\":") {
        summary.min_ssim = Some(summary.min_ssim.map_or(v, |cur| cur.min(v)));
    }
}

#[allow(clippy::too_many_arguments)]
fn run_diagnose(
    repo_root: &Path,
    log: Option<PathBuf>,
    profile: &str,
    host: Option<&str>,
    overrides: &[String],
    symptom_raw: Option<&str>,
    as_json: bool,
    issue: bool,
    open_issue: bool,
    confirmed_workaround: Option<&str>,
    snaps: bool,
    no_workarounds: bool,
    exit_code: Option<i32>,
) -> Result<ExitCode> {
    let symptom = symptom_raw.map(SymptomCategory::parse).transpose()?;
    let kv = parse_kv_overrides(overrides)?;
    let resolved = resolve_cli_config_with(
        repo_root,
        profile,
        host,
        None,
        kv,
        &[],
        host.is_none(),
        SafeMode::Off,
        !no_workarounds,
    )?;
    let log_path = log.or_else(default_last_session_log_path);
    let log_text = match &log_path {
        Some(p) if p.is_file() => std::fs::read_to_string(p).unwrap_or_default(),
        _ => String::new(),
    };
    let health = collect_host_health(repo_root);
    let wf = load_active_workarounds(!no_workarounds, host);

    let mut snap_summary = if snaps {
        default_snaps_root().and_then(|root| scan_latest_snap_session(&root))
    } else {
        None
    };
    if let Some(ref mut s) = snap_summary {
        enrich_snap_flicker_metrics(repo_root, s);
    }

    let report = analyze_session(
        &log_text,
        None,
        exit_code,
        &resolved,
        &health,
        &wf,
        symptom,
        snap_summary,
    );

    if as_json {
        print!("{}", report.format_json());
        return Ok(ExitCode::SUCCESS);
    }
    if issue || open_issue {
        let (title, body) = render_clean_room_issue(&report, symptom, confirmed_workaround);
        let url = github_issue_url(&title, &body);
        println!("Title: {title}\n");
        println!("{body}\n");
        println!("Pre-filled GitHub Issue URL (clean-room text only):\n{url}");
        if open_issue {
            #[cfg(target_os = "macos")]
            {
                let _ = Command::new("open").arg(&url).status();
            }
        }
        return Ok(ExitCode::SUCCESS);
    }
    print!("{}", report.format_text());
    Ok(ExitCode::SUCCESS)
}

fn run_flash_watch(minutes: u32) -> Result<ExitCode> {
    let session_file = default_active_snap_session_path()
        .context("cannot determine active snap session path (HOME / XDG_CACHE_HOME unset)")?;
    let dir = trigger_flash_watch(&session_file, minutes)?;
    if minutes == 0 {
        println!("hayt snap: flash watch ended");
    } else {
        println!(
            "hayt snap: flash watch on for {minutes} min; stand still or walk slowly where the picture flashes"
        );
        println!("  pictures around each find (watch-01-b0.png, ...): {}", dir.display());
        println!("  note: they stay strictly local on this Mac; look at them yourself, a muzzle flash is found too");
    }
    Ok(ExitCode::SUCCESS)
}

fn run_snap(frames: u32, stride: u32, label: Option<&str>, as_json: bool) -> Result<ExitCode> {
    let session_file = default_active_snap_session_path()
        .context("cannot determine active snap session path (HOME / XDG_CACHE_HOME unset)")?;
    let res = trigger_snap_burst(&session_file, label, frames, stride)?;
    if as_json {
        print!("{}", res.format_json());
    } else {
        println!(
            "hayt snap: triggered {} ({} frame(s), stride {})",
            res.label, res.frames, res.stride
        );
        println!("  local folder: {}", res.snap_dir.display());
        println!("  log moment:   {}", res.moment_path.display());
        println!("  note: snap PNGs stay strictly local on this Mac (never uploaded to GitHub)");
    }
    Ok(ExitCode::SUCCESS)
}

/// The traces (`*.atrc`) in `dir`.
fn perf_traces_in(dir: &Path) -> BTreeSet<PathBuf> {
    std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .filter_map(|e| Some(e.ok()?.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "atrc"))
        .collect()
}

/// Has `tool` (Apple's `metalperftrace`, macOS 27) collect the last `hours` into `dir`, and keeps its overview
/// as text beside each new trace. Only the forms Apple documents are used: `collect <folder> --last <n>h` and
/// `overview <trace>`. Returns the new traces.
fn collect_perf_trace(tool: &OsString, dir: &Path, hours: u32) -> Result<Vec<PathBuf>> {
    ensure_outside_repo(dir)?;
    std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    let before = perf_traces_in(dir);
    let status = match Command::new(tool)
        .arg("collect")
        .arg(dir)
        .arg("--last")
        .arg(format!("{hours}h"))
        .status()
    {
        Ok(status) => status,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            bail!("metalperftrace not found: it comes with macOS 27 and newer")
        }
        Err(e) => return Err(e).context("running metalperftrace collect"),
    };
    if !status.success() {
        bail!("metalperftrace collect failed ({status})");
    }
    let new: Vec<PathBuf> = perf_traces_in(dir).difference(&before).cloned().collect();
    if new.is_empty() {
        bail!("metalperftrace collect wrote no new trace to {}", dir.display());
    }
    for trace in &new {
        // The trace is what counts; without an overview it still opens in Instruments.
        match Command::new(tool).arg("overview").arg(trace).output() {
            Ok(out) if out.status.success() => {
                std::fs::write(trace.with_extension("txt"), &out.stdout)?;
            }
            Ok(out) => eprintln!("metalperftrace overview failed ({})", out.status),
            Err(e) => eprintln!("metalperftrace overview did not run: {e}"),
        }
    }
    Ok(new)
}

fn run_perf_trace(hours: u32, out: Option<PathBuf>) -> Result<ExitCode> {
    let dir = out
        .or_else(|| Some(default_last_session_log_path()?.with_file_name("perf-traces")))
        .context("cannot determine the trace folder (HOME / XDG_CACHE_HOME unset); pass --out")?;
    for trace in collect_perf_trace(&"metalperftrace".into(), &dir, hours)? {
        let overview = trace.with_extension("txt");
        if let Ok(text) = std::fs::read_to_string(&overview) {
            println!("{text}");
            println!("overview: {}", overview.display());
        }
        println!("trace:    {} (opens in Instruments)", trace.display());
    }
    println!("note: covers every Metal app of that time; stays on this Mac");
    Ok(ExitCode::SUCCESS)
}

fn run_workaround(sub: WorkaroundSub) -> Result<ExitCode> {
    let path = default_workarounds_path()
        .context("cannot determine workarounds.toml path (HOME / XDG_CONFIG_HOME unset)")?;
    let current_ver = env!("CARGO_PKG_VERSION");
    match sub {
        WorkaroundSub::List { json } => {
            let wf = load_workarounds(&path)?;
            if json {
                print!("{}", wf.format_json(current_ver, Some(&path)));
                return Ok(ExitCode::SUCCESS);
            }
            println!("Hayt Workarounds ({})", path.display());
            if wf.workarounds.is_empty() {
                println!("  (none active)");
            } else {
                for w in &wf.workarounds {
                    let stale = if !w.added_version.is_empty() && w.added_version != current_ver {
                        format!(" [saved on v{}; re-test default on v{current_ver}]", w.added_version)
                    } else {
                        String::new()
                    };
                    let reason = if w.reason.is_empty() {
                        String::new()
                    } else {
                        format!(" - {}", w.reason)
                    };
                    println!("  {}={}{}{}", w.key, w.value, reason, stale);
                }
            }
            if let Some(lkg) = &wf.last_known_good {
                println!(
                    "  last clean session: v{} ({}) profile={} effective={}",
                    lkg.version, lkg.git_sha, lkg.profile, lkg.effective_hash
                );
            }
            Ok(ExitCode::SUCCESS)
        }
        WorkaroundSub::Add { pair, reason } => {
            let Some((k, v)) = pair.split_once('=') else {
                bail!("invalid workaround '{pair}' (expected KEY=VAL)");
            };
            let key = k.trim().to_owned();
            if registry_spec(&key).is_none() {
                bail!("unknown Hayt switch '{key}' (must be a registered HAYT_* setting)");
            }
            let mut wf = load_workarounds(&path)?;
            wf.upsert_workaround(
                key.clone(),
                v.trim().to_owned(),
                current_ver.to_owned(),
                reason,
            );
            save_workarounds(&path, &wf)?;
            println!(
                "hayt workaround: saved {}={} (v{}) -> {}",
                key,
                v.trim(),
                current_ver,
                path.display()
            );
            Ok(ExitCode::SUCCESS)
        }
        WorkaroundSub::Remove { key } => {
            let mut wf = load_workarounds(&path)?;
            if wf.remove_workaround(key.trim()) {
                save_workarounds(&path, &wf)?;
                println!("hayt workaround: removed {}", key.trim());
            } else {
                println!("hayt workaround: '{}' was not saved", key.trim());
            }
            Ok(ExitCode::SUCCESS)
        }
        WorkaroundSub::Clear { yes } => {
            let mut wf = load_workarounds(&path)?;
            if wf.workarounds.is_empty() {
                println!("hayt workaround: no saved workarounds to clear");
                return Ok(ExitCode::SUCCESS);
            }
            if !confirm_action(
                &format!(
                    "Remove all {} saved workaround(s) from {}? Are you sure you want to do this?",
                    wf.workarounds.len(),
                    path.display()
                ),
                yes,
            )? {
                eprintln!("hayt workaround: cancelled");
                return Ok(ExitCode::from(2));
            }
            let removed = wf.clear_workarounds();
            save_workarounds(&path, &wf)?;
            println!("hayt workaround: cleared {removed} saved workaround(s)");
            Ok(ExitCode::SUCCESS)
        }
    }
}

fn collect_cache_reset_targets(cache_dir: &Path) -> Vec<PathBuf> {
    let mut targets = Vec::new();
    for sub in ["shaders", "pipelines", "metal-archives"] {
        let p = cache_dir.join(sub);
        if p.exists() {
            targets.push(p);
        }
    }
    if let Ok(entries) = std::fs::read_dir(cache_dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_file()
                && let Some(ext) = p.extension().and_then(|s| s.to_str())
                && matches!(ext, "metallib" | "bin" | "air" | "metalarchive")
            {
                targets.push(p);
            }
        }
    }
    targets.sort();
    targets
}

fn reset_cache_dir(cache_dir: &Path) -> Result<usize> {
    ensure_outside_repo(cache_dir)?;
    let targets = collect_cache_reset_targets(cache_dir);
    let mut removed = 0usize;
    for p in targets {
        if p.is_dir() {
            std::fs::remove_dir_all(&p)
                .with_context(|| format!("removing cache directory {}", p.display()))?;
        } else if p.is_file() {
            std::fs::remove_file(&p)
                .with_context(|| format!("removing cache file {}", p.display()))?;
        }
        removed += 1;
    }
    Ok(removed)
}

fn run_cache_reset(yes: bool, dir: Option<PathBuf>, dry_run: bool) -> Result<ExitCode> {
    let target = dir
        .or_else(|| {
            std::env::var_os("HAYT_CACHE_DIR")
                .filter(|v| !v.is_empty())
                .map(PathBuf::from)
        })
        .or_else(default_host_cache_dir)
        .context("cannot determine Hayt cache directory; pass --dir <path>")?;
    ensure_outside_repo(&target)?;
    let items = collect_cache_reset_targets(&target);
    if items.is_empty() {
        println!("hayt cache reset: no shader/pipeline cache files found in {}", target.display());
        return Ok(ExitCode::SUCCESS);
    }
    if dry_run {
        println!("hayt cache reset (dry-run): would remove {} item(s) in {}:", items.len(), target.display());
        for p in &items {
            println!("  {}", p.display());
        }
        return Ok(ExitCode::SUCCESS);
    }
    let prompt = format!(
        "This will delete {} cached shader/pipeline item(s) in {}. Your next launch will recompile shaders and take longer. Are you sure you want to do this?",
        items.len(),
        target.display()
    );
    if !confirm_action(&prompt, yes)? {
        eprintln!("hayt cache reset: cancelled");
        return Ok(ExitCode::from(2));
    }
    let removed = reset_cache_dir(&target)?;
    println!(
        "hayt cache reset: removed {removed} cache item(s) from {}",
        target.display()
    );
    Ok(ExitCode::SUCCESS)
}

fn run_tests(repo_root: &Path, tier1: bool, tier2: bool, tier3: bool, all: bool) -> Result<ExitCode> {
    let run_all = all || (!tier1 && !tier2 && !tier3);
    if run_all || tier1 {
        let s = Command::new("cargo")
            .args(["xtask", "policy"])
            .current_dir(repo_root)
            .env("CARGO_INCREMENTAL", "0")
            .status()?;
        if !s.success() {
            return Ok(ExitCode::from(1));
        }
        let s = Command::new("cargo")
            .args(["test", "--workspace", "--exclude", "hayt-gpu"])
            .current_dir(repo_root)
            .env("CARGO_INCREMENTAL", "0")
            .status()?;
        if !s.success() {
            return Ok(ExitCode::from(1));
        }
    }
    if run_all || tier2 {
        let s = Command::new("cargo")
            .args(["test", "-p", "hayt-core", "run_config"])
            .current_dir(repo_root)
            .env("CARGO_INCREMENTAL", "0")
            .status()?;
        if !s.success() {
            return Ok(ExitCode::from(1));
        }
        let s = Command::new("cargo")
            .args(["test", "-p", "hayt-shader"])
            .current_dir(repo_root)
            .env("CARGO_INCREMENTAL", "0")
            .status()?;
        if !s.success() {
            return Ok(ExitCode::from(1));
        }
    }
    if run_all || tier3 {
        let host_runner = repo_root.join("tools/tests/run-host.sh");
        let s = Command::new("sh")
            .arg(&host_runner)
            .current_dir(repo_root)
            .status()
            .with_context(|| format!("running {}", host_runner.display()))?;
        if !s.success() {
            return Ok(ExitCode::from(1));
        }
    }
    Ok(ExitCode::SUCCESS)
}

fn main() -> Result<ExitCode> {
    let cli = Cli::parse();
    let repo_root = find_repo_root()?;

    match cli.command {
        TopCommand::Config {
            sub,
            effective: _,
            profile,
            host,
            settings_ini,
            format,
            explain,
            strict,
            allow_vars,
            overrides,
            safe,
            safe_full,
            no_workarounds,
        } => {
            if matches!(sub, Some(ConfigSub::Profiles)) {
                for name in list_profiles(&repo_root) {
                    println!("{name}");
                }
                return Ok(ExitCode::SUCCESS);
            }
            let kv = parse_kv_overrides(&overrides)?;
            let safe_mode = resolve_safe_mode(safe, safe_full);
            let resolved = resolve_cli_config_with(
                &repo_root,
                &profile,
                host.as_deref(),
                settings_ini.as_deref(),
                kv,
                &allow_vars,
                true,
                safe_mode,
                !no_workarounds,
            )?;
            let rendered = match format {
                ConfigFormat::Text => resolved.format_text(explain),
                ConfigFormat::Env => resolved.format_env(),
                ConfigFormat::Toml => resolved.format_toml(),
                ConfigFormat::Json => resolved.format_json(),
            };
            print!("{rendered}");
            if strict && resolved.has_conflicts() {
                for d in &resolved.diagnostics {
                    eprintln!("config {}: {}: {}", d.severity.as_str(), d.key, d.message);
                }
                return Ok(ExitCode::from(2));
            }
            Ok(ExitCode::SUCCESS)
        }
        TopCommand::Run {
            exe,
            profile,
            output,
            rays,
            fg,
            fg_multiplier,
            fg_ane,
            fg_extrapolate,
            fps,
            hdr,
            runtime,
            app,
            overrides,
            allow_vars,
            strict,
            dry_run,
            no_build,
            no_prewarm,
            benchmark,
            no_report,
            safe,
            safe_full,
            reset_cache,
            yes,
            no_workarounds,
            snap,
            log,
            settings_ini,
            title_args,
        } => {
            let safe_mode = resolve_safe_mode(safe, safe_full);
            if !dry_run && safe_mode == SafeMode::Full {
                let ok = confirm_action(
                    "Full Safe Mode changes shader-compiler settings and will recompile shaders on launch. Are you sure you want to do this?",
                    yes,
                )?;
                if !ok {
                    eprintln!("hayt: cancelled Full Safe Mode launch");
                    return Ok(ExitCode::from(2));
                }
            }
            let mut isolated_cache_dir: Option<PathBuf> = None;
            if reset_cache {
                if !dry_run {
                    let ok = confirm_action(
                        "Are you sure you want to run without the shader/pipeline cache? Shaders will recompile and startup will be slower.",
                        yes,
                    )?;
                    if !ok {
                        eprintln!("hayt: cancelled cache-bypass launch");
                        return Ok(ExitCode::from(2));
                    }
                }
                let ts = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_secs())
                    .unwrap_or(0);
                let tmp_cache = std::env::temp_dir()
                    .join(format!("hayt-nocache-{ts}-{}", std::process::id()));
                isolated_cache_dir = Some(tmp_cache);
            }
            let mut kv = parse_kv_overrides(&overrides)?;
            if reset_cache {
                kv.insert("HAYT_METAL_NO_CACHE".to_owned(), "1".to_owned());
                if let Some(ref dir) = isolated_cache_dir {
                    kv.insert("HAYT_CACHE_DIR".to_owned(), dir.display().to_string());
                }
            }
            if no_prewarm {
                kv.insert("HAYT_PREWARM".to_owned(), "0".to_owned());
            }
            if benchmark {
                if fg.is_none() && !kv.contains_key("HAYT_METALFX_FG") {
                    kv.insert("HAYT_METALFX_FG".to_owned(), "0".to_owned());
                }
                if fps.is_none() && !kv.contains_key("HAYT_FPS_CAP") {
                    kv.insert("HAYT_FPS_CAP".to_owned(), "0".to_owned());
                }
                kv.entry("HAYT_METAL_STATS".to_owned())
                    .or_insert_with(|| "1".to_owned());
                kv.entry("HAYT_METAL_HITCH_MS".to_owned())
                    .or_insert_with(|| "100".to_owned());
            }
            if let Some(v) = output {
                kv.insert("HAYT_OUTPUT".to_owned(), v);
            }
            if let Some(v) = rays {
                let norm = match v.trim().to_ascii_lowercase().as_str() {
                    "0" | "off" => "0",
                    "compute" => "compute",
                    "1" | "hw" | "hardware" => "1",
                    "hybrid" => "hybrid",
                    other => bail!("invalid --rays '{other}' (expected off, compute, hw, or hybrid)"),
                };
                kv.insert("HAYT_RAYS".to_owned(), norm.to_owned());
            }
            if let Some(v) = fg {
                let (mode, mult) = parse_fg_flag(&v)?;
                kv.insert("HAYT_METALFX_FG".to_owned(), mode.to_owned());
                if let Some(m) = mult {
                    kv.insert("HAYT_FG_MULTIPLIER".to_owned(), m.to_owned());
                }
            }
            if let Some(v) = fg_multiplier {
                let mult = parse_fg_multiplier_flag(&v)?;
                kv.insert("HAYT_FG_MULTIPLIER".to_owned(), mult.to_owned());
            }
            if let Some(v) = fg_ane {
                let ane = parse_fg_ane_flag(&v)?;
                kv.insert("HAYT_REDSTONE_NEURAL".to_owned(), ane.to_owned());
            }
            if let Some(v) = fg_extrapolate {
                kv.insert(
                    "HAYT_FG_EXTRAPOLATE".to_owned(),
                    parse_on_off("fg-extrapolate", &v)?.to_owned(),
                );
            }
            if let Some(v) = fps {
                let cap = parse_fps_cap_flag(&v)?;
                kv.insert("HAYT_FPS_CAP".to_owned(), cap);
            }
            if let Some(v) = hdr {
                kv.insert("HAYT_HDR".to_owned(), parse_on_off("hdr", &v)?.to_owned());
            }
            let host_override = runtime.as_deref().map(|r| format!("runtime={r}"));
            if app {
                kv.insert("HAYT_APP".to_owned(), "1".to_owned());
            }
            let active_wf = load_active_workarounds(!no_workarounds, host_override.as_deref());
            let mut resolved = resolve_cli_config_with(
                &repo_root,
                &profile,
                host_override.as_deref(),
                settings_ini.as_deref(),
                kv.clone(),
                &allow_vars,
                true,
                safe_mode,
                !no_workarounds,
            )?;
            let mut active_snap_file: Option<PathBuf> = None;
            let mut snap_dir_display: Option<PathBuf> = None;
            if snap && !dry_run {
                let log_for_snap = log.clone().or_else(default_last_session_log_path);
                let (sf, sess, snap_env) = prepare_snap_session(
                    &resolved.manifest_line(),
                    log_for_snap.as_deref(),
                )?;
                for (sk, sv) in snap_env {
                    kv.insert(sk, sv);
                }
                active_snap_file = Some(sf);
                snap_dir_display = Some(sess.snap_dir);
                resolved = resolve_cli_config_with(
                    &repo_root,
                    &profile,
                    host_override.as_deref(),
                    settings_ini.as_deref(),
                    kv,
                    &allow_vars,
                    true,
                    safe_mode,
                    !no_workarounds,
                )?;
            }
            let manifest_line = resolved.manifest_line();
            println!("{manifest_line}");
            if safe_mode != SafeMode::Off {
                eprintln!("hayt: safe mode active ({})", safe_mode.as_str());
            }
            if !active_wf.workarounds.is_empty() && safe_mode == SafeMode::Off {
                let list: Vec<String> = active_wf
                    .workarounds
                    .iter()
                    .map(|w| format!("{}={}", w.key, w.value))
                    .collect();
                eprintln!(
                    "hayt: active workaround(s): {} (pass --no-workarounds to test defaults)",
                    list.join(", ")
                );
                let stale = active_wf.stale_workarounds(env!("CARGO_PKG_VERSION"));
                if !stale.is_empty() {
                    eprintln!(
                        "hayt: tip: {} saved workaround(s) are from an older Hayt version; run `hayt run --no-workarounds ...` to re-test defaults",
                        stale.len()
                    );
                }
            }
            if let Some(ref sdir) = snap_dir_display {
                eprintln!(
                    "hayt: visual snap armed -> press Shift+F9 or Option+Shift+S in game (or run `hayt snap` in another terminal) to capture a 6-frame local burst into {}",
                    sdir.display()
                );
            }
            let report_enabled =
                !no_report && std::env::var("HAYT_NO_REPORT").as_deref() != Ok("1");
            let interactive_or_bench = benchmark || std::io::stdout().is_terminal();
            let capture_rolling = report_enabled;
            if strict && resolved.has_conflicts() {
                for d in &resolved.diagnostics {
                    eprintln!("config {}: {}: {}", d.severity.as_str(), d.key, d.message);
                }
                return Ok(ExitCode::from(2));
            }
            if !dry_run
                && resolved.host.runtime == WineRuntime::Arm64Mast
                && let Some(mast_fw) = find_mast_framework(&repo_root)
                && let Some(old_ver) = stock_mast_upgrade_needed(&repo_root, &mast_fw)
                && std::env::var("HAYT_ALLOW_OLD_MAST").as_deref() != Ok("1")
            {
                let wanted = recommended_mast_version(&repo_root);
                bail!(
                    "installed Mast.app (v{old_ver}) is older than {wanted}; run `./target/release/hayt install mast` to upgrade (or set HAYT_ALLOW_OLD_MAST=1 to override)"
                );
            }
            if let Some((pw_mode, exit_after)) = parse_run_prewarm_action(resolved.get("HAYT_PREWARM")) {
                if !dry_run && pw_mode == "auto" {
                    eprintln!(
                        "hayt: checking shader cache for profile '{}' (pass --no-prewarm to skip)...",
                        resolved.profile_name
                    );
                }
                let code = run_native_prewarm(
                    &repo_root,
                    &resolved,
                    &exe,
                    pw_mode,
                    None,
                    resolved.get_bool("HAYT_PREWARM_FORCE"),
                    resolved.get_bool("HAYT_PREBUILD_COMPUTE_ONLY"),
                    no_build,
                    false,
                    dry_run,
                )?;
                if code != ExitCode::SUCCESS || exit_after {
                    return Ok(code);
                }
            }
            if !dry_run {
                ensure_redstone_neural_ready(&repo_root, &resolved);
            }
            if resolved.host.runtime == WineRuntime::Arm64Mast {
                let mast_fw = find_mast_framework(&repo_root);
                let rt_exe =
                    repo_root.join("target/x86_64-pc-windows-gnullvm/release/hayt-rt.exe");
                let bridge_override = std::env::var("BRIDGE_DIR").ok();
                let (bridge_dir, is_fsr4) =
                    select_bridge_dir(&repo_root, &resolved, bridge_override.as_deref());
                let (game_dir_buf, guest_exe) =
                    resolve_mast_game_paths(&exe, resolved.get("HAYT_GAME_DIR"));
                let game_dir = game_dir_buf.as_path();
                let explicit_cache = {
                    let c = resolved.get("HAYT_CACHE_DIR");
                    c.starts_with('/').then(|| c.to_owned())
                };
                let mut guest_env = mast_guest_env(&resolved, std::env::vars());
                for key in [
                    "HAYT_TITLE_PROFILE",
                    "HAYT_MODS_DIR",
                    "HAYT_SHADERS_DIR",
                    "HAYT_SHADER_REPLACE_DIR",
                ] {
                    let Some(raw) = guest_env.get(key).cloned() else {
                        continue;
                    };
                    if !raw.trim().starts_with('/') {
                        continue;
                    }
                    if let Some(mapped) = rewrite_mast_posix_path(&raw, game_dir) {
                        guest_env.insert(key.to_owned(), mapped);
                    } else if key == "HAYT_TITLE_PROFILE"
                        && !dry_run
                        && Path::new(raw.trim()).is_file()
                        && let Some(fw) = mast_fw.as_deref()
                        && let Some(container) = find_mast_container_dir(fw, Some(&rt_exe), false)
                    {
                        let hayt_dir = container.join("hayt");
                        if std::fs::create_dir_all(&hayt_dir).is_ok()
                            && std::fs::copy(raw.trim(), hayt_dir.join("title-profile.toml")).is_ok()
                        {
                            guest_env.insert(
                                key.to_owned(),
                                r"C:\hayt\title-profile.toml".to_owned(),
                            );
                            continue;
                        }
                        eprintln!(
                            "hayt: warning: {key}={raw} is a host path outside the game folder; Mast's guest only accesses E:\\ and C:\\"
                        );
                    } else {
                        eprintln!(
                            "hayt: warning: {key}={raw} is a host path outside the game folder; Mast's guest only accesses E:\\ and C:\\"
                        );
                    }
                }
                let metal_cache_dir = explicit_cache
                    .as_deref()
                    .map(PathBuf::from)
                    .or_else(default_host_cache_dir);
                if dry_run {
                    println!(
                        "mast:       {}",
                        mast_fw
                            .as_ref()
                            .map(|p| mast_cli_bin(p).display().to_string())
                            .unwrap_or_else(|| "<auto>".to_owned())
                    );
                    println!(
                        "runtime:    {} ({})",
                        rt_exe.display(),
                        if rt_exe.is_file() { "present" } else { "would build" }
                    );
                    println!(
                        "bridge:     {} ({}{})",
                        bridge_dir.display(),
                        if bridge_needs_rebuild(&repo_root, &bridge_dir, false) { "would build" } else { "fresh" },
                        if is_fsr4 { ", fsr4" } else { "" }
                    );
                    println!("game_dir:   {} (mapped to E:\\)", game_dir.display());
                    println!("guest_exe:  {guest_exe}");
                    println!("guest_data: C:\\hayt\\saves");
                    println!("guest_cache:C:\\hayt\\cache");
                    if let Some(c) = &explicit_cache {
                        println!("metal_cache:{c}");
                    }
                    let env_preview = guest_env
                        .keys()
                        .map(|k| format!("{k}=..."))
                        .collect::<Vec<_>>()
                        .join(" ");
                    println!("guest_env:  {} vars (--env {env_preview})", guest_env.len());
                    println!("flags:      run --execute --console {}", resolved.get("HAYT_CONSOLE"));
                    if !title_args.is_empty() {
                        println!("title_args: {}", title_args.join(" "));
                    }
                    if let Some(l) = &log {
                        println!("log:        {}", l.display());
                    }
                    return Ok(ExitCode::SUCCESS);
                }
                let mast_fw = mast_fw.context(
                    "Mast framework not found; install with `brew install --cask metalsharp/tap/mast` or set HAYT_MAST_DIR",
                )?;
                if resolved.host.macos_major >= 26 {
                    let mut missing = Vec::new();
                    if !resolved.host.fsr4_installed {
                        missing.push("fsr4");
                    }
                    if !resolved.host.redstone_installed {
                        missing.push("redstone");
                    }
                    if !missing.is_empty() {
                        let cmds = missing
                            .iter()
                            .map(|c| format!("./target/release/hayt install {c}"))
                            .collect::<Vec<_>>()
                            .join(" / ");
                        let prefix = if resolved.host.gpu_family >= 9 {
                            "strongly recommended upgrades available for this Mac"
                        } else {
                            "optional base upgrades available for this Mac"
                        };
                        eprintln!("hayt: tip: {prefix} ({cmds})");
                    }
                }
                let mast_bin = mast_cli_bin(&mast_fw);
                if !no_build {
                    ensure_metal_bridge(&repo_root, &bridge_dir, is_fsr4, false)?;
                    ensure_mast_native_bridge(&repo_root, &bridge_dir)?;
                    ensure_x86_64_runtime(&repo_root, &rt_exe)?;
                } else if !rt_exe.is_file() {
                    bail!(
                        "x86_64 runtime missing at {} (omit --no-build or run `cargo build --release --target x86_64-pc-windows-gnullvm -p hayt-runtime`)",
                        rt_exe.display()
                    );
                }
                let mast_container = find_mast_container_dir(&mast_fw, Some(&rt_exe), true);
                let mut extra_header_lines = Vec::new();
                if let Some(container) = &mast_container {
                    let saves_in =
                        sync_mast_saves(&repo_root, &resolved, container, "sync-mast-in");
                    for notice in &saves_in.notices {
                        eprintln!("{notice}");
                    }
                    extra_header_lines =
                        format_saves_session_lines(&saves_in, Some(r"C:\hayt\saves"));
                    if let Some(cache) = explicit_cache.as_deref() {
                        sync_mast_cache_in(Path::new(cache), container);
                    }
                }
                let merged_bridges = stage_mast_bridge_folder(&bridge_dir, &mast_fw)?;
                let args = mast_run_args(
                    game_dir,
                    &rt_exe,
                    resolved.get("HAYT_CONSOLE"),
                    &guest_exe,
                    &title_args,
                    &guest_env,
                );
                let mut cmd = Command::new(&mast_bin);
                cmd.args(&args)
                    .envs(resolved.env_map())
                    .env("HAYT_MAST", "1")
                    .env("MAST_BRIDGE_FOLDER", &merged_bridges);
                if is_fsr4
                    && resolved.get("HAYT_FSR4_ROOT").trim().is_empty()
                    && let Some(fsr_root) =
                        resolve_fsr4_root(&repo_root, &bridge_dir, Some(&resolved))
                {
                    cmd.env("HAYT_FSR4_ROOT", &fsr_root);
                }
                if std::env::var_os("PTHREAD_YIELD_TO_ZERO").is_none() {
                    cmd.env("PTHREAD_YIELD_TO_ZERO", "0");
                }
                if let Some(c) = &metal_cache_dir {
                    let _ = std::fs::create_dir_all(c);
                    cmd.env("HAYT_METAL_CACHE", c);
                }
                let mast_started_at = std::time::SystemTime::now();
                let (status, captured) = run_child_with_session_log(
                    &mut cmd,
                    &manifest_line,
                    &extra_header_lines,
                    log.as_deref(),
                    capture_rolling,
                    None,
                    "launching Mast",
                )?;
                if let Some(ref sf) = active_snap_file {
                    let _ = std::fs::remove_file(sf);
                }
                let mut mast_crash_tail = String::new();
                if let Some(container) = &mast_container {
                    if let Some(cache) = explicit_cache.as_deref() {
                        sync_mast_cache_out(container, Path::new(cache));
                    }
                    let saves_out =
                        sync_mast_saves(&repo_root, &resolved, container, "sync-mast-out");
                    for notice in &saves_out.notices {
                        eprintln!("{notice}");
                    }
                    for (_, clog) in collect_recent_mast_crash_logs(container, mast_started_at) {
                        if let Ok(t) = std::fs::read_to_string(&clog) {
                            mast_crash_tail.push_str(&t);
                            mast_crash_tail.push('\n');
                        }
                    }
                    report_mast_crash_logs(
                        container,
                        saves_out.saves_dir.as_deref(),
                        mast_started_at,
                        log.as_deref(),
                    );
                }
                if report_enabled
                    && interactive_or_bench
                    && let Some((ref captured_path, is_explicit)) = captured
                {
                    print_metalwatch_summary(&repo_root, captured_path, is_explicit);
                }
                post_run_diagnose_and_record(
                    &repo_root,
                    &resolved,
                    status,
                    captured.as_ref().map(|(p, _)| p.as_path()),
                    (!mast_crash_tail.is_empty()).then_some(mast_crash_tail.as_str()),
                    safe_mode,
                    reset_cache,
                    no_workarounds,
                );
                if let Some(ref tmp_cache) = isolated_cache_dir {
                    let _ = std::fs::remove_dir_all(tmp_cache);
                }
                return Ok(ExitCode::from(status.code().unwrap_or(1) as u8));
            }
            let prefix = find_wine_prefix(&repo_root, resolved.host.runtime);
            let wine = find_arm64_wine(&repo_root);
            let rt_exe = repo_root.join("target/arm64ec-pc-windows-msvc/release/hayt-rt.exe");
            let bridge_override = std::env::var("BRIDGE_DIR").ok();
            let (bridge_dir, is_fsr4) =
                select_bridge_dir(&repo_root, &resolved, bridge_override.as_deref());
            let wine_exe = to_wine_path(&exe);
            if dry_run {
                println!(
                    "wine:       {}",
                    wine.as_ref()
                        .map(|p| p.display().to_string())
                        .unwrap_or_else(|| "<auto>".to_owned())
                );
                println!("wineprefix: {}", prefix.display());
                println!(
                    "runtime:    {} ({})",
                    rt_exe.display(),
                    if rt_exe.is_file() { "present" } else { "would build" }
                );
                println!(
                    "bridge:     {} ({}{})",
                    bridge_dir.display(),
                    if bridge_needs_rebuild(&repo_root, &bridge_dir, true) { "would build" } else { "fresh" },
                    if is_fsr4 { ", fsr4" } else { "" }
                );
                println!("wine_exe:   {wine_exe}");
                println!("flags:      run --execute --console {}", resolved.get("HAYT_CONSOLE"));
                if !title_args.is_empty() {
                    println!("title_args: {}", title_args.join(" "));
                }
                if let Some(l) = &log {
                    println!("log:        {}", l.display());
                }
                return Ok(ExitCode::SUCCESS);
            }
            let wine_bin =
                wine.context("ARM64 Wine not found; run ./setup.sh or set HAYT_WINE_DIR")?;
            if resolved.host.runtime == WineRuntime::Arm64CrossArch
                && let Some(wine_dir) = wine_bin.parent().and_then(Path::parent)
                && let Some(sdk_major) = wine_loader_sdk_major(wine_dir)
                && sdk_major < 13
            {
                bail!(
                    "Apple CrossArchitecture.framework cannot run under this macOS SDK {sdk_major} (< 13.0) wine.app loader: libcrossarchitecture.so calls os_set_custom_x18_abi_enabled directly and traps.\n\
                     Use --runtime mast (recommended and faster), --runtime fex (works with this loader), or rebuild ARM64 Wine with a macOS 13+ SDK signed wine.app loader (self-signed Apple Developer profile or CrossOver Preview)."
                );
            }
            if !no_build {
                ensure_metal_bridge(&repo_root, &bridge_dir, is_fsr4, true)?;
                ensure_arm64ec_runtime(&repo_root, &rt_exe)?;
            } else if !rt_exe.is_file() {
                bail!(
                    "ARM64EC runtime missing at {} (omit --no-build or run ./setup.sh)",
                    rt_exe.display()
                );
            }
            let mut launch_wine = wine_bin.clone();
            if resolved.get_bool("HAYT_APP") {
                let game_app = repo_root.join("tools/macos/game-app.sh");
                if game_app.is_file()
                    && let Ok(out) = Command::new("sh")
                        .arg(&game_app)
                        .arg(&wine_bin)
                        .arg(resolved.get("HAYT_APP_NAME"))
                        .output()
                    && out.status.success()
                {
                    let candidate = String::from_utf8_lossy(&out.stdout).trim().to_owned();
                    if !candidate.is_empty() {
                        launch_wine = PathBuf::from(candidate);
                    }
                }
            }
            let mut cmd = Command::new(&launch_wine);
            cmd.arg(&rt_exe)
                .arg("run")
                .arg("--execute")
                .arg("--console")
                .arg(resolved.get("HAYT_CONSOLE"))
                .arg(&wine_exe);
            if !title_args.is_empty() {
                cmd.arg("--").args(&title_args);
            }
            cmd.env("WINEPREFIX", &prefix)
                .envs(arm64_wine_runtime_env(resolved.host.gpu_family, |k| {
                    std::env::var(k).ok().filter(|v| !v.is_empty())
                }))
                .env("WINEDLLPATH", &bridge_dir)
                .env(
                    "HAYT_METAL_DLL",
                    bridge_dir.join("aarch64-windows/hayt_metal.dll"),
                )
                .env("HAYT_HOST_CAPS", resolved.host.to_spec())
                .envs(resolved.env_map());
            if is_fsr4
                && resolved.get("HAYT_FSR4_ROOT").trim().is_empty()
                && let Some(fsr_root) = resolve_fsr4_root(&repo_root, &bridge_dir, Some(&resolved))
            {
                cmd.env("HAYT_FSR4_ROOT", &fsr_root);
            }
            if std::env::var_os("PTHREAD_YIELD_TO_ZERO").is_none() {
                cmd.env("PTHREAD_YIELD_TO_ZERO", "0");
            }
            let cache_dir = resolved.get("HAYT_CACHE_DIR");
            if cache_dir.starts_with('/') {
                cmd.env("HAYT_CACHE_DIR", to_wine_path(Path::new(cache_dir)));
            }
            let saves_in = prepare_saves_folder(&repo_root, &resolved);
            for notice in &saves_in.notices {
                eprintln!("{notice}");
            }
            let extra_header_lines = format_saves_session_lines(&saves_in, None);
            if let Some(saves_dir) = &saves_in.saves_dir {
                let wine_saves = to_wine_path(saves_dir);
                cmd.env("HAYT_DATA_DIR", &wine_saves);
                if std::env::var("HAYT_CONTROLS_FILE")
                    .map(|v| v.trim().is_empty())
                    .unwrap_or(true)
                {
                    cmd.env("HAYT_CONTROLS_FILE", format!("{wine_saves}\\controls.ini"));
                }
            }
            // A benchmark counts one start.
            let restart = (!benchmark && !std::env::vars_os().any(|(k, _)| k.to_string_lossy().starts_with("BENCHMARK_")))
                .then(|| boot_restart::BootRestart::new(&wine_bin, &prefix))
                .flatten();
            let (status, captured) = run_child_with_session_log(
                &mut cmd,
                &manifest_line,
                &extra_header_lines,
                log.as_deref(),
                capture_rolling,
                restart.as_ref(),
                "launching ARM64 Wine",
            )?;
            if let Some(ref sf) = active_snap_file {
                let _ = std::fs::remove_file(sf);
            }
            if report_enabled
                && interactive_or_bench
                && let Some((ref captured_path, is_explicit)) = captured
            {
                print_metalwatch_summary(&repo_root, captured_path, is_explicit);
            }
            post_run_diagnose_and_record(
                &repo_root,
                &resolved,
                status,
                captured.as_ref().map(|(p, _)| p.as_path()),
                None,
                safe_mode,
                reset_cache,
                no_workarounds,
            );
            if let Some(ref tmp_cache) = isolated_cache_dir {
                let _ = std::fs::remove_dir_all(tmp_cache);
            }
            Ok(ExitCode::from(status.code().unwrap_or(1) as u8))
        }
        TopCommand::Prewarm {
            exe,
            profile,
            mode,
            check,
            jobs,
            runtime,
            host,
            overrides,
            no_build,
            force,
            compute_only,
            dry_run,
        } => {
            let mode = mode.trim().to_ascii_lowercase();
            if !matches!(mode.as_str(), "auto" | "only" | "recent" | "pipelines" | "all") {
                bail!("invalid --mode '{mode}' (expected auto, only, recent, pipelines, or all)");
            }
            let mut kv = parse_kv_overrides(&overrides)?;
            kv.insert("HAYT_PREWARM".to_owned(), mode.clone());
            kv.insert("HAYT_PREWARM_WINDOW".to_owned(), "0".to_owned());
            if force {
                kv.insert("HAYT_PREWARM_FORCE".to_owned(), "1".to_owned());
            }
            if compute_only {
                kv.insert("HAYT_PREBUILD_COMPUTE_ONLY".to_owned(), "1".to_owned());
            }
            let host_override = match (host, runtime) {
                (Some(mut h), Some(r)) => {
                    h.push_str(&format!(",runtime={r}"));
                    Some(h)
                }
                (Some(h), None) => Some(h),
                (None, Some(r)) => Some(format!("runtime={r}")),
                (None, None) => None,
            };
            let resolved = resolve_cli_config(
                &repo_root,
                &profile,
                host_override.as_deref(),
                None,
                kv,
                &[],
                true,
            )?;
            if !check {
                println!("{}", resolved.manifest_line());
            }
            run_native_prewarm(
                &repo_root,
                &resolved,
                &exe,
                &mode,
                jobs,
                force,
                compute_only,
                no_build,
                check,
                dry_run,
            )
        }
        TopCommand::Install { component, dry_run } => {
            let norm = component.trim().to_ascii_lowercase();
            let (shell, rel, extra_args): (&str, &str, &[&str]) = match norm.as_str() {
                "fsr4" | "fsr" => ("/bin/sh", "bridge/fsr4/install.sh", &[]),
                "redstone" => ("/bin/sh", "bridge/redstone/install.sh", &[]),
                "mast" => (
                    "/bin/zsh",
                    "tools/macos/install-mast.sh",
                    &["--upgrade-mast-only"],
                ),
                other => bail!("unknown component '{other}' (expected fsr4, redstone, or mast)"),
            };
            let script = repo_root.join(rel);
            if !script.is_file() {
                bail!("installer script not found at {}", script.display());
            }
            if dry_run {
                if extra_args.is_empty() {
                    println!("install: component={} script={}", component, script.display());
                } else {
                    println!(
                        "install: component={} script={} {}",
                        component,
                        script.display(),
                        extra_args.join(" ")
                    );
                }
                return Ok(ExitCode::SUCCESS);
            }
            let mut cmd = Command::new(shell);
            cmd.arg(&script).args(extra_args).current_dir(&repo_root);
            if norm == "mast" {
                cmd.env("NONINTERACTIVE", "1")
                    .env("HAYT_SKIP_LAUNCHER_BUILD", "1");
            }
            let status = cmd
                .status()
                .with_context(|| format!("running {}", script.display()))?;
            Ok(ExitCode::from(status.code().unwrap_or(1) as u8))
        }
        TopCommand::Doctor { json } => {
            run_doctor(&repo_root, json)?;
            Ok(ExitCode::SUCCESS)
        }
        TopCommand::Diagnose {
            log,
            profile,
            host,
            overrides,
            symptom,
            json,
            issue,
            open_issue,
            confirmed_workaround,
            snaps,
            no_workarounds,
            exit_code,
        } => run_diagnose(
            &repo_root,
            log,
            &profile,
            host.as_deref(),
            &overrides,
            symptom.as_deref(),
            json,
            issue,
            open_issue,
            confirmed_workaround.as_deref(),
            snaps,
            no_workarounds,
            exit_code,
        ),
        TopCommand::Snap {
            frames,
            stride,
            label,
            json,
            watch,
        } => match watch {
            Some(minutes) => run_flash_watch(minutes),
            None => run_snap(frames, stride, label.as_deref(), json),
        },
        TopCommand::PerfTrace { hours, out } => run_perf_trace(hours, out),
        TopCommand::Workaround { sub } => run_workaround(sub),
        TopCommand::Cache { sub } => match sub {
            CacheSub::Reset { yes, dir, dry_run } => run_cache_reset(yes, dir, dry_run),
        },
        TopCommand::Clean {
            apply,
            json,
            cargo,
            wine_runtime,
            all_build,
        } => {
            let home = std::env::var("HOME").unwrap_or_default();
            let cache_root = PathBuf::from(home).join("Library/Caches/hayt-macos-arm64");
            run_clean(&repo_root, &cache_root, apply, json, cargo, wine_runtime, all_build)
        }
        TopCommand::Bench { subcommand, args } => run_bench(&repo_root, &subcommand, &args),
        TopCommand::Test {
            tier1,
            tier2,
            tier3,
            all,
        } => run_tests(&repo_root, tier1, tier2, tier3, all),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn workspace_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .to_path_buf()
    }

    /// A stand-in for Apple's tool that takes only the documented forms.
    #[test]
    #[cfg(unix)]
    fn perf_trace_collects_and_keeps_the_overview() {
        use std::os::unix::fs::PermissionsExt;
        let tmp = tempfile::tempdir().unwrap();
        let tool = tmp.path().join("tool");
        std::fs::write(
            &tool,
            "#!/bin/sh\ncase \"$1 $3 $4\" in\n'collect --last 2h') echo t > \"$2/new.atrc\";;\n\
             'overview  ') echo \"overview of $(cat \"$2\")\";;\n*) exit 1;;\nesac\n",
        )
        .unwrap();
        std::fs::set_permissions(&tool, std::fs::Permissions::from_mode(0o755)).unwrap();
        let dir = tmp.path().join("perf traces");
        std::fs::create_dir(&dir).unwrap();
        std::fs::write(dir.join("old.atrc"), "o").unwrap();
        // Another test's child can hold the script open for a moment after it was written ("Text file busy").
        while std::process::Command::new(&tool).output().is_err_and(|e| e.kind() == std::io::ErrorKind::ExecutableFileBusy) {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let tool = tool.into_os_string();
        assert_eq!(collect_perf_trace(&tool, &dir, 2).unwrap(), [dir.join("new.atrc")]);
        assert_eq!(std::fs::read_to_string(dir.join("new.txt")).unwrap(), "overview of t\n");
        assert!(!dir.join("old.txt").exists());
        // Refused by the tool, and no tool at all.
        assert!(collect_perf_trace(&tool, &dir, 3).is_err());
        let missing = tmp.path().join("none").into_os_string();
        let e = collect_perf_trace(&missing, &dir, 2).unwrap_err();
        assert!(e.to_string().contains("macOS 27"), "{e}");
    }

    #[test]
    fn lists_all_builtin_profiles() {
        let names = list_profiles(&workspace_root());
        for expected in [
            "default",
            "16gb-safe",
            "max-fps-720p",
            "max-fps-1080p",
            "performance-1080p-rt",
            "series-s-1080p-rt",
            "seriesx-1440p-rt",
            "seriesx-1440p-high-rt",
            "seriesx-1440p-pro-rt",
            "seriesx-4k-rt",
            "seriesx-4k-pro-rt",
            "bench-seriesx-1440p-nofg",
        ] {
            assert!(names.iter().any(|n| n == expected), "missing profile {expected}");
        }
    }

    #[test]
    fn cli_parses_install_and_fg_redstone() {
        let parsed = Cli::try_parse_from(["hayt", "install", "redstone", "--dry-run"])
            .expect("parse install redstone");
        assert!(matches!(
            parsed.command,
            TopCommand::Install { ref component, dry_run: true } if component == "redstone"
        ));
        let parsed_fg = Cli::try_parse_from(["hayt", "run", "--fg", "redstone", "/tmp/game.exe"])
            .expect("parse run --fg redstone");
        assert!(matches!(
            parsed_fg.command,
            TopCommand::Run { fg: Some(ref mode), fg_multiplier: None, .. } if mode == "redstone"
        ));
        let parsed_shorthand =
            Cli::try_parse_from(["hayt", "run", "--fg", "redstone/3x", "/tmp/game.exe"])
                .expect("parse run --fg redstone/3x");
        assert!(matches!(
            parsed_shorthand.command,
            TopCommand::Run { fg: Some(ref mode), fg_multiplier: None, .. } if mode == "redstone/3x"
        ));
        let parsed_mult = Cli::try_parse_from([
            "hayt",
            "run",
            "--fg",
            "redstone/4x",
            "--fg-multiplier",
            "4x",
            "/tmp/game.exe",
        ])
        .expect("parse run --fg redstone/4x --fg-multiplier 4x");
        assert!(matches!(
            parsed_mult.command,
            TopCommand::Run {
                fg: Some(ref mode),
                fg_multiplier: Some(ref mult),
                ..
            } if mode == "redstone/4x" && mult == "4x"
        ));

        let parsed_auto =
            Cli::try_parse_from(["hayt", "run", "--fg", "redstone/auto", "/tmp/game.exe"])
                .expect("parse run --fg redstone/auto");
        assert!(matches!(
            parsed_auto.command,
            TopCommand::Run { fg: Some(ref mode), fg_multiplier: None, .. } if mode == "redstone/auto"
        ));
        let parsed_mult_auto = Cli::try_parse_from([
            "hayt",
            "run",
            "--fg",
            "redstone",
            "--fg-multiplier",
            "auto",
            "/tmp/game.exe",
        ])
        .expect("parse run --fg redstone --fg-multiplier auto");
        assert!(matches!(
            parsed_mult_auto.command,
            TopCommand::Run {
                fg: Some(ref mode),
                fg_multiplier: Some(ref mult),
                ..
            } if mode == "redstone" && mult == "auto"
        ));

        assert_eq!(parse_fg_flag("off").unwrap(), ("0", None));
        assert_eq!(parse_fg_flag("metalfx").unwrap(), ("1", None));
        assert_eq!(parse_fg_flag("redstone").unwrap(), ("redstone", None));
        assert_eq!(parse_fg_flag("redstone/auto").unwrap(), ("redstone", Some("auto")));
        assert_eq!(parse_fg_flag("redstone/AUTO").unwrap(), ("redstone", Some("auto")));
        assert_eq!(parse_fg_flag("redstone/2").unwrap(), ("redstone", Some("2")));
        assert_eq!(parse_fg_flag("redstone/2x").unwrap(), ("redstone", Some("2")));
        assert_eq!(parse_fg_flag("redstone/3x").unwrap(), ("redstone", Some("3")));
        assert_eq!(parse_fg_flag("redstone/4X").unwrap(), ("redstone", Some("4")));
        assert!(parse_fg_flag("metalfx/3x").is_err());

        for (raw, want) in [
            ("2", "2"),
            ("2x", "2"),
            ("3", "3"),
            ("3X", "3"),
            ("4", "4"),
            ("4x", "4"),
            ("auto", "auto"),
            ("AUTO", "auto"),
        ] {
            assert_eq!(parse_fg_multiplier_flag(raw).unwrap(), want, "raw={raw:?}");
        }
        assert!(parse_fg_multiplier_flag("5x").is_err());

        for (raw, want) in [
            ("40", "40"),
            ("60", "60"),
            ("off", "0"),
            ("default", "0"),
            ("uncapped", "uncapped"),
            ("0", "0"),
        ] {
            assert_eq!(parse_fps_cap_flag(raw).unwrap(), want, "raw={raw:?}");
        }
        assert!(parse_fps_cap_flag("5").is_err());
        assert!(parse_fps_cap_flag("241").is_err());
        let parsed_fps = Cli::try_parse_from(["hayt", "run", "--fps", "40", "/tmp/game.exe"])
            .expect("parse run --fps 40");
        assert!(matches!(
            parsed_fps.command,
            TopCommand::Run { fps: Some(ref f), .. } if f == "40"
        ));
        let parsed_fps_alias = Cli::try_parse_from(["hayt", "run", "--fps-cap", "60", "/tmp/game.exe"])
            .expect("parse run --fps-cap 60");
        assert!(matches!(
            parsed_fps_alias.command,
            TopCommand::Run { fps: Some(ref f), .. } if f == "60"
        ));

        let parsed_ane = Cli::try_parse_from([
            "hayt",
            "run",
            "--fg",
            "redstone/3x",
            "--fg-ane",
            "worker",
            "/tmp/game.exe",
        ])
        .expect("parse run --fg redstone/3x --fg-ane worker");
        assert!(matches!(
            parsed_ane.command,
            TopCommand::Run {
                fg: Some(ref mode),
                fg_ane: Some(ref ane),
                ..
            } if mode == "redstone/3x" && ane == "worker"
        ));
        for (raw, want) in [
            ("0", "0"),
            ("off", "0"),
            ("1", "1"),
            ("on", "1"),
            ("2", "2"),
            ("force", "2"),
            ("3", "3"),
            ("worker", "3"),
        ] {
            assert_eq!(parse_fg_ane_flag(raw).unwrap(), want, "raw={raw:?}");
        }
        assert!(parse_fg_ane_flag("invalid").is_err());

        let parsed_extrap_on = Cli::try_parse_from([
            "hayt",
            "run",
            "--fg",
            "redstone",
            "--fg-extrapolate",
            "on",
            "/tmp/game.exe",
        ])
        .expect("parse run --fg redstone --fg-extrapolate on");
        assert!(matches!(
            parsed_extrap_on.command,
            TopCommand::Run {
                fg: Some(ref mode),
                fg_extrapolate: Some(ref extrap),
                ..
            } if mode == "redstone" && extrap == "on"
        ));
        let parsed_extrap_off = Cli::try_parse_from([
            "hayt",
            "run",
            "--fg",
            "redstone",
            "--fg-extrapolate",
            "off",
            "/tmp/game.exe",
        ])
        .expect("parse run --fg redstone --fg-extrapolate off");
        assert!(matches!(
            parsed_extrap_off.command,
            TopCommand::Run {
                fg: Some(ref mode),
                fg_extrapolate: Some(ref extrap),
                ..
            } if mode == "redstone" && extrap == "off"
        ));
        assert_eq!(parse_on_off("fg-extrapolate", "on").unwrap(), "1");
        assert_eq!(parse_on_off("fg-extrapolate", "off").unwrap(), "0");
    }

    #[test]
    fn resolves_every_builtin_profile_cleanly() {
        let root = workspace_root();
        for name in list_profiles(&root) {
            let resolved = resolve_cli_config(
                &root,
                &name,
                Some("gpu=apple9,ram=64,macos=27,runtime=crossarch"),
                None,
                BTreeMap::new(),
                &[],
                false,
            )
            .unwrap_or_else(|e| panic!("profile {name} failed: {e}"));
            assert!(!resolved.has_conflicts(), "profile {name} had conflicts: {:?}", resolved.diagnostics);
            assert!(resolved.manifest_line().starts_with("hayt-run: profile="));
            let json = resolved.format_json();
            assert!(json.contains("\"effective_hash\""));
            assert!(json.contains("\"manifest\""));
        }
    }

    #[test]
    fn pro_rt_profiles_auto_enable_full_reflections_and_allow_override() {
        let root = workspace_root();
        for (name, output, virtual_4k) in [
            ("seriesx-1440p-pro-rt", "2560x1440", "1"),
            ("seriesx-4k-pro-rt", "3840x2160", "0"),
        ] {
            let resolved = resolve_cli_config(
                &root,
                name,
                Some("gpu=apple9,ram=64,macos=27,runtime=mast"),
                None,
                BTreeMap::new(),
                &[],
                false,
            )
            .unwrap();
            assert_eq!(resolved.get("HAYT_CONSOLE"), "series-x");
            assert_eq!(resolved.get("HAYT_OUTPUT"), output);
            assert_eq!(resolved.get("HAYT_VIRTUAL_4K_UI"), virtual_4k);
            assert_eq!(resolved.get("HAYT_RAYS"), "1");
            assert_eq!(resolved.get("HAYT_PRO_LOOK"), "1");
            assert_eq!(resolved.get("HAYT_FULL_REFLECTIONS"), "1");

            let mut overrides = BTreeMap::new();
            overrides.insert("HAYT_FULL_REFLECTIONS".to_owned(), "0".to_owned());
            let overridden = resolve_cli_config(
                &root,
                name,
                Some("gpu=apple9,ram=64,macos=27,runtime=mast"),
                None,
                overrides,
                &[],
                false,
            )
            .unwrap();
            assert_eq!(overridden.get("HAYT_PRO_LOOK"), "1");
            assert_eq!(overridden.get("HAYT_FULL_REFLECTIONS"), "0");
        }
    }

    #[test]
    fn strict_rejects_typos_and_accepts_allow_var() {
        let root = workspace_root();
        let mut bad = BTreeMap::new();
        bad.insert("HAYT_OUTPT".to_owned(), "2560x1440".to_owned());
        let r = resolve_cli_config(
            &root,
            "default",
            Some("gpu=apple9,ram=36,macos=27"),
            None,
            bad,
            &[],
            false,
        )
        .unwrap();
        assert!(r.has_conflicts());

        let mut ok = BTreeMap::new();
        ok.insert("HAYT_EXPERIMENTAL_PR".to_owned(), "1".to_owned());
        let r2 = resolve_cli_config(
            &root,
            "default",
            Some("gpu=apple9,ram=36,macos=27"),
            None,
            ok,
            &["HAYT_EXPERIMENTAL_PR".to_owned()],
            false,
        )
        .unwrap();
        assert!(!r2.has_conflicts());
        assert_eq!(r2.get("HAYT_EXPERIMENTAL_PR"), "1");
    }

    #[test]
    fn cli_subcommands_parse_cleanly() {
        let parsed = Cli::try_parse_from([
            "hayt",
            "run",
            "--profile",
            "seriesx-1440p-rt",
            "--fg",
            "off",
            "--rays",
            "hw",
            "--strict",
            "--dry-run",
            "--no-build",
            "/tmp/title.exe",
            "--",
            "-windowed",
        ])
        .unwrap();
        assert!(matches!(
            parsed.command,
            TopCommand::Run {
                dry_run: true,
                strict: true,
                no_build: true,
                ref title_args,
                ..
            } if title_args == &vec!["-windowed".to_owned()]
        ));

        let parsed_pre = Cli::try_parse_from([
            "hayt",
            "prewarm",
            "--mode",
            "recent",
            "--dry-run",
            "/tmp/title.exe",
        ])
        .unwrap();
        assert!(matches!(
            parsed_pre.command,
            TopCommand::Prewarm { ref mode, dry_run: true, .. } if mode == "recent"
        ));

        let parsed_doc = Cli::try_parse_from(["hayt", "doctor", "--json"]).unwrap();
        assert!(matches!(parsed_doc.command, TopCommand::Doctor { json: true }));
    }

    #[test]
    fn to_wine_path_converts_posix_and_preserves_drive_paths() {
        assert_eq!(to_wine_path(Path::new("/tmp/game/title.exe")), r"Z:\tmp\game\title.exe");
        assert_eq!(
            to_wine_path(Path::new(r"Z:\Users\example\title.exe")),
            r"Z:\Users\example\title.exe"
        );
        assert_eq!(
            to_wine_path(Path::new(r"C:\Program Files\title.exe")),
            r"C:\Program Files\title.exe"
        );
    }

    #[test]
    fn select_bridge_dir_respects_fsr4_and_override() {
        let root = workspace_root();
        let mut fsr_env = BTreeMap::new();
        fsr_env.insert("HAYT_FSR4".to_owned(), "1".to_owned());
        let resolved_fsr = resolve_cli_config(
            &root,
            "default",
            Some("gpu=apple9,ram=64,macos=27,fsr4=1"),
            None,
            fsr_env,
            &[],
            false,
        )
        .unwrap();
        let (dir, is_fsr4) = select_bridge_dir(&root, &resolved_fsr, None);
        assert!(is_fsr4);
        assert!(dir.ends_with("target/metal-arm64-fsr4"));

        let (ov_dir, ov_fsr4) = select_bridge_dir(&root, &resolved_fsr, Some("metal-custom"));
        assert!(!ov_fsr4);
        assert!(ov_dir.ends_with("target/metal-custom"));
    }

    #[test]
    fn resolve_fsr4_root_reads_bridge_note_file() {
        let tmp = tempfile::tempdir().unwrap();
        let fake_repo = tmp.path().join("repo");
        let bridge_dir = fake_repo.join("target/metal-arm64-fsr4");
        let fsr_dir = tmp.path().join("fsr4-native-macos-v5.3");
        std::fs::create_dir_all(&bridge_dir).unwrap();
        std::fs::create_dir_all(&fsr_dir).unwrap();
        std::fs::write(
            bridge_dir.join("fsr4-root"),
            format!("{}\n", fsr_dir.display()),
        )
        .unwrap();
        let resolved_root = resolve_fsr4_root(&fake_repo, &bridge_dir, None);
        assert_eq!(resolved_root.as_deref(), Some(fsr_dir.as_path()));
    }

    #[test]
    fn select_newest_mast_framework_prefers_higher_version() {
        let tmp = tempfile::tempdir().unwrap();
        let make_app = |name: &str, ver: &str| -> PathBuf {
            let app = tmp.path().join(name);
            let fw = app.join("Contents/Frameworks/mast.framework");
            std::fs::create_dir_all(fw.join("Versions/Current/Helpers")).unwrap();
            std::fs::write(fw.join("Versions/Current/Helpers/mast"), "#!/bin/sh\n").unwrap();
            let plist = format!(
                "<?xml version=\"1.0\" encoding=\"UTF-8\"?><plist version=\"1.0\"><dict><key>CFBundleShortVersionString</key><string>{ver}</string></dict></plist>"
            );
            std::fs::write(app.join("Contents/Info.plist"), plist).unwrap();
            fw
        };
        let old_fw = make_app("SystemMast.app", "1.0.3");
        let new_fw = make_app("UserMast.app", "1.0.40");
        assert_eq!(
            select_newest_mast_framework(&[old_fw.clone(), new_fw.clone()]),
            Some(new_fw.clone())
        );
        assert_eq!(
            select_newest_mast_framework(&[new_fw.clone(), old_fw]),
            Some(new_fw)
        );
    }

    #[test]
    fn stock_mast_upgrade_needed_blocks_old_and_fails_open() {
        let tmp = tempfile::tempdir().unwrap();
        let fake_repo = tmp.path().join("repo");
        let make_app = |rel: &str, ver: Option<&str>| -> PathBuf {
            let app = tmp.path().join(rel);
            let fw = app.join("Contents/Frameworks/mast.framework");
            std::fs::create_dir_all(fw.join("Versions/Current/Helpers")).unwrap();
            std::fs::write(fw.join("Versions/Current/Helpers/mast"), "#!/bin/sh\n").unwrap();
            if let Some(v) = ver {
                let plist = format!(
                    "<?xml version=\"1.0\" encoding=\"UTF-8\"?><plist version=\"1.0\"><dict><key>CFBundleShortVersionString</key><string>{v}</string></dict></plist>"
                );
                std::fs::write(app.join("Contents/Info.plist"), plist).unwrap();
            }
            fw
        };
        let old_fw = make_app("OldMast.app", Some("1.0.3"));
        let new_fw = make_app("NewMast.app", Some("1.0.40"));
        let dev_ver_fw = make_app("DevMast.app", Some("dev"));
        let local_fw = make_app("repo/target/mast/LocalMast.app", Some("1.0.3"));

        assert_eq!(
            stock_mast_upgrade_needed(&fake_repo, &old_fw).as_deref(),
            Some("1.0.3")
        );
        assert_eq!(stock_mast_upgrade_needed(&fake_repo, &new_fw), None);
        assert_eq!(stock_mast_upgrade_needed(&fake_repo, &dev_ver_fw), None);
        assert_eq!(stock_mast_upgrade_needed(&fake_repo, &local_fw), None);

        // Dynamic MAST_VERSION lookup from tools/macos/install-mast.sh
        std::fs::create_dir_all(fake_repo.join("tools/macos")).unwrap();
        std::fs::write(
            fake_repo.join("tools/macos/install-mast.sh"),
            "#!/bin/zsh\nMAST_VERSION=\"1.0.45\"\n",
        )
        .unwrap();
        assert_eq!(recommended_mast_version(&fake_repo), "1.0.45");
        assert_eq!(
            stock_mast_upgrade_needed(&fake_repo, &new_fw).as_deref(),
            Some("1.0.40")
        );

        let cli = Cli::try_parse_from(["hayt", "install", "mast", "--dry-run"]).unwrap();
        match cli.command {
            TopCommand::Install { component, dry_run } => {
                assert_eq!(component, "mast");
                assert!(dry_run);
            }
            _ => panic!("expected TopCommand::Install"),
        }
    }

    #[test]
    fn bridge_needs_rebuild_detects_missing_outputs() {
        let root = workspace_root();
        let missing = root.join("target/nonexistent-bridge-dir-for-test");
        assert!(bridge_needs_rebuild(&root, &missing, true));
        assert!(bridge_needs_rebuild(&root, &missing, false));

        // Mast-only check succeeds when Mast dylib/conf + arm64-unix dylib are present & fresh without Wine DLL.
        let tmp = tempfile::tempdir().unwrap();
        let fake_repo = tmp.path().join("repo");
        std::fs::create_dir_all(fake_repo.join("bridge/metal")).unwrap();
        std::fs::create_dir_all(fake_repo.join("tools/macos")).unwrap();
        std::fs::write(fake_repo.join("tools/macos/build-metal-bridge.sh"), "#!/bin/sh\n").unwrap();
        std::fs::write(fake_repo.join("bridge/metal/bridge.m"), "\n").unwrap();
        std::thread::sleep(std::time::Duration::from_millis(20));
        let bdir = fake_repo.join("target/metal-arm64");
        std::fs::create_dir_all(bdir.join("arm64-unix")).unwrap();
        std::fs::create_dir_all(bdir.join("mast-bridges/hayt-metal")).unwrap();
        std::fs::write(bdir.join("arm64-unix/hayt_metal.dylib"), "stub").unwrap();
        std::fs::write(bdir.join("mast-bridges/hayt-metal/libhayt_metal_mast.dylib"), "stub").unwrap();
        std::fs::write(bdir.join("mast-bridges/hayt-metal/bridge.conf"), "library libhayt_metal_mast.dylib\n").unwrap();
        assert!(!bridge_needs_rebuild(&fake_repo, &bdir, false));
        assert!(bridge_needs_rebuild(&fake_repo, &bdir, true));
    }

    #[test]
    fn arm64_wine_runtime_env_sets_crossarch_and_wine_defaults() {
        let defaults: BTreeMap<_, _> = arm64_wine_runtime_env(9, |_| None).into_iter().collect();
        assert_eq!(defaults["LMISXH_AKMOCL_EFLAGS"], "0");
        assert_eq!(defaults["WINEMSYNC"], "1");
        assert_eq!(defaults["FEX_MULTIBLOCK"], "1");
        assert_eq!(defaults["FEX_DISKCACHE"], "1");
        assert_eq!(defaults["FEX_DISABLEL2CACHE"], "1");
        assert_eq!(defaults["FEX_DISKCACHEMAXFILESIZE"], "4294967296");
        assert_eq!(defaults["WINEDEBUG"], "-all");
        assert_eq!(defaults["FEX_HOSTFEATURES"], "disableafp,disablerpres");
        for family in [7, 8, 10] {
            assert!(arm64_wine_runtime_env(family, |_| None).iter().all(|(k, _)| *k != "FEX_HOSTFEATURES"));
        }
        assert_eq!(
            defaults["WINEDLLOVERRIDES"],
            "mscoree,mshtml=;winedbg.exe=d;d3d12,d3d12core,dxgi=b"
        );

        let overridden: BTreeMap<_, _> = arm64_wine_runtime_env(9, |k| match k {
            "FEX_HOSTFEATURES" => Some("off".to_owned()),
            "LMISXH_AKMOCL_EFLAGS" => Some("1".to_owned()),
            "WINEDEBUG" => Some("+loaddll".to_owned()),
            "WINEDLLOVERRIDES" => Some("foo=n".to_owned()),
            _ => None,
        })
        .into_iter()
        .collect();
        assert_eq!(overridden["LMISXH_AKMOCL_EFLAGS"], "1");
        assert_eq!(overridden["WINEDEBUG"], "+loaddll");
        assert!(!overridden.contains_key("FEX_HOSTFEATURES"), "the caller's own value stays in the environment");
        assert_eq!(
            overridden["WINEDLLOVERRIDES"],
            "mscoree,mshtml=;winedbg.exe=d;d3d12,d3d12core,dxgi=b;foo=n"
        );
    }

    #[test]
    fn mast_cli_dry_run_and_bridge_staging() {
        let parsed = Cli::try_parse_from([
            "hayt",
            "run",
            "--runtime",
            "mast",
            "--dry-run",
            "--no-build",
            "/tmp/game/title.exe",
        ])
        .unwrap();
        assert!(matches!(
            parsed.command,
            TopCommand::Run {
                runtime: Some(ref rt),
                dry_run: true,
                no_build: true,
                ..
            } if rt == "mast"
        ));

        let tmp = tempfile::tempdir().unwrap();
        let fake_fw = tmp.path().join("mast.framework");
        let fake_helper = fake_fw.join("Versions/Current/Helpers/mast");
        let fake_builtin = fake_fw.join("Versions/Current/Bridges/other");
        std::fs::create_dir_all(fake_helper.parent().unwrap()).unwrap();
        std::fs::create_dir_all(&fake_builtin).unwrap();
        std::fs::write(&fake_helper, "#!/bin/sh\n").unwrap();
        std::fs::write(fake_builtin.join("bridge.conf"), "library libother.dylib\n").unwrap();

        let fake_bridge_dir = tmp.path().join("metal-arm64");
        let hayt_plug = fake_bridge_dir.join("mast-bridges/hayt-metal");
        std::fs::create_dir_all(&hayt_plug).unwrap();
        std::fs::write(hayt_plug.join("bridge.conf"), "library libhayt_metal_mast.dylib\n").unwrap();

        let merged = stage_mast_bridge_folder(&fake_bridge_dir, &fake_fw).unwrap();
        assert!(merged.join("other/bridge.conf").is_file());
        assert!(merged.join("hayt-metal/bridge.conf").is_file());
        assert_eq!(mast_cli_bin(&fake_fw), fake_helper);
    }

    #[test]
    fn parse_mast_inspect_container_id_handles_real_and_unrun_outputs() {
        let ready = "kind       console program\nprocessor  x86-64\ncontainer  f6f99f069b6f31ae5ddc10d90bf2302d\n";
        assert_eq!(
            parse_mast_inspect_container_id(ready).as_deref(),
            Some("f6f99f069b6f31ae5ddc10d90bf2302d")
        );
        let unrun = "kind       console program\ncontainer  made at the first launch\n";
        assert_eq!(parse_mast_inspect_container_id(unrun), None);
        assert_eq!(parse_mast_inspect_container_id("kind       console program\n"), None);
    }

    #[cfg(unix)]
    fn write_fake_mast_helper(fw: &Path, script: &str) {
        use std::io::Write;
        use std::process::Stdio;
        let helper = fw.join("Versions/Current/Helpers/mast");
        std::fs::create_dir_all(helper.parent().unwrap()).unwrap();
        // Write and chmod in a short-lived child so parallel test forks never
        // inherit a writable fd to `helper` and trip Linux ETXTBSY on execve.
        let mut child = Command::new("sh")
            .args(["-c", "cat > \"$1\" && chmod 0755 \"$1\"", "_"])
            .arg(&helper)
            .stdin(Stdio::piped())
            .spawn()
            .expect("spawn sh to write fake mast helper");
        {
            let mut stdin = child.stdin.take().expect("piped stdin");
            stdin.write_all(script.as_bytes()).expect("write fake mast script");
        }
        let status = child.wait().expect("wait for fake mast helper writer");
        assert!(status.success(), "failed to write fake mast helper: {status}");
    }

    #[cfg(unix)]
    #[test]
    fn find_mast_container_dir_prefers_inspected_rt_exe_over_first_container() {
        let tmp = tempfile::tempdir().unwrap();
        let fw = tmp.path().join("mast.framework");
        let containers_root = tmp.path().join("containers");
        let first = containers_root.join("1111111111111111");
        let second = containers_root.join("2222222222222222");
        std::fs::create_dir_all(&first).unwrap();
        std::fs::create_dir_all(&second).unwrap();
        let rt_exe = tmp.path().join("hayt-rt.exe");
        std::fs::write(&rt_exe, "").unwrap();

        let script = format!(
            "#!/bin/sh\n\
case \"$1\" in\n\
  inspect)\n\
    printf 'kind       console program\\ncontainer  2222222222222222\\n'\n\
    ;;\n\
  containers)\n\
    if [ \"$2\" = \"path\" ] && [ \"$3\" = \"2222222222222222\" ]; then\n\
      printf '%s\\n' '{}'\n\
    else\n\
      printf '1111111111111111  hayt-rt.exe\\n2222222222222222  hayt-rt.exe\\n'\n\
    fi\n\
    ;;\n\
  *)\n\
    exit 1\n\
    ;;\n\
esac\n",
            second.display()
        );
        write_fake_mast_helper(&fw, &script);

        assert_eq!(
            find_mast_container_dir_in(&fw, Some(&rt_exe), false, &containers_root),
            Some(second)
        );
    }

    #[cfg(unix)]
    #[test]
    fn find_mast_container_dir_bootstraps_unrun_rt_exe_without_stealing_other_container() {
        let tmp = tempfile::tempdir().unwrap();
        let fw = tmp.path().join("mast.framework");
        let containers_root = tmp.path().join("containers");
        let other = containers_root.join("1111111111111111");
        let expected = containers_root.join("3333333333333333");
        std::fs::create_dir_all(&other).unwrap();
        std::fs::create_dir_all(&expected).unwrap();
        let rt_exe = tmp.path().join("hayt-rt.exe");
        std::fs::write(&rt_exe, "").unwrap();
        let marker = tmp.path().join("bootstrapped");

        let script = format!(
            "#!/bin/sh\n\
MARKER='{}'\n\
case \"$1\" in\n\
  inspect)\n\
    if [ -f \"$MARKER\" ]; then\n\
      printf 'kind       console program\\ncontainer  3333333333333333\\n'\n\
    else\n\
      printf 'kind       console program\\ncontainer  made at the first launch\\n'\n\
    fi\n\
    ;;\n\
  run)\n\
    if [ \"$3\" = \"--help\" ]; then\n\
      : > \"$MARKER\"\n\
      exit 0\n\
    fi\n\
    exit 1\n\
    ;;\n\
  containers)\n\
    if [ \"$2\" = \"path\" ] && [ \"$3\" = \"3333333333333333\" ]; then\n\
      printf '%s\\n' '{}'\n\
    else\n\
      printf '1111111111111111  hayt-rt.exe\\n'\n\
    fi\n\
    ;;\n\
  *)\n\
    exit 1\n\
    ;;\n\
esac\n",
            marker.display(),
            expected.display()
        );
        write_fake_mast_helper(&fw, &script);

        assert_eq!(
            find_mast_container_dir_in(&fw, Some(&rt_exe), false, &containers_root),
            None
        );
        assert!(!marker.exists());
        assert_eq!(
            find_mast_container_dir_in(&fw, Some(&rt_exe), true, &containers_root),
            Some(expected)
        );
        assert!(marker.exists());
    }

    #[cfg(unix)]
    #[test]
    fn find_mast_container_dir_falls_back_to_containers_when_rt_exe_absent() {
        let tmp = tempfile::tempdir().unwrap();
        let fw = tmp.path().join("mast.framework");
        let containers_root = tmp.path().join("containers");
        let first = containers_root.join("1111111111111111");
        std::fs::create_dir_all(&first).unwrap();

        let script = "#!/bin/sh\n\
if [ \"$1\" = \"containers\" ]; then\n\
  printf '1111111111111111  hayt-rt.exe\\n'\n\
  exit 0\n\
fi\n\
exit 1\n";
        write_fake_mast_helper(&fw, script);

        assert_eq!(
            find_mast_container_dir_in(&fw, None, false, &containers_root),
            Some(first)
        );
    }

    #[test]
    fn mast_run_args_forwards_guest_env_before_program() {
        let root = workspace_root();
        let mut overrides = BTreeMap::new();
        overrides.insert("HAYT_MAST_DIR".to_owned(), "/opt/Mast.app".to_owned());
        overrides.insert("HAYT_GPU".to_owned(), "metal".to_owned());
        overrides.insert("HAYT_CACHE_DIR".to_owned(), "/Users/tester/cache".to_owned());
        let resolved = resolve_cli_config(
            &root,
            "",
            Some("runtime=arm64-mast"),
            None,
            overrides,
            &[],
            false,
        )
        .unwrap();

        let guest_env = mast_guest_env(
            &resolved,
            [
                ("RUST_LOG".to_owned(), "info".to_owned()),
                ("VIRAGE_FLIGHT".to_owned(), "1".to_owned()),
                ("BENCHMARK_RUN_DIR".to_owned(), r"C:\hayt-bench\run1".to_owned()),
                ("HAYT_CPU_PROFILE".to_owned(), r"C:\hayt\cpu.txt".to_owned()),
                ("HAYT_CPU_PROFILE_AFTER".to_owned(), "25".to_owned()),
                ("UNRELATED_HOST_VAR".to_owned(), "ignore-me".to_owned()),
            ],
        );
        assert!(!guest_env.contains_key("HAYT_MAST_DIR"));
        assert!(!guest_env.contains_key("UNRELATED_HOST_VAR"));
        assert_eq!(guest_env["HAYT_MAST"], "1");
        assert_eq!(guest_env["HAYT_GPU"], "metal");
        assert_eq!(guest_env["HAYT_METAL_DLL"], "hayt_metal_mast.dll");
        assert_eq!(guest_env["HAYT_CACHE_DIR"], r"C:\hayt\cache");
        assert_eq!(guest_env["HAYT_DATA_DIR"], r"C:\hayt\saves");
        assert_eq!(guest_env["HAYT_CONTROLS_FILE"], r"C:\hayt\saves\controls.ini");
        assert_eq!(guest_env["HAYT_HOST_CAPS"], resolved.host.to_spec());
        assert_eq!(guest_env["RUST_LOG"], "info");
        assert_eq!(guest_env["VIRAGE_FLIGHT"], "1");
        assert_eq!(guest_env["BENCHMARK_RUN_DIR"], r"C:\hayt-bench\run1");
        assert_eq!(guest_env["HAYT_CPU_PROFILE"], r"C:\hayt\cpu.txt");
        assert_eq!(guest_env["HAYT_CPU_PROFILE_AFTER"], "25");

        let game_dir = Path::new("/tmp/game");
        let rt_exe = Path::new("/tmp/rt/hayt-rt.exe");
        let title_args = vec!["-windowed".to_owned(), "-dx12".to_owned()];
        let args: Vec<String> = mast_run_args(
            game_dir,
            rt_exe,
            resolved.get("HAYT_CONSOLE"),
            r"E:\title.exe",
            &title_args,
            &guest_env,
        )
        .into_iter()
        .map(|s| s.to_string_lossy().into_owned())
        .collect();

        let rt_pos = args.iter().position(|a| a == "/tmp/rt/hayt-rt.exe").unwrap();
        let before_rt = &args[..rt_pos];
        let after_rt = &args[rt_pos..];

        assert_eq!(&before_rt[..3], &["run", "--in", "/tmp/game"]);
        for expected in [
            "HAYT_MAST=1",
            "HAYT_GPU=metal",
            "HAYT_METAL_DLL=hayt_metal_mast.dll",
            r"HAYT_CACHE_DIR=C:\hayt\cache",
            r"HAYT_DATA_DIR=C:\hayt\saves",
            r"HAYT_CONTROLS_FILE=C:\hayt\saves\controls.ini",
            "VIRAGE_FLIGHT=1",
            r"BENCHMARK_RUN_DIR=C:\hayt-bench\run1",
        ] {
            assert!(
                before_rt.windows(2).any(|w| w[0] == "--env" && w[1] == expected),
                "missing --env {expected} before rt_exe: {before_rt:?}"
            );
        }
        assert!(
            before_rt
                .windows(2)
                .any(|w| w[0] == "--env" && w[1] == format!("HAYT_HOST_CAPS={}", resolved.host.to_spec()))
        );
        assert!(
            !before_rt.iter().any(|a| a.starts_with("HAYT_MAST_DIR=")),
            "HAYT_MAST_DIR must not be forwarded to the guest"
        );
        let dashdash = after_rt.iter().position(|a| a == "--").unwrap();
        assert_eq!(after_rt[dashdash - 1], r"E:\title.exe");
        assert_eq!(&after_rt[dashdash + 1..], &["-windowed", "-dx12"]);
    }

    #[test]
    fn mast_guest_env_rewrites_wine_z_game_dir_and_preserves_e_drive() {
        let root = workspace_root();
        let mut overrides = BTreeMap::new();
        overrides.insert("HAYT_GAME_DIR".to_owned(), r"Z:\Users\tester\game".to_owned());
        let resolved = resolve_cli_config(
            &root,
            "",
            Some("runtime=arm64-mast"),
            None,
            overrides,
            &[],
            false,
        )
        .unwrap();
        let guest_env = mast_guest_env(&resolved, []);
        assert_eq!(guest_env["HAYT_GAME_DIR"], r"E:\");

        let mut e_ov = BTreeMap::new();
        e_ov.insert("HAYT_GAME_DIR".to_owned(), r"E:\sub".to_owned());
        let resolved_e = resolve_cli_config(
            &root,
            "",
            Some("runtime=arm64-mast"),
            None,
            e_ov,
            &[],
            false,
        )
        .unwrap();
        let guest_env_e = mast_guest_env(&resolved_e, []);
        assert_eq!(guest_env_e["HAYT_GAME_DIR"], r"E:\sub");
    }

    #[test]
    fn mast_guest_env_rewrites_wine_z_cache_data_and_controls_paths() {
        let root = workspace_root();
        let mut overrides = BTreeMap::new();
        overrides.insert("HAYT_CACHE_DIR".to_owned(), r"Z:\Users\tester\cache".to_owned());
        overrides.insert("HAYT_DATA_DIR".to_owned(), r"z:\Users\tester\saves".to_owned());
        overrides.insert(
            "HAYT_CONTROLS_FILE".to_owned(),
            r"Z:\Users\tester\saves\controls.ini".to_owned(),
        );
        let resolved = resolve_cli_config(
            &root,
            "",
            Some("runtime=arm64-mast"),
            None,
            overrides,
            &[],
            false,
        )
        .unwrap();
        let guest_env = mast_guest_env(&resolved, []);
        assert_eq!(guest_env["HAYT_CACHE_DIR"], r"C:\hayt\cache");
        assert_eq!(guest_env["HAYT_DATA_DIR"], r"C:\hayt\saves");
        assert_eq!(
            guest_env["HAYT_CONTROLS_FILE"],
            r"C:\hayt\saves\controls.ini"
        );

        let mut c_ov = BTreeMap::new();
        c_ov.insert("HAYT_CACHE_DIR".to_owned(), r"C:\custom\cache".to_owned());
        c_ov.insert("HAYT_DATA_DIR".to_owned(), r"C:\custom\saves".to_owned());
        c_ov.insert(
            "HAYT_CONTROLS_FILE".to_owned(),
            r"E:\controls.ini".to_owned(),
        );
        let resolved_c = resolve_cli_config(
            &root,
            "",
            Some("runtime=arm64-mast"),
            None,
            c_ov,
            &[],
            false,
        )
        .unwrap();
        let guest_env_c = mast_guest_env(&resolved_c, []);
        assert_eq!(guest_env_c["HAYT_CACHE_DIR"], r"C:\custom\cache");
        assert_eq!(guest_env_c["HAYT_DATA_DIR"], r"C:\custom\saves");
        assert_eq!(guest_env_c["HAYT_CONTROLS_FILE"], r"E:\controls.ini");
    }

    #[test]
    fn resolve_cli_config_honors_translator_override_for_host_runtime() {
        let root = workspace_root();
        let mut overrides = BTreeMap::new();
        overrides.insert("HAYT_ARM64_TRANSLATOR".to_owned(), "mast".to_owned());
        let resolved = resolve_cli_config(
            &root,
            "seriesx-1440p-rt",
            None,
            None,
            overrides,
            &[],
            false,
        )
        .unwrap();
        assert_eq!(resolved.host.runtime, WineRuntime::Arm64Mast);
        assert_eq!(resolved.get("HAYT_THREAD_PRIORITY_CAP"), "0");
        assert_eq!(resolved.get("HAYT_METAL_PUMP_WRAP_CACHE"), "1");
    }

    #[test]
    fn rewrite_mast_posix_path_maps_inside_game_only() {
        let tmp = tempfile::tempdir().unwrap();
        let game = tmp.path().join("game");
        let sub = game.join("shaders");
        std::fs::create_dir_all(&sub).unwrap();
        let inside = sub.join("profile.toml");
        std::fs::write(&inside, "").unwrap();
        let outside = tmp.path().join("outside.toml");
        std::fs::write(&outside, "").unwrap();
        assert_eq!(
            rewrite_mast_posix_path(inside.to_str().unwrap(), &game).as_deref(),
            Some(r"E:\shaders\profile.toml")
        );
        assert_eq!(
            rewrite_mast_posix_path(outside.to_str().unwrap(), &game),
            None
        );
    }

    #[test]
    fn mast_guest_env_preserves_hayt_mods_and_maps_game_mods_dir() {
        let tmp = tempfile::tempdir().unwrap();
        let root = workspace_root();
        let game = tmp.path().join("game");
        let mods = game.join("mods");
        std::fs::create_dir_all(&mods).unwrap();

        let mut overrides = BTreeMap::new();
        overrides.insert("HAYT_MODS".to_owned(), "1".to_owned());
        overrides.insert("HAYT_MODS_DIR".to_owned(), mods.to_str().unwrap().to_owned());
        let resolved = resolve_cli_config(
            &root,
            "default",
            Some("gpu=apple9,ram=64,macos=27,runtime=mast"),
            None,
            overrides,
            &[],
            false,
        )
        .unwrap();
        assert_eq!(resolved.warning_count(), 0);
        assert!(!resolved.has_conflicts());
        let guest_env = mast_guest_env(&resolved, []);
        assert_eq!(guest_env.get("HAYT_MODS").map(String::as_str), Some("1"));
        assert_eq!(
            rewrite_mast_posix_path(guest_env.get("HAYT_MODS_DIR").unwrap(), &game).as_deref(),
            Some(r"E:\mods")
        );
    }

    #[test]
    fn parse_codesign_field_extracts_team_and_authority() {
        let signed = "\
Executable=/tmp/mast
Signature size=4738
Authority=Developer ID Application: Example Dev (ABCDE12345)
Authority=Developer ID Certification Authority
TeamIdentifier=ABCDE12345
";
        assert_eq!(parse_codesign_field(signed, "TeamIdentifier").as_deref(), Some("ABCDE12345"));
        assert_eq!(
            parse_codesign_field(signed, "Authority").as_deref(),
            Some("Developer ID Application: Example Dev (ABCDE12345)")
        );
        let adhoc = "Signature=adhoc\nTeamIdentifier=not set\n";
        assert_eq!(parse_codesign_field(adhoc, "TeamIdentifier").as_deref(), Some("not set"));
        assert_eq!(parse_codesign_field(adhoc, "Authority"), None);
    }

    #[test]
    fn runtime_needs_rebuild_detects_missing_and_stale_sources() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        let bin = root.join("target/release/hayt-rt");
        assert!(runtime_needs_rebuild(root, &bin));

        std::fs::create_dir_all(root.join("crates/demo/src")).unwrap();
        std::fs::create_dir_all(root.join("apps/hayt/src")).unwrap();
        std::fs::create_dir_all(root.join("bridge/metal")).unwrap();
        std::fs::create_dir_all(root.join("crates/demo/target")).unwrap();
        std::fs::write(root.join("Cargo.toml"), "").unwrap();
        std::fs::write(root.join("Cargo.lock"), "").unwrap();
        std::fs::write(root.join("bridge/metal/bridge-config.h"), "").unwrap();
        std::fs::write(root.join("crates/demo/src/lib.rs"), "").unwrap();
        std::fs::write(root.join("apps/hayt/src/main.rs"), "").unwrap();

        std::thread::sleep(std::time::Duration::from_millis(20));
        std::fs::create_dir_all(bin.parent().unwrap()).unwrap();
        std::fs::write(&bin, "").unwrap();
        assert!(!runtime_needs_rebuild(root, &bin));

        // Ignored target/ directory should not trigger a rebuild.
        std::thread::sleep(std::time::Duration::from_millis(20));
        std::fs::write(root.join("crates/demo/target/gen.rs"), "").unwrap();
        assert!(!runtime_needs_rebuild(root, &bin));

        // Newer .rs source triggers rebuild.
        std::thread::sleep(std::time::Duration::from_millis(20));
        std::fs::write(root.join("crates/demo/src/lib.rs"), "// changed\n").unwrap();
        assert!(runtime_needs_rebuild(root, &bin));

        // Touching binary clears staleness; newer bridge-config.h triggers rebuild again.
        std::thread::sleep(std::time::Duration::from_millis(20));
        std::fs::write(&bin, "new").unwrap();
        assert!(!runtime_needs_rebuild(root, &bin));
        std::thread::sleep(std::time::Duration::from_millis(20));
        std::fs::write(root.join("bridge/metal/bridge-config.h"), "// abi\n").unwrap();
        assert!(runtime_needs_rebuild(root, &bin));
    }

    #[test]
    fn earlier_builds_caches_are_found_newest_first() {
        let tmp = tempfile::tempdir().unwrap();
        let own = tmp.path().join("own");
        for (name, file, age) in [("own", "pipelines/early-pipelines.txt", 0), ("old", "pipelines/early-pipelines.txt", 90), ("new", "pipelines/early-pipelines.txt", 5), ("translated", "shaders/x", 30)] {
            let path = tmp.path().join(name).join("hayt/cache").join(file);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(&path, b"k").unwrap();
            let at = std::time::SystemTime::now() - std::time::Duration::from_secs(age * 60);
            let dated = if name == "translated" { path.parent().unwrap() } else { &path };
            std::fs::File::open(dated).unwrap().set_modified(at).unwrap();
        }
        std::fs::create_dir_all(tmp.path().join("another-program/files")).unwrap();
        let found: Vec<_> = earlier_mast_caches(tmp.path(), &own);
        let want: Vec<_> = ["new", "translated", "old"].iter().map(|n| tmp.path().join(n).join("hayt/cache")).collect();
        assert_eq!(found, want);
        assert!(earlier_mast_caches(&tmp.path().join("none"), &own).is_empty());
    }

    #[test]
    fn parse_run_prewarm_action_maps_modes() {
        assert_eq!(parse_run_prewarm_action(""), Some(("auto", false)));
        assert_eq!(parse_run_prewarm_action("auto"), Some(("auto", false)));
        assert_eq!(parse_run_prewarm_action("AUTO"), Some(("auto", false)));
        assert_eq!(parse_run_prewarm_action("only"), Some(("only", true)));
        assert_eq!(parse_run_prewarm_action("ONLY"), Some(("only", true)));
        assert_eq!(parse_run_prewarm_action("1"), Some(("only", false)));
        assert_eq!(parse_run_prewarm_action("full"), Some(("pipelines", false)));
        assert_eq!(parse_run_prewarm_action("pipelines"), Some(("pipelines", false)));
        assert_eq!(parse_run_prewarm_action("all"), Some(("pipelines", false)));
        assert_eq!(parse_run_prewarm_action("recent"), Some(("recent", false)));
        assert_eq!(parse_run_prewarm_action("0"), None);
        assert_eq!(parse_run_prewarm_action("off"), None);
        assert_eq!(parse_run_prewarm_action("false"), None);
        assert_eq!(parse_run_prewarm_action("no"), None);
        assert_eq!(parse_run_prewarm_action("skip"), None);
    }

    #[test]
    fn resolve_bench_python_honors_override_and_probes_in_order() {
        assert_eq!(
            resolve_bench_python(Some("/custom/python3"), |_| false),
            OsString::from("/custom/python3")
        );
        assert_eq!(
            resolve_bench_python(Some("  "), |c| c == "/opt/homebrew/bin/python3.12"),
            OsString::from("/opt/homebrew/bin/python3.12")
        );
        assert_eq!(
            resolve_bench_python(None, |_| false),
            OsString::from("python3")
        );
    }

    #[test]
    fn bench_report_subcommand_parses_trailing_args() {
        let parsed = Cli::try_parse_from(["hayt", "bench", "report", "/tmp/run", "--url-only"])
            .expect("parse hayt bench report");
        assert!(matches!(
            parsed.command,
            TopCommand::Bench {
                ref subcommand,
                ref args,
            } if subcommand == "report" && args == &["/tmp/run", "--url-only"]
        ));

        let parsed_open = Cli::try_parse_from(["hayt", "bench", "report", "--open"])
            .expect("parse hayt bench report --open");
        assert!(matches!(
            parsed_open.command,
            TopCommand::Bench {
                ref subcommand,
                ref args,
            } if subcommand == "report" && args == &["--open"]
        ));
    }

    #[test]
    fn run_parses_benchmark_and_no_report_flags() {
        let parsed = Cli::try_parse_from(["hayt", "run", "--benchmark", "--no-report", "/tmp/title.exe"])
            .expect("parse hayt run --benchmark --no-report");
        assert!(matches!(
            parsed.command,
            TopCommand::Run {
                benchmark: true,
                no_report: true,
                ..
            }
        ));
    }

    #[test]
    fn last_session_log_path_honors_xdg_cache_home() {
        let xdg = last_session_log_path_from(|k| match k {
            "XDG_CACHE_HOME" => Some(OsString::from("/tmp/xdg-cache")),
            "HOME" => Some(OsString::from("/tmp/home")),
            _ => None,
        });
        assert_eq!(xdg, Some(PathBuf::from("/tmp/xdg-cache/hayt/last-session.log")));

        let home = last_session_log_path_from(|k| match k {
            "HOME" => Some(OsString::from("/tmp/home")),
            _ => None,
        });
        assert_eq!(home, Some(PathBuf::from("/tmp/home/.cache/hayt/last-session.log")));
    }

    #[test]
    fn collect_recent_mast_crash_logs_filters_empty_and_stale() {
        let dir = std::env::temp_dir().join(format!("hayt-crashlog-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let title_new = dir.join("hayt/saves/7952987A");
        let title_empty = dir.join("hayt/saves/00000001");
        let title_old = dir.join("hayt/saves/00000002");
        std::fs::create_dir_all(&title_new).unwrap();
        std::fs::create_dir_all(&title_empty).unwrap();
        std::fs::create_dir_all(&title_old).unwrap();

        std::fs::write(title_old.join("crashes.log"), "old crash").unwrap();
        std::fs::write(title_empty.join("crashes.log"), "").unwrap();
        let started_at = std::time::SystemTime::now() + std::time::Duration::from_secs(10);
        assert!(collect_recent_mast_crash_logs(&dir, started_at).is_empty());

        std::fs::write(title_new.join("crashes.log"), "Hayt: unhandled exception 0xc0000005\n").unwrap();
        let now_minus_1 = std::time::SystemTime::now() - std::time::Duration::from_secs(1);
        let found = collect_recent_mast_crash_logs(&dir, now_minus_1);
        assert_eq!(found.len(), 2);
        assert!(found.iter().any(|(id, p)| id == "7952987A" && p.ends_with("7952987A/crashes.log")));
        assert!(!found.iter().any(|(id, _)| id == "00000001"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sync_mast_cache_in_populates_empty_container_and_is_idempotent() {
        let base = std::env::temp_dir().join(format!("hayt-cache-sync-in-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let host = base.join("host");
        let container = base.join("container");
        std::fs::create_dir_all(host.join("shaders/hashA/00")).unwrap();
        std::fs::create_dir_all(host.join("pipelines")).unwrap();
        std::fs::write(host.join("shaders/hashA/00/a.bin"), b"shader-a").unwrap();
        std::fs::write(host.join("pipelines/early-pipelines.txt"), b"p1\n").unwrap();

        // Keep an unrelated bucket in the container; sync_mast_cache_in must not delete it.
        std::fs::create_dir_all(container.join("hayt/cache/shaders/otherHash")).unwrap();
        std::fs::write(
            container.join("hayt/cache/shaders/otherHash/keep.bin"),
            b"keep",
        )
        .unwrap();

        assert!(sync_mast_cache_in(&host, &container) > 0);
        assert_eq!(
            std::fs::read(container.join("hayt/cache/shaders/hashA/00/a.bin")).unwrap(),
            b"shader-a"
        );
        assert_eq!(
            std::fs::read(container.join("hayt/cache/pipelines/early-pipelines.txt")).unwrap(),
            b"p1\n"
        );
        assert!(
            container
                .join("hayt/cache/shaders/otherHash/keep.bin")
                .is_file()
        );
        // Second call sees matching files and does no work.
        assert_eq!(sync_mast_cache_in(&host, &container), 0);

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn sync_mast_cache_skips_when_host_and_container_match() {
        let base =
            std::env::temp_dir().join(format!("hayt-cache-sync-same-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let container = base.join("container");
        let same = container.join("hayt/cache");
        std::fs::create_dir_all(same.join("shaders/hashA")).unwrap();
        std::fs::write(same.join("shaders/hashA/a.bin"), b"x").unwrap();

        assert_eq!(sync_mast_cache_in(&same, &container), 0);
        assert_eq!(sync_mast_cache_out(&container, &same), 0);

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn sync_mast_cache_out_returns_new_shaders_and_grown_pipelines() {
        let base =
            std::env::temp_dir().join(format!("hayt-cache-sync-out-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let host = base.join("host");
        let container = base.join("container");
        std::fs::create_dir_all(host.join("shaders/hashA")).unwrap();
        std::fs::create_dir_all(host.join("pipelines")).unwrap();
        std::fs::write(host.join("shaders/hashA/a.bin"), b"orig").unwrap();
        std::fs::write(host.join("pipelines/early-pipelines.txt"), b"p1\n").unwrap();

        std::fs::create_dir_all(container.join("hayt/cache/shaders/hashA")).unwrap();
        std::fs::create_dir_all(container.join("hayt/cache/shaders/hashB")).unwrap();
        std::fs::create_dir_all(container.join("hayt/cache/pipelines")).unwrap();
        std::fs::write(container.join("hayt/cache/shaders/hashA/a.bin"), b"changed").unwrap();
        std::fs::write(container.join("hayt/cache/shaders/hashA/b.bin"), b"new-b").unwrap();
        std::fs::write(container.join("hayt/cache/shaders/hashB/c.bin"), b"new-c").unwrap();
        std::fs::write(
            container.join("hayt/cache/pipelines/early-pipelines.txt"),
            b"p1\np2\n",
        )
        .unwrap();

        assert!(sync_mast_cache_out(&container, &host) >= 3);
        // Existing matching-path shader file is preserved.
        assert_eq!(
            std::fs::read(host.join("shaders/hashA/a.bin")).unwrap(),
            b"orig"
        );
        assert_eq!(
            std::fs::read(host.join("shaders/hashA/b.bin")).unwrap(),
            b"new-b"
        );
        assert_eq!(
            std::fs::read(host.join("shaders/hashB/c.bin")).unwrap(),
            b"new-c"
        );
        assert_eq!(
            std::fs::read(host.join("pipelines/early-pipelines.txt")).unwrap(),
            b"p1\np2\n"
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn cli_parses_diagnose_snap_workaround_cache_and_safe_flags() {
        let c1 = Cli::try_parse_from([
            "hayt",
            "run",
            "--safe",
            "--snap",
            "--no-workarounds",
            "game.exe",
        ])
        .unwrap();
        assert!(matches!(
            c1.command,
            TopCommand::Run {
                safe: true,
                snap: true,
                no_workarounds: true,
                ..
            }
        ));

        let c2 = Cli::try_parse_from([
            "hayt",
            "diagnose",
            "--symptom",
            "water",
            "--json",
            "--snaps",
            "--exit-code",
            "137",
        ])
        .unwrap();
        assert!(matches!(
            c2.command,
            TopCommand::Diagnose {
                json: true,
                snaps: true,
                exit_code: Some(137),
                ..
            }
        ));

        let c3 = Cli::try_parse_from(["hayt", "snap", "--frames", "8", "--stride", "2", "--json"])
            .unwrap();
        assert!(matches!(
            c3.command,
            TopCommand::Snap {
                frames: 8,
                stride: 2,
                json: true,
                ..
            }
        ));

        let c4 = Cli::try_parse_from([
            "hayt",
            "workaround",
            "add",
            "HAYT_METAL_CANONICAL_SPANS=0",
            "--reason",
            "water squares",
        ])
        .unwrap();
        assert!(matches!(
            c4.command,
            TopCommand::Workaround {
                sub: WorkaroundSub::Add { .. }
            }
        ));

        let c5 = Cli::try_parse_from(["hayt", "cache", "reset", "--yes"]).unwrap();
        assert!(matches!(
            c5.command,
            TopCommand::Cache {
                sub: CacheSub::Reset { yes: true, .. }
            }
        ));
    }

    #[test]
    fn reset_cache_dir_only_removes_cache_entries_and_preserves_other_files() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        std::fs::create_dir_all(root.join("shaders/bucket1")).unwrap();
        std::fs::create_dir_all(root.join("pipelines")).unwrap();
        std::fs::create_dir_all(root.join("saves")).unwrap();
        std::fs::write(root.join("shaders/bucket1/s.air"), b"ir").unwrap();
        std::fs::write(root.join("pipelines/p.bin"), b"pipe").unwrap();
        std::fs::write(root.join("archive.metallib"), b"lib").unwrap();
        std::fs::write(root.join("saves/slot0.sav"), b"keep").unwrap();

        let removed = reset_cache_dir(root).unwrap();
        assert_eq!(removed, 3);
        assert!(!root.join("shaders").exists());
        assert!(!root.join("pipelines").exists());
        assert!(!root.join("archive.metallib").exists());
        assert_eq!(std::fs::read(root.join("saves/slot0.sav")).unwrap(), b"keep");
    }

    #[test]
    fn trigger_snap_burst_writes_trigger_and_sanitized_moment() {
        let dir = tempfile::tempdir().unwrap();
        let snap_dir = dir.path().join("snaps/s1");
        let trigger_path = snap_dir.join("trigger");
        let log_path = dir.path().join("session.log");
        let session_file = dir.path().join("active-snap-session.toml");

        std::fs::write(
            &log_path,
            "hayt-run: profile=default intent=11111111 effective=22222222\n\
             loaded=/Users/example/secret/game.exe\n\
             frame=100 fps=60.0 gpu=10.1 gpu_errors=0\n",
        )
        .unwrap();
        save_active_snap_session(
            &session_file,
            &ActiveSnapSession {
                snap_dir: snap_dir.clone(),
                trigger_path: trigger_path.clone(),
                log_path: Some(log_path),
                manifest: "hayt-run: profile=default".to_owned(),
                started_at_unix: 1000,
                next_seq: 0,
            },
        )
        .unwrap();

        let res = trigger_snap_burst(&session_file, None, 6, 1).unwrap();
        assert_eq!(res.label, "snap-01");
        assert_eq!(std::fs::read_to_string(&trigger_path).unwrap(), "snap-01 6 1\n");
        let moment = std::fs::read_to_string(&res.moment_path).unwrap();
        assert!(moment.contains("hayt-snap: id=snap-01 frames=6 stride=1"));
        assert!(!moment.contains("example"));
        assert!(moment.contains("<redacted-path>"));
    }

    #[test]
    fn flash_watch_is_started_and_ended_through_the_snap_trigger() {
        let dir = tempfile::tempdir().unwrap();
        let session_file = dir.path().join("active-snap-session.toml");
        assert!(trigger_flash_watch(&session_file, 5).is_err(), "no session is running");
        let trigger_path = dir.path().join("snaps/trigger");
        save_active_snap_session(
            &session_file,
            &ActiveSnapSession {
                snap_dir: dir.path().join("snaps"),
                trigger_path: trigger_path.clone(),
                log_path: None,
                manifest: String::new(),
                started_at_unix: 1000,
                next_seq: 0,
            },
        )
        .unwrap();
        for (minutes, line) in [(5, ".watch 5\n"), (600, ".watch 60\n"), (0, ".watch 0\n")] {
            trigger_flash_watch(&session_file, minutes).unwrap();
            assert_eq!(std::fs::read_to_string(&trigger_path).unwrap(), line);
        }

        let watch = |args: &[&str]| match Cli::try_parse_from(args).map(|c| c.command) {
            Ok(TopCommand::Snap { watch, .. }) => Some(watch),
            _ => None,
        };
        assert_eq!(watch(&["hayt", "snap"]), Some(None));
        assert_eq!(watch(&["hayt", "snap", "--watch"]), Some(Some(5)));
        assert_eq!(watch(&["hayt", "snap", "--watch", "0"]), Some(Some(0)));
        assert_eq!(watch(&["hayt", "snap", "--watch", "61"]), None);
        assert_eq!(watch(&["hayt", "snap", "--watch", "--frames", "3"]), None);
    }

    #[test]
    fn inspect_redstone_neural_status_covers_ready_stale_failed_and_missing() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        assert_eq!(
            inspect_redstone_neural_status(root, "800x600", "Apple M5", "26B131"),
            RedstoneNeuralStatus::UnsupportedSize
        );
        assert_eq!(
            inspect_redstone_neural_status(root, "1280x720", "Apple M5", "26B131"),
            RedstoneNeuralStatus::NeedsRebuild { stale_build: false }
        );

        let size_dir = root.join("neural/1280x720");
        std::fs::create_dir_all(&size_dir).unwrap();
        std::fs::write(size_dir.join("neural.metal"), "").unwrap();
        std::fs::write(size_dir.join("plan.json"), "{}").unwrap();
        for part in ["look", "flow2", "flow3", "flow4", "blend"] {
            let pkg = size_dir.join(format!("{part}.mlpackage"));
            std::fs::create_dir_all(&pkg).unwrap();
            std::fs::write(pkg.join("Manifest.json"), "{}").unwrap();
        }

        // Empty tested -> NeedsRebuild { stale_build: false }
        std::fs::write(size_dir.join("redstone.json"), r#"{"v":1,"tested":{}}"#).unwrap();
        assert_eq!(
            inspect_redstone_neural_status(root, "1280x720", "Apple M5", "26B131"),
            RedstoneNeuralStatus::NeedsRebuild { stale_build: false }
        );

        // Matching chip/build + ok:true + paced>0 -> Ready
        std::fs::write(
            size_dir.join("redstone.json"),
            r#"{"v":1,"tested":{"ok":true,"chip":"Apple M5","build":"26B131","paced":2.38}}"#,
        )
        .unwrap();
        assert_eq!(
            inspect_redstone_neural_status(root, "1280x720", "Apple M5", "26B131"),
            RedstoneNeuralStatus::Ready
        );

        // Different macOS build -> NeedsRebuild { stale_build: true }
        assert_eq!(
            inspect_redstone_neural_status(root, "1280x720", "Apple M5", "26C100"),
            RedstoneNeuralStatus::NeedsRebuild { stale_build: true }
        );

        // Failed on this exact host -> FailedThisHost
        std::fs::write(
            size_dir.join("redstone.json"),
            r#"{"v":1,"tested":{"ok":false,"chip":"Apple M5","build":"26B131"}}"#,
        )
        .unwrap();
        assert_eq!(
            inspect_redstone_neural_status(root, "1280x720", "Apple M5", "26B131"),
            RedstoneNeuralStatus::FailedThisHost
        );

        // Missing package file -> NeedsRebuild { stale_build: false }
        std::fs::remove_file(size_dir.join("blend.mlpackage/Manifest.json")).unwrap();
        assert_eq!(
            inspect_redstone_neural_status(root, "1280x720", "Apple M5", "26B131"),
            RedstoneNeuralStatus::NeedsRebuild { stale_build: false }
        );
    }

    #[test]
    fn clean_inventory_dedups_symlinked_cache_and_preserves_runtime_assets() {
        let dir = tempfile::tempdir().unwrap();
        let repo = dir.path().join("repo");
        let cache = dir.path().join("cache");
        let target = repo.join("target");
        std::fs::create_dir_all(&target).unwrap();
        std::fs::create_dir_all(&cache).unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(&target, cache.join("target")).unwrap();

        // Reclaimable Wine/FEX build dirs and tarballs.
        std::fs::create_dir_all(target.join("wine-arm64-build")).unwrap();
        std::fs::write(target.join("wine-arm64-build/obj.o"), vec![1u8; 64]).unwrap();
        std::fs::create_dir_all(target.join("wine-arm64-src")).unwrap();
        std::fs::write(target.join("wine-arm64-src/a.c"), vec![2u8; 32]).unwrap();
        std::fs::write(target.join("llvm-mingw-20261202-ucrt.tar.xz"), vec![3u8; 16]).unwrap();

        // Reclaimable Cargo intermediates vs preserved final binaries.
        std::fs::create_dir_all(target.join("release/deps")).unwrap();
        std::fs::write(target.join("release/deps/libfoo.rlib"), vec![4u8; 40]).unwrap();
        std::fs::write(target.join("release/hayt"), b"bin").unwrap();
        std::fs::write(target.join("release/hayt-rt"), b"bin").unwrap();
        std::fs::create_dir_all(target.join("x86_64-pc-windows-gnullvm/release/deps")).unwrap();
        std::fs::write(target.join("x86_64-pc-windows-gnullvm/release/deps/x.rlib"), vec![5u8; 20]).unwrap();
        std::fs::write(target.join("x86_64-pc-windows-gnullvm/release/hayt-rt.exe"), b"exe").unwrap();
        std::fs::create_dir_all(target.join("arm64ec-pc-windows-msvc/release/deps")).unwrap();
        std::fs::write(target.join("arm64ec-pc-windows-msvc/release/deps/a.rlib"), vec![9u8; 30]).unwrap();
        std::fs::write(target.join("arm64ec-pc-windows-msvc/release/hayt-rt.exe"), vec![10u8; 15]).unwrap();
        std::fs::create_dir_all(target.join("debug")).unwrap();
        std::fs::write(target.join("debug/dbg"), vec![6u8; 10]).unwrap();

        // Optional ARM64 Wine runtime assets.
        std::fs::create_dir_all(target.join("wine-arm64/bin")).unwrap();
        std::fs::write(target.join("wine-arm64/bin/wine"), vec![7u8; 50]).unwrap();
        std::fs::create_dir_all(cache.join("arm64ec-sdk")).unwrap();
        std::fs::write(cache.join("arm64ec-sdk/a.lib"), vec![8u8; 25]).unwrap();

        // Preserved assets that must never be listed or removed.
        std::fs::create_dir_all(target.join("mast")).unwrap();
        std::fs::write(target.join("mast/keep"), b"keep").unwrap();
        std::fs::create_dir_all(target.join("metal-arm64")).unwrap();
        std::fs::write(target.join("metal-arm64/keep"), b"keep").unwrap();
        std::fs::create_dir_all(target.join("wineprefix-arm64-play")).unwrap();
        std::fs::write(target.join("wineprefix-arm64-play/keep"), b"keep").unwrap();

        let inv = collect_cleanup_inventory(&repo, &cache);
        assert_eq!(inv.wine_build_bytes, 64 + 32 + 16);
        // `arm64ec-pc-windows-msvc/release/deps` (30 B) counts under cargo_build only;
        // `arm64ec-pc-windows-msvc/release/hayt-rt.exe` (15 B) counts under wine_runtime only.
        assert_eq!(inv.cargo_build_bytes, 40 + 20 + 30 + 10);
        assert_eq!(inv.wine_runtime_bytes, 50 + 25 + 15);
        assert_eq!(
            inv.wine_build_bytes + inv.cargo_build_bytes + inv.wine_runtime_bytes,
            64 + 32 + 16 + 40 + 20 + 30 + 10 + 50 + 25 + 15
        );

        let (freed, errors) = apply_cleanup(&repo, &cache, &mut collect_cleanup_inventory(&repo, &cache).items, true, true, false);
        assert!(errors.is_empty(), "unexpected errors: {errors:?}");
        assert_eq!(freed, 64 + 32 + 16 + 40 + 20 + 30 + 10);
        assert!(!target.join("wine-arm64-build").exists());
        assert!(!target.join("release/deps").exists());
        assert!(!target.join("arm64ec-pc-windows-msvc/release/deps").exists());
        assert!(target.join("release/hayt").is_file());
        assert!(target.join("release/hayt-rt").is_file());
        assert!(target.join("x86_64-pc-windows-gnullvm/release/hayt-rt.exe").is_file());
        assert!(target.join("arm64ec-pc-windows-msvc/release/hayt-rt.exe").is_file());
        assert!(target.join("wine-arm64/bin/wine").is_file());
        assert!(target.join("mast/keep").is_file());
        assert!(target.join("metal-arm64/keep").is_file());
        assert!(target.join("wineprefix-arm64-play/keep").is_file());

        // Opt-in wine_runtime removal deletes wine-arm64 + arm64ec-sdk + remaining arm64ec dir
        // while keeping prefixes & Mast.
        let mut items2 = collect_cleanup_inventory(&repo, &cache).items;
        let (freed2, errors2) = apply_cleanup(&repo, &cache, &mut items2, false, false, true);
        assert!(errors2.is_empty(), "unexpected errors: {errors2:?}");
        assert_eq!(freed2, 50 + 25 + 15);
        assert!(!target.join("wine-arm64").exists());
        assert!(!target.join("arm64ec-pc-windows-msvc").exists());
        assert!(!cache.join("arm64ec-sdk").exists());
        assert!(target.join("wineprefix-arm64-play/keep").is_file());
        assert!(target.join("mast/keep").is_file());

        // When target/release/hayt is absent, target/debug/hayt must be preserved while
        // target/debug/deps is still cleaned.
        std::fs::remove_file(target.join("release/hayt")).unwrap();
        std::fs::create_dir_all(target.join("debug/deps")).unwrap();
        std::fs::write(target.join("debug/deps/libbar.rlib"), vec![11u8; 22]).unwrap();
        std::fs::write(target.join("debug/hayt"), b"debug-cli").unwrap();
        let inv_dbg = collect_cleanup_inventory(&repo, &cache);
        assert_eq!(inv_dbg.cargo_build_bytes, 22);
        let mut items_dbg = inv_dbg.items;
        let (freed_dbg, errs_dbg) = apply_cleanup(&repo, &cache, &mut items_dbg, false, true, false);
        assert!(errs_dbg.is_empty(), "unexpected errors: {errs_dbg:?}");
        assert_eq!(freed_dbg, 22);
        assert!(target.join("debug/hayt").is_file());
        assert!(!target.join("debug/deps").exists());

        // Adversarial symlinks pointing at Saves must never follow into or modify Saves.
        let saves_dir = dir.path().join("Saves");
        std::fs::create_dir_all(&saves_dir).unwrap();
        let sentinel = saves_dir.join("important.sav");
        std::fs::write(&sentinel, b"precious-save-bytes").unwrap();
        std::fs::create_dir_all(target.join("wine-arm64-build")).unwrap();
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&sentinel, target.join("wine-arm64-build/escape.sav"))
                .unwrap();
            std::os::unix::fs::symlink(&saves_dir, target.join("launcher-cache")).unwrap();
        }
        let mut items_sym = collect_cleanup_inventory(&repo, &cache).items;
        let (_, errs_sym) = apply_cleanup(&repo, &cache, &mut items_sym, true, false, false);
        assert!(errs_sym.is_empty(), "unexpected errors: {errs_sym:?}");
        assert_eq!(std::fs::read(&sentinel).unwrap(), b"precious-save-bytes");
        assert!(saves_dir.is_dir());
    }

    #[test]
    fn clean_allows_external_symlinked_cache_target_and_preserves_wine_runtime() {
        let dir = tempfile::tempdir().unwrap();
        let repo = dir.path().join("repo");
        let cache = dir.path().join("cache");
        let external_target = dir.path().join("other_checkout/target");
        std::fs::create_dir_all(repo.join("target")).unwrap();
        std::fs::create_dir_all(&cache).unwrap();
        std::fs::create_dir_all(external_target.join("wine-arm64-build")).unwrap();
        std::fs::write(external_target.join("wine-arm64-build/obj.o"), vec![1u8; 64]).unwrap();
        std::fs::create_dir_all(external_target.join("wine-arm64/bin")).unwrap();
        std::fs::write(external_target.join("wine-arm64/bin/wine"), vec![2u8; 32]).unwrap();
        std::fs::create_dir_all(external_target.join("wineprefix-arm64-play")).unwrap();
        std::fs::write(external_target.join("wineprefix-arm64-play/keep"), b"keep").unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(&external_target, cache.join("target")).unwrap();

        let mut inv = collect_cleanup_inventory(&repo, &cache);
        assert_eq!(inv.wine_build_bytes, 64);
        let (freed, errors) = apply_cleanup(&repo, &cache, &mut inv.items, true, true, false);
        assert!(errors.is_empty(), "unexpected errors: {errors:?}");
        assert_eq!(freed, 64);
        assert!(!external_target.join("wine-arm64-build").exists());
        assert!(external_target.join("wine-arm64/bin/wine").is_file());
        assert!(external_target.join("wineprefix-arm64-play/keep").is_file());
    }

    #[test]
    fn clean_skips_cache_target_symlink_to_non_target_directory() {
        let dir = tempfile::tempdir().unwrap();
        let repo = dir.path().join("repo");
        let cache = dir.path().join("cache");
        let not_target = dir.path().join("not_target");
        std::fs::create_dir_all(repo.join("target")).unwrap();
        std::fs::create_dir_all(&cache).unwrap();
        std::fs::create_dir_all(not_target.join("wine-arm64-build")).unwrap();
        std::fs::write(not_target.join("wine-arm64-build/obj.o"), vec![1u8; 64]).unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(&not_target, cache.join("target")).unwrap();

        let mut inv = collect_cleanup_inventory(&repo, &cache);
        assert_eq!(inv.wine_build_bytes, 0);
        assert_eq!(inv.cargo_build_bytes, 0);
        assert_eq!(inv.wine_runtime_bytes, 0);
        assert!(inv.items.is_empty(), "unexpected items: {:?}", inv.items);
        let (freed, errors) = apply_cleanup(&repo, &cache, &mut inv.items, true, true, true);
        assert!(errors.is_empty(), "unexpected errors: {errors:?}");
        assert_eq!(freed, 0);
        assert!(not_target.join("wine-arm64-build/obj.o").is_file());
    }

    #[test]
    fn doctor_formats_optional_wine_items_for_mast_only() {
        assert_eq!(
            format_doctor_arm64ec_runtime(false, true),
            "not built (not needed with Mast)"
        );
        assert_eq!(
            format_doctor_arm64ec_runtime(false, false),
            "not built (auto-built on `hayt run`)"
        );
        assert_eq!(format_doctor_arm64ec_runtime(true, true), "ok");
        assert_eq!(format_doctor_arm64ec_runtime(true, false), "ok");

        assert_eq!(
            format_doctor_metal_bridge(true, false, true, true, true),
            "so=ok dll=missing mast=ok mast_native=ok (dll not needed with Mast)"
        );
        assert_eq!(
            format_doctor_metal_bridge(true, true, true, true, true),
            "so=ok dll=ok mast=ok mast_native=ok"
        );
        assert_eq!(
            format_doctor_metal_bridge(true, false, true, true, false),
            "so=ok dll=missing mast=ok mast_native=ok"
        );
    }

    #[test]
    fn saves_sync_output_parses_dir_and_formats_session_lines() {
        let parsed = parse_saves_sync_output(
            b"/tmp/hayt-saves\n",
            b"\nsaves folder: brought in the saves of /tmp/prev-saves (left in place as they were)\n  \n",
        );
        assert_eq!(parsed.saves_dir, Some(PathBuf::from("/tmp/hayt-saves")));
        assert_eq!(
            parsed.notices,
            vec!["saves folder: brought in the saves of /tmp/prev-saves (left in place as they were)"]
        );

        assert_eq!(
            format_saves_session_lines(&parsed, Some(r"C:\hayt\saves")),
            vec![
                "saves folder: brought in the saves of /tmp/prev-saves (left in place as they were)",
                r"saves folder: /tmp/hayt-saves (mirrored to C:\hayt\saves)",
            ]
        );
        assert_eq!(
            format_saves_session_lines(&parsed, None),
            vec![
                "saves folder: brought in the saves of /tmp/prev-saves (left in place as they were)",
                "saves folder: /tmp/hayt-saves",
            ]
        );

        let empty = parse_saves_sync_output(b"", b"");
        assert_eq!(empty, SavesSyncOutcome::default());
        assert!(format_saves_session_lines(&empty, Some(r"C:\hayt\saves")).is_empty());
    }
}

fn json_escape(s: &str) -> String {
    s.replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
        .replace('\r', "\\r")
        .replace('\t', "\\t")
}

#[derive(Debug, Clone)]
struct CleanupItem {
    category: &'static str,
    label: String,
    path: PathBuf,
    bytes: u64,
    removed: bool,
}

#[derive(Debug, Default)]
struct CleanupInventory {
    wine_build_bytes: u64,
    cargo_build_bytes: u64,
    wine_runtime_bytes: u64,
    items: Vec<CleanupItem>,
}

fn path_size_nofollow(path: &Path) -> u64 {
    let Ok(meta) = std::fs::symlink_metadata(path) else {
        return 0;
    };
    if meta.file_type().is_symlink() {
        return 0;
    }
    if meta.is_file() {
        return meta.len();
    }
    if !meta.is_dir() {
        return 0;
    }
    let mut total = 0u64;
    if let Ok(entries) = std::fs::read_dir(path) {
        for entry in entries.flatten() {
            total = total.saturating_add(path_size_nofollow(&entry.path()));
        }
    }
    total
}

fn cleanup_allowed_roots(repo_root: &Path, cache_root: &Path) -> Vec<PathBuf> {
    let mut allowed = Vec::new();
    for r in [repo_root.join("target"), cache_root.to_path_buf()] {
        if let Ok(canon) = std::fs::canonicalize(&r)
            && !allowed.contains(&canon)
        {
            allowed.push(canon);
        }
    }
    let cache_target = cache_root.join("target");
    if let Ok(canon) = std::fs::canonicalize(&cache_target)
        && canon.is_dir()
        && canon.file_name().and_then(|n| n.to_str()) == Some("target")
        && !allowed.contains(&canon)
    {
        allowed.push(canon);
    }
    allowed
}

fn collect_cleanup_inventory(repo_root: &Path, cache_root: &Path) -> CleanupInventory {
    let mut inv = CleanupInventory::default();
    let mut seen = BTreeSet::<PathBuf>::new();
    let allowed = cleanup_allowed_roots(repo_root, cache_root);

    let mut push_item = |category: &'static str, label: String, path: PathBuf| -> u64 {
        let Ok(meta) = std::fs::symlink_metadata(&path) else {
            return 0;
        };
        if meta.file_type().is_symlink() {
            return 0;
        }
        if !is_safe_cleanup_target(&path, &allowed) {
            return 0;
        }
        let Ok(canon) = std::fs::canonicalize(&path) else {
            return 0;
        };
        if !seen.insert(canon.clone()) {
            return 0;
        }
        let bytes = path_size_nofollow(&path);
        match category {
            "wine_build" => inv.wine_build_bytes = inv.wine_build_bytes.saturating_add(bytes),
            "cargo_build" => inv.cargo_build_bytes = inv.cargo_build_bytes.saturating_add(bytes),
            "wine_runtime" => inv.wine_runtime_bytes = inv.wine_runtime_bytes.saturating_add(bytes),
            _ => {}
        }
        inv.items.push(CleanupItem {
            category,
            label,
            path,
            bytes,
            removed: false,
        });
        bytes
    };

    let target_roots = [repo_root.join("target"), cache_root.join("target")];
    for troot in &target_roots {
        for (name, label) in [
            ("wine-arm64-build", "Wine 12 build directory"),
            ("wine-arm64-src", "Wine 12 source checkout"),
            ("fex-darwin-src", "FEX-darwin source & build directory"),
            ("launcher", "Launcher build scratch"),
            ("launcher-cache", "Launcher compiler module cache"),
        ] {
            push_item("wine_build", label.to_owned(), troot.join(name));
        }
        if let Ok(entries) = std::fs::read_dir(troot) {
            for entry in entries.flatten() {
                let name = entry.file_name().to_string_lossy().into_owned();
                if name.starts_with("llvm-mingw-") && name.contains(".tar.xz") {
                    push_item("wine_build", format!("Downloaded toolchain archive ({name})"), entry.path());
                }
            }
        }
    }

    let repo_target = repo_root.join("target");
    let mut arm64ec_cargo_bytes = 0u64;
    for (rel_base, label_prefix) in [
        ("release", "Rust release"),
        ("x86_64-pc-windows-gnullvm/release", "Rust x86_64 release"),
        ("arm64ec-pc-windows-msvc/release", "Rust ARM64EC release"),
    ] {
        let base = repo_target.join(rel_base);
        for sub in ["deps", "build", "incremental", ".fingerprint", "examples"] {
            let added = push_item(
                "cargo_build",
                format!("{label_prefix} {sub}"),
                base.join(sub),
            );
            if rel_base == "arm64ec-pc-windows-msvc/release" {
                arm64ec_cargo_bytes = arm64ec_cargo_bytes.saturating_add(added);
            }
        }
    }
    if repo_target.join("release/hayt").is_file() {
        push_item(
            "cargo_build",
            "Rust debug build directory".to_owned(),
            repo_target.join("debug"),
        );
    } else {
        let debug_base = repo_target.join("debug");
        for sub in ["deps", "build", "incremental", ".fingerprint", "examples"] {
            push_item(
                "cargo_build",
                format!("Rust debug {sub}"),
                debug_base.join(sub),
            );
        }
    }

    for troot in &target_roots {
        for (name, label) in [
            ("wine-arm64", "Installed ARM64 Wine runtime"),
            ("llvm-mingw", "llvm-mingw cross-compiler toolchain"),
        ] {
            push_item("wine_runtime", label.to_owned(), troot.join(name));
        }
    }
    // Subtract already-counted `arm64ec-pc-windows-msvc/release/{deps,build,...}` bytes so
    // `cargo_build_bytes` and `wine_runtime_bytes` are strictly disjoint.
    let arm64ec_dir = repo_target.join("arm64ec-pc-windows-msvc");
    let arm64ec_full = push_item(
        "wine_runtime",
        "ARM64EC guest runtime target".to_owned(),
        arm64ec_dir.clone(),
    );
    push_item(
        "wine_runtime",
        "Cached ARM64EC SDK import libraries".to_owned(),
        cache_root.join("arm64ec-sdk"),
    );
    push_item(
        "wine_runtime",
        "Cached signed ARM64 Wine loader".to_owned(),
        cache_root.join("loader"),
    );
    if arm64ec_full > 0 && arm64ec_cargo_bytes > 0 {
        let overlap = arm64ec_full.min(arm64ec_cargo_bytes);
        if let Some(item) = inv.items.iter_mut().find(|i| i.path == arm64ec_dir) {
            item.bytes = item.bytes.saturating_sub(overlap);
        }
        inv.wine_runtime_bytes = inv.wine_runtime_bytes.saturating_sub(overlap);
    }

    inv
}

fn is_safe_cleanup_target(path: &Path, allowed_roots: &[PathBuf]) -> bool {
    let Some(base_name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    if base_name.starts_with("wineprefix-")
        || matches!(
            base_name,
            "mast" | "metal-arm64" | "metal-arm64-fsr4" | "Saves" | "saves"
        )
    {
        return false;
    }
    let Ok(parent) = path.parent().map(std::fs::canonicalize).transpose() else {
        return false;
    };
    let Some(canon_parent) = parent else {
        return false;
    };
    allowed_roots
        .iter()
        .any(|root| canon_parent.starts_with(root))
}

fn apply_cleanup(
    repo_root: &Path,
    cache_root: &Path,
    items: &mut [CleanupItem],
    clean_wine_build: bool,
    clean_cargo_build: bool,
    clean_wine_runtime: bool,
) -> (u64, Vec<String>) {
    let allowed = cleanup_allowed_roots(repo_root, cache_root);
    let mut freed = 0u64;
    let mut errors = Vec::new();
    for item in items.iter_mut() {
        let selected = match item.category {
            "wine_build" => clean_wine_build,
            "cargo_build" => clean_cargo_build,
            "wine_runtime" => clean_wine_runtime,
            _ => false,
        };
        if !selected {
            continue;
        }
        if !is_safe_cleanup_target(&item.path, &allowed) {
            errors.push(format!("refused unsafe path: {}", item.path.display()));
            continue;
        }
        let Ok(meta) = std::fs::symlink_metadata(&item.path) else {
            continue;
        };
        if meta.file_type().is_symlink() {
            continue;
        }
        let actual_bytes = path_size_nofollow(&item.path);
        let res = if meta.is_dir() {
            std::fs::remove_dir_all(&item.path)
        } else {
            std::fs::remove_file(&item.path)
        };
        match res {
            Ok(()) => {
                item.removed = true;
                item.bytes = actual_bytes;
                freed = freed.saturating_add(actual_bytes);
            }
            Err(e) => {
                errors.push(format!("{}: {e}", item.path.display()));
            }
        }
    }
    (freed, errors)
}

fn run_clean(
    repo_root: &Path,
    cache_root: &Path,
    apply: bool,
    as_json: bool,
    cargo: bool,
    wine_runtime: bool,
    all_build: bool,
) -> Result<ExitCode> {
    let mut inv = collect_cleanup_inventory(repo_root, cache_root);
    let mast_ready = find_mast_framework(repo_root)
        .is_some_and(|fw| mast_allows_external_bridges(repo_root, &fw))
        && repo_root
            .join("target/metal-arm64/mast-bridges/hayt-metal/libhayt_metal_mast.dylib")
            .is_file()
        && repo_root
            .join("target/metal-arm64/mast-bridges/hayt-native/libhayt_native_mast.dylib")
            .is_file();

    if apply && wine_runtime && !mast_ready {
        bail!(
            "refusing to remove ARM64 Wine runtime while Mast Framework is not ready; install Mast first so you keep a working runtime"
        );
    }

    let (clean_wine_build, clean_cargo_build, clean_wine_runtime) = if !apply {
        (false, false, false)
    } else if all_build || (!cargo && !wine_runtime) {
        (true, true, wine_runtime)
    } else {
        (true, cargo, wine_runtime)
    };

    let (freed_bytes, errors) = if apply {
        apply_cleanup(
            repo_root,
            cache_root,
            &mut inv.items,
            clean_wine_build,
            clean_cargo_build,
            clean_wine_runtime,
        )
    } else {
        (0, Vec::new())
    };

    let build_bytes = inv.wine_build_bytes.saturating_add(inv.cargo_build_bytes);

    if as_json {
        let mut items_json = String::from("[");
        for (i, item) in inv.items.iter().enumerate() {
            if i > 0 {
                items_json.push(',');
            }
            items_json.push_str(&format!(
                "{{\"category\":\"{}\",\"label\":\"{}\",\"path\":\"{}\",\"bytes\":{},\"removed\":{}}}",
                item.category,
                json_escape(&item.label),
                json_escape(&item.path.display().to_string()),
                item.bytes,
                item.removed,
            ));
        }
        items_json.push(']');
        let mut errs_json = String::from("[");
        for (i, e) in errors.iter().enumerate() {
            if i > 0 {
                errs_json.push(',');
            }
            errs_json.push_str(&format!("\"{}\"", json_escape(e)));
        }
        errs_json.push(']');
        println!(
            "{{\"applied\":{},\"mast_ready\":{},\"build_bytes\":{},\"wine_build_bytes\":{},\"cargo_build_bytes\":{},\"wine_runtime_bytes\":{},\"freed_bytes\":{},\"items\":{},\"errors\":{}}}",
            apply,
            mast_ready,
            build_bytes,
            inv.wine_build_bytes,
            inv.cargo_build_bytes,
            inv.wine_runtime_bytes,
            freed_bytes,
            items_json,
            errs_json,
        );
        return Ok(if errors.is_empty() {
            ExitCode::SUCCESS
        } else {
            ExitCode::from(1)
        });
    }

    let fmt_mb = |b: u64| {
        if b >= 1_073_741_824 {
            format!("{:.1} GB", b as f64 / 1_073_741_824.0)
        } else {
            format!("{:.0} MB", b as f64 / 1_048_576.0)
        }
    };
    println!(
        "Hayt Storage Cleanup ({})",
        if apply { "applied" } else { "dry-run" }
    );
    println!("  wine/fex build:  {}", fmt_mb(inv.wine_build_bytes));
    println!("  cargo build:     {}", fmt_mb(inv.cargo_build_bytes));
    println!("  total build:     {}", fmt_mb(build_bytes));
    println!("  optional wine:   {}", fmt_mb(inv.wine_runtime_bytes));
    if apply {
        println!("  freed:           {}", fmt_mb(freed_bytes));
    } else if build_bytes > 0 {
        println!("  run `hayt clean --apply` to remove one-time build files (preserves runtimes, saves, and caches)");
    }
    for e in &errors {
        eprintln!("hayt clean error: {e}");
    }
    Ok(if errors.is_empty() {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    })
}
