//! Unified run-configuration resolver, Apple Silicon hardware policy,
//! declarative user-intent profiles, coded safety fallbacks, shader-option
//! cache bitmask, and deterministic run manifests (`#604`).
//!
//! Single linear precedence contract:
//! 1. [`ValueSource::CompiledDefault`] — compiled baseline defaults.
//! 2. [`ValueSource::HardwarePolicy`] — deterministic rules derived from [`HostCaps`]
//!    (Apple GPU family 7–10, unified RAM tier, macOS major version, ARM64 runtime).
//! 3. [`ValueSource::Profile`] — declarative `profiles/<name>.toml` (`[intent]` only;
//!    explicit experimental overrides live under `[experimental_overrides]`).
//! 4. [`ValueSource::SettingsIni`] — F10 in-game `settings.ini`, when provided.
//! 5. [`ValueSource::ExplicitEnv`] — explicit caller `HAYT_*` env vars / CLI overrides.
//! 6. [`ValueSource::Fallback`] — coded safety & capability fallbacks (always logged).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};

/// Native ARM64 runtime / translator on macOS (Rosetta is retired in Hayt).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum WineRuntime {
    #[default]
    Arm64CrossArch,
    Arm64Fex,
    Arm64Mast,
}

impl WineRuntime {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Arm64CrossArch => "arm64-crossarch",
            Self::Arm64Fex => "arm64-fex",
            Self::Arm64Mast => "arm64-mast",
        }
    }

    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "crossarch" | "arm64-crossarch" | "arm64" => Ok(Self::Arm64CrossArch),
            "fex" | "arm64-fex" => Ok(Self::Arm64Fex),
            "mast" | "arm64-mast" => Ok(Self::Arm64Mast),
            other => bail!("unsupported runtime '{other}' (expected crossarch, fex, or mast)"),
        }
    }
}

impl fmt::Display for WineRuntime {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Four-category taxonomy separating user intent from hardware policy and engine baseline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum SettingCategory {
    UserIntent,
    HardwarePolicy,
    EngineBaseline,
    DiagnosticOrExperimental,
}

impl SettingCategory {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::UserIntent => "intent",
            Self::HardwarePolicy => "hw-policy",
            Self::EngineBaseline => "engine-baseline",
            Self::DiagnosticOrExperimental => "experimental",
        }
    }
}

/// Provenance tag recording which precedence layer produced a resolved value.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub enum ValueSource {
    CompiledDefault,
    HardwarePolicy(&'static str),
    Profile(String),
    SettingsIni,
    Workaround(String),
    ExplicitEnv,
    Fallback(&'static str),
}

impl ValueSource {
    pub fn label(&self) -> String {
        match self {
            Self::CompiledDefault => "default".to_owned(),
            Self::HardwarePolicy(rule) => format!("hw:{rule}"),
            Self::Profile(name) => format!("profile:{name}"),
            Self::SettingsIni => "settings.ini".to_owned(),
            Self::Workaround(ver) => {
                if ver.is_empty() {
                    "workaround".to_owned()
                } else {
                    format!("workaround:{ver}")
                }
            }
            Self::ExplicitEnv => "env".to_owned(),
            Self::Fallback(rule) => format!("fallback:{rule}"),
        }
    }

    pub fn is_non_default(&self) -> bool {
        !matches!(self, Self::CompiledDefault)
    }
}

/// Safe Mode escalation level for troubleshooting visual or stability regressions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SafeMode {
    #[default]
    Off,
    /// Fast safe mode: reverts active soaking runtime/bridge defaults WITHOUT changing
    /// any `affects_shader_cache == true` setting (zero shader recompilation).
    Fast,
    /// Full safe mode: also reverts shader-cache-affecting optimizations (Metal 3 fallback,
    /// converter bounds checks, conservative shader codegen). Requires user confirmation.
    Full,
}

impl SafeMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Fast => "fast",
            Self::Full => "full",
        }
    }
}

/// Severity of a configuration diagnostic.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DiagnosticSeverity {
    Warning,
    Conflict,
}

impl DiagnosticSeverity {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Warning => "warning",
            Self::Conflict => "conflict",
        }
    }
}

/// Actionable warning or conflict produced during resolution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Diagnostic {
    pub severity: DiagnosticSeverity,
    pub key: String,
    pub message: String,
}

/// Physical Mac form factor for thermal/power-aware policy decisions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum FormFactor {
    #[default]
    Unknown,
    Laptop,
    Desktop,
}

impl FormFactor {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Unknown => "unknown",
            Self::Laptop => "laptop",
            Self::Desktop => "desktop",
        }
    }

    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "unknown" | "" => Ok(Self::Unknown),
            "laptop" | "portable" | "macbook" => Ok(Self::Laptop),
            "desktop" | "studio" | "mini" | "imac" => Ok(Self::Desktop),
            other => bail!("unknown form factor '{other}' (expected laptop, desktop, or unknown)"),
        }
    }
}

impl fmt::Display for FormFactor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Apple Silicon chip tier for workload sizing (distinct from GPU family generation).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ChipTier {
    #[default]
    Unknown,
    Base,
    Pro,
    Max,
    Ultra,
}

impl ChipTier {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Unknown => "unknown",
            Self::Base => "base",
            Self::Pro => "pro",
            Self::Max => "max",
            Self::Ultra => "ultra",
        }
    }

    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "unknown" | "" => Ok(Self::Unknown),
            "base" | "standard" => Ok(Self::Base),
            "pro" => Ok(Self::Pro),
            "max" => Ok(Self::Max),
            "ultra" => Ok(Self::Ultra),
            other => bail!("unknown chip tier '{other}' (expected base, pro, max, ultra, or unknown)"),
        }
    }
}

impl fmt::Display for ChipTier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Hardware and OS capability descriptor detected from host or simulated via `--host`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostCaps {
    /// Apple GPU family number: 7 (M1), 8 (M2), 9 (M3/M4), 10 (M5), 11+ (future).
    pub gpu_family: u32,
    /// Unified memory in GiB.
    pub ram_gb: u32,
    /// macOS major version (e.g. 15, 26, 27).
    pub macos_major: u32,
    /// Selected ARM64 Wine translator.
    pub runtime: WineRuntime,
    /// Whether an external FSR 4 runtime is installed.
    pub fsr4_installed: bool,
    /// Whether AMD Redstone frame generation is installed.
    #[serde(default)]
    pub redstone_installed: bool,
    /// Physical form factor (laptop vs desktop), when detectable.
    #[serde(default)]
    pub form_factor: FormFactor,
    /// Whether this Mac uses passive (fanless) cooling (MacBook Air).
    #[serde(default)]
    pub fanless: bool,
    /// Apple Silicon chip tier (Base / Pro / Max / Ultra), when detectable.
    #[serde(default)]
    pub chip_tier: ChipTier,
    /// Actual Metal `recommendedMaxWorkingSetSize` in MiB, when probed by a host caller.
    #[serde(default)]
    pub working_set_mb: Option<u32>,
}

impl Default for HostCaps {
    fn default() -> Self {
        Self {
            gpu_family: 9,
            ram_gb: 36,
            macos_major: 27,
            runtime: WineRuntime::Arm64CrossArch,
            fsr4_installed: false,
            redstone_installed: false,
            form_factor: FormFactor::Unknown,
            fanless: false,
            chip_tier: ChipTier::Unknown,
            working_set_mb: None,
        }
    }
}

impl HostCaps {
    /// Whether this is a strong Mac: Apple GPU family 9 or later with 36 GB or more.
    pub fn strong_mac(&self) -> bool {
        self.gpu_family >= 9 && self.ram_gb >= 36
    }

    /// Detect host capabilities on macOS (probing `<selected_bridge>/gpu-family` first,
    /// then `target/metal-arm64/gpu-family`, `sysctl hw.memsize`, and `sw_vers`).
    pub fn detect(repo_root: &Path, selected_bridge_dir: Option<&Path>) -> Self {
        let gpu_family = detect_gpu_family(repo_root, selected_bridge_dir).unwrap_or(9);
        let ram_gb = detect_ram_gb().unwrap_or(24);
        let macos_major = detect_macos_major().unwrap_or(26);
        let runtime = match std::env::var("HAYT_ARM64_TRANSLATOR").as_deref() {
            Ok("fex" | "arm64-fex") => WineRuntime::Arm64Fex,
            Ok("mast" | "arm64-mast") => WineRuntime::Arm64Mast,
            Ok("crossarch" | "arm64-crossarch" | "arm64") => WineRuntime::Arm64CrossArch,
            _ => {
                if detect_mast_usable(repo_root) {
                    WineRuntime::Arm64Mast
                } else if let Some(wine_dir) = detect_arm64_wine_dir(repo_root)
                    && (!wine_has_crossarch(&wine_dir)
                        || !wine_loader_supports_crossarch(&wine_dir))
                {
                    WineRuntime::Arm64Fex
                } else {
                    WineRuntime::Arm64CrossArch
                }
            }
        };
        let fsr4_installed = detect_fsr4_installed_in(repo_root);
        let redstone_installed = detect_redstone_installed();
        let form_factor = detect_form_factor();
        let fanless = detect_fanless();
        let chip_tier = detect_chip_tier();
        Self {
            gpu_family,
            ram_gb,
            macos_major,
            runtime,
            fsr4_installed,
            redstone_installed,
            form_factor,
            fanless,
            chip_tier,
            working_set_mb: None,
        }
    }

    /// Parse `--host gpu=apple9,ram=36,macos=26,runtime=crossarch,fsr4=1`.
    pub fn parse_override(spec: &str, base: &Self) -> Result<Self> {
        let mut out = base.clone();
        for part in spec.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let Some((k, v)) = part.split_once('=') else {
                bail!("invalid --host token '{part}' (expected key=value)");
            };
            match k.trim().to_ascii_lowercase().as_str() {
                "gpu" | "family" | "gpu_family" => {
                    let s = v.trim().to_ascii_lowercase();
                    let raw = s.strip_prefix("apple").unwrap_or(&s);
                    let num: u32 = raw.parse().with_context(|| format!("invalid gpu '{v}'"))?;
                    out.gpu_family = if num >= 1000 { num - 1000 } else { num };
                }
                "ram" | "ram_gb" => {
                    let s = v.trim().to_ascii_lowercase();
                    let raw = s.trim_end_matches("gb").trim_end_matches('g');
                    out.ram_gb = raw.parse().with_context(|| format!("invalid ram '{v}'"))?;
                }
                "macos" | "macos_major" | "os" => {
                    let major = v.trim().split('.').next().unwrap_or(v);
                    out.macos_major = major
                        .parse()
                        .with_context(|| format!("invalid macos '{v}'"))?;
                }
                "runtime" | "rt" | "translator" => {
                    out.runtime = WineRuntime::parse(v)?;
                }
                "fsr4" => {
                    out.fsr4_installed = matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on");
                }
                "redstone" => {
                    out.redstone_installed = matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on");
                }
                "form" | "form_factor" => {
                    out.form_factor = FormFactor::parse(v)?;
                }
                "fanless" => {
                    out.fanless = matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on");
                }
                "tier" | "chip_tier" => {
                    out.chip_tier = ChipTier::parse(v)?;
                }
                "working_set" | "working_set_mb" => {
                    let s = v.trim().to_ascii_lowercase();
                    let raw = s.trim_end_matches("mib").trim_end_matches("mb");
                    let val: u32 = raw
                        .parse()
                        .with_context(|| format!("invalid working_set '{v}'"))?;
                    out.working_set_mb = if val > 0 { Some(val) } else { None };
                }
                other => bail!("unknown --host field '{other}'"),
            }
        }
        Ok(out)
    }

    pub fn summary(&self) -> String {
        format!(
            "apple{}/{}g/macos{}/{}",
            self.gpu_family,
            self.ram_gb,
            self.macos_major,
            self.runtime.as_str()
        )
    }

    pub fn to_spec(&self) -> String {
        let mut spec = format!(
            "gpu=apple{},ram={},macos={},runtime={},fsr4={}",
            self.gpu_family,
            self.ram_gb,
            self.macos_major,
            self.runtime.as_str(),
            if self.fsr4_installed { 1 } else { 0 },
        );
        if self.redstone_installed {
            spec.push_str(",redstone=1");
        }
        if self.form_factor != FormFactor::Unknown {
            spec.push_str(&format!(",form={}", self.form_factor.as_str()));
        }
        if self.fanless {
            spec.push_str(",fanless=1");
        }
        if self.chip_tier != ChipTier::Unknown {
            spec.push_str(&format!(",tier={}", self.chip_tier.as_str()));
        }
        if let Some(ws) = self.working_set_mb {
            spec.push_str(&format!(",working_set={ws}"));
        }
        spec
    }
}

fn detect_gpu_family(repo_root: &Path, selected_bridge_dir: Option<&Path>) -> Option<u32> {
    let mut candidates = Vec::new();
    if let Some(dir) = selected_bridge_dir {
        candidates.push(dir.join("gpu-family"));
    }
    candidates.push(repo_root.join("target/metal-arm64/gpu-family"));
    candidates.push(repo_root.join("target/metal-arm64-fsr4/gpu-family"));
    for probe in candidates {
        if probe.is_file()
            && let Ok(out) = std::process::Command::new(&probe).output()
            && out.status.success()
            && let Ok(s) = std::str::from_utf8(&out.stdout)
            && let Ok(raw) = s.trim().parse::<u32>()
            && raw >= 1007
        {
            return Some(raw - 1000);
        }
    }
    // Fallback: parse machdep.cpu.brand_string on macOS
    if let Ok(out) = std::process::Command::new("sysctl")
        .args(["-n", "machdep.cpu.brand_string"])
        .output()
        && out.status.success()
        && let Ok(brand) = std::str::from_utf8(&out.stdout)
    {
        if brand.contains("M6") {
            return Some(11);
        }
        if brand.contains("M5") {
            return Some(10);
        }
        if brand.contains("M4") || brand.contains("M3") {
            return Some(9);
        }
        if brand.contains("M2") {
            return Some(8);
        }
        if brand.contains("M1") {
            return Some(7);
        }
    }
    None
}

fn detect_ram_gb() -> Option<u32> {
    let out = std::process::Command::new("sysctl")
        .args(["-n", "hw.memsize"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let bytes: u64 = std::str::from_utf8(&out.stdout).ok()?.trim().parse().ok()?;
    Some((bytes / (1024 * 1024 * 1024)) as u32)
}

fn detect_macos_major() -> Option<u32> {
    let out = std::process::Command::new("sw_vers")
        .arg("-productVersion")
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let ver = std::str::from_utf8(&out.stdout).ok()?.trim();
    ver.split('.').next()?.parse().ok()
}

fn classify_model_name(name: &str) -> FormFactor {
    let lower = name.trim().to_ascii_lowercase();
    if lower.contains("macbook") {
        FormFactor::Laptop
    } else if lower.contains("mac studio")
        || lower.contains("macstudio")
        || lower.contains("mac mini")
        || lower.contains("macmini")
        || lower.contains("imac")
        || lower.contains("mac pro")
        || lower.contains("macpro")
    {
        FormFactor::Desktop
    } else {
        FormFactor::Unknown
    }
}

/// Whether `hw.model` is one of the opaque Apple Silicon identifiers (`Mac14,x`..`Mac17,x`)
/// that name neither a laptop nor a desktop.
fn is_opaque_mac_model(name: &str) -> bool {
    let trimmed = name.trim();
    trimmed
        .strip_prefix("Mac")
        .is_some_and(|rest| rest.starts_with(|c: char| c.is_ascii_digit()))
}

/// Classifies an opaque `MacNN,x` model from an `ioreg -r -c AppleSmartBattery -d 1` probe.
/// Laptops carry an `AppleSmartBattery` entry; Mac Studio, Mac mini, iMac, and Mac Pro do not.
/// A failed probe leaves the form factor unknown.
fn classify_battery_probe(probe_ok: bool, ioreg_out: &str) -> FormFactor {
    if !probe_ok {
        return FormFactor::Unknown;
    }
    if ioreg_out.contains("AppleSmartBattery") {
        FormFactor::Laptop
    } else {
        FormFactor::Desktop
    }
}

fn detect_form_factor() -> FormFactor {
    let model = std::process::Command::new("sysctl")
        .args(["-n", "hw.model"])
        .output()
        .ok()
        .filter(|out| out.status.success())
        .and_then(|out| String::from_utf8(out.stdout).ok());
    let Some(model) = model else {
        return FormFactor::Unknown;
    };
    let ff = classify_model_name(&model);
    if ff != FormFactor::Unknown || !is_opaque_mac_model(&model) {
        return ff;
    }
    // Modern Apple Silicon Macs report opaque `Mac14,x`..`Mac17,x` via hw.model. `ioreg` is
    // lightweight (unlike `system_profiler`, which adds hundreds of ms to each CLI call):
    // only MacBooks have an `AppleSmartBattery` entry, which separates them from desktops.
    match std::process::Command::new("ioreg").args(["-r", "-c", "AppleSmartBattery", "-d", "1"]).output() {
        Ok(out) => classify_battery_probe(out.status.success(), &String::from_utf8_lossy(&out.stdout)),
        Err(_) => FormFactor::Unknown,
    }
}

fn classify_fanless_name(name: &str) -> bool {
    let lower = name.trim().to_ascii_lowercase();
    lower.contains("macbook air") || lower.contains("macbookair")
}

fn classify_chip_tier(brand: &str) -> ChipTier {
    let lower = brand.trim().to_ascii_lowercase();
    let words: Vec<&str> = lower.split_whitespace().collect();
    let is_apple_m = words.iter().any(|w| {
        w.starts_with('m') && w.len() >= 2 && w[1..].chars().all(|c| c.is_ascii_digit())
    });
    if !is_apple_m {
        return ChipTier::Unknown;
    }
    if words.contains(&"ultra") {
        ChipTier::Ultra
    } else if words.contains(&"max") {
        ChipTier::Max
    } else if words.contains(&"pro") {
        ChipTier::Pro
    } else {
        ChipTier::Base
    }
}

fn detect_chip_tier() -> ChipTier {
    std::process::Command::new("sysctl")
        .args(["-n", "machdep.cpu.brand_string"])
        .output()
        .ok()
        .filter(|out| out.status.success())
        .and_then(|out| String::from_utf8(out.stdout).ok())
        .map(|brand| classify_chip_tier(&brand))
        .unwrap_or(ChipTier::Unknown)
}

fn detect_fanless() -> bool {
    let model = std::process::Command::new("sysctl")
        .args(["-n", "hw.model"])
        .output()
        .ok()
        .filter(|out| out.status.success())
        .and_then(|out| String::from_utf8(out.stdout).ok());
    let Some(model) = model else {
        return false;
    };
    if classify_fanless_name(&model) {
        return true;
    }
    if !is_opaque_mac_model(&model) {
        return false;
    }
    std::process::Command::new("ioreg")
        .args(["-r", "-n", "product", "-l"])
        .output()
        .ok()
        .filter(|out| out.status.success())
        .is_some_and(|out| classify_fanless_name(&String::from_utf8_lossy(&out.stdout)))
}

fn entitlements_allow_disable_library_validation(text: &str) -> bool {
    const KEY: &str = "com.apple.security.cs.disable-library-validation";
    let Some(pos) = text.find(KEY) else {
        return false;
    };
    let tail = &text[pos + KEY.len()..];
    for (idx, line) in tail.lines().take(4).enumerate() {
        if idx > 0 && (line.contains("<key>") || line.contains("[Key]")) {
            return false;
        }
        if line.contains("<false/>") || line.contains("[Bool] false") {
            return false;
        }
        if line.contains("<true/>") || line.contains("[Bool] true") {
            return true;
        }
    }
    false
}

/// Return true if any `mast-host*.app` helper inside `fw` (including Mast 1.0.2+
/// `mast-host-own-game.app` / `mast-host-own.app`) enables `disable-library-validation`.
pub fn mast_framework_allows_external_bridges(fw: &Path) -> bool {
    let helpers = [
        "Versions/Current/Helpers/mast-host-own-game.app",
        "Versions/Current/Helpers/mast-host-own.app",
        "Versions/Current/Helpers/mast-host-arm-game.app",
        "Versions/Current/Helpers/mast-host-arm.app",
        "Versions/Current/Helpers/mast-host-game.app",
        "Versions/Current/Helpers/mast-host.app",
        "Helpers/mast-host-own-game.app",
        "Helpers/mast-host-own.app",
        "Helpers/mast-host-arm-game.app",
        "Helpers/mast-host-arm.app",
        "Helpers/mast-host-game.app",
        "Helpers/mast-host.app",
    ];
    for app in helpers.into_iter().map(|r| fw.join(r)).filter(|p| p.is_dir()) {
        let Ok(out) = std::process::Command::new("codesign")
            .args(["-d", "--entitlements", "-"])
            .arg(&app)
            .output()
        else {
            continue;
        };
        let text = String::from_utf8_lossy(&out.stdout);
        if entitlements_allow_disable_library_validation(&text) {
            return true;
        }
    }
    false
}

fn detect_mast_usable(repo_root: &Path) -> bool {
    let has_helper = |fw: &Path| {
        fw.join("Versions/Current/Helpers/mast").is_file() || fw.join("Helpers/mast").is_file()
    };
    let local_fw = repo_root.join("target/mast/mast.framework");
    if has_helper(&local_fw) {
        return true;
    }
    let mut candidates = Vec::new();
    if let Ok(explicit) = std::env::var("HAYT_MAST_DIR")
        && !explicit.trim().is_empty()
    {
        let p = PathBuf::from(explicit.trim());
        candidates.push(p.join("Contents/Frameworks/mast.framework"));
        candidates.push(p.join("mast.framework"));
        candidates.push(p);
    }
    let home = std::env::var("HOME").unwrap_or_default();
    candidates.push(PathBuf::from("/Applications/Mast.app/Contents/Frameworks/mast.framework"));
    candidates.push(PathBuf::from(&home).join("Applications/Mast.app/Contents/Frameworks/mast.framework"));
    candidates.push(PathBuf::from("/Library/Frameworks/mast.framework"));
    if let Some(fw) = candidates.into_iter().find(|p| has_helper(p)) {
        return mast_framework_allows_external_bridges(&fw);
    }
    false
}

fn detect_arm64_wine_dir(repo_root: &Path) -> Option<PathBuf> {
    if let Ok(explicit) = std::env::var("HAYT_WINE_DIR")
        && !explicit.trim().is_empty()
    {
        let p = PathBuf::from(explicit.trim());
        if p.join("bin/wine").is_file() {
            return Some(p);
        }
    }
    let home = std::env::var("HOME").unwrap_or_default();
    let candidates = [
        repo_root.join("target/wine-arm64"),
        PathBuf::from(&home).join("Library/Caches/hayt-macos-arm64/target/wine-arm64"),
    ];
    candidates.into_iter().find(|p| p.join("bin/wine").is_file())
}

fn wine_has_crossarch(wine_dir: &Path) -> bool {
    wine_dir.join("lib/external/CrossArchitecture.framework").is_dir()
        && wine_dir.join("lib/wine/aarch64-unix/libcrossarchitecture.so").is_file()
        && wine_dir.join("lib/wine/aarch64-windows/libcrossarchitecture.dll").is_file()
}

/// Parses the major macOS SDK version from `otool -arch arm64 -l` output for a `wine.app` loader.
/// Returns `None` if no `LC_BUILD_VERSION` or `LC_VERSION_MIN_MACOSX` `sdk` entry is found.
pub fn parse_loader_sdk_major(otool_output: &str) -> Option<u32> {
    let mut in_ver = false;
    for line in otool_output.lines() {
        let mut parts = line.split_whitespace();
        let Some(first) = parts.next() else { continue };
        let second = parts.next();
        if first == "Load" && second == Some("command") {
            in_ver = false;
        } else if first == "cmd"
            && matches!(second, Some("LC_BUILD_VERSION" | "LC_VERSION_MIN_MACOSX"))
        {
            in_ver = true;
        } else if in_ver
            && first == "sdk"
            && let Some(ver) = second
        {
            let major_str = ver.split('.').next().unwrap_or(ver);
            return major_str.parse::<u32>().ok().filter(|&m| m > 0);
        }
    }
    None
}

/// Returns the major macOS SDK version that `<wine_dir>/lib/wine/aarch64-unix/wine.app` was linked
/// against, or `None` when unavailable (e.g. non-macOS hosts or non-Mach-O test stubs).
pub fn wine_loader_sdk_major(wine_dir: &Path) -> Option<u32> {
    #[cfg(not(target_os = "macos"))]
    {
        let _ = wine_dir;
        None
    }
    #[cfg(target_os = "macos")]
    {
        let bin = wine_dir.join("lib/wine/aarch64-unix/wine.app/Contents/MacOS/wine");
        if !bin.is_file() {
            return None;
        }
        let out = std::process::Command::new("otool")
            .args(["-arch", "arm64", "-l"])
            .arg(&bin)
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        let text = String::from_utf8_lossy(&out.stdout);
        parse_loader_sdk_major(&text)
    }
}

/// Whether the installed ARM64 `wine.app` loader supports Apple `CrossArchitecture.framework`.
/// Apple's `libcrossarchitecture.so` calls `os_set_custom_x18_abi_enabled` directly, which traps
/// under loaders linked against a macOS SDK older than 13.0. Unknown/non-Mach-O loaders return `true`.
pub fn wine_loader_supports_crossarch(wine_dir: &Path) -> bool {
    wine_loader_sdk_major(wine_dir).is_none_or(|major| major >= 13)
}

fn is_fsr4_v53_dir(dir: &Path) -> bool {
    dir.join("src/fsr41x/shaders/fsr41x_rg_heads_mpp.metal").is_file()
        && dir.join("build/fsr412_native_1080").is_dir()
        && dir.file_name().and_then(|s| s.to_str()) != Some("fsr4-native-macos-v4.7")
}

fn detect_fsr4_installed_in(repo_root: &Path) -> bool {
    if let Ok(root) = std::env::var("HAYT_FSR4_ROOT")
        && !root.trim().is_empty()
    {
        return is_fsr4_v53_dir(Path::new(root.trim()));
    }
    let noted = repo_root.join("target/metal-arm64-fsr4/fsr4-root");
    if let Ok(text) = std::fs::read_to_string(noted)
        && let Some(line) = text.lines().next()
        && !line.trim().is_empty()
        && is_fsr4_v53_dir(Path::new(line.trim()))
    {
        return true;
    }
    if let Ok(home) = std::env::var("HOME") {
        let v53 = Path::new(&home).join("Library/Application Support/Hayt/fsr4-native-macos-v5.3");
        if is_fsr4_v53_dir(&v53) {
            return true;
        }
    }
    false
}

fn detect_redstone_installed() -> bool {
    std::env::var("HOME").ok().is_some_and(|home| {
        Path::new(&home)
            .join("Library/Application Support/Hayt/redstone/plan.json")
            .is_file()
    })
}

/// Declarative TOML profile loaded from `profiles/<name>.toml`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProfileFile {
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub intent: UserIntentProfile,
    #[serde(default)]
    pub title_set: BTreeMap<String, String>,
    #[serde(default)]
    pub experimental_overrides: BTreeMap<String, String>,
}

/// Strictly bounded user-intent fields allowed inside `[intent]`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UserIntentProfile {
    pub console: Option<String>,
    pub output: Option<String>,
    pub virtual_4k_ui: Option<bool>,
    pub upscaler: Option<String>,
    pub upscaler_mode: Option<String>,
    pub frame_generation: Option<bool>,
    pub fg_ane: Option<String>,
    pub hdr: Option<bool>,
    pub lighting: Option<String>,
    pub crowd_density: Option<String>,
    pub traffic_density: Option<String>,
    pub draw_scale: Option<String>,
    pub frame_rate: Option<u32>,
    pub fps_cap: Option<u32>,
    pub keymap: Option<String>,
    pub retina: Option<bool>,
    pub pro_look: Option<bool>,
    pub full_reflections: Option<bool>,
    pub frame_budget: Option<String>,
    pub frame_budget_target_fps: Option<u32>,
    pub frame_budget_min_pct: Option<u32>,
    pub frame_budget_max_pct: Option<u32>,
}

/// Metadata entry for every managed configuration variable.
#[derive(Debug, Clone, Copy)]
pub struct SettingSpec {
    pub key: &'static str,
    pub category: SettingCategory,
    pub default_value: &'static str,
    pub affects_shader_cache: bool,
}

/// Complete registry of known Hayt configuration keys.
pub const REGISTRY: &[SettingSpec] = &[
    // 1. User Intent
    SettingSpec { key: "HAYT_CONSOLE", category: SettingCategory::UserIntent, default_value: "series-s", affects_shader_cache: true },
    SettingSpec { key: "HAYT_OUTPUT", category: SettingCategory::UserIntent, default_value: "1920x1080", affects_shader_cache: false },
    SettingSpec { key: "HAYT_VIRTUAL_4K_UI", category: SettingCategory::UserIntent, default_value: "0", affects_shader_cache: false },
    SettingSpec { key: "HAYT_UPSCALER", category: SettingCategory::UserIntent, default_value: "metalfx", affects_shader_cache: false },
    SettingSpec { key: "HAYT_UPSCALER_MODE", category: SettingCategory::UserIntent, default_value: "balanced", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METALFX_FG", category: SettingCategory::UserIntent, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_FG_MULTIPLIER", category: SettingCategory::UserIntent, default_value: "2", affects_shader_cache: false },
    SettingSpec { key: "HAYT_REDSTONE_NEURAL", category: SettingCategory::UserIntent, default_value: "0", affects_shader_cache: false },
    SettingSpec { key: "HAYT_FG_EXTRAPOLATE", category: SettingCategory::UserIntent, default_value: "0", affects_shader_cache: false },
    SettingSpec { key: "HAYT_HDR", category: SettingCategory::UserIntent, default_value: "0", affects_shader_cache: false },
    SettingSpec { key: "HAYT_RAYS", category: SettingCategory::UserIntent, default_value: "0", affects_shader_cache: true },
    SettingSpec { key: "HAYT_CROWD_DENSITY", category: SettingCategory::UserIntent, default_value: "0.5", affects_shader_cache: false },
    SettingSpec { key: "HAYT_TRAFFIC_DENSITY", category: SettingCategory::UserIntent, default_value: "0.5", affects_shader_cache: false },
    SettingSpec { key: "HAYT_DRAW_SCALE", category: SettingCategory::UserIntent, default_value: "0.7", affects_shader_cache: false },
    SettingSpec { key: "HAYT_FRAME_RATE", category: SettingCategory::UserIntent, default_value: "0", affects_shader_cache: false },
    SettingSpec { key: "HAYT_FPS_CAP", category: SettingCategory::UserIntent, default_value: "0", affects_shader_cache: false },
    SettingSpec { key: "HAYT_KEYMAP", category: SettingCategory::UserIntent, default_value: "pc", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_RETINA", category: SettingCategory::UserIntent, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_TITLE_SET", category: SettingCategory::UserIntent, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_APP", category: SettingCategory::UserIntent, default_value: "0", affects_shader_cache: false },
    SettingSpec { key: "HAYT_APP_NAME", category: SettingCategory::UserIntent, default_value: "Hayt", affects_shader_cache: false },
    SettingSpec { key: "HAYT_ULTRAWIDE", category: SettingCategory::UserIntent, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_ASPECT_16_9", category: SettingCategory::UserIntent, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_FIDELITYFX_METALFX", category: SettingCategory::UserIntent, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METALFX_FG_CLEAN", category: SettingCategory::UserIntent, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_FPS_OVERLAY", category: SettingCategory::UserIntent, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_HUD_SCALE", category: SettingCategory::UserIntent, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_DEPTH_OF_FIELD", category: SettingCategory::UserIntent, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_HEAT_HAZE", category: SettingCategory::UserIntent, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_VIGNETTE", category: SettingCategory::UserIntent, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_DARK_EDGES", category: SettingCategory::UserIntent, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_ALPHA_LIGHT", category: SettingCategory::UserIntent, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_AMBIENT", category: SettingCategory::UserIntent, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_KEYS", category: SettingCategory::UserIntent, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_SKIP_MOVIES", category: SettingCategory::UserIntent, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_PROMPTS", category: SettingCategory::UserIntent, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_SETTINGS_MENU", category: SettingCategory::UserIntent, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_HOST_PADS", category: SettingCategory::UserIntent, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_ONE_PAD", category: SettingCategory::UserIntent, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_PAD_RUMBLE", category: SettingCategory::UserIntent, default_value: "0", affects_shader_cache: false },
    SettingSpec { key: "HAYT_STICK_DEADZONE", category: SettingCategory::UserIntent, default_value: "0.15", affects_shader_cache: false },
    SettingSpec { key: "HAYT_STEER_RAMP", category: SettingCategory::UserIntent, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_MOUSE_DEADZONE", category: SettingCategory::UserIntent, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_MOUSE_PAD", category: SettingCategory::UserIntent, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_MOUSE_SENS", category: SettingCategory::UserIntent, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_DUALSENSE_ADAPTIVE", category: SettingCategory::UserIntent, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_DUALSENSE_AUDIO", category: SettingCategory::UserIntent, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_DUALSENSE_AUDIO_MODE", category: SettingCategory::UserIntent, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_DUALSENSE_BOOST", category: SettingCategory::UserIntent, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_DUALSENSE_BRAKE", category: SettingCategory::UserIntent, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_DUALSENSE_CONTROLLER_SPEAKER", category: SettingCategory::UserIntent, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_DUALSENSE_EARLY_BRAKE", category: SettingCategory::UserIntent, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_DUALSENSE_EFFECTS", category: SettingCategory::UserIntent, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_DUALSENSE_FEEDBACK", category: SettingCategory::UserIntent, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_DUALSENSE_GAIN", category: SettingCategory::UserIntent, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_DUALSENSE_GRIP", category: SettingCategory::UserIntent, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_DUALSENSE_LIGHT_MODE", category: SettingCategory::UserIntent, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_DUALSENSE_MAP", category: SettingCategory::UserIntent, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_DUALSENSE_NOTCH", category: SettingCategory::UserIntent, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_DUALSENSE_PULSES", category: SettingCategory::UserIntent, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_DUALSENSE_RESISTANCE", category: SettingCategory::UserIntent, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_DUALSENSE_SCANNER", category: SettingCategory::UserIntent, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_DUALSENSE_SPEAKER", category: SettingCategory::UserIntent, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_DUALSENSE_SPEAKER_LEVEL", category: SettingCategory::UserIntent, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_DUALSENSE_SPEED_LIMITER", category: SettingCategory::UserIntent, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_DUALSENSE_SPLIT", category: SettingCategory::UserIntent, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_DUALSENSE_SWIPES", category: SettingCategory::UserIntent, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_DUALSENSE_TOUCHPAD", category: SettingCategory::UserIntent, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_DUALSENSE_TRACE", category: SettingCategory::UserIntent, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_DUALSENSE_TRIGGER", category: SettingCategory::UserIntent, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_DUALSENSE_USB_DETAIL", category: SettingCategory::UserIntent, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_DUALSENSE_USB_VOLUME", category: SettingCategory::UserIntent, default_value: "", affects_shader_cache: false },

    // 2. Hardware Policy
    SettingSpec { key: "HAYT_METAL_MTL4_COMPILER", category: SettingCategory::HardwarePolicy, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_BOUNDS", category: SettingCategory::HardwarePolicy, default_value: "0", affects_shader_cache: true },
    SettingSpec { key: "HAYT_METAL_IR_YIELD", category: SettingCategory::HardwarePolicy, default_value: "0", affects_shader_cache: true },
    SettingSpec { key: "HAYT_NATIVE_ATOMICS", category: SettingCategory::HardwarePolicy, default_value: "1", affects_shader_cache: true },
    SettingSpec { key: "HAYT_HAIR_ORDER", category: SettingCategory::HardwarePolicy, default_value: "0", affects_shader_cache: true },
    SettingSpec { key: "HAYT_NATIVE_F16", category: SettingCategory::HardwarePolicy, default_value: "0", affects_shader_cache: true },
    SettingSpec { key: "HAYT_AGX_FAST_VALU", category: SettingCategory::HardwarePolicy, default_value: "0", affects_shader_cache: true },
    // (Unset, so off, except on Apple family 9: other families keep their shader caches.)
    SettingSpec { key: "HAYT_TYPED_ONE", category: SettingCategory::HardwarePolicy, default_value: "", affects_shader_cache: true },
    SettingSpec { key: "HAYT_SLOT_NULLS", category: SettingCategory::HardwarePolicy, default_value: "", affects_shader_cache: true },
    SettingSpec { key: "HAYT_CUBE_DIRECT", category: SettingCategory::HardwarePolicy, default_value: "", affects_shader_cache: true },
    SettingSpec { key: "HAYT_SHADER_BITS", category: SettingCategory::HardwarePolicy, default_value: "", affects_shader_cache: true },
    SettingSpec { key: "HAYT_OWN_LIGHTS", category: SettingCategory::HardwarePolicy, default_value: "", affects_shader_cache: true },
    SettingSpec { key: "HAYT_FSR4_KERNELS", category: SettingCategory::HardwarePolicy, default_value: "hayt", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METALFX_FG_SPACING", category: SettingCategory::HardwarePolicy, default_value: "auto", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_PRESENT_FILTER", category: SettingCategory::HardwarePolicy, default_value: "linear", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METALFX_FG_SETTLE", category: SettingCategory::HardwarePolicy, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METALFX_FG_FACTOR", category: SettingCategory::HardwarePolicy, default_value: "2", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METALFX_FG_FLOW_DIV", category: SettingCategory::HardwarePolicy, default_value: "2", affects_shader_cache: false },
    SettingSpec { key: "HAYT_MTL4_CLAMP_BARRIER", category: SettingCategory::HardwarePolicy, default_value: "0", affects_shader_cache: false },
    // Metal 3 queue for the Metal 4 queue's ray-structure commands (Apple 7-8 policy below; bridge-config.h reserved[2..4]).
    SettingSpec { key: "HAYT_MTL4_RT_M3", category: SettingCategory::HardwarePolicy, default_value: "0", affects_shader_cache: false },
    SettingSpec { key: "HAYT_MTL4_RT_M3_LEAN", category: SettingCategory::HardwarePolicy, default_value: "0", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_NATIVE_LOD_BIAS", category: SettingCategory::HardwarePolicy, default_value: "0", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_TARGET_EVICT_ANY", category: SettingCategory::HardwarePolicy, default_value: "0", affects_shader_cache: false },
    SettingSpec { key: "HAYT_WIRE_OVERLAY", category: SettingCategory::HardwarePolicy, default_value: "0", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_GOVERNOR", category: SettingCategory::HardwarePolicy, default_value: "0", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_BUF_HEAP_MB", category: SettingCategory::HardwarePolicy, default_value: "256", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_TEX_HEAP_MB", category: SettingCategory::HardwarePolicy, default_value: "32", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_KEPT_MIPS_MB", category: SettingCategory::HardwarePolicy, default_value: "0", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_KEPT_MIPS_MOST_MB", category: SettingCategory::HardwarePolicy, default_value: "0", affects_shader_cache: false },
    SettingSpec { key: "HAYT_RT_ROOM", category: SettingCategory::HardwarePolicy, default_value: "0", affects_shader_cache: false },
    SettingSpec { key: "HAYT_KEPT_MIPS_MB", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_DSTORAGE_MEMCACHE_MB", category: SettingCategory::HardwarePolicy, default_value: "512", affects_shader_cache: false },
    SettingSpec { key: "HAYT_DSTORAGE_MEMCACHE_ZLIB_MB", category: SettingCategory::HardwarePolicy, default_value: "256", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_RT_POSITIONS_MB", category: SettingCategory::HardwarePolicy, default_value: "512", affects_shader_cache: false },
    SettingSpec { key: "HAYT_SLEEP_DIRECT", category: SettingCategory::HardwarePolicy, default_value: "audio", affects_shader_cache: false },
    SettingSpec { key: "HAYT_AUDIO_CUSHION_MS", category: SettingCategory::HardwarePolicy, default_value: "20", affects_shader_cache: false },
    SettingSpec { key: "HAYT_ARM64_TRANSLATOR", category: SettingCategory::HardwarePolicy, default_value: "crossarch", affects_shader_cache: false },

    // 3. Engine Baseline (proven universal defaults graduated out of shell scripts)
    SettingSpec { key: "HAYT_GPU", category: SettingCategory::EngineBaseline, default_value: "metal", affects_shader_cache: true },
    SettingSpec { key: "HAYT_METAL4_CMD", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_MTL4_FX", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_MTL4_BLIT_COALESCE", category: SettingCategory::EngineBaseline, default_value: "2", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_TBDR_DONTCARE", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_MTL4_PASS_MERGE", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_MTL4_COMPUTE_LOOKAHEAD", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_NO_APP_NAP", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_BUFFER_CACHE", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_TEX_HEAP_CACHE", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_SERIAL_COMPUTE", category: SettingCategory::EngineBaseline, default_value: "pipeline", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_BARRIER_AFTER_PIPES", category: SettingCategory::EngineBaseline, default_value: "d511f57ab09c0a90,a1f6cdf8874960a9", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_BARRIER_FILTER", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_SCOPED_BARRIERS", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_DEPTH_TWIN_GROUPS", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_SWEEP_SPREAD", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_DIRECT_INDIRECT_COMPUTE", category: SettingCategory::HardwarePolicy, default_value: "0", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_SINGLE_CLAMP", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_RT", category: SettingCategory::EngineBaseline, default_value: "only", affects_shader_cache: true },
    SettingSpec { key: "HAYT_METAL_RT_TOP_REFIT", category: SettingCategory::EngineBaseline, default_value: "12", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_RT_TOP_NEW_PCT", category: SettingCategory::DiagnosticOrExperimental, default_value: "16", affects_shader_cache: false },
    SettingSpec { key: "HAYT_RAY_QUERIES", category: SettingCategory::EngineBaseline, default_value: "0", affects_shader_cache: true },
    SettingSpec { key: "HAYT_F16_LEAN", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: true },
    SettingSpec { key: "HAYT_F16_HOST", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: true },
    SettingSpec { key: "HAYT_FAST_MATH", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: true },
    SettingSpec { key: "HAYT_FAST_FLUSH", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: true },
    SettingSpec { key: "HAYT_FAST_MINMAX", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: true },
    SettingSpec { key: "HAYT_FAST_LEGACY_MUL", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: true },
    SettingSpec { key: "HAYT_DXIL_FAST_MATH", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: true },
    SettingSpec { key: "HAYT_SHADER_CLEAN", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: true },
    SettingSpec { key: "HAYT_SHADER_CLEAN_PASSES", category: SettingCategory::EngineBaseline, default_value: "31", affects_shader_cache: true },
    SettingSpec { key: "HAYT_WATER_FIX", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: true },
    SettingSpec { key: "HAYT_FOG_FIX", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: true },
    SettingSpec { key: "HAYT_METALFX_TEMPORAL_CLAMP", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METALFX_FG_HITCH_SKIP", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METALFX_FG_UI_SPLIT", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METALFX_FG_SCENE", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_FG_PACING", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_DSTORAGE_MEMCACHE", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_DSTORAGE_BATCH", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_HANDLE_FIX", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_XINPUT_ASYNC", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_PACKET_REUSE", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_SYNC_SCRATCH", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_DUALSENSE", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_RESIDENCY_PART", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_RESIDENCY_DETACH", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    // Memory, streaming, descriptor, sync, and watch engine baseline
    SettingSpec { key: "HAYT_PATCH_MASKED", category: SettingCategory::EngineBaseline, default_value: "all", affects_shader_cache: false },
    SettingSpec { key: "HAYT_FAULT_TRACKING", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_GUARD_LOOKUP", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_TIME_STEP_MAX", category: SettingCategory::EngineBaseline, default_value: "0.25", affects_shader_cache: false },
    SettingSpec { key: "HAYT_MAPDATA_BUDGET", category: SettingCategory::EngineBaseline, default_value: "40", affects_shader_cache: false },
    SettingSpec { key: "HAYT_COPY_ORDER", category: SettingCategory::EngineBaseline, default_value: "split", affects_shader_cache: false },
    SettingSpec { key: "HAYT_BATCH_CLAMPS", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_HEAP_LOCKS", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_HEAP_SYNC_THREADS", category: SettingCategory::EngineBaseline, default_value: "4", affects_shader_cache: false },
    SettingSpec { key: "HAYT_HEAP_SYNC_FAST", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_VIEW_INLINE", category: SettingCategory::EngineBaseline, default_value: "all", affects_shader_cache: false },
    SettingSpec { key: "HAYT_SLOT_STEPS", category: SettingCategory::EngineBaseline, default_value: "batch", affects_shader_cache: false },
    SettingSpec { key: "HAYT_PLACED_TWIN", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_PLACED_AT_ONCE", category: SettingCategory::EngineBaseline, default_value: "keep", affects_shader_cache: false },
    SettingSpec { key: "HAYT_ALIAS_BUFFERS", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_NULL_PAGE", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_QUAD_SWAP", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_VETTED_PAGES", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_CENSUS_FAST", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_CENSUS_BATCH", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_ASYNC_SUBMIT", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_ASYNC_PREWARM", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_ASYNC_HEAP_SYNC", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_ASYNC_SIGNALS", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_ASYNC_SETTLE_ALL", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_WATCH_RUNS", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_WATCH_STRIPES", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_WATCH_SUBPAGES", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_WATCH_RECHECK", category: SettingCategory::EngineBaseline, default_value: "360", affects_shader_cache: false },
    SettingSpec { key: "HAYT_MIPS_ON_CARD", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_PAGER_ARENA", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_ARENA_STEP_MB", category: SettingCategory::EngineBaseline, default_value: "2", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_RESIDENCY_KEEP", category: SettingCategory::EngineBaseline, default_value: "250", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_ALIAS_SHARE", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_ALIAS_LAZY", category: SettingCategory::DiagnosticOrExperimental, default_value: "0", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_WRAP_FAST", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_SLOT_PUT_OFF", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_VIEW_CACHE", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_PLACED_CACHE", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_AMORTIZE_VIEW_PRUNE", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_CLEAN_VERIFY", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_SHADOW_SLABS", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_SHADOW_REFRESH", category: SettingCategory::EngineBaseline, default_value: "shown", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_RESIDENCY_QUEUE", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_ASYNC_RESIDENCY", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_LAZY_RESIDENCY", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_LAZY_STEP_MB", category: SettingCategory::HardwarePolicy, default_value: "4", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_CONCURRENT_RUN", category: SettingCategory::EngineBaseline, default_value: "128", affects_shader_cache: false },
    SettingSpec { key: "HAYT_PACKET_WINDOW", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_BIND_REUSE", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_HEAP_ASSIST", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_MESH_N00", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_ICB_DRAWS", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_INT_CLEARS", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_DEPTH_PLANE_COPY", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_WRAP_RETRY", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_COMPILE_RETRY", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_RT_COMPRESS", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_TRACK_LEVELS", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_MIP_COPY_WHOLE", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_TARGET_EVICT", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_LIVE_BUDGET", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_HELD_POLL", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_NO_HANG_WATCHDOG", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_REWRITE_TRAPS", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_NATIVE_CLEAR_LOOPS", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_NATIVE_SSE4A", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_EXPOSURE_REALTIME", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_DRAIN_BEFORE", category: SettingCategory::EngineBaseline, default_value: "4fb41636:cut", affects_shader_cache: false },
    SettingSpec { key: "HAYT_DSTORAGE_ORDER", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_DSTORAGE_UNSTAGED", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_DSTORAGE_ZLIB", category: SettingCategory::EngineBaseline, default_value: "libdeflate", affects_shader_cache: false },
    SettingSpec { key: "HAYT_DSTORAGE_MEMCACHE_ZLIB", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_AUDIO_STEADY", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_AUDIO_PRIORITY", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_PROCESS_PRIORITY", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_INPUT_LATCH", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_INPUT_REFOCUS", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_INPUT_WATCH", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_PAD_REARM", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METALFX_AUTO_EXPOSURE", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METALFX_FG_PRESERVE", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METALFX_FG_GUARD", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METALFX_FG_EDGE", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METALFX_FG_PROJECT", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METALFX_FG_FAST_GATE", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_FWD_PROGRESS", category: SettingCategory::EngineBaseline, default_value: "2", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_CONTENTION_RELIEF", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_SHARED_PSO", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_MTL4_FLEX_PSO", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_ASYNC_REAP", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_UNMAP_BATCH", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_RELEASE_BATCH", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_REAP_MAX_PER_FRAME", category: SettingCategory::EngineBaseline, default_value: "64", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_EVICT_IDLE_WRAPS", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_EVICT_MAX_PER_PASS", category: SettingCategory::EngineBaseline, default_value: "128", affects_shader_cache: false },
    SettingSpec { key: "HAYT_RES_REMOVE_LAZY", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_SUBMIT_QOS", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_RECORD_QOS", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_PIN_TABLES", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_PUMP_WRAP_CACHE", category: SettingCategory::EngineBaseline, default_value: "0", affects_shader_cache: false },
    SettingSpec { key: "HAYT_THREAD_PRIORITY_CAP", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_THREAD_PRIORITY_FLOOR", category: SettingCategory::EngineBaseline, default_value: "-1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_XMEM_WS_TITLE_ONLY", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_DEPTH_TWIN_POOL", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_TEX_MIP_HYGIENE", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_AS_HEAP", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_RT_COALESCE_CALLS", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_RT_REHYDRATE_BUDGET", category: SettingCategory::DiagnosticOrExperimental, default_value: "32", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_RT_SKIP_STATIC_TLAS", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_RT_FREE", category: SettingCategory::EngineBaseline, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_RT_REFIT", category: SettingCategory::EngineBaseline, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_RT_COPY", category: SettingCategory::EngineBaseline, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_RT_COMPACT", category: SettingCategory::EngineBaseline, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_RT_ORDERED", category: SettingCategory::EngineBaseline, default_value: "", affects_shader_cache: false },
    // Shader translation engine baseline (all affect shader cache key)
    SettingSpec { key: "HAYT_SHADER_OPT", category: SettingCategory::EngineBaseline, default_value: "64", affects_shader_cache: true },
    SettingSpec { key: "HAYT_HALVES_LOCAL", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: true },
    SettingSpec { key: "HAYT_HALVES_SHARED_LDS", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: true },
    SettingSpec { key: "HAYT_HALVES_EXCHANGE", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: true },
    SettingSpec { key: "HAYT_HALVES_WALK", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: true },
    SettingSpec { key: "HAYT_HALVES_WHOLE_WAVE", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: true },
    SettingSpec { key: "HAYT_HALVES_LDS_ROUNDS", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: true },
    SettingSpec { key: "HAYT_HALVES_EXEC_BALLOT", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: true },
    SettingSpec { key: "HAYT_HALVES_FAST_FIRST", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: true },
    SettingSpec { key: "HAYT_HALVES_GROUP_SKIP", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: true },
    SettingSpec { key: "HAYT_HALVES_ORDER", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: true },
    SettingSpec { key: "HAYT_DESCRIPTOR_AS_DATA", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: true },
    SettingSpec { key: "HAYT_CONSERVATIVE_HIZ", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: true },
    SettingSpec { key: "HAYT_METAL_BC_CASTS", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: true },
    SettingSpec { key: "HAYT_METAL_F16_RNE", category: SettingCategory::EngineBaseline, default_value: "0", affects_shader_cache: true },
    SettingSpec { key: "HAYT_METAL_REFLECTION_OPT", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: true },
    SettingSpec { key: "HAYT_SHADOW_26", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: true },

    // 4. Diagnostic / Experimental / Paths
    SettingSpec { key: "HAYT_PROFILE", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_HOST_CAPS", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_ALLOW_UNKNOWN", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_MTL4_FG_ASYNC_Q", category: SettingCategory::DiagnosticOrExperimental, default_value: "0", affects_shader_cache: false },
    SettingSpec { key: "HAYT_MTL4_PRESENT_WHEN_DONE", category: SettingCategory::DiagnosticOrExperimental, default_value: "0", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METALFX_CALM", category: SettingCategory::EngineBaseline, default_value: "0.8", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METALFX_CALM_EDGES", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METALFX_RIM", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METALFX_SOFT_LIGHT", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METALFX_UNCOVERED", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METALFX_DROPS", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METALFX_EXPOSURE", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_GLASS_SMOOTH", category: SettingCategory::DiagnosticOrExperimental, default_value: "0", affects_shader_cache: false },
    SettingSpec { key: "HAYT_WIRE_OVERLAY_ONCE", category: SettingCategory::DiagnosticOrExperimental, default_value: "0", affects_shader_cache: false },
    SettingSpec { key: "HAYT_WIRE_OVERLAY_SPREAD", category: SettingCategory::DiagnosticOrExperimental, default_value: "0", affects_shader_cache: false },
    SettingSpec { key: "HAYT_WIRE_OVERLAY_SMOOTH", category: SettingCategory::HardwarePolicy, default_value: "0", affects_shader_cache: false },
    SettingSpec { key: "HAYT_WIRE_OVERLAY_KNEE", category: SettingCategory::HardwarePolicy, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_WIRE_OVERLAY_EDGE", category: SettingCategory::HardwarePolicy, default_value: "0", affects_shader_cache: false },
    SettingSpec { key: "HAYT_HDR_SHADOWS", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_HDR_SLIDERS", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_NO_DEPTH_WRITE", category: SettingCategory::DiagnosticOrExperimental, default_value: "0", affects_shader_cache: false },
    SettingSpec { key: "HAYT_CONSERVATIVE_GRID", category: SettingCategory::DiagnosticOrExperimental, default_value: "0", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_RAY_START", category: SettingCategory::HardwarePolicy, default_value: "0", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_GRID_LAYERS", category: SettingCategory::EngineBaseline, default_value: "16", affects_shader_cache: false },
    SettingSpec { key: "HAYT_CONSERVATIVE_GRID_LAYERS", category: SettingCategory::DiagnosticOrExperimental, default_value: "8", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_NULL_GUARD", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_NOFENCE", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: true },
    SettingSpec { key: "HAYT_HAIR_BLUR", category: SettingCategory::EngineBaseline, default_value: "0.35", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_LOOKUP_ARCHIVES", category: SettingCategory::DiagnosticOrExperimental, default_value: "0", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_STATS", category: SettingCategory::DiagnosticOrExperimental, default_value: "0", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_FRAME_LEVELS", category: SettingCategory::DiagnosticOrExperimental, default_value: "0", affects_shader_cache: false },
    SettingSpec { key: "HAYT_TITLE_DUMP", category: SettingCategory::DiagnosticOrExperimental, default_value: "0", affects_shader_cache: false },
    SettingSpec { key: "HAYT_FSR4", category: SettingCategory::DiagnosticOrExperimental, default_value: "0", affects_shader_cache: false },
    SettingSpec { key: "HAYT_FSR4_MODE", category: SettingCategory::DiagnosticOrExperimental, default_value: "lite", affects_shader_cache: false },
    SettingSpec { key: "HAYT_FSR4_ROOT", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_RAY_EMPTY_PROGRAMS", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_VISUAL_SHOT_DIR", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_VISUAL_SHOT_TRIGGER", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_SCENE_CAPTURE", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_SCENE_CAPTURE_DIR", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_SCENE_CAPTURE_AT", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_VISUAL_SHOT_FG", category: SettingCategory::DiagnosticOrExperimental, default_value: "0", affects_shader_cache: false },
    SettingSpec { key: "HAYT_BENCH_DIR", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_BENCHMARK_SUBMIT_URL", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_PYTHON", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_MODS", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_MODS_DIR", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_SHADERS_DIR", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_DATA_DIR", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_GAME_DIR", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_CACHE_DIR", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_TITLE_PROFILE", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_DLL", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_WINE_DIR", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_SHADER_CAPTURE", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_MAST_DIR", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_MAST", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_ARM64EC_SDK", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_CPU_PROFILE", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_CPU_PROFILE_MS", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_CPU_PROFILE_THREADS", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_LOG", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METALFX_FG_ON_STEP", category: SettingCategory::DiagnosticOrExperimental, default_value: "0", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METALFX_FG_SETTLE_UNSPLIT", category: SettingCategory::DiagnosticOrExperimental, default_value: "0", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METALFX_FG_LINK_SCALER", category: SettingCategory::DiagnosticOrExperimental, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METALFX_FG_PASS_CAPTURE", category: SettingCategory::DiagnosticOrExperimental, default_value: "0", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_CANONICAL_SPANS", category: SettingCategory::DiagnosticOrExperimental, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_WATCH_QUIET", category: SettingCategory::DiagnosticOrExperimental, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_DISPLAY_SYNC", category: SettingCategory::DiagnosticOrExperimental, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_MEMLOG", category: SettingCategory::DiagnosticOrExperimental, default_value: "0", affects_shader_cache: false },
    SettingSpec { key: "HAYT_AMBIENT_FLOOR", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_AMBIENT_SETTLE", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_AMBIENT_REFLECT_FLOOR", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_AMBIENT_SKY", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_AMBIENT_RECIP", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_AMBIENT_SHADE", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_AMBIENT_LARGE_GROUPS", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_AMBIENT_DEPTH_CACHE", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_AMBIENT_UNROLL", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_AMBIENT_FAR", category: SettingCategory::DiagnosticOrExperimental, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_AMBIENT_NOISE_MOVES", category: SettingCategory::DiagnosticOrExperimental, default_value: "0", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_AMBIENT_SMOOTH", category: SettingCategory::DiagnosticOrExperimental, default_value: "0", affects_shader_cache: false },
    SettingSpec { key: "HAYT_SAVES_FOLDER", category: SettingCategory::DiagnosticOrExperimental, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_SUPPORT_DIR", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_BUDGET_GB", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_HITCH_MS", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_NO_CACHE", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_MESH_PULL", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: true },
    SettingSpec { key: "HAYT_METAL_MESH_PULL_MORE", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: true },
    SettingSpec { key: "HAYT_METAL_PULL_LEAN", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: true },
    SettingSpec { key: "HAYT_METAL_PULL_ONCE", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: true },
    SettingSpec { key: "HAYT_METAL_MESH_PULL_AHEAD", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_PULL_ONE_ENC", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_MESH_PULL_AB", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_MESH_PULL_MB", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_TEX_MIP_DROP", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_INIT_PROBE_RAYS", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_PREWARM", category: SettingCategory::UserIntent, default_value: "auto", affects_shader_cache: false },
    SettingSpec { key: "HAYT_PREWARM_WINDOW", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_PREWARM_FORCE", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_PREWARM_JOBS", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_PREBUILD_COMPUTE_ONLY", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_LLVM_MINGW", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_CONFIG", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_REPO_ROOT", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_WINE_ARM64", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_WINE_RUNTIME", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_BVH_BRANCH", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_COMPUTE_PACK", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_APU_ASYNC", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_AUDIO_DIAG", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_DSP_ASYNC", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_DSTORAGE_MEMCACHE_CHECK", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_HDR_PAPER_WHITE", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_COLORSPACE", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_GOVERNOR_GB", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_SPATIAL_QUEUE", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_DIAGNOSTICS", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_RAYS_PLUS", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_RAY_SKIP", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_WAIT_FOR_CULL", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_DRAIN_GPU", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_REVOKE_GUARD", category: SettingCategory::DiagnosticOrExperimental, default_value: "0", affects_shader_cache: false },
    SettingSpec { key: "HAYT_NO_SPEED_DROP", category: SettingCategory::DiagnosticOrExperimental, default_value: "0", affects_shader_cache: false },
    SettingSpec { key: "HAYT_SPIN_FIXES", category: SettingCategory::DiagnosticOrExperimental, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_LAMP_SHADOWS", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_FRAME_LEAD", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_SHADER_REPLACE", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_SHADER_REPLACE_DIR", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_AIR_DIRECT", category: SettingCategory::DiagnosticOrExperimental, default_value: "1", affects_shader_cache: true },
    SettingSpec { key: "HAYT_METAL_RECT_VERTEX", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: true },
    SettingSpec { key: "HAYT_AIR_WHY", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_AIR_BOUNDS_FOR", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: true },
    SettingSpec { key: "HAYT_MAKEUP_FIX", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: true },
    SettingSpec { key: "HAYT_CUBE_ARRAYS", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: true },
    SettingSpec { key: "HAYT_RAY_OWN_LANES", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: true },
    SettingSpec { key: "HAYT_WATER_XOR", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_FSR4_PREPARE", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_NO_READ_AHEAD", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_FAST_LOAD", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_CULL_AREA_FIX", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_MIXER_MATH", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_MIXER_DIRECT", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_BONE_MATRICES", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_HIDDEN_CHECK", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_PATH_TABLE", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_CAMERA_TURN", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_SMALL_ATOMICS", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_WAIT_EVENTS", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_TEXTURE_RECORDS", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_STALE_JOBS", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_EMPTY_READS", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    // Experiment, not run in the game: sends the title's finished lists in smaller groups (`hayt_game::early_submit`).
    SettingSpec { key: "HAYT_EARLY_SUBMIT", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_INSTANCE_LIST_GUARD", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_TITLE_GUARDS", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_FIRST_LEVEL", category: SettingCategory::DiagnosticOrExperimental, default_value: "0", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METALFX_FG_SHADOWS", category: SettingCategory::DiagnosticOrExperimental, default_value: "0", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METALFX_DIRECT_OUT", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_TILE_KINDS", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_TILE_SURVEY", category: SettingCategory::DiagnosticOrExperimental, default_value: "0", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_OCCLUSION", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_SUPEROPT", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: true },
    SettingSpec { key: "HAYT_LDS_WAITS", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: true },
    SettingSpec { key: "HAYT_COUNTED_LOOPS", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: true },
    SettingSpec { key: "HAYT_NO_LOOP_DISCARD", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: true },
    SettingSpec { key: "HAYT_MEET_TOGETHER", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: true },
    SettingSpec { key: "HAYT_FIRST_LANE", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: true },
    SettingSpec { key: "HAYT_TYPED_FUSE", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: true },
    SettingSpec { key: "HAYT_JOIN_READS", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: true },
    SettingSpec { key: "HAYT_CHARACTER_GRAPH", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_PRO_LOOK", category: SettingCategory::UserIntent, default_value: "0", affects_shader_cache: true },
    SettingSpec { key: "HAYT_FULL_REFLECTIONS", category: SettingCategory::UserIntent, default_value: "0", affects_shader_cache: true },
    SettingSpec { key: "HAYT_SERIES_S_POOLS", category: SettingCategory::HardwarePolicy, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_PRO_LOOK_FOG", category: SettingCategory::HardwarePolicy, default_value: "0", affects_shader_cache: false },
    SettingSpec { key: "HAYT_IDLE_TEXTURE_MEMORY", category: SettingCategory::HardwarePolicy, default_value: "60", affects_shader_cache: false },
    SettingSpec { key: "HAYT_LOAD_AHEAD", category: SettingCategory::HardwarePolicy, default_value: "4", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_STAGING_FIT", category: SettingCategory::HardwarePolicy, default_value: "0", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_HEAP_COMPACT", category: SettingCategory::HardwarePolicy, default_value: "0", affects_shader_cache: false },
    SettingSpec { key: "HAYT_DIRECT_TEXTURES", category: SettingCategory::HardwarePolicy, default_value: "0", affects_shader_cache: false },
    SettingSpec { key: "HAYT_STREAM_BUDGET", category: SettingCategory::HardwarePolicy, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_UPLOAD_ASSIST", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_ARENA_KEEP_MB", category: SettingCategory::HardwarePolicy, default_value: "128", affects_shader_cache: false },
    SettingSpec { key: "HAYT_LEAN_SHADERS", category: SettingCategory::DiagnosticOrExperimental, default_value: "0", affects_shader_cache: false },
    SettingSpec { key: "HAYT_SPILL_SHADERS", category: SettingCategory::DiagnosticOrExperimental, default_value: "0", affects_shader_cache: false },
    SettingSpec { key: "HAYT_SKIP_LAUNCHER_BUILD", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_DISPLAY_MODE", category: SettingCategory::UserIntent, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_DISPLAY_MODE_EXPLICIT", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_PREFERRED_DISPLAY", category: SettingCategory::UserIntent, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_PREFERRED_DISPLAY_EXPLICIT", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_PREFERRED_DISPLAY_NAME", category: SettingCategory::UserIntent, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_DISPLAY_FOLLOW", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_DISPLAY_KEEP_OTHER_BARS", category: SettingCategory::EngineBaseline, default_value: "1", affects_shader_cache: false },
    SettingSpec { key: "HAYT_WINDOW_RESIZABLE", category: SettingCategory::DiagnosticOrExperimental, default_value: "1", affects_shader_cache: false },
    // Active switches read in hayt-gpu::mac_switches (defaults stay in mac_switches.rs).
    SettingSpec { key: "HAYT_ALIAS_PHYSICAL", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_ATOMIC_LOCK_WRITERS", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: true },
    SettingSpec { key: "HAYT_BVH_BUILDER", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: true },
    SettingSpec { key: "HAYT_BVH_MISS", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: true },
    SettingSpec { key: "HAYT_CODE_TABLE_LOADS", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: true },
    SettingSpec { key: "HAYT_COPY_BACK_SPANS", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_CROSS_PAGE_READS", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: true },
    SettingSpec { key: "HAYT_DISPATCH_BATCH", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_DISPATCH_CLAMPS", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_EARLY_DEPTH", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: true },
    SettingSpec { key: "HAYT_FLUSH_OVERLAPPING", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_HALVES_ACROSS", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: true },
    SettingSpec { key: "HAYT_HALVES_LDS_ORDER", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: true },
    SettingSpec { key: "HAYT_HALVES_UNIFORM_STRICT", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: true },
    SettingSpec { key: "HAYT_HALVES_WHOLE_WAVE_LDS", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: true },
    SettingSpec { key: "HAYT_METAL_RT_CHECK", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_RT_DECODE", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_RT_FAST_TRACE", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_RT_SIZES", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_RT_VIEW", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_TYPED", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: true },
    SettingSpec { key: "HAYT_METAL_TYPED_FOLD", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: true },
    SettingSpec { key: "HAYT_QUICK_SYNC", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_RAIN_LAYER", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: true },
    SettingSpec { key: "HAYT_SNAPSHOT_SPANS", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_STRUCTURE_VIEWS", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_SYNC_EPOCH", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_UAV_SIZE_LEVEL0", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: true },
    SettingSpec { key: "HAYT_UNIFORM_FIRST", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: true },
    SettingSpec { key: "HAYT_WIDENED_IN_PLACE", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_WITHHELD_COPIES", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    // Active variables read across top GPU/bridge/game/app files (defaults stay at call sites).
    SettingSpec { key: "HAYT_CRASH_SAVE", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_DISCORD_CLIENT_ID", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_DISCORD_RPC", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_FRAME_BUDGET", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_FRAME_BUDGET_TARGET_FPS", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_FRAME_BUDGET_MIN_PCT", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_FRAME_BUDGET_MAX_PCT", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_GRAPHICS_BUDGET_MS", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_COMPUTE_BUDGET_MS", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_RENDER_SCALE", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_RENDER_SIZE", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_VIEWED_SCAN", category: SettingCategory::DiagnosticOrExperimental, default_value: "0", affects_shader_cache: false },
    SettingSpec { key: "HAYT_WATCH_TAKE_MANY", category: SettingCategory::DiagnosticOrExperimental, default_value: "0", affects_shader_cache: false },
    SettingSpec { key: "HAYT_WATCH_BATCHES", category: SettingCategory::DiagnosticOrExperimental, default_value: "0", affects_shader_cache: false },
    SettingSpec { key: "HAYT_MTL4_INDIRECT_COMPACT", category: SettingCategory::DiagnosticOrExperimental, default_value: "0", affects_shader_cache: false },
    SettingSpec { key: "HAYT_FRAME_DIR", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_LIGHTING_3WAY_SYNC", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_LIGHTING_BOOST", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_LIGHTING_PROF", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_LIGHTING_SPLIT", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_LIGHTING_SPLIT_3WAY", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_LIGHTING_SPLIT_4WAY", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_LINK_MESH_OUTPUTS", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: true },
    SettingSpec { key: "HAYT_LINK_MESH_OVER", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: true },
    SettingSpec { key: "HAYT_LOW_GUARDS", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_LPT_DYNAMIC_POP", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_LPT_HOIST_DEP", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_P11_SPLIT", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_MERGE_MESH_ROWS", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: true },
    SettingSpec { key: "HAYT_MESH_OVER_LIMIT", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METALFX_FG_FALLBACK", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METALFX_FG_MV_SCALE", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METALFX_FG_SAFE_MATH", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METALFX_FG_SKY_DILATE", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METALFX_FG_TILED", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METALFX_JITTER_SIGN", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METALFX_MV_SIGN", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METALFX_PREWARM", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METALFX_SHARPNESS", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_AMBIENT_CACHED_GROUPS", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_AMBIENT_OCCLUSION_UNROLL", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_AMBIENT_UNROLL_AO", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_CACHE", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_CAPTURE", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_COMMIT_LOG", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_COMPLETION_EARLY", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_COMPLETION_SPIN", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_CONCURRENT_PIPES", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_DRAWABLE", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_ERROR_ENCODERS", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_FRAME_SHOTS", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_FRAME_SHOTS_AT", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_GPU_TIMES", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_GPU_TIMES_ROWS", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_LIGHTING_OPT", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: true },
    SettingSpec { key: "HAYT_METAL_RT_ASK_PERCENT", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_RT_CLAMP_PLAIN", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_RT_INDEX_BATCH", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_RT_OVERLAP", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_RT_POOL_REST", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_RT_REBUILD_EVERY", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_RT_REUSE_SIZES", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_RT_SANITIZE_FLOAT3", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_RT_TRACE_EMPTY", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_RT_VIEW_SPAN", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_MTL4_RT_LANE", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_M4_RT_SIDE", category: SettingCategory::DiagnosticOrExperimental, default_value: "8", affects_shader_cache: false },
    SettingSpec { key: "HAYT_METAL_SERIAL_NO_BARRIER", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_NOP_CLWB", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_PARACHUTE_GUARD", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_PATCH_WIDE", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_POKE", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_PREBUILD", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_RAY_CLEAN", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: true },
    SettingSpec { key: "HAYT_RT_PHASE_BOOST", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_SKIP_PIPELINES", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_SUBRENDER_A2_FIRST", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_SUBRENDER_BOOST_PRIORITY", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_SUBRENDER_FAST_POP", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_SUBRENDER_LPT", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_TRACKPAD_BEHAVIOR", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_TRACKPAD_PRESSURE", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_WATCH", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_WORKAROUNDS_FILE", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
    SettingSpec { key: "HAYT_NO_WORKAROUNDS", category: SettingCategory::DiagnosticOrExperimental, default_value: "", affects_shader_cache: false },
];

/// Look up a registered configuration specification by key.
pub fn registry_spec(key: &str) -> Option<&'static SettingSpec> {
    REGISTRY.iter().find(|s| s.key == key)
}

/// One resolved setting value with category and provenance.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ResolvedEntry {
    pub key: String,
    pub value: String,
    pub category: SettingCategory,
    pub source: ValueSource,
}

/// Inputs to [`resolve`].
#[derive(Debug, Clone, Default)]
pub struct ResolveInput {
    pub host: HostCaps,
    pub profile_name: Option<String>,
    pub profile_file: Option<ProfileFile>,
    pub settings_ini: BTreeMap<String, String>,
    /// Persistent saved workarounds (`key -> (value, added_version)`).
    pub workarounds: BTreeMap<String, (String, String)>,
    pub safe_mode: SafeMode,
    pub explicit_env: BTreeMap<String, String>,
    pub allow_unknown: BTreeSet<String>,
}

/// Complete resolved run configuration with deterministic hashes and manifest.
#[derive(Debug, Clone, Serialize)]
pub struct ResolvedConfig {
    pub profile_name: String,
    pub host: HostCaps,
    pub safe_mode: SafeMode,
    pub entries: BTreeMap<String, ResolvedEntry>,
    pub diagnostics: Vec<Diagnostic>,
    pub intent_hash: String,
    pub effective_hash: String,
}

/// Qualitative unified-memory fit classification against the effective Metal working set.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FitStatus {
    Comfortable,
    Tight,
    Risky,
    Exceeds,
}

impl FitStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Comfortable => "comfortable",
            Self::Tight => "tight",
            Self::Risky => "risky",
            Self::Exceeds => "exceeds",
        }
    }
}

/// One additive or saving line item in [`MemoryEstimate`].
/// `low_mb <= high_mb`; negative values represent memory saved or reclaimed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryBreakdownItem {
    pub id: String,
    pub label: String,
    pub low_mb: i32,
    pub high_mb: i32,
}

/// Estimated unified-memory footprint range for a resolved launch configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryEstimate {
    pub low_mb: u32,
    pub high_mb: u32,
    pub overflow_mb: u32,
    pub working_set_mb: u32,
    pub effective_budget_mb: u32,
    pub host_ram_mb: u32,
    pub status: FitStatus,
    pub headline: String,
    pub advice: String,
    pub breakdown: Vec<MemoryBreakdownItem>,
}

fn estimated_working_set_mb(ram_gb: u32) -> u32 {
    match ram_gb {
        0..=16 => ram_gb.saturating_mul(683),
        17..=24 => ram_gb.saturating_mul(760),
        25..=48 => ram_gb.saturating_mul(770),
        _ => ram_gb.saturating_mul(829),
    }
}

fn parse_output_dims(raw: &str, is_series_x: bool) -> (u64, u64) {
    let trimmed = raw.trim();
    if let Some((w, h)) = trimmed.split_once(['x', 'X'])
        && let (Ok(wv), Ok(hv)) = (w.trim().parse::<u64>(), h.trim().parse::<u64>())
        && wv > 0
        && hv > 0
    {
        return (wv, hv);
    }
    if is_series_x {
        (2560, 1440)
    } else {
        (1920, 1080)
    }
}

fn parse_output_pixels(raw: &str, is_series_x: bool) -> u64 {
    let (w, h) = parse_output_dims(raw, is_series_x);
    w.saturating_mul(h)
}

fn parse_title_set_map(raw: &str) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    for part in raw.split(',') {
        if let Some((k, v)) = part.split_once('=') {
            let key = k.trim();
            let val = v.trim();
            if !key.is_empty() && !val.is_empty() {
                map.insert(key.to_owned(), val.to_owned());
            }
        }
    }
    map
}

impl ResolvedConfig {
    /// Estimate the unified-memory working-set range and hardware fit verdict for this config.
    pub fn memory_estimate(&self) -> MemoryEstimate {
        let is_series_x = self.get("HAYT_CONSOLE").trim().eq_ignore_ascii_case("series-x");
        let (out_w, out_h) = parse_output_dims(self.get("HAYT_OUTPUT"), is_series_x);
        let pixels = out_w.saturating_mul(out_h);
        let px_720p: u64 = 1280 * 720;
        let px_1080p: u64 = 1920 * 1080;
        let px_1440p: u64 = 2560 * 1440;

        let working_set_mb = self
            .host
            .working_set_mb
            .filter(|&mb| mb > 0)
            .unwrap_or_else(|| estimated_working_set_mb(self.host.ram_gb));
        let mut effective_budget_mb = working_set_mb;
        for cap_key in ["HAYT_METAL_BUDGET_GB", "HAYT_METAL_GOVERNOR_GB"] {
            let cap_gb = self.get_u64(cap_key, 0);
            if cap_gb > 0 {
                let cap_mb = (cap_gb.min(u32::MAX as u64 / 1024) as u32).saturating_mul(1024);
                effective_budget_mb = effective_budget_mb.min(cap_mb);
            }
        }
        let host_ram_mb = self.host.ram_gb.saturating_mul(1024);

        let mut breakdown = Vec::new();
        let mut push_item = |id: &str, label: &str, low: i32, high: i32| {
            let (lo, hi) = if low <= high { (low, high) } else { (high, low) };
            breakdown.push(MemoryBreakdownItem {
                id: id.to_owned(),
                label: label.to_owned(),
                low_mb: lo,
                high_mb: hi,
            });
        };

        // 1. Base console profile footprint (calibrated against real 16 GB, 24 GB, and 64 GB telemetry)
        if is_series_x {
            push_item("base_profile", "Series X base footprint", 11100, 12400);
        } else {
            push_item("base_profile", "Series S base footprint", 6600, 7600);
        }

        // 2. Series S render-target & page pool fitting (including >720p unfitted pool jump)
        let series_s_fit = self.get("HAYT_SERIES_S_POOLS").trim().eq_ignore_ascii_case("fit");
        if !is_series_x {
            if series_s_fit {
                if out_h <= 720 && pixels <= px_720p {
                    push_item("series_s_pools", "Series S pool fitting", -700, -450);
                } else if pixels <= px_1080p {
                    push_item("series_s_pools", "Series S pool fitting", -500, -300);
                } else {
                    push_item("series_s_pool_jump", "Series S >1080p pool expansion", 500, 800);
                }
            } else if out_h > 720 {
                push_item("series_s_pool_jump", "Unfitted >720p Series S pools", 1000, 1350);
            }
        }

        // 3. Render targets, upscaler scale, and HDR buffers
        let (mut rt_low, mut rt_high) = if pixels <= px_720p {
            (450, 600)
        } else if pixels <= px_1080p {
            (850, 1050)
        } else if pixels <= px_1440p {
            (1450, 1800)
        } else {
            (2600, 3200)
        };
        let up_mode = self.get("HAYT_UPSCALER_MODE").trim().to_ascii_lowercase();
        let pct_val = up_mode.strip_suffix('%').and_then(|s| s.parse::<u32>().ok());
        if up_mode == "quality" || pct_val.is_some_and(|p| p >= 65) {
            rt_low += 250;
            rt_high += 350;
        } else if up_mode == "performance" || pct_val.is_some_and(|p| p <= 54) {
            rt_low -= 180;
            rt_high -= 100;
        }
        if self.get_bool("HAYT_HDR") {
            if pixels <= px_1440p {
                rt_low += 120;
                rt_high += 200;
            } else {
                rt_low += 250;
                rt_high += 380;
            }
        }
        push_item("render_targets", "Render targets & HDR", rt_low, rt_high);

        // 4. Frame generation and optional FSR 4 runtime buffers
        let mut fg_low = 0i32;
        let mut fg_high = 0i32;
        let fg_on = self.get_bool("HAYT_METALFX_FG");
        let fg_is_redstone = self
            .get("HAYT_METALFX_FG")
            .trim()
            .eq_ignore_ascii_case("redstone");
        let ane_mode = if fg_on && fg_is_redstone {
            self.get("HAYT_REDSTONE_NEURAL").trim()
        } else {
            "0"
        };
        if fg_on {
            if pixels <= px_1080p {
                fg_low += 300;
                fg_high += 450;
            } else if pixels <= px_1440p {
                fg_low += 450;
                fg_high += 650;
            } else {
                fg_low += 700;
                fg_high += 1000;
            }
            // Out-of-process ANE worker marks host GPU fallback weights dormant while adding ~23 MB worker RSS.
            if ane_mode == "3" {
                fg_low = (fg_low - 150).max(120);
                fg_high = (fg_high - 200).max(200);
            }
        }
        let fsr4_active = self.get_bool("HAYT_FSR4")
            || (self.get("HAYT_UPSCALER").trim().eq_ignore_ascii_case("fsr4")
                && self.host.fsr4_installed);
        if fsr4_active {
            let fsr4_mode = self.get("HAYT_FSR4_MODE").trim().to_ascii_lowercase();
            if fsr4_mode.starts_with("full") {
                fg_low += 280;
                fg_high += 420;
            } else {
                fg_low += 180;
                fg_high += 300;
            }
        }
        if fg_low > 0 || fg_high > 0 {
            let label = match (fg_on, fsr4_active) {
                (true, true) => {
                    if fg_is_redstone {
                        match ane_mode {
                            "3" => "AMD Redstone FG (ANE worker) & FSR 4",
                            "1" | "2" => "AMD Redstone FG (ANE) & FSR 4",
                            _ => "AMD Redstone FG & FSR 4",
                        }
                    } else {
                        "Frame Generation & FSR 4"
                    }
                }
                (true, false) => {
                    if fg_is_redstone {
                        match ane_mode {
                            "3" => "AMD Redstone FG (ANE worker)",
                            "1" | "2" => "AMD Redstone FG (ANE)",
                            _ => "AMD Redstone Frame Generation",
                        }
                    } else {
                        "MetalFX Frame Generation"
                    }
                }
                (false, true) => "FSR 4 upscaler",
                (false, false) => "Upscaler & Frame Generation",
            };
            push_item("upscaler_fg", label, fg_low, fg_high);
        }

        // 5. Ray tracing & BVH structures
        let rays_raw = self.get("HAYT_RAYS").trim().to_ascii_lowercase();
        let rays_on = matches!(rays_raw.as_str(), "1" | "hw" | "hybrid" | "compute");
        let full_refl_on = self.get_bool("HAYT_FULL_REFLECTIONS");
        if rays_on {
            let default_rt_pos = if self.host.ram_gb <= 18 { 256 } else { 512 };
            let rt_pos = self.get_u64("HAYT_METAL_RT_POSITIONS_MB", default_rt_pos) as i32;
            let mut rt_lo = rt_pos + 900;
            let mut rt_hi = rt_pos + 1250;
            if full_refl_on {
                if pixels > px_1440p {
                    rt_lo += 550;
                    rt_hi += 800;
                } else {
                    rt_lo += 350;
                    rt_hi += 550;
                }
            }
            push_item("ray_tracing", "Ray tracing & BVH", rt_lo, rt_hi);
        }

        // 6. Pro graphics preset or raised title quality tiers
        let pro_look = self.get_bool("HAYT_PRO_LOOK");
        if pro_look {
            push_item("quality_tiers", "Pro graphics preset", 700, 1100);
        } else {
            let fields = parse_title_set_map(self.get("HAYT_TITLE_SET"));
            let high_quality = fields.get("reflection_quality").is_some_and(|v| v == "2")
                || fields
                    .get("global_illumination_quality")
                    .is_some_and(|v| v == "2")
                || fields
                    .get("rt_directional_shadows")
                    .is_some_and(|v| v == "2")
                || fields
                    .get("water_reflection_res_x")
                    .is_some_and(|v| v == "1024");
            if high_quality {
                push_item("quality_tiers", "High title quality", 300, 500);
            }
        }

        // 7. World density delta relative to defaults (0.5, 0.5, 0.7)
        let crowd = self.get("HAYT_CROWD_DENSITY").trim().parse::<f64>().unwrap_or(0.5);
        let traffic = self.get("HAYT_TRAFFIC_DENSITY").trim().parse::<f64>().unwrap_or(0.5);
        let draw = self.get("HAYT_DRAW_SCALE").trim().parse::<f64>().unwrap_or(0.7);
        let d_crowd = crowd - 0.5;
        let d_traffic = traffic - 0.5;
        let d_draw = draw - 0.7;
        let dens_a = (d_crowd * 260.0 + d_traffic * 260.0 + d_draw * 450.0).round() as i32;
        let dens_b = (d_crowd * 420.0 + d_traffic * 420.0 + d_draw * 700.0).round() as i32;
        if dens_a != 0 || dens_b != 0 {
            push_item("world_density", "World density delta", dens_a, dens_b);
        }

        // 8. DirectStorage & zlib streaming caches (steady-state fraction of cap)
        let ds_bc_cap = if self.get("HAYT_DSTORAGE_MEMCACHE") != "0" {
            self.get_u64("HAYT_DSTORAGE_MEMCACHE_MB", 1024)
        } else {
            0
        };
        let ds_zlib_cap = if self.get("HAYT_DSTORAGE_MEMCACHE_ZLIB") != "0" {
            self.get_u64("HAYT_DSTORAGE_MEMCACHE_ZLIB_MB", 256)
        } else {
            0
        };
        let ds_cap = ds_bc_cap + ds_zlib_cap;
        let ds_lo = ((ds_cap * 35) / 100) as i32;
        let ds_hi = ((ds_cap * 65) / 100) as i32;
        if ds_lo > 0 || ds_hi > 0 {
            push_item("streaming_caches", "DirectStorage & zlib caches", ds_lo, ds_hi);
        }

        // 8b. Kept mip cache (matches crates/hayt-gpu/src/mips.rs::resolve_kept_cap)
        let kept_cap_mb = if let Ok(explicit) = self.get("HAYT_KEPT_MIPS_MB").trim().parse::<u64>()
            && !self.get("HAYT_KEPT_MIPS_MB").trim().is_empty()
        {
            explicit
        } else {
            let policy = self.get_u64("HAYT_METAL_KEPT_MIPS_MB", 0);
            if policy > 0 {
                policy
            } else {
                ((working_set_mb as u64) / 24).clamp(128, 512)
            }
        };
        let capped_mips = kept_cap_mb.min(8192);
        if capped_mips > 0 {
            let km_lo = ((capped_mips * 20) / 100) as i32;
            let km_hi = ((capped_mips * 35) / 100) as i32;
            if km_lo > 0 || km_hi > 0 {
                push_item("kept_mip_cache", "Kept mip cache", km_lo, km_hi);
            }
        }

        // 9. Texture mip-drop savings
        let mip_drop = self.get_u64("HAYT_METAL_TEX_MIP_DROP", 0);
        if (1..=3).contains(&mip_drop) {
            let (mlo, mhi) = match (is_series_x, mip_drop) {
                (true, 1) => (-1600, -1100),
                (true, 2) => (-2500, -1800),
                (true, _) => (-3100, -2300),
                (false, 1) => (-1050, -700),
                (false, 2) => (-1650, -1150),
                (false, _) => (-2050, -1450),
            };
            push_item("texture_mip_drop", "Texture mip drop", mlo, mhi);
        }

        // 10. Memory reclaim & reduction policies
        let mut rec_lo = 0i32;
        let mut rec_hi = 0i32;
        let idle_secs = self.get_u64("HAYT_IDLE_TEXTURE_MEMORY", 0);
        if (1..=30).contains(&idle_secs) {
            rec_lo += -650;
            rec_hi += -300;
        } else if (31..=90).contains(&idle_secs) {
            rec_lo += -550;
            rec_hi += -200;
        } else if idle_secs > 90 {
            rec_lo += -350;
            rec_hi += -100;
        }
        let governor_on = self.get_bool("HAYT_METAL_GOVERNOR");
        if governor_on {
            rec_lo += -250;
            rec_hi += -150;
        }
        if self.get_bool("HAYT_DIRECT_TEXTURES") {
            rec_lo += -50;
            rec_hi += -35;
        }
        if self.get_bool("HAYT_FIRST_LEVEL") {
            rec_lo += -350;
            rec_hi += -150;
        }
        if self.get_bool("HAYT_LEAN_SHADERS") {
            rec_lo += -350;
            rec_hi += -200;
        }
        if self.get_bool("HAYT_SPILL_SHADERS") {
            rec_lo += -150;
            rec_hi += -80;
        }
        if rec_lo != 0 || rec_hi != 0 {
            push_item("reclaim_policies", "Reclaim & memory policies", rec_lo, rec_hi);
        }

        let sum_low: i32 = breakdown.iter().map(|b| b.low_mb).sum();
        let sum_high: i32 = breakdown.iter().map(|b| b.high_mb).sum();
        let low_mb = sum_low.max(2048) as u32;
        let high_mb = sum_high.max(low_mb as i32) as u32;

        let tight_threshold = effective_budget_mb.saturating_mul(82) / 100;
        let risky_floor = effective_budget_mb.saturating_mul(92) / 100;
        let exceeds_ceiling = effective_budget_mb.saturating_mul(115) / 100;
        let overflow_mb = high_mb.saturating_sub(effective_budget_mb);
        let status = if low_mb > effective_budget_mb || high_mb > exceeds_ceiling {
            FitStatus::Exceeds
        } else if high_mb > effective_budget_mb || low_mb >= risky_floor {
            FitStatus::Risky
        } else if high_mb >= tight_threshold {
            FitStatus::Tight
        } else {
            FitStatus::Comfortable
        };

        let ram_gb = self.host.ram_gb;
        let headline = match status {
            FitStatus::Comfortable => format!("Your mix fits your {ram_gb} GB Mac"),
            FitStatus::Tight => format!("Tight fit for your {ram_gb} GB Mac"),
            FitStatus::Risky => format!("Over limit at peak on {ram_gb} GB — may stutter or crash"),
            FitStatus::Exceeds => format!("Exceeds memory limit on {ram_gb} GB — likely to crash"),
        };

        let advice = if status == FitStatus::Comfortable {
            String::new()
        } else {
            let mut tips = Vec::new();
            if is_series_x {
                tips.push("try Series S");
            } else if !series_s_fit && out_h > 720 {
                tips.push("set Series S pools to Fit output size");
            }
            if mip_drop == 0 {
                tips.push("set Texture mip drop to 1");
            }
            if pixels > px_1080p && tips.len() < 3 {
                tips.push("lower output resolution");
            }
            if rays_on && tips.len() < 3 {
                tips.push("switch Lighting to No rays");
            }
            if pro_look && tips.len() < 3 {
                tips.push("turn off Pro graphics");
            }
            if !governor_on && tips.len() < 3 {
                tips.push("turn on Release unused textures");
            }
            let pin_tables_on = self.get("HAYT_PIN_TABLES").trim() != "0";
            if pin_tables_on && tips.len() < 3 {
                tips.push("set HAYT_PIN_TABLES=0 to free ~32 MB wired RAM");
            }
            if tips.is_empty() {
                "Close background GPU apps before launching.".to_owned()
            } else {
                format!("To add headroom: {}.", tips.join(", "))
            }
        };

        MemoryEstimate {
            low_mb,
            high_mb,
            overflow_mb,
            working_set_mb,
            effective_budget_mb,
            host_ram_mb,
            status,
            headline,
            advice,
            breakdown,
        }
    }

    pub fn get(&self, key: &str) -> &str {
        self.entries.get(key).map(|e| e.value.as_str()).unwrap_or("")
    }

    pub fn get_bool(&self, key: &str) -> bool {
        let v = self.get(key).trim();
        !v.is_empty() && v != "0" && !v.eq_ignore_ascii_case("false") && !v.eq_ignore_ascii_case("off")
    }

    pub fn get_u64(&self, key: &str, default: u64) -> u64 {
        self.get(key).trim().parse().unwrap_or(default)
    }

    pub fn env_map(&self) -> BTreeMap<String, String> {
        self.entries
            .iter()
            .filter(|(_, e)| !e.value.is_empty())
            .map(|(k, e)| (k.clone(), e.value.clone()))
            .collect()
    }

    pub fn override_count(&self) -> usize {
        self.entries
            .values()
            .filter(|e| matches!(e.source, ValueSource::ExplicitEnv))
            .count()
    }

    pub fn fallback_count(&self) -> usize {
        self.entries
            .values()
            .filter(|e| matches!(e.source, ValueSource::Fallback(_)))
            .count()
    }

    pub fn warning_count(&self) -> usize {
        self.diagnostics.len()
    }

    pub fn has_conflicts(&self) -> bool {
        self.diagnostics
            .iter()
            .any(|d| d.severity == DiagnosticSeverity::Conflict)
    }

    /// Deterministic 64-bit bitmask of shader-affecting resolved options,
    /// used by `hayt-gpu::shader_cache` so moving non-shader defaults never
    /// invalidates user shader caches.
    pub fn shader_option_bitmask(&self) -> u64 {
        let mut h = blake3::Hasher::new();
        h.update(b"hayt-shader-opts-v1\0");
        for spec in REGISTRY {
            // Unset options are left out, so registering one keeps existing caches.
            if spec.affects_shader_cache && !self.get(spec.key).is_empty() {
                h.update(spec.key.as_bytes());
                h.update(b"=");
                h.update(self.get(spec.key).as_bytes());
                h.update(b"\n");
            }
        }
        let bytes = h.finalize();
        u64::from_le_bytes(bytes.as_bytes()[..8].try_into().expect("blake3 >= 8 bytes"))
    }

    /// Deterministic 8-hex-char fingerprint of settings that affect offline
    /// shader/Metal prewarming (used by `Hayt.app` to avoid duplicating the
    /// shader-key env list in Swift). Excludes resolution, FG, and crowd/draw knobs.
    pub fn shader_hash(&self) -> String {
        let mut h = blake3::Hasher::new();
        h.update(b"hayt-prewarm-key-v1\0");
        h.update(self.host.runtime.as_str().as_bytes());
        h.update(&[0]);
        h.update(&self.host.gpu_family.to_le_bytes());
        let mut keys: Vec<&str> = REGISTRY
            .iter()
            .filter(|spec| spec.affects_shader_cache)
            .map(|spec| spec.key)
            .collect();
        keys.extend_from_slice(&[
            "HAYT_CONSOLE",
            "HAYT_RAYS",
            "HAYT_RAY_QUERIES",
            "HAYT_METAL_RT",
            "HAYT_METAL_RT_POSITIONS_MB",
            "HAYT_METAL_MTL4_COMPILER",
            "HAYT_METAL_IR_FLAGS",
            "HAYT_METAL_BOUNDS",
            "HAYT_METAL_NATIVE_SAMPLES",
            "HAYT_METAL_REQ_TPG",
            "HAYT_AGX_FAST_VALU",
            "HAYT_SHADER_REPLACE",
            "HAYT_SHADER_REPLACE_DIR",
            "HAYT_TITLE_PROFILE",
            "HAYT_CACHE_DIR",
            "HAYT_METAL_NO_CACHE",
            "HAYT_PREWARM_FORCE",
        ]);
        keys.sort_unstable();
        keys.dedup();
        for key in keys {
            h.update(key.as_bytes());
            h.update(b"=");
            h.update(self.get(key).as_bytes());
            h.update(b"\n");
        }
        h.finalize().to_hex()[..8].to_owned()
    }

    /// Compact, privacy-safe one-line startup manifest logged on every launch.
    pub fn manifest_line(&self) -> String {
        let upscaler_label = if self.get_bool("HAYT_FSR4") {
            "fsr4"
        } else {
            self.get("HAYT_UPSCALER")
        };
        format!(
            "hayt-run: profile={} intent={} effective={} | console={} out={} up={}/{} rays={} fg={} hdr={} | host={} | overrides={} fallbacks={} warnings={}",
            self.profile_name,
            self.intent_hash,
            self.effective_hash,
            self.get("HAYT_CONSOLE"),
            self.get("HAYT_OUTPUT"),
            upscaler_label,
            self.get("HAYT_UPSCALER_MODE"),
            self.get("HAYT_RAYS"),
            if self
                .get("HAYT_METALFX_FG")
                .trim()
                .eq_ignore_ascii_case("redstone")
            {
                if self.get_bool("HAYT_FG_EXTRAPOLATE") {
                    "redstone/extrap".to_owned()
                } else {
                    let base = match self.get("HAYT_FG_MULTIPLIER").trim() {
                        "3" => "redstone/3x",
                        "4" => "redstone/4x",
                        "auto" => "redstone/auto",
                        _ => "redstone",
                    };
                    match self.get("HAYT_REDSTONE_NEURAL").trim() {
                        "1" => format!("{base}/ane"),
                        "2" => format!("{base}/ane-force"),
                        "3" => format!("{base}/ane-worker"),
                        _ => base.to_owned(),
                    }
                }
            } else if self.get_bool("HAYT_METALFX_FG") {
                "1".to_owned()
            } else {
                "0".to_owned()
            },
            if self.get_bool("HAYT_HDR") { "1" } else { "0" },
            self.host.summary(),
            self.override_count(),
            self.fallback_count(),
            self.warning_count(),
        )
    }

    /// Human-readable text summary (with optional provenance explanation).
    pub fn format_text(&self, explain: bool) -> String {
        let mut out = String::new();
        out.push_str(&self.manifest_line());
        out.push('\n');
        for cat in [
            SettingCategory::UserIntent,
            SettingCategory::HardwarePolicy,
            SettingCategory::EngineBaseline,
            SettingCategory::DiagnosticOrExperimental,
        ] {
            let items: Vec<&ResolvedEntry> = self
                .entries
                .values()
                .filter(|e| e.category == cat && (!e.value.is_empty() || explain))
                .collect();
            if items.is_empty() {
                continue;
            }
            out.push_str(&format!("\n[{}]\n", cat.as_str()));
            for item in items {
                if explain {
                    out.push_str(&format!("  {}={}  # {}\n", item.key, item.value, item.source.label()));
                } else {
                    out.push_str(&format!("  {}={}\n", item.key, item.value));
                }
            }
        }
        if !self.diagnostics.is_empty() {
            out.push_str("\n[diagnostics]\n");
            for d in &self.diagnostics {
                out.push_str(&format!("  [{}] {}: {}\n", d.severity.as_str(), d.key, d.message));
            }
        }
        let mem = self.memory_estimate();
        out.push_str("\n[memory]\n");
        out.push_str(&format!(
            "  estimate={:.1}-{:.1} GiB / {:.1} GiB budget ({})  # {}\n",
            mem.low_mb as f64 / 1024.0,
            mem.high_mb as f64 / 1024.0,
            mem.effective_budget_mb as f64 / 1024.0,
            mem.status.as_str(),
            mem.headline,
        ));
        if !mem.advice.is_empty() {
            out.push_str(&format!("  advice={}\n", mem.advice));
        }
        if explain {
            for item in &mem.breakdown {
                out.push_str(&format!(
                    "  {}={:+}..{:+} MiB  # {}\n",
                    item.id, item.low_mb, item.high_mb, item.label
                ));
            }
        }
        out
    }

    /// POSIX shell `export KEY='VAL'` representation.
    pub fn format_env(&self) -> String {
        let mut out = String::new();
        for (k, e) in &self.entries {
            if e.value.is_empty() {
                continue;
            }
            let escaped = e.value.replace('\'', "'\\''");
            out.push_str(&format!("export {k}='{escaped}'\n"));
        }
        out
    }

    /// TOML export for reproducible run records.
    pub fn format_toml(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!("profile = {:?}\n", self.profile_name));
        out.push_str(&format!("intent_hash = {:?}\n", self.intent_hash));
        out.push_str(&format!("effective_hash = {:?}\n", self.effective_hash));
        out.push_str(&format!("manifest = {:?}\n\n", self.manifest_line()));
        out.push_str("[host]\n");
        out.push_str(&format!("gpu_family = {}\n", self.host.gpu_family));
        out.push_str(&format!("ram_gb = {}\n", self.host.ram_gb));
        out.push_str(&format!("macos_major = {}\n", self.host.macos_major));
        out.push_str(&format!("runtime = {:?}\n", self.host.runtime.as_str()));
        out.push_str(&format!("chip_tier = {:?}\n", self.host.chip_tier.as_str()));
        out.push_str(&format!("fanless = {}\n\n", self.host.fanless));
        out.push_str("[env]\n");
        for (k, e) in &self.entries {
            if !e.value.is_empty() {
                out.push_str(&format!("{k} = {:?}\n", e.value));
            }
        }
        out
    }

    /// JSON export consumed directly by `Hayt.app` and tooling (stdlib-only).
    pub fn format_json(&self) -> String {
        let mut out = String::from("{\n");
        out.push_str(&format!("  \"profile\": {},\n", json_str(&self.profile_name)));
        out.push_str(&format!("  \"intent_hash\": {},\n", json_str(&self.intent_hash)));
        out.push_str(&format!("  \"effective_hash\": {},\n", json_str(&self.effective_hash)));
        out.push_str(&format!("  \"shader_hash\": {},\n", json_str(&self.shader_hash())));
        out.push_str(&format!("  \"manifest\": {},\n", json_str(&self.manifest_line())));
        out.push_str(&format!("  \"safe_mode\": {},\n", json_str(self.safe_mode.as_str())));
        out.push_str(&format!(
            "  \"host\": {{\"gpu_family\": {}, \"ram_gb\": {}, \"macos_major\": {}, \"runtime\": {}, \"fsr4_installed\": {}, \"redstone_installed\": {}, \"fanless\": {}, \"chip_tier\": {}}},\n",
            self.host.gpu_family,
            self.host.ram_gb,
            self.host.macos_major,
            json_str(self.host.runtime.as_str()),
            self.host.fsr4_installed,
            self.host.redstone_installed,
            self.host.fanless,
            json_str(self.host.chip_tier.as_str()),
        ));
        out.push_str("  \"env\": {\n");
        let non_empty: Vec<(&String, &ResolvedEntry)> = self
            .entries
            .iter()
            .filter(|(_, e)| !e.value.is_empty())
            .collect();
        for (idx, (k, e)) in non_empty.iter().enumerate() {
            let comma = if idx + 1 < non_empty.len() { "," } else { "" };
            out.push_str(&format!("    {}: {}{}\n", json_str(k), json_str(&e.value), comma));
        }
        out.push_str("  },\n");
        out.push_str("  \"sources\": {\n");
        for (idx, (k, e)) in non_empty.iter().enumerate() {
            let comma = if idx + 1 < non_empty.len() { "," } else { "" };
            out.push_str(&format!("    {}: {}{}\n", json_str(k), json_str(&e.source.label()), comma));
        }
        out.push_str("  },\n");
        let fallbacks: Vec<&ResolvedEntry> = self
            .entries
            .values()
            .filter(|e| matches!(e.source, ValueSource::Fallback(_)))
            .collect();
        out.push_str("  \"fallbacks\": [");
        for (idx, e) in fallbacks.iter().enumerate() {
            if idx > 0 {
                out.push_str(", ");
            }
            out.push_str(&format!(
                "{{\"key\": {}, \"value\": {}, \"rule\": {}}}",
                json_str(&e.key),
                json_str(&e.value),
                json_str(&e.source.label()),
            ));
        }
        out.push_str("],\n");
        out.push_str("  \"diagnostics\": [");
        for (idx, d) in self.diagnostics.iter().enumerate() {
            if idx > 0 {
                out.push_str(", ");
            }
            out.push_str(&format!(
                "{{\"severity\": {}, \"key\": {}, \"message\": {}}}",
                json_str(d.severity.as_str()),
                json_str(&d.key),
                json_str(&d.message),
            ));
        }
        let mem = self.memory_estimate();
        out.push_str("],\n");
        out.push_str("  \"memory_estimate\": {\n");
        out.push_str(&format!("    \"low_mb\": {},\n", mem.low_mb));
        out.push_str(&format!("    \"high_mb\": {},\n", mem.high_mb));
        out.push_str(&format!("    \"overflow_mb\": {},\n", mem.overflow_mb));
        out.push_str(&format!("    \"working_set_mb\": {},\n", mem.working_set_mb));
        out.push_str(&format!("    \"effective_budget_mb\": {},\n", mem.effective_budget_mb));
        out.push_str(&format!("    \"host_ram_mb\": {},\n", mem.host_ram_mb));
        out.push_str(&format!("    \"status\": {},\n", json_str(mem.status.as_str())));
        out.push_str(&format!("    \"headline\": {},\n", json_str(&mem.headline)));
        out.push_str(&format!("    \"advice\": {},\n", json_str(&mem.advice)));
        out.push_str("    \"breakdown\": [");
        for (idx, item) in mem.breakdown.iter().enumerate() {
            if idx > 0 {
                out.push_str(", ");
            }
            out.push_str(&format!(
                "{{\"id\": {}, \"label\": {}, \"low_mb\": {}, \"high_mb\": {}}}",
                json_str(&item.id),
                json_str(&item.label),
                item.low_mb,
                item.high_mb,
            ));
        }
        out.push_str("]\n  }\n}\n");
        out
    }
}

pub(crate) fn json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Load a declarative profile by name (`profiles/<name>.toml`) or explicit path.
pub fn load_profile(repo_root: &Path, name_or_path: &str) -> Result<ProfileFile> {
    let direct = Path::new(name_or_path);
    let path: PathBuf = if direct.is_file() {
        direct.to_path_buf()
    } else {
        let trimmed = name_or_path.trim_end_matches(".toml");
        repo_root.join("profiles").join(format!("{trimmed}.toml"))
    };
    let text = std::fs::read_to_string(&path)
        .with_context(|| format!("reading profile {}", path.display()))?;
    let parsed: ProfileFile =
        toml::from_str(&text).with_context(|| format!("parsing profile {}", path.display()))?;
    Ok(parsed)
}

/// List available built-in profiles in `profiles/*.toml`.
pub fn list_profiles(repo_root: &Path) -> Vec<String> {
    let dir = repo_root.join("profiles");
    let Ok(rd) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut names: Vec<String> = rd
        .filter_map(Result::ok)
        .filter_map(|e| {
            let p = e.path();
            (p.extension().and_then(|s| s.to_str()) == Some("toml"))
                .then(|| p.file_stem()?.to_str().map(str::to_owned))
                .flatten()
        })
        .collect();
    names.sort();
    names
}

/// Parse a `settings.ini` (`key = value`) file into a map.
pub fn parse_settings_ini(path: &Path) -> Result<BTreeMap<String, String>> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("reading settings.ini {}", path.display()))?;
    let mut map = BTreeMap::new();
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with(';') || line.starts_with('[') {
            continue;
        }
        if let Some((k, v)) = line.split_once('=') {
            map.insert(k.trim().to_ascii_lowercase(), v.trim().to_owned());
        }
    }
    Ok(map)
}

/// Collect `HAYT_*` environment variables from the current process environment.
pub fn collect_process_env() -> BTreeMap<String, String> {
    std::env::vars()
        .filter(|(k, _)| k.starts_with("HAYT_"))
        .collect()
}

/// Parse comma-separated allowlist from `HAYT_ALLOW_UNKNOWN`.
pub fn parse_allow_unknown(raw: &str) -> BTreeSet<String> {
    raw.split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect()
}

/// The eight compute programs beside the ray passes that a user's shader folder may replace ([`resolve`]).
const COMPUTE_HELPERS: [&str; 8] = [
    "34fb51b8a0312e82", "2dc364df5d3278b8", "940c2635dc1312f4", "f0c91b4d2578f5bf",
    "0908c3a85098c08c", "a25ed0e3d4d521ba", "eae3498e6553afa8", "b1317a69b11072be",
];

/// `HardwarePolicy` math selector for AMD Redstone frame generation:
/// Apple 10+ (M5+) -> 1 (`m5`), Apple 9 (M3/M4) -> 2 (`simd`), Apple 7/8 (M1/M2) -> 3 (`simd32`).
pub fn redstone_math_for_host(gpu_family: u32) -> u64 {
    if gpu_family >= 10 {
        1
    } else if gpu_family == 9 {
        2
    } else {
        3
    }
}

/// Resolve a complete run configuration following the strict linear precedence order.
pub fn resolve(input: &ResolveInput) -> ResolvedConfig {
    let mut entries: BTreeMap<String, ResolvedEntry> = BTreeMap::new();
    let mut diagnostics: Vec<Diagnostic> = Vec::new();

    // 1. CompiledDefault
    for spec in REGISTRY {
        entries.insert(
            spec.key.to_owned(),
            ResolvedEntry {
                key: spec.key.to_owned(),
                value: spec.default_value.to_owned(),
                category: spec.category,
                source: ValueSource::CompiledDefault,
            },
        );
    }

    let set = |entries: &mut BTreeMap<String, ResolvedEntry>,
               key: &str,
               val: &str,
               source: ValueSource| {
        if let Some(entry) = entries.get_mut(key) {
            entry.value = val.to_owned();
            entry.source = source;
        } else {
            entries.insert(
                key.to_owned(),
                ResolvedEntry {
                    key: key.to_owned(),
                    value: val.to_owned(),
                    category: SettingCategory::DiagnosticOrExperimental,
                    source,
                },
            );
        }
    };

    // 2. HardwarePolicy (deterministic from HostCaps)
    let h = &input.host;
    set(
        &mut entries,
        "HAYT_ARM64_TRANSLATOR",
        match h.runtime {
            WineRuntime::Arm64CrossArch => "crossarch",
            WineRuntime::Arm64Fex => "fex",
            WineRuntime::Arm64Mast => "mast",
        },
        ValueSource::HardwarePolicy("arm64-runtime"),
    );
    if h.runtime == WineRuntime::Arm64Mast {
        // Under Mast, Win32 THREAD_PRIORITY_ABOVE_NORMAL (+1) maps directly to
        // macOS QOS_CLASS_USER_INTERACTIVE (PRI 46T), while default-priority (0)
        // threads (including the title's 5 subrender workers) run at
        // QOS_CLASS_USER_INITIATED (PRI 37T). Capping title SetThreadPriority
        // calls at 0 prevents 13+ background/job-pool threads from strictly
        // preempting the subrender workers on Apple Silicon P-cores while
        // preserving USER_INTERACTIVE for Metal queue workers and RT for audio.
        set(
            &mut entries,
            "HAYT_THREAD_PRIORITY_CAP",
            "0",
            ValueSource::HardwarePolicy("mast-thread-priority"),
        );
        // Reuse the thread-local wrap cache while queue::pump holds
        // BUILDING.read() across segment address resolution.
        set(
            &mut entries,
            "HAYT_METAL_PUMP_WRAP_CACHE",
            "1",
            ValueSource::HardwarePolicy("mast-wrap-cache"),
        );
    }
    set(
        &mut entries,
        "HAYT_SLEEP_DIRECT",
        "audio",
        ValueSource::HardwarePolicy("arm64-audio-pacing"),
    );
    set(
        &mut entries,
        "HAYT_AUDIO_CUSHION_MS",
        "20",
        ValueSource::HardwarePolicy("arm64-audio-pacing"),
    );

    if h.gpu_family <= 8 {
        set(&mut entries, "HAYT_METAL_BOUNDS", "1", ValueSource::HardwarePolicy("apple7-8-safety"));
        set(&mut entries, "HAYT_JOIN_READS", "0", ValueSource::HardwarePolicy("apple7-8-safety"));
        set(&mut entries, "HAYT_METAL_IR_YIELD", "1", ValueSource::HardwarePolicy("apple7-8-safety"));
        set(&mut entries, "HAYT_NATIVE_ATOMICS", "0", ValueSource::HardwarePolicy("apple7-8-safety"));
        set(&mut entries, "HAYT_HAIR_ORDER", "1", ValueSource::HardwarePolicy("apple7-8-rog"));
        set(&mut entries, "HAYT_NATIVE_F16", "0", ValueSource::HardwarePolicy("apple7-8-safety"));
        set(&mut entries, "HAYT_AGX_FAST_VALU", "0", ValueSource::HardwarePolicy("apple7-8-safety"));
        set(&mut entries, "HAYT_METAL_RT_TOP_REFIT", "0", ValueSource::HardwarePolicy("apple7-8-safety"));
        set(&mut entries, "HAYT_FSR4_KERNELS", "port", ValueSource::HardwarePolicy("apple7-8-fsr4"));
        // The title's own pool for streamed textures and geometry (3977 MB as a Series S) leaves
        // 16 GB short: fewer slow frames while turning with 2.8 GB, measured outside Hayt on one
        // M1 Pro with 16 GB. Less than this blurred roads there.
        if h.ram_gb <= 16 {
            set(&mut entries, "HAYT_STREAM_BUDGET", "2800", ValueSource::HardwarePolicy("apple7-8-16gb-stream-budget"));
        }
    } else if h.gpu_family == 9 {
        set(&mut entries, "HAYT_NATIVE_ATOMICS", "1", ValueSource::HardwarePolicy("apple9-atomics"));
        set(&mut entries, "HAYT_HAIR_ORDER", "0", ValueSource::HardwarePolicy("apple9-atomics"));
        set(&mut entries, "HAYT_NATIVE_F16", "1", ValueSource::HardwarePolicy("apple9-f16"));
        set(&mut entries, "HAYT_AGX_FAST_VALU", "1", ValueSource::HardwarePolicy("apple9-valu"));
        set(&mut entries, "HAYT_FSR4_KERNELS", "hayt", ValueSource::HardwarePolicy("apple9-fsr4-simd"));
        set(&mut entries, "HAYT_METALFX_FG_SETTLE", "1", ValueSource::HardwarePolicy("apple9-settle"));
        set(&mut entries, "HAYT_METALFX_FG_FLOW_DIV", "4", ValueSource::HardwarePolicy("apple9-settle"));
        set(&mut entries, "HAYT_MTL4_CLAMP_BARRIER", "1", ValueSource::HardwarePolicy("apple9-clamp-barrier"));
        set(&mut entries, "HAYT_METAL_DIRECT_INDIRECT_COMPUTE", "3", ValueSource::HardwarePolicy("apple9-direct-indirect"));
        set(&mut entries, "HAYT_METAL_NATIVE_LOD_BIAS", "1", ValueSource::HardwarePolicy("apple9-native-lod-bias"));
        // Lighter translated shaders. Measured on an M3 Max only; other chips of this family (M3, M3 Pro, M4) and
        // other families are not. HAYT_SLOT_NULLS needs HAYT_METAL_BOUNDS=0 (checked below).
        set(&mut entries, "HAYT_TYPED_ONE", "1", ValueSource::HardwarePolicy("apple9-lighter-shaders"));
        set(&mut entries, "HAYT_SLOT_NULLS", "1", ValueSource::HardwarePolicy("apple9-lighter-shaders"));
        set(&mut entries, "HAYT_CUBE_DIRECT", "1", ValueSource::HardwarePolicy("apple9-lighter-shaders"));
        set(&mut entries, "HAYT_SHADER_BITS", "1", ValueSource::HardwarePolicy("apple9-lighter-shaders"));
        set(&mut entries, "HAYT_OWN_LIGHTS", "1", ValueSource::HardwarePolicy("apple9-lighter-shaders"));
        // #551: Apple-10-only defaults remain off on Apple family 9 unless profile/user opts in
        set(&mut entries, "HAYT_METAL_TARGET_EVICT_ANY", "0", ValueSource::HardwarePolicy("apple9-guard"));
        // Once the GPU has lost an order, nothing short runs right ahead of ray tracing (bridge/metal/ray-start.h). M3 and M4
        // are the chips that lost work there. Not proven to help.
        set(&mut entries, "HAYT_METAL_RAY_START", "1", ValueSource::HardwarePolicy("apple9-ray-start"));
        // The wires' shift is settled at submission, so they no longer flash. 32 soft draws a wire, the HDR knee and soft
        // edges were played on Apple family 9 (M3 Max) and 10 (M5 Pro) elsewhere; their GPU time is not measured.
        set(&mut entries, "HAYT_WIRE_OVERLAY", "1", ValueSource::HardwarePolicy("apple9-wires"));
        set(&mut entries, "HAYT_WIRE_OVERLAY_ONCE", "1", ValueSource::HardwarePolicy("apple9-wires"));
        set(&mut entries, "HAYT_WIRE_OVERLAY_SPREAD", "1", ValueSource::HardwarePolicy("apple9-wires"));
        set(&mut entries, "HAYT_WIRE_OVERLAY_SMOOTH", "1", ValueSource::HardwarePolicy("apple9-wires"));
        set(&mut entries, "HAYT_WIRE_OVERLAY_KNEE", "4", ValueSource::HardwarePolicy("apple9-wires"));
        set(&mut entries, "HAYT_WIRE_OVERLAY_EDGE", "1", ValueSource::HardwarePolicy("apple9-wires"));
    } else {
        // Apple family 10+ (M5+)
        set(&mut entries, "HAYT_NATIVE_ATOMICS", "1", ValueSource::HardwarePolicy("apple10-atomics"));
        set(&mut entries, "HAYT_HAIR_ORDER", "0", ValueSource::HardwarePolicy("apple10-atomics"));
        set(&mut entries, "HAYT_NATIVE_F16", "1", ValueSource::HardwarePolicy("apple10-f16"));
        // Its rewrites rest on the GPU reading 32-bit denormals as zeros. Apple 11 (M6) keeps them (Apple's feature
        // tables, October 2026), so there they would change results.
        if h.gpu_family == 10 {
            set(&mut entries, "HAYT_AGX_FAST_VALU", "1", ValueSource::HardwarePolicy("apple10-valu"));
        } else {
            set(&mut entries, "HAYT_AGX_FAST_VALU", "0", ValueSource::HardwarePolicy("apple11-keeps-denormals"));
        }
        set(&mut entries, "HAYT_METALFX_FG_SPACING", "1", ValueSource::HardwarePolicy("apple10-fg"));
        set(&mut entries, "HAYT_METAL_PRESENT_FILTER", "metalfx", ValueSource::HardwarePolicy("apple10-present"));
        set(&mut entries, "HAYT_METALFX_FG_SETTLE", "1", ValueSource::HardwarePolicy("apple10-settle"));
        set(&mut entries, "HAYT_METALFX_FG_FLOW_DIV", "4", ValueSource::HardwarePolicy("apple10-settle"));
        set(&mut entries, "HAYT_MTL4_CLAMP_BARRIER", "1", ValueSource::HardwarePolicy("apple10-clamp-barrier"));
        set(&mut entries, "HAYT_METAL_DIRECT_INDIRECT_COMPUTE", "3", ValueSource::HardwarePolicy("apple10-direct-indirect"));
        set(&mut entries, "HAYT_METAL_NATIVE_LOD_BIAS", "1", ValueSource::HardwarePolicy("apple10-native-lod-bias"));
        set(&mut entries, "HAYT_METAL_TARGET_EVICT_ANY", "1", ValueSource::HardwarePolicy("apple10-evict"));
        set(&mut entries, "HAYT_WIRE_OVERLAY", "1", ValueSource::HardwarePolicy("apple10-wires"));
        // Redstone's two networks go to the Neural Engine (out of process). Dropped again further down without
        // Redstone frame generation.
        set(&mut entries, "HAYT_REDSTONE_NEURAL", "3", ValueSource::HardwarePolicy("apple10-redstone-neural"));
        // Ray structures are built beside the drawing that follows them (bridge/metal/rt-lane.h). Not measured by us.
        if h.gpu_family == 10 && h.macos_major >= 26 {
            set(&mut entries, "HAYT_MTL4_RT_LANE", "1", ValueSource::HardwarePolicy("apple10-rt-lane"));
        }
    }

    // Only Apple 11 (M6) promises that SIMD groups waiting on each other get on (Apple's feature tables, October 2026):
    // the pipelines ask for it there, elsewhere Metal picks by program, its default. Before macOS 27 nothing reads this,
    // and changing it would only rebuild the pipeline archive. Not measured.
    // Apple 7 and 8 keep the default.
    if matches!(h.gpu_family, 9 | 10) && h.macos_major >= 27 {
        set(&mut entries, "HAYT_METAL_FWD_PROGRESS", "0", ValueSource::HardwarePolicy("apple9-10-no-forward-progress"));
    }

    // 40 MiB more: not for the small ones.
    if h.ram_gb >= 24 {
        set(&mut entries, "HAYT_RT_ROOM", "1", ValueSource::HardwarePolicy("ram-24gb+"));
    }

    let load_ahead = match h.ram_gb {
        0..=23 => "0",
        24..=31 => "2",
        _ => "4",
    };
    set(&mut entries, "HAYT_LOAD_AHEAD", load_ahead, ValueSource::HardwarePolicy("ram-load-ahead"));

    if h.ram_gb <= 18 {
        set(&mut entries, "HAYT_METAL_GOVERNOR", "1", ValueSource::HardwarePolicy("ram-16gb"));
        set(&mut entries, "HAYT_METAL_BUF_HEAP_MB", "64", ValueSource::HardwarePolicy("ram-16gb"));
        set(&mut entries, "HAYT_METAL_TEX_HEAP_MB", "32", ValueSource::HardwarePolicy("ram-16gb"));
        set(&mut entries, "HAYT_METAL_KEPT_MIPS_MB", "320", ValueSource::HardwarePolicy("ram-16gb"));
        set(&mut entries, "HAYT_DSTORAGE_MEMCACHE", "0", ValueSource::HardwarePolicy("ram-16gb"));
        set(&mut entries, "HAYT_DSTORAGE_MEMCACHE_ZLIB", "0", ValueSource::HardwarePolicy("ram-16gb"));
        set(&mut entries, "HAYT_DSTORAGE_MEMCACHE_MB", "0", ValueSource::HardwarePolicy("ram-16gb"));
        set(&mut entries, "HAYT_DSTORAGE_MEMCACHE_ZLIB_MB", "0", ValueSource::HardwarePolicy("ram-16gb"));
        set(&mut entries, "HAYT_METAL_RT_POSITIONS_MB", "256", ValueSource::HardwarePolicy("ram-16gb"));
        set(&mut entries, "HAYT_IDLE_TEXTURE_MEMORY", "30", ValueSource::HardwarePolicy("ram-16gb-idle"));
        set(&mut entries, "HAYT_METAL_STAGING_FIT", "1", ValueSource::HardwarePolicy("ram-16gb"));
        set(&mut entries, "HAYT_METAL_HEAP_COMPACT", "1", ValueSource::HardwarePolicy("ram-16gb"));
        set(&mut entries, "HAYT_JOIN_READS", "0", ValueSource::HardwarePolicy("ram-16gb"));
        // Measured on one Apple 9 Mac with 18 GB only; 16 GB has nothing to spare.
        if h.ram_gb > 16 {
            set(&mut entries, "HAYT_METAL_KEPT_MIPS_MOST_MB", "2048", ValueSource::HardwarePolicy("ram-18gb-kept-mips"));
        }
        if h.gpu_family >= 10 && h.ram_gb <= 18 {
            set(
                &mut entries,
                "HAYT_DIRECT_TEXTURES",
                "1",
                ValueSource::HardwarePolicy("apple10-16gb-direct-textures"),
            );
        }
        if h.fanless {
            set(&mut entries, "HAYT_OUTPUT", "1280x720", ValueSource::HardwarePolicy("ram-16gb-fanless"));
        }
        set(&mut entries, "HAYT_LEAN_SHADERS", "1", ValueSource::HardwarePolicy("ram-16gb-lean-shaders"));
        set(&mut entries, "HAYT_SPILL_SHADERS", "1", ValueSource::HardwarePolicy("ram-16gb-lean-shaders"));
    } else if h.ram_gb >= 48 {
        set(&mut entries, "HAYT_METAL_TEX_HEAP_MB", "64", ValueSource::HardwarePolicy("ram-48gb+"));
        set(&mut entries, "HAYT_ARENA_KEEP_MB", "256", ValueSource::HardwarePolicy("ram-48gb+"));
        set(&mut entries, "HAYT_METAL_KEPT_MIPS_MB", "4096", ValueSource::HardwarePolicy("ram-48gb+"));
        set(&mut entries, "HAYT_DSTORAGE_MEMCACHE_MB", "4096", ValueSource::HardwarePolicy("ram-48gb+"));
        set(&mut entries, "HAYT_DSTORAGE_MEMCACHE_ZLIB_MB", "1024", ValueSource::HardwarePolicy("ram-48gb+"));
        set(&mut entries, "HAYT_METAL_RT_POSITIONS_MB", "512", ValueSource::HardwarePolicy("ram-48gb+"));
        set(&mut entries, "HAYT_IDLE_TEXTURE_MEMORY", "60", ValueSource::HardwarePolicy("ram-32gb+-idle"));
    } else if h.ram_gb >= 32 {
        set(&mut entries, "HAYT_METAL_TEX_HEAP_MB", "64", ValueSource::HardwarePolicy("ram-32gb+"));
        set(&mut entries, "HAYT_METAL_KEPT_MIPS_MB", "2048", ValueSource::HardwarePolicy("ram-32gb+"));
        set(&mut entries, "HAYT_DSTORAGE_MEMCACHE_MB", "1024", ValueSource::HardwarePolicy("ram-32gb+"));
        if h.ram_gb < 36 {
            set(&mut entries, "HAYT_METAL_STAGING_FIT", "1", ValueSource::HardwarePolicy("ram-32gb"));
        } else {
            set(&mut entries, "HAYT_ARENA_KEEP_MB", "256", ValueSource::HardwarePolicy("ram-36gb+"));
        }
        set(&mut entries, "HAYT_DSTORAGE_MEMCACHE_ZLIB_MB", "512", ValueSource::HardwarePolicy("ram-32gb+"));
        set(&mut entries, "HAYT_METAL_RT_POSITIONS_MB", "512", ValueSource::HardwarePolicy("ram-32gb+"));
        set(&mut entries, "HAYT_IDLE_TEXTURE_MEMORY", "60", ValueSource::HardwarePolicy("ram-32gb+-idle"));
    } else {
        set(&mut entries, "HAYT_METAL_GOVERNOR", "1", ValueSource::HardwarePolicy("ram-24gb"));
        set(&mut entries, "HAYT_METAL_BUF_HEAP_MB", "128", ValueSource::HardwarePolicy("ram-24gb"));
        set(&mut entries, "HAYT_METAL_KEPT_MIPS_MB", "512", ValueSource::HardwarePolicy("ram-24gb+"));
        set(&mut entries, "HAYT_METAL_KEPT_MIPS_MOST_MB", "2048", ValueSource::HardwarePolicy("ram-24gb+"));
        set(&mut entries, "HAYT_DSTORAGE_MEMCACHE_MB", "512", ValueSource::HardwarePolicy("ram-24gb+"));
        set(&mut entries, "HAYT_DSTORAGE_MEMCACHE_ZLIB_MB", "256", ValueSource::HardwarePolicy("ram-24gb+"));
        set(&mut entries, "HAYT_METAL_RT_POSITIONS_MB", "512", ValueSource::HardwarePolicy("ram-24gb+"));
        set(&mut entries, "HAYT_IDLE_TEXTURE_MEMORY", "30", ValueSource::HardwarePolicy("ram-24gb-idle"));
        set(&mut entries, "HAYT_METAL_STAGING_FIT", "1", ValueSource::HardwarePolicy("ram-24gb"));
        set(&mut entries, "HAYT_METAL_HEAP_COMPACT", "1", ValueSource::HardwarePolicy("ram-24gb"));
        set(&mut entries, "HAYT_LEAN_SHADERS", "1", ValueSource::HardwarePolicy("ram-24gb-lean-shaders"));
        set(&mut entries, "HAYT_SPILL_SHADERS", "1", ValueSource::HardwarePolicy("ram-24gb-lean-shaders"));
        if h.gpu_family >= 10 {
            set(
                &mut entries,
                "HAYT_DIRECT_TEXTURES",
                "1",
                ValueSource::HardwarePolicy("apple10-24gb-direct-textures"),
            );
        }
    }

    // Hardware-adaptive workload sizing for the `default` profile.
    // Runs before Layer 3 (Profile), Layer 4 (SettingsIni), and Layer 5 (ExplicitEnv) so explicit
    // profiles (`16gb-safe`, `series-s-1080p-rt`, etc.) and caller overrides remain untouched.
    let is_default_profile = input
        .profile_file
        .as_ref()
        .is_some_and(|p| p.name == "default")
        || (input.profile_file.is_none() && input.profile_name.as_deref() == Some("default"));
    if is_default_profile {
        let apply_series_x_rt_polish = |entries: &mut BTreeMap<String, ResolvedEntry>, rule: &'static str| {
            let src = ValueSource::HardwarePolicy(rule);
            set(entries, "HAYT_SHADER_CLEAN_PASSES", "991", src.clone());
            set(entries, "HAYT_METALFX_CALM", "0.8", src.clone());
            set(entries, "HAYT_METALFX_CALM_EDGES", "1", src.clone());
            set(entries, "HAYT_METALFX_RIM", "1", src.clone());
            set(entries, "HAYT_METALFX_SOFT_LIGHT", "1", src.clone());
            set(entries, "HAYT_MTL4_FG_ASYNC_Q", "1", src);
        };

        if h.gpu_family <= 8 {
            let (out, rule) = if h.fanless {
                ("1280x720", "default-apple7-8-fanless")
            } else {
                ("1920x1080", "default-apple7-8")
            };
            set(&mut entries, "HAYT_CONSOLE", "series-s", ValueSource::HardwarePolicy(rule));
            set(&mut entries, "HAYT_OUTPUT", out, ValueSource::HardwarePolicy(rule));
            set(&mut entries, "HAYT_VIRTUAL_4K_UI", "0", ValueSource::HardwarePolicy(rule));
            set(&mut entries, "HAYT_RAYS", "0", ValueSource::HardwarePolicy(rule));
            set(&mut entries, "HAYT_CROWD_DENSITY", "0.3", ValueSource::HardwarePolicy(rule));
            set(&mut entries, "HAYT_TRAFFIC_DENSITY", "0.3", ValueSource::HardwarePolicy(rule));
            set(&mut entries, "HAYT_DRAW_SCALE", "0.5", ValueSource::HardwarePolicy(rule));
            set(&mut entries, "HAYT_SHADER_CLEAN_PASSES", "991", ValueSource::HardwarePolicy(rule));
            if h.fanless {
                set(&mut entries, "HAYT_UPSCALER_MODE", "performance", ValueSource::HardwarePolicy(rule));
                set(&mut entries, "HAYT_FRAME_RATE", "20", ValueSource::HardwarePolicy(rule));
            }
        } else if h.ram_gb <= 18 {
            let (out, crowd, traffic, draw, rule) = if h.fanless {
                ("1280x720", "0.3", "0.3", "0.5", "default-16gb-fanless")
            } else {
                ("1920x1080", "0.4", "0.4", "0.6", "default-16gb-active")
            };
            set(&mut entries, "HAYT_CONSOLE", "series-s", ValueSource::HardwarePolicy(rule));
            set(&mut entries, "HAYT_OUTPUT", out, ValueSource::HardwarePolicy(rule));
            set(&mut entries, "HAYT_VIRTUAL_4K_UI", "0", ValueSource::HardwarePolicy(rule));
            set(&mut entries, "HAYT_RAYS", "0", ValueSource::HardwarePolicy(rule));
            set(&mut entries, "HAYT_CROWD_DENSITY", crowd, ValueSource::HardwarePolicy(rule));
            set(&mut entries, "HAYT_TRAFFIC_DENSITY", traffic, ValueSource::HardwarePolicy(rule));
            set(&mut entries, "HAYT_DRAW_SCALE", draw, ValueSource::HardwarePolicy(rule));
            if h.fanless {
                set(&mut entries, "HAYT_UPSCALER_MODE", "performance", ValueSource::HardwarePolicy(rule));
                set(&mut entries, "HAYT_FRAME_RATE", "20", ValueSource::HardwarePolicy(rule));
                set(&mut entries, "HAYT_REDSTONE_NEURAL", "3", ValueSource::HardwarePolicy(rule));
            }
        } else if h.fanless {
            let (rays, crowd, traffic, draw, rule) = if h.gpu_family >= 10 {
                ("1", "0.5", "0.5", "0.7", "default-apple10-fanless-rt")
            } else {
                ("0", "0.4", "0.4", "0.6", "default-apple9-fanless")
            };
            set(&mut entries, "HAYT_CONSOLE", "series-s", ValueSource::HardwarePolicy(rule));
            set(&mut entries, "HAYT_OUTPUT", "1280x720", ValueSource::HardwarePolicy(rule));
            set(&mut entries, "HAYT_VIRTUAL_4K_UI", "0", ValueSource::HardwarePolicy(rule));
            set(&mut entries, "HAYT_RAYS", rays, ValueSource::HardwarePolicy(rule));
            set(&mut entries, "HAYT_CROWD_DENSITY", crowd, ValueSource::HardwarePolicy(rule));
            set(&mut entries, "HAYT_TRAFFIC_DENSITY", traffic, ValueSource::HardwarePolicy(rule));
            set(&mut entries, "HAYT_DRAW_SCALE", draw, ValueSource::HardwarePolicy(rule));
            set(&mut entries, "HAYT_UPSCALER_MODE", "performance", ValueSource::HardwarePolicy(rule));
            set(&mut entries, "HAYT_FRAME_RATE", "20", ValueSource::HardwarePolicy(rule));
            set(&mut entries, "HAYT_REDSTONE_NEURAL", "3", ValueSource::HardwarePolicy(rule));
        } else if (matches!(h.chip_tier, ChipTier::Max | ChipTier::Ultra) && h.ram_gb >= 32)
            || (h.chip_tier == ChipTier::Pro && h.gpu_family >= 10 && h.ram_gb >= 36)
            || (h.chip_tier == ChipTier::Unknown && h.ram_gb >= 36)
        {
            let rule = "default-seriesx-1440p-rt";
            set(&mut entries, "HAYT_CONSOLE", "series-x", ValueSource::HardwarePolicy(rule));
            set(&mut entries, "HAYT_OUTPUT", "2560x1440", ValueSource::HardwarePolicy(rule));
            set(&mut entries, "HAYT_VIRTUAL_4K_UI", "1", ValueSource::HardwarePolicy(rule));
            set(&mut entries, "HAYT_RAYS", "1", ValueSource::HardwarePolicy(rule));
            set(&mut entries, "HAYT_CROWD_DENSITY", "1.0", ValueSource::HardwarePolicy(rule));
            set(&mut entries, "HAYT_TRAFFIC_DENSITY", "1.0", ValueSource::HardwarePolicy(rule));
            set(&mut entries, "HAYT_DRAW_SCALE", "1.0", ValueSource::HardwarePolicy(rule));
            apply_series_x_rt_polish(&mut entries, rule);
        } else if (h.chip_tier == ChipTier::Pro && h.gpu_family >= 10 && h.ram_gb >= 24)
            || (matches!(h.chip_tier, ChipTier::Max | ChipTier::Ultra) && h.ram_gb >= 24)
        {
            let rule = if h.chip_tier == ChipTier::Pro {
                "default-apple10-pro-24gb-seriesx"
            } else {
                "default-max-24gb-seriesx"
            };
            set(&mut entries, "HAYT_CONSOLE", "series-x", ValueSource::HardwarePolicy(rule));
            set(&mut entries, "HAYT_OUTPUT", "1920x1080", ValueSource::HardwarePolicy(rule));
            set(&mut entries, "HAYT_VIRTUAL_4K_UI", "1", ValueSource::HardwarePolicy(rule));
            set(&mut entries, "HAYT_RAYS", "1", ValueSource::HardwarePolicy(rule));
            set(&mut entries, "HAYT_CROWD_DENSITY", "0.5", ValueSource::HardwarePolicy(rule));
            set(&mut entries, "HAYT_TRAFFIC_DENSITY", "0.5", ValueSource::HardwarePolicy(rule));
            set(&mut entries, "HAYT_DRAW_SCALE", "0.7", ValueSource::HardwarePolicy(rule));
            apply_series_x_rt_polish(&mut entries, rule);
        } else {
            let rule = match h.chip_tier {
                ChipTier::Base => "default-base-24gb-rt",
                ChipTier::Pro => "default-apple9-pro-rt",
                _ => "default-24gb-rt",
            };
            set(&mut entries, "HAYT_CONSOLE", "series-s", ValueSource::HardwarePolicy(rule));
            set(&mut entries, "HAYT_OUTPUT", "1920x1080", ValueSource::HardwarePolicy(rule));
            set(&mut entries, "HAYT_VIRTUAL_4K_UI", "0", ValueSource::HardwarePolicy(rule));
            set(&mut entries, "HAYT_RAYS", "1", ValueSource::HardwarePolicy(rule));
            set(&mut entries, "HAYT_CROWD_DENSITY", "0.5", ValueSource::HardwarePolicy(rule));
            set(&mut entries, "HAYT_TRAFFIC_DENSITY", "0.5", ValueSource::HardwarePolicy(rule));
            set(&mut entries, "HAYT_DRAW_SCALE", "0.7", ValueSource::HardwarePolicy(rule));
        }
    }

    // The 16 GB safe profile keeps bounds checks, so joined buffer reads stay off there.
    let selected = input
        .profile_file
        .as_ref()
        .map(|p| p.name.as_str())
        .or(input.profile_name.as_deref())
        .unwrap_or("default");
    if selected == "16gb-safe" {
        set(&mut entries, "HAYT_JOIN_READS", "0", ValueSource::HardwarePolicy("16gb-safe-bounds"));
    }

    // 3. Profile (declarative profiles/<name>.toml)
    let profile_name = input
        .profile_file
        .as_ref()
        .map(|p| p.name.clone())
        .or_else(|| input.profile_name.clone())
        .unwrap_or_else(|| "default".to_owned());

    if let Some(pf) = &input.profile_file {
        let src = ValueSource::Profile(pf.name.clone());
        let i = &pf.intent;
        if let Some(v) = &i.console {
            set(&mut entries, "HAYT_CONSOLE", v, src.clone());
        }
        if let Some(v) = &i.output {
            set(&mut entries, "HAYT_OUTPUT", v, src.clone());
        }
        if let Some(v) = i.virtual_4k_ui {
            set(&mut entries, "HAYT_VIRTUAL_4K_UI", if v { "1" } else { "0" }, src.clone());
        }
        if let Some(v) = &i.upscaler {
            set(&mut entries, "HAYT_UPSCALER", v, src.clone());
        }
        if let Some(v) = &i.upscaler_mode {
            set(&mut entries, "HAYT_UPSCALER_MODE", v, src.clone());
        }
        if let Some(v) = i.frame_generation {
            set(&mut entries, "HAYT_METALFX_FG", if v { "1" } else { "0" }, src.clone());
        }
        if let Some(v) = &i.fg_ane {
            set(&mut entries, "HAYT_REDSTONE_NEURAL", v, src.clone());
        }
        if let Some(v) = i.hdr {
            set(&mut entries, "HAYT_HDR", if v { "1" } else { "0" }, src.clone());
        }
        if let Some(v) = &i.lighting {
            set(&mut entries, "HAYT_RAYS", v, src.clone());
        }
        if let Some(v) = &i.crowd_density {
            set(&mut entries, "HAYT_CROWD_DENSITY", v, src.clone());
        }
        if let Some(v) = &i.traffic_density {
            set(&mut entries, "HAYT_TRAFFIC_DENSITY", v, src.clone());
        }
        if let Some(v) = &i.draw_scale {
            set(&mut entries, "HAYT_DRAW_SCALE", v, src.clone());
        }
        if let Some(v) = i.frame_rate {
            set(&mut entries, "HAYT_FRAME_RATE", &v.to_string(), src.clone());
        }
        if let Some(v) = i.fps_cap {
            set(&mut entries, "HAYT_FPS_CAP", &v.to_string(), src.clone());
        }
        if let Some(v) = &i.keymap {
            set(&mut entries, "HAYT_KEYMAP", v, src.clone());
        }
        if let Some(v) = i.retina {
            set(&mut entries, "HAYT_METAL_RETINA", if v { "1" } else { "0" }, src.clone());
        }
        if let Some(v) = i.pro_look {
            set(&mut entries, "HAYT_PRO_LOOK", if v { "1" } else { "0" }, src.clone());
        }
        if let Some(v) = i.full_reflections {
            set(&mut entries, "HAYT_FULL_REFLECTIONS", if v { "1" } else { "0" }, src.clone());
        }
        if let Some(v) = &i.frame_budget {
            set(&mut entries, "HAYT_FRAME_BUDGET", v, src.clone());
        }
        if let Some(v) = i.frame_budget_target_fps {
            set(&mut entries, "HAYT_FRAME_BUDGET_TARGET_FPS", &v.to_string(), src.clone());
        }
        if let Some(v) = i.frame_budget_min_pct {
            set(&mut entries, "HAYT_FRAME_BUDGET_MIN_PCT", &v.to_string(), src.clone());
        }
        if let Some(v) = i.frame_budget_max_pct {
            set(&mut entries, "HAYT_FRAME_BUDGET_MAX_PCT", &v.to_string(), src.clone());
        }
        if !pf.title_set.is_empty() {
            let joined = pf
                .title_set
                .iter()
                .map(|(k, v)| format!("{k}={v}"))
                .collect::<Vec<_>>()
                .join(",");
            set(&mut entries, "HAYT_TITLE_SET", &joined, src.clone());
        }
        for (k, v) in &pf.experimental_overrides {
            set(&mut entries, k, v, src.clone());
        }
    }

    // 4. SettingsIni (F10 menu overrides Profile/Defaults, yields to Workarounds & ExplicitEnv)
    for (k, v) in &input.settings_ini {
        match k.as_str() {
            "frame_generation" => set(&mut entries, "HAYT_METALFX_FG", v, ValueSource::SettingsIni),
            "frame_rate" => set(&mut entries, "HAYT_FRAME_RATE", v, ValueSource::SettingsIni),
            "hdr" => set(&mut entries, "HAYT_HDR", v, ValueSource::SettingsIni),
            "upscaler" => set(&mut entries, "HAYT_UPSCALER", v, ValueSource::SettingsIni),
            "upscaler_mode" => set(&mut entries, "HAYT_UPSCALER_MODE", v, ValueSource::SettingsIni),
            _ => {}
        }
    }

    // 4.5. Persistent user workarounds (shared between CLI and Launcher; yield to SafeMode & ExplicitEnv)
    let known_keys: BTreeSet<&str> = REGISTRY.iter().map(|s| s.key).collect();
    for (k, (v, added_ver)) in &input.workarounds {
        if known_keys.contains(k.as_str()) || input.allow_unknown.contains(k) {
            set(&mut entries, k, v, ValueSource::Workaround(added_ver.clone()));
        }
    }

    // 4.75. Safe Mode escalation (reverts soaking/risky defaults while keeping user intent;
    // explicit `--set` / env overrides on the same command line still win, and Layer 6 coded
    // OS/hardware safety fallbacks still run last).
    if matches!(input.safe_mode, SafeMode::Fast | SafeMode::Full) {
        for (k, v) in [
            ("HAYT_METAL_CANONICAL_SPANS", "0"),
            ("HAYT_METAL_LAZY_RESIDENCY", "0"),
            ("HAYT_METALFX_FG_SPACING", "0"),
            ("HAYT_METALFX_FG", "0"),
            ("HAYT_MTL4_PASS_MERGE", "0"),
            ("HAYT_MTL4_COMPUTE_LOOKAHEAD", "0"),
        ] {
            set(&mut entries, k, v, ValueSource::Fallback("safe-mode"));
        }
    }
    if input.safe_mode == SafeMode::Full {
        for (k, v) in [
            ("HAYT_METAL4_CMD", "0"),
            ("HAYT_METAL_BOUNDS", "1"),
            ("HAYT_METAL_IR_YIELD", "1"),
            ("HAYT_NATIVE_ATOMICS", "0"),
            ("HAYT_NATIVE_F16", "0"),
            ("HAYT_AGX_FAST_VALU", "0"),
        ] {
            set(&mut entries, k, v, ValueSource::Fallback("safe-mode-full"));
        }
    }

    // 5. ExplicitEnv (with unknown-key typo detection and --allow-var escape hatch)
    let mut allow_unknown = input.allow_unknown.clone();
    if let Some(raw) = input.explicit_env.get("HAYT_ALLOW_UNKNOWN") {
        allow_unknown.extend(parse_allow_unknown(raw));
    }

    // The bridge's own name for HAYT_METAL_RESIDENCY_PART (its messages and tests say it); the registered name wins.
    let mut explicit_env = input.explicit_env.clone();
    if let Some(v) = explicit_env.remove("HAYT_METAL_RESIDENCY_PARTITION") {
        explicit_env.entry("HAYT_METAL_RESIDENCY_PART".to_owned()).or_insert(v);
    }

    for (k, v) in &explicit_env {
        if !known_keys.contains(k.as_str()) {
            if allow_unknown.contains(k) {
                set(&mut entries, k, v, ValueSource::ExplicitEnv);
            } else {
                let suggestion = nearest_key(k, &known_keys);
                let msg = match suggestion {
                    Some(cand) => format!("unknown variable '{k}' (did you mean '{cand}'? Pass --allow-var {k} for opt-in experiments)"),
                    None => format!("unknown variable '{k}' (pass --allow-var {k} or HAYT_ALLOW_UNKNOWN={k} for opt-in experiments)"),
                };
                diagnostics.push(Diagnostic {
                    severity: DiagnosticSeverity::Conflict,
                    key: k.clone(),
                    message: msg,
                });
                set(&mut entries, k, v, ValueSource::ExplicitEnv);
            }
        } else {
            set(&mut entries, k, v, ValueSource::ExplicitEnv);
        }
    }

    let not_explicit = |entries: &BTreeMap<String, ResolvedEntry>, key: &str| {
        entries
            .get(key)
            .is_none_or(|e| !matches!(e.source, ValueSource::ExplicitEnv))
    };

    // Mark explicit display-mode and preferred-display choices so they take precedence over settings.ini.
    if entries.get("HAYT_DISPLAY_MODE").is_some_and(|e| {
        matches!(e.source, ValueSource::ExplicitEnv) && !e.value.trim().is_empty()
    }) && not_explicit(&entries, "HAYT_DISPLAY_MODE_EXPLICIT")
    {
        set(
            &mut entries,
            "HAYT_DISPLAY_MODE_EXPLICIT",
            "1",
            ValueSource::HardwarePolicy("explicit-display-mode"),
        );
    }
    if entries.get("HAYT_PREFERRED_DISPLAY").is_some_and(|e| {
        matches!(e.source, ValueSource::ExplicitEnv) && !e.value.trim().is_empty()
    }) && not_explicit(&entries, "HAYT_PREFERRED_DISPLAY_EXPLICIT")
    {
        set(
            &mut entries,
            "HAYT_PREFERRED_DISPLAY_EXPLICIT",
            "1",
            ValueSource::HardwarePolicy("explicit-preferred-display"),
        );
    }

    // Derive Series S output clamp & pool fitting when console resolves to series-s
    // (for example, overriding HAYT_CONSOLE=series-s on a high-RAM Mac using the default profile).
    let is_series_s = entries
        .get("HAYT_CONSOLE")
        .is_some_and(|e| e.value.trim().eq_ignore_ascii_case("series-s"));
    if is_series_s {
        let output_from_hw = entries
            .get("HAYT_OUTPUT")
            .is_some_and(|e| matches!(e.source, ValueSource::HardwarePolicy(_)));
        if output_from_hw {
            let px = parse_output_pixels(
                entries.get("HAYT_OUTPUT").map(|e| e.value.as_str()).unwrap_or(""),
                false,
            );
            if px > 1920 * 1080 {
                let fit_out = if h.fanless && h.ram_gb <= 18 { "1280x720" } else { "1920x1080" };
                set(
                    &mut entries,
                    "HAYT_OUTPUT",
                    fit_out,
                    ValueSource::HardwarePolicy("series-s-output-fit"),
                );
            }
        }
        if entries.get("HAYT_VIRTUAL_4K_UI").is_some_and(|e| {
            matches!(e.source, ValueSource::HardwarePolicy(_)) && e.value.trim() == "1"
        }) {
            set(
                &mut entries,
                "HAYT_VIRTUAL_4K_UI",
                "0",
                ValueSource::HardwarePolicy("series-s-output-fit"),
            );
        }
    }
    // Series X lays out its HUD and pause map for 3840x2160; enable Virtual-4K UI
    // automatically at non-4K outputs unless a profile, workaround, or explicit env
    // chose otherwise (and disable it when output is 3840x2160 or unset/native 4K).
    let is_series_x = entries
        .get("HAYT_CONSOLE")
        .is_some_and(|e| e.value.trim().eq_ignore_ascii_case("series-x"));
    if is_series_x
        && entries.get("HAYT_VIRTUAL_4K_UI").is_none_or(|e| {
            matches!(e.source, ValueSource::CompiledDefault | ValueSource::HardwarePolicy(_))
        })
    {
        let out_val = entries.get("HAYT_OUTPUT").map(|e| e.value.trim()).unwrap_or("");
        let want = if !out_val.is_empty() && !out_val.eq_ignore_ascii_case("3840x2160") {
            "1"
        } else {
            "0"
        };
        if entries.get("HAYT_VIRTUAL_4K_UI").map(|e| e.value.trim()) != Some(want) {
            set(
                &mut entries,
                "HAYT_VIRTUAL_4K_UI",
                want,
                ValueSource::HardwarePolicy("series-x-virtual-4k-ui"),
            );
        }
    }
    if is_series_s
        && not_explicit(&entries, "HAYT_SERIES_S_POOLS")
        && entries.get("HAYT_SERIES_S_POOLS").is_none_or(|e| {
            matches!(e.source, ValueSource::CompiledDefault | ValueSource::HardwarePolicy(_))
        })
    {
        set(
            &mut entries,
            "HAYT_SERIES_S_POOLS",
            "fit",
            ValueSource::HardwarePolicy("series-s-pools"),
        );
    }

    // Derive upscaler -> MetalFX FidelityFX replacement
    let upscaler = entries
        .get("HAYT_UPSCALER")
        .map(|e| e.value.trim().to_ascii_lowercase())
        .unwrap_or_default();
    if not_explicit(&entries, "HAYT_FIDELITYFX_METALFX")
        && entries.get("HAYT_FIDELITYFX_METALFX").is_none_or(|e| e.value.is_empty())
    {
        if matches!(upscaler.as_str(), "metalfx" | "fsr4") {
            set(
                &mut entries,
                "HAYT_FIDELITYFX_METALFX",
                "temporal",
                ValueSource::HardwarePolicy("upscaler-metalfx"),
            );
        } else if upscaler == "own" {
            set(
                &mut entries,
                "HAYT_FIDELITYFX_METALFX",
                "0",
                ValueSource::HardwarePolicy("upscaler-own"),
            );
        }
    }

    // Default to FSR 4 v5.3 Lite on Apple 9+ (M3/M4/M5) when v5.3 is installed and
    // temporal upscaling is selected (M1/M2 keep MetalFX temporal default unless opted in).
    let fidelityfx_temporal = entries
        .get("HAYT_FIDELITYFX_METALFX")
        .is_some_and(|e| e.value.trim().eq_ignore_ascii_case("temporal"));
    let fsr4_unset = entries.get("HAYT_FSR4").is_none_or(|e| {
        matches!(
            e.source,
            ValueSource::CompiledDefault | ValueSource::HardwarePolicy(_)
        )
    });
    if h.gpu_family >= 9 && h.fsr4_installed && fidelityfx_temporal && fsr4_unset {
        set(
            &mut entries,
            "HAYT_FSR4",
            "1",
            ValueSource::HardwarePolicy("apple9+-fsr4-default"),
        );
    }

    // Default FSR 4 to reduced-grid Lite (`lite-rg`) on Apple 7-9 (simdgroup backend),
    // keeping explicit overrides (e.g. HAYT_FSR4_MODE=lite) untouched.
    let fsr4_mode_unset = entries.get("HAYT_FSR4_MODE").is_none_or(|e| {
        matches!(
            e.source,
            ValueSource::CompiledDefault | ValueSource::HardwarePolicy(_)
        )
    });
    if h.gpu_family <= 9 && h.fsr4_installed && fsr4_mode_unset {
        set(
            &mut entries,
            "HAYT_FSR4_MODE",
            "lite-rg",
            ValueSource::HardwarePolicy("apple7-9-fsr4-lite-rg-default"),
        );
    }

    // Derive keymap -> one-pad merge
    let keymap = entries
        .get("HAYT_KEYMAP")
        .map(|e| e.value.trim().to_ascii_lowercase())
        .unwrap_or_default();
    if not_explicit(&entries, "HAYT_ONE_PAD") {
        let one_pad = if keymap == "xbox" { "0" } else { "1" };
        set(
            &mut entries,
            "HAYT_ONE_PAD",
            one_pad,
            ValueSource::HardwarePolicy("keymap-one-pad"),
        );
    }

    // Derive wait-for-cull drain mode
    if entries
        .get("HAYT_WAIT_FOR_CULL")
        .is_some_and(|e| e.value.trim() == "1")
        && not_explicit(&entries, "HAYT_DRAIN_BEFORE")
    {
        set(
            &mut entries,
            "HAYT_DRAIN_BEFORE",
            "4fb41636",
            ValueSource::HardwarePolicy("wait-for-cull"),
        );
    }

    // Derive lighting-coupled ray and stand-in flags cleanly
    let rays = entries.get("HAYT_RAYS").map(|e| e.value.trim().to_ascii_lowercase()).unwrap_or_else(|| "0".to_owned());
    match rays.as_str() {
        "1" | "hw" | "hybrid" => {
            if rays != "hybrid" {
                if not_explicit(&entries, "HAYT_RAY_QUERIES") {
                    set(&mut entries, "HAYT_RAY_QUERIES", "1", ValueSource::HardwarePolicy("rays-hw"));
                }
                if not_explicit(&entries, "HAYT_METAL_RT") {
                    set(&mut entries, "HAYT_METAL_RT", "only", ValueSource::HardwarePolicy("rays-hw"));
                }
            } else if not_explicit(&entries, "HAYT_METAL_RT") {
                set(
                    &mut entries,
                    "HAYT_METAL_RT",
                    "1",
                    ValueSource::HardwarePolicy("rays-hybrid"),
                );
            }
            for key in [
                "HAYT_METAL_RT_FREE",
                "HAYT_METAL_RT_REFIT",
                "HAYT_METAL_RT_COPY",
                "HAYT_METAL_RT_COMPACT",
                "HAYT_METAL_RT_ORDERED",
            ] {
                if not_explicit(&entries, key) {
                    set(&mut entries, key, "1", ValueSource::HardwarePolicy("rays-rt"));
                }
            }
            if not_explicit(&entries, "HAYT_RAY_SKIP") {
                set(&mut entries, "HAYT_RAY_SKIP", "0", ValueSource::HardwarePolicy("rays-rt"));
            }
            if not_explicit(&entries, "HAYT_AMBIENT") {
                set(&mut entries, "HAYT_AMBIENT", "", ValueSource::HardwarePolicy("rays-rt"));
            }
            if not_explicit(&entries, "HAYT_ALPHA_LIGHT") {
                set(&mut entries, "HAYT_ALPHA_LIGHT", "", ValueSource::HardwarePolicy("rays-rt"));
            }
        }
        "compute" => {
            // Compute-mode rays: run the title's own BVH builder and ray
            // programs as translated compute (no Metal ray queries, stand-ins off).
            for (key, val) in [
                ("HAYT_METAL_RT", "0"),
                ("HAYT_RAY_QUERIES", "0"),
                ("HAYT_BVH_BUILDER", "1"),
                ("HAYT_STRUCTURE_VIEWS", "1"),
                ("HAYT_BVH_BRANCH", "3"),
                ("HAYT_RAY_SKIP", "0"),
                ("HAYT_AMBIENT", ""),
                ("HAYT_ALPHA_LIGHT", ""),
            ] {
                if not_explicit(&entries, key) {
                    set(&mut entries, key, val, ValueSource::HardwarePolicy("rays-compute"));
                }
            }
        }
        "0" | "off" | "" => {
            for (key, val) in [
                ("HAYT_METAL_RT", "0"),
                ("HAYT_AMBIENT", "estimate"),
                ("HAYT_AMBIENT_FLOOR", "0.3"),
                ("HAYT_AMBIENT_SETTLE", "800,12"),
                ("HAYT_AMBIENT_REFLECT_FLOOR", "0.15"),
                ("HAYT_AMBIENT_SKY", "0.36,0.05,0.4"),
                ("HAYT_ALPHA_LIGHT", "0"),
                ("HAYT_RAY_SKIP", "resolve,activate,shadow,chain"),
                ("HAYT_METAL_AMBIENT_RECIP", "1"),
                ("HAYT_METAL_AMBIENT_SHADE", "1"),
                ("HAYT_METAL_AMBIENT_LARGE_GROUPS", "1"),
                ("HAYT_METAL_AMBIENT_DEPTH_CACHE", "1"),
                ("HAYT_METAL_AMBIENT_UNROLL", "1"),
                ("HAYT_METAL_INIT_PROBE_RAYS", "1"),
            ] {
                if not_explicit(&entries, key) {
                    set(&mut entries, key, val, ValueSource::HardwarePolicy("rays-standin"));
                }
            }
        }
        _ => {}
    }

    // With compute rays, the helpers that do not trace take the replacements of the folder the user gives
    // (`HAYT_SHADERS_DIR`), where it has them; `HAYT_COMPUTE_PACK=0` leaves them out, a list of one's own wins.
    if rays == "compute"
        && entries.get("HAYT_COMPUTE_PACK").is_none_or(|e| matches!(e.value.trim(), "" | "1"))
        && entries.get("HAYT_SHADER_REPLACE").is_none_or(|e| e.value.is_empty())
        && let Some(folder) = entries.get("HAYT_SHADERS_DIR").map(|e| e.value.clone()).filter(|d| !d.is_empty())
    {
        let helpers: Vec<&str> = COMPUTE_HELPERS
            .into_iter()
            .filter(|hash| Path::new(&folder).join(format!("{hash}.compute.hlsl")).is_file())
            .collect();
        if !helpers.is_empty() {
            set(&mut entries, "HAYT_SHADER_REPLACE", &helpers.join(","), ValueSource::HardwarePolicy("rays-compute"));
        }
    }

    // Apple 7-8 (M1/M2) with Metal 4 and rays: Metal 4 cannot build ray structures on these GPUs
    // (the builds do nothing and every ray misses); the bridge builds them on a Metal 3 queue in
    // batches instead (HAYT_MTL4_RT_M3=2, HAYT_MTL4_RT_M3_LEAN=1; adapted from earlier
    // GPL-3.0-or-later work, see NOTICE). Switches that fault or show a wrong picture on top
    // of that fix stay off.
    let mtl4_cmd = entries
        .get("HAYT_METAL4_CMD")
        .map(|e| e.value.trim().to_owned())
        .unwrap_or_else(|| "1".to_owned());
    if h.gpu_family <= 8
        && h.macos_major >= 26
        && mtl4_cmd != "0"
        && matches!(rays.as_str(), "1" | "hw" | "hybrid")
    {
        for (key, val) in [
            ("HAYT_MTL4_RT_M3", "2"),
            ("HAYT_MTL4_RT_M3_LEAN", "1"),
            ("HAYT_METAL_RT_TOP_REFIT", "0"),
            ("HAYT_METAL_RT_SKIP_STATIC_TLAS", "0"),
            ("HAYT_METAL_RT_COALESCE_CALLS", "0"),
        ] {
            if not_explicit(&entries, key) {
                set(&mut entries, key, val, ValueSource::HardwarePolicy("apple7-8-rt-m3"));
            }
        }
        // HAYT_METAL_RT_FAST_TRACE stays off (0): also when a profile sets it.
        if entries.contains_key("HAYT_METAL_RT_FAST_TRACE")
            && not_explicit(&entries, "HAYT_METAL_RT_FAST_TRACE")
        {
            set(
                &mut entries,
                "HAYT_METAL_RT_FAST_TRACE",
                "0",
                ValueSource::HardwarePolicy("apple7-8-rt-m3"),
            );
        }
    }

    // Apple 9 and newer trace rays in hardware: the bottom levels the title builds once are built for fast traversal
    // (3: static bottom levels alone; top levels, which are refitted, are left as they are), an option of macOS 26.
    // Not measured yet. A profile's or the environment's own choice stays.
    if h.gpu_family >= 9
        && h.macos_major >= 26
        && matches!(rays.as_str(), "1" | "hw" | "hybrid")
        && entries
            .get("HAYT_METAL_RT_FAST_TRACE")
            .is_none_or(|e| matches!(e.source, ValueSource::CompiledDefault | ValueSource::HardwarePolicy(_)))
    {
        set(&mut entries, "HAYT_METAL_RT_FAST_TRACE", "3", ValueSource::HardwarePolicy("apple9+-fast-static-blas"));
    }

    // Match crates/hayt-gpu/src/full_reflections.rs: when HAYT_PRO_LOOK=1 and ray tracing
    // is active, enable full-resolution RT reflections unless explicitly set by profile or env.
    let pro_look_on = entries
        .get("HAYT_PRO_LOOK")
        .is_some_and(|e| e.value.trim() == "1");
    let rays_enabled = matches!(rays.as_str(), "1" | "hw" | "hybrid" | "compute");
    let rays_active = rays_enabled
        && (entries
            .get("HAYT_METAL_RT")
            .is_some_and(|e| e.value.trim() == "only")
            || entries
                .get("HAYT_BVH_BUILDER")
                .is_some_and(|e| matches!(e.value.trim(), "1" | "keep")));
    let full_refl_unset = entries.get("HAYT_FULL_REFLECTIONS").is_none_or(|e| {
        matches!(
            e.source,
            ValueSource::CompiledDefault | ValueSource::HardwarePolicy(_)
        )
    });
    if pro_look_on && rays_active && full_refl_unset {
        set(
            &mut entries,
            "HAYT_FULL_REFLECTIONS",
            "1",
            ValueSource::HardwarePolicy("pro-look-full-reflections"),
        );
    }
    // The Pro look raises the fog only on strong Macs (Apple GPU family 9+ with 36 GB or
    // more); other hosts keep the Pro look's own fog level unless a profile or env asks.
    let fog_unset = entries.get("HAYT_PRO_LOOK_FOG").is_none_or(|e| {
        matches!(
            e.source,
            ValueSource::CompiledDefault | ValueSource::HardwarePolicy(_)
        )
    });
    if pro_look_on && h.strong_mac() && fog_unset {
        set(
            &mut entries,
            "HAYT_PRO_LOOK_FOG",
            "1",
            ValueSource::HardwarePolicy("pro-look-fog"),
        );
    }

    // Default to AMD Redstone on Apple 9+ (M3/M4/M5) when installed and FG is enabled by
    // default or profile (falls back to MetalFX at runtime on unsupported sizes; M1/M2 keep MetalFX).
    if h.gpu_family >= 9
        && h.redstone_installed
        && entries.get("HAYT_METALFX_FG").is_some_and(|e| {
            e.value.trim() == "1"
                && matches!(
                    e.source,
                    ValueSource::CompiledDefault
                        | ValueSource::HardwarePolicy(_)
                        | ValueSource::Profile(_)
                )
        })
    {
        set(
            &mut entries,
            "HAYT_METALFX_FG",
            "redstone",
            ValueSource::HardwarePolicy("apple9+-redstone-default"),
        );
    }

    // Apple 7-8 (M1/M2) lack dedicated hardware mesh shaders: keep wire overlay
    // (9x mesh-shader redraws + 2 full-res targets) off for profile defaults unless
    // the user explicitly opted in via SettingsIni or ExplicitEnv.
    if h.gpu_family <= 8
        && entries.get("HAYT_WIRE_OVERLAY").is_some_and(|e| {
            e.value.trim() == "1"
                && matches!(
                    e.source,
                    ValueSource::CompiledDefault
                        | ValueSource::HardwarePolicy(_)
                        | ValueSource::Profile(_)
                )
        })
    {
        set(
            &mut entries,
            "HAYT_WIRE_OVERLAY",
            "0",
            ValueSource::HardwarePolicy("apple7-8-no-wire-overlay"),
        );
    }

    // Apple 7-8 (M1/M2) under `16gb-safe`: drop the finest mip level on plain sampled
    // 2D textures >= 1024 px (`HAYT_METAL_MIP_COPY_WHOLE=1` keeps copied textures whole).
    // Respects explicit user overrides (`HAYT_METAL_TEX_MIP_DROP=0`) and leaves `default`
    // and Apple 9+ profiles untouched.
    if profile_name == "16gb-safe"
        && h.gpu_family <= 8
        && entries.get("HAYT_METAL_TEX_MIP_DROP").is_none_or(|e| {
            matches!(
                e.source,
                ValueSource::CompiledDefault
                    | ValueSource::HardwarePolicy(_)
                    | ValueSource::Profile(_)
            )
        })
    {
        set(
            &mut entries,
            "HAYT_METAL_TEX_MIP_DROP",
            "1",
            ValueSource::HardwarePolicy("apple7-8-16gb-safe-mip-drop"),
        );
    }

    // 6. Coded Safety Fallbacks (never silent!)
    // macOS 26 startup divide-by-zero crash (#484): force HAYT_METAL_MTL4_COMPILER=0
    if h.macos_major == 26
        && entries
            .get("HAYT_METAL_MTL4_COMPILER")
            .is_some_and(|e| e.value != "0")
    {
        set(
            &mut entries,
            "HAYT_METAL_MTL4_COMPILER",
            "0",
            ValueSource::Fallback("macos26-mtl4-compiler-crash"),
        );
        diagnostics.push(Diagnostic {
            severity: DiagnosticSeverity::Warning,
            key: "HAYT_METAL_MTL4_COMPILER".to_owned(),
            message: "forced to 0 on macOS 26 to prevent Metal 4 pipeline compiler startup crash".to_owned(),
        });
    }

    // macOS < 26 lacks Metal 4 & MetalFX Frame Generation
    if h.macos_major < 26 {
        for key in ["HAYT_METALFX_FG", "HAYT_METAL4_CMD", "HAYT_MTL4_FX", "HAYT_METAL_NATIVE_LOD_BIAS"] {
            if entries.get(key).is_some_and(|e| e.value != "0") {
                set(&mut entries, key, "0", ValueSource::Fallback("macos-pre26-no-mtl4"));
                diagnostics.push(Diagnostic {
                    severity: DiagnosticSeverity::Warning,
                    key: key.to_owned(),
                    message: format!("disabled on macOS {} (requires macOS 26+)", h.macos_major),
                });
            }
        }
    }

    // Normalize HAYT_FG_PACING (even pacing for Redstone FG).
    if let Some(raw_pacing) = entries.get("HAYT_FG_PACING").map(|e| e.value.trim().to_ascii_lowercase()) {
        let norm = match raw_pacing.as_str() {
            "0" | "off" | "false" | "old" => "0",
            "1" | "on" | "true" | "auto" | "" => "1",
            _ => "1",
        };
        if norm != entries["HAYT_FG_PACING"].value {
            let src = entries["HAYT_FG_PACING"].source.clone();
            set(&mut entries, "HAYT_FG_PACING", norm, src);
        }
    }

    // Normalize HAYT_FG_MULTIPLIER (2, 3, 4, or auto) and clamp to 2 when Redstone is not active.
    if let Some(raw_mult) = entries.get("HAYT_FG_MULTIPLIER").map(|e| e.value.clone()) {
        let trimmed = raw_mult.trim();
        let stripped = trimmed.strip_suffix(['x', 'X']).unwrap_or(trimmed);
        let src = entries["HAYT_FG_MULTIPLIER"].source.clone();
        let norm = match stripped {
            "2" | "" => "2",
            "3" => "3",
            "4" => "4",
            s if s.eq_ignore_ascii_case("auto") => "auto",
            _ => {
                set(
                    &mut entries,
                    "HAYT_FG_MULTIPLIER",
                    "2",
                    ValueSource::Fallback("invalid-fg-multiplier"),
                );
                diagnostics.push(Diagnostic {
                    severity: DiagnosticSeverity::Warning,
                    key: "HAYT_FG_MULTIPLIER".to_owned(),
                    message: format!(
                        "invalid HAYT_FG_MULTIPLIER '{trimmed}' (expected 2, 3, 4, or auto); fell back to 2"
                    ),
                });
                "2"
            }
        };
        if matches!(norm, "2" | "3" | "4" | "auto") && norm != raw_mult && !matches!(entries["HAYT_FG_MULTIPLIER"].source, ValueSource::Fallback(_)) {
            set(&mut entries, "HAYT_FG_MULTIPLIER", norm, src);
        }
    }
    let fg_is_redstone = entries
        .get("HAYT_METALFX_FG")
        .is_some_and(|e| e.value.trim().eq_ignore_ascii_case("redstone"));
    if !fg_is_redstone
        && entries
            .get("HAYT_FG_MULTIPLIER")
            .is_some_and(|e| matches!(e.value.trim(), "3" | "4" | "auto"))
    {
        let prev = entries["HAYT_FG_MULTIPLIER"].value.clone();
        set(
            &mut entries,
            "HAYT_FG_MULTIPLIER",
            "2",
            ValueSource::Fallback("fg-multiplier-requires-redstone"),
        );
        diagnostics.push(Diagnostic {
            severity: DiagnosticSeverity::Warning,
            key: "HAYT_FG_MULTIPLIER".to_owned(),
            message: format!(
                "HAYT_FG_MULTIPLIER={prev} requires AMD Redstone FG; clamped to 2"
            ),
        });
    }

    // Normalize HAYT_FPS_CAP (player-facing target FPS cap) and coordinate frame generation automatically
    // so users never have to compute native-vs-generated frame-rate math by hand.
    // `uncapped` lifts the title's own 30 FPS default limit up to 240 FPS while keeping physics/driving speed
    // normal; `0` / `off` / `default` leaves the title's own limit (or a hardware policy limit) untouched.
    let mut normalized_fps_cap: u32 = 0;
    let mut uncapped_fps = false;
    if let Some(raw_cap) = entries.get("HAYT_FPS_CAP").map(|e| e.value.clone()) {
        let trimmed = raw_cap.trim();
        let lower = trimmed.to_ascii_lowercase();
        let src = entries["HAYT_FPS_CAP"].source.clone();
        if matches!(lower.as_str(), "" | "0" | "off" | "none" | "false" | "default") {
            if raw_cap != "0" {
                set(&mut entries, "HAYT_FPS_CAP", "0", src);
            }
        } else if lower == "uncapped" {
            uncapped_fps = true;
            if raw_cap != "uncapped" {
                set(&mut entries, "HAYT_FPS_CAP", "uncapped", src);
            }
        } else if let Ok(v) = trimmed.parse::<u32>()
            && (10..=240).contains(&v)
        {
            normalized_fps_cap = v;
            let norm = v.to_string();
            if norm != raw_cap {
                set(&mut entries, "HAYT_FPS_CAP", &norm, src);
            }
        } else {
            set(
                &mut entries,
                "HAYT_FPS_CAP",
                "0",
                ValueSource::Fallback("invalid-fps-cap"),
            );
            diagnostics.push(Diagnostic {
                severity: DiagnosticSeverity::Warning,
                key: "HAYT_FPS_CAP".to_owned(),
                message: format!(
                    "invalid HAYT_FPS_CAP '{trimmed}' (expected 10..=240, uncapped, or 0/off); fell back to 0"
                ),
            });
        }
    }

    if uncapped_fps {
        let explicit_frame_rate = entries.get("HAYT_FRAME_RATE").is_some_and(|e| {
            matches!(e.source, ValueSource::ExplicitEnv)
                && !e.value.trim().is_empty()
                && e.value.trim() != "0"
        });
        if explicit_frame_rate {
            diagnostics.push(Diagnostic {
                severity: DiagnosticSeverity::Warning,
                key: "HAYT_FPS_CAP".to_owned(),
                message: "explicit HAYT_FRAME_RATE takes precedence over HAYT_FPS_CAP".to_owned(),
            });
        } else {
            set(
                &mut entries,
                "HAYT_FRAME_RATE",
                "240",
                ValueSource::HardwarePolicy("fps-cap-uncapped"),
            );
        }
    } else if normalized_fps_cap > 0 {
        let explicit_frame_rate = entries.get("HAYT_FRAME_RATE").is_some_and(|e| {
            matches!(e.source, ValueSource::ExplicitEnv)
                && !e.value.trim().is_empty()
                && e.value.trim() != "0"
        });
        if explicit_frame_rate {
            diagnostics.push(Diagnostic {
                severity: DiagnosticSeverity::Warning,
                key: "HAYT_FPS_CAP".to_owned(),
                message: "explicit HAYT_FRAME_RATE takes precedence over HAYT_FPS_CAP".to_owned(),
            });
        } else {
            let fg_val = entries
                .get("HAYT_METALFX_FG")
                .map(|e| e.value.trim().to_ascii_lowercase())
                .unwrap_or_else(|| "0".to_owned());
            let fg_active = !fg_val.is_empty()
                && fg_val != "0"
                && fg_val != "off"
                && fg_val != "false";
            let fg_is_redstone_now = fg_val == "redstone";
            let fg_is_auto = fg_is_redstone_now
                && entries
                    .get("HAYT_FG_MULTIPLIER")
                    .is_some_and(|e| e.value.trim().eq_ignore_ascii_case("auto"));
            let req_mult: u32 = if !fg_active {
                1
            } else if fg_is_redstone_now {
                entries
                    .get("HAYT_FG_MULTIPLIER")
                    .and_then(|e| e.value.trim().parse::<u32>().ok())
                    .filter(|m| matches!(m, 2..=4))
                    .unwrap_or(2)
            } else {
                2
            };
            let eff_mult = (1..=req_mult)
                .rev()
                .find(|m| normalized_fps_cap / *m >= 30)
                .unwrap_or(1);
            let native_fps = (normalized_fps_cap + eff_mult / 2) / eff_mult;
            if fg_is_auto && normalized_fps_cap >= 60 {
                // Target-Hz adaptive FG adapts 1..3 made frames dynamically up to HAYT_FPS_CAP without forcing a 30 FPS limit.
            } else if fg_active && eff_mult == 1 {
                set(
                    &mut entries,
                    "HAYT_METALFX_FG",
                    "0",
                    ValueSource::HardwarePolicy("fps-cap-native-below-60"),
                );
                if entries
                    .get("HAYT_FG_MULTIPLIER")
                    .is_some_and(|e| matches!(e.value.trim(), "3" | "4" | "auto"))
                {
                    set(
                        &mut entries,
                        "HAYT_FG_MULTIPLIER",
                        "2",
                        ValueSource::HardwarePolicy("fps-cap-native-below-60"),
                    );
                }
                if entries
                    .get("HAYT_REDSTONE_NEURAL")
                    .is_some_and(|e| !e.value.trim().is_empty() && e.value.trim() != "0")
                {
                    set(
                        &mut entries,
                        "HAYT_REDSTONE_NEURAL",
                        "0",
                        ValueSource::HardwarePolicy("fps-cap-native-below-60"),
                    );
                }
                if entries
                    .get("HAYT_FG_EXTRAPOLATE")
                    .is_some_and(|e| !e.value.trim().is_empty() && e.value.trim() != "0")
                {
                    set(
                        &mut entries,
                        "HAYT_FG_EXTRAPOLATE",
                        "0",
                        ValueSource::HardwarePolicy("fps-cap-native-below-60"),
                    );
                }
                set(
                    &mut entries,
                    "HAYT_FRAME_RATE",
                    &normalized_fps_cap.to_string(),
                    ValueSource::HardwarePolicy("fps-cap-native"),
                );
            } else if fg_active && eff_mult >= 2 {
                if eff_mult < req_mult {
                    set(
                        &mut entries,
                        "HAYT_FG_MULTIPLIER",
                        &eff_mult.to_string(),
                        ValueSource::HardwarePolicy("fps-cap-fg-multiplier"),
                    );
                }
                set(
                    &mut entries,
                    "HAYT_FRAME_RATE",
                    &native_fps.to_string(),
                    ValueSource::HardwarePolicy("fps-cap-fg-paced"),
                );
            } else {
                set(
                    &mut entries,
                    "HAYT_FRAME_RATE",
                    &normalized_fps_cap.to_string(),
                    ValueSource::HardwarePolicy("fps-cap-native"),
                );
            }
        }
    }

    let fg_is_redstone = entries
        .get("HAYT_METALFX_FG")
        .is_some_and(|e| e.value.trim().eq_ignore_ascii_case("redstone"));

    // Normalize HAYT_REDSTONE_NEURAL (0=off, 1=on, 2=force, 3=worker) and clamp to 0 when Redstone is not active.
    if let Some(raw_ane) = entries.get("HAYT_REDSTONE_NEURAL").map(|e| e.value.clone()) {
        let trimmed = raw_ane.trim();
        let src = entries["HAYT_REDSTONE_NEURAL"].source.clone();
        let norm = match trimmed.to_ascii_lowercase().as_str() {
            "" | "0" | "off" | "false" => "0",
            "1" | "on" | "true" => "1",
            "2" | "force" => "2",
            "3" | "worker" => "3",
            _ => {
                set(
                    &mut entries,
                    "HAYT_REDSTONE_NEURAL",
                    "0",
                    ValueSource::Fallback("invalid-fg-ane"),
                );
                diagnostics.push(Diagnostic {
                    severity: DiagnosticSeverity::Warning,
                    key: "HAYT_REDSTONE_NEURAL".to_owned(),
                    message: format!(
                        "invalid HAYT_REDSTONE_NEURAL '{trimmed}' (expected off, on, force, or worker); fell back to 0"
                    ),
                });
                "0"
            }
        };
        if norm != raw_ane && !matches!(entries["HAYT_REDSTONE_NEURAL"].source, ValueSource::Fallback(_)) {
            set(&mut entries, "HAYT_REDSTONE_NEURAL", norm, src);
        }
    }
    // Profile/policy-level ANE offload is only enabled on Apple 9+ when Redstone FG
    // is active; explicit user overrides still go through normal validation below.
    if (!fg_is_redstone || h.gpu_family <= 8)
        && entries.get("HAYT_REDSTONE_NEURAL").is_some_and(|e| {
            e.value.trim() != "0"
                && matches!(
                    e.source,
                    ValueSource::CompiledDefault
                        | ValueSource::HardwarePolicy(_)
                        | ValueSource::Profile(_)
                )
        })
    {
        set(
            &mut entries,
            "HAYT_REDSTONE_NEURAL",
            "0",
            ValueSource::HardwarePolicy("fg-ane-requires-redstone-apple9"),
        );
    }
    if !fg_is_redstone
        && entries
            .get("HAYT_REDSTONE_NEURAL")
            .is_some_and(|e| e.value.trim() != "0")
    {
        let prev = entries["HAYT_REDSTONE_NEURAL"].value.clone();
        set(
            &mut entries,
            "HAYT_REDSTONE_NEURAL",
            "0",
            ValueSource::Fallback("fg-ane-requires-redstone"),
        );
        diagnostics.push(Diagnostic {
            severity: DiagnosticSeverity::Warning,
            key: "HAYT_REDSTONE_NEURAL".to_owned(),
            message: format!(
                "HAYT_REDSTONE_NEURAL={prev} requires AMD Redstone FG; clamped to 0"
            ),
        });
    }

    // Normalize HAYT_FG_EXTRAPOLATE (0=off, 1=on) and clamp to 0 when Redstone is not active.
    if let Some(raw_extrap) = entries.get("HAYT_FG_EXTRAPOLATE").map(|e| e.value.clone()) {
        let trimmed = raw_extrap.trim();
        let src = entries["HAYT_FG_EXTRAPOLATE"].source.clone();
        let norm = match trimmed.to_ascii_lowercase().as_str() {
            "" | "0" | "off" | "false" | "no" => "0",
            "1" | "on" | "true" | "yes" => "1",
            _ => {
                set(
                    &mut entries,
                    "HAYT_FG_EXTRAPOLATE",
                    "0",
                    ValueSource::Fallback("invalid-fg-extrapolate"),
                );
                diagnostics.push(Diagnostic {
                    severity: DiagnosticSeverity::Warning,
                    key: "HAYT_FG_EXTRAPOLATE".to_owned(),
                    message: format!(
                        "invalid HAYT_FG_EXTRAPOLATE '{trimmed}' (expected on or off); fell back to 0"
                    ),
                });
                "0"
            }
        };
        if norm != raw_extrap
            && !matches!(
                entries["HAYT_FG_EXTRAPOLATE"].source,
                ValueSource::Fallback(_)
            )
        {
            set(&mut entries, "HAYT_FG_EXTRAPOLATE", norm, src);
        }
    }
    if !fg_is_redstone
        && entries
            .get("HAYT_FG_EXTRAPOLATE")
            .is_some_and(|e| e.value.trim() != "0")
    {
        let prev = entries["HAYT_FG_EXTRAPOLATE"].value.clone();
        set(
            &mut entries,
            "HAYT_FG_EXTRAPOLATE",
            "0",
            ValueSource::Fallback("fg-extrapolate-requires-redstone"),
        );
        diagnostics.push(Diagnostic {
            severity: DiagnosticSeverity::Warning,
            key: "HAYT_FG_EXTRAPOLATE".to_owned(),
            message: format!(
                "HAYT_FG_EXTRAPOLATE={prev} requires AMD Redstone FG; clamped to 0"
            ),
        });
    }

    // FSR 4 requested when not installed -> fall back to MetalFX temporal
    let fsr4_requested = entries
        .get("HAYT_UPSCALER")
        .is_some_and(|e| e.value.eq_ignore_ascii_case("fsr4"))
        || entries
            .get("HAYT_FSR4")
            .is_some_and(|e| !e.value.trim().is_empty() && e.value.trim() != "0");
    if fsr4_requested && (!h.fsr4_installed || (entries.get("HAYT_UPSCALER").is_some_and(|e| matches!(e.source, ValueSource::Profile(_))) && h.gpu_family <= 8)) {
        let (reason, msg) = if !h.fsr4_installed {
            ("fsr4-not-installed", "FSR 4 is not installed on this Mac; fell back to MetalFX temporal")
        } else {
            ("fsr4-apple7-8-fallback", "FSR 4 is slower than MetalFX temporal on Apple 7-8; fell back to MetalFX temporal")
        };
        set(
            &mut entries,
            "HAYT_UPSCALER",
            "metalfx",
            ValueSource::Fallback(reason),
        );
        set(
            &mut entries,
            "HAYT_FSR4",
            "0",
            ValueSource::Fallback(reason),
        );
        diagnostics.push(Diagnostic {
            severity: DiagnosticSeverity::Warning,
            key: "HAYT_UPSCALER".to_owned(),
            message: msg.to_owned(),
        });
    }

    // Detached residency sets require periodic requestResidency keepalive (250 ms) so macOS does not evict GPU pages.
    if entries
        .get("HAYT_METAL_RESIDENCY_DETACH")
        .is_some_and(|e| e.value != "0")
        && entries
            .get("HAYT_METAL_RESIDENCY_KEEP")
            .is_none_or(|e| e.value.trim().parse::<u32>().unwrap_or(0) <= 1)
    {
        set(
            &mut entries,
            "HAYT_METAL_RESIDENCY_KEEP",
            "250",
            ValueSource::Fallback("residency-detach-requires-keep"),
        );
        diagnostics.push(Diagnostic {
            severity: DiagnosticSeverity::Warning,
            key: "HAYT_METAL_RESIDENCY_KEEP".to_owned(),
            message: "forced to 250 ms when HAYT_METAL_RESIDENCY_DETACH=1 to keep detached residency sets alive".to_owned(),
        });
    }

    // Slots without a buffer view are left to the heap only where reads are not bounds-checked.
    if entries.get("HAYT_SLOT_NULLS").is_some_and(|e| e.value == "1")
        && entries.get("HAYT_METAL_BOUNDS").is_none_or(|e| e.value.trim() != "0")
    {
        set(&mut entries, "HAYT_SLOT_NULLS", "0", ValueSource::Fallback("slot-nulls-need-no-bounds"));
        diagnostics.push(Diagnostic {
            severity: DiagnosticSeverity::Warning,
            key: "HAYT_SLOT_NULLS".to_owned(),
            message: "turned off: it needs HAYT_METAL_BOUNDS=0".to_owned(),
        });
    }

    // Apple 7/8 safety: warn if user explicitly disabled converter bounds checks
    // without pairing HAYT_METAL_NULL_GUARD=1 and the built-in selective keep-list.
    if h.gpu_family <= 8
        && entries
            .get("HAYT_METAL_BOUNDS")
            .is_some_and(|e| e.value == "0")
    {
        let null_guard_on = entries
            .get("HAYT_METAL_NULL_GUARD")
            .is_some_and(|e| e.value.trim() == "1");
        let air_bounds_disabled = entries.get("HAYT_AIR_BOUNDS_FOR").is_some_and(|e| {
            let v = e.value.trim();
            v == "0" || v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("false")
        });
        if !null_guard_on || air_bounds_disabled {
            diagnostics.push(Diagnostic {
                severity: DiagnosticSeverity::Warning,
                key: "HAYT_METAL_BOUNDS".to_owned(),
                message: "HAYT_METAL_BOUNDS=0 on Apple family 7/8 (M1/M2) risks GPU hangs; recommended 1".to_owned(),
            });
        }
    }

    // Compute deterministic 8-char blake3 intent & effective fingerprints
    let intent_hash = compute_hash(&entries, |e| e.category == SettingCategory::UserIntent);
    let effective_hash = compute_hash(&entries, |e| !e.value.is_empty());

    ResolvedConfig {
        profile_name,
        host: input.host.clone(),
        safe_mode: input.safe_mode,
        entries,
        diagnostics,
        intent_hash,
        effective_hash,
    }
}

fn compute_hash(
    entries: &BTreeMap<String, ResolvedEntry>,
    pred: impl Fn(&ResolvedEntry) -> bool,
) -> String {
    let mut h = blake3::Hasher::new();
    for (k, e) in entries {
        if pred(e) {
            h.update(k.as_bytes());
            h.update(b"=");
            h.update(e.value.as_bytes());
            h.update(b"\n");
        }
    }
    h.finalize().to_hex()[..8].to_owned()
}

fn nearest_key<'a>(needle: &str, candidates: &BTreeSet<&'a str>) -> Option<&'a str> {
    let mut best: Option<(&'a str, usize)> = None;
    for &cand in candidates {
        let d = levenshtein(needle, cand);
        if d <= 3 && best.is_none_or(|(_, bd)| d < bd) {
            best = Some((cand, d));
        }
    }
    best.map(|(k, _)| k)
}

fn levenshtein(a: &str, b: &str) -> usize {
    let ab: Vec<char> = a.chars().collect();
    let bb: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=bb.len()).collect();
    let mut curr = vec![0; bb.len() + 1];
    for (i, &ca) in ab.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &cb) in bb.iter().enumerate() {
            let cost = usize::from(ca != cb);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[bb.len()]
}

/// Resolve the current process's effective configuration for runtime manifest logging.
pub fn resolve_from_process(repo_root: Option<&Path>) -> ResolvedConfig {
    let explicit_env = collect_process_env();
    let profile_name = explicit_env.get("HAYT_PROFILE").cloned();
    let profile_file = match (repo_root, profile_name.as_deref()) {
        (Some(root), Some(name)) if !name.is_empty() => load_profile(root, name).ok(),
        _ => None,
    };
    let mut host = match repo_root {
        Some(root) => HostCaps::detect(root, None),
        None => HostCaps::default(),
    };
    if let Some(spec) = explicit_env
        .get("HAYT_HOST_CAPS")
        .map(String::as_str)
        .filter(|s| !s.trim().is_empty())
        && let Ok(parsed) = HostCaps::parse_override(spec, &host)
    {
        host = parsed;
    }
    resolve(&ResolveInput {
        host,
        profile_name,
        profile_file,
        settings_ini: BTreeMap::new(),
        explicit_env,
        allow_unknown: BTreeSet::new(),
        ..Default::default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_env_beats_the_apple_11_policies() {
        let resolved = resolve(&ResolveInput {
            host: HostCaps { gpu_family: 11, macos_major: 27, ..HostCaps::default() },
            explicit_env: [("HAYT_AGX_FAST_VALU", "1"), ("HAYT_METAL_FWD_PROGRESS", "0")]
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .into_iter()
                .collect(),
            ..Default::default()
        });
        assert_eq!(resolved.get("HAYT_AGX_FAST_VALU"), "1");
        assert_eq!(resolved.get("HAYT_METAL_FWD_PROGRESS"), "0");
    }

    #[test]
    fn exhaustive_host_caps_safety_matrix() {
        for gpu_family in [7u32, 8, 9, 10, 11] {
            for ram_gb in [16u32, 24, 32, 36, 64] {
                for macos_major in [15u32, 26, 27] {
                    for runtime in [
                        WineRuntime::Arm64CrossArch,
                        WineRuntime::Arm64Fex,
                        WineRuntime::Arm64Mast,
                    ] {
                        let resolved = resolve(&ResolveInput {
                            host: HostCaps {
                                gpu_family,
                                ram_gb,
                                macos_major,
                                runtime,
                                fsr4_installed: false,
                                redstone_installed: false,
                                form_factor: FormFactor::Unknown,
                                fanless: false,
                                chip_tier: ChipTier::Unknown,
                                working_set_mb: None,
                            },
                            ..Default::default()
                        });

                        // Invariant 1: macOS 26 never enables MTL4_COMPILER
                        if macos_major == 26 {
                            assert_eq!(resolved.get("HAYT_METAL_MTL4_COMPILER"), "0");
                            assert!(resolved.fallback_count() >= 1);
                        }
                        // Invariant 2: macOS < 26 disables Metal 4 & FG
                        if macos_major < 26 {
                            assert_eq!(resolved.get("HAYT_METALFX_FG"), "0");
                            assert_eq!(resolved.get("HAYT_METAL4_CMD"), "0");
                            assert_eq!(resolved.get("HAYT_MTL4_FX"), "0");
                        }
                        // Invariant 3: Apple 7/8 always keep converter bounds/yield & disable native atomics and TLAS refit
                        if gpu_family <= 8 {
                            assert_eq!(resolved.get("HAYT_METAL_BOUNDS"), "1");
                            assert_eq!(resolved.get("HAYT_METAL_IR_YIELD"), "1");
                            assert_eq!(resolved.get("HAYT_NATIVE_ATOMICS"), "0");
                            assert_eq!(resolved.get("HAYT_HAIR_ORDER"), "1");
                            assert_eq!(resolved.get("HAYT_METAL_RT_TOP_REFIT"), "0");
                            assert_eq!(resolved.get("HAYT_MTL4_CLAMP_BARRIER"), "0");
                            assert_eq!(resolved.get("HAYT_METAL_DIRECT_INDIRECT_COMPUTE"), "0");
                            assert_eq!(resolved.get("HAYT_METAL_NATIVE_LOD_BIAS"), "0");
                            assert_eq!(resolved.get("HAYT_FSR4_KERNELS"), "port");
                        } else {
                            assert_eq!(resolved.get("HAYT_METAL_RT_TOP_REFIT"), "12");
                            assert_eq!(resolved.get("HAYT_HAIR_ORDER"), "0");
                        }
                        // Invariant 3b: one made picture on every chip; two are a choice (less delay between controller and screen)
                        assert_eq!(resolved.get("HAYT_METALFX_FG_FACTOR"), "2");
                        // Invariant 3c: raindrops are handled on every family
                        assert_eq!(resolved.get("HAYT_METALFX_DROPS"), "1");
                        // Invariant 4: Apple 9 keeps the Apple-10-only eviction off by default (#551) and draws smooth wires
                        if gpu_family == 9 {
                            assert_eq!(resolved.get("HAYT_NATIVE_ATOMICS"), "1");
                            assert_eq!(resolved.get("HAYT_FSR4_KERNELS"), "hayt");
                            assert_eq!(resolved.get("HAYT_METALFX_FG_SETTLE"), "1");
                            assert_eq!(resolved.get("HAYT_METALFX_FG_SPACING"), "auto");
                            assert_eq!(resolved.get("HAYT_METALFX_FG_FLOW_DIV"), "4");
                            assert_eq!(resolved.get("HAYT_MTL4_CLAMP_BARRIER"), "1");
                            assert_eq!(resolved.get("HAYT_METAL_DIRECT_INDIRECT_COMPUTE"), "3");
                            assert_eq!(
                                resolved.get("HAYT_METAL_NATIVE_LOD_BIAS"),
                                if macos_major >= 26 { "1" } else { "0" }
                            );
                            assert_eq!(resolved.get("HAYT_METAL_TARGET_EVICT_ANY"), "0");
                            assert_eq!(resolved.get("HAYT_WIRE_OVERLAY"), "1");
                            assert_eq!(resolved.get("HAYT_WIRE_OVERLAY_ONCE"), "1");
                            assert_eq!(resolved.get("HAYT_WIRE_OVERLAY_SPREAD"), "1");
                            assert_eq!(resolved.get("HAYT_WIRE_OVERLAY_SMOOTH"), "1");
                            assert_eq!(resolved.get("HAYT_WIRE_OVERLAY_KNEE"), "4");
                            assert_eq!(resolved.get("HAYT_WIRE_OVERLAY_EDGE"), "1");
                            assert_eq!(resolved.get("HAYT_METAL_RAY_START"), "1");
                        } else {
                            assert_eq!(resolved.get("HAYT_METAL_RAY_START"), "0");
                            assert_eq!(resolved.get("HAYT_WIRE_OVERLAY_SMOOTH"), "0");
                            assert_eq!(resolved.get("HAYT_WIRE_OVERLAY_KNEE"), "1");
                            assert_eq!(resolved.get("HAYT_WIRE_OVERLAY_EDGE"), "0");
                        }
                        // Invariant 4b: the lighter shaders are on for Apple 9 alone
                        for key in ["HAYT_TYPED_ONE", "HAYT_SLOT_NULLS", "HAYT_CUBE_DIRECT", "HAYT_SHADER_BITS", "HAYT_OWN_LIGHTS"] {
                            assert_eq!(resolved.get(key), if gpu_family == 9 { "1" } else { "" }, "{key}");
                        }
                        // Invariant 5: Apple 10 gets Apple-10-proven defaults
                        if gpu_family >= 10 {
                            assert_eq!(resolved.get("HAYT_NATIVE_F16"), "1");
                            assert_eq!(resolved.get("HAYT_MTL4_CLAMP_BARRIER"), "1");
                            assert_eq!(resolved.get("HAYT_METAL_DIRECT_INDIRECT_COMPUTE"), "3");
                            assert_eq!(
                                resolved.get("HAYT_METAL_NATIVE_LOD_BIAS"),
                                if macos_major >= 26 { "1" } else { "0" }
                            );
                            assert_eq!(resolved.get("HAYT_METALFX_FG_SPACING"), "1");
                            assert_eq!(resolved.get("HAYT_METAL_PRESENT_FILTER"), "metalfx");
                        }
                        // Invariant 5b: the float rewrites need a GPU that drops denormals, forward progress one that has it
                        assert_eq!(resolved.get("HAYT_AGX_FAST_VALU"), if matches!(gpu_family, 9 | 10) { "1" } else { "0" });
                        assert_eq!(
                            resolved.get("HAYT_METAL_FWD_PROGRESS"),
                            if matches!(gpu_family, 9 | 10) && macos_major >= 27 { "0" } else { "2" }
                        );
                        // Invariant 6: <=24 GB Macs get governor + lean/spilled shaders; <=16 GB also gets tight heap caps
                        if ram_gb <= 24 {
                            assert_eq!(resolved.get("HAYT_METAL_GOVERNOR"), "1");
                            assert_eq!(resolved.get("HAYT_LEAN_SHADERS"), "1");
                            assert_eq!(resolved.get("HAYT_SPILL_SHADERS"), "1");
                        } else {
                            assert_eq!(resolved.get("HAYT_LEAN_SHADERS"), "0");
                            assert_eq!(resolved.get("HAYT_SPILL_SHADERS"), "0");
                        }
                        if ram_gb <= 16 {
                            assert_eq!(resolved.get("HAYT_METAL_BUF_HEAP_MB"), "64");
                            assert_eq!(resolved.get("HAYT_METAL_KEPT_MIPS_MB"), "320");
                            assert_eq!(resolved.get("HAYT_DSTORAGE_MEMCACHE"), "0");
                            assert_eq!(resolved.get("HAYT_DSTORAGE_MEMCACHE_ZLIB"), "0");
                            assert_eq!(resolved.get("HAYT_DSTORAGE_MEMCACHE_MB"), "0");
                            assert_eq!(resolved.get("HAYT_DSTORAGE_MEMCACHE_ZLIB_MB"), "0");
                        }
                        assert_eq!(resolved.get("HAYT_METAL_LAZY_STEP_MB"), "4");
                        // Invariant 7: 32+ GB Macs get 64 MiB texture heaps; kept-mip ceiling scales by RAM tier
                        if ram_gb >= 48 {
                            assert_eq!(resolved.get("HAYT_METAL_TEX_HEAP_MB"), "64");
                            assert_eq!(resolved.get("HAYT_METAL_KEPT_MIPS_MB"), "4096");
                            assert_eq!(resolved.get("HAYT_DSTORAGE_MEMCACHE"), "1");
                            assert_eq!(resolved.get("HAYT_DSTORAGE_MEMCACHE_ZLIB"), "1");
                            assert_eq!(resolved.get("HAYT_DSTORAGE_MEMCACHE_MB"), "4096");
                            assert_eq!(resolved.get("HAYT_DSTORAGE_MEMCACHE_ZLIB_MB"), "1024");
                        } else if ram_gb >= 32 {
                            assert_eq!(resolved.get("HAYT_METAL_TEX_HEAP_MB"), "64");
                            assert_eq!(resolved.get("HAYT_METAL_KEPT_MIPS_MB"), "2048");
                            assert_eq!(resolved.get("HAYT_DSTORAGE_MEMCACHE"), "1");
                            assert_eq!(resolved.get("HAYT_DSTORAGE_MEMCACHE_ZLIB"), "1");
                            assert_eq!(resolved.get("HAYT_DSTORAGE_MEMCACHE_MB"), "1024");
                            assert_eq!(resolved.get("HAYT_DSTORAGE_MEMCACHE_ZLIB_MB"), "512");
                        } else if ram_gb > 16 {
                            assert_eq!(resolved.get("HAYT_METAL_BUF_HEAP_MB"), "128");
                            assert_eq!(resolved.get("HAYT_METAL_KEPT_MIPS_MB"), "512");
                            assert_eq!(resolved.get("HAYT_DSTORAGE_MEMCACHE"), "1");
                            assert_eq!(resolved.get("HAYT_DSTORAGE_MEMCACHE_ZLIB"), "1");
                            assert_eq!(resolved.get("HAYT_DSTORAGE_MEMCACHE_MB"), "512");
                        }
                        // Spare memory raises that ceiling where the fixed one is small (from 32 GB on it is as high) and there can be some
                        assert_eq!(
                            resolved.get("HAYT_METAL_KEPT_MIPS_MOST_MB"),
                            if (17..32).contains(&ram_gb) { "2048" } else { "0" }
                        );
                        assert_eq!(resolved.get("HAYT_RT_ROOM"), if ram_gb >= 24 { "1" } else { "0" });
                        // Invariant 7b: streamed memory in 2 MiB steps everywhere; 36+ GB keeps more of them empty
                        assert_eq!(resolved.get("HAYT_ARENA_STEP_MB"), "2");
                        assert_eq!(resolved.get("HAYT_ARENA_KEEP_MB"), if ram_gb >= 36 { "256" } else { "128" });
                        // Invariant 8: RAY_EMPTY_PROGRAMS is never enabled by default
                        assert_eq!(resolved.get("HAYT_RAY_EMPTY_PROGRAMS"), "");
                        // Invariant 9: ARM64 audio pacing is always active
                        assert_eq!(resolved.get("HAYT_SLEEP_DIRECT"), "audio");
                        assert_eq!(resolved.get("HAYT_AUDIO_CUSHION_MS"), "20");
                        // Invariant 10: Detached residency always keeps periodic residency keepalive >= 250 ms
                        if resolved.get("HAYT_METAL_RESIDENCY_DETACH") != "0" {
                            assert!(resolved.get("HAYT_METAL_RESIDENCY_KEEP").parse::<u32>().unwrap_or(0) >= 250);
                        }
                        // Invariant 11: Hashes are deterministic 8-char hex
                        assert_eq!(resolved.intent_hash.len(), 8);
                        assert_eq!(resolved.effective_hash.len(), 8);
                        // Invariant 12: Core MetalFX + streaming/descriptor baseline defaults are active
                        assert_eq!(resolved.get("HAYT_FIDELITYFX_METALFX"), "temporal");
                        assert_eq!(resolved.get("HAYT_MIPS_ON_CARD"), "1");
                        assert_eq!(resolved.get("HAYT_PAGER_ARENA"), "1");
                        assert_eq!(resolved.get("HAYT_VIEW_INLINE"), "all");
                        assert_eq!(resolved.get("HAYT_SETTINGS_MENU"), "1");
                        assert_eq!(resolved.get("HAYT_METAL_SHADOW_REFRESH"), "shown");
                        assert_eq!(resolved.get("HAYT_METAL_SHARED_PSO"), "1");
                        assert_eq!(
                            resolved.get("HAYT_THREAD_PRIORITY_CAP"),
                            if runtime == WineRuntime::Arm64Mast { "0" } else { "1" }
                        );
                        assert_eq!(resolved.get("HAYT_METAL_RECORD_QOS"), "1");
                        assert_eq!(resolved.get("HAYT_PIN_TABLES"), "1");
                        assert_eq!(
                            resolved.get("HAYT_METAL_PUMP_WRAP_CACHE"),
                            if runtime == WineRuntime::Arm64Mast { "1" } else { "0" }
                        );
                        // Invariant 13: Promoted Batch 1 & 2 defaults are active everywhere
                        for key in [
                            "HAYT_MAKEUP_FIX",
                            "HAYT_CUBE_ARRAYS",
                            "HAYT_RAY_OWN_LANES",
                            "HAYT_WATER_XOR",
                            "HAYT_FSR4_PREPARE",
                            "HAYT_NO_READ_AHEAD",
                            "HAYT_FAST_LOAD",
                            "HAYT_CULL_AREA_FIX",
                            "HAYT_MIXER_MATH",
                            "HAYT_MIXER_DIRECT",
                            "HAYT_BONE_MATRICES",
                            "HAYT_HIDDEN_CHECK",
                            "HAYT_PATH_TABLE",
                            "HAYT_METAL_SMALL_ATOMICS",
                            "HAYT_WAIT_EVENTS",
                            "HAYT_TEXTURE_RECORDS",
                            "HAYT_STALE_JOBS",
                            "HAYT_EMPTY_READS",
                            "HAYT_TITLE_GUARDS",
                            "HAYT_INSTANCE_LIST_GUARD",
                            "HAYT_EARLY_SUBMIT",
                            "HAYT_METAL_OCCLUSION",
                            "HAYT_CHARACTER_GRAPH",
                            "HAYT_METAL_TILE_KINDS",
                            "HAYT_SUPEROPT",
                            "HAYT_LDS_WAITS",
                            "HAYT_COUNTED_LOOPS",
                            "HAYT_NO_LOOP_DISCARD",
                            "HAYT_MEET_TOGETHER",
                            "HAYT_FIRST_LANE",
                            "HAYT_TYPED_FUSE",
                        ] {
                            assert_eq!(resolved.get(key), "1", "expected {key}=1 by default");
                        }
                        // Invariant 14: RAM-tiered idle reclamation & Series S pool fitting
                        assert_eq!(
                            resolved.get("HAYT_IDLE_TEXTURE_MEMORY"),
                            if ram_gb <= 24 { "30" } else { "60" }
                        );
                        assert_eq!(resolved.get("HAYT_METAL_STAGING_FIT"), if ram_gb < 36 { "1" } else { "0" });
                        assert_eq!(resolved.get("HAYT_METAL_HEAP_COMPACT"), if ram_gb <= 24 { "1" } else { "0" });
                        assert_eq!(
                            resolved.get("HAYT_LOAD_AHEAD"),
                            match ram_gb {
                                16 => "0",
                                24 => "2",
                                _ => "4",
                            }
                        );
                        assert_eq!(resolved.get("HAYT_SERIES_S_POOLS"), "fit");
                        // Invariant 14b: Direct textures default on for Apple 10+ <=24 GB
                        assert_eq!(
                            resolved.get("HAYT_DIRECT_TEXTURES"),
                            if gpu_family >= 10 && ram_gb <= 24 { "1" } else { "0" }
                        );
                        // Invariant 15: Opt-in experiments stay off by default
                        for key in [
                            "HAYT_PRO_LOOK",
                            "HAYT_FULL_REFLECTIONS",
                            "HAYT_METALFX_FG_SHADOWS",
                            "HAYT_FIRST_LEVEL",
                            "HAYT_METAL_TILE_SURVEY",
                        ] {
                            assert_eq!(resolved.get(key), "0", "expected {key}=0 by default");
                        }
                        // Invariant 16: the Pro look's fog raise stays off unless the Pro look is on
                        assert_eq!(resolved.get("HAYT_PRO_LOOK_FOG"), "0");
                    }
                }
            }
        }
    }

    #[test]
    fn promoted_ram_and_series_s_policies_respect_overrides() {
        let host = HostCaps {
            gpu_family: 9,
            ram_gb: 64,
            macos_major: 27,
            runtime: WineRuntime::Arm64Mast,
            fsr4_installed: false,
            redstone_installed: false,
            form_factor: FormFactor::Unknown,
            fanless: false,
            chip_tier: ChipTier::Unknown,
            working_set_mb: None,
        };
        // Series X leaves HAYT_SERIES_S_POOLS empty and uses 60s idle reclaim on 64 GB
        let mut sx_env = BTreeMap::new();
        sx_env.insert("HAYT_CONSOLE".to_owned(), "series-x".to_owned());
        let sx = resolve(&ResolveInput {
            host: host.clone(),
            explicit_env: sx_env,
            ..Default::default()
        });
        assert_eq!(sx.get("HAYT_SERIES_S_POOLS"), "");
        assert_eq!(sx.get("HAYT_IDLE_TEXTURE_MEMORY"), "60");

        // Explicit overrides win on both Series S pools and idle memory reclaim
        let mut ov_env = BTreeMap::new();
        ov_env.insert("HAYT_CONSOLE".to_owned(), "series-s".to_owned());
        ov_env.insert("HAYT_SERIES_S_POOLS".to_owned(), "0".to_owned());
        ov_env.insert("HAYT_IDLE_TEXTURE_MEMORY".to_owned(), "0".to_owned());
        ov_env.insert("HAYT_METAL_HEAP_COMPACT".to_owned(), "0".to_owned());
        ov_env.insert("HAYT_METAL_LAZY_STEP_MB".to_owned(), "8".to_owned());
        let ov = resolve(&ResolveInput {
            host: HostCaps { ram_gb: 16, ..host },
            explicit_env: ov_env,
            ..Default::default()
        });
        assert_eq!(ov.get("HAYT_SERIES_S_POOLS"), "0");
        assert_eq!(ov.get("HAYT_IDLE_TEXTURE_MEMORY"), "0");
        assert_eq!(ov.get("HAYT_METAL_HEAP_COMPACT"), "0", "the environment turns it off");
        assert_eq!(ov.get("HAYT_METAL_LAZY_STEP_MB"), "8");

        // HAYT_METALFX_FG_FACTOR=3 asks for two made pictures
        let fg3 = resolve(&ResolveInput {
            host: host.clone(),
            explicit_env: BTreeMap::from([("HAYT_METALFX_FG_FACTOR".to_owned(), "3".to_owned())]),
            ..Default::default()
        });
        assert_eq!(fg3.get("HAYT_METALFX_FG_FACTOR"), "3");

        // Direct textures default on for Apple 10 <=24 GB, and respect explicit override
        let a10_16 = resolve(&ResolveInput {
            host: HostCaps { gpu_family: 10, ram_gb: 16, ..host.clone() },
            ..Default::default()
        });
        assert_eq!(a10_16.get("HAYT_DIRECT_TEXTURES"), "1");
        assert_eq!(
            a10_16.entries["HAYT_DIRECT_TEXTURES"].source,
            ValueSource::HardwarePolicy("apple10-16gb-direct-textures")
        );

        let a10_24 = resolve(&ResolveInput {
            host: HostCaps { gpu_family: 10, ram_gb: 24, ..host.clone() },
            ..Default::default()
        });
        assert_eq!(a10_24.get("HAYT_DIRECT_TEXTURES"), "1");
        assert_eq!(
            a10_24.entries["HAYT_DIRECT_TEXTURES"].source,
            ValueSource::HardwarePolicy("apple10-24gb-direct-textures")
        );
        assert_eq!(a10_24.get("HAYT_METAL_GOVERNOR"), "1");
        assert_eq!(a10_24.get("HAYT_LEAN_SHADERS"), "1");
        assert_eq!(a10_24.get("HAYT_SPILL_SHADERS"), "1");

        let a9_24 = resolve(&ResolveInput {
            host: HostCaps { gpu_family: 9, ram_gb: 24, ..host.clone() },
            ..Default::default()
        });
        assert_eq!(a9_24.get("HAYT_DIRECT_TEXTURES"), "0");
        assert_eq!(a9_24.get("HAYT_METAL_GOVERNOR"), "1");
        assert_eq!(a9_24.get("HAYT_LEAN_SHADERS"), "1");

        let mut dt_off = BTreeMap::new();
        dt_off.insert("HAYT_DIRECT_TEXTURES".to_owned(), "0".to_owned());
        let a10_16_off = resolve(&ResolveInput {
            host: HostCaps { gpu_family: 10, ram_gb: 16, ..host.clone() },
            explicit_env: dt_off,
            ..Default::default()
        });
        assert_eq!(a10_16_off.get("HAYT_DIRECT_TEXTURES"), "0");

        let a9_16 = resolve(&ResolveInput {
            host: HostCaps { gpu_family: 9, ram_gb: 16, ..host },
            ..Default::default()
        });
        assert_eq!(a9_16.get("HAYT_DIRECT_TEXTURES"), "0");
    }

    #[test]
    fn detached_residency_enforces_keepalive_and_host_caps_roundtrips() {
        let host = HostCaps {
            gpu_family: 9,
            ram_gb: 64,
            macos_major: 27,
            runtime: WineRuntime::Arm64CrossArch,
            fsr4_installed: true,
            redstone_installed: true,
            form_factor: FormFactor::Laptop,
            fanless: false,
            chip_tier: ChipTier::Unknown,
            working_set_mb: None,
        };
        let parsed = HostCaps::parse_override(&host.to_spec(), &HostCaps::default()).unwrap();
        assert_eq!(parsed, host);

        let mut env = BTreeMap::new();
        env.insert("HAYT_METAL_RESIDENCY_DETACH".to_owned(), "1".to_owned());
        env.insert("HAYT_METAL_RESIDENCY_KEEP".to_owned(), "0".to_owned());
        let resolved = resolve(&ResolveInput {
            host,
            explicit_env: env,
            ..Default::default()
        });
        assert_eq!(resolved.get("HAYT_METAL_RESIDENCY_KEEP"), "250");
        assert!(resolved.fallback_count() >= 1);
    }

    #[test]
    fn mast_runtime_parsing_and_manifest() {
        assert_eq!(WineRuntime::parse("mast").unwrap(), WineRuntime::Arm64Mast);
        assert_eq!(WineRuntime::parse("arm64-mast").unwrap(), WineRuntime::Arm64Mast);
        let host = HostCaps::parse_override("gpu=apple9,ram=64,macos=27,runtime=mast", &HostCaps::default()).unwrap();
        assert_eq!(host.runtime, WineRuntime::Arm64Mast);
        assert_eq!(host.summary(), "apple9/64g/macos27/arm64-mast");
        let resolved = resolve(&ResolveInput {
            host: host.clone(),
            ..Default::default()
        });
        assert_eq!(resolved.get("HAYT_ARM64_TRANSLATOR"), "mast");
        assert!(resolved.manifest_line().contains("arm64-mast"));
        assert_eq!(resolved.get("HAYT_THREAD_PRIORITY_CAP"), "0");
        assert_eq!(
            resolved.entries["HAYT_THREAD_PRIORITY_CAP"].source,
            ValueSource::HardwarePolicy("mast-thread-priority")
        );
        assert_eq!(resolved.get("HAYT_METAL_RECORD_QOS"), "1");
        assert_eq!(resolved.get("HAYT_PIN_TABLES"), "1");
        assert_eq!(resolved.get("HAYT_METAL_PUMP_WRAP_CACHE"), "1");
        assert_eq!(
            resolved.entries["HAYT_METAL_PUMP_WRAP_CACHE"].source,
            ValueSource::HardwarePolicy("mast-wrap-cache")
        );
        let mut explicit_env = BTreeMap::new();
        explicit_env.insert("HAYT_THREAD_PRIORITY_CAP".to_owned(), "1".to_owned());
        explicit_env.insert("HAYT_METAL_RECORD_QOS".to_owned(), "0".to_owned());
        explicit_env.insert("HAYT_PIN_TABLES".to_owned(), "0".to_owned());
        explicit_env.insert("HAYT_METAL_PUMP_WRAP_CACHE".to_owned(), "0".to_owned());
        let overridden = resolve(&ResolveInput {
            host,
            explicit_env,
            ..Default::default()
        });
        assert_eq!(overridden.get("HAYT_THREAD_PRIORITY_CAP"), "1");
        assert_eq!(
            overridden.entries["HAYT_THREAD_PRIORITY_CAP"].source,
            ValueSource::ExplicitEnv
        );
        assert_eq!(overridden.get("HAYT_METAL_RECORD_QOS"), "0");
        assert_eq!(
            overridden.entries["HAYT_METAL_RECORD_QOS"].source,
            ValueSource::ExplicitEnv
        );
        assert_eq!(overridden.get("HAYT_PIN_TABLES"), "0");
        assert_eq!(
            overridden.entries["HAYT_PIN_TABLES"].source,
            ValueSource::ExplicitEnv
        );
        assert_eq!(overridden.get("HAYT_METAL_PUMP_WRAP_CACHE"), "0");
        assert_eq!(
            overridden.entries["HAYT_METAL_PUMP_WRAP_CACHE"].source,
            ValueSource::ExplicitEnv
        );
    }

    #[test]
    fn memory_estimate_mentions_unpin_tables_when_tight_or_risky() {
        let host = HostCaps {
            gpu_family: 10,
            chip_tier: ChipTier::Base,
            fanless: true,
            ram_gb: 16,
            macos_major: 27,
            runtime: WineRuntime::Arm64Mast,
            fsr4_installed: true,
            ..Default::default()
        };
        let mut env_on = BTreeMap::new();
        env_on.insert("HAYT_CONSOLE".to_owned(), "series-x".to_owned());
        env_on.insert("HAYT_OUTPUT".to_owned(), "2560x1440".to_owned());
        env_on.insert("HAYT_METAL_TEX_MIP_DROP".to_owned(), "1".to_owned());
        let est_on = resolve(&ResolveInput {
            host: host.clone(),
            explicit_env: env_on.clone(),
            ..Default::default()
        })
        .memory_estimate();
        assert_ne!(est_on.status, FitStatus::Comfortable);
        assert!(
            est_on.advice.contains("HAYT_PIN_TABLES=0"),
            "expected unpin tip in advice, got: {}",
            est_on.advice
        );

        env_on.insert("HAYT_PIN_TABLES".to_owned(), "0".to_owned());
        let est_off = resolve(&ResolveInput {
            host,
            explicit_env: env_on,
            ..Default::default()
        })
        .memory_estimate();
        assert!(
            !est_off.advice.contains("HAYT_PIN_TABLES=0"),
            "expected no unpin tip when already disabled, got: {}",
            est_off.advice
        );
    }

    #[test]
    fn precedence_profile_settings_env_and_fallback() {
        let profile = ProfileFile {
            name: "seriesx-1440p-rt".to_owned(),
            intent: UserIntentProfile {
                console: Some("series-x".to_owned()),
                output: Some("2560x1440".to_owned()),
                frame_generation: Some(true),
                ..Default::default()
            },
            ..Default::default()
        };
        let mut settings_ini = BTreeMap::new();
        settings_ini.insert("frame_generation".to_owned(), "0".to_owned());

        // settings.ini overrides Profile
        let r1 = resolve(&ResolveInput {
            host: HostCaps::default(),
            profile_file: Some(profile.clone()),
            settings_ini: settings_ini.clone(),
            ..Default::default()
        });
        assert_eq!(r1.get("HAYT_METALFX_FG"), "0");
        assert_eq!(r1.entries["HAYT_METALFX_FG"].source, ValueSource::SettingsIni);

        // ExplicitEnv overrides settings.ini
        let mut env = BTreeMap::new();
        env.insert("HAYT_METALFX_FG".to_owned(), "1".to_owned());
        let r2 = resolve(&ResolveInput {
            host: HostCaps::default(),
            profile_file: Some(profile.clone()),
            settings_ini,
            explicit_env: env.clone(),
            ..Default::default()
        });
        assert_eq!(r2.get("HAYT_METALFX_FG"), "1");
        assert_eq!(r2.entries["HAYT_METALFX_FG"].source, ValueSource::ExplicitEnv);

        // Coded fallback overrides ExplicitEnv on macOS 15
        let r3 = resolve(&ResolveInput {
            host: HostCaps {
                macos_major: 15,
                ..HostCaps::default()
            },
            profile_file: Some(profile),
            explicit_env: env,
            ..Default::default()
        });
        assert_eq!(r3.get("HAYT_METALFX_FG"), "0");
        assert!(matches!(r3.entries["HAYT_METALFX_FG"].source, ValueSource::Fallback(_)));
    }

    #[test]
    fn unknown_var_typo_and_allow_var_escape_hatch() {
        let mut env = BTreeMap::new();
        env.insert("HAYT_OUTPT".to_owned(), "2560x1440".to_owned());
        let r = resolve(&ResolveInput {
            host: HostCaps::default(),
            explicit_env: env,
            ..Default::default()
        });
        assert!(r.has_conflicts());
        assert!(r.diagnostics[0].message.contains("HAYT_OUTPUT"));

        let mut env2 = BTreeMap::new();
        env2.insert("HAYT_MY_PR_EXPERIMENT".to_owned(), "1".to_owned());
        let mut allow = BTreeSet::new();
        allow.insert("HAYT_MY_PR_EXPERIMENT".to_owned());
        let r2 = resolve(&ResolveInput {
            host: HostCaps::default(),
            explicit_env: env2,
            allow_unknown: allow,
            ..Default::default()
        });
        assert!(!r2.has_conflicts());
        assert_eq!(r2.get("HAYT_MY_PR_EXPERIMENT"), "1");
    }

    #[test]
    fn rect_vertex_leaves_default_env_and_shader_bitmask_unchanged() {
        let base = resolve(&ResolveInput::default());
        assert!(
            !base.env_map().contains_key("HAYT_METAL_RECT_VERTEX"),
            "unset HAYT_METAL_RECT_VERTEX must not leak into default env_map"
        );
        let empty = resolve(&ResolveInput {
            explicit_env: BTreeMap::from([("HAYT_METAL_RECT_VERTEX".to_owned(), String::new())]),
            ..Default::default()
        });
        assert_eq!(base.shader_option_bitmask(), empty.shader_option_bitmask());
        let on = resolve(&ResolveInput {
            explicit_env: BTreeMap::from([("HAYT_METAL_RECT_VERTEX".to_owned(), "1".to_owned())]),
            ..Default::default()
        });
        assert_ne!(base.shader_option_bitmask(), on.shader_option_bitmask());
    }

    #[test]
    fn shader_option_bitmask_ignores_non_shader_settings() {
        let base = resolve(&ResolveInput::default());

        let mut non_shader_env = BTreeMap::new();
        non_shader_env.insert("HAYT_OUTPUT".to_owned(), "3840x2160".to_owned());
        non_shader_env.insert("HAYT_METAL_STATS".to_owned(), "1".to_owned());
        non_shader_env.insert("HAYT_SHADER_CAPTURE".to_owned(), "capture.bin".to_owned());
        let non_shader = resolve(&ResolveInput {
            explicit_env: non_shader_env,
            ..Default::default()
        });
        assert_eq!(base.get("HAYT_SHADER_CAPTURE"), "");
        assert_eq!(non_shader.get("HAYT_SHADER_CAPTURE"), "capture.bin");
        assert_eq!(base.shader_option_bitmask(), non_shader.shader_option_bitmask());

        let mut shader_env = BTreeMap::new();
        shader_env.insert("HAYT_SHADER_CLEAN_PASSES".to_owned(), "223".to_owned());
        let shader = resolve(&ResolveInput {
            explicit_env: shader_env,
            ..Default::default()
        });
        assert_ne!(base.shader_option_bitmask(), shader.shader_option_bitmask());
    }

    #[test]
    fn shader_option_bitmask_skips_unset_options() {
        let base = resolve(&ResolveInput::default());
        let mut h = blake3::Hasher::new();
        h.update(b"hayt-shader-opts-v1\0");
        for spec in REGISTRY.iter().filter(|s| s.affects_shader_cache && !base.get(s.key).is_empty()) {
            h.update(format!("{}={}\n", spec.key, base.get(spec.key)).as_bytes());
        }
        let only_set = u64::from_le_bytes(h.finalize().as_bytes()[..8].try_into().unwrap());
        assert_eq!(base.shader_option_bitmask(), only_set);

        let mut env = BTreeMap::new();
        env.insert("HAYT_MERGE_MESH_ROWS".to_owned(), "1".to_owned());
        let set = resolve(&ResolveInput { explicit_env: env, ..Default::default() });
        assert_ne!(base.shader_option_bitmask(), set.shader_option_bitmask());
    }

    #[test]
    fn cpu_profile_is_separate_from_run_profile() {
        let mut env = BTreeMap::new();
        env.insert("HAYT_PROFILE".to_owned(), "seriesx-1440p-rt".to_owned());
        env.insert("HAYT_CPU_PROFILE".to_owned(), "/tmp/cpu.txt".to_owned());
        let r = resolve(&ResolveInput {
            explicit_env: env,
            ..Default::default()
        });
        assert!(!r.has_conflicts());
        assert_eq!(r.get("HAYT_PROFILE"), "seriesx-1440p-rt");
        assert_eq!(r.get("HAYT_CPU_PROFILE"), "/tmp/cpu.txt");
    }

    #[test]
    fn ultrawide_and_launcher_switches_pass_strict_without_conflicts() {
        let mut seen = BTreeSet::new();
        for spec in REGISTRY {
            assert!(seen.insert(spec.key), "duplicate REGISTRY key: {}", spec.key);
        }
        let mut env = BTreeMap::new();
        env.insert("HAYT_ULTRAWIDE".to_owned(), "1".to_owned());
        env.insert("HAYT_OUTPUT".to_owned(), "3440x1440".to_owned());
        env.insert("HAYT_METAL_ASPECT_16_9".to_owned(), "0".to_owned());
        env.insert("HAYT_METAL_HUD_SCALE".to_owned(), "0.9".to_owned());
        env.insert("HAYT_DUALSENSE_ADAPTIVE".to_owned(), "1".to_owned());
        let r = resolve(&ResolveInput {
            host: HostCaps::default(),
            explicit_env: env,
            ..Default::default()
        });
        assert!(!r.has_conflicts(), "unexpected conflicts: {:?}", r.diagnostics);
        assert_eq!(r.get("HAYT_ULTRAWIDE"), "1");
        assert_eq!(r.get("HAYT_OUTPUT"), "3440x1440");
        assert_eq!(r.get("HAYT_METAL_ASPECT_16_9"), "0");
        assert_eq!(r.get("HAYT_METAL_HUD_SCALE"), "0.9");
        assert_eq!(r.get("HAYT_DUALSENSE_ADAPTIVE"), "1");
    }

    #[test]
    fn rays_mode_derives_rt_and_standin_flags() {
        let mut hw_env = BTreeMap::new();
        hw_env.insert("HAYT_RAYS".to_owned(), "1".to_owned());
        let hw = resolve(&ResolveInput {
            host: HostCaps::default(),
            explicit_env: hw_env,
            ..Default::default()
        });
        assert_eq!(hw.get("HAYT_RAY_QUERIES"), "1");
        assert_eq!(hw.get("HAYT_METAL_RT"), "only");
        assert_eq!(hw.get("HAYT_METAL_RT_FREE"), "1");
        assert_eq!(hw.get("HAYT_METAL_RT_REFIT"), "1");
        assert_eq!(hw.get("HAYT_METAL_RT_COPY"), "1");
        assert_eq!(hw.get("HAYT_METAL_RT_COMPACT"), "1");
        assert_eq!(hw.get("HAYT_METAL_RT_ORDERED"), "1");
        assert_eq!(hw.get("HAYT_RAY_SKIP"), "0");
        assert_eq!(hw.get("HAYT_AMBIENT"), "");
        assert_eq!(hw.get("HAYT_ALPHA_LIGHT"), "");

        let mut off_env = BTreeMap::new();
        off_env.insert("HAYT_RAYS".to_owned(), "0".to_owned());
        let off = resolve(&ResolveInput {
            host: HostCaps::default(),
            explicit_env: off_env,
            ..Default::default()
        });
        assert_eq!(off.get("HAYT_METAL_RT"), "0");
        assert_eq!(off.get("HAYT_AMBIENT"), "estimate");
        assert_eq!(off.get("HAYT_ALPHA_LIGHT"), "0");
        assert_eq!(off.get("HAYT_RAY_SKIP"), "resolve,activate,shadow,chain");
        assert_eq!(off.get("HAYT_METAL_AMBIENT_RECIP"), "1");
        assert_eq!(off.get("HAYT_METAL_AMBIENT_FAR"), "1");
        assert_eq!(off.get("HAYT_METAL_RT_FREE"), "");

        let mut compute_env = BTreeMap::new();
        compute_env.insert("HAYT_RAYS".to_owned(), "compute".to_owned());
        let compute = resolve(&ResolveInput {
            host: HostCaps::default(),
            explicit_env: compute_env,
            ..Default::default()
        });
        assert_eq!(compute.get("HAYT_METAL_RT"), "0");
        assert_eq!(compute.get("HAYT_RAY_QUERIES"), "0");
        assert_eq!(compute.get("HAYT_BVH_BUILDER"), "1");
        assert_eq!(compute.get("HAYT_STRUCTURE_VIEWS"), "1");
        assert_eq!(compute.get("HAYT_BVH_BRANCH"), "3");
        assert_eq!(compute.get("HAYT_RAY_SKIP"), "0");
        assert_eq!(compute.get("HAYT_AMBIENT"), "");
        assert_eq!(compute.get("HAYT_ALPHA_LIGHT"), "");

        // Explicit override for HAYT_BVH_BRANCH is preserved.
        let mut compute_override = BTreeMap::new();
        compute_override.insert("HAYT_RAYS".to_owned(), "compute".to_owned());
        compute_override.insert("HAYT_BVH_BRANCH".to_owned(), "2".to_owned());
        let overridden = resolve(&ResolveInput {
            host: HostCaps::default(),
            explicit_env: compute_override,
            ..Default::default()
        });
        assert_eq!(overridden.get("HAYT_BVH_BRANCH"), "2");
        assert_eq!(overridden.get("HAYT_METAL_RT"), "0");
    }

    #[test]
    fn form_factor_classification_and_override_roundtrip() {
        assert_eq!(classify_model_name("MacBook Pro"), FormFactor::Laptop);
        assert_eq!(classify_model_name("MacBookPro18,3"), FormFactor::Laptop);
        assert_eq!(classify_model_name("MacBookAir10,1"), FormFactor::Laptop);
        assert_eq!(classify_model_name("Mac Studio"), FormFactor::Desktop);
        assert_eq!(classify_model_name("Macmini9,1"), FormFactor::Desktop);
        assert_eq!(classify_model_name("iMac21,1"), FormFactor::Desktop);
        assert_eq!(classify_model_name("Mac17,8"), FormFactor::Unknown);

        assert!(is_opaque_mac_model("Mac17,8"));
        assert!(is_opaque_mac_model("Mac14,2"));
        assert!(!is_opaque_mac_model("MacBookPro18,3"));
        assert!(!is_opaque_mac_model("Macmini9,1"));
        assert!(!is_opaque_mac_model("iMac21,1"));

        assert_eq!(
            classify_battery_probe(true, "+-o AppleSmartBattery <class AppleSmartBattery>"),
            FormFactor::Laptop
        );
        assert_eq!(classify_battery_probe(true, ""), FormFactor::Desktop);
        assert_eq!(classify_battery_probe(false, ""), FormFactor::Unknown);

        let parsed = HostCaps::parse_override("gpu=apple10,ram=24,macos=27,form=desktop", &HostCaps::default()).unwrap();
        assert_eq!(parsed.form_factor, FormFactor::Desktop);
        assert_eq!(HostCaps::parse_override(&parsed.to_spec(), &HostCaps::default()).unwrap(), parsed);
    }

    /// Apple 7-8 (M1/M2) keep the main line's speed settings: the switches taken out are not there to be set.
    #[test]
    fn apple7_8_set_none_of_the_removed_switches() {
        for key in ["HAYT_METAL_MERGE_DRAWS", "HAYT_METAL_PULL_OVERLAP"] {
            assert!(REGISTRY.iter().all(|s| s.key != key), "{key}");
        }
        for (gpu_family, ram_gb, macos_major) in [7, 8].into_iter().flat_map(|f| [16, 24, 36, 64].into_iter().flat_map(move |r| [(f, r, 26), (f, r, 27)])) {
            for chip_tier in [ChipTier::Unknown, ChipTier::Base, ChipTier::Pro, ChipTier::Max, ChipTier::Ultra] {
                let resolved = resolve(&ResolveInput {
                    host: HostCaps { gpu_family, ram_gb, macos_major, chip_tier, ..HostCaps::default() },
                    ..Default::default()
                });
                let env = resolved.env_map();
                for key in ["HAYT_METAL_MERGE_DRAWS", "HAYT_METAL_PULL_OVERLAP", "HAYT_METAL_MESH_PULL", "HAYT_UPLOAD_ASSIST"] {
                    assert!(!env.contains_key(key), "{key} on family {gpu_family}, {ram_gb} GB, {chip_tier:?}");
                }
                assert_eq!(resolved.get("HAYT_NATIVE_ATOMICS"), "0");
                assert_eq!(resolved.get("HAYT_HAIR_ORDER"), "1");
            }
        }
    }

    #[test]
    fn stream_budget_is_lowered_on_apple7_8_with_16_gb_alone() {
        let host = |gpu_family, ram_gb| HostCaps { gpu_family, ram_gb, ..HostCaps::default() };
        for (gpu_family, ram_gb, budget) in [(7, 16, "2800"), (8, 16, "2800"), (7, 32, ""), (8, 24, ""), (9, 16, ""), (9, 18, ""), (10, 16, "")] {
            let resolved = resolve(&ResolveInput { host: host(gpu_family, ram_gb), ..Default::default() });
            assert_eq!(resolved.get("HAYT_STREAM_BUDGET"), budget, "family {gpu_family}, {ram_gb} GB");
            assert_eq!(resolved.env_map().contains_key("HAYT_STREAM_BUDGET"), !budget.is_empty());
        }
        // The user's own number wins; 0 leaves the title's budget.
        for own in ["3300", "0"] {
            let resolved = resolve(&ResolveInput {
                host: host(7, 16),
                explicit_env: BTreeMap::from([("HAYT_STREAM_BUDGET".to_owned(), own.to_owned())]),
                ..Default::default()
            });
            assert_eq!(resolved.get("HAYT_STREAM_BUDGET"), own);
        }
    }

    #[test]
    fn apple7_8_metal4_rays_use_mtl4_rt_m3() {
        let host = |gpu_family: u32, macos_major: u32| HostCaps {
            gpu_family,
            ram_gb: 16,
            macos_major,
            ..HostCaps::default()
        };
        let with_rays = |host: HostCaps, rays: &str| {
            let mut env = BTreeMap::new();
            env.insert("HAYT_RAYS".to_owned(), rays.to_owned());
            resolve(&ResolveInput {
                host,
                explicit_env: env,
                ..Default::default()
            })
        };

        // Family 7 and 8 with Metal 4 and rays: the Metal 3 ray-structure queue, batched
        // and LEAN, and the combinations that fault or show a wrong picture off.
        for family in [7u32, 8] {
            for macos in [26u32, 27] {
                for rays in ["1", "hw", "hybrid"] {
                    let r = with_rays(host(family, macos), rays);
                    assert_eq!(r.get("HAYT_METAL4_CMD"), "1");
                    assert_eq!(r.get("HAYT_MTL4_RT_M3"), "2", "family {family} macOS {macos} rays {rays}");
                    assert_eq!(r.get("HAYT_MTL4_RT_M3_LEAN"), "1");
                    assert_eq!(r.entries["HAYT_MTL4_RT_M3"].source, ValueSource::HardwarePolicy("apple7-8-rt-m3"));
                    assert_eq!(r.get("HAYT_METAL_RT_TOP_REFIT"), "0");
                    assert_eq!(r.get("HAYT_METAL_RT_SKIP_STATIC_TLAS"), "0");
                    assert_eq!(r.get("HAYT_METAL_RT_COALESCE_CALLS"), "0");
                    // Registered and off (0) for these hosts; forced back to 0 when a profile sets it.
                    assert_eq!(r.get("HAYT_METAL_RT_FAST_TRACE"), "0");
                }
            }
        }

        // A profile that sets HAYT_METAL_RT_FAST_TRACE on family 7/8 with rays is brought back to 0.
        let mut prof_env = BTreeMap::new();
        prof_env.insert("HAYT_RAYS".to_owned(), "1".to_owned());
        let profile = ProfileFile {
            name: "rt".to_owned(),
            ..Default::default()
        };
        let mut profile = profile;
        profile.experimental_overrides.insert("HAYT_METAL_RT_FAST_TRACE".to_owned(), "1".to_owned());
        let r = resolve(&ResolveInput {
            host: host(8, 27),
            profile_file: Some(profile.clone()),
            explicit_env: prof_env.clone(),
            ..Default::default()
        });
        assert_eq!(r.get("HAYT_METAL_RT_FAST_TRACE"), "0");
        assert_eq!(
            r.entries["HAYT_METAL_RT_FAST_TRACE"].source,
            ValueSource::HardwarePolicy("apple7-8-rt-m3")
        );

        // Explicit environment wins over the policy, for every key.
        let mut explicit = prof_env.clone();
        for (key, val) in [
            ("HAYT_MTL4_RT_M3", "0"),
            ("HAYT_MTL4_RT_M3_LEAN", "0"),
            ("HAYT_METAL_RT_SKIP_STATIC_TLAS", "1"),
            ("HAYT_METAL_RT_COALESCE_CALLS", "1"),
            ("HAYT_METAL_RT_FAST_TRACE", "1"),
        ] {
            explicit.insert(key.to_owned(), val.to_owned());
        }
        let r = resolve(&ResolveInput {
            host: host(7, 27),
            explicit_env: explicit,
            ..Default::default()
        });
        assert_eq!(r.get("HAYT_MTL4_RT_M3"), "0");
        assert_eq!(r.get("HAYT_MTL4_RT_M3_LEAN"), "0");
        assert_eq!(r.get("HAYT_METAL_RT_SKIP_STATIC_TLAS"), "1");
        assert_eq!(r.get("HAYT_METAL_RT_COALESCE_CALLS"), "1");
        assert_eq!(r.get("HAYT_METAL_RT_FAST_TRACE"), "1");
        assert_eq!(r.entries["HAYT_MTL4_RT_M3"].source, ValueSource::ExplicitEnv);

        // Off everywhere else: rays off, no Metal 4, macOS before 26, other GPU families.
        for r in [
            with_rays(host(7, 27), "0"),
            with_rays(host(8, 27), "off"),
            resolve(&ResolveInput {
                host: host(8, 27),
                explicit_env: {
                    let mut env = BTreeMap::new();
                    env.insert("HAYT_RAYS".to_owned(), "1".to_owned());
                    env.insert("HAYT_METAL4_CMD".to_owned(), "0".to_owned());
                    env
                },
                ..Default::default()
            }),
            with_rays(host(7, 15), "1"),
            with_rays(host(9, 27), "1"),
            with_rays(host(10, 27), "1"),
        ] {
            assert_eq!(r.get("HAYT_MTL4_RT_M3"), "0");
            assert_eq!(r.get("HAYT_MTL4_RT_M3_LEAN"), "0");
            assert_eq!(r.entries["HAYT_MTL4_RT_M3"].source, ValueSource::CompiledDefault);
        }
        // On family 9/10 the ray switches keep their own defaults.
        let r = with_rays(host(10, 27), "1");
        assert_eq!(r.get("HAYT_METAL_RT_SKIP_STATIC_TLAS"), "1");
        assert_eq!(r.get("HAYT_METAL_RT_COALESCE_CALLS"), "1");
        assert_eq!(r.get("HAYT_METAL_RT_TOP_REFIT"), "12");
        // Static bottom levels are built for fast traversal there with hardware rays, and only then.
        for family in [9u32, 10] {
            for rays in ["1", "hw", "hybrid"] {
                let r = with_rays(host(family, 27), rays);
                assert_eq!(r.get("HAYT_METAL_RT_FAST_TRACE"), "3", "family {family} rays {rays}");
            }
            for rays in ["0", "off", "compute"] {
                assert_ne!(with_rays(host(family, 27), rays).get("HAYT_METAL_RT_FAST_TRACE"), "3");
            }
        }
        assert_ne!(with_rays(host(9, 15), "1").get("HAYT_METAL_RT_FAST_TRACE"), "3");
        let r = resolve(&ResolveInput { host: host(9, 27), profile_file: Some(profile), explicit_env: prof_env, ..Default::default() });
        assert_eq!(r.get("HAYT_METAL_RT_FAST_TRACE"), "1", "a profile's own choice wins");
    }

    #[test]
    fn fanless_detection_and_16gb_safe_output_policy() {
        assert!(classify_fanless_name("MacBook Air (13-inch, M5)"));
        assert!(classify_fanless_name("MacBookAir10,1"));
        assert!(!classify_fanless_name("MacBook Pro (14-inch, M4)"));
        assert!(!classify_fanless_name("Mac mini (2024)"));
        assert!(!classify_fanless_name("Mac Studio (2025)"));
        assert!(!classify_fanless_name("Mac17,3"));

        let parsed = HostCaps::parse_override("gpu=apple10,ram=16,macos=27,fanless=1", &HostCaps::default()).unwrap();
        assert!(parsed.fanless);
        assert_eq!(HostCaps::parse_override(&parsed.to_spec(), &HostCaps::default()).unwrap(), parsed);

        let safe_profile = ProfileFile {
            name: "16gb-safe".to_owned(),
            intent: UserIntentProfile {
                console: Some("series-s".to_owned()),
                upscaler: Some("metalfx".to_owned()),
                upscaler_mode: Some("balanced".to_owned()),
                frame_generation: Some(true),
                lighting: Some("0".to_owned()),
                ..Default::default()
            },
            ..Default::default()
        };

        // Fanless 16 GB (MacBook Air) inherits 1280x720 from hardware policy.
        let air = resolve(&ResolveInput {
            host: HostCaps {
                gpu_family: 10,
                ram_gb: 16,
                macos_major: 27,
                runtime: WineRuntime::Arm64Mast,
                fsr4_installed: false,
                redstone_installed: false,
                form_factor: FormFactor::Laptop,
                fanless: true,
                chip_tier: ChipTier::Base,
                working_set_mb: None,
            },
            profile_file: Some(safe_profile.clone()),
            ..Default::default()
        });
        assert_eq!(air.get("HAYT_OUTPUT"), "1280x720");
        assert_eq!(air.entries["HAYT_OUTPUT"].source, ValueSource::HardwarePolicy("ram-16gb-fanless"));

        // Active-cooled 16 GB (Mac mini / MacBook Pro) keeps 1920x1080 default.
        let active = resolve(&ResolveInput {
            host: HostCaps {
                gpu_family: 10,
                ram_gb: 16,
                macos_major: 27,
                runtime: WineRuntime::Arm64Mast,
                fsr4_installed: false,
                redstone_installed: false,
                form_factor: FormFactor::Desktop,
                fanless: false,
                chip_tier: ChipTier::Base,
                working_set_mb: None,
            },
            profile_file: Some(safe_profile.clone()),
            ..Default::default()
        });
        assert_eq!(active.get("HAYT_OUTPUT"), "1920x1080");
        assert_eq!(active.entries["HAYT_OUTPUT"].source, ValueSource::CompiledDefault);

        // Explicit env override still wins on fanless 16 GB Macs.
        let mut env = BTreeMap::new();
        env.insert("HAYT_OUTPUT".to_owned(), "1920x1080".to_owned());
        let env_override = resolve(&ResolveInput {
            host: parsed.clone(),
            profile_file: Some(safe_profile),
            explicit_env: env,
            ..Default::default()
        });
        assert_eq!(env_override.get("HAYT_OUTPUT"), "1920x1080");
        assert_eq!(env_override.entries["HAYT_OUTPUT"].source, ValueSource::ExplicitEnv);

        // Explicit resolution profile still wins on fanless 16 GB Macs.
        let s1080 = ProfileFile {
            name: "series-s-1080p-rt".to_owned(),
            intent: UserIntentProfile {
                console: Some("series-s".to_owned()),
                output: Some("1920x1080".to_owned()),
                ..Default::default()
            },
            ..Default::default()
        };
        let prof_override = resolve(&ResolveInput {
            host: parsed,
            profile_file: Some(s1080),
            ..Default::default()
        });
        assert_eq!(prof_override.get("HAYT_OUTPUT"), "1920x1080");
        assert_eq!(prof_override.entries["HAYT_OUTPUT"].source, ValueSource::Profile("series-s-1080p-rt".to_owned()));
    }

    #[test]
    fn fsr4_env_override_falls_back_when_not_installed() {
        let mut env = BTreeMap::new();
        env.insert("HAYT_FSR4".to_owned(), "412".to_owned());
        env.insert("HAYT_FSR4_MODE".to_owned(), "lite".to_owned());
        let resolved = resolve(&ResolveInput {
            host: HostCaps {
                fsr4_installed: false,
                ..HostCaps::default()
            },
            explicit_env: env,
            ..Default::default()
        });
        assert_eq!(resolved.get("HAYT_FSR4"), "0");
        assert_eq!(resolved.get("HAYT_UPSCALER"), "metalfx");
        assert_eq!(
            resolved.entries["HAYT_FSR4"].source,
            ValueSource::Fallback("fsr4-not-installed")
        );
        assert!(resolved.fallback_count() >= 1);
    }

    #[test]
    fn wine_has_crossarch_checks_all_three_artifacts() {
        let base = std::env::temp_dir().join(format!("hayt-ca-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(base.join("bin")).unwrap();
        assert!(!wine_has_crossarch(&base));

        let fw = base.join("lib/external/CrossArchitecture.framework");
        let so = base.join("lib/wine/aarch64-unix/libcrossarchitecture.so");
        let dll = base.join("lib/wine/aarch64-windows/libcrossarchitecture.dll");
        std::fs::create_dir_all(&fw).unwrap();
        assert!(!wine_has_crossarch(&base));

        std::fs::create_dir_all(so.parent().unwrap()).unwrap();
        std::fs::write(&so, b"").unwrap();
        assert!(!wine_has_crossarch(&base));

        std::fs::create_dir_all(dll.parent().unwrap()).unwrap();
        std::fs::write(&dll, b"").unwrap();
        assert!(wine_has_crossarch(&base));

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn mast_disable_library_validation_entitlement_parsing() {
        let xml_enabled =
            "<dict>\n<key>com.apple.security.cs.disable-library-validation</key>\n<true/>\n</dict>";
        let xml_disabled =
            "<dict>\n<key>com.apple.security.cs.disable-library-validation</key>\n<false/>\n</dict>";
        let xml_missing = "<dict>\n<key>com.apple.security.cs.allow-jit</key>\n<true/>\n</dict>";
        let xml_false_then_true = "<dict>\n<key>com.apple.security.cs.disable-library-validation</key>\n<false/>\n<key>com.apple.security.cs.allow-jit</key>\n<true/>\n</dict>";
        assert!(entitlements_allow_disable_library_validation(xml_enabled));
        assert!(!entitlements_allow_disable_library_validation(xml_disabled));
        assert!(!entitlements_allow_disable_library_validation(xml_missing));
        assert!(!entitlements_allow_disable_library_validation(xml_false_then_true));

        let der_enabled = "[Dict]\n\t[Key] com.apple.security.cs.disable-library-validation\n\t[Value]\n\t\t[Bool] true\n";
        let der_disabled = "[Dict]\n\t[Key] com.apple.security.cs.disable-library-validation\n\t[Value]\n\t\t[Bool] false\n";
        let der_missing = "[Dict]\n\t[Key] com.apple.security.cs.allow-jit\n\t[Value]\n\t\t[Bool] true\n";
        let der_false_then_true = "[Dict]\n\t[Key] com.apple.security.cs.disable-library-validation\n\t[Value]\n\t\t[Bool] false\n\t[Key] com.apple.security.cs.allow-jit\n\t[Value]\n\t\t[Bool] true\n";
        assert!(entitlements_allow_disable_library_validation(der_enabled));
        assert!(!entitlements_allow_disable_library_validation(der_disabled));
        assert!(!entitlements_allow_disable_library_validation(der_missing));
        assert!(!entitlements_allow_disable_library_validation(der_false_then_true));

        let base = std::env::temp_dir().join(format!("hayt-mast-own-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        assert!(!mast_framework_allows_external_bridges(&base));
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn display_mode_and_preferred_display_explicit_markers() {
        let base = resolve(&ResolveInput::default());
        assert_eq!(base.get("HAYT_DISPLAY_FOLLOW"), "1");
        assert_eq!(base.get("HAYT_DISPLAY_KEEP_OTHER_BARS"), "1");
        assert_eq!(base.get("HAYT_DISPLAY_MODE"), "");
        assert_eq!(base.get("HAYT_DISPLAY_MODE_EXPLICIT"), "");
        assert_eq!(base.get("HAYT_PREFERRED_DISPLAY"), "");
        assert_eq!(base.get("HAYT_PREFERRED_DISPLAY_EXPLICIT"), "");

        let mut env = BTreeMap::new();
        env.insert("HAYT_DISPLAY_MODE".to_owned(), "borderless".to_owned());
        env.insert(
            "HAYT_PREFERRED_DISPLAY".to_owned(),
            "4A1B2C3D-0000-1111-2222-333344445555".to_owned(),
        );
        let explicit = resolve(&ResolveInput {
            explicit_env: env,
            ..Default::default()
        });
        assert_eq!(explicit.get("HAYT_DISPLAY_MODE"), "borderless");
        assert_eq!(explicit.get("HAYT_DISPLAY_MODE_EXPLICIT"), "1");
        assert_eq!(
            explicit.get("HAYT_PREFERRED_DISPLAY"),
            "4A1B2C3D-0000-1111-2222-333344445555"
        );
        assert_eq!(explicit.get("HAYT_PREFERRED_DISPLAY_EXPLICIT"), "1");
    }

    #[test]
    fn pro_look_fog_raise_follows_strong_hosts_and_respects_overrides() {
        let strong = HostCaps { gpu_family: 9, ram_gb: 36, macos_major: 27, runtime: WineRuntime::Arm64CrossArch, fsr4_installed: false, ..Default::default() };
        let mut pro = BTreeMap::new();
        pro.insert("HAYT_PRO_LOOK".to_owned(), "1".to_owned());
        let on = resolve(&ResolveInput { host: strong.clone(), explicit_env: pro.clone(), ..Default::default() });
        assert_eq!(on.get("HAYT_PRO_LOOK_FOG"), "1");
        assert_eq!(on.entries["HAYT_PRO_LOOK_FOG"].source, ValueSource::HardwarePolicy("pro-look-fog"));

        // Weak hosts keep it off: Apple 8, or under 36 GB even on Apple 9/10.
        for host in [
            HostCaps { gpu_family: 8, ..strong.clone() },
            HostCaps { gpu_family: 9, ram_gb: 24, ..strong.clone() },
            HostCaps { gpu_family: 10, ram_gb: 16, ..strong.clone() },
        ] {
            let weak = resolve(&ResolveInput { host, explicit_env: pro.clone(), ..Default::default() });
            assert_eq!(weak.get("HAYT_PRO_LOOK_FOG"), "0");
            assert_eq!(weak.entries["HAYT_PRO_LOOK_FOG"].source, ValueSource::CompiledDefault);
        }

        // Without the Pro look it stays off even on a strong host.
        let off = resolve(&ResolveInput { host: strong.clone(), ..Default::default() });
        assert_eq!(off.get("HAYT_PRO_LOOK_FOG"), "0");

        // Explicit env wins over the hardware rule, both ways.
        let mut off_env = pro.clone();
        off_env.insert("HAYT_PRO_LOOK_FOG".to_owned(), "0".to_owned());
        let forced_off = resolve(&ResolveInput { host: strong.clone(), explicit_env: off_env, ..Default::default() });
        assert_eq!(forced_off.get("HAYT_PRO_LOOK_FOG"), "0");
        assert_eq!(forced_off.entries["HAYT_PRO_LOOK_FOG"].source, ValueSource::ExplicitEnv);

        let mut on_env = BTreeMap::new();
        on_env.insert("HAYT_PRO_LOOK_FOG".to_owned(), "1".to_owned());
        let forced_on = resolve(&ResolveInput {
            host: HostCaps { gpu_family: 8, ..strong.clone() },
            explicit_env: on_env,
            ..Default::default()
        });
        assert_eq!(forced_on.get("HAYT_PRO_LOOK_FOG"), "1");
        assert_eq!(forced_on.entries["HAYT_PRO_LOOK_FOG"].source, ValueSource::ExplicitEnv);
    }

    #[test]
    fn pro_look_auto_enables_full_reflections_with_rays_and_respects_overrides() {
        // HAYT_PRO_LOOK=1 + HAYT_RAYS=1 (unset HAYT_FULL_REFLECTIONS) -> auto-enables
        let mut env = BTreeMap::new();
        env.insert("HAYT_PRO_LOOK".to_owned(), "1".to_owned());
        env.insert("HAYT_RAYS".to_owned(), "1".to_owned());
        let auto = resolve(&ResolveInput {
            explicit_env: env.clone(),
            ..Default::default()
        });
        assert_eq!(auto.get("HAYT_FULL_REFLECTIONS"), "1");
        assert_eq!(
            auto.entries["HAYT_FULL_REFLECTIONS"].source,
            ValueSource::HardwarePolicy("pro-look-full-reflections")
        );

        // Explicit HAYT_FULL_REFLECTIONS=0 wins
        let mut env_off = env.clone();
        env_off.insert("HAYT_FULL_REFLECTIONS".to_owned(), "0".to_owned());
        let explicit_off = resolve(&ResolveInput {
            explicit_env: env_off,
            ..Default::default()
        });
        assert_eq!(explicit_off.get("HAYT_FULL_REFLECTIONS"), "0");
        assert_eq!(
            explicit_off.entries["HAYT_FULL_REFLECTIONS"].source,
            ValueSource::ExplicitEnv
        );

        // Without ray tracing, HAYT_PRO_LOOK=1 does not enable HAYT_FULL_REFLECTIONS
        let mut no_rays_env = BTreeMap::new();
        no_rays_env.insert("HAYT_PRO_LOOK".to_owned(), "1".to_owned());
        no_rays_env.insert("HAYT_RAYS".to_owned(), "0".to_owned());
        let no_rays = resolve(&ResolveInput {
            explicit_env: no_rays_env,
            ..Default::default()
        });
        assert_eq!(no_rays.get("HAYT_FULL_REFLECTIONS"), "0");
        assert_eq!(
            no_rays.entries["HAYT_FULL_REFLECTIONS"].source,
            ValueSource::CompiledDefault
        );

        // Explicit HAYT_FULL_REFLECTIONS=1 works standalone when HAYT_PRO_LOOK=0
        let mut standalone_env = BTreeMap::new();
        standalone_env.insert("HAYT_PRO_LOOK".to_owned(), "0".to_owned());
        standalone_env.insert("HAYT_RAYS".to_owned(), "1".to_owned());
        standalone_env.insert("HAYT_FULL_REFLECTIONS".to_owned(), "1".to_owned());
        let standalone = resolve(&ResolveInput {
            explicit_env: standalone_env,
            ..Default::default()
        });
        assert_eq!(standalone.get("HAYT_FULL_REFLECTIONS"), "1");
        assert_eq!(
            standalone.entries["HAYT_FULL_REFLECTIONS"].source,
            ValueSource::ExplicitEnv
        );

        // Profile with pro_look = true, lighting = "1", full_reflections = None auto-enables
        let profile = ProfileFile {
            name: "test-pro".to_owned(),
            intent: UserIntentProfile {
                lighting: Some("1".to_owned()),
                pro_look: Some(true),
                full_reflections: None,
                ..Default::default()
            },
            ..Default::default()
        };
        let prof_auto = resolve(&ResolveInput {
            profile_file: Some(profile.clone()),
            ..Default::default()
        });
        assert_eq!(prof_auto.get("HAYT_PRO_LOOK"), "1");
        assert_eq!(
            prof_auto.entries["HAYT_PRO_LOOK"].source,
            ValueSource::Profile("test-pro".to_owned())
        );
        assert_eq!(prof_auto.get("HAYT_FULL_REFLECTIONS"), "1");
        assert_eq!(
            prof_auto.entries["HAYT_FULL_REFLECTIONS"].source,
            ValueSource::HardwarePolicy("pro-look-full-reflections")
        );

        // Overriding HAYT_PRO_LOOK=0 via ExplicitEnv leaves HAYT_FULL_REFLECTIONS at 0
        let mut disable_pro = BTreeMap::new();
        disable_pro.insert("HAYT_PRO_LOOK".to_owned(), "0".to_owned());
        let prof_disabled = resolve(&ResolveInput {
            profile_file: Some(profile),
            explicit_env: disable_pro,
            ..Default::default()
        });
        assert_eq!(prof_disabled.get("HAYT_PRO_LOOK"), "0");
        assert_eq!(prof_disabled.get("HAYT_FULL_REFLECTIONS"), "0");

        // Profile with explicit full_reflections = false keeps it at 0
        let profile_half = ProfileFile {
            name: "test-pro-half".to_owned(),
            intent: UserIntentProfile {
                lighting: Some("1".to_owned()),
                pro_look: Some(true),
                full_reflections: Some(false),
                ..Default::default()
            },
            ..Default::default()
        };
        let prof_half = resolve(&ResolveInput {
            profile_file: Some(profile_half),
            ..Default::default()
        });
        assert_eq!(prof_half.get("HAYT_FULL_REFLECTIONS"), "0");
        assert_eq!(
            prof_half.entries["HAYT_FULL_REFLECTIONS"].source,
            ValueSource::Profile("test-pro-half".to_owned())
        );
    }

    #[test]
    fn redstone_math_follows_gpu_family() {
        assert_eq!(redstone_math_for_host(7), 3);
        assert_eq!(redstone_math_for_host(8), 3);
        assert_eq!(redstone_math_for_host(9), 2);
        assert_eq!(redstone_math_for_host(10), 1);
        assert_eq!(redstone_math_for_host(11), 1);
    }

    /// Compute encoders overlap within one pipeline and the bridge orders a
    /// change of pipeline itself, rather than every dispatch serialized or
    /// left to the title's barriers alone (which white-screened frames
    /// without a targeted barrier after the exposure clear).
    #[test]
    fn serial_compute_defaults_to_pipeline_mode() {
        for gpu_family in [7u32, 8, 9, 10] {
            let r = resolve(&ResolveInput {
                host: HostCaps { gpu_family, ..HostCaps::default() },
                ..Default::default()
            });
            assert_eq!(r.get("HAYT_METAL_SERIAL_COMPUTE"), "pipeline", "family {gpu_family}");
        }
        // An explicit choice still wins.
        let mut env = BTreeMap::new();
        env.insert("HAYT_METAL_SERIAL_COMPUTE".to_owned(), "0".to_owned());
        let r = resolve(&ResolveInput { host: HostCaps::default(), explicit_env: env, ..Default::default() });
        assert_eq!(r.get("HAYT_METAL_SERIAL_COMPUTE"), "0");
    }

    /// The exposure histogram's clear and the distant lit windows' culling
    /// are each followed by a barrier unless the list is given.
    #[test]
    fn barrier_after_pipes_defaults_to_the_two_known_programs() {
        for gpu_family in [7u32, 8, 9, 10] {
            let r = resolve(&ResolveInput {
                host: HostCaps { gpu_family, ..HostCaps::default() },
                ..Default::default()
            });
            assert_eq!(
                r.get("HAYT_METAL_BARRIER_AFTER_PIPES"),
                "d511f57ab09c0a90,a1f6cdf8874960a9",
                "family {gpu_family}"
            );
        }
    }

    #[test]
    fn skip_movies_is_registered_and_does_not_affect_shader_cache() {
        let base = resolve(&ResolveInput::default());
        for value in ["intro", "fast:intro", "fail:intro", "log"] {
            let mut env = BTreeMap::new();
            env.insert("HAYT_SKIP_MOVIES".to_owned(), value.to_owned());
            let resolved = resolve(&ResolveInput {
                explicit_env: env,
                ..Default::default()
            });
            assert_eq!(resolved.get("HAYT_SKIP_MOVIES"), value);
            assert_eq!(resolved.warning_count(), 0);
            assert!(!resolved.has_conflicts());
            assert_eq!(resolved.shader_option_bitmask(), base.shader_option_bitmask());
        }
    }

    #[test]
    fn hayt_mods_is_registered_and_does_not_affect_shader_cache() {
        let base = resolve(&ResolveInput::default());
        for value in ["1", "on", "true", "0"] {
            let mut env = BTreeMap::new();
            env.insert("HAYT_MODS".to_owned(), value.to_owned());
            let resolved = resolve(&ResolveInput {
                explicit_env: env,
                ..Default::default()
            });
            assert_eq!(resolved.get("HAYT_MODS"), value);
            assert_eq!(resolved.warning_count(), 0);
            assert!(!resolved.has_conflicts());
            assert_eq!(resolved.shader_option_bitmask(), base.shader_option_bitmask());
            assert_eq!(resolved.shader_hash(), base.shader_hash());
        }
    }

    #[test]
    fn rays_off_ambient_defaults_match_gpu_standin() {
        let base = resolve(&ResolveInput::default());
        for gpu_family in [7u32, 8, 9, 10] {
            let mut env = BTreeMap::new();
            env.insert("HAYT_RAYS".to_owned(), "0".to_owned());
            let resolved = resolve(&ResolveInput {
                host: HostCaps { gpu_family, ..HostCaps::default() },
                explicit_env: env,
                ..Default::default()
            });
            assert_eq!(resolved.get("HAYT_AMBIENT_FLOOR"), "0.3", "apple{gpu_family}");
            assert_eq!(resolved.get("HAYT_AMBIENT_SKY"), "0.36,0.05,0.4", "apple{gpu_family}");
            assert!(!resolved.has_conflicts(), "unexpected diagnostics: {:?}", resolved.diagnostics);
        }
        let mut custom = BTreeMap::new();
        custom.insert("HAYT_RAYS".to_owned(), "0".to_owned());
        custom.insert("HAYT_AMBIENT_FLOOR".to_owned(), "0.22".to_owned());
        let overridden = resolve(&ResolveInput {
            explicit_env: custom,
            ..Default::default()
        });
        assert_eq!(overridden.get("HAYT_AMBIENT_FLOOR"), "0.22");
        assert_eq!(overridden.get("HAYT_AMBIENT_SKY"), "0.36,0.05,0.4");
        assert_eq!(overridden.shader_option_bitmask(), base.shader_option_bitmask());
    }

    #[test]
    fn alias_lazy_is_registered_and_does_not_affect_shader_cache() {
        let base = resolve(&ResolveInput::default());
        assert_eq!(base.get("HAYT_METAL_ALIAS_LAZY"), "0");
        let mut env = BTreeMap::new();
        env.insert("HAYT_METAL_ALIAS_LAZY".to_owned(), "1".to_owned());
        let resolved = resolve(&ResolveInput {
            explicit_env: env,
            ..Default::default()
        });
        assert_eq!(resolved.get("HAYT_METAL_ALIAS_LAZY"), "1");
        assert_eq!(resolved.warning_count(), 0);
        assert!(!resolved.has_conflicts());
        assert_eq!(resolved.shader_option_bitmask(), base.shader_option_bitmask());
    }

    #[test]
    fn camera_turn_defaults_on_and_overrides_cleanly() {
        let base = resolve(&ResolveInput::default());
        assert_eq!(base.get("HAYT_CAMERA_TURN"), "1");
        let mut env = BTreeMap::new();
        env.insert("HAYT_CAMERA_TURN".to_owned(), "0".to_owned());
        let off = resolve(&ResolveInput {
            explicit_env: env,
            ..Default::default()
        });
        assert_eq!(off.get("HAYT_CAMERA_TURN"), "0");
        assert_eq!(off.warning_count(), 0);
        assert!(!off.has_conflicts());
        assert_eq!(off.shader_option_bitmask(), base.shader_option_bitmask());
    }

    #[test]
    fn redstone_defaults_on_apple9_plus_when_installed_and_keeps_metalfx_on_apple7_8() {
        let profile_fg_on = ProfileFile {
            name: "test-fg-on".to_owned(),
            description: String::new(),
            intent: UserIntentProfile {
                frame_generation: Some(true),
                ..Default::default()
            },
            title_set: BTreeMap::new(),
            experimental_overrides: BTreeMap::new(),
        };
        let profile_fg_off = ProfileFile {
            name: "test-fg-off".to_owned(),
            description: String::new(),
            intent: UserIntentProfile {
                frame_generation: Some(false),
                ..Default::default()
            },
            title_set: BTreeMap::new(),
            experimental_overrides: BTreeMap::new(),
        };

        for family in [9, 10] {
            let resolved = resolve(&ResolveInput {
                host: HostCaps {
                    gpu_family: family,
                    redstone_installed: true,
                    ..HostCaps::default()
                },
                profile_file: Some(profile_fg_on.clone()),
                ..Default::default()
            });
            assert_eq!(resolved.get("HAYT_METALFX_FG"), "redstone", "apple{family}");
        }
        for family in [7, 8] {
            let resolved = resolve(&ResolveInput {
                host: HostCaps {
                    gpu_family: family,
                    redstone_installed: true,
                    ..HostCaps::default()
                },
                profile_file: Some(profile_fg_on.clone()),
                ..Default::default()
            });
            assert_eq!(resolved.get("HAYT_METALFX_FG"), "1", "apple{family}");
        }
        let not_installed = resolve(&ResolveInput {
            host: HostCaps {
                gpu_family: 9,
                redstone_installed: false,
                ..HostCaps::default()
            },
            profile_file: Some(profile_fg_on.clone()),
            ..Default::default()
        });
        assert_eq!(not_installed.get("HAYT_METALFX_FG"), "1");

        let fg_off = resolve(&ResolveInput {
            host: HostCaps {
                gpu_family: 9,
                redstone_installed: true,
                ..HostCaps::default()
            },
            profile_file: Some(profile_fg_off),
            ..Default::default()
        });
        assert_eq!(fg_off.get("HAYT_METALFX_FG"), "0");

        let mut explicit_mfx = BTreeMap::new();
        explicit_mfx.insert("HAYT_METALFX_FG".to_owned(), "1".to_owned());
        let forced_mfx = resolve(&ResolveInput {
            host: HostCaps {
                gpu_family: 9,
                redstone_installed: true,
                ..HostCaps::default()
            },
            profile_file: Some(profile_fg_on.clone()),
            explicit_env: explicit_mfx,
            ..Default::default()
        });
        assert_eq!(forced_mfx.get("HAYT_METALFX_FG"), "1");

        let pre26 = resolve(&ResolveInput {
            host: HostCaps {
                gpu_family: 9,
                macos_major: 15,
                redstone_installed: true,
                ..HostCaps::default()
            },
            profile_file: Some(profile_fg_on),
            ..Default::default()
        });
        assert_eq!(pre26.get("HAYT_METALFX_FG"), "0");
    }

    #[test]
    fn fsr4_v53_marker_rejects_legacy_v47_tree() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let v47 = tmp.path().join("fsr4-native-macos-v4.7");
        std::fs::create_dir_all(v47.join("build/fsr412_native_1080")).unwrap();
        std::fs::create_dir_all(v47.join("src/fsr41x/shaders")).unwrap();
        assert!(!is_fsr4_v53_dir(&v47));

        let v53 = tmp.path().join("fsr4-native-macos-v5.3");
        std::fs::create_dir_all(v53.join("build/fsr412_native_1080")).unwrap();
        std::fs::create_dir_all(v53.join("src/fsr41x/shaders")).unwrap();
        std::fs::write(v53.join("src/fsr41x/shaders/fsr41x_rg_heads_mpp.metal"), b"").unwrap();
        assert!(is_fsr4_v53_dir(&v53));
    }

    #[test]
    fn fsr4_defaults_on_apple9_plus_when_installed_and_keeps_metalfx_on_apple7_8() {
        for family in [9, 10] {
            let resolved = resolve(&ResolveInput {
                host: HostCaps {
                    gpu_family: family,
                    fsr4_installed: true,
                    ..HostCaps::default()
                },
                ..Default::default()
            });
            assert_eq!(resolved.get("HAYT_FSR4"), "1", "apple{family}");
            let expected_mode = if family <= 9 { "lite-rg" } else { "lite" };
            assert_eq!(resolved.get("HAYT_FSR4_MODE"), expected_mode, "apple{family}");
        }
        // Explicit HAYT_FSR4_MODE=lite opt-out stays respected on Apple 9.
        let mut opt_out_mode = BTreeMap::new();
        opt_out_mode.insert("HAYT_FSR4_MODE".to_owned(), "lite".to_owned());
        let resolved_opt_out_mode = resolve(&ResolveInput {
            host: HostCaps {
                gpu_family: 9,
                fsr4_installed: true,
                ..HostCaps::default()
            },
            explicit_env: opt_out_mode,
            ..Default::default()
        });
        assert_eq!(resolved_opt_out_mode.get("HAYT_FSR4_MODE"), "lite");
        for family in [7, 8] {
            let resolved = resolve(&ResolveInput {
                host: HostCaps {
                    gpu_family: family,
                    fsr4_installed: true,
                    ..HostCaps::default()
                },
                ..Default::default()
            });
            assert_eq!(resolved.get("HAYT_FSR4"), "0", "apple{family}");
            assert_eq!(resolved.get("HAYT_FSR4_MODE"), "lite-rg", "apple{family}");
        }
        let mut opt_out = BTreeMap::new();
        opt_out.insert("HAYT_FSR4".to_owned(), "0".to_owned());
        let resolved = resolve(&ResolveInput {
            host: HostCaps {
                gpu_family: 9,
                fsr4_installed: true,
                ..HostCaps::default()
            },
            explicit_env: opt_out,
            ..Default::default()
        });
        assert_eq!(resolved.get("HAYT_FSR4"), "0");

        let mut spatial = BTreeMap::new();
        spatial.insert("HAYT_FIDELITYFX_METALFX".to_owned(), "spatial".to_owned());
        let resolved = resolve(&ResolveInput {
            host: HostCaps {
                gpu_family: 9,
                fsr4_installed: true,
                ..HostCaps::default()
            },
            explicit_env: spatial,
            ..Default::default()
        });
        assert_eq!(resolved.get("HAYT_FSR4"), "0");

        let mut opt_in = BTreeMap::new();
        opt_in.insert("HAYT_FSR4".to_owned(), "1".to_owned());
        let resolved = resolve(&ResolveInput {
            host: HostCaps {
                gpu_family: 8,
                fsr4_installed: true,
                ..HostCaps::default()
            },
            explicit_env: opt_in,
            ..Default::default()
        });
        assert_eq!(resolved.get("HAYT_FSR4"), "1");
    }

    fn test_profile(
        name: &str,
        console: &str,
        output: &str,
        lighting: &str,
        fg: bool,
        pro_look: bool,
    ) -> ProfileFile {
        ProfileFile {
            name: name.to_owned(),
            intent: UserIntentProfile {
                console: Some(console.to_owned()),
                output: Some(output.to_owned()),
                lighting: Some(lighting.to_owned()),
                frame_generation: Some(fg),
                pro_look: Some(pro_look),
                upscaler: Some("metalfx".to_owned()),
                upscaler_mode: Some("balanced".to_owned()),
                ..Default::default()
            },
            ..Default::default()
        }
    }

    #[test]
    fn memory_estimate_fit_tiers_and_monotonicity() {
        let host16 = HostCaps {
            gpu_family: 10,
            ram_gb: 16,
            macos_major: 27,
            runtime: WineRuntime::Arm64Mast,
            fsr4_installed: false,
            redstone_installed: false,
            form_factor: FormFactor::Laptop,
            fanless: false,
            chip_tier: ChipTier::Base,
            working_set_mb: None,
        };
        let host24 = HostCaps { ram_gb: 24, ..host16.clone() };
        let host64 = HostCaps { gpu_family: 9, ram_gb: 64, ..host16.clone() };

        let safe16 = resolve(&ResolveInput {
            host: host16.clone(),
            profile_file: Some(test_profile("16gb-safe", "series-s", "1920x1080", "0", true, false)),
            ..Default::default()
        });
        let m_safe16 = safe16.memory_estimate();
        assert_eq!(m_safe16.status, FitStatus::Comfortable, "{m_safe16:?}");
        assert!(m_safe16.advice.is_empty());

        let rt16 = resolve(&ResolveInput {
            host: host16.clone(),
            profile_file: Some(test_profile("series-s-1080p-rt", "series-s", "1920x1080", "1", true, false)),
            ..Default::default()
        });
        let m_rt16 = rt16.memory_estimate();
        assert_eq!(m_rt16.status, FitStatus::Tight, "{m_rt16:?}");
        assert!(!m_rt16.advice.is_empty());
        assert!(m_rt16.high_mb > m_safe16.high_mb);

        let sx16 = resolve(&ResolveInput {
            host: host16.clone(),
            profile_file: Some(test_profile("seriesx-1440p-rt", "series-x", "2560x1440", "1", true, false)),
            ..Default::default()
        });
        let m_sx16 = sx16.memory_estimate();
        assert_eq!(m_sx16.status, FitStatus::Exceeds, "{m_sx16:?}");
        assert!(m_sx16.overflow_mb > 0);
        assert!(m_sx16.headline.contains("likely to crash"));
        assert!(m_sx16.advice.contains("Series S"));

        // Unfitted >720p Series S (e.g. 1280x800 with HAYT_SERIES_S_POOLS=0) models the +1.3 GiB pool jump.
        let mut unfitted_env = BTreeMap::new();
        unfitted_env.insert("HAYT_SERIES_S_POOLS".to_owned(), "0".to_owned());
        let s800_unfit = resolve(&ResolveInput {
            host: host16.clone(),
            profile_file: Some(test_profile("s800", "series-s", "1280x800", "0", false, false)),
            explicit_env: unfitted_env,
            ..Default::default()
        });
        let s720_fit = resolve(&ResolveInput {
            host: host16.clone(),
            profile_file: Some(test_profile("s720", "series-s", "1280x720", "0", false, false)),
            ..Default::default()
        });
        let m_unfit = s800_unfit.memory_estimate();
        let m_fit = s720_fit.memory_estimate();
        assert!(m_unfit.breakdown.iter().any(|b| b.id == "series_s_pool_jump" && b.high_mb >= 1000));
        assert!(m_unfit.high_mb > m_fit.high_mb + 1200);

        let sx24 = resolve(&ResolveInput {
            host: host24.clone(),
            profile_file: Some(test_profile("seriesx-1440p-rt", "series-x", "2560x1440", "1", true, false)),
            ..Default::default()
        });
        assert_eq!(sx24.memory_estimate().status, FitStatus::Tight);

        let pro4k24 = resolve(&ResolveInput {
            host: host24,
            profile_file: Some(test_profile("seriesx-4k-pro-rt", "series-x", "3840x2160", "1", true, true)),
            ..Default::default()
        });
        let m_pro4k24 = pro4k24.memory_estimate();
        assert!(matches!(m_pro4k24.status, FitStatus::Risky | FitStatus::Exceeds), "{m_pro4k24:?}");
        assert!(m_pro4k24.overflow_mb > 0);

        let pro4k64 = resolve(&ResolveInput {
            host: host64,
            profile_file: Some(test_profile("seriesx-4k-pro-rt", "series-x", "3840x2160", "1", true, true)),
            ..Default::default()
        });
        let m_pro4k64 = pro4k64.memory_estimate();
        assert_eq!(m_pro4k64.status, FitStatus::Comfortable);
        assert!(m_pro4k64.low_mb <= m_pro4k64.high_mb);

        // Savings lower the estimate monotonically.
        let mut mip_env = BTreeMap::new();
        mip_env.insert("HAYT_METAL_TEX_MIP_DROP".to_owned(), "2".to_owned());
        let sx16_mip = resolve(&ResolveInput {
            host: host16.clone(),
            profile_file: Some(test_profile("seriesx-1440p-rt", "series-x", "2560x1440", "1", true, false)),
            explicit_env: mip_env,
            ..Default::default()
        });
        assert!(sx16_mip.memory_estimate().high_mb < m_sx16.high_mb);

        // Kept mip cache (PR #67) scales monotonically across RAM tiers and respects HAYT_KEPT_MIPS_MB=0.
        let kept_hi = |m: &MemoryEstimate| {
            m.breakdown.iter().find(|b| b.id == "kept_mip_cache").map(|b| b.high_mb)
        };
        let safe16_kept = kept_hi(&m_safe16).expect("kept_mip_cache present on 16 GB");
        let sx24_kept = kept_hi(&sx24.memory_estimate()).expect("kept_mip_cache present on 24 GB");
        let pro4k64_kept = kept_hi(&m_pro4k64).expect("kept_mip_cache present on 64 GB");
        assert!(safe16_kept < sx24_kept && sx24_kept < pro4k64_kept);

        let mut no_kept_env = BTreeMap::new();
        no_kept_env.insert("HAYT_KEPT_MIPS_MB".to_owned(), "0".to_owned());
        let sx16_no_kept = resolve(&ResolveInput {
            host: host16.clone(),
            profile_file: Some(test_profile("seriesx-1440p-rt", "series-x", "2560x1440", "1", true, false)),
            explicit_env: no_kept_env,
            ..Default::default()
        });
        assert!(kept_hi(&sx16_no_kept.memory_estimate()).is_none());
        assert!(sx16_no_kept.memory_estimate().high_mb < m_sx16.high_mb);

        // Disabling lean/spilled shaders (PR #61) increases estimated footprint on 16 GB.
        let mut no_lean_env = BTreeMap::new();
        no_lean_env.insert("HAYT_LEAN_SHADERS".to_owned(), "0".to_owned());
        no_lean_env.insert("HAYT_SPILL_SHADERS".to_owned(), "0".to_owned());
        let sx16_no_lean = resolve(&ResolveInput {
            host: host16,
            profile_file: Some(test_profile("seriesx-1440p-rt", "series-x", "2560x1440", "1", true, false)),
            explicit_env: no_lean_env,
            ..Default::default()
        });
        assert!(sx16_no_lean.memory_estimate().high_mb > m_sx16.high_mb);

        // Working set override and HAYT_METAL_BUDGET_GB clamp effective_budget_mb.
        let parsed = HostCaps::parse_override("gpu=apple9,ram=36,macos=27,working_set=28000", &HostCaps::default()).unwrap();
        assert_eq!(parsed.working_set_mb, Some(28000));
        assert_eq!(HostCaps::parse_override(&parsed.to_spec(), &HostCaps::default()).unwrap(), parsed);
        let mut cap_env = BTreeMap::new();
        cap_env.insert("HAYT_METAL_BUDGET_GB".to_owned(), "12".to_owned());
        let capped = resolve(&ResolveInput {
            host: parsed,
            explicit_env: cap_env,
            ..Default::default()
        });
        let m_capped = capped.memory_estimate();
        assert_eq!(m_capped.working_set_mb, 28000);
        assert_eq!(m_capped.effective_budget_mb, 12 * 1024);

        // JSON format includes memory_estimate and breakdown.
        let json = pro4k64.format_json();
        assert!(json.contains("\"memory_estimate\": {"));
        assert!(json.contains("\"status\": \"comfortable\""));
        assert!(json.contains("\"breakdown\": ["));
        let text = pro4k64.format_text(true);
        assert!(text.contains("[memory]"));
        assert!(text.contains("base_profile="));
    }

    #[test]
    fn chip_tier_classification_and_override_roundtrip() {
        assert_eq!(classify_chip_tier("Apple M1"), ChipTier::Base);
        assert_eq!(classify_chip_tier("Apple M2 Pro"), ChipTier::Pro);
        assert_eq!(classify_chip_tier("Apple M3 Ultra"), ChipTier::Ultra);
        assert_eq!(classify_chip_tier("Apple M4 Max"), ChipTier::Max);
        assert_eq!(classify_chip_tier("Apple M5 Pro"), ChipTier::Pro);
        assert_eq!(classify_chip_tier("Apple M5"), ChipTier::Base);
        assert_eq!(classify_chip_tier("Intel(R) Core(TM) i9-9980HK CPU"), ChipTier::Unknown);
        assert_eq!(classify_chip_tier(""), ChipTier::Unknown);

        let parsed = HostCaps::parse_override(
            "gpu=apple10,ram=24,macos=27,runtime=mast,tier=pro,fanless=0",
            &HostCaps::default(),
        )
        .unwrap();
        assert_eq!(parsed.chip_tier, ChipTier::Pro);
        assert!(parsed.to_spec().contains("tier=pro"));
        assert_eq!(
            HostCaps::parse_override(&parsed.to_spec(), &HostCaps::default()).unwrap(),
            parsed
        );
    }

    #[test]
    fn default_profile_adapts_to_gpu_tier_ram_and_cooling() {
        let default_pf: ProfileFile = toml::from_str(include_str!("../../../profiles/default.toml"))
            .expect("profiles/default.toml must parse cleanly");

        let run_for = |gpu_family: u32, ram_gb: u32, chip_tier: ChipTier, fanless: bool| {
            resolve(&ResolveInput {
                host: HostCaps {
                    gpu_family,
                    ram_gb,
                    macos_major: 27,
                    runtime: WineRuntime::Arm64Mast,
                    fsr4_installed: false,
                    redstone_installed: false,
                    form_factor: if fanless { FormFactor::Laptop } else { FormFactor::Desktop },
                    fanless,
                    chip_tier,
                    working_set_mb: None,
                },
                profile_file: Some(default_pf.clone()),
                ..Default::default()
            })
        };

        // Apple 7-8 (M1/M2): always Series S, stand-in lighting, 720p fanless / 1080p active.
        let m1_air = run_for(7, 16, ChipTier::Base, true);
        assert_eq!(m1_air.get("HAYT_CONSOLE"), "series-s");
        assert_eq!(m1_air.get("HAYT_OUTPUT"), "1280x720");
        assert_eq!(m1_air.get("HAYT_RAYS"), "0");
        assert_eq!(m1_air.get("HAYT_CROWD_DENSITY"), "0.3");
        assert_eq!(m1_air.get("HAYT_TRAFFIC_DENSITY"), "0.3");
        assert_eq!(m1_air.get("HAYT_DRAW_SCALE"), "0.5");
        assert_eq!(m1_air.get("HAYT_UPSCALER_MODE"), "performance");
        assert_eq!(m1_air.get("HAYT_FRAME_RATE"), "20");
        assert_eq!(m1_air.get("HAYT_REDSTONE_NEURAL"), "0");
        assert_eq!(m1_air.get("HAYT_SHADER_CLEAN_PASSES"), "991");
        assert!(m1_air.diagnostics.is_empty(), "{:?}", m1_air.diagnostics);

        let m2_max = run_for(8, 32, ChipTier::Max, false);
        assert_eq!(m2_max.get("HAYT_CONSOLE"), "series-s");
        assert_eq!(m2_max.get("HAYT_OUTPUT"), "1920x1080");
        assert_eq!(m2_max.get("HAYT_RAYS"), "0");
        assert_eq!(m2_max.get("HAYT_CROWD_DENSITY"), "0.3");
        assert_eq!(m2_max.get("HAYT_TRAFFIC_DENSITY"), "0.3");
        assert_eq!(m2_max.get("HAYT_DRAW_SCALE"), "0.5");
        assert_eq!(m2_max.get("HAYT_UPSCALER_MODE"), "balanced");
        assert_eq!(m2_max.get("HAYT_FRAME_RATE"), "0");
        assert_eq!(m2_max.get("HAYT_SHADER_CLEAN_PASSES"), "991");

        // <= 18 GB Apple 9-10: Series S, stand-in lighting, 720p fanless / 1080p active.
        let m5_air_16 = run_for(10, 16, ChipTier::Base, true);
        assert_eq!(m5_air_16.get("HAYT_CONSOLE"), "series-s");
        assert_eq!(m5_air_16.get("HAYT_OUTPUT"), "1280x720");
        assert_eq!(m5_air_16.get("HAYT_RAYS"), "0");
        assert_eq!(m5_air_16.get("HAYT_CROWD_DENSITY"), "0.3");
        assert_eq!(m5_air_16.get("HAYT_TRAFFIC_DENSITY"), "0.3");
        assert_eq!(m5_air_16.get("HAYT_DRAW_SCALE"), "0.5");
        assert_eq!(m5_air_16.get("HAYT_UPSCALER_MODE"), "performance");
        assert_eq!(m5_air_16.get("HAYT_FRAME_RATE"), "20");
        assert_eq!(m5_air_16.get("HAYT_REDSTONE_NEURAL"), "0");
        assert_eq!(m5_air_16.get("HAYT_SHADER_CLEAN_PASSES"), "31");
        assert!(m5_air_16.diagnostics.is_empty(), "{:?}", m5_air_16.diagnostics);

        let m4_mini_16 = run_for(9, 16, ChipTier::Base, false);
        assert_eq!(m4_mini_16.get("HAYT_CONSOLE"), "series-s");
        assert_eq!(m4_mini_16.get("HAYT_OUTPUT"), "1920x1080");
        assert_eq!(m4_mini_16.get("HAYT_RAYS"), "0");
        assert_eq!(m4_mini_16.get("HAYT_CROWD_DENSITY"), "0.4");
        assert_eq!(m4_mini_16.get("HAYT_TRAFFIC_DENSITY"), "0.4");
        assert_eq!(m4_mini_16.get("HAYT_DRAW_SCALE"), "0.6");
        assert_eq!(m4_mini_16.get("HAYT_UPSCALER_MODE"), "balanced");
        assert_eq!(m4_mini_16.get("HAYT_FRAME_RATE"), "0");

        // 18 GB Apple 9 Pro shares conservative <= 18 GB caps (without Apple-10 direct textures).
        let m3_pro_18 = run_for(9, 18, ChipTier::Pro, false);
        assert_eq!(m3_pro_18.get("HAYT_CONSOLE"), "series-s");
        assert_eq!(m3_pro_18.get("HAYT_OUTPUT"), "1920x1080");
        assert_eq!(m3_pro_18.get("HAYT_RAYS"), "0");
        assert_eq!(m3_pro_18.get("HAYT_CROWD_DENSITY"), "0.4");
        assert_eq!(m3_pro_18.get("HAYT_TRAFFIC_DENSITY"), "0.4");
        assert_eq!(m3_pro_18.get("HAYT_DRAW_SCALE"), "0.6");
        assert_eq!(m3_pro_18.get("HAYT_UPSCALER_MODE"), "balanced");
        assert_eq!(m3_pro_18.get("HAYT_FRAME_RATE"), "0");
        assert_eq!(m3_pro_18.get("HAYT_METAL_GOVERNOR"), "1");
        assert_eq!(m3_pro_18.get("HAYT_METAL_KEPT_MIPS_MB"), "320");
        assert_eq!(m3_pro_18.get("HAYT_METAL_KEPT_MIPS_MOST_MB"), "2048");
        assert_eq!(m3_pro_18.get("HAYT_LEAN_SHADERS"), "1");
        assert_eq!(m3_pro_18.get("HAYT_SPILL_SHADERS"), "1");
        assert_eq!(m3_pro_18.get("HAYT_DIRECT_TEXTURES"), "0");

        // Fanless >= 24 GB Air: 720p Series S (stand-in on Apple 9, HW RT on Apple 10+),
        // sharing the fanless thermal-steady 50% scale + 20 FPS native cap.
        let m4_air_24 = run_for(9, 24, ChipTier::Base, true);
        assert_eq!(m4_air_24.get("HAYT_CONSOLE"), "series-s");
        assert_eq!(m4_air_24.get("HAYT_OUTPUT"), "1280x720");
        assert_eq!(m4_air_24.get("HAYT_RAYS"), "0");
        assert_eq!(m4_air_24.get("HAYT_CROWD_DENSITY"), "0.4");
        assert_eq!(m4_air_24.get("HAYT_TRAFFIC_DENSITY"), "0.4");
        assert_eq!(m4_air_24.get("HAYT_DRAW_SCALE"), "0.6");
        assert_eq!(m4_air_24.get("HAYT_UPSCALER_MODE"), "performance");
        assert_eq!(m4_air_24.get("HAYT_FRAME_RATE"), "20");
        assert!(m4_air_24.diagnostics.is_empty(), "{:?}", m4_air_24.diagnostics);

        let m5_air_24 = run_for(10, 24, ChipTier::Base, true);
        assert_eq!(m5_air_24.get("HAYT_CONSOLE"), "series-s");
        assert_eq!(m5_air_24.get("HAYT_OUTPUT"), "1280x720");
        assert_eq!(m5_air_24.get("HAYT_RAYS"), "1");
        assert_eq!(m5_air_24.get("HAYT_CROWD_DENSITY"), "0.5");
        assert_eq!(m5_air_24.get("HAYT_TRAFFIC_DENSITY"), "0.5");
        assert_eq!(m5_air_24.get("HAYT_DRAW_SCALE"), "0.7");
        assert_eq!(m5_air_24.get("HAYT_UPSCALER_MODE"), "performance");
        assert_eq!(m5_air_24.get("HAYT_FRAME_RATE"), "20");
        assert!(m5_air_24.diagnostics.is_empty(), "{:?}", m5_air_24.diagnostics);

        let m5_air_32 = run_for(10, 32, ChipTier::Base, true);
        assert_eq!(m5_air_32.get("HAYT_CONSOLE"), "series-s");
        assert_eq!(m5_air_32.get("HAYT_OUTPUT"), "1280x720");
        assert_eq!(m5_air_32.get("HAYT_RAYS"), "1");
        assert_eq!(m5_air_32.get("HAYT_UPSCALER_MODE"), "performance");
        assert_eq!(m5_air_32.get("HAYT_FRAME_RATE"), "20");
        assert!(m5_air_32.diagnostics.is_empty(), "{:?}", m5_air_32.diagnostics);

        // Active Base >= 24 GB & Apple 9 Pro >= 24 GB: Series S 1080p HW RT.
        let m5_base_24 = run_for(10, 24, ChipTier::Base, false);
        assert_eq!(m5_base_24.get("HAYT_CONSOLE"), "series-s");
        assert_eq!(m5_base_24.get("HAYT_OUTPUT"), "1920x1080");
        assert_eq!(m5_base_24.get("HAYT_RAYS"), "1");
        assert_eq!(m5_base_24.get("HAYT_CROWD_DENSITY"), "0.5");
        assert_eq!(m5_base_24.get("HAYT_TRAFFIC_DENSITY"), "0.5");
        assert_eq!(m5_base_24.get("HAYT_DRAW_SCALE"), "0.7");
        assert_eq!(m5_base_24.get("HAYT_UPSCALER_MODE"), "balanced");
        assert_eq!(m5_base_24.get("HAYT_FRAME_RATE"), "0");

        let m4_pro_24 = run_for(9, 24, ChipTier::Pro, false);
        assert_eq!(m4_pro_24.get("HAYT_CONSOLE"), "series-s");
        assert_eq!(m4_pro_24.get("HAYT_OUTPUT"), "1920x1080");
        assert_eq!(m4_pro_24.get("HAYT_RAYS"), "1");
        assert_eq!(m4_pro_24.get("HAYT_CROWD_DENSITY"), "0.5");
        assert_eq!(m4_pro_24.get("HAYT_TRAFFIC_DENSITY"), "0.5");
        assert_eq!(m4_pro_24.get("HAYT_DRAW_SCALE"), "0.7");
        assert_eq!(m4_pro_24.get("HAYT_UPSCALER_MODE"), "balanced");
        assert_eq!(m4_pro_24.get("HAYT_FRAME_RATE"), "0");

        // Apple 10+ Pro 24 GB: Series X 1080p HW RT (calibrated against 24 GB telemetry: tight but in-budget).
        let m5_pro_24 = run_for(10, 24, ChipTier::Pro, false);
        assert_eq!(m5_pro_24.get("HAYT_CONSOLE"), "series-x");
        assert_eq!(m5_pro_24.get("HAYT_OUTPUT"), "1920x1080");
        assert_eq!(m5_pro_24.get("HAYT_VIRTUAL_4K_UI"), "1");
        assert_eq!(m5_pro_24.get("HAYT_RAYS"), "1");
        assert_eq!(m5_pro_24.get("HAYT_CROWD_DENSITY"), "0.5");
        assert_eq!(m5_pro_24.get("HAYT_TRAFFIC_DENSITY"), "0.5");
        assert_eq!(m5_pro_24.get("HAYT_DRAW_SCALE"), "0.7");
        assert_eq!(m5_pro_24.get("HAYT_UPSCALER_MODE"), "balanced");
        assert_eq!(m5_pro_24.get("HAYT_FRAME_RATE"), "0");
        assert_eq!(m5_pro_24.get("HAYT_SHADER_CLEAN_PASSES"), "991");
        assert_eq!(m5_pro_24.get("HAYT_METAL_BUF_HEAP_MB"), "128");
        assert_eq!(m5_pro_24.get("HAYT_METAL_KEPT_MIPS_MB"), "512");
        assert_eq!(m5_pro_24.get("HAYT_DSTORAGE_MEMCACHE_MB"), "512");
        let m5_pro_24_mem = m5_pro_24.memory_estimate();
        assert_eq!(m5_pro_24_mem.status, FitStatus::Tight, "{m5_pro_24_mem:?}");
        assert_eq!(m5_pro_24_mem.overflow_mb, 0);

        // Apple 10+ Pro >= 36 GB & Apple 9+ Max/Ultra >= 32 GB: Series X 1440p + Virtual 4K UI + HW RT.
        let m5_pro_48 = run_for(10, 48, ChipTier::Pro, false);
        assert_eq!(m5_pro_48.get("HAYT_CONSOLE"), "series-x");
        assert_eq!(m5_pro_48.get("HAYT_OUTPUT"), "2560x1440");
        assert_eq!(m5_pro_48.get("HAYT_VIRTUAL_4K_UI"), "1");
        assert_eq!(m5_pro_48.get("HAYT_RAYS"), "1");
        assert_eq!(m5_pro_48.get("HAYT_CROWD_DENSITY"), "1.0");
        assert_eq!(m5_pro_48.get("HAYT_TRAFFIC_DENSITY"), "1.0");
        assert_eq!(m5_pro_48.get("HAYT_DRAW_SCALE"), "1.0");
        assert_eq!(m5_pro_48.get("HAYT_UPSCALER_MODE"), "balanced");
        assert_eq!(m5_pro_48.get("HAYT_FRAME_RATE"), "0");

        let m4_max_64 = run_for(9, 64, ChipTier::Max, false);
        assert_eq!(m4_max_64.get("HAYT_CONSOLE"), "series-x");
        assert_eq!(m4_max_64.get("HAYT_OUTPUT"), "2560x1440");
        assert_eq!(m4_max_64.get("HAYT_VIRTUAL_4K_UI"), "1");
        assert_eq!(m4_max_64.get("HAYT_RAYS"), "1");
        assert_eq!(m4_max_64.get("HAYT_CROWD_DENSITY"), "1.0");
        assert_eq!(m4_max_64.get("HAYT_TRAFFIC_DENSITY"), "1.0");
        assert_eq!(m4_max_64.get("HAYT_DRAW_SCALE"), "1.0");
        assert_eq!(m4_max_64.get("HAYT_SHADER_CLEAN_PASSES"), "991");
        assert_eq!(m4_max_64.memory_estimate().status, FitStatus::Comfortable);

        // Default on 64 GB M4 Max shares the exact shader_option_bitmask of seriesx-1440p-rt.
        let mut sx_overrides = BTreeMap::new();
        sx_overrides.insert("HAYT_SHADER_CLEAN_PASSES".to_owned(), "991".to_owned());
        sx_overrides.insert("HAYT_METALFX_CALM".to_owned(), "0.8".to_owned());
        sx_overrides.insert("HAYT_METALFX_CALM_EDGES".to_owned(), "1".to_owned());
        sx_overrides.insert("HAYT_METALFX_RIM".to_owned(), "1".to_owned());
        sx_overrides.insert("HAYT_METALFX_SOFT_LIGHT".to_owned(), "1".to_owned());
        sx_overrides.insert("HAYT_WIRE_OVERLAY".to_owned(), "1".to_owned());
        sx_overrides.insert("HAYT_WIRE_OVERLAY_ONCE".to_owned(), "1".to_owned());
        sx_overrides.insert("HAYT_WIRE_OVERLAY_SPREAD".to_owned(), "1".to_owned());
        sx_overrides.insert("HAYT_MTL4_FG_ASYNC_Q".to_owned(), "1".to_owned());
        let sx1440_pf = ProfileFile {
            name: "seriesx-1440p-rt".to_owned(),
            intent: UserIntentProfile {
                console: Some("series-x".to_owned()),
                output: Some("2560x1440".to_owned()),
                virtual_4k_ui: Some(true),
                upscaler: Some("metalfx".to_owned()),
                upscaler_mode: Some("balanced".to_owned()),
                frame_generation: Some(true),
                lighting: Some("1".to_owned()),
                ..Default::default()
            },
            experimental_overrides: sx_overrides,
            ..Default::default()
        };
        let sx1440 = resolve(&ResolveInput {
            host: m4_max_64.host.clone(),
            profile_file: Some(sx1440_pf),
            ..Default::default()
        });
        assert_eq!(m4_max_64.shader_option_bitmask(), sx1440.shader_option_bitmask());

        // Overriding HAYT_CONSOLE=series-s on 64 GB M4 Max default clamps 1440p/V4KUI down to 1080p.
        let mut s_env = BTreeMap::new();
        s_env.insert("HAYT_CONSOLE".to_owned(), "series-s".to_owned());
        let downgraded = resolve(&ResolveInput {
            host: m4_max_64.host,
            profile_file: Some(default_pf),
            explicit_env: s_env,
            ..Default::default()
        });
        assert_eq!(downgraded.get("HAYT_CONSOLE"), "series-s");
        assert_eq!(downgraded.get("HAYT_OUTPUT"), "1920x1080");
        assert_eq!(downgraded.get("HAYT_VIRTUAL_4K_UI"), "0");
        assert_eq!(downgraded.get("HAYT_SERIES_S_POOLS"), "fit");
    }

    #[test]
    fn series_x_non_4k_auto_enables_virtual_4k_ui_and_respects_overrides() {
        let default_pf = ProfileFile {
            name: "default".to_owned(),
            ..Default::default()
        };
        let a9_max_24 = resolve(&ResolveInput {
            host: HostCaps {
                gpu_family: 9,
                ram_gb: 24,
                chip_tier: ChipTier::Max,
                macos_major: 27,
                runtime: WineRuntime::Arm64Mast,
                fanless: false,
                ..HostCaps::default()
            },
            profile_file: Some(default_pf.clone()),
            ..Default::default()
        });
        assert_eq!(a9_max_24.get("HAYT_CONSOLE"), "series-x");
        assert_eq!(a9_max_24.get("HAYT_OUTPUT"), "1920x1080");
        assert_eq!(a9_max_24.get("HAYT_VIRTUAL_4K_UI"), "1");

        // Custom Series X non-4K profile omitting virtual_4k_ui auto-enables it.
        let custom_pf = ProfileFile {
            name: "custom-sx-1080p".to_owned(),
            intent: UserIntentProfile {
                console: Some("series-x".to_owned()),
                output: Some("1920x1080".to_owned()),
                virtual_4k_ui: None,
                ..Default::default()
            },
            ..Default::default()
        };
        let custom_resolved = resolve(&ResolveInput {
            host: a9_max_24.host.clone(),
            profile_file: Some(custom_pf),
            ..Default::default()
        });
        assert_eq!(custom_resolved.get("HAYT_VIRTUAL_4K_UI"), "1");

        // Explicit profile virtual_4k_ui = false keeps it off.
        let custom_off_pf = ProfileFile {
            name: "custom-sx-1080p-off".to_owned(),
            intent: UserIntentProfile {
                console: Some("series-x".to_owned()),
                output: Some("1920x1080".to_owned()),
                virtual_4k_ui: Some(false),
                ..Default::default()
            },
            ..Default::default()
        };
        let custom_off = resolve(&ResolveInput {
            host: a9_max_24.host.clone(),
            profile_file: Some(custom_off_pf),
            ..Default::default()
        });
        assert_eq!(custom_off.get("HAYT_VIRTUAL_4K_UI"), "0");

        // Explicit env HAYT_VIRTUAL_4K_UI=0 keeps it off.
        let mut off_env = BTreeMap::new();
        off_env.insert("HAYT_VIRTUAL_4K_UI".to_owned(), "0".to_owned());
        let env_off = resolve(&ResolveInput {
            host: a9_max_24.host.clone(),
            profile_file: Some(default_pf.clone()),
            explicit_env: off_env,
            ..Default::default()
        });
        assert_eq!(env_off.get("HAYT_VIRTUAL_4K_UI"), "0");

        // Default on 64 GB M4 Max overridden to 3840x2160 turns Virtual-4K UI off.
        let mut out_4k_env = BTreeMap::new();
        out_4k_env.insert("HAYT_OUTPUT".to_owned(), "3840x2160".to_owned());
        let out_4k = resolve(&ResolveInput {
            host: HostCaps {
                gpu_family: 9,
                ram_gb: 64,
                chip_tier: ChipTier::Max,
                macos_major: 27,
                runtime: WineRuntime::Arm64Mast,
                fanless: false,
                ..HostCaps::default()
            },
            profile_file: Some(default_pf),
            explicit_env: out_4k_env,
            ..Default::default()
        });
        assert_eq!(out_4k.get("HAYT_CONSOLE"), "series-x");
        assert_eq!(out_4k.get("HAYT_OUTPUT"), "3840x2160");
        assert_eq!(out_4k.get("HAYT_VIRTUAL_4K_UI"), "0");
    }

    #[test]
    fn prewarm_defaults_to_auto_and_shader_hash_ignores_output_resolution() {
        let base = resolve(&ResolveInput::default());
        assert_eq!(base.get("HAYT_PREWARM"), "auto");

        let with_res = |out: &str| {
            let mut env = BTreeMap::new();
            env.insert("HAYT_OUTPUT".to_owned(), out.to_owned());
            resolve(&ResolveInput {
                explicit_env: env,
                ..Default::default()
            })
        };
        assert_eq!(
            with_res("1920x1080").shader_hash(),
            with_res("2304x1440").shader_hash(),
        );
        assert_eq!(
            with_res("2304x1440").shader_hash(),
            with_res("2560x1440").shader_hash(),
        );

        let mut rays_env = BTreeMap::new();
        rays_env.insert("HAYT_RAYS".to_owned(), "1".to_owned());
        let with_rays = resolve(&ResolveInput {
            explicit_env: rays_env,
            ..Default::default()
        });
        assert_ne!(base.shader_hash(), with_rays.shader_hash());

        let mut pro_env = BTreeMap::new();
        pro_env.insert("HAYT_PRO_LOOK".to_owned(), "1".to_owned());
        let with_pro = resolve(&ResolveInput {
            explicit_env: pro_env,
            ..Default::default()
        });
        assert_ne!(base.shader_hash(), with_pro.shader_hash());
        assert!(base.format_json().contains("\"shader_hash\": "));
    }

    #[test]
    fn redstone_fg_labels_memory_breakdown_and_manifest_line() {
        let mut env = BTreeMap::new();
        env.insert("HAYT_METALFX_FG".to_owned(), "redstone".to_owned());
        env.insert("HAYT_FSR4".to_owned(), "0".to_owned());
        let resolved = resolve(&ResolveInput {
            host: HostCaps {
                gpu_family: 9,
                ram_gb: 64,
                macos_major: 27,
                redstone_installed: true,
                ..HostCaps::default()
            },
            explicit_env: env,
            ..Default::default()
        });
        assert!(
            resolved.manifest_line().contains(" fg=redstone "),
            "expected fg=redstone in manifest: {}",
            resolved.manifest_line()
        );
        let mem = resolved.memory_estimate();
        assert!(
            mem.breakdown
                .iter()
                .any(|item| item.id == "upscaler_fg" && item.label == "AMD Redstone Frame Generation"),
            "expected Redstone memory label: {:?}",
            mem.breakdown
        );
    }

    #[test]
    fn no_hang_watchdog_defaults_on_and_allows_opt_out() {
        let base = resolve(&ResolveInput::default());
        assert_eq!(base.get("HAYT_NO_HANG_WATCHDOG"), "1");
        assert_eq!(
            base.entries["HAYT_NO_HANG_WATCHDOG"].source,
            ValueSource::CompiledDefault
        );

        let mut env = BTreeMap::new();
        env.insert("HAYT_NO_HANG_WATCHDOG".to_owned(), "0".to_owned());
        let overridden = resolve(&ResolveInput {
            explicit_env: env,
            ..Default::default()
        });
        assert_eq!(overridden.get("HAYT_NO_HANG_WATCHDOG"), "0");
    }

    #[test]
    fn fg_multiplier_and_pacing_normalize_and_clamp() {
        let host = HostCaps {
            gpu_family: 9,
            ram_gb: 64,
            macos_major: 27,
            redstone_installed: true,
            ..HostCaps::default()
        };
        for (raw, want, want_manifest) in [
            ("2", "2", " fg=redstone "),
            ("2x", "2", " fg=redstone "),
            ("3", "3", " fg=redstone/3x "),
            ("3X", "3", " fg=redstone/3x "),
            ("4", "4", " fg=redstone/4x "),
            ("4x", "4", " fg=redstone/4x "),
            ("auto", "auto", " fg=redstone/auto "),
            ("AUTO", "auto", " fg=redstone/auto "),
        ] {
            let mut env = BTreeMap::new();
            env.insert("HAYT_METALFX_FG".to_owned(), "redstone".to_owned());
            env.insert("HAYT_FG_MULTIPLIER".to_owned(), raw.to_owned());
            let r = resolve(&ResolveInput { host: host.clone(), explicit_env: env, ..Default::default() });
            assert_eq!(r.get("HAYT_FG_MULTIPLIER"), want, "raw={raw:?}");
            assert!(r.manifest_line().contains(want_manifest), "{}", r.manifest_line());
        }

        // Invalid value warns and falls back to 2.
        let mut bad_env = BTreeMap::new();
        bad_env.insert("HAYT_METALFX_FG".to_owned(), "redstone".to_owned());
        bad_env.insert("HAYT_FG_MULTIPLIER".to_owned(), "5x".to_owned());
        let bad = resolve(&ResolveInput { host: host.clone(), explicit_env: bad_env, ..Default::default() });
        assert_eq!(bad.get("HAYT_FG_MULTIPLIER"), "2");
        assert!(matches!(bad.entries["HAYT_FG_MULTIPLIER"].source, ValueSource::Fallback(_)));

        // Auto multiplier with FPS cap 120 stays redstone/auto; below 60 pauses FG and clamps to 2.
        let mut auto_120_env = BTreeMap::new();
        auto_120_env.insert("HAYT_METALFX_FG".to_owned(), "redstone".to_owned());
        auto_120_env.insert("HAYT_FG_MULTIPLIER".to_owned(), "auto".to_owned());
        auto_120_env.insert("HAYT_FPS_CAP".to_owned(), "120".to_owned());
        let auto_120 = resolve(&ResolveInput { host: host.clone(), explicit_env: auto_120_env, ..Default::default() });
        assert_eq!(auto_120.get("HAYT_METALFX_FG"), "redstone");
        assert_eq!(auto_120.get("HAYT_FG_MULTIPLIER"), "auto");
        assert!(auto_120.manifest_line().contains(" fg=redstone/auto "), "{}", auto_120.manifest_line());

        let mut auto_40_env = BTreeMap::new();
        auto_40_env.insert("HAYT_METALFX_FG".to_owned(), "redstone".to_owned());
        auto_40_env.insert("HAYT_FG_MULTIPLIER".to_owned(), "auto".to_owned());
        auto_40_env.insert("HAYT_FPS_CAP".to_owned(), "40".to_owned());
        let auto_40 = resolve(&ResolveInput { host: host.clone(), explicit_env: auto_40_env, ..Default::default() });
        assert_eq!(auto_40.get("HAYT_METALFX_FG"), "0");
        assert_eq!(auto_40.get("HAYT_FG_MULTIPLIER"), "2");

        // Non-Redstone FG clamps 3/4 back to 2.
        let mut mfx_env = BTreeMap::new();
        mfx_env.insert("HAYT_METALFX_FG".to_owned(), "1".to_owned());
        mfx_env.insert("HAYT_FG_MULTIPLIER".to_owned(), "4".to_owned());
        let mfx = resolve(&ResolveInput { host: host.clone(), explicit_env: mfx_env, ..Default::default() });
        assert_eq!(mfx.get("HAYT_FG_MULTIPLIER"), "2");
        assert!(matches!(mfx.entries["HAYT_FG_MULTIPLIER"].source, ValueSource::Fallback(_)));

        // Pacing normalization.
        for (raw, want) in [("0", "0"), ("off", "0"), ("old", "0"), ("1", "1"), ("on", "1"), ("auto", "1")] {
            let mut p_env = BTreeMap::new();
            p_env.insert("HAYT_FG_PACING".to_owned(), raw.to_owned());
            let p = resolve(&ResolveInput { host: host.clone(), explicit_env: p_env, ..Default::default() });
            assert_eq!(p.get("HAYT_FG_PACING"), want, "raw={raw:?}");
        }
    }

    #[test]
    fn fg_extrapolate_normalizes_and_clamps_without_redstone() {
        let host = HostCaps {
            gpu_family: 9,
            ram_gb: 64,
            macos_major: 27,
            redstone_installed: true,
            ..HostCaps::default()
        };

        let def = resolve(&ResolveInput { host: host.clone(), ..Default::default() });
        assert_eq!(def.get("HAYT_FG_EXTRAPOLATE"), "0");

        for raw in ["1", "on", "true", "yes"] {
            let mut env = BTreeMap::new();
            env.insert("HAYT_METALFX_FG".to_owned(), "redstone".to_owned());
            env.insert("HAYT_FG_EXTRAPOLATE".to_owned(), raw.to_owned());
            let r = resolve(&ResolveInput { host: host.clone(), explicit_env: env, ..Default::default() });
            assert_eq!(r.get("HAYT_FG_EXTRAPOLATE"), "1", "raw={raw:?}");
            assert!(r.manifest_line().contains(" fg=redstone/extrap "), "{}", r.manifest_line());
        }

        let mut bad_env = BTreeMap::new();
        bad_env.insert("HAYT_METALFX_FG".to_owned(), "redstone".to_owned());
        bad_env.insert("HAYT_FG_EXTRAPOLATE".to_owned(), "maybe".to_owned());
        let bad = resolve(&ResolveInput { host: host.clone(), explicit_env: bad_env, ..Default::default() });
        assert_eq!(bad.get("HAYT_FG_EXTRAPOLATE"), "0");
        assert!(matches!(bad.entries["HAYT_FG_EXTRAPOLATE"].source, ValueSource::Fallback("invalid-fg-extrapolate")));

        let mut mfx_env = BTreeMap::new();
        mfx_env.insert("HAYT_METALFX_FG".to_owned(), "1".to_owned());
        mfx_env.insert("HAYT_FG_EXTRAPOLATE".to_owned(), "1".to_owned());
        let mfx = resolve(&ResolveInput { host: host.clone(), explicit_env: mfx_env, ..Default::default() });
        assert_eq!(mfx.get("HAYT_FG_EXTRAPOLATE"), "0");
        assert!(matches!(mfx.entries["HAYT_FG_EXTRAPOLATE"].source, ValueSource::Fallback("fg-extrapolate-requires-redstone")));

        let mut cap_env = BTreeMap::new();
        cap_env.insert("HAYT_METALFX_FG".to_owned(), "redstone".to_owned());
        cap_env.insert("HAYT_FG_EXTRAPOLATE".to_owned(), "1".to_owned());
        cap_env.insert("HAYT_FPS_CAP".to_owned(), "40".to_owned());
        let cap = resolve(&ResolveInput { host, explicit_env: cap_env, ..Default::default() });
        assert_eq!(cap.get("HAYT_METALFX_FG"), "0");
        assert_eq!(cap.get("HAYT_FG_EXTRAPOLATE"), "0");
    }

    #[test]
    fn safe_16gb_profile_uses_conservative_density_and_hw_wire_policy() {
        let profile: ProfileFile = toml::from_str(include_str!("../../../profiles/16gb-safe.toml"))
            .expect("profiles/16gb-safe.toml must parse cleanly");

        let a7 = resolve(&ResolveInput {
            host: HostCaps {
                gpu_family: 7,
                ram_gb: 16,
                macos_major: 27,
                runtime: WineRuntime::Arm64Mast,
                ..HostCaps::default()
            },
            profile_file: Some(profile.clone()),
            ..Default::default()
        });
        assert_eq!(a7.get("HAYT_CONSOLE"), "series-s");
        assert_eq!(a7.get("HAYT_RAYS"), "0");
        assert_eq!(a7.get("HAYT_CROWD_DENSITY"), "0.3");
        assert_eq!(a7.get("HAYT_TRAFFIC_DENSITY"), "0.3");
        assert_eq!(a7.get("HAYT_DRAW_SCALE"), "0.5");
        assert_eq!(a7.get("HAYT_WIRE_OVERLAY"), "0");

        let a10 = resolve(&ResolveInput {
            host: HostCaps {
                gpu_family: 10,
                ram_gb: 16,
                macos_major: 27,
                runtime: WineRuntime::Arm64Mast,
                ..HostCaps::default()
            },
            profile_file: Some(profile),
            ..Default::default()
        });
        assert_eq!(a10.get("HAYT_CROWD_DENSITY"), "0.3");
        assert_eq!(a10.get("HAYT_TRAFFIC_DENSITY"), "0.3");
        assert_eq!(a10.get("HAYT_DRAW_SCALE"), "0.5");
        assert_eq!(a10.get("HAYT_WIRE_OVERLAY"), "1");
    }

    #[test]
    fn m5_gets_neural_redstone_and_the_rt_lane() {
        let resolve_for = |gpu_family, macos_major, fg: &str| {
            let host = HostCaps { gpu_family, ram_gb: 64, macos_major, redstone_installed: true, ..HostCaps::default() };
            let env = BTreeMap::from([("HAYT_METALFX_FG".to_owned(), fg.to_owned())]);
            resolve(&ResolveInput { host, explicit_env: env, ..Default::default() })
        };
        let m5 = resolve_for(10, 26, "redstone");
        assert_eq!(m5.get("HAYT_REDSTONE_NEURAL"), "3");
        assert_eq!(m5.get("HAYT_MTL4_RT_LANE"), "1");
        assert_eq!(resolve_for(10, 26, "1").get("HAYT_REDSTONE_NEURAL"), "0");
        assert_eq!(resolve_for(10, 15, "redstone").get("HAYT_MTL4_RT_LANE"), "");
        assert_eq!(resolve_for(9, 26, "redstone").get("HAYT_MTL4_RT_LANE"), "");
    }

    #[test]
    fn redstone_neural_normalizes_clamps_and_formats_manifest() {
        let host = HostCaps {
            gpu_family: 9,
            ram_gb: 64,
            macos_major: 27,
            redstone_installed: true,
            ..HostCaps::default()
        };
        for (raw, mult, want, want_manifest) in [
            ("off", "2", "0", " fg=redstone "),
            ("0", "3", "0", " fg=redstone/3x "),
            ("on", "2", "1", " fg=redstone/ane "),
            ("1", "3", "1", " fg=redstone/3x/ane "),
            ("force", "4", "2", " fg=redstone/4x/ane-force "),
            ("worker", "3", "3", " fg=redstone/3x/ane-worker "),
            ("3", "2", "3", " fg=redstone/ane-worker "),
        ] {
            let mut env = BTreeMap::new();
            env.insert("HAYT_METALFX_FG".to_owned(), "redstone".to_owned());
            env.insert("HAYT_FG_MULTIPLIER".to_owned(), mult.to_owned());
            env.insert("HAYT_REDSTONE_NEURAL".to_owned(), raw.to_owned());
            let r = resolve(&ResolveInput { host: host.clone(), explicit_env: env, ..Default::default() });
            assert_eq!(r.get("HAYT_REDSTONE_NEURAL"), want, "raw={raw:?}");
            assert!(r.manifest_line().contains(want_manifest), "{}", r.manifest_line());
        }

        // Invalid value warns and falls back to 0.
        let mut bad_env = BTreeMap::new();
        bad_env.insert("HAYT_METALFX_FG".to_owned(), "redstone".to_owned());
        bad_env.insert("HAYT_REDSTONE_NEURAL".to_owned(), "bogus".to_owned());
        let bad = resolve(&ResolveInput { host: host.clone(), explicit_env: bad_env, ..Default::default() });
        assert_eq!(bad.get("HAYT_REDSTONE_NEURAL"), "0");
        assert!(matches!(bad.entries["HAYT_REDSTONE_NEURAL"].source, ValueSource::Fallback(_)));

        // Non-Redstone FG clamps ANE back to 0.
        let mut mfx_env = BTreeMap::new();
        mfx_env.insert("HAYT_METALFX_FG".to_owned(), "1".to_owned());
        mfx_env.insert("HAYT_REDSTONE_NEURAL".to_owned(), "worker".to_owned());
        let mfx = resolve(&ResolveInput { host: host.clone(), explicit_env: mfx_env, ..Default::default() });
        assert_eq!(mfx.get("HAYT_REDSTONE_NEURAL"), "0");
        assert!(matches!(mfx.entries["HAYT_REDSTONE_NEURAL"].source, ValueSource::Fallback(_)));
    }

    #[test]
    fn apple7_8_clamps_profile_wire_overlay_off_but_respects_explicit_env() {
        let default_pf: ProfileFile = toml::from_str(include_str!("../../../profiles/default.toml"))
            .expect("profiles/default.toml must parse cleanly");
        let sx_pf: ProfileFile = toml::from_str(include_str!("../../../profiles/seriesx-1440p-rt.toml"))
            .expect("profiles/seriesx-1440p-rt.toml must parse cleanly");

        for gpu_family in [7u32, 8] {
            for pf in [&default_pf, &sx_pf] {
                let r = resolve(&ResolveInput {
                    host: HostCaps {
                        gpu_family,
                        ram_gb: 16,
                        macos_major: 27,
                        runtime: WineRuntime::Arm64Mast,
                        ..HostCaps::default()
                    },
                    profile_file: Some(pf.clone()),
                    ..Default::default()
                });
                assert_eq!(
                    r.get("HAYT_WIRE_OVERLAY"),
                    "0",
                    "apple{gpu_family} {} should clamp profile wire overlay off",
                    pf.name
                );
            }
        }

        // Explicit user opt-in on Apple 7 must still be respected.
        let mut opt_in = BTreeMap::new();
        opt_in.insert("HAYT_WIRE_OVERLAY".to_owned(), "1".to_owned());
        let a7_explicit = resolve(&ResolveInput {
            host: HostCaps {
                gpu_family: 7,
                ram_gb: 16,
                macos_major: 27,
                runtime: WineRuntime::Arm64Mast,
                ..HostCaps::default()
            },
            profile_file: Some(default_pf.clone()),
            explicit_env: opt_in,
            ..Default::default()
        });
        assert_eq!(a7_explicit.get("HAYT_WIRE_OVERLAY"), "1");

        // Apple 10+ gets HAYT_METALFX_FG_FLOW_DIV=4 matching Apple 9.
        let m5_def = resolve(&ResolveInput {
            host: HostCaps {
                gpu_family: 10,
                ram_gb: 16,
                macos_major: 27,
                runtime: WineRuntime::Arm64Mast,
                ..HostCaps::default()
            },
            profile_file: Some(default_pf.clone()),
            ..Default::default()
        });
        assert_eq!(m5_def.get("HAYT_METALFX_FG_FLOW_DIV"), "4");

        // Apple 7-8 `16gb-safe` enables HAYT_METAL_TEX_MIP_DROP=1 by default, leaving `default`,
        // Apple 9+, and explicit `HAYT_METAL_TEX_MIP_DROP=0` overrides untouched.
        let safe16_pf: ProfileFile = toml::from_str(include_str!("../../../profiles/16gb-safe.toml"))
            .expect("profiles/16gb-safe.toml must parse cleanly");
        for gpu_family in [7u32, 8] {
            let safe = resolve(&ResolveInput {
                host: HostCaps {
                    gpu_family,
                    ram_gb: 16,
                    macos_major: 27,
                    runtime: WineRuntime::Arm64Mast,
                    ..HostCaps::default()
                },
                profile_file: Some(safe16_pf.clone()),
                ..Default::default()
            });
            assert_eq!(safe.get("HAYT_METAL_TEX_MIP_DROP"), "1");

            let def = resolve(&ResolveInput {
                host: HostCaps {
                    gpu_family,
                    ram_gb: 16,
                    macos_major: 27,
                    runtime: WineRuntime::Arm64Mast,
                    ..HostCaps::default()
                },
                profile_file: Some(default_pf.clone()),
                ..Default::default()
            });
            assert_eq!(def.get("HAYT_METAL_TEX_MIP_DROP"), "");
        }
        let mut mip_off = BTreeMap::new();
        mip_off.insert("HAYT_METAL_TEX_MIP_DROP".to_owned(), "0".to_owned());
        let safe_override = resolve(&ResolveInput {
            host: HostCaps {
                gpu_family: 7,
                ram_gb: 16,
                macos_major: 27,
                runtime: WineRuntime::Arm64Mast,
                ..HostCaps::default()
            },
            profile_file: Some(safe16_pf.clone()),
            explicit_env: mip_off,
            ..Default::default()
        });
        assert_eq!(safe_override.get("HAYT_METAL_TEX_MIP_DROP"), "0");
        for gpu_family in [9u32, 10] {
            let safe_modern = resolve(&ResolveInput {
                host: HostCaps {
                    gpu_family,
                    ram_gb: 16,
                    macos_major: 27,
                    runtime: WineRuntime::Arm64Mast,
                    ..HostCaps::default()
                },
                profile_file: Some(safe16_pf.clone()),
                ..Default::default()
            });
            assert_eq!(safe_modern.get("HAYT_METAL_TEX_MIP_DROP"), "");
        }

        // Apple 9-10 keep profile wire overlay enabled unchanged.
        for gpu_family in [9u32, 10] {
            for pf in [&default_pf, &sx_pf] {
                let r = resolve(&ResolveInput {
                    host: HostCaps {
                        gpu_family,
                        ram_gb: 64,
                        macos_major: 27,
                        runtime: WineRuntime::Arm64Mast,
                        ..HostCaps::default()
                    },
                    profile_file: Some(pf.clone()),
                    ..Default::default()
                });
                assert_eq!(
                    r.get("HAYT_WIRE_OVERLAY"),
                    "1",
                    "apple{gpu_family} {} should keep profile wire overlay on",
                    pf.name
                );
            }
        }
    }

    #[test]
    fn safe_16gb_profile_enables_ane_worker_on_apple9_plus_redstone_and_adjusts_memory_estimate() {
        let safe_pf: ProfileFile = toml::from_str(include_str!("../../../profiles/16gb-safe.toml"))
            .expect("profiles/16gb-safe.toml must parse cleanly");

        // Apple 9 and 10 with Redstone installed resolve to ANE worker ("3") with zero warnings.
        for gpu_family in [9u32, 10] {
            let r = resolve(&ResolveInput {
                host: HostCaps {
                    gpu_family,
                    ram_gb: 16,
                    macos_major: 27,
                    runtime: WineRuntime::Arm64Mast,
                    redstone_installed: true,
                    fanless: gpu_family == 10,
                    ..HostCaps::default()
                },
                profile_file: Some(safe_pf.clone()),
                ..Default::default()
            });
            assert_eq!(r.get("HAYT_METALFX_FG"), "redstone");
            assert_eq!(r.get("HAYT_REDSTONE_NEURAL"), "3");
            assert!(r.manifest_line().contains(" fg=redstone/ane-worker "));
            assert!(!r.has_conflicts(), "unexpected diagnostics: {:?}", r.diagnostics);

            let mem_ane = r.memory_estimate();
            assert!(
                mem_ane
                    .breakdown
                    .iter()
                    .any(|b| b.id == "upscaler_fg" && b.label.contains("ANE worker")),
                "expected ANE worker label in breakdown: {:?}",
                mem_ane.breakdown
            );

            // Explicit override back to GPU ("0") must be respected and increase estimated high_mb.
            let mut env_off = BTreeMap::new();
            env_off.insert("HAYT_REDSTONE_NEURAL".to_owned(), "0".to_owned());
            let r_gpu = resolve(&ResolveInput {
                host: HostCaps {
                    gpu_family,
                    ram_gb: 16,
                    macos_major: 27,
                    runtime: WineRuntime::Arm64Mast,
                    redstone_installed: true,
                    fanless: gpu_family == 10,
                    ..HostCaps::default()
                },
                profile_file: Some(safe_pf.clone()),
                explicit_env: env_off,
                ..Default::default()
            });
            assert_eq!(r_gpu.get("HAYT_REDSTONE_NEURAL"), "0");
            assert!(mem_ane.high_mb < r_gpu.memory_estimate().high_mb);
        }

        // Apple 7-8 (even if Redstone installed) and Apple 10 without Redstone clamp silently to "0".
        for (gpu_family, redstone_installed) in [(7u32, true), (8, true), (10, false)] {
            let r = resolve(&ResolveInput {
                host: HostCaps {
                    gpu_family,
                    ram_gb: 16,
                    macos_major: 27,
                    runtime: WineRuntime::Arm64Mast,
                    redstone_installed,
                    ..HostCaps::default()
                },
                profile_file: Some(safe_pf.clone()),
                ..Default::default()
            });
            assert_eq!(r.get("HAYT_REDSTONE_NEURAL"), "0");
            assert!(!r.has_conflicts(), "unexpected diagnostics: {:?}", r.diagnostics);
        }
    }

    #[test]
    fn fps_cap_coordinates_frame_generation_and_respects_explicit_frame_rate() {
        let host = HostCaps {
            gpu_family: 9,
            ram_gb: 64,
            macos_major: 27,
            redstone_installed: true,
            ..HostCaps::default()
        };

        // Below 60 FPS pauses FG, resets multiplier to 2, clears ANE worker, and sets native limit directly.
        let mut env40 = BTreeMap::new();
        env40.insert("HAYT_METALFX_FG".to_owned(), "redstone".to_owned());
        env40.insert("HAYT_FG_MULTIPLIER".to_owned(), "3".to_owned());
        env40.insert("HAYT_REDSTONE_NEURAL".to_owned(), "worker".to_owned());
        env40.insert("HAYT_FPS_CAP".to_owned(), "40".to_owned());
        let r40 = resolve(&ResolveInput { host: host.clone(), explicit_env: env40, ..Default::default() });
        assert_eq!(r40.get("HAYT_FPS_CAP"), "40");
        assert_eq!(r40.get("HAYT_FRAME_RATE"), "40");
        assert_eq!(r40.get("HAYT_METALFX_FG"), "0");
        assert_eq!(r40.get("HAYT_FG_MULTIPLIER"), "2");
        assert_eq!(r40.get("HAYT_REDSTONE_NEURAL"), "0");
        assert!(!r40.has_conflicts(), "unexpected diagnostics: {:?}", r40.diagnostics);

        // 60 FPS with 4x requested keeps Redstone at 2x and native 30 FPS.
        let mut env60 = BTreeMap::new();
        env60.insert("HAYT_METALFX_FG".to_owned(), "redstone".to_owned());
        env60.insert("HAYT_FG_MULTIPLIER".to_owned(), "4".to_owned());
        env60.insert("HAYT_FPS_CAP".to_owned(), "60".to_owned());
        let r60 = resolve(&ResolveInput { host: host.clone(), explicit_env: env60, ..Default::default() });
        assert_eq!(r60.get("HAYT_METALFX_FG"), "redstone");
        assert_eq!(r60.get("HAYT_FG_MULTIPLIER"), "2");
        assert_eq!(r60.get("HAYT_FRAME_RATE"), "30");

        // 80 FPS with 2x paces native 40 FPS.
        let mut env80 = BTreeMap::new();
        env80.insert("HAYT_METALFX_FG".to_owned(), "redstone".to_owned());
        env80.insert("HAYT_FPS_CAP".to_owned(), "80".to_owned());
        let r80 = resolve(&ResolveInput { host: host.clone(), explicit_env: env80, ..Default::default() });
        assert_eq!(r80.get("HAYT_FRAME_RATE"), "40");
        assert_eq!(r80.get("HAYT_FG_MULTIPLIER"), "2");

        // 90 FPS with 4x clamps to 3x @ 30 native; with 2x paces 45 native.
        let mut env90_4 = BTreeMap::new();
        env90_4.insert("HAYT_METALFX_FG".to_owned(), "redstone".to_owned());
        env90_4.insert("HAYT_FG_MULTIPLIER".to_owned(), "4".to_owned());
        env90_4.insert("HAYT_FPS_CAP".to_owned(), "90".to_owned());
        let r90_4 = resolve(&ResolveInput { host: host.clone(), explicit_env: env90_4, ..Default::default() });
        assert_eq!(r90_4.get("HAYT_FG_MULTIPLIER"), "3");
        assert_eq!(r90_4.get("HAYT_FRAME_RATE"), "30");

        let mut env90_2 = BTreeMap::new();
        env90_2.insert("HAYT_METALFX_FG".to_owned(), "redstone".to_owned());
        env90_2.insert("HAYT_FG_MULTIPLIER".to_owned(), "2".to_owned());
        env90_2.insert("HAYT_FPS_CAP".to_owned(), "90".to_owned());
        let r90_2 = resolve(&ResolveInput { host: host.clone(), explicit_env: env90_2, ..Default::default() });
        assert_eq!(r90_2.get("HAYT_FG_MULTIPLIER"), "2");
        assert_eq!(r90_2.get("HAYT_FRAME_RATE"), "45");

        // 120 FPS keeps 2x/3x/4x at 60/40/30 native.
        for (mult, want_native) in [("2", "60"), ("3", "40"), ("4", "30")] {
            let mut env120 = BTreeMap::new();
            env120.insert("HAYT_METALFX_FG".to_owned(), "redstone".to_owned());
            env120.insert("HAYT_FG_MULTIPLIER".to_owned(), mult.to_owned());
            env120.insert("HAYT_FPS_CAP".to_owned(), "120".to_owned());
            let r120 = resolve(&ResolveInput { host: host.clone(), explicit_env: env120, ..Default::default() });
            assert_eq!(r120.get("HAYT_FG_MULTIPLIER"), mult);
            assert_eq!(r120.get("HAYT_FRAME_RATE"), want_native);
        }

        // 60 FPS with FG explicitly off stays native 60.
        let mut env_nofg = BTreeMap::new();
        env_nofg.insert("HAYT_METALFX_FG".to_owned(), "0".to_owned());
        env_nofg.insert("HAYT_FPS_CAP".to_owned(), "60".to_owned());
        let r_nofg = resolve(&ResolveInput { host: host.clone(), explicit_env: env_nofg, ..Default::default() });
        assert_eq!(r_nofg.get("HAYT_METALFX_FG"), "0");
        assert_eq!(r_nofg.get("HAYT_FRAME_RATE"), "60");

        // Explicit HAYT_FRAME_RATE takes precedence over HAYT_FPS_CAP.
        let mut env_explicit = BTreeMap::new();
        env_explicit.insert("HAYT_METALFX_FG".to_owned(), "redstone".to_owned());
        env_explicit.insert("HAYT_FPS_CAP".to_owned(), "60".to_owned());
        env_explicit.insert("HAYT_FRAME_RATE".to_owned(), "45".to_owned());
        let r_exp = resolve(&ResolveInput { host: host.clone(), explicit_env: env_explicit, ..Default::default() });
        assert_eq!(r_exp.get("HAYT_FRAME_RATE"), "45");
        assert_eq!(r_exp.get("HAYT_METALFX_FG"), "redstone");

        // Invalid HAYT_FPS_CAP falls back to 0 with warning.
        for bad_val in ["5", "abc"] {
            let mut env_bad = BTreeMap::new();
            env_bad.insert("HAYT_FPS_CAP".to_owned(), bad_val.to_owned());
            let r_bad = resolve(&ResolveInput { host: host.clone(), explicit_env: env_bad, ..Default::default() });
            assert_eq!(r_bad.get("HAYT_FPS_CAP"), "0", "bad_val={bad_val:?}");
            assert!(matches!(r_bad.entries["HAYT_FPS_CAP"].source, ValueSource::Fallback(_)));
        }

        // `uncapped` lifts the title's own 30 FPS limit to 240 while preserving FG settings.
        let mut env_uncap = BTreeMap::new();
        env_uncap.insert("HAYT_METALFX_FG".to_owned(), "redstone".to_owned());
        env_uncap.insert("HAYT_FG_MULTIPLIER".to_owned(), "3".to_owned());
        env_uncap.insert("HAYT_REDSTONE_NEURAL".to_owned(), "worker".to_owned());
        env_uncap.insert("HAYT_FPS_CAP".to_owned(), "uncapped".to_owned());
        let r_uncap = resolve(&ResolveInput { host: host.clone(), explicit_env: env_uncap, ..Default::default() });
        assert_eq!(r_uncap.get("HAYT_FPS_CAP"), "uncapped");
        assert_eq!(r_uncap.get("HAYT_FRAME_RATE"), "240");
        assert_eq!(r_uncap.get("HAYT_METALFX_FG"), "redstone");
        assert_eq!(r_uncap.get("HAYT_FG_MULTIPLIER"), "3");
        assert_eq!(r_uncap.get("HAYT_REDSTONE_NEURAL"), "3");

        // `off`, `default`, and `0` keep the title's own limit (HAYT_FRAME_RATE=0).
        for keep_val in ["off", "default", "0"] {
            let mut env_keep = BTreeMap::new();
            env_keep.insert("HAYT_FPS_CAP".to_owned(), keep_val.to_owned());
            let r_keep = resolve(&ResolveInput { host: host.clone(), explicit_env: env_keep, ..Default::default() });
            assert_eq!(r_keep.get("HAYT_FPS_CAP"), "0", "keep_val={keep_val:?}");
            assert_eq!(r_keep.get("HAYT_FRAME_RATE"), "0", "keep_val={keep_val:?}");
        }

        // Explicit HAYT_FRAME_RATE takes precedence over HAYT_FPS_CAP=uncapped.
        let mut env_uncap_exp = BTreeMap::new();
        env_uncap_exp.insert("HAYT_FPS_CAP".to_owned(), "uncapped".to_owned());
        env_uncap_exp.insert("HAYT_FRAME_RATE".to_owned(), "60".to_owned());
        let r_uncap_exp = resolve(&ResolveInput { host: host.clone(), explicit_env: env_uncap_exp, ..Default::default() });
        assert_eq!(r_uncap_exp.get("HAYT_FRAME_RATE"), "60");
        assert!(r_uncap_exp.diagnostics.iter().any(|d| d.key == "HAYT_FPS_CAP"));

        // `uncapped` overrides a fanless Air's HardwarePolicy HAYT_FRAME_RATE=20.
        let air_host = HostCaps {
            gpu_family: 10,
            ram_gb: 16,
            macos_major: 27,
            fanless: true,
            chip_tier: ChipTier::Base,
            ..HostCaps::default()
        };
        let mut air_uncap = BTreeMap::new();
        air_uncap.insert("HAYT_FPS_CAP".to_owned(), "uncapped".to_owned());
        let r_air = resolve(&ResolveInput { host: air_host, explicit_env: air_uncap, ..Default::default() });
        assert_eq!(r_air.get("HAYT_FRAME_RATE"), "240");
    }

    #[test]
    fn parse_loader_sdk_major_handles_macho_headers() {
        let legacy = "\
Load command 10
      cmd LC_BUILD_VERSION
  cmdsize 32
 platform 1
    minos 12.0
      sdk 12.3
Load command 11
";
        assert_eq!(parse_loader_sdk_major(legacy), Some(12));

        let modern = "\
Load command 11
      cmd LC_BUILD_VERSION
  cmdsize 32
 platform 1
    minos 27.2
      sdk 27.2
Load command 12
";
        assert_eq!(parse_loader_sdk_major(modern), Some(27));

        let old_cmd = "\
Load command 9
      cmd LC_VERSION_MIN_MACOSX
  cmdsize 16
  version 12.0
      sdk 12.0
Load command 10
";
        assert_eq!(parse_loader_sdk_major(old_cmd), Some(12));
        assert_eq!(parse_loader_sdk_major(""), None);
        assert_eq!(parse_loader_sdk_major("is not an object file\n"), None);
    }

    #[test]
    fn no_rt_auto_enables_probe_ray_init_unless_overridden() {
        let host = HostCaps {
            gpu_family: 9,
            ram_gb: 64,
            macos_major: 27,
            ..HostCaps::default()
        };

        let mut no_rt = BTreeMap::new();
        no_rt.insert("HAYT_RAYS".to_owned(), "0".to_owned());
        let r_nort = resolve(&ResolveInput { host: host.clone(), explicit_env: no_rt, ..Default::default() });
        assert_eq!(r_nort.get("HAYT_METAL_INIT_PROBE_RAYS"), "1");

        let mut no_rt_off = BTreeMap::new();
        no_rt_off.insert("HAYT_RAYS".to_owned(), "0".to_owned());
        no_rt_off.insert("HAYT_METAL_INIT_PROBE_RAYS".to_owned(), "0".to_owned());
        let r_off = resolve(&ResolveInput { host: host.clone(), explicit_env: no_rt_off, ..Default::default() });
        assert_eq!(r_off.get("HAYT_METAL_INIT_PROBE_RAYS"), "0");

        let mut rt_on = BTreeMap::new();
        rt_on.insert("HAYT_RAYS".to_owned(), "1".to_owned());
        let r_rt = resolve(&ResolveInput { host, explicit_env: rt_on, ..Default::default() });
        assert_eq!(r_rt.get("HAYT_METAL_INIT_PROBE_RAYS"), "");
    }

    #[test]
    fn fanless_default_profile_thermal_steady_and_overrides() {
        let pf: ProfileFile = toml::from_str(include_str!("../../../profiles/default.toml"))
            .expect("profiles/default.toml must parse cleanly");
        assert_eq!(pf.name, "default");

        let m5_air_host = HostCaps {
            gpu_family: 10,
            ram_gb: 16,
            macos_major: 27,
            runtime: WineRuntime::Arm64Mast,
            fsr4_installed: true,
            redstone_installed: true,
            fanless: true,
            chip_tier: ChipTier::Base,
            ..HostCaps::default()
        };

        let m5_air = resolve(&ResolveInput {
            host: m5_air_host.clone(),
            profile_file: Some(pf.clone()),
            ..Default::default()
        });
        assert_eq!(m5_air.get("HAYT_CONSOLE"), "series-s");
        assert_eq!(m5_air.get("HAYT_OUTPUT"), "1280x720");
        assert_eq!(m5_air.get("HAYT_FSR4"), "1");
        assert_eq!(m5_air.get("HAYT_UPSCALER_MODE"), "performance");
        assert_eq!(m5_air.get("HAYT_FRAME_RATE"), "20");
        assert_eq!(m5_air.get("HAYT_FRAME_BUDGET"), "");
        assert_eq!(m5_air.get("HAYT_REDSTONE_NEURAL"), "3");
        assert_eq!(m5_air.get("HAYT_METALFX_FG"), "redstone");
        assert!(
            m5_air.manifest_line().contains(" up=fsr4/performance "),
            "unexpected manifest: {}",
            m5_air.manifest_line()
        );
        assert!(m5_air.diagnostics.is_empty(), "unexpected diagnostics: {:?}", m5_air.diagnostics);

        // 24 GB and 32 GB M5 Air keep HW RT + higher world density while sharing fanless thermal-steady defaults.
        for ram_gb in [24u32, 32] {
            let mut host = m5_air_host.clone();
            host.ram_gb = ram_gb;
            let r = resolve(&ResolveInput {
                host,
                profile_file: Some(pf.clone()),
                ..Default::default()
            });
            assert_eq!(r.get("HAYT_RAYS"), "1", "ram={ram_gb}");
            assert_eq!(r.get("HAYT_UPSCALER_MODE"), "performance", "ram={ram_gb}");
            assert_eq!(r.get("HAYT_FRAME_RATE"), "20", "ram={ram_gb}");
            assert_eq!(r.get("HAYT_METALFX_FG"), "redstone", "ram={ram_gb}");
            assert_eq!(r.get("HAYT_REDSTONE_NEURAL"), "3", "ram={ram_gb}");
            assert!(r.diagnostics.is_empty(), "ram={ram_gb} diagnostics: {:?}", r.diagnostics);
        }

        // Explicit HAYT_FPS_CAP=60 cleanly overrides HardwarePolicy HAYT_FRAME_RATE=20 to 30 native (60 displayed).
        let mut cap60_env = BTreeMap::new();
        cap60_env.insert("HAYT_FPS_CAP".to_owned(), "60".to_owned());
        let cap60 = resolve(&ResolveInput {
            host: m5_air_host.clone(),
            profile_file: Some(pf.clone()),
            explicit_env: cap60_env,
            ..Default::default()
        });
        assert_eq!(cap60.get("HAYT_FRAME_RATE"), "30");
        assert_eq!(cap60.get("HAYT_METALFX_FG"), "redstone");
        assert!(cap60.diagnostics.is_empty(), "unexpected diagnostics: {:?}", cap60.diagnostics);

        // Explicit render quality & uncapped frame-rate overrides still win.
        let mut custom_env = BTreeMap::new();
        custom_env.insert("HAYT_UPSCALER_MODE".to_owned(), "balanced".to_owned());
        custom_env.insert("HAYT_FRAME_RATE".to_owned(), "0".to_owned());
        let custom = resolve(&ResolveInput {
            host: m5_air_host,
            profile_file: Some(pf.clone()),
            explicit_env: custom_env,
            ..Default::default()
        });
        assert_eq!(custom.get("HAYT_UPSCALER_MODE"), "balanced");
        assert_eq!(custom.get("HAYT_FRAME_RATE"), "0");

        // Apple 7 Air without FSR 4 / Redstone gets 50% + 20 FPS + MetalFX FG + ANE off cleanly.
        let m1_air = resolve(&ResolveInput {
            host: HostCaps {
                gpu_family: 7,
                ram_gb: 16,
                macos_major: 27,
                runtime: WineRuntime::Arm64Mast,
                fsr4_installed: false,
                redstone_installed: false,
                fanless: true,
                chip_tier: ChipTier::Base,
                ..HostCaps::default()
            },
            profile_file: Some(pf),
            ..Default::default()
        });
        assert_eq!(m1_air.get("HAYT_UPSCALER"), "metalfx");
        assert_eq!(m1_air.get("HAYT_UPSCALER_MODE"), "performance");
        assert_eq!(m1_air.get("HAYT_FRAME_RATE"), "20");
        assert_eq!(m1_air.get("HAYT_FSR4"), "0");
        assert_eq!(m1_air.get("HAYT_REDSTONE_NEURAL"), "0");
        assert!(
            m1_air.manifest_line().contains(" up=metalfx/performance "),
            "unexpected manifest: {}",
            m1_air.manifest_line()
        );
        assert!(m1_air.diagnostics.is_empty(), "unexpected diagnostics: {:?}", m1_air.diagnostics);
    }

    #[test]
    fn unmap_and_release_batch_default_on_across_all_apple_families() {
        for gpu_family in [7u32, 8, 9, 10] {
            let r = resolve(&ResolveInput {
                host: HostCaps {
                    gpu_family,
                    ram_gb: 16,
                    macos_major: 27,
                    runtime: WineRuntime::Arm64Mast,
                    ..HostCaps::default()
                },
                ..Default::default()
            });
            assert_eq!(r.get("HAYT_METAL_UNMAP_BATCH"), "1", "apple{gpu_family}");
            assert_eq!(r.get("HAYT_METAL_RELEASE_BATCH"), "1", "apple{gpu_family}");
            assert!(r.diagnostics.is_empty(), "apple{gpu_family}: {:?}", r.diagnostics);
        }

        let mut opt_out = BTreeMap::new();
        opt_out.insert("HAYT_METAL_UNMAP_BATCH".to_owned(), "0".to_owned());
        opt_out.insert("HAYT_METAL_RELEASE_BATCH".to_owned(), "0".to_owned());
        let r = resolve(&ResolveInput {
            explicit_env: opt_out,
            ..Default::default()
        });
        assert_eq!(r.get("HAYT_METAL_UNMAP_BATCH"), "0");
        assert_eq!(r.get("HAYT_METAL_RELEASE_BATCH"), "0");
        assert!(r.diagnostics.is_empty(), "{:?}", r.diagnostics);
    }

    #[test]
    fn metal_bounds_graphics_only_and_null_guard_resolve_cleanly() {
        let m1_host = HostCaps {
            gpu_family: 7,
            ram_gb: 16,
            macos_major: 27,
            runtime: WineRuntime::Arm64Mast,
            ..HostCaps::default()
        };
        let base_m1 = resolve(&ResolveInput {
            host: m1_host.clone(),
            ..Default::default()
        });
        assert_eq!(base_m1.get("HAYT_METAL_BOUNDS"), "1");
        assert_eq!(base_m1.get("HAYT_METAL_NULL_GUARD"), "");
        assert!(!base_m1.env_map().contains_key("HAYT_METAL_NULL_GUARD"));

        for mode in ["nobounds_compute", "graphics"] {
            let mut env = BTreeMap::new();
            env.insert("HAYT_METAL_BOUNDS".to_owned(), mode.to_owned());
            env.insert("HAYT_METAL_NULL_GUARD".to_owned(), "1".to_owned());
            let resolved = resolve(&ResolveInput {
                host: m1_host.clone(),
                explicit_env: env,
                ..Default::default()
            });
            assert_eq!(resolved.get("HAYT_METAL_BOUNDS"), mode);
            assert_eq!(resolved.get("HAYT_METAL_NULL_GUARD"), "1");
            assert_eq!(resolved.warning_count(), 0, "unexpected warning for mode {mode}");
            assert!(!resolved.has_conflicts());
            assert_ne!(resolved.shader_option_bitmask(), base_m1.shader_option_bitmask());
        }

        // Setting HAYT_METAL_NULL_GUARD alone does not invalidate shader caches.
        let base = resolve(&ResolveInput::default());
        let mut ng_env = BTreeMap::new();
        ng_env.insert("HAYT_METAL_NULL_GUARD".to_owned(), "1".to_owned());
        let with_ng = resolve(&ResolveInput {
            explicit_env: ng_env,
            ..Default::default()
        });
        assert_eq!(with_ng.get("HAYT_METAL_NULL_GUARD"), "1");
        assert_eq!(with_ng.warning_count(), 0);
        assert_eq!(with_ng.shader_option_bitmask(), base.shader_option_bitmask());

        // Explicitly disabling all bounds checks on Apple 7/8 without guard still warns.
        let mut off_env = BTreeMap::new();
        off_env.insert("HAYT_METAL_BOUNDS".to_owned(), "0".to_owned());
        let off_m1 = resolve(&ResolveInput {
            host: m1_host.clone(),
            explicit_env: off_env,
            ..Default::default()
        });
        assert!(off_m1.warning_count() > 0);

        // Pairing HAYT_METAL_BOUNDS=0 with HAYT_METAL_NULL_GUARD=1 and built-in selective
        // keep-list resolves cleanly; explicitly disabling HAYT_AIR_BOUNDS_FOR restores warning.
        let mut guarded_env = BTreeMap::new();
        guarded_env.insert("HAYT_METAL_BOUNDS".to_owned(), "0".to_owned());
        guarded_env.insert("HAYT_METAL_NULL_GUARD".to_owned(), "1".to_owned());
        let guarded_m1 = resolve(&ResolveInput {
            host: m1_host.clone(),
            explicit_env: guarded_env,
            ..Default::default()
        });
        assert_eq!(guarded_m1.warning_count(), 0, "unexpected warning: {:?}", guarded_m1.diagnostics);
        assert_ne!(guarded_m1.shader_option_bitmask(), base_m1.shader_option_bitmask());

        let mut unkept_env = BTreeMap::new();
        unkept_env.insert("HAYT_METAL_BOUNDS".to_owned(), "0".to_owned());
        unkept_env.insert("HAYT_METAL_NULL_GUARD".to_owned(), "1".to_owned());
        unkept_env.insert("HAYT_AIR_BOUNDS_FOR".to_owned(), "0".to_owned());
        let unkept_m1 = resolve(&ResolveInput {
            host: m1_host,
            explicit_env: unkept_env,
            ..Default::default()
        });
        assert!(unkept_m1.warning_count() > 0);
    }

    #[test]
    fn nofence_defaults_unset_and_keys_shader_cache() {
        let base = resolve(&ResolveInput::default());
        assert_eq!(base.get("HAYT_NOFENCE"), "");
        assert!(!base.env_map().contains_key("HAYT_NOFENCE"));

        let mut env1 = BTreeMap::new();
        env1.insert("HAYT_NOFENCE".to_owned(), "1".to_owned());
        let r1 = resolve(&ResolveInput {
            explicit_env: env1,
            ..Default::default()
        });
        assert_eq!(r1.get("HAYT_NOFENCE"), "1");
        assert_eq!(r1.warning_count(), 0);
        assert!(!r1.has_conflicts());
        assert_ne!(r1.shader_option_bitmask(), base.shader_option_bitmask());

        let mut env_all = BTreeMap::new();
        env_all.insert("HAYT_NOFENCE".to_owned(), "all".to_owned());
        let r_all = resolve(&ResolveInput {
            explicit_env: env_all,
            ..Default::default()
        });
        assert_eq!(r_all.get("HAYT_NOFENCE"), "all");
        assert_eq!(r_all.warning_count(), 0);
        assert!(!r_all.has_conflicts());
        assert_ne!(r_all.shader_option_bitmask(), r1.shader_option_bitmask());
    }

    #[test]
    fn mesh_pull_switches_are_registered_and_key_cache_correctly() {
        let default_env = resolve(&ResolveInput::default()).env_map();
        for (key, cache) in [
            ("HAYT_METAL_MESH_PULL", true),
            ("HAYT_METAL_MESH_PULL_MORE", true),
            ("HAYT_METAL_PULL_LEAN", true),
            ("HAYT_METAL_PULL_ONCE", true),
            ("HAYT_METAL_MESH_PULL_AHEAD", false),
            ("HAYT_METAL_PULL_ONE_ENC", false),
            ("HAYT_METAL_MESH_PULL_AB", false),
            ("HAYT_METAL_MESH_PULL_MB", false),
        ] {
            let spec = REGISTRY
                .iter()
                .find(|s| s.key == key)
                .unwrap_or_else(|| panic!("{key} must be registered in REGISTRY"));
            assert_eq!(spec.affects_shader_cache, cache, "{key} cache flag");
            assert!(
                !default_env.contains_key(key),
                "{key} must be omitted from default env_map so baseline runs stay untouched"
            );
        }
        for gpu_family in [7u32, 9] {
            let mut env = BTreeMap::new();
            env.insert("HAYT_METAL_MESH_PULL".to_owned(), "all".to_owned());
            env.insert("HAYT_METAL_MESH_PULL_MORE".to_owned(), "clip,linked".to_owned());
            env.insert("HAYT_METAL_PULL_LEAN".to_owned(), "reads".to_owned());
            env.insert("HAYT_METAL_PULL_ONE_ENC".to_owned(), "1".to_owned());
            env.insert("HAYT_METAL_MESH_PULL_AB".to_owned(), "20".to_owned());
            env.insert("HAYT_METAL_MESH_PULL_MB".to_owned(), "384".to_owned());
            let r = resolve(&ResolveInput {
                host: HostCaps {
                    gpu_family,
                    ram_gb: 16,
                    macos_major: 27,
                    runtime: WineRuntime::Arm64Mast,
                    ..HostCaps::default()
                },
                explicit_env: env,
                ..Default::default()
            });
            assert_eq!(r.get("HAYT_METAL_MESH_PULL"), "all");
            assert_eq!(r.get("HAYT_METAL_MESH_PULL_MORE"), "clip,linked");
            assert_eq!(r.get("HAYT_METAL_PULL_LEAN"), "reads");
            assert!(!r.has_conflicts(), "unexpected diagnostics: {:?}", r.diagnostics);
        }
    }
}
