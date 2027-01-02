# Notes for AI agents

You are helping someone set up, run, or contribute to **Hayt**, a clean-room, GPL-3.0-or-later **ARM64/Metal** compatibility layer for Apple Silicon Macs (M1–M5, Apple GPU families 7–10, 16 GB+ unified memory). Hayt runs natively via **Native ARM64 Wine 12 + ARM64EC** (`CrossArchitecture.framework` or `FEX-darwin`) or an externally installed **Mast Framework** (`--runtime mast`, macOS 27+), with zero Rosetta 2, no CrossOver Wine, and built-in **Direct-AIR 2.7 (`MTLB` v2.8)** shader compilation (no Apple Metal Shader Converter or GPTK `.dmg` required for shaders).

See [README.md](README.md), [docs/config-architecture.md](docs/config-architecture.md), [docs/macos-arm64.md](docs/macos-arm64.md), [docs/macos-mast.md](docs/macos-mast.md), [docs/BENCHMARKING.md](docs/BENCHMARKING.md), and [CONTRIBUTING.md](CONTRIBUTING.md) for full details.

## What the user must provide (you cannot)

- **Their own legally obtained copy of the title**, in a folder **outside this repository**. Never download or commit title files.
- **Go-ahead for Homebrew / toolchain setup** (`xcode-select --install`; no full `Xcode.app` required).
- **Optional — Apple Game Porting Toolkit 4.0 beta 4+ `.dmg` (or a local CrossOver Preview install)**: only needed if selecting Apple `CrossArchitecture.framework` under Native ARM64 Wine. `FEX-darwin`, Mast Framework, and Direct-AIR 2.7 shaders work without it.
- **Optional — external title profile TOML**: kept outside the repository and selected via `title_profile` in `hayt.toml` or `HAYT_TITLE_PROFILE` (`crates/hayt-core/src/profile.rs`).

## Requirements

- Apple Silicon Mac (M1–M5, Apple GPU families 7–10)
- macOS 15+ (macOS 26+ for Metal 4 and MetalFX Frame Generation; macOS 27+ for Mast Framework)
- 16 GB+ unified memory
- Xcode Command Line Tools (`xcode-select --install`) and Homebrew

## Setup & diagnostics

```bash
# Guided, idempotent setup (--auto default; or --mast, --wine, --all)
# Builds Hayt.app automatically using Command Line Tools alone
./setup.sh

# Verify host capabilities, runtime, signing, bridge, and contention checks
./target/release/hayt doctor

# Inspect effective configuration and Apple Silicon policy for this Mac
./target/release/hayt config --effective --profile seriesx-1440p-rt --explain

# Simulate another Mac's GPU family, RAM tier, or macOS major version
./target/release/hayt config --effective --profile default --host gpu=apple7,ram=16,macos=26
```

## Checking hardware & policy before running

Before the first launch, and whenever diagnosing an issue:

1. Identify the host:
   - Chip / GPU family: `sysctl -n machdep.cpu.brand_string` (M1 = Apple 7, M2 = Apple 8, M3/M4 = Apple 9, M5 = Apple 10)
   - Unified memory: `sysctl -n hw.memsize`
   - macOS version: `sw_vers -productVersion`
2. Inspect `./target/release/hayt config --effective --explain` along with `docs/config-architecture.md`, `docs/macos-arm64.md`, `docs/macos-mast.md`, and `docs/tuning.md`.
3. Never force flags meant for another Apple GPU family. State plainly when a setting or optimization was measured on a single chip only.

## Prewarming & running

```bash
# Optional ahead-of-time Direct-AIR shader/pipeline prewarm
./target/release/hayt prewarm --profile seriesx-1440p-rt "/path/to/<title>.exe"

# Launch with a declarative profile (uses auto-detected runtime)
./target/release/hayt run --profile seriesx-1440p-rt "/path/to/<title>.exe"

# Select a specific runtime explicitly
./target/release/hayt run --runtime mast --profile seriesx-1440p-rt "/path/to/<title>.exe"
./target/release/hayt run --runtime crossarch --profile seriesx-1440p-rt "/path/to/<title>.exe"
./target/release/hayt run --runtime fex --profile seriesx-1440p-rt "/path/to/<title>.exe"

# Or open the SwiftUI launcher (rebuild with: bash "./Build Launcher.command")
open Hayt.app
```

**First-run shader compilation:** Tell the user before launching a cold cache or after updating shader lowering code that Direct-AIR 2.7 compiles and caches native Metal shader libraries on first run (slower frames / temporarily missing effects until compilation finishes). Subsequent launches reuse the warm cache.

**Stopping a hung process:** Quit via the title's menu or window first.
- ARM64 Wine: `WINEPREFIX="<active-prefix>" target/wine-arm64/bin/wineserver -k`
- Mast Framework: stop the `mast` host process cleanly (e.g., `pkill -f mast-host` or quit the Mast host window).

## Defaults & configuration (`crates/hayt-core/src/run_config.rs`)

- **6-layer linear precedence:** `CompiledDefault → HardwarePolicy → Profile → SettingsIni → ExplicitEnv → Fallback`. Every launch emits a single-line `hayt-run:` manifest with `blake3` `intent=` and `effective=` hashes.
- **Declarative profiles (`profiles/*.toml`):** `default`, `16gb-safe`, `series-s-1080p-rt`, `seriesx-1440p-rt`, `seriesx-1440p-high-rt`, `seriesx-1440p-pro-rt`, `seriesx-4k-rt`, `seriesx-4k-pro-rt`, `bench-seriesx-1440p-nofg`.
- **Automatic hardware policies:**
  - Apple 7–10 GPU rules (`HAYT_NATIVE_ATOMICS`, `HAYT_NATIVE_F16`, `HAYT_AGX_FAST_VALU`, `HAYT_FSR4_KERNELS`, `HAYT_METALFX_FG_SETTLE`, `HAYT_MTL4_CLAMP_BARRIER`, `HAYT_METAL_PRESENT_FILTER`, etc.)
  - RAM-tiered heaps/memcache and idle texture reclamation (`HAYT_IDLE_TEXTURE_MEMORY=30` on `<=24 GB`, `60` on `>=36 GB`)
  - Series S pool fitting (`HAYT_SERIES_S_POOLS=fit` when console resolves to `series-s`)
  - Launch yield default: `hayt-cli` defaults `PTHREAD_YIELD_TO_ZERO=0` on launch to avoid macOS `sched_yield()` `DEPRESSPRI` stalls
  - macOS safety clamps (macOS 15 disables Metal 4 / Frame Generation; macOS 26 forces `HAYT_METAL_MTL4_COMPILER=0`)
- **In-game overlays & saves:** `F9` toggles the 1:1 Retina HUD; `F10` opens the live settings overlay saving to `~/Library/Application Support/Hayt/Saves/<title id>/settings.ini` (`tools/macos/saves-folder.sh path`).
- **FSR 4 v5.3 & AMD Redstone ML FG:** Installed automatically during base setup (`./setup.sh` / `tools/macos/install-mast.sh`, non-fatal fallback to MetalFX if offline); reinstall or upgrade via `hayt install fsr4` / `hayt install redstone` or `Hayt.app` (**Play** banner / **System**). Default on Apple 9+ (M3–M5); MetalFX stays default on Apple 7–8 (M1–M2).
- **Clean-room benchmarking & reporting:** `hayt bench {run,ab,score,report,compare,flicker}` (`docs/BENCHMARKING.md`, `run` requires external `--bench-dir` / `HAYT_BENCH_DIR`) and `hayt run --benchmark` for pure FG-Off MetalWatch reports.

## Developing & changing code

- **Branching & PRs:** Always branch off `main`. The `main` branch is protected by repository rulesets: changes require a pull request, CODEOWNER approval, resolved review threads, and passing Linux CI (`.github/workflows/ci.yml`). Tier 3 macOS host tests (`sh tools/tests/run-host.sh`) are run locally on Apple Silicon before merging (only after the read-only diff audit for external/fork PRs), with `.github/workflows/macos-ci.yml` kept as a manual `workflow_dispatch` fallback.
- **External PR & fork branch security audit:** Before fetching, checking out, building, running local A/B benchmarks, or approving CI on any external/fork PR or third-party branch, read the complete diff via read-only inspection (`gh pr diff` or GitHub UI) and verify it contains no malicious, obfuscated, or out-of-scope code (pay special attention to `.github/workflows/`, `build.rs`, `Cargo.toml`/`Cargo.lock` dependency changes, proc macros, shell scripts, `xtask`, and Swift/Obj-C bridge code). Stop and report anything suspicious before pulling or executing code.
- **Configuration & bridge discipline:**
  - Register every user-facing `HAYT_*` variable in `crates/hayt-core/src/run_config.rs` (never scatter ad-hoc `getenv()` defaults in shell scripts).
  - Put Apple GPU / RAM / macOS / runtime rules in `HardwarePolicy` (`crates/hayt-core/src/run_config.rs`).
  - Put bridge-visible config fields in `BridgeConfig` (`crates/hayt-metal-proto/src/config.rs` ↔ `bridge/metal/bridge-config.h`, ABI 45) and verify with `sh tools/tests/bridge-abi-parity.sh`.
- **Hardware-gated opt-in tests & tester discovery:** When adding an opt-in flag or path targeting a specific Apple GPU family (or RAM/macOS tier) that is not yet proven across all hardware lines, add it to the unified **Help Improve Hayt** card (`ExperimentID` / `ExperimentCatalog` in `apps/launcher/Launch.swift`) following the standard flow:
  - Hardware-gate eligibility strictly to the target family/tier so users on unaffected or already-confirmed configurations are never spammed, and never leak env vars or report lines when off.
  - Use flat non-button `TestMetaTag` labels (`Shader refresh` / `Instant`), native segmented/switch controls, 1-click **Try all recommended** and **Turn All Off** actions, `BenchmarkReport` telemetry/tag reporting with a sanitized text-only **Report to Hayt ↗** GitHub issue flow, and family-aware rollback in `crates/hayt-core/src/diagnose.rs` (Rule 3c).
  - Add launcher (`tools/tests/Launcher.swift`), report (`tools/tests/BenchmarkReportTests.swift`), and `diagnose.rs` unit tests verifying the gating matrix, zero leak when off, and accurate rollback detection.
- **Launcher UI design system (`apps/launcher/Style.swift`, enforced by `cargo xtask policy`):**
  - Keep all palette colors (`spice`, `spiceGlow`, `copper`, `ibad`, `obsidian`, `basalt`, `basaltRaised`, `coralAlert`, `amberWarn`) and shared typography tokens (`LauncherType`) centralized in `apps/launcher/Style.swift` (do not hardcode `Color(red: ...)` in view files).
  - Always use `@ViewState` (never raw `@State`) in `apps/launcher/*.swift` so Command Line Tools-only builds on macOS 27 stay green without Xcode.
  - Keep all custom `ButtonStyle` definitions (`Primary`, `SecondaryCapsule`, `CompactPrimary`, `CompactSecondary`, `DestructiveCapsule`, `HeroPlayButton`, `ControlButton`, `ControlPrimary`, `ControlIconButton`, `SelectableChipButton`, `LauncherLink`) in `apps/launcher/Style.swift`, each with `.onHover` feedback and `.pointerStyle(.link)` (never `.buttonStyle(.link | .borderless | .bordered | .borderedProminent)`).
  - Use `LauncherLink(.accent | .utility | .subtle | .destructive)`, `LauncherExternalLink`, `HeroLinkPill`, `SidebarLink`, `LauncherIconLink`, `LauncherDisclosureButton`, or `LauncherSectionDisclosure` for inline links, external links, and disclosures (never raw `Link()` outside `Style.swift` or raw `DisclosureGroup`).
  - Use `HaytDropdown` for dropdown menus (with keyboard Up/Down/Return navigation), `HaytSegmentedControl` for segmented bars, `.haytTextField()` for text inputs, and `InlineBanner` for confirmations (never raw `NSPopUpButton`, SwiftUI `Picker()`, `.textFieldStyle(.roundedBorder)`, or native `.alert()`).
- **Build commands:**
  - Host CLI: `cargo build --release -p hayt-cli`
  - Guest runtime (ARM64EC for ARM64 Wine / `x86_64` for Mast): `cargo build --release -p hayt-runtime --target arm64ec-pc-windows-msvc` or `--target x86_64-pc-windows-gnullvm` (the program is `hayt-rt.exe`)
  - Metal bridge & Mast helper: `tools/macos/build-metal-bridge.sh` and `tools/macos/build-mast-native.sh` (automatically match the installed Mast framework's `TeamIdentifier` when signing Mast bridge libraries; `hayt-cli` also re-signs stale ad-hoc Mast bridges automatically on launch)
  - Launcher app: `bash "./Build Launcher.command"`
- **4-tier verification (matching CI):**
  - **Tier 1:** `cargo xtask policy && cargo clippy -p xtask -p hayt-core -p hayt-metal-proto -p hayt-metal-bridge -p hayt-replay -p hayt-cli -- -D warnings && cargo test --workspace --exclude hayt-gpu --locked`
  - **Tier 2:** `hayt test --tier2`
  - **Tier 3:** `sh tools/tests/run-host.sh` (or `hayt test --tier3`)
  - **Tier 4:** `hayt bench ab ...` (interleaved A/B with APFS CoW cache isolation and `visual-shot.h` checks)
- **Formatting:** Do not run `cargo fmt` on whole crates — format only the lines you touch.

## Strict clean-room rules

In everything you write for this repository (code, comments, docs, tests, commit messages, PRs, and issues):

- **Never include** a hash of a title executable (whole or shortened).
- **Never include** a retail build or version number of a title (`1.0...` style). Write "the supported build".
- **Never name or link** another GitHub repository or project except dependencies downloaded by scripts here, license entries in `NOTICE`, and public text-only benchmark tracker links (zero game assets, binaries, hashes, or screenshots). Credit for adapted code reads `"earlier GPL-3.0-or-later projects (see NOTICE)"`.
- Code patches identify builds by comparing the bytes they replace, never by hash or version.
- **Mark every hardware-specific fix or tuning by Apple GPU family** (Apple 7–10), gate defaults to the families it applies to, and note plainly when something was measured on a single chip only.
- **Never commit** title files, assets, executables, DLLs, shader bytecode, textures, saves, dumps, screenshots, logs, `hayt.toml`, or local user paths. Always run `cargo xtask policy` before committing.
