<p align="center">
  <img src="docs/images/banner.svg" alt="Hayt — Native Apple Silicon ARM64 and Metal compatibility layer" width="100%">
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-GPL--3.0--or--later-e8a64a?style=flat-square" alt="License: GPL-3.0-or-later"></a>
  <img src="https://img.shields.io/badge/Apple%20Silicon-M1%E2%80%93M5-59b8f0?style=flat-square" alt="Apple Silicon M1–M5">
  <img src="https://img.shields.io/badge/macOS-15%E2%80%9327%2B-3fd08b?style=flat-square" alt="macOS 15–27+">
  <a href="https://metalwatch-vi.github.io/"><img src="https://img.shields.io/badge/benchmarks-MetalWatch-e8a64a?style=flat-square" alt="MetalWatch Benchmarks"></a>
  <a href="https://fluxer.gg/C15r386e"><img src="https://img.shields.io/badge/community-Fluxer-59b8f0?style=flat-square" alt="Hayt Fluxer Community"></a>
  <a href="https://radicle.network/nodes/radicle.blackprism.org/rad%3AzGeax8ekE8HBitQ4gYkBPx6ihY3P"><img src="https://img.shields.io/badge/mirror-Radicle-c9c2ba?style=flat-square" alt="Radicle Mirror"></a>
</p>

**Hayt** is a clean-room, GPL-3.0-or-later **ARM64/Metal** compatibility layer for Apple Silicon Macs (M1–M5, Apple GPU families 7–10, 16 GB+ unified memory).

It runs natively on Apple Silicon, automatically selecting an externally installed **Mast Framework** (`arm64-mast`, `1.0.40+` on macOS 27+, bypassing Wine and `wineserver`) with automatic fallback to **Native ARM64 Wine 12 + ARM64EC** (`FEX-darwin` or `CrossArchitecture.framework`) on macOS 15–26 or zero-Mast setups — with **zero Rosetta 2** and built-in **Direct-AIR 2.7 (`MTLB` v2.8)** shader compilation (no Apple Metal Shader Converter or GPTK `.dmg` required for shaders).

---

## Native macOS Launcher (`Hayt.app`)

<p align="center">
  <img src="docs/images/launcher-play.svg" alt="Hayt.app native SwiftUI launcher Play screen with Memory Fit card, hardware-adaptive presets, and MetalWatch banner" width="100%">
</p>

- **Hardware-adaptive defaults:** Detects your Apple GPU family, unified memory tier, and fanless vs active-cooled chassis to pick the right console profile, resolution, ray-tracing mode, and crowd/traffic/draw scales automatically.
- **Live Memory Fit estimator:** Shows macOS/app usage, estimated peak game footprint, and free headroom before launch — with clear warnings and one-click safe-profile switching on tighter memory budgets.
- **Automatic offline shader prewarming:** Keeps Direct-AIR 2.7 shaders and Metal pipeline archives warm ahead of play so launches skip long in-game compilation stutters.
- **Guided setup & one-click upgrades:** Builds with Xcode Command Line Tools alone (no full `Xcode.app` required), installs Mast `1.0.40+`, **FSR 4 v5.3**, and **AMD Redstone ML** frame generation out of the box (with one-click upgrades for existing installs).

---

## Quickstart

One setup step powers **both** `Hayt.app` and the `./target/release/hayt` CLI — pick whichever install method you prefer.

### 1. Install

**Option A — Download Release ZIP (Easiest, no `git` needed):**

1. Download `Hayt-v0.2.0-macOS-arm64.zip` from [GitHub Releases](https://github.com/dartersfloss/hayt/releases) and extract it to a writable folder.
2. Open `Hayt.app`. If macOS blocks the unnotarized build, allow it in **System Settings → Privacy & Security → Open Anyway**, or clear quarantine with `xattr -dr com.apple.quarantine <extracted-folder>` (see [START HERE.txt](START%20HERE.txt)).
3. Click **Finish setup** inside `Hayt.app` — it configures Mast `1.0.40+` (or ARM64 Wine 12), installs **FSR 4 v5.3** and **AMD Redstone** out of the box (falling back to MetalFX if offline), builds the runtime/bridges and `./target/release/hayt` CLI, and links `/Applications/Hayt.app` for Spotlight & Launchpad.

Hayt.app updates itself from new releases. If one is worse for you, **Hayt → Go Back to an Earlier Version…** in the menu bar installs one of the five releases before it (not in a Git checkout).

**Option B — Build from source (`git clone`):**

```bash
git clone https://github.com/dartersfloss/hayt.git
cd hayt
./setup.sh
```

`./setup.sh` (`--auto` default; or `--mast`, `--wine`, `--all`) sets up the runtime, installs **FSR 4 v5.3** and **AMD Redstone** out of the box (non-fatal fallback to MetalFX if offline), builds the CLI & bridges, builds `Hayt.app` using Xcode Command Line Tools alone, and links `/Applications/Hayt.app`.

### 2. Launch (`Hayt.app` or CLI)

- **Launcher (`Hayt.app`):** Open **Hayt** from `/Applications` (or Spotlight), choose your title’s `.exe`, and click **Play game**. Existing installs upgrading from earlier versions get one-click Mast, FSR 4 v5.3, and AMD Redstone upgrade banners right on Play (or via **System**).
- **Command Line (`./target/release/hayt`):**

```bash
# Verify host capabilities, runtime, signing, bridge, and contention checks
./target/release/hayt doctor

# Inspect effective settings for this Mac (or simulate another Apple GPU family)
./target/release/hayt config --effective --profile default --explain
./target/release/hayt config --effective --profile default --host gpu=apple7,ram=16,macos=26

# Upgrade or reinstall Mast 1.0.40+, FSR 4 v5.3, or AMD Redstone (existing installs / offline retry)
./target/release/hayt install mast
./target/release/hayt install fsr4
./target/release/hayt install redstone

# Optional ahead-of-time Direct-AIR shader/pipeline prewarm
./target/release/hayt prewarm --profile default "/path/to/title.exe"

# Launch with hardware-adaptive defaults (override with --runtime mast | fex | crossarch)
./target/release/hayt run "/path/to/title.exe"

# Launch in pure native FPS benchmark mode (FG off, stats enabled, 100 ms hitch threshold)
./target/release/hayt run --benchmark "/path/to/title.exe"
```

---

## Hardware-Adaptive Defaults

Every launch resolves settings through a deterministic 6-layer pipeline (`CompiledDefault → HardwarePolicy → Profile → SettingsIni → ExplicitEnv → Fallback`). Using `--profile default` (or **Auto** in `Hayt.app`) tunes your Mac automatically:

| Mac Hardware | Auto Baseline (`default`) | Default Upscaler & Frame Gen |
|---|---|---|
| **M1 / M2 (Apple 7–8)**, any RAM | Series S, rays off (`720p` fanless, `1080p` active) | MetalFX temporal + MetalFX FG *(FSR 4 / Redstone selectable)* |
| **M3 / M4 (Apple 9)**, `<= 18 GB` | Series S, rays off (`720p` fanless, `1080p` active) | FSR 4 v5.3 + AMD Redstone ML FG *(MetalFX fallback)* |
| **M3 / M4 / M5**, fanless Air `>= 24 GB` | Series S `720p` *(rays on M5)* | FSR 4 v5.3 + AMD Redstone ML FG *(MetalFX fallback)* |
| **M3 / M4**, active `>= 24 GB` *(or M5 Base)* | Series S `1080p`, HW RT | FSR 4 v5.3 + AMD Redstone ML FG *(MetalFX fallback)* |
| **M5 Pro**, active `24 GB` | Series X `1080p`, HW RT | FSR 4 v5.3 + AMD Redstone ML FG *(MetalFX fallback)* |
| **M3–M5 Max/Ultra `>= 32 GB`** or **M5 Pro `>= 36 GB`** | Series X `1440p` + Virtual 4K UI, HW RT | FSR 4 v5.3 + AMD Redstone ML FG *(MetalFX fallback)* |

- **Frame Generation** is enabled by default on all gameplay profiles on macOS 26+ (off only in `bench-seriesx-1440p-nofg`, `Benchmark (FG Off)`, `hayt run --benchmark`, and macOS 15).
- **AMD Redstone ML FG** is set up automatically during base setup (**Finish setup** / `./setup.sh`, or `hayt install redstone` for existing installs / offline retries): it downloads AMD's 35 MiB FidelityFX SDK 2.4.0 DLL, converts it locally, runs a GPU smoke test, and deletes the DLL immediately afterward. On Apple 9+ Macs (M3–M5), Redstone is the default FG engine out of the box (falling back automatically to MetalFX if offline or on unsupported sizes), while M1–M2 default to MetalFX. Explicit `MetalFX` or `Off` choices are always respected.
- **Direct textures** turn on automatically on `<= 16 GB` Apple 10 (M5) Macs to trim unified memory pressure. See [Configuration & HardwarePolicy](docs/config-architecture.md) for the full matrix.

---

## 2-Click MetalWatch Reporting

Hayt counts real rendered guest `Present` frames even when Frame Generation is active, so **both** normal play sessions and pure FG-Off benchmarks can produce clean, sanitized, text-only [MetalWatch](https://metalwatch-vi.github.io/) reports (zero game files, local paths, or screenshots):

- **In `Hayt.app`:** After any gameplay session or **`Benchmark (FG Off)`** run (~30s+ in-world), a banner appears on **Play** with median/average native FPS, peak RAM, thermals, GPU errors, and warm/cold cache status. Click **`Submit to MetalWatch ↗`** to open the pre-filled GitHub form, then pick the two remaining dropdowns, check the policy boxes, and submit.
  - Pure FG-Off runs pre-fill MetalWatch's **Frame Generation OFF** option.
  - Normal play sessions with MetalFX or Redstone FG pre-fill **FG ON during run, reporting rendered-only native FPS**.
- **From the CLI:**
  ```bash
  # Pure FG-Off benchmark capture (interactive CLI runs also capture a rolling last-session.log)
  ./target/release/hayt run --benchmark "/path/to/title.exe"

  # Open the pre-filled MetalWatch form (or --copy for Markdown, --url-only, --json)
  ./target/release/hayt bench report --open
  ./target/release/hayt bench report --copy
  ```

---

## Architecture

<p align="center">
  <img src="docs/images/stack.svg" alt="Hayt execution stack diagram" width="100%">
</p>

- **Direct-AIR 2.7 (`MTLB` v2.8) & AGX Shader Pipeline:** Built-in SSA → Apple AIR 2.7 compiler (`crates/hayt-shader/src/emit/air/`) with zero MSC/GPTK dependency, native 64-bit atomics, native `f16` / AGX `superopt`, counted loops, typed fusion, first-lane optimization, and hardware ray queries.
- **Dual Native ARM64 Runtimes:** Defaults to external **Mast Framework `1.0.40+`** (`arm64-mast`, dual-entry Metal bridge `hayt_metal_mast.dll`, `libhayt_native_mast.dylib`, and automatic Team ID bridge signing) on macOS 27+, with clean fallback to Native ARM64 Wine 12 (`arm64-fex` / `arm64-crossarch`).
- **Modular Metal 3 / Metal 4 Bridge (`BridgeConfig` ABI 42):** `bridge/metal/` with MetalFX Settle FG & AMD Redstone ML FG, TBDR `MTLStoreActionDontCare` lookahead, Metal 4 pass merge and compute lookahead, MetalFX direct output, FSR 4 v5.3 kernels, occlusion queries, partitioned `MTLResidencySet`s, RAM-tiered idle texture reclamation (`30s` on `<=24 GB`, `60s` on `>=36 GB`), Series S pool fitting, ultrawide support (`hayt-ultrawide`), modern 1:1 Retina `F9` HUD + `F10` live overlay, and opt-in `visual-shot.h` capture.
- **Unified Typed Configuration (`crates/hayt-core/src/run_config.rs`):** 6-layer linear precedence, 9 declarative `profiles/*.toml`, reproducible `hayt-run:` manifests with `blake3` `intent=` / `effective=` hashes, and `--strict` / `--allow-var` validation.
- **Clean-Room Benchmarking & 4-Tier Regression Testing (`tools/bench/`, `tools/tests/`):** Generic `scenario.jsonl` benchmark protocol (`--bench-dir` / `HAYT_BENCH_DIR`), interleaved A/B harness with APFS CoW cache isolation, visual SSIM/PSNR/tile diff + burst flicker checks, and CI-aligned Tier 1–4 testing.

---

## Requirements

- Apple Silicon Mac (M1–M5, Apple GPU families 7–10)
- macOS 15+ (macOS 26+ for Metal 4 and Frame Generation; macOS 27+ for Mast Framework)
- 16 GB+ unified memory
- Xcode Command Line Tools (`xcode-select --install`; no full `Xcode.app` required)
- Your own legally obtained title files, kept outside the repository (see [Asset Policy](docs/asset-policy.md))
- *Optional:* Apple Game Porting Toolkit 4.0 beta 4+ `.dmg` (or a local CrossOver Preview install) only if selecting Apple `CrossArchitecture.framework` under ARM64 Wine (`FEX-darwin` and Mast work without it)

---

## Saves & Importing

Hayt keeps saves, in-game `F10` settings, and `controls.ini` in a single shared folder outside every runtime container (`~/Library/Application Support/Hayt/Saves`, unless moved under **System → Saves**). Both Mast containers and Native ARM64 Wine prefixes stay synced with it automatically.

- **Automatic import (once per source):** On first launch, Hayt automatically imports from previous Wine prefixes, Mast containers, and shared save folders without modifying the source.
- **Import anytime:** Open **Hayt.app → System → Saves → Import…** to preview and copy from a `Saves` folder, title folder, Wine prefix / CrossOver bottle, Mast container, or backup folder. From the CLI:
  ```bash
  sh tools/macos/saves-folder.sh import --preview "/path/to/saves-or-prefix"
  sh tools/macos/saves-folder.sh import "/path/to/saves-or-prefix"
  ```
  Source folders are never modified or deleted; when two copies differ, the newest save is kept and every other copy is preserved under `Backups/`.

---

## Documentation

| Document | Contents |
|---|---|
| [Architecture](docs/architecture.md) | Pipeline diagram, modular crate map, import resolution, and shader lowering |
| [Native ARM64 Wine 12](docs/macos-arm64.md) | ARM64 Wine 12 + ARM64EC (`CrossArchitecture` / `FEX-darwin`) setup and notes |
| [Mast Framework](docs/macos-mast.md) | External Mast Framework runtime (`--runtime mast`), bridge signing, and drive layout |
| [Shader Pipeline](docs/metal/SHADER_PIPELINE.md) | Direct-AIR 2.7 (`MTLB` v2.8) pipeline and historical MSC measurements |
| [Configuration & HardwarePolicy](docs/config-architecture.md) | 6-layer precedence, Apple 7–10 / RAM / macOS policy matrix, and `BridgeConfig` ABI 42 |
| [Benchmarking & Visual A/B](docs/BENCHMARKING.md) | Clean-room `scenario.jsonl` protocol, `hayt bench ab`, and `visual-shot.h` capture |
| [Contributing](CONTRIBUTING.md) | Clean-room policy, 4-tier regression test pyramid, and PR triage rules |
| [Roadmap](docs/ROADMAP.md) | Completed milestones and planned work |
| [Asset Policy](docs/asset-policy.md) | Strict asset exclusions and `cargo xtask policy` enforcement |

---

## Community & Mirrors

- **Community:** Join the clean-room [Hayt Fluxer community](https://fluxer.gg/C15r386e) for setup help, Apple Silicon testing across M1–M5, and development discussion.
- **Public Benchmarks:** Browse or submit text-only native FPS results on [MetalWatch](https://metalwatch-vi.github.io/).
- **Decentralized Mirror (Radicle):** `rad:zGeax8ekE8HBitQ4gYkBPx6ihY3P` ([web explorer](https://radicle.network/nodes/radicle.blackprism.org/rad%3AzGeax8ekE8HBitQ4gYkBPx6ihY3P)).

## License & Attribution

Hayt is licensed under the **GNU General Public License v3.0 or later** ([LICENSE](LICENSE)). Upstream provenance and third-party copyright/license notices are documented in [NOTICE](NOTICE).
