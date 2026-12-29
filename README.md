# Hayt

**Hayt** is a clean-room, GPL-3.0-or-later **ARM64/Metal** compatibility layer for Apple Silicon (M1–M5, Apple GPU families 7–10, 16 GB+ unified memory).

Hayt runs natively on Apple Silicon, auto-selecting an externally installed **Mast Framework** (`arm64-mast` on macOS 27+, bypassing Wine and `wineserver`) when present with external-bridge support (or a local dev CrossArch signing profile), with automatic fallback to **Native ARM64 Wine 12 + ARM64EC** (`FEX-darwin` or `CrossArchitecture.framework`) on macOS 15–26 or zero-Mast setups — zero Rosetta 2 and zero external Apple Metal Shader Converter (`libmetalirconverter`) or GPTK `.dmg` requirement.

## Requirements

- Apple Silicon Mac (M1–M5, Apple GPU families 7–10)
- macOS 15+ (macOS 26+ for Metal 4 and MetalFX Frame Generation; macOS 27+ for Mast Framework)
- 16 GB+ unified memory
- Xcode Command Line Tools (no full `Xcode.app` required)
- Your own legally obtained title files (see [Asset Policy](docs/asset-policy.md))
- *Optional:* Apple Game Porting Toolkit 4.0 beta 4+ `.dmg` (or a local CrossOver Preview install) only if selecting Apple `CrossArchitecture.framework` under ARM64 Wine (`FEX-darwin` and Mast work without it)

## Key Architecture Highlights

- **Direct-AIR 2.7 (`MTLB` v2.8) & AGX Shader Pipeline:** Built-in SSA → Apple AIR 2.7 compiler (`crates/hayt-shader/src/emit/air/`) with zero MSC/GPTK dependency, native 64-bit atomics, native `f16` / AGX `superopt`, counted loops, typed fusion, first-lane optimization, and hardware ray queries.
- **Dual Native ARM64 Runtimes:** Auto-selects external **Mast Framework** (`arm64-mast`) as the default when Mast 1.0.2+ external-bridge helpers (or a local dev CrossArch signing profile) are present on macOS 27+, with a dual-entry Metal bridge (`hayt_metal_mast.dll`), `hayt-mast-bridge` native ARM64 helper (`libhayt_native_mast.dylib`), and automatic Team ID bridge signing; falls back cleanly to Native ARM64 Wine 12 (`arm64-fex` / `arm64-crossarch`).
- **Modular Metal 3 / Metal 4 Bridge (`BridgeConfig` ABI 42):** `bridge/metal/` with Settle Frame Generation, TBDR `MTLStoreActionDontCare` lookahead, Metal 4 pass merge and compute lookahead, MetalFX direct output, occlusion queries, partitioned `MTLResidencySet`s, M3/M4 simdgroup FSR 4 kernels, RAM-tiered idle texture reclamation (`30s` on `<=24 GB`, `60s` on `>=36 GB`), Series S pool fitting, ultrawide support (`hayt-ultrawide`), modern 1:1 Retina `F9` HUD + `F10` live overlay, and opt-in native `visual-shot.h` capture.
- **Unified Typed Configuration (`crates/hayt-core/src/run_config.rs`):** 6-layer linear precedence (`Compiled Defaults → Hardware Policy → Declarative Profile → F10 settings.ini → Explicit CLI / Env Overrides → Coded Safety Fallbacks`), deterministic `HardwarePolicy` across Apple GPU families 7–10 / 16–64 GB+ RAM / macOS 15–27+, 9 declarative `profiles/*.toml`, single-line `hayt-run:` manifest with `blake3` `intent=` / `effective=` hashes, and `--strict` / `--allow-var` typo validation.
- **Single Native Host CLI (`hayt`) & SwiftUI Launcher (`Hayt.app`):** `hayt run`, `hayt config`, `hayt prewarm`, `hayt doctor`, `hayt bench`, and `hayt test`. `Hayt.app` resolves effective settings and per-Mac summaries live via `hayt config --effective --format json` with curated, explained options.
- **Clean-Room Benchmarking & 4-Tier Regression Testing (`tools/bench/`, `tools/tests/`):** Generic `scenario.jsonl` benchmark protocol (`--bench-dir` / `HAYT_BENCH_DIR`), interleaved A/B harness with APFS CoW cache isolation, and visual SSIM/PSNR/tile diff + burst flicker checks.

## Quickstart (Apple Silicon macOS)

```bash
# 1. Guided setup (--auto default; or --mast, --wine, --all)
#    Builds Hayt.app automatically using Command Line Tools alone
./setup.sh

# 2. Verify host environment, runtime, signing, bridge, and contention checks
./target/release/hayt doctor

# 3. Inspect effective configuration for your Mac or simulate another Apple GPU family
./target/release/hayt config --effective --profile seriesx-1440p-rt --explain
./target/release/hayt config --effective --profile default --host gpu=apple7,ram=16,macos=26

# 4. Prewarm native Direct-AIR shader/pipeline caches (optional)
./target/release/hayt prewarm --profile seriesx-1440p-rt "/path/to/title.exe"

# 5. Launch a title (auto-selects Mast when installed, or ARM64 Wine otherwise)
./target/release/hayt run --profile seriesx-1440p-rt "/path/to/title.exe"
# Optional explicit runtime override: --runtime mast | fex | crossarch

# 6. Open the SwiftUI launcher (or rebuild it manually)
open Hayt.app
# bash "./Build Launcher.command"
```

## Saves & Importing

Hayt keeps saves, in-game `F10` settings, and `controls.ini` in a single shared folder outside every runtime container (`~/Library/Application Support/Hayt/Saves`, unless moved under **System → Saves**). Both Mast containers and Native ARM64 Wine prefixes stay synced with it automatically.

- **Automatic import (once per source):** On first launch, Hayt automatically imports from `~/Library/Application Support/WinMac/Saves` (or a custom WinMac saves folder), Mast containers, and Hayt/WinMac Wine prefixes. Source folders are never modified.
- **Import from another launcher, prefix, or backup anytime:** Open **Hayt.app → System → Saves → Import…** and select a `Saves` folder, a title folder containing `saves/`, a support folder, a Wine prefix / CrossOver bottle, a Mast container, or a project backup folder. `Hayt.app` previews what will happen before copying. You can also run:
  ```bash
  sh tools/macos/saves-folder.sh import --preview "/path/to/saves-or-prefix"
  sh tools/macos/saves-folder.sh import "/path/to/saves-or-prefix"
  ```
  Nothing in the source folder is ever modified or deleted; only valid title data (`saves/`, `storage/`, `settings.ini`, and customized `controls.ini`) is copied, and when two copies differ, the newest save is used while every other copy is preserved under a unique folder in `Backups/`.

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

## Community

Join the clean-room [Hayt Fluxer community](https://fluxer.gg/C15r386e) for setup help, Apple Silicon hardware testing across M1–M5 (Apple GPU families 7–10), and development discussion. Strict clean-room rules apply.

## License & Attribution

Hayt is licensed under the **GNU General Public License v3.0 or later** ([LICENSE](LICENSE)). Upstream provenance and third-party copyright/license notices are documented in [NOTICE](NOTICE).
