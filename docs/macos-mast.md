# Running Hayt on Mast Framework

Hayt supports running its guest runtime (`hayt-rt.exe`, built as `x86_64-pc-windows-gnullvm`) under an externally installed **Mast Framework** (`mast.framework`) on Apple Silicon Macs running macOS 27+, bypassing Wine, `wineserver`, Rosetta 2, CrossArchitecture.framework, and FEX.

> **Status:** Mast Framework support is integrated on `main` at parity with Native ARM64 Wine + CrossArchitecture.framework using both the dual-entry Metal bridge (`hayt_metal_mast.dll`) and the native ARM64 MBI helper bridge (`hayt_native_mast.dll` from `crates/hayt-mast-bridge`).

## Architecture & Clean-Room Licensing

- **External runtime:** Mast Framework is `AGPL-3.0-only` and is never vendored or redistributed inside Hayt. Users install upstream Mast separately (or via `tools/macos/install-mast.sh`, which verifies `TeamIdentifier=TQK8H7V7RP` and SHA-256 on direct DMG fallback).
- **Clean-room ABI boundary:** `bridge/metal/mast-abi.h` declares only minimal `GPL-3.0-or-later` C ABI structs matching Mast's public MBI ABI v1 layout (`mbi_bridge_entry`).
- **Dual-entry Metal bridge:** `tools/macos/build-metal-bridge.sh` builds a native `arm64` library exporting both Wine's `__wine_unix_call_funcs` and Mast's `mbi_bridge_entry` (`hayt_metal_mast.dll` → `hayt_metal_call`), packaged under `<bridge_dir>/mast-bridges/hayt-metal/`.
- **Native ARM64 helper bridge:** `tools/macos/build-mast-native.sh` builds `crates/hayt-mast-bridge` (`libhayt_native_mast.dylib`), accelerating hot pure-Rust operations (zlib inflate, BCPack decode, hashing, texture walks, DSP convolution, XMA decode) directly in shared guest memory.
- **In-process native calls:** When running under Mast (`HAYT_MAST=1`), `hayt-metal-bridge` calls `hayt_metal_call(code, args)` directly on the same thread instead of going through `ntdll!__wine_unix_call`.
- **Direct-AIR 2.7:** Shaders compile directly from SSA IR to Apple AIR 2.7 (`MTLB` v2.8) with no MSC or GPTK dependency.
- **Modern Retina HUD (`F9`):** The in-game FPS / frame time / CPU / RAM / HEAT overlay renders crisp 1:1 Retina CoreText typography with the active runtime badge (`MAST`, `CROSSARCH`, or `FEX`) and a subtle `F9 Hide` hint, and can be toggled live with `F9` or from the `F10` menu.

## Signing & Automatic Detection

Official Mast `1.0.1` helpers (`mast-host-arm-game.app`) are signed with Hardened Runtime without `com.apple.security.cs.disable-library-validation`, so stock `Mast.app` 1.0.1 rejects third-party bridge dylibs signed ad-hoc or with a different Team ID.

Starting in Mast `1.0.3+`, upstream ships dedicated `mast-host-own-game.app` / `mast-host-own.app` helpers with `com.apple.security.cs.disable-library-validation` for `MAST_BRIDGE_FOLDER` plugins while keeping regular game helpers locked down. Hayt scans all `Helpers/mast-host*.app` bundles (including `mast-host-own*.app`) and automatically enables stock `Mast.app` with zero signing needed as soon as those helpers are present. Mast `1.0.3+` also enforces `LOAD_LIBRARY_SEARCH_SYSTEM32` strictly without bundling `msvcp140*` or `vcruntime140_1.dll`, so Hayt automatically falls back to the title folder's copy of `msvcp140*` / `vcruntime140*` only when absent from `System32`.

Hayt handles this automatically with zero manual configuration:

- **`setup.sh` (default `--auto`):** Chooses Mast automatically if `target/mast/mast.framework` exists, if installed `Mast.app` already includes `com.apple.security.cs.disable-library-validation`, or if a local paid Apple Developer cert plus `com.apple.developer.cross-architecture-support` provisioning profile is found. Otherwise it runs the zero-signing Native ARM64 Wine setup. Both `setup.sh` and `tools/macos/install-mast.sh` automatically build `Hayt.app` using Command Line Tools alone (no `Xcode.app` required), and FEX-only ARM64 Wine installs auto-default to `arm64-fex` until CrossArchitecture.framework or Mast becomes usable.
- **Automatic Mast `1.0.40+` detection & fast upgrades:** `setup.sh`, `hayt-core::run_config`, `hayt doctor`, and `Hayt.app` detect `com.apple.security.cs.disable-library-validation` automatically so stock `Mast.app` runs with zero signing required. If an older Mast build is installed, `Hayt.app` prompts to upgrade and `./target/release/hayt install mast` (or `tools/macos/install-mast.sh --upgrade-mast-only`) upgrades `Mast.app` in place without rebuilding bridges or touching saves.
- **Automatic Team ID bridge signing & yield default:** When running against a Team-ID-signed local `target/mast/mast.framework`, `tools/macos/build-metal-bridge.sh`, `tools/macos/build-mast-native.sh`, and `hayt-cli` automatically sign Mast bridge libraries to match the installed framework's `TeamIdentifier` (and re-sign stale ad-hoc binaries automatically on launch). `hayt-cli` also defaults `PTHREAD_YIELD_TO_ZERO=0` on launch to avoid macOS `sched_yield()` `DEPRESSPRI` stalls.
- **Manual installer:** Run `./tools/macos/install-mast.sh` directly to install/verify `Mast.app` `1.0.40+`, install minimal Homebrew dependencies (`rustup`, `llvm`, `lld`, `mingw-w64`), build the Mast bridges (no `llvm-mingw` required), set up **FSR 4 v5.3** and **AMD Redstone** (non-fatal fallback to MetalFX if offline), build `x86_64` `hayt-rt.exe`, compile `hayt`, and link `/Applications/Hayt.app`.

## Verify & Launch

```sh
# Check runtime, signing entitlement, and bridge status
./target/release/hayt doctor

# Dry run (prints resolved manifest, drive mapping, and Mast bridge layout)
./target/release/hayt run --runtime mast --dry-run /path/to/title.exe

# Live launch (hardware-adaptive default profile)
./target/release/hayt run --runtime mast --profile default /path/to/title.exe
```

## Drive Layout, Saves & Cache Alignment

Mast maps drives differently than Wine (there is no `Z:` drive):

| Drive / Path | Contents |
|---|---|
| `E:` | Game folder passed via `mast run --in <game_dir>`; guest exe launched as `E:\<exe_name>` (or relative path if `HAYT_GAME_DIR` points to an ancestor directory) |
| `C:\hayt\saves` | Persistent saves and `controls.ini` inside the Mast container (automatically imported by `tools/macos/saves-folder.sh`) |
| `C:\hayt\cache` | Shader translation cache inside the Mast container (aligned with `hayt prewarm` when the Mast container exists) |
| `~/.cache/hayt/cache/used` | The pipelines sessions of any build used, which `hayt prewarm` makes ahead: each build has a container of its own |
| `HAYT_METAL_CACHE` | Host POSIX cache directory shared by `hayt prewarm` and `hayt run --runtime mast` (defaults to `$XDG_CACHE_HOME/hayt/cache` or `~/.cache/hayt/cache`) |

POSIX paths in `HAYT_TITLE_PROFILE`, `HAYT_SHADERS_DIR`, or `HAYT_SHADER_REPLACE_DIR` are automatically rewritten to `E:\...` when inside the game folder (`HAYT_TITLE_PROFILE` outside the game folder is staged to `C:\hayt\title-profile.toml`).
