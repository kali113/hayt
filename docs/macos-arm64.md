# Native ARM64 Wine 12 + ARM64EC on Apple Silicon

Hayt is an **ARM64-only** native compatibility layer for Apple Silicon Macs (M1–M5, Apple GPU families 7–10) with **no Rosetta 2 or CrossOver Wine dependency**. Hayt's own runtime (`hayt-rt.exe`), GPU command translation, descriptor sync, texture hashing/staging, DirectStorage workers, and Metal bridge (`target/metal-arm64/aarch64-unix/hayt_metal.so`) all execute as native ARM64 code inside ARM64 Wine 12. The x86-64 title runs in-process via **Apple CrossArchitecture.framework** (GPTK 4.0 beta 4+, recommended) or **FEX-darwin**.

| Component | Hayt Native ARM64 Pipeline (`./setup.sh`) |
|---|---|
| Wine host | Upstream Wine 12 (`arm64`, zero Rosetta 2) |
| x86-64 translation | Apple `CrossArchitecture.framework` (GPTK 4.0 beta 4+) or FEX-darwin |
| Guest runtime | `target/arm64ec-pc-windows-msvc/release/hayt-rt.exe` |
| Host CLI | `target/release/hayt` (`hayt run`, `hayt config`, `hayt prewarm`, `hayt doctor`) |
| Metal bridge | `target/metal-arm64/aarch64-unix/hayt_metal.so` + `aarch64-windows/hayt_metal.dll` |
| Shader backend | Built-in Direct-AIR 2.7 (`MTLB`, no Apple Metal Shader Converter required) |

---

## Quick start (guided setup)

If you use `Hayt.app`, build it via `Build Launcher.command` and follow the guided setup check.

From the command line, run the setup script from the top of the repository (`./setup.sh` supports `--auto`, `--mast`, `--wine`, and `--all`; see [Mast Framework](macos-mast.md) for `--mast`):

```sh
./setup.sh --wine
```

**You can run `./setup.sh` as many times as you like**: completed steps are skipped automatically. It installs Homebrew tools, sets up Rust `arm64ec-pc-windows-msvc`, downloads and checksum-verifies `llvm-mingw`, fetches Microsoft's ARM64EC SDK import libraries, checks your signing certificate and provisioning profile, builds ARM64 Wine 12 + FEX, stages Apple CrossArchitecture.framework if GPTK 4.0 beta 4+ is in `~/Downloads`, builds `target/metal-arm64`, builds `hayt` and `hayt-rt.exe`, and verifies the pipeline.

Whenever an Apple sign-in step is missing, the script stops with exact numbered instructions (including **your Mac's exact Provisioning UDID**) and picks up right where it left off when you run `./setup.sh` again.

### What Apple requires you to download yourself

No Apple Metal Shader Converter or GPTK `.dmg` is required to compile shaders — Hayt ships a built-in Direct-AIR 2.7 (`MTLB`) backend.

1. **Signed ~70 KB `wine.app` loader** *(macOS 27 AMFI requires `com.apple.developer.cross-architecture-support` on the `wine.app` process stub — none of Hayt's Wine 12 patches touch `loader/main.c`, so only this tiny stub needs an Apple signature)*:
   - **Default — nothing to sign:** when you give no loader or profile of your own, `./setup.sh --wine` runs `tools/macos/fetch-arm64-loader.sh`. It reads a Developer ID signed and notarized `wine.app` (about 4 MB) out of a public Wine release by HTTP range requests, checks every file against pinned checksums and the bundle against its signature and signing team, and keeps it in `~/Library/Caches/hayt-macos-arm64/loader`. `HAYT_ARM64_LOADER_FETCH=0` skips the download. That loader is linked against the macOS 12 SDK and keeps the first 4 GB reserved; `wine-ntdll-macos-arm64-x18-legacy.patch` makes the Wine built here allow for both. Measured on Apple family 10 only (24 GB M5 Pro, macOS 27.2.1, 19 Dec 2026: FSR 4, hardware rays, 9 minutes played, 0 GPU errors); families 7 to 9 (M1 to M4) are not measured. If that release or its signing certificate is withdrawn, use one of the options below.
   - **Option A — Drop-in pre-signed / notarized `wine.app` (no \$99/yr Apple Developer account needed):**
     If you have a notarized ARM64 `wine.app` loader (e.g. from a companion release `wine-arm64-loader.zip`, a local **CrossOver Preview** install's `lib/wine/aarch64-unix/wine.app` — auto-detected by `./setup.sh --wine` and `Hayt.app` — or an existing signed Wine 12 / Hadron install), either place it at `~/.config/hayt-macos/wine.app`, drop `wine-arm64-loader.zip` in `~/Downloads`, or pass it directly:
     ```sh
     WINE_SIGNED_LOADER="/path/to/wine.app" ./setup.sh --wine
     ```
     `build-wine-arm64.sh` still compiles all of Wine 12 + Hayt's Wine 12 patches + FEX from source, validates the loader's signature and entitlements, and swaps it into `target/wine-arm64/lib/wine/aarch64-unix/wine.app` with `ditto` (preserving its signature). Because a notarized loader with `disable-library-validation` loads locally built `ntdll.so`, `hayt_metal.so`, `libarm64ecfex.so`, and `libcrossarchitecture.so`, it never needs re-notarization when Hayt updates its patches.
   - **Xcode signed in to a paid Apple Developer team (no website steps), with `HAYT_AUTO_PROVISION=1`:**
     It registers an App ID and this Mac on your team, so it runs only when asked for. With `HAYT_AUTO_PROVISION=1` and no loader or profile found, `./setup.sh --wine` runs `tools/macos/provision-arm64-loader.sh`. It picks a paid team that is signed in to **Xcode → Settings → Accounts** and has an Apple Development certificate in the Keychain, and has `xcodebuild -allowProvisioningUpdates -allowProvisioningDeviceRegistration` register this Mac, the App ID `dev.hayt.wine.<team id>` with Cross-Architecture Support and a development profile, saved to `~/.config/hayt-macos/`. The team ID makes the App ID unique to each team, and the same on every run, so running setup again reuses it. `WINE_TEAM_ID` picks a team when several qualify, `WINE_BUNDLE_ID` sets an App ID of your own, and `HAYT_AUTO_PROVISION=0` turns this off. Free (Personal) teams cannot get the entitlement.
   - **Option B — Self-sign with your own Apple Developer account:**
     - **Certificate (once):** Open **Xcode → Settings → Accounts**, sign in with your Apple Developer account, click **Manage Certificates… → `+` → Apple Development**.
     - **Provisioning Profile (once):**
       1. Run `./setup.sh --wine` once — it prints **your Mac's exact Provisioning UDID** (use this value, *not* the Hardware UUID).
       2. Open [Apple Developer → Devices](https://developer.apple.com/account/resources/devices/list), click **`+`**, and register your Mac using that Provisioning UDID.
       3. Open **Identifiers → `+` → App IDs → App**, enter any Explicit Bundle ID (for example `com.yourname.hayt.wine`), tick **Cross-Architecture Support** under Additional Capabilities, and register it.
       4. Open **Profiles → `+` → macOS App Development**, choose that App ID, your Apple Development certificate, and your Mac, then download the `.provisionprofile` file into `~/Downloads` (or `~/.config/hayt-macos/`).
       5. Run `./setup.sh --wine` again — it automatically detects the profile, verifies that your Mac's Provisioning UDID is included, and reads the Bundle ID from the profile.
3. **Optional (recommended): Apple Game Porting Toolkit 4.0 beta 4+ `.dmg` (or local CrossOver Preview)**
   - Leave the unopened `Game_Porting_Toolkit*.dmg` in `~/Downloads` (or have **CrossOver Preview** installed in `/Applications` or `~/Applications`) before running `./setup.sh --wine`.
   - The script automatically stages `CrossArchitecture.framework`, `libcrossarchitecture.so`, and `libcrossarchitecture.dll` into `target/wine-arm64/` and configures `target/wineprefix-arm64-play-crossarch`.
   - Without GPTK 4.0 beta 4, setup completes cleanly using **FEX-darwin** (`target/wineprefix-arm64-play`), and you can upgrade to CrossArchitecture later simply by dropping the `.dmg` into `~/Downloads` and re-running `./setup.sh --wine`.

---

## Playing and testing

Launch with Native ARM64 Wine + ARM64EC + native Metal (`./setup.sh` sets up **FSR 4 v5.3** under `target/metal-arm64-fsr4` and **AMD Redstone** automatically with MetalFX fallback if offline; use `hayt install fsr4` / `hayt install redstone` or **System** in `Hayt.app` to reinstall or upgrade):

```sh
./target/release/hayt run "/path/to/<title executable>.exe"
```

Choose a specific translator if both are installed:

```sh
# Apple CrossArchitecture.framework (default when staged):
./target/release/hayt run --runtime crossarch "/path/to/<title executable>.exe"

# FEX-darwin:
./target/release/hayt run --runtime fex "/path/to/<title executable>.exe"
```

Run Windows unit tests under native ARM64 Wine:

```sh
HAYT_WINE_ARM64=1 tools/macos/test-wine.sh -p hayt-gpu --lib
```

### Sharing caches with an existing Rosetta prefix

By default, Hayt stores its shader translation cache (`shaders/`), `early-pipelines.txt`, and Metal pipeline archive (`metal/`) under `%LOCALAPPDATA%\hayt\cache` inside `WINEPREFIX`. With the built-in Direct-AIR 2.7 backend, the Metal bridge buckets compiled `MTL4Archive` / `MTLBinaryArchive` batches under a stable Direct-AIR tag keyed on GPU family (no external converter library required).

- **Automatic APFS seeding (`./setup.sh --wine`):** When `./setup.sh --wine` initializes a fresh ARM64 prefix and finds an existing cache under `target/wineprefix-play`, it automatically clones `shaders/`, `early-pipelines.txt`, and `metal/` via APFS copy-on-write (`cp -cR`, zero extra disk space; set `HAYT_ARM64_SEED_CACHE=0` to skip).
- **Prewarm ARM64 Metal archives:** run `hayt prewarm --profile seriesx-1440p-rt "/path/to/<title executable>.exe"` (or **System → Prepare recent pipelines** in `Hayt.app`).
- **Shared cache folder:** point `HAYT_CACHE_DIR` at a folder **outside the repository** (Hayt's asset policy rejects cache paths inside the checkout; `hayt` automatically converts POSIX paths to Wine `Z:\...` paths for `hayt-rt.exe`):
  ```sh
  HAYT_CACHE_DIR="$HOME/Library/Caches/hayt-shared-cache" \
    ./target/release/hayt run "/path/to/<title executable>.exe"
  ```

---

## Manual & advanced reference

### Switching an existing Wine prefix between CrossArchitecture and FEX

Wine 12's `load_arm64ec_module()` reads the `(Default)` value (`/ve`) of `HKLM\Software\Microsoft\Wow64\amd64`:

```sh
# Switch prefix to Apple CrossArchitecture.framework:
WINEPREFIX="$PWD/target/wineprefix-arm64-play-crossarch" \
  target/wine-arm64/bin/wine reg add \
  'HKLM\Software\Microsoft\Wow64\amd64' /ve /t REG_SZ /d libcrossarchitecture.dll /f

# Switch prefix to FEX:
WINEPREFIX="$PWD/target/wineprefix-arm64-play" \
  target/wine-arm64/bin/wine reg add \
  'HKLM\Software\Microsoft\Wow64\amd64' /ve /t REG_SZ /d xtajit64.dll /f
```

When staging GPTK 4.0 beta 4 manually (preserving Apple code signatures with `ditto`):
- `CrossArchitecture.framework` → `target/wine-arm64/lib/external/CrossArchitecture.framework`
- `libcrossarchitecture.so` → `target/wine-arm64/lib/wine/aarch64-unix/libcrossarchitecture.so`
- `libcrossarchitecture.dll` → `target/wine-arm64/lib/wine/aarch64-windows/libcrossarchitecture.dll`

### A start that hangs the GPU

If the Metal bridge gives up on the GPU (`halting submissions` in the log) in the first five minutes of a run under ARM64 Wine, the picture stands still for good. `hayt run` then waits ten seconds, ends the title with `wineserver -k` and starts it again, at most twice (`apps/hayt-cli/src/boot_restart.rs`, all Apple families). The log of the hung start is kept as `last-session.hung-1.log` beside the new one. A title that still draws, or that only stands still, is never ended. Not done with Mast, for benchmark runs (`--benchmark`), or without a log (`--no-report`).

### Environment variables

| Variable | Default / Effect |
|---|---|
| `HAYT_WINE_ARM64=1` | Opt into native ARM64 Wine (`target/wine-arm64/bin/wine` or `~/Library/Caches/hayt-macos-arm64/target/wine-arm64/bin/wine`) in `hayt` and `test-wine.sh` |
| `HAYT_ARM64_TRANSLATOR` | `auto` (prefers CrossArchitecture when `libcrossarchitecture.dll` is installed), `crossarch`, or `fex` |
| `HAYT_ARM64EC=1\|0` | Auto-enabled when `WINE` is `arm64` and the cached ARM64EC SDK + Rust target exist; set `0` to run x86-64 `hayt.exe` under FEX/CrossArch |
| `HAYT_BRIDGE_ARCH` | `arm64` or `x86_64` for `tools/macos/build-metal-bridge.sh` (auto-selected by `hayt`) |
| `HAYT_ARM64EC_SDK` | Override cached ARM64EC SDK path (default `~/Library/Caches/hayt-macos-arm64/arm64ec-sdk`) |
| `HAYT_LLVM_MINGW` | Override `llvm-mingw` root (default `target/llvm-mingw`) |
| `WINE_SIGNED_LOADER` | Path to a pre-signed/notarized ARM64 `wine.app` (or `.zip` containing `wine.app`) used by `./setup.sh --wine` and `build-wine-arm64.sh` without requiring a local Apple Developer account |
| `HAYT_ARM64_LOADER_FETCH=0` | Do not download the signed `wine.app` loader in `./setup.sh --wine` (`HAYT_ARM64_LOADER_URL` names another release archive that holds the same loader) |
| `HAYT_AUTO_PROVISION=1` | Let `./setup.sh --wine` create a provisioning profile with `xcodebuild -allowProvisioningUpdates` when no loader or profile is found; it registers an App ID and this Mac on your paid team (`WINE_TEAM_ID` and `WINE_BUNDLE_ID` choose the team and App ID used by `provision-arm64-loader.sh`). Off unless set |
| `HAYT_SLEEP_DIRECT` | `audio` under `HAYT_WINE_ARM64=1` (managed in `crates/hayt-core/src/run_config.rs`): only the title's audio threads sleep without Wine's yield, and any other thread that spins on `Sleep(0)` rests 200 µs between its looks after the first 16 in a row (all Apple families; the effect on heat and frame time is not measured). With `1` on ARM64 Wine the title's mixer fell behind and the sound stuttered (Apple family 10, M5 Pro) |
| `HAYT_AUDIO_CUSHION_MS` | `20` under `HAYT_WINE_ARM64=1` (managed in `crates/hayt-core/src/run_config.rs`): a 20 ms reserve in front of CoreAudio for the title's output stream. `0` turns it off |
| `LMISXH_AKMOCL_EFLAGS=0` | Auto-set for ARM64 Wine (required by FEX-darwin on upstream Wine 12) |
| `FEX_MULTIBLOCK=1`, `FEX_DISKCACHE=1`, `FEX_DISABLEL2CACHE=1`, `FEX_DISKCACHEMAXFILESIZE=4294967296` | Auto-set for ARM64 Wine; disabling FEX's L2 cache prevents 2,048-page cap thrashing on large executables |
| `FEX_HOSTFEATURES=disableafp,disablerpres` | Auto-set for ARM64 Wine on Apple family 9 (M3 and M4; measured by its author on an M4 only): FEX does not use the chip's alternate floating-point mode, so it does not write `FPCR` at every call between the title and native code. `disablerpres` goes with it: without that mode the chip's estimates of 1/x and 1/√x have 8 good bits, not the 12 of x86, so FEX divides as on an M1. The first start after the change translates the title's code again |
| `HAYT_CACHE_DIR` | Override `%LOCALAPPDATA%\hayt\cache` (must be outside the repository; `hayt` normalizes POSIX paths to `Z:\...`) |
| `HAYT_ARM64_SEED_CACHE=0` | Skip automatic APFS copy-on-write seeding of a fresh ARM64 prefix cache from `target/wineprefix-play` in `./setup.sh --wine` |

### Wine 12, FEX, and ARM64 Metal notes

- **Wine 12 patches (`tools/macos/patches-wine12/`):**
  - `ntdll-skip-host-mappings.patch`: skips host-mapped regions (e.g. Metal allocations) when scanning for free Wine VA space.
  - `coreaudio-event-timer.patch`: CoreAudio event-driven timer fix.
  - `winebus-input-report-queue.patch`: Wine keeps at most 32 unread controller reports, and the axes of one reading are one report, so that input cannot arrive seconds late. Not measured in play. Pads that Hayt reads itself (DualSense) do not pass here. Wine has to be built again for it.
  - `coreaudio-follow-default-output.patch`, `coreaudio-underrun-cushion.patch`, `coreaudio-vanished-output.patch`: the three CoreAudio patches of `tools/macos/patches`, rebased onto Wine 12.0-rc1. The second counts render streams that run dry (`HAYT_AUDIO_DIAG=1`) and gives `HAYT_AUDIO_CUSHION_MS` its effect; without it the switch does nothing on ARM64 Wine.
  - `wine-ntdll-macos-arm64-x18-legacy.patch`: for a loader linked against a macOS SDK older than 13.0 (the fetched one). Wine leaves the per-thread x18 switch alone, since the system keeps x18 for such a process and the switch traps; the first 4 GB such a loader reserves as `__PAGEZERO` are handed back before the first mapping, which the system allows to a loader holding the cross-architecture entitlement; and the loader's own preload ranges are ignored. A loader built on SDK 13.0 or newer with the x86-64 layout is not affected.
  - `mmdevapi-spatial-stream-release.patch`: stops a spatial audio stream's audio client and timer thread as soon as the client releases the stream, even if spatial audio objects are released later.
  - `winemac-metal-functions.patch`: exports `macdrv_functions` so `hayt_metal.so` can attach `CAMetalLayer` to a Wine `HWND` without CrossOver, and detaches `data->client_view` so GDI flushes during fullscreen transitions do not hide the Metal view (`tools/macos/build-metal-bridge.sh` also auto-resizes and syncs the view on fullscreen enter/exit).
  - `wine-msync.patch`: CrossOver's LGPL 2.1+ Mach-semaphore `inproc_sync` backend for `WINEMSYNC=1`.
  - `wine-ntdll-macos-arm64-tso-cpuregs.patch`: enables per-thread Apple Silicon Hardware TSO via `thread_set_x86_64_compat(1)` and populates dynamic ARM64 CPU ID registers + synthesized `CTR_EL0` so FEX detects LSE/LSE2/AFP/RPRES.
  - `wine-ntdll-macos-map-jit.patch`: backs `MEM_EXTENDED_PARAMETER_WINE_UNIX_JIT` with `MAP_JIT`, eliminating software W^X `mprotect` TLB shootdowns on FEX JIT buffers.
  - `wine-ntdll-arm64ec-reset-insimulation.patch`: clears stale `InSimulation` after `ResetToConsistentState` for `libcrossarchitecture.dll` exceptions without affecting FEX.
  - `wine-ntdll-arm64ec-crossarch-protect-lock.patch`: avoids holding `libcrossarchitecture.dll`'s global `NotifyMemoryProtect` spinlock across `PAGE_READONLY`/`PAGE_READWRITE` `NtProtectVirtualMemory` syscalls.
- **FEX build & patches (`tools/macos/build-fex-arm64.sh`, `tools/macos/patches-fex/`):**
  - Pulls the macOS patch queue from `https://github.com/dbc-hbin/FEX-darwin.git` (pinned to `FEX_DARWIN_COMMIT=08348006f2362249d5d4957c955bfc3a9e76e0fd`) against upstream `FEX-2611` (`FEX_UPSTREAM_COMMIT=e3b30dda25342362588ed1096494bea019cde4cd`). To update, bump those two commits in `tools/macos/build-fex-arm64.sh` and re-verify the filtered patch list and `tools/macos/patches-fex/` apply cleanly.
  - Applies the 5 `hadron/` macOS patches + 14 verified non-codegen `FEX-darwin` `local/` patches, initializes all required submodules (including `Source/Common/cpp-optparse`), and passes macOS-safe CMake tuning flags (`-DTUNE_ARCH=generic -DTUNE_CPU=none -DRANGES_NATIVE=OFF -DENABLE_JEMALLOC_GLIBC_ALLOC=OFF` + host page alignment) so fresh builds succeed cleanly on macOS.
  - `0001-macos-arm64-perf-codebuffer-readfile-diskcache.patch`: raises `SharedCodeBuffer` to 512 MiB initial / 1024 MiB max, short-circuits `BTCpu64NotifyReadFile` on non-executable ranges, and guards concurrent `DiskCache::Lookup` races.
  - `0002-fexcore-flush-avx-high-before-side-effects.patch`: flushes dirty `AVXHigh`/`DF`/`MM` lanes to `CPUState` before faulting instructions so `PAGE_READONLY` VEH fault-resume preserves upper 128-bit `YMM` lanes (`DiskCache::FormatVersion` `44 -> 4401`).
  - `0003-fexcore-shorter-immediates-avx-high-stores-fpcr.patch`: immediates and displacements of up to 32 bits are no longer kept patchable in the disk cache, an AVX high lane that `CPUState` already holds is not stored again, and `ExitFunctionEC` writes `FPCR` only when a bit changes (`DiskCache::FormatVersion` `4401 -> 4402`). Its author measured about 12% fewer processor instructions and 15% less processor energy a frame, on an M4 only. FEX has to be built again for it.
- **Packet channel trap (`crates/hayt-loader/src/crash.rs`, `KNOWN_TRAPS`):** the title's loading-screen loop waits only 100 ms for its 96 KB packet channel to be drained, then writes anyway; with the title's code translated on ARM64 the drain could fall behind about 15 s into a start and the full channel's `int3` ended the title. Hayt steps over that one trap where its bytes match, so the append takes its own "no room" return and drops the packet; the log line `stepped over the title's breakpoint ... offset=0x4dcbc9d n=...` counts the drops.
- **`HAYT_SUBRENDER_WORKERS` on ARM64EC:**
  - `apps/hayt/src/subrender.rs` patches x86-64 code/data tables and is `x86_64`-only. The lighting split, job order and boost (`subrender_lpt.rs`) also run on ARM64EC with the title's 5 threads, through x86-64 stubs written at run time. Under ARM64EC, Hayt keeps the title's 5 recording threads with async compute enabled (whereas Rosetta's `HAYT_SUBRENDER_WORKERS=8` disables async compute), which is why ARM64 logs ~60% more GPU submits per 5 s than Rosetta for the same frames.
- **Spatial audio steady retry on Wine 12 (`crates/hayt-hle/src/modules/audio/steady.rs`):**
  - `retry_full` uses `sleep_direct::sleep(1)` (yield-free wait when `HAYT_SLEEP_DIRECT` is active) and `EndUpdatingAudioObjects` clears any stale Wine 12 timer wake (`ResetEvent`) fired while waiting for CoreAudio to drain a full buffer, so `HAYT_AUDIO_STEADY=1` runs cleanly on ARM64 Wine 12 without phase-locking the mixer.
- **Native ARM64 Metal in-pass render barriers (`tools/macos/build-metal-bridge.sh`):**
  - On native `arm64` Metal, `memoryBarrierWithScope:afterStages:beforeStages:` with `MTLRenderStageFragment` in `afterStages` fails Metal validation and drops fragment UAV ordering. On `__aarch64__`, `K_BARRIER` inside an open render pass splits the pass across `fence` (promoting intermediate `DontCare` store actions to `Store` and replaying bound render state onto the reopened encoder).

### Maintainer note: signing & notarizing a redistributable 70 KB `wine.app` stub

To host a tiny one-time `wine-arm64-loader.zip` so end users do not need a paid Apple Developer account:

1. Embed a Developer ID provisioning profile (with `Cross-Architecture Support` enabled) at `wine.app/Contents/embedded.provisionprofile`.
2. Sign `wine.app` with your `Developer ID Application` identity, Hardened Runtime (`--options runtime --timestamp`), and an entitlements plist granting:
   - `com.apple.developer.cross-architecture-support` = `true`
   - `com.apple.security.cs.disable-library-validation` = `true` *(required so Hardened Runtime allows `dlopen()` of locally built `ntdll.so`, `hayt_metal.so`, `libarm64ecfex.so`, and `libcrossarchitecture.so`)*
   - `com.apple.security.cs.allow-jit` = `true`
   - `com.apple.security.cs.allow-unsigned-executable-memory` = `true`
3. Link `wine.app` against macOS SDK 13.0 or newer (never legacy SDK 12.0, which forces custom `x18` ABI on at thread startup and traps Wine 12's `os_set_custom_x18_abi_enabled(true)` on macOS 26.4+). Notarize and staple `wine.app`, archive with `ditto -c -k --keepParent wine.app wine-arm64-loader.zip`, and validate locally with:
   ```sh
   tools/macos/build-wine-arm64.sh --check-loader wine-arm64-loader.zip
   ```

---

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `wine.app` killed immediately by AMFI / `CPProfileManager Code=-212` | Profile used Hardware UUID instead of Provisioning UDID, or `wine.app` was ad-hoc re-signed | Re-run `./setup.sh --wine` — it prints the exact **Provisioning UDID**, validates your profile against it, and never ad-hoc signs `wine.app` |
| `EXCEPTION_ILLEGAL_INSTRUCTION` (`c000001d`) + `invalid frame` on `wineboot --init` (inside `os_set_custom_x18_abi_enabled`) | `wine.app` loader linked against macOS SDK < 13.0 with a Wine built without `wine-ntdll-macos-arm64-x18-legacy.patch`; or `wine` itself was linked against macOS SDK < 13.0 (e.g. legacy `-platform_version macos 15.0 12.0`), which starts threads with custom `x18` ABI already enabled on macOS 26.4+ and aborts Wine 12's `os_set_custom_x18_abi_enabled(true)` toggle | Rebuild ARM64 Wine with `./setup.sh --wine` or use a `WINE_SIGNED_LOADER` linked against macOS SDK 13.0+ (check with `otool -arch arm64 -l <loader> \| grep -A 6 LC_BUILD_VERSION`) |
| `hayt_metal.dll loaded without its unix library` | Missing `arm64` bridge build or `x86_64` stub on `HAYT_METAL_DLL` | Re-run `./setup.sh --wine` or `HAYT_BRIDGE_ARCH=arm64 sh tools/macos/build-metal-bridge.sh target/metal-arm64 target/llvm-mingw/bin/arm64ec-w64-mingw32-clang` |
| FEX aborts or hangs at startup on upstream Wine | `LMISXH_AKMOCL_EFLAGS` unset | Export `LMISXH_AKMOCL_EFLAGS=0` (`hayt` and `test-wine.sh` set this automatically) |
| `ARM64EC SDK not found` when linking `arm64ec-pc-windows-msvc` | Cached Microsoft ARM64X `.lib` files missing | Run `tools/macos/fetch-arm64ec-sdk.sh` (or `./setup.sh --wine`) |
