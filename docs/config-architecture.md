# Configuration & HardwarePolicy Architecture

Hayt replaces scattered shell defaults and implicit environment sentinel flags with a single typed resolver in `crates/hayt-core/src/run_config.rs` shared by the host CLI (`hayt`), the SwiftUI launcher (`Hayt.app`), and the guest runtime (`hayt-rt.exe`).

## 6-Layer Linear Precedence

Every run resolves settings in deterministic order (later layers override earlier ones, while coded safety fallbacks always emit diagnostics):

1. **`CompiledDefault`:** Compiled baseline and verified `EngineBaseline` defaults (Direct-AIR 2.7, Metal 4 command/FX/pass merge/compute lookahead, TBDR `MTLStoreActionDontCare`, MetalFX direct output, occlusion queries, AGX shader optimizations, etc.).
2. **`HardwarePolicy`:** Deterministic rules derived from detected or simulated `HostCaps` (`gpu_family` 7–10, `chip_tier`: `base` / `pro` / `max` / `ultra`, `ram_gb`, `fanless`, `macos_major`, `runtime`: `arm64-crossarch` / `arm64-fex` / `arm64-mast`, `fsr4_installed`, `redstone_installed`). When using the `default` profile, `HardwarePolicy` also chooses the initial console profile, resolution, and lighting tier for the Mac.
3. **`Profile`:** Declarative `profiles/*.toml` (`default`, `16gb-safe`, `max-fps-720p`, `max-fps-1080p`, `performance-1080p-rt`, `series-s-1080p-rt`, `seriesx-1440p-rt`, `seriesx-1440p-high-rt`, `seriesx-1440p-pro-rt`, `seriesx-4k-rt`, `seriesx-4k-pro-rt`, `bench-seriesx-1440p-nofg`) covering `[intent]` plus optional `[title_set]` and `[experimental_overrides]`.
4. **`SettingsIni`:** Title-local F10 in-game `settings.ini` preferences when present.
4.5. **`Workaround` & `SafeMode`:** Shared persistent local workarounds (`workarounds.toml`, applied to both CLI and Launcher unless `--no-workarounds` is passed) and optional Safe Mode escalation (`--safe` reverts soaking runtime defaults without rebuilding shaders; `--safe-full` also reverts Metal 4 / shader-compiler opts after confirmation).
5. **`ExplicitEnv`:** Explicit CLI flags (`--output`, `--rays`, `--fg`, `--hdr`, `--runtime`, `--set KEY=VAL`) and `HAYT_*` environment variables.
6. **`Fallback`:** Coded safety and capability fallbacks (always logged, never silent).

## Apple Silicon HardwarePolicy Matrix (Families 7–10)

| Host Dimension | Policy Effect |
|---|---|
| **Apple 7–8 (M1 / M2)** | `HAYT_METAL_BOUNDS=1`, `HAYT_METAL_IR_YIELD=1`, `HAYT_NATIVE_ATOMICS=0` and `HAYT_HAIR_ORDER=1` on Apple 7 (Apple 8: `1` and `0`, native 64-bit min/max; every other 64-bit atomic keeps its lock), `HAYT_NATIVE_F16=0`, `HAYT_AGX_FAST_VALU=0`, `HAYT_METAL_RT_TOP_REFIT=0`, `HAYT_FSR4_KERNELS=port`. With 16 GB: `HAYT_STREAM_BUDGET=2800`. Pro, Max and Ultra (6 or more performance cores): `HAYT_UPLOAD_ASSIST=1`. With Metal 4 and rays (`HAYT_RAYS` 1/hw/hybrid, `HAYT_METAL4_CMD` not 0, macOS 26+): `HAYT_MTL4_RT_M3=2`, `HAYT_MTL4_RT_M3_LEAN=1` (ray structures on a Metal 3 queue, batched, lean barriers), and `HAYT_METAL_RT_TOP_REFIT=0`, `HAYT_METAL_RT_SKIP_STATIC_TLAS=0`, `HAYT_METAL_RT_COALESCE_CALLS=0`, `HAYT_METAL_RT_FAST_TRACE=0`. Apple 9+ keeps `HAYT_MTL4_RT_M3=0`, `HAYT_MTL4_RT_M3_LEAN=0`, and with hardware rays on macOS 26+ has `HAYT_METAL_RT_FAST_TRACE=3` (static bottom-level structures built for fast traversal; top levels unchanged; not measured yet). |
| **Apple 9 (M3 / M4)** | `HAYT_NATIVE_ATOMICS=1`, `HAYT_NATIVE_F16=1`, `HAYT_AGX_FAST_VALU=1`, `HAYT_FSR4_KERNELS=hayt`, `HAYT_METALFX_FG_SETTLE=1`, `HAYT_METALFX_FG_FLOW_DIV=4`, `HAYT_MTL4_CLAMP_BARRIER=1`, `HAYT_METAL_TARGET_EVICT_ANY=0`, `HAYT_WIRE_OVERLAY=1`, `HAYT_TYPED_ONE=1`, `HAYT_SLOT_NULLS=1`, `HAYT_METAL_BOUNDS=0`, `HAYT_CUBE_DIRECT=1`, `HAYT_SHADER_BITS=1`, `HAYT_OWN_LIGHTS=1`. |
| **Apple 10 (M5+)** | `HAYT_NATIVE_ATOMICS=1`, `HAYT_NATIVE_F16=1`, `HAYT_AGX_FAST_VALU=1`, `HAYT_METALFX_FG_SPACING=1`, `HAYT_METAL_PRESENT_FILTER=metalfx`, `HAYT_METALFX_FG_SETTLE=1`, `HAYT_METAL_TARGET_EVICT_ANY=1`, `HAYT_WIRE_OVERLAY=1`. Apple 11 (M6), which keeps 32-bit denormals: `HAYT_AGX_FAST_VALU=0`. |
| **Compute forward progress (macOS 27+)** | `HAYT_METAL_FWD_PROGRESS=2` on Apple 11 (M6) only; `0` (Metal decides) on Apple 7–10, which have no forward progress guarantee. |
| **Apple 9+ upscaling & FG defaults** | When **FSR 4 v5.3** and **AMD Redstone** are installed (done automatically by base setup), Apple 9+ (M3–M5) defaults to FSR 4 v5.3 and `HAYT_METALFX_FG=redstone` (`apple9+-redstone-default`, falling back cleanly to MetalFX if missing or on unsupported sizes). Apple 7–8 (M1–M2) stay on MetalFX by default; explicit user choices are always respected. |
| **Read-ahead by RAM** | `HAYT_LOAD_AHEAD=0` below 24 GB, `2` (GiB) from 24 GB, `4` from 32 GB: the places the last load read are read into the file cache at the next start. |
| **<= 18 GB RAM** | `HAYT_METAL_GOVERNOR=1`, `HAYT_METAL_BUF_HEAP_MB=64`, `HAYT_METAL_TEX_HEAP_MB=32`, `HAYT_METAL_KEPT_MIPS_MB=320`, `HAYT_DSTORAGE_MEMCACHE=0`, `HAYT_DSTORAGE_MEMCACHE_ZLIB=0`, `HAYT_DSTORAGE_MEMCACHE_MB=0`, `HAYT_DSTORAGE_MEMCACHE_ZLIB_MB=0`, `HAYT_METAL_RT_POSITIONS_MB=256`, `HAYT_IDLE_TEXTURE_MEMORY=30`, `HAYT_METAL_STAGING_FIT=1`, `HAYT_METAL_HEAP_COMPACT=1`, `HAYT_LEAN_SHADERS=1`, `HAYT_SPILL_SHADERS=1` (`HAYT_DIRECT_TEXTURES=1` on Apple 10 `<= 16 GB`). 18 GB also gets `HAYT_METAL_KEPT_MIPS_MOST_MB=2048`: spare memory past 1.5 GB raises the kept-mip ceiling (measured on one Apple 9 Mac with 18 GB only). |
| **24 GB RAM** | `HAYT_METAL_KEPT_MIPS_MB=512`, `HAYT_METAL_KEPT_MIPS_MOST_MB=2048`, `HAYT_DSTORAGE_MEMCACHE_MB=512`, `HAYT_DSTORAGE_MEMCACHE_ZLIB_MB=256`, `HAYT_METAL_RT_POSITIONS_MB=512`, `HAYT_IDLE_TEXTURE_MEMORY=30`, `HAYT_METAL_STAGING_FIT=1`, `HAYT_METAL_HEAP_COMPACT=1`. |
| **32–36 GB RAM** | `HAYT_METAL_TEX_HEAP_MB=64`, `HAYT_METAL_KEPT_MIPS_MB=2048`, `HAYT_DSTORAGE_MEMCACHE_MB=1024`, `HAYT_DSTORAGE_MEMCACHE_ZLIB_MB=512`, `HAYT_METAL_RT_POSITIONS_MB=512`, `HAYT_IDLE_TEXTURE_MEMORY=60` (32 GB: `HAYT_METAL_STAGING_FIT=1`). |
| **>= 48 GB RAM** | `HAYT_METAL_TEX_HEAP_MB=64`, `HAYT_METAL_KEPT_MIPS_MB=4096`, `HAYT_DSTORAGE_MEMCACHE_MB=4096`, `HAYT_DSTORAGE_MEMCACHE_ZLIB_MB=1024`, `HAYT_METAL_RT_POSITIONS_MB=512`, `HAYT_IDLE_TEXTURE_MEMORY=60`. |
| **Series S console profile** | Automatically sets `HAYT_SERIES_S_POOLS=fit` unless explicitly or profile-overridden. |
| **Hardware-adaptive `default` profile** | Apple 7–8 or `<= 18 GB` → Series S without rays (`720p` fanless, `1080p` active; crowd/traffic/draw `0.3/0.3/0.5`, or `0.4/0.4/0.6` on active 16–18 GB Apple 9+); fanless Air `>= 24 GB` → Series S `720p` (rays & `0.5/0.5/0.7` on Apple 10+, no rays & `0.4/0.4/0.6` on Apple 9); all fanless Airs (16 / 24 / 32 GB) also default to `50%` (`performance`) render scale, `20 FPS` native cap (`40 FPS` displayed with 2× FG), and Redstone `ane-worker` on Apple 9+; active Base / Apple 9 Pro `>= 24 GB` → Series S `1080p` HW RT (`0.5/0.5/0.7`); active Apple 10+ Pro `24 GB` → Series X `1080p` HW RT (`0.5/0.5/0.7`); active Apple 9+ Max/Ultra `>= 32 GB` or Apple 10+ Pro `>= 36 GB` → Series X `1440p` + Virtual 4K UI + HW RT (`1.0/1.0/1.0`). |
| **macOS 15 (< 26)** | Coded fallback disables `HAYT_METAL4_CMD=0`, `HAYT_MTL4_FX=0`, and `HAYT_METALFX_FG=0` (`macos-pre26-no-mtl4`). |
| **macOS 26** | Coded fallback forces `HAYT_METAL_MTL4_COMPILER=0` (`macos26-mtl4-compiler-crash`) while keeping Metal 4 command queues active. |
| **macOS 27+** | Full Metal 4 command queues and compiler, Native ARM64 Wine 12 (`arm64-crossarch` / `arm64-fex`), and external Mast Framework (`arm64-mast`). |

## Startup Manifest & Reproducibility Hashes

Every launch logs a single-line manifest:

```text
hayt-run: profile=seriesx-1440p-rt intent=31f108ec effective=692a9da9 | console=series-x out=2560x1440 up=metalfx/balanced rays=1 fg=1 hdr=0 | host=apple9/64g/macos27/arm64-crossarch | overrides=0 fallbacks=0 warnings=0
```

- `intent=` (`blake3`, 8 hex chars): hashes the user/profile workload intent. Two A/B arms must share the same `intent=` hash unless `--allow-intent-diff` is passed.
- `effective=` (`blake3`, 8 hex chars): hashes the full post-policy resolved configuration.

## Validation & Typos (`--strict` / `--allow-var`)

Inspect or validate any configuration without launching a runtime:

```bash
hayt config profiles
hayt config --effective --profile seriesx-1440p-rt --explain
hayt config --effective --host gpu=apple7,ram=16,macos=26 --format json
hayt config --effective --strict --allow-var HAYT_EXPERIMENTAL_KNOB
```

Unknown `HAYT_*` variables produce a Levenshtein typo suggestion and fail under `--strict` unless explicitly opted in via `--allow-var` or `HAYT_ALLOW_UNKNOWN`.

## Diagnostics, Safe Mode, Workarounds & Local Burst Snaps

`crates/hayt-core/src/diagnose.rs` provides a single diagnostic and troubleshooting engine shared by `hayt` CLI and the SwiftUI launcher (`--json`):

```bash
hayt diagnose                              # Triage ~/.cache/hayt/last-session.log + host health + non-default overrides
hayt diagnose --symptom water --json       # Filtered soaking-default checks for this Mac
hayt diagnose --issue                      # Clean-room, text-only GitHub issue draft & pre-filled URL
hayt run --safe <game.exe>                 # Fast Safe Mode (zero shader cache rebuild)
hayt run --snap <game.exe>                 # Arm zero-overhead local burst capture; run `hayt snap` while playing
hayt snap --watch 5                        # In a --snap session: save the pictures around anything that flashes for 1-3 pictures
hayt snap --passes                         # In a --snap session: write down what every compute dispatch of 2 frames reads and writes
hayt perf-trace --hours 2                  # Apple's Metal performance trace of a slow run (macOS 27+), kept local
hayt workaround add HAYT_METAL_CANONICAL_SPANS=0 --reason "water squares"
hayt workaround list                       # Show active saved workarounds & last-known-good state
hayt cache reset                           # Confirmed shader/pipeline cache reset (prompts [y/N], or --yes)
```

- **Surgical single-flag fixes first:** When log triage pinpoints a specific failure (outdated Mast, 16 GB OOM, Redstone init failure, Metal 4 halt, or binary archive corruption), `hayt diagnose` recommends disabling only that single feature rather than jumping straight to Safe Mode.
- **Confirmed cache resets:** Both `hayt run --reset-cache` (isolated temp cache test) and `hayt cache reset` require explicit confirmation (`[y/N]` or `--yes`) before discarding or bypassing cached shaders/pipelines.
- **Flash watch:** `hayt snap --watch [minutes]` (5 by default, `0` ends it) looks at every rendered picture for places that are wrong for one to three pictures, such as a road going black or a lost tile, and saves the picture before, the wrong ones and the one after as `watch-NN-b0.png` and so on (at most 24 finds; `hayt bench flicker` reads them). It only collects; a person judges, because muzzle flashes and lightning are found too. It compares colours without the motion of the picture, so it judges only while the camera is still or slow. It does not see generated frames, faults of four pictures or more, or HDR output. It costs a full-screen copy a picture, some CPU time and about 120 MB at 1440p while on, so do not measure speed with it. Not yet run in the title.
- **Pass log:** see [below](#pass-log-who-reads-what).
- **Clean-room boundary:** Local burst PNGs (`hayt run --snap` + `hayt snap`) stay strictly on the user's Mac outside the repository and are never included in `--issue` output.

### Pass log: who reads what

`hayt snap --passes [frames]` (2 by default, at most 4) writes one text file with every compute dispatch, direct and indirect, and the copies, clears, resolves, upscales and draws between them, in the order the title submits them: program name and hash, size, the memory each reads and writes, and which operation made or uses it. It is for judging whether a pass could run every other frame. Steps for a tester:

1. Start the game with the log armed: `./target/release/hayt run --snap --profile seriesx-1440p-rt "/path/to/<title>.exe"`
2. Go to the place to look at (outdoors with fog and clouds, or indoors with bounced light) and stay there a few seconds.
3. With the game still running and not paused, in another terminal in the same folder: `./target/release/hayt snap --passes`
4. It prints `send this file:` and a path ending in `passes-01.txt`. Send that one file. Once per place is enough; each call makes a new file.

The file has names, addresses, sizes and formats only: no shader code, textures, memory contents or local paths. It explains its own signs at the top. The title takes its views from the heap by computed numbers in many programs; such a dispatch is marked `unknown:` and its lists are not complete, so a missing link proves nothing there. `maybe:` lines are guesses from its constants. Without `--snap` nothing looks for a request; with it, one file is looked for every 16 presents, and nothing is noted until asked. The frames being noted are slower. Metal only. Not yet run in the title.

## Shader Cache Decoupling & BridgeConfig ABI 44

- `crates/hayt-gpu/src/shader_cache.rs` keys cache buckets on explicit `SHADER_CACHE_FORMAT_VERSION` and `shader_option_bitmask()` rather than `include_bytes!("shader_cache.rs")`, avoiding spurious cache invalidations on unrelated edits.
- `BridgeConfig` (`crates/hayt-metal-proto/src/config.rs` ↔ `bridge/metal/bridge-config.h`) defines 34 explicit `u64` fields plus `reserved: [u64; 4]` (38 `u64` slots / 304 bytes total, ABI 44) sent to the Metal bridge via `Call::Configure = 31` right before `Call::Init`. Exact struct size and field offsets are verified by `tools/tests/bridge-abi-parity.sh`.
