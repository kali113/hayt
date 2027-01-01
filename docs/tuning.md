# Tuning guide

How to set Hayt up for your Mac before the first start, and what to change while you play. Every setting has a working default; this page says what each one trades.

For general settings, the higher source wins. [DualSense launch defaults](#dualsense-launch-defaults) have separate live overrides.

1. **Environment variables** you put in front of a launcher (`HAYT_*`, `RAYS`). They win over everything.
2. **The F10 menu** and its file, **`settings.ini`**, beside your saves.
3. **The launcher's defaults** (`tools/macos/play-main-mac.sh`, `tools/macos/rays.sh`, `tools/macos/repro-native.sh`).

```bash
# A variable before the launcher applies to that run only:
HAYT_METAL_PRESENT_FILTER=linear tools/macos/repro-native.sh "/path/to/<title executable>.exe"
```

---

## 1. Pick a launcher

| Launcher | Use it for |
|---|---|
| `tools/macos/repro-native.sh <exe>` | **Recommended.** Native Metal backend, Series S profile, the title's own output size (the stand-in lighting unless `RAYS` says otherwise, see section 3) |
| `HAYT_GAME_EXE=<exe> tools/macos/play-logged.sh <name>` | The same, with the session's log kept in `bench-logs/<name>.log` (frames over 100 ms are noted) |
| `tools/macos/play-main-mac.sh <exe>` | Apple's D3DMetal path. No Metal ray tracing |

`HAYT_CONSOLE=series-x` plays the Series X profile (more memory and GPU load; Series S is the measured one).
In the launcher’s **Advanced** tab, search for `HAYT_SKIP_CPU_CHECK`, enable it and enter `1` only if your environment can execute AVX2 instructions despite failing the startup check. This skips the check alone. Without AVX2 support or emulation, the game can still crash with an illegal instruction. Leave it disabled by default.


Start screens: `HAYT_KEYS=menu:Enter` (or **Auto-load** on the launcher's **Play** tab) automatically presses Enter on the initial prompt and startup menu screens so the title loads straight into your saved game, then disarms permanently once the 3D world renders. Leave unset (off by default) to stay on the main menu.

Intro movies: `HAYT_SKIP_MOVIES=intro` skips movies opened before the 3D world starts rendering while keeping in-game movies. `HAYT_SKIP_MOVIES=all` skips every movie, and a comma-separated list selects names (`HAYT_SKIP_MOVIES=intro*.bk2,logo.bk2`; `*` matches any run of characters, case is ignored). `HAYT_SKIP_MOVIES=log` logs movie opens without skipping. By default, hooked `Bink2Scarlett.dll` movies use fast-finish mode (open muted, report ready immediately, and jump once to the final frame without wrapping back to frame 1) so titles that wait for playback end finish cleanly without hanging on a black screen; loose `.bk2`/`.bik` files still skip as not found when Bink2 is not hooked. Prefix a rule with `fast:` (for example `fast:intro`) to disable loose-file skipping, or `fail:` (for example `fail:intro`) to opt into returning `NULL` from `BinkOpen*`. Off by default.

Mods: `HAYT_MODS=1` (`1`, `on`, or `true`, case-insensitive) loads `.dll` and `.asi` plugins from `mods/` beside `hayt-rt.exe` (for example `target/x86_64-pc-windows-gnullvm/release/mods/` under Mast). `HAYT_MODS_DIR=<path>` loads from an explicit folder instead (and may be combined with `HAYT_MODS=1`). Under Mast, host paths inside the game directory map automatically to `E:\...`; folders outside `E:\` and `C:\` are not visible to the guest and print a warning. If a recognized `.asi` plugin host DLL is present in the same folder, it loads first and sibling `.asi` files are deferred to it. Load outcomes (`loaded`, `failed` with Win32 error code, `deferred`, and `folder unavailable`) are printed to stdout. On the native Metal backend, script and gameplay mods that do not hook Windows DXGI or D3D12 `Present` can run normally, whereas trainers and overlays that hook `IDXGISwapChain::Present` or `d3d12.dll` command queues will load and respond to hotkeys or scripts without rendering their overlay because the native Metal backend presents through `CAMetalLayer` instead of PC DXGI/D3D12. Off by default.

---

## 2. The F10 settings menu

Press **F10** (fn+F10 on a Mac keyboard), or a pad's **View and Menu buttons together**. Arrows or the d-pad move, Enter or A changes a value, Esc or B goes back, Tab or the shoulders change the page. While the menu is open the game gets no input.

Each change takes effect at once and is written at once to `settings.ini`. `default` leaves what the launcher sets. The menu holds Hayt's own options only; the title's own settings stay the title's.

### Picture page

| Option | Values | Notes |
|---|---|---|
| Upscaler (MetalFX) | temporal, spatial, bilinear | What stands in for the title's FidelityFX upscaler; temporal is the sharpest |
| Frame generation | off, on | MetalFX frame interpolation, macOS 26 or newer. Doubles the frames shown; fast pans show streaks at the edges |
| FG motion clean-up | off, on | Mended motion vectors for frame generation: less flicker behind fast-moving things |
| Window scaling | nearest, linear, metalfx | How the picture is scaled to the window |
| Frame-rate counter | off, on | The counter at the top: fps, frame time, CPU, memory, Metal pipeline progress, `FG` when frame generation runs |

What frame generation costs: on a 24 GB M5 Pro standing in the city (1920x1080 output, a 3008x1632 window,
one 100 s run each), frame generation took about 2.4 ms of GPU time for each real frame (32.7 ms with it off,
35.0 to 35.1 ms with it on), and with the GPU already busy the whole time the real frame rate went from 29.8 to
27.9 to 28.0 while the window showed twice that. The motion clean-up and the guard were not measurable in it:
35.0 ms with both off, 35.1 ms with both on. The time is MetalFX's interpolation and the second picture drawn
to the window. When frame generation is on and makes no frame, the log says why once, in a line starting
`hayt_metal: frame generation makes no frame:`.

### Controls page

| Option | Values | Notes |
|---|---|---|
| Mouse look speed | 0.5x to 3x | Camera speed for the mouse and trackpad |

### DualSense page

See [USB and Bluetooth support](dualsense.md) before enabling wired playback or the speaker trial.

This page appears with a connected native DualSense and feedback enabled. Xbox and other Wine controllers
keep their existing controls. Press **F10** or click the touchpad and Options together. Use **L1/R1** to
change pages, **Cross** to edit, the D-pad to choose, and **Cross** again to apply. **Circle** cancels
an edit. Disconnecting the pad hides the page and cancels any unfinished change.
After closing the panel with a native DualSense, release any held button, stick or trigger
before using that control again. Other controls work immediately. Wine input retains the
usual wait for all keys and pads to return to rest. Sticks and triggers within 25% of
neutral count as released.
The menu drops queued button taps, trigger peaks and steering left over from before it opened.
The first gameplay poll also discards the menu's buffered neutral input.

| Option | Choices | What changes |
|---|---|---|
| Grip vibration | off, 1 through 10 | Overall grip strength. 10 keeps the original level. |
| Soft vibration boost | off, light, medium, high | Raises quiet effects while keeping silence and full impacts unchanged. |
| Short grip pulses | off, on | Keeps brief vibrations that finish between polls. |
| Grip routing | combined, split | Split sends low tones to the left and high tones to the right when the pad supports both. |
| Trigger vibration | off, 1 through 10 | Vibration on L2 and R2 independently of the grips. |
| Vehicle resistance | off, 10% through 40% in steps of 5% | Strength of active vehicle stops at about 70% travel. The [vehicle observers](macos.md#optional-vehicle-resistance-on-r2) must be enabled at launch. |
| Adaptive resistance | off, 1 through 10 | Strength of game resistance effects outside vehicles. Defaults to 5 with the effects observer enabled. |
| Light bar | system, game, custom, off, blue, red, amber, white | Game follows the title. System restores the previous color. Custom uses the launch RGB value. |
| USB haptics | off, trace, USB | Trace measures the stereo haptics mix without playback. USB sends it to a compatible wired controller. Requires the audio observer. |
| USB strength | off, 1 through 10 | Linear gain for USB haptics. Defaults to 10. Off closes the shared USB output. |
| Controller speaker | off, on | Copy supported controller sounds to the wired speaker. Off mutes both the title and scanner copies. |
| Police scanner | off, Dispatch, Environmental radio, Automatic | Dispatch follows the game's scanner audio by default. Off mutes only the scanner. Environmental radio plays nearby chatter instead. Automatic adds nearby chatter when dispatch is quiet. |
| Test speaker | Cross or Enter | Play two notes on a ready wired speaker at the selected volume. Works with Police scanner off. Requires Controller speaker on and USB playback. |
| Speaker volume | off, 1 through 10 | Software gain for the speaker copy and test notes. Start at 3. Quiet radio gets a gentle boost. Peaks are limited to 50% of full scale. |
| Touchpad | click, map, swipes, both | One-finger map drag, two-finger map zoom and optional gameplay D-pad swipes. Physical click always sends View. |

Each choice is saved under `[dualsense]`. Select `default` to restore the value shown in parentheses.
The optional [controller observers](macos.md#experimental-controller-observers) are set up at launch.
With them installed, changes apply in play, including switching USB haptics between trace and playback.
The two routing and pulse defaults come from `HAYT_DUALSENSE_SPLIT` and `HAYT_DUALSENSE_PULSES`.
Grip and trigger vibration default to 10, boost to off and vehicle resistance to 20%.
Turning resistance off lets trigger vibration through even during an active vehicle effect.

Highlight **USB haptics** or **USB strength** to see the current output status below the list.
A muted or unreadable controller output falls back to ordinary grip vibration.
The output level is checked again during playback. An open output can still be silent.
“Sending” means that Core Audio received nonzero samples for the actuator channels.
It cannot tell you whether the motors moved.

With automatic prompts, scripted startup keys do not switch the active device.
The PC layout uses its actual button bindings. With mouse input disabled the camera
directions show I/J/K/L and the stick click shows Z. Unbound triggers keep their pad icons.

---

## 3. Ray-traced lighting (`RAYS`)

On the native Metal backend the title's own lighting can be ray traced: lamps light their own pools, shade is shade, and headlamps throw light where they point. `RAYS` in front of the launcher picks how:

| Setting | Lighting | Needs |
|---|---|---|
| nothing | The stand-ins: the translated shaders with an even fill light in place of the rays, flatter at night | nothing |
| **`RAYS=compute`** | The title's own ray programs, unchanged: its structure builder runs on the Mac and its ray passes walk the structures as translated compute (`tools/macos/rays-compute.sh`). No Metal ray queries | Takes the eight compute helpers of a folder given with `HAYT_SHADERS_DIR`, where it has them. Set `HAYT_COMPUTE_PACK=0` to leave them out |
| **`RAYS=1`** | Metal hardware ray tracing: the title's own ray programs, translated as Metal ray queries (`HAYT_RAY_QUERIES=1`). No shader files are needed | Native Metal backend. Also selected automatically with `HAYT_SHADERS_DIR` or `HAYT_SHADER_REPLACE_DIR` |
| **`HAYT_SHADERS_DIR=<folder>`** | A folder of [replacement shaders](../shaders/replace/README.md) of your own (`<hash>.<stage>.hlsl`, with `.views` beside a tracing one; an `rt/` folder inside is read too). The build compiles it and `RAYS=1` takes every tracing replacement in it; a program with one runs it in place of its translation | Build again after changing it (`tools/macos/hayt.sh --version`). `RAYS=hybrid` needs one. `RAYS_PLUS=1` takes every replacement in it |
| **`HAYT_RAY_QUERIES`** | `1` (set by `RAYS=1`): a ray program whose every walk of a ray-tracing structure the translator explains is a Metal ray query. A list of 16-digit program hashes: those programs only. `0`: off, tracing is left to replacements | A program `HAYT_SHADER_REPLACE` names keeps its replacement. The log says `ray queries:` once per program, with the reason where one is not translated |
| **`RAYS=0`** | The stand-ins even with local tracing replacements installed | |
| `RAYS_PLUS=1` | With hardware ray tracing: takes all replacements in the folder `HAYT_SHADERS_DIR` names and its `rt/` | as above |

```bash
RAYS=compute tools/macos/repro-native.sh "/path/to/<title executable>.exe"
RAYS=compute HAYT_GAME_EXE="/path/to/<title executable>.exe" tools/macos/play-logged.sh compute1
```

**`RAYS=compute`** sets `HAYT_BVH_BUILDER=1` (the builder's own programs run), `HAYT_STRUCTURE_VIEWS=1` (a structure's view gives the ray programs its address; without it every ray misses), `HAYT_BVH_BRANCH=3` (branch by node kind and box layout with compact parallel ray tests), `HAYT_RAY_SKIP=0`, and `HAYT_AMBIENT` and `HAYT_ALPHA_LIGHT` empty (the stand-ins off). The launcher warns if `HAYT_METAL_RT` is also set. The title keeps its own quality settings and output size, and the F10 menu is there as in the other modes. The first starts translate every shader again (its switches are part of the translation): about 4,900 programs over two starts of 2.5 minutes here. Measured on a 24 GB M5 Pro (night, standing, 1280x720 rendered for 1920x1080, frame generation off, three runs each): 18.5 fps (lowest 5 s window 16.2) with the GPU at 53 ms a frame, where the stand-ins give 22.7 fps (lowest 21.0) at 42 ms. The README's "Which to choose" says which mode suits what.

Mode 3 reuses direction signs across four child boxes and simplifies parallel ray tests. Use `HAYT_BVH_BRANCH=2` for the previous implementation. Experimental `HAYT_BVH_BRANCH=4` builds on mode 3. When a 32-bit box node straddles two 64 KiB pages, it fetches the remaining 48 bytes only through the second page's view. Each mode warms a separate shader cache.

To compare the compute pack, build with `tools/macos/hayt.sh --version` and run the same save with `RAYS=compute` and `HAYT_COMPUTE_PACK=0` or `1`. Keep the BVH mode fixed. The pack changes auxiliary passes, leaving ray traversal in compute. The log reports `shader replaced hash=` for each active replacement. A custom `HAYT_SHADER_REPLACE` list overrides the pack.

On native Metal, `HAYT_METAL_F16_RNE=1` opts into [native half conversion](metal/FP16.md) when the shader requests nearest-even rounding. The switch defaults off. It uses a separate shader cache, so let translation finish before comparing frame rates.

On native Metal, `HAYT_METALFX_TEMPORAL_CLAMP=1` (off unless set, #364) clamps negative and non-finite colour to zero before temporal upscaling: MetalFX temporal, and FSR 4 on either command queue. It targets green and magenta speckles on edges and lights in dark scenes, mostly near water (#356). One compute pass a frame at render size, on half-float colour only. Reported to help on Apple family 10 (M5 Air, M5 Pro, M5 Max) with MetalFX temporal; with FSR 4 it runs without errors on an M5 Pro but the effect on the speckles is not confirmed yet. Other families are not measured.

On native Metal, `HAYT_METAL_LIGHTING_OPT=1` (default) enables compiler cleanup for two classified lighting gather shaders. Each gets a separate cache entry on first use. Set `HAYT_METAL_LIGHTING_OPT=0` to restore the original translations. Ray counts, shadow resolution and MetalFX settings stay the same.

Set `HAYT_METAL_REFLECTION_OPT=1` to test the same compiler cleanup on 16 reflection material shaders. Each selected shader compiles once into a separate cache entry. This switch is independent of `HAYT_METAL_LIGHTING_OPT`. Set `HAYT_METAL_REFLECTION_OPT=0` (default) to use the original translations.

On native Metal, a pipeline the title made for one colour format that draws into an attachment of another (the phone camera's copy shader is made for R10G10B10A2 and draws into an R11G11B10 target) is made again for the attachment's format, once for each set of formats; without it the camera picture is covered in saturated per-pixel colour noise. `HAYT_METAL_RT_VARIANTS=0` keeps the title's pipeline, for comparing or troubleshooting.

Hardware rays use `HAYT_METAL_RT_OVERLAP=1` by default. Metal can run consecutive geometry preparation jobs together when they use the same pipeline and write disjoint ranges in the same private buffer. Set `HAYT_METAL_RT_OVERLAP=0` to restore a barrier between jobs when comparing performance or troubleshooting rendering issues.

With overlap enabled, Metal 4 batches compatible packed format-53 (`<= 2,048` triangles) and plain 16/32-bit (`<= 1,024` triangles) index decodes by default (`HAYT_METAL_RT_INDEX_BATCH=1` when unset), including 64-bit source offsets inside canonical buffers. Set `HAYT_METAL_RT_INDEX_BATCH=0` to dispatch each decode separately. Single jobs, larger geometries and incompatible buffers always use the scalar decoder. Bridge CPU/GPU timing, RT splits, error encoders and capture also disable batching. Run `sh tools/tests/rt-index-batch.sh --metal` to verify all three index modes (add `--bench` for offscreen GPU timing).

### Async Metal 4 RT lane

On the Metal 4 command path, `HAYT_MTL4_RT_LANE` lets acceleration-structure builds run beside subsequent non-tracing work instead of stalling every encoder behind them (on by default on M5 with macOS 26 or newer, off elsewhere):

- `0` or unset: disabled; structures build in stream order.
- `1`: narrow lane; builds, updates, and layer-only copies marked with `K_RT_LANE` run beside subsequent encoders, joining before any shader that reads a structure (`ResourceDescriptorHeap` or table-bound ray queries), `K_RT_VIEW`, `K_DRAIN`, `K_RT_JOIN`, or unmarked structure work.
- `2`: wide lane; also moves decode/position passes and companion dispatches into the lane, tracks 64 KiB read pages per frame so overlapping title writes join first, rotates main-order fences across `rl_ring` (`256` fences per ring), and inserts empty compute spacers past occupied queue slots.

Run `sh tools/tests/rt-lane.sh` to verify mode parsing, opcode parity, and fence rotation on Metal.

To profile the ray passes, set `HAYT_METAL_GPU_TIMES=2 HAYT_METAL_GPU_TIMES_ROWS=600 HAYT_PROGRAM_NAMES=1` for both logged launches. Use a warm cache and the same view. Pick a program that runs once per rendered frame from the output of `tools/macos/score-compute.py --details` and pass its exact name as the marker.

```bash
tools/macos/score-compute.py --details --frame-marker "<program name>" bench-logs/branch2.log bench-logs/branch3.log
```

The first column estimates GPU milliseconds per rendered frame, counting all dispatches of each program. The marker must appear in every report in a single row with no mixed encoders. Check the dispatch counts against the frame summaries. A report boundary can fall partway through a frame.

**Default resolution** is the title's own unless `HAYT_OUTPUT` sets it (below): 1920x1080 output in the Series S profile, 1120×624 internal rendering at Balanced (58%) on the supported build, scaled up by MetalFX temporal on native Metal. A smaller size set in the title's own saved settings leaves the output at 1920x1080.

### Compute ray measurements on the M5 Pro

The following runs used a 24 GB M5 Pro, the same nighttime save, 1280×720 rendering, 1920×1080 output and frame generation off. Eight compute helper replacements, since removed from the repository, were active throughout. `tools/macos/score-window.py 76 105` selected about 25 seconds of gameplay per log. The camera angle matched, traffic varied and all four runs reported zero GPU errors.

| Run | Rendered FPS | GPU ms/frame |
|---|---:|---:|
| Mode 3, earlier run | 19.15 | 51.38 |
| Mode 4 | 19.05 | 51.62 |
| Mode 3, repeat | 18.69 | 52.68 |
| Mode 3 with an additional volumetric lighting shader | 19.29 | 50.96 |

Mode 4 fell within the observed range for mode 3. The default stays at 3. The last run used a local build of a 16-stride volumetric lighting shader (`6697dff15287e544.compute.hlsl`). Its pass took 0.183 ms per frame versus 0.209 ms in the mode 3 repeat, measured over the last five GPU reports. Other passes varied by more than this difference. The extra shader remains outside the pack pending broader visual and performance tests.

### Balanced rendering

```bash
RAYS=1 HAYT_UPSCALER_MODE=balanced tools/macos/repro-native.sh "/path/to/<title executable>.exe"
```

At 1920×1080 output this asks the game for 1120×624 internal rendering instead of 1280×720, about 24% fewer pixels. The window, UI output resolution and lighting selection stay the same. Fine details may look softer. Balanced (58%) is the default for all lighting modes. Choose **Graphics → Render quality → Quality** or set `HAYT_UPSCALER_MODE=quality` for the game’s original render dimensions.

This startup option uses the FidelityFX render-size function on the supported executable. It checks the executable hash and function entry before installing the hook. Other builds keep their own dimensions. The balanced size is 58% per side rounded to 16 pixels, capped at the game's own size. Check `MetalFX upscaling first dispatch` in the log to verify input and output dimensions.

For experiments, `HAYT_UPSCALER_MODE` also accepts whole percentages from `50%` through `66%`. Below Balanced the game runs faster where the GPU is the limit and looks softer: `52%` requests 992×560 and `50%` 960×544 at 1080p output (FSR 4 Lite's GPU check passes at 960×544). For a little more detail, `RAYS=1 HAYT_UPSCALER_MODE=60%` requests 1152×656 at 1080p output. Include the percent sign. `balanced` is equivalent to `58%`. `quality` keeps the original size, which is slightly higher than `66%`.

### Screen-probe reflections on Metal

If reflective surfaces show colored speckles or bright flashes, try
`HAYT_METAL_INIT_PROBE_RAYS=1` (off by default). When the BVH builder
is inactive and `HAYT_RAY_SKIP` omits ray activation, this initializes
the reused direction buffer before the screen probes evaluate ray requests.
Both reflection outputs remain enabled. Look for `Metal initialized probe
ray directions` in the log. Omit the switch for a control run.

### M4 Max Series X ray-tracing preset (`HAYT_SET=m4max-seriesx`)

**Applies to:** Apple family 9 (measured on M4 Max, 36 GB, macOS 27.2.1 only). Other Apple Silicon families are unchanged unless opted in; `HAYT_METAL_BOUNDS=0` is gated on Apple GPU families 9 and 10 (`1009`/`1010`) while keeping Apple 9's LOD-bias and sample-NaN-to-zero compatibility flags (`0x6be`), leaving bounds checks and default IR flags on for families 7 and 8 (M1/M2).

```sh
tools/macos/play-seriesx-rt.sh "/path/to/<title executable>.exe"
```

Or equivalently `RAYS=1 HAYT_SET=m4max-seriesx tools/macos/repro-native.sh "/path/to/<title executable>.exe"` (also selectable in **Hayt.app** under **Performance & memory preset → M4 Max Series X RT**). It pairs the Series X profile with hardware ray tracing (`RAYS=1`), MetalFX temporal upscaling (`HAYT_UPSCALER=metalfx`, `HAYT_UPSCALER_MODE=balanced`), `HAYT_OUTPUT=2560x1440` + `HAYT_VIRTUAL_4K_UI=1`, the Metal 4 live command queue + blit coalescing + hoisted indirect draw clamping + read-only depth/stencil `DontCare` + inline `MTL4FX` + Metal 4 pipeline compiler (`HAYT_METAL4_CMD=1`, `HAYT_MTL4_BLIT_COALESCE=2`, `HAYT_MTL4_FX=1`, `HAYT_METAL_MTL4_COMPILER=1`, `HAYT_METAL_FWD_PROGRESS=2`, `HAYT_METAL_CONTENTION_RELIEF=1`), native binary16 + fast math/minmax/legacy-mul/DXIL fast-math + wave64 group skips + DXIL cleanup (`HAYT_NATIVE_F16=1`, `HAYT_F16_HOST=1`, `HAYT_METAL_F16_RNE=0`, `HAYT_FAST_LEGACY_MUL=1`, `HAYT_DXIL_FAST_MATH=1`), targeted compute barriers + stage/access-scoped enhanced barrier filtering + direct uncounted indirect compute (`HAYT_METAL_SERIAL_COMPUTE=0`, `HAYT_METAL_BARRIER_AFTER_PIPES=d511f57ab09c0a90`, `HAYT_METAL_BARRIER_FILTER=1`, `HAYT_METAL_SCOPED_BARRIERS=1`, `HAYT_METAL_DIRECT_INDIRECT_COMPUTE=1`), and 1 GiB DirectStorage decode caching. The first launch warms a separate shader and Metal 4 pipeline cache (`HAYT_PREWARM_JOBS=10`, translated DXIL cache 695 MB vs 1,700 MB baseline).

Measured on an M4 Max (36 GB, macOS 27.2.1, warm cache, 0 GPU errors, 0 hitches):

| Mode | Render → Output | Real FPS (FG off) | Displayed FPS (MetalFX 4 FG on) | GPU ms |
|---|---|---:|---:|---:|
| Baseline Series X 4K (`RAYS=1`, Metal 3) | 2226×1252 → 3840×2160 | 13.8–14.5 | — | 67–77 ms |
| `m4max-seriesx` at 4K (`HAYT_OUTPUT=3840x2160 HAYT_VIRTUAL_4K_UI=0`) | 2226×1252 → 3840×2160 | 21.4–23.3 (19–21 driving) | — (FG off measured) | 45–53 ms |
| `m4max-seriesx` default (1440p + Virtual 4K UI) | 1484×834 → 2560×1440 | 25.8–30.0 | 48.0–57.4 | 29–39 ms |
| `m4max-seriesx` at 1080p unlocked (`HAYT_OUTPUT=1920x1080 HAYT_FRAME_RATE=60`) | 1120×624 → 1920×1080 | 31.3–39.2 | 60+ | 25–32 ms |

If distant trees or buildings blink for a frame on Apple family 9 (M3/M4), put `HAYT_WAIT_FOR_CULL=1` in front of the command.

### Experimental M1 and M2 profile

Rebuild the Metal bridge, then start with

```sh
HAYT_APPLE78=1 tools/macos/repro-native.sh "/path/to/<title executable>.exe"
```

On Apple GPU families 7 and 8 this sets 1280×720 output and disables Retina
drawing. Explicit `HAYT_OUTPUT` and `HAYT_METAL_RETINA` values win.
Render quality, frame generation and memory settings keep their usual
defaults. A new output size may need several starts to warm the shader cache.
The profile is off by default. Other families and unavailable probes leave
the launcher defaults unchanged. Omit `HAYT_APPLE78` to turn it off.

For single uncounted dispatches, `HAYT_METAL_DIRECT_INDIRECT_COMPUTE=3` fences after explicit barriers only. Use mode 2 if the producer can write arguments without a barrier.

On M2 the profile sets `HAYT_METAL_DIRECT_INDIRECT_COMPUTE=4`.
It keeps the mode 2 fence after a barrier. On a pipeline change it skips
the fence only when consecutive single-record indirect dispatches read
the same argument buffer. This assumes the title marks any intervening
write to that buffer with a barrier. Return to `2` if objects disappear,
lighting flickers or the GPU reports an error.

With `HAYT_METAL_CPU_TIMES=1`, the five-second indirect dispatch report
includes the number of encoder splits caused solely by a pipeline switch.
A split after an explicit barrier counts toward the total only, even if
the pipeline also changed.

### Single-record indirect arguments

Set `HAYT_METAL_SINGLE_CLAMP=1` to let one lane clamp a single indirect record without
the shared cost array and two threadgroup barriers. The default is off. Counted jobs
with a zero count still write an empty record. Jobs with multiple records keep the
original path. Only commands that go through the clamp kernel benefit.

### Output size (`HAYT_OUTPUT`)

The bridge keeps the temporal scaler the upscale last had made (sizes, formats and flags) beside
the shader cache, in `temporal-scaler.key`, and the next start makes the same one in the background
at its first present, while the menus show. The first upscale in the world then takes it (the log says
`reusing prewarmed MetalFX temporal scaler`) and does not wait for its making with the submit lock held.
A first use that comes while it is still being made waits for the rest of it. A key that no longer fits
(another output or render size) is not used: the upscale makes its own, as before, and that one is kept
for the next start. A first start, and a start with `HAYT_METAL_CACHE=0`, have no key.

`HAYT_METALFX_PREWARM=1120x624,1920x1080` (render size, output size) makes that scaler instead of the
remembered one, for the usual fixed-size RGBA16Float, Depth32Float_Stencil8 and RG16Float inputs with no
extra flags. `HAYT_METALFX_PREWARM=0` makes none in the background. Compare the first temporal frame and
earlier menu frames with `HAYT_METAL_HITCH_MS=1` on repeated warm-cache starts.

`HAYT_OUTPUT=<width>x<height>` makes the title's output that size, one of its display modes; on the Series S profile at most 1920x1080 (its back buffers hold no more). At 1280×720 output, Balanced renders at 736×416 on the supported build. It is the way to run `RAYS=compute` faster:

```bash
RAYS=compute HAYT_OUTPUT=1280x720 tools/macos/repro-native.sh "/path/to/<title executable>.exe"
```

| `RAYS=compute HAYT_UPSCALER_MODE=quality`, 24 GB M5 Pro, night, standing, frame generation off | fps (lowest 5 s window) | GPU ms |
|---|---|---|
| 1280x720 output, 853x480 rendered (two warm runs) | 24.6 (24.4), 24.4 (24.1) | 40 |
| 1920x1080 output, 1280x720 rendered (the title's own; three runs) | 18.5 on average (16.2) | 53 |

On an output wider than 16:9 (past 1.8), with no switch and on every chip, four more things are patched at load (`crates/hayt-ultrawide/src/wide.rs`): cutscenes get no black bars at their sides; the contents of the HUD and the menus stand in the 16:9 middle while backgrounds, fades and the map stay as wide as the screen; pictures and pages made to cover the screen keep their 16:9 size; and title cards keep their 16:9 width. Full-screen 16:9 films (the startup videos among them) are shown at their own shape in the middle, black at the sides (`crates/hayt-gpu/src/video_aspect.rs`; only where the supported build's film programs draw). The end credits' pictures, the art behind menus and alerts, the band behind the pause menu's tabs, the pages that ask before something is done, scopes, camera frames and the mini-games are still stretched or placed as before. Each part is left out if the title's code at its places differs (`uw: title code differs: ...`). At 16:9, 16:10 and narrower none of it is patched. Not run in the title yet.

A size that is not 16:9 (640..=7680 by 360..=4320, `crates/hayt-ultrawide`) suits Mac screens. Full screen on a MacBook with a camera notch keeps to the area below it, which is 16:10 on every notched model, and the M1 MacBook Air and the 13-inch MacBook Pro have 16:10 panels, so a 16:10 output such as `HAYT_OUTPUT=1920x1200` fills each of them with the picture fit on (`HAYT_METAL_ASPECT_16_9`, below), where 1920x1080 leaves bars above and below. The full-screen drawable is the size in points with `HAYT_METAL_RETINA=0`, in pixels with `1`:

| Mac (M1 to M5) | Panel | Default "looks like" | Full screen below the camera, points (pixels) | Output that fills it |
|---|---|---|---|---|
| MacBook Air 13" (M1), MacBook Pro 13" (M1, M2) | 2560x1600 | 1440x900 | 1440x900 (2880x1800), no notch | 1920x1200, 1440x900 |
| MacBook Air 13" (M2 to M5) | 2560x1664 | 1470x956 | 1470x918 (2940x1836) | 1920x1200, 1470x918 |
| MacBook Air 15" (M2 to M5) | 2880x1864 | 1710x1107 | about 1710x1069 | 1920x1200, 1710x1068 |
| MacBook Pro 14" (M1 Pro and later) | 3024x1964 | 1512x982 | 1512x945 (3024x1890) | 1920x1200, 1512x945 |
| MacBook Pro 16" (M1 Pro and later) | 3456x2234 | 1728x1117 | 1728x1080 (3456x2160) | 1920x1200, 1728x1080 |
| iMac 24" (M1, M3, M4) | 4480x2520 | 2240x1260 | 2240x1260, no notch | the title's own 1920x1080 |

Another "looks like" size moves the drawable with it (1710x1112 on the 13-inch Air gives 1710x1074 below the camera); a 16:10 output then leaves at most a few pixels of bar. Measured on a 16 GB M5 MacBook Air 13" at 1710x1112: `HAYT_OUTPUT=1470x918`, full screen, `HAYT_METAL_RETINA=0`, drew 1710x1074 with 3-pixel bars above and below (`tools/tests/picture-viewport.sh` holds every row). An external display is fitted the same way, in the output's shape.

The first starts at a new size translate shaders again (about 4,200 programs over two starts at 1280x720 here). `HAYT_NO_HANG_WATCHDOG=1` is on by default so the title's own 30-second hang check does not end the title during long shader translation or slow-storage stalls (`HAYT_NO_HANG_WATCHDOG=0` re-enables it).

It changes the title's code at load (`crates/hayt-loader/src/resolution.rs`), at places built in for the supported build, or named by a **title profile**'s `[resolution]` in their place (`docs/asset-policy.md`). Every place is compared before anything is written: on another build the run says `resolution not applied` and the title keeps its own size. The section, every offset an RVA in the executable and every `bytes` what is there in your copy:

```toml
[resolution]
# The block that hands the saved output size to the screen size: 61 bytes of
# mov ecx,[rip+d] / mov eax,[rsi+w] / cmp / jne / mov edx,[rsi+h] / call setter / jmp /
# mov edi,[rsi+h] / mov ebp,[rip+d] / mov ecx,eax / mov edx,edi / call setter /
# cmp ebp,edi / je / mov cl,1 / call (the height changed).
output = { rva = 0x..., bytes = [...] }
pool_check = { rva = 0x..., bytes = [0x48, 0x3d, ..., 0x76, 0x01, 0xcc] }  # cmp rax, imm32 ; jbe +1 ; int3
divide = { rva = 0x..., bytes = [0xf7, 0xb7, ...] }                        # div dword [rdi + disp32]
padding = { rva = 0x..., bytes = [0xcc, ...] }                             # 15 or more int3 of padding
modes = [[1280, 720], [1664, 936], [1920, 1080]]                           # the title's display modes
```

The run checks that each place holds those instructions and compares every byte before it writes any; one that differs leaves the title as it is (`resolution not applied`, with the reason). The start-up lines say which profile was read (`title profile`) and what came of it (`resolution on: the title's output is 1280x720`).

### Upscaler routing and render scale (`HAYT_UPSCALER`, `HAYT_RENDER_SCALE`, `HAYT_RENDER_SIZE`)

All three switches are off by default and apply pure in-place x86-64 guest patches at load time (`crates/hayt-loader/src/upscaler.rs`), so they work identically under both Rosetta and native ARM64/ARM64EC Wine:

- **`HAYT_UPSCALER=fsr|metalfx|ffx|fidelityfx|own|title`** *(numeric aliases `7|6`; default off)*: Forces both copies of the title's upscaler picker to return type `6` (`own`/`title`, the title's own upscaler) or type `7` (`fsr`/`metalfx`/`ffx`/`fidelityfx`). The Series X profile takes `HAYT_UPSCALER=metalfx` by default from `play-main-mac.sh` and Hayt.app (played on Apple family 10 at 2560×1440; `HAYT_UPSCALER=own` gives the title's own upscaler back, and with it no FSR 4 or frame generation). There `metalfx` (or `fsr` / `7`) routes upscaling through Hayt's FidelityFX / MetalFX path (`HAYT_FIDELITYFX_METALFX`); if neither `HAYT_RENDER_SCALE` nor `HAYT_RENDER_SIZE` is set, a render scale is automatically derived from `HAYT_UPSCALER_MODE` (`quality` = `0.67`, `balanced` = `0.58`, `performance` = `0.50`, or `50%..99%`, defaulting to `0.67`) so the title does not assert at `1.0x` on init. With a 16:10 or ultrawide `HAYT_OUTPUT` (such as `1728x1080`) the title takes its own upscaler, and MetalFX frame generation, which starts from the FidelityFX path, stays off; `metalfx` brings both back (Series S profile, `1728x1080`, Apple family 10). Not measured on other Apple families.
- **`HAYT_RENDER_SCALE=<0.2..2.0>`** *(default off)*: Sets an explicit render-scale multiplier for both the title's own upscaler and the FidelityFX path (scales above `1.0` lift the 1.0 upper clamp on the title's own path; render dimensions are capped at 3840×2160). When active, it takes precedence over `HAYT_UPSCALER_MODE`. Not measured on any Apple family yet.
- **`HAYT_RENDER_SIZE=<w>x<h>`** *(default off)*: Computes the exact scale for `<w>x<h>` relative to `HAYT_OUTPUT` (requires `HAYT_OUTPUT` and wins if both `HAYT_RENDER_SIZE` and `HAYT_RENDER_SCALE` are set). Not measured on any Apple family yet.

When `HAYT_UPSCALER` or a custom render scale is applied without `HAYT_OUTPUT`, the upscaler's divide-by-zero guard from `[resolution]` is installed automatically so lower render scales (such as `0.5` at 4K) cannot trap. Site offsets can be overridden via an optional `[upscaler]` section in a title profile (`picker`, `picker_copy`, `own_scale`, `own_scale_max`, `own_scale_clamp`, `ffx_scale`).

### Virtual-4K UI scaling (`HAYT_VIRTUAL_4K_UI`)

- **`HAYT_VIRTUAL_4K_UI=1`** *(default: on with the Series X profile, off with Series S; `0` turns it off)*: When `HAYT_OUTPUT` sets a non-4K display mode (such as `2560x1440` or `1920x1080`), applies an atomic 14-site in-place x86-64 guest patch (`crates/hayt-loader/src/virtual_ui.rs`) that keeps Scaleform UI layout in virtual 3840×2160, rescales `Movie::SetViewport` into the physical output size (`Viewport::Scale = 3840.0 / width`), and converts pause-map cursor, hit-testing, world-unproject, and GPU picking coordinates between virtual 4K and physical output pixels. Works identically under both Rosetta and native ARM64/ARM64EC Wine. Site offsets can be overridden via an optional `[virtual_ui]` section in a title profile. Checked on Apple family 10 (M5 Pro) with Series X at 2560×1440; not checked on other families.

**After adding replacement shaders, build Hayt again.** Shader sources (`<hash>.<stage>.hlsl`) in the folder `HAYT_SHADERS_DIR` names are compiled only when Hayt is built, into `target/shader-replace`. Run `./setup.sh` again (finished steps are skipped) or `tools/macos/hayt.sh --version`, then start the game. A folder of compiled replacements (`.dxil` with their `.views` files) named by `HAYT_SHADER_REPLACE_DIR` needs no build; give it as a `Z:\...` path, and name the programs to replace with `HAYT_SHADER_REPLACE=<hash>,<hash>,...` (the launcher lists them by itself only from `shaders/replace`).

---

## 4. Mouse and keyboard

| Variable | Default | Effect |
|---|---|---|
| `HAYT_KEYMAP` | `pc` | `legacy` brings back the older keyboard table |
| `HAYT_MOUSE_PAD` | on | `0` turns mouse look off |
| `HAYT_MOUSE_SENS` | `1` | Mouse look speed |
| `HAYT_MOUSE_DEADZONE` | | Any value (`0` to `0.45`) replaces the title's measured stick curves with a plain velocity stick that starts past this dead zone, where the mouse drives a stick instead of the camera itself (`HAYT_MOUSE_CAMERA=stick`, the Xbox layout, an unrecognised executable, the map) |
| `HAYT_STEER_RAMP` | on | A / D steering ramps to full lock in about 110 ms; `0` is instant |
| `HAYT_STICK_DEADZONE` | `0.15` | A pad's stick dead zone |
| `HAYT_PAD_RUMBLE` | `0` | `1` turns XInput rumble on |
| `HAYT_PROMPTS` | `auto` with native DualSense input on Metal unless using Xbox layout | `playstation` for fixed symbols or `auto` for live keyboard, PlayStation and Xbox prompts on the supported build. Legacy `switch` selects Nintendo and `0` follows the keyboard fallback. Use `xbox` for original icons |
| `HAYT_PROMPTS_ON_CONNECT` | on | With `auto` prompts, a pad that connects takes the prompts at once and keys take them back once every pad has gone for 30 polls; `0` waits for a button, stick or key |
| `HAYT_PAD_ICONS` | | `playstation` draws PlayStation icons for a pad on Wine's XInput (a DualShock 4 there reads as an Xbox pad) |
| `HAYT_NATIVE_PAD_ICONS` | | `xbox` keeps Xbox icons for a pad on the native route that is not a DualSense (an Xbox-layout pad that reports itself as a DualShock 4) |
| `HAYT_DUALSENSE` | `0` | `1` reads one DualSense via Apple GameController while present (native Metal only) |
| `HAYT_DUALSENSE_FEEDBACK` | `1` | With native DualSense, `0` disables grip vibration and all trigger effects |
| `HAYT_DUALSENSE_SPLIT` | `0` | Send low-frequency rumble to the left grip and high-frequency rumble to the right when both are available |
| `HAYT_DUALSENSE_PULSES` | `0` | Preserve short grip vibrations between polls and during player startup. See [DualSense diagnostics](macos.md#dualsense-diagnostics) |
| `HAYT_DUALSENSE_NOTCH` | `0` | `1` enables [experimental vehicle resistance on R2](macos.md#optional-vehicle-resistance-on-r2) with native DualSense feedback on the supported Series build |
| `HAYT_DUALSENSE_SPEED_LIMITER` | `0` | With the notch enabled, `1` permits the [adaptive speed limiter](macos.md#optional-adaptive-speed-limiter) and its F10 switch. Changes driving controls. |
| `HAYT_DUALSENSE_BRAKE` | `0` | With `HAYT_DUALSENSE_NOTCH=1`, `1` enables the same stop on L2 for the [known heavy-brake effect](macos.md#optional-brake-resistance-on-l2) |
| `HAYT_DUALSENSE_EFFECTS` | `0` | With the notch observer, enable game light and both triggers. With brake support, also recognize the second brake pattern. |
| `HAYT_DUALSENSE_EARLY_BRAKE` | `0` | With notch, brake and effects enabled, [prepare L2 during the transition from throttle to braking](macos.md#optional-brake-resistance-on-l2). Experimental. |
| `HAYT_DUALSENSE_BRAKE_RETRY` | `1` with early braking | Allows repeated short L2 pulls, a longer coast after sustained throttle and a second pair of brake curves. Set `0` for the original timing. Has no effect without early braking. [Check reverse transitions](macos.md#optional-brake-resistance-on-l2). |
| `HAYT_DUALSENSE_USB_VOLUME` | `0` | `1` allows [temporary volume adjustment](macos.md#temporary-usb-volume) on a single compatible wired controller. |
| `HAYT_DUALSENSE_USB_DETAIL` | `2` | `0` leaves samples unchanged. `1` (Standard) lifts quiet USB effects by up to 2.5×. `2` (Strong) raises this to 6× and rejoins Standard at 25% peak. Both grips share a peak follower with immediate attack and 40 ms decay. USB strength applies afterward. Ordinary rumble and triggers are independent. |
| `HAYT_DUALSENSE_AUDIO` | `0` | Install the PadHaptics observer and default to USB playback. Muted or unavailable output falls back to ordinary vibration. |
| `HAYT_DUALSENSE_MAP` | `0` | Enable the map camera callback and default to map gestures. |
| `HAYT_DUALSENSE_TRACE` | `0` | Log per-second request counts and peak motor levels during feedback. See [DualSense diagnostics](macos.md#dualsense-diagnostics) |
| `HAYT_DUALSENSE_LIGHT` | unset | With native DualSense, an optional six-digit RGB color, e.g. `2864ff` |
| `HAYT_DUALSENSE_SWIPES` | `0` | With native DualSense, `1` sends D-pad presses for directional swipes |
| `HAYT_DUALSENSE_GRIP` | `10` | Grip strength from 0 to 10 |
| `HAYT_DUALSENSE_TRIGGER` | `10` | Trigger vibration from 0 to 10 |
| `HAYT_DUALSENSE_BOOST` | `0` | Soft grip boost, 0 off, 1 light, 2 medium, 3 high |
| `HAYT_DUALSENSE_RESISTANCE` | `20` | Vehicle stop strength, 0 off or 10 through 40 in steps of 5 percent |
| `HAYT_DUALSENSE_ADAPTIVE` | `5` with effects, otherwise `0` | Outside-vehicle resistance from 0 to 10 |
| `HAYT_DUALSENSE_LIGHT_MODE` | see below | 0 system, 1 game, 2 custom RGB, 3 off, 4 blue, 5 red, 6 amber, 7 white |
| `HAYT_DUALSENSE_TOUCHPAD` | see below | 0 click, 1 map, 2 D-pad swipes, 3 both. Click always works. |
| `HAYT_DUALSENSE_AUDIO_MODE` | `2` with audio | 0 off, 1 trace, 2 USB playback. Requires the audio observer. Invalid values select trace only. |
| `HAYT_DUALSENSE_GAIN` | `10` | USB strength from 0 to 10 |
| `HAYT_DUALSENSE_SPEAKER` | `0` | Enable the [wired trial](macos.md#wired-controller-speaker-trial) and its F10 controls. Trace reports controller sends and separate levels for the controller mix and scanner. |
| `HAYT_DUALSENSE_CONTROLLER_SPEAKER` | `1` in the trial | Master switch for the wired speaker copy and test notes. |
| `HAYT_DUALSENSE_SCANNER` | `1` in the trial | 0 disables only the scanner, 1 selects dispatch, 2 selects environmental radio and 3 selects automatic switching. |
| `HAYT_DUALSENSE_SPEAKER_LEVEL` | `3` | Speaker copy gain from 0 to 10. Independent of haptic enhancement. |

Left click is the right trigger and right click the left trigger, each a full press.

---

## 5. Memory

| Mac | What to do |
|---|---|
| 16 GB | `HAYT_SET=16gb` (reads `tools/macos/sets/16gb.txt`: unused textures given up near the device's working set with `HAYT_METAL_GOVERNOR=1`, shader containers kept on disk) |
| 24 GB | Nothing; the launcher sets a Metal budget of 45 % of memory and logs memory every 5 s |
| 32 GB | Nothing; as 24 GB |
| 48 GB and more | Nothing. If runs slow down partway, see [SLOW-RUNS.md](SLOW-RUNS.md) for the wire limit |

**M1 and M2 (Apple GPU families 7 and 8): mesh programs as compute.** These chips have no mesh stage in the GPU, so Hayt runs a mesh program as a compute program before its render pass and draws what it wrote with a plain indexed draw (`HAYT_METAL_MESH_PULL`, the scratch ring's size in MiB: 384 below 20 GB, 512 from there, 0 on other chips; `0` turns it off). Same picture. Mesh programs with clip distances run this way too, and so do the mesh and pixel programs Hayt otherwise translates as a pair to bring the mesh outputs under Metal's limit: a vertex program is not held to that limit, so the title's own two programs are used, each translated by itself (their vertices are larger, so they take more of the ring). Mesh programs with per-primitive outputs, cull distances, layer or viewport outputs or writes of their own stay mesh draws, as do pairs whose own pixel program does not bind as the pair's and draws of more than one record or with a count. An output the pixel program does not read (all but the position and clip distances where a draw has none) is neither worked out nor written to the ring. `HAYT_METAL_BOUNDS=nobounds_compute` leaves these programs their bounds checks: it frees the title's compute programs alone, and a mesh program reads views that may be empty. The ring is used one pass at a time and is allocated at the first such draw; if that fails, the mesh route stays. **If a pass ever needs more than the ring, the draws that do not fit draw nothing** until the CPU sees the GPU's count (the few frames in flight), and every mesh draw goes back to the mesh route for the rest of the run, with one `did not fit the scratch ring` line. The gain is the original author's figure on one M2 Pro (11.5 ms less GPU time a frame); it has not been measured with Hayt, nor on an M1. The clip-distance and pair forms have not been run in the title yet. `tools/tests/mesh-pull.sh` compares both routes on the GPU, for each of the three kinds. The pipeline preparation before play (the recent pipelines of your play history, or all with `HAYT_PREWARM=full`) makes these compute forms too, so they are not compiled while you play; it takes longer and more disk space for that on these two families, and the first launch after a change to these forms prepares once more. The preparation of a first launch without play history does not cover them yet, nor merged draws (next paragraph), which are compiled on a thread of their own and hold no draw up. Not measured on either family.
**M1 and M2 (Apple GPU families 7 and 8): mesh work beside the drawing before it.** On the Metal 4 command path the compute programs of a pass no longer wait for all drawing before them (`HAYT_METAL_PULL_OVERLAP`, on; `0` turns it off; it does nothing where `HAYT_METAL_MESH_PULL` is 0). Passes take turns in two halves of the scratch ring, and a pass's programs wait for all compute and copies and for the pass that last read their half. They still wait for everything where one of them reads a texture, where a pass since the last full wait wrote a buffer or a view, for the first such pass of a command stream, and where the title's compute stands directly before the pass. The ring is used whole for the first 600 frames; it is halved only if no pass needed more than three quarters of a half, and becomes whole again for the rest of the run the first time one does, with one line in the log. If that first pass needs more than the half, its draws that do not fit are missing for the few frames in flight. Same picture. Not measured on either family and not run in the title yet; `tools/tests/mesh-pull-overlap.sh` checks the order of the waits and compares pictures.

**M1 and M2 (Apple GPU families 7 and 8): neighbouring mesh draws as one.** These chips have no mesh stage in the GPU, and each mesh draw costs a fixed time however small it is (about 4 microseconds, the original author's figure on one M1 Max; not measured with Hayt, nor on another chip). Hayt draws a run of 4 to 128 neighbouring mesh draws that differ only in their root constants as one draw (`HAYT_METAL_MERGE_DRAWS`, on for these two families, off on other chips; `0` turns it off). The order of draws is kept where it could show: only depth-only draws with a nearest-wins or farthest-wins depth test, no stencil, no writes from their programs and the same pixel arguments are merged, and a run ends at any state change, barrier or other draw. A merged program is compiled on a thread of its own the first time a run asks for it; until then its draws stay apart. Not run in the title yet.

If memory is tight or textures turn to coloured noise:

| Variable | Effect |
|---|---|
| `HAYT_METAL_TEX_MIP_DROP=0..3` | Leaves out the finest levels of large textures (saves memory, less sharp). Default 0 |
| `HAYT_METAL_BLIT_SCRATCH=1` | Experimental, off by default. Skip the CPU clear between allocation and paired GPU copies for block-compressed formats and depth planes. Set to 0 if those copies show artifacts. |
| `HAYT_METAL_BUDGET_GB=<n>` | Above this the device gives empty heaps back at once |
| `HAYT_METAL_GOVERNOR=1` | Frees unused textures and trims idle upload/readback/rect staging buffer pools down to warm floors when the device nears its working set, and refuses a settings change that resets the frame with less than 1.5 GiB of room. The `16gb` set turns it on (`0` turns it off). Its line once a minute says how much of the use is outside the residency set: that part is counted, and no pass can free it |
| `HAYT_METAL_BUF_HEAP_MB=<32..256>` | Size of each shared Metal buffer heap in MiB (default 256; 64 in the `16gb` set). Smaller heaps empty and return to macOS sooner when idle staging chunks are released |
| `HAYT_ARENA_STEP_MB=<1..32>` | The streamed memory (`HAYT_PAGER_ARENA`) is committed in steps of this size, a power of two, 2 unless set (32 before). Blocks of up to 2 MiB share steps page by page, a larger block has one buffer for the steps it lies in, and a step is wired only once the GPU is handed it (but with `HAYT_DIRECT_TEXTURES`, whose steps are wired from the start). The projects this comes from measured about 0.44 GB less held while driving on one 16 GB Mac; not measured here. Steps come and go more often: if driving hitches more, try 32 |
| `HAYT_ARENA_KEEP_MB=<MB>` | Empty steps of the streamed memory kept for the next use: 128, 256 with 36 GB and more (`0`: none) |
| `HAYT_STREAM_BUDGET=<MB>` | Lowers the title's own budget for streamed textures and geometry (3977 MB as a Series S, 6236 MB as a Series X) to that many MiB. `2800` on Apple families 7 and 8 (M1, M2) with 16 GB, the title's own elsewhere; `0` keeps the title's. Measured outside Hayt on one M1 Pro with 16 GB: fewer slow frames while turning the camera. Family 8 untested, and not measured in Hayt. If roads or walls stay blurred, or the title quits with a long draw distance, raise it or set `0` |
| `HAYT_TRIM_DEFER=1` | Experimental, off by default. With mip handles on the card, defer the submission-time cache check if the store is busy. After three consecutive deferrals the next check waits for the lock. Releasing a texture still enforces the cache limit. |

---

## 6. Picture and speed

| Variable | Default | Effect |
|---|---|---|
| `HAYT_FIDELITYFX_METALFX` | `temporal` | `spatial`, `bilinear`, or `0` for the title's own upscaler |
| `HAYT_FSR4` | off; Hayt.app: on once installed (M1 to M4 too, where it costs more GPU time) | `1`: AMD's FSR 4 upscales in MetalFX temporal's place, which keeps thin things such as wires whole in motion. Optional: Hayt.app's **System → FSR 4 upscaler → Install FSR 4**, or `sh bridge/fsr4/install.sh`, sets it up once ([bridge/fsr4/README.md](../bridge/fsr4/README.md)). Frame generation works with it as with MetalFX temporal. Needs 1920×1080 output |
| `HAYT_FSR4_MODE` | `lite` | The FSR 4 model (requires v5.3): `lite` (4.1.2 INT8 Lite), `lite-pixfix` (Lite with the port's pixelization fix), `full` (the 4.1.1 model), `full-exact` (the same with exact math), `full-lossy` (the 4.1.1 model on fewer frames), `lite-rg` and `full-rg` (Lite and the 4.1.1 model on the port's reduced grid, which is lossy). The full models cost more GPU time |
| `HAYT_FSR4_KERNELS` | (empty) | On M3 and M4 (Apple family 9) FSR 4 runs Hayt's version of the port's simdgroup kernels: the same output byte for byte in less GPU time (`full` 5.89 to 5.05 ms, measured on an M4 Pro with 16 GPU cores only). `port` runs the port's own; `hayt` runs these on M1 and M2 (families 7 and 8) too, where they are not measured. M5 uses neither |
| `HAYT_METALFX_FG` | `1` | MetalFX frame generation; `0` off |
| `HAYT_METALFX_FG_FACTOR` | `2` | `3` makes two frames between every two rendered ones where the display has three refreshes for each rendered frame: 90 shown from 30 rendered. `2` makes one. See [Two generated frames](#two-generated-frames-x3) |
| `HAYT_METALFX_FG_SPACING` | `1` on Apple family 10 (M5), `auto` on other GPUs | Targets half the smoothed render interval, with feedback from actual drawable presentation times. Requests stay within 4–35 ms. `auto` (or `2`) enables closed-loop 50/50 spacing at all framerates on VRR or high-refresh (>=115 Hz) displays while leaving fixed 60 Hz displays on stock pacing (keeping the deferred presenter active). `1` forces spacing on for Apple 10 or fixed-refresh low-FPS runs (starts at 46 ms per rendered frame and stops below 42 ms). `0` goes back to the fixed 0.35× delay. |
| `HAYT_METALFX_FG_FALLBACK` | off | Set `1` to use the first drawable for the rendered frame when the second request fails during frame generation. This skips interpolation for that pair and lets the normal single-frame path refresh history. It does not shorten the wait for the second drawable. |
| `HAYT_METALFX_FG_SCENE` | on with `HAYT_METALFX_FG_SETTLE=1` and HDR10 | Applies to: Apple families 9 and 10 (M4 and M5), the Metal 4 presenter. Frames are made from the scene as it was before the title laid its HUD over it, and the HUD goes on top unchanged, so no HUD pixel moves with the scene behind it. The log says `FG scene: frames are made without the HUD` once, and counts such frames in its `FG last 600 frames` lines. Where the title's passes are not found, or with `0`, the HUD's place is learnt as before (`HAYT_METALFX_FG_SETTLE_UNSPLIT`) |
| (no switch) | on with MetalFX frame generation | The car's shadow in made frames comes from the title's own mask of the sun's shadow, kept for each real frame, so it is not torn where the road runs out from under it. All chips, the Metal 4 presenter, MetalFX frame generation with or without the settle step; not AMD Redstone. Real frames are unchanged, and without a mask of both frames so are made ones. The log says `the sun shadow mask is kept for made frames` once. Checked on made-up pictures only (`tools/tests/fg-sun.sh`) |
| (no switch) | on with the settle step and `HAYT_WIRE_OVERLAY` | Whole wires in made frames. Where a redrawn wire is in front of a gap in the depth, the settle step gets the wire's depth, and its motion as the camera's motion (fitted to the title's own motion and depth) moves a still thing that near. Apple families 9 and 10 (M3 and newer), MetalFX frame generation; AMD Redstone has the wires already. Without a fit the frame is made as before. Checked on made-up pictures only (`tools/tests/fg-sun.sh`) |
| `HAYT_METALFX_FG_PASS_CAPTURE` | off | Set `1` to track render passes (`>= 640×360`) writing `Depth32Float[_Stencil8]` and `RG16Float` motion-vector targets so MetalFX Frame Generation (`HAYT_METALFX_FG=1`) can run even when the title does not invoke FidelityFX (`K_TEMPORAL_UPSCALE`), such as RAGE `type 6`. Snapshots targets ahead of any overwriting pass (or during `present()` when intact). Distinct from `HAYT_METALFX_FG_FALLBACK`. Not measured on any Apple family yet. |
| `HAYT_METALFX_FG_REVERSE_Z` | auto | Optional `0` or `1` override for the reverse-Z depth convention inferred by `HAYT_METALFX_FG_PASS_CAPTURE=1`. Pairs with `HAYT_METALFX_FG_MV_SCALE` (`sx,sy`) if motion-vector scaling needs tuning. Not measured on any Apple family yet. |
| `HAYT_METALFX_FG_PROJECT` | `1` | [Motion projection](#projected-frames) for the frame between two rendered pictures. Apple families 9 and 10 GPUs only: other GPUs keep MetalFX interpolation whatever this is set to. Requires frame generation. `0` goes back to MetalFX interpolation. |
| `HAYT_METALFX_FG_FAST_GATE` | `1` | Apple families 9 and 10, with `HAYT_METALFX_FG_PROJECT=1` (MetalFX and AMD Redstone frames alike); other GPUs do not measure the motion and keep every generated frame. While more than half of the picture moves further than 1/20 of its width in one rendered frame (128 of 2560 pixels, a fast camera turn), only rendered frames are shown, so the frames shown per second drop for that moment. Generated frames come back after three rendered frames in a row under 3/80 of the width. The first one or two of a turn may still be generated. `0` generates frames at any speed. Not measured or judged by eye on any chip yet. |
| `HAYT_METALFX_FG_SETTLE` | `1` | Apple families 9 and 10, with `HAYT_METALFX_FG_PROJECT=1` on the Metal 4 presenter; other GPUs keep MetalFX. Every generated frame is made by one step that checks each motion against both rendered frames, in place of MetalFX interpolation, projection and the colour guard: far less tearing in the shadow under the car, at poles, at overhead wires, and on curved lane lines at night. Depth-edge guarding prevents foreground silhouettes from inheriting road relighting or dark rim blending, and leading-edge disocclusion probes current-frame background motion so sudden camera starts stay clean. GPU time a generated frame: 1.6 ms against 3.3 of MetalFX on M5 Pro; on M4 Max (1440p Balanced, RT on, 6-pass interleaved A/B + post-fix verification), `FLOW_DIV=4` improved real fps from 34.84 med / 34.87 mean (30.60 ms GPU, p99 33.3 ms) to 36.17 med / 36.03 mean (28.65 ms GPU, p99 29.4 ms; 36.26 / 28.50 pre-fix). `0` goes back; `swap`: 8 s with it, marked by a green dot at the top middle, and 8 s without, to compare. |
| `HAYT_METALFX_FG_SETTLE_UNSPLIT` | off | Apple families 9 and 10, with `HAYT_METALFX_FG_SETTLE=1` on the Metal 4 presenter. `1`: the settle step also makes the frames when the title hands over one picture with its HUD already in it and no HUD pass is found (`ui_split=0` in the log; seen with HDR10 output). MetalFX moves such a HUD with the background in every second frame, so it flickers; the step keeps still what stays against its motion. Verified with drawn pictures (`tools/tests/fg-settle-hud.sh --table`) on Apple family 9 (M4 Max) and family 10 (M5 Pro): at (110, 30) mean error of text 0.0 of 1023 against 326.6, a round panel whose own picture moves 0.0 against 95.7, a see-through panel 17.3 against 80.1, its text 6.9 against 234.6, the background the same. It learns over some frames where the HUD is, and shows those places as they are in the newer picture; `pair` does without the learning, should something in the scene stand still that ought to move. After a gap or a slow frame it makes the frame too, where MetalFX did before. `FG last 600 frames: ...` in the log counts who made the frames. In the log, `FG settle active ..., HUD kept still in the picture` says it is in use, `HAYT_METALFX_FG_SETTLE_UNSPLIT=1 is not in use` why it is not, and `FG HUD pass not found` why the HUD's own pass was not recognised. |
| `HAYT_METALFX_FG_FLOW_DIV` | `4` on Apple family 9, `2` on Apple family 10 | With `HAYT_METALFX_FG_SETTLE=1`: `4` looks for the optical flow in pictures a quarter of the output's width in place of half (three pyramid levels instead of six). It only speaks where next to nothing moves and the two rendered pictures still disagree (smoke, wires, reflections) and for hard cuts, cutting flow cost from 1.07 to 0.35 ms at 2304×1440 on an M5 Pro and winning over `2` on M4 Max at 2560×1440 (`36.26` vs `35.93` med fps, `28.50` vs `29.00` ms GPU, `p99` `29.6` vs `33.3` ms). |
| `HAYT_METALFX_FG_ON_STEP` | `0` | Opt-in, macOS 26+. Aligns frame-generation presentation onto discrete 120 Hz display steps (8.33 ms grid) so interpolated and rendered frames space evenly instead of drifting when completion jitters around a step boundary. Verified via `tools/tests/fg-on-step.sh` (never under 98% even spacing across all arrival phases, vs 52% without). |
| `HAYT_VISUAL_SHOT_FG` | `0` | Diagnostic opt-in with `HAYT_VISUAL_SHOT_DIR` and frame generation enabled: captures paired generated frames alongside each real checkpoint screenshot (`<label>-fg.png`) on the Metal 4 presenter for temporal ghosting and halo inspection. |
| `HAYT_METALFX_FG_UI_SPLIT` | off (on with `HAYT_METALFX_FG_PROJECT=1`) | Opt-in, macOS 26+. Not measured per Apple family: on M5 (family 10) an FG-on run with it on by default was 0.8 fps slower, and each frame the HUD pass is not found restarts the interpolator's history. Decouples single-plane HUD composite splitting from `HAYT_METALFX_FG_PROJECT` so native `MTLFXFrameInterpolator` receives a clean pre-UI `colorTexture` and post-UI `uiTexture` (`uiTextureComposited = YES`) on all Apple Silicon GPUs when the title blends its HUD onto the backbuffer in a final single-quad pass. Set `1` to enable (always on when `HAYT_METALFX_FG_PROJECT=1`). |
| `HAYT_METALFX_FG_CLEAN` | `1` | Motion-vector clean-up for frame generation |
| `HAYT_CAMERA_TURN` | `1` | Removes the title's high-angular-speed camera-turn clamp before motion-vector derivation to reduce trailing/ghosting during fast camera pans with MetalFX / FG; set `0` to restore stock clamping |
| `HAYT_METALFX_FG_TILED` | off | Set to `1` to share depth and motion validity across each 16×16 frame generation group. Helps when many vectors need repair. Can cost more when all are valid. Compare both paths with `swift tools/tests/FrameMotion.swift --benchmark`. |
| `HAYT_METALFX_FG_SAFE_MATH` | off | `1` preserves non-finite checks in the frame generation depth and motion snapshot shaders. Motion cleanup still follows `HAYT_METALFX_FG_CLEAN`. |
| `HAYT_METALFX_FG_PRESERVE` | `1` | With motion clean-up on, keep valid motion at vehicle edges and repair invalid vectors. Set `0` to widen foreground motion by one pixel. |
| `HAYT_METALFX_FG_SKY_DILATE` | off | With motion clean-up mode 1 (`HAYT_METALFX_FG_PRESERVE=0` or pass-capture snapshots), valid far-plane sky pixels skip 3×3 foreground motion-vector dilation by default to prevent bright silhouettes from bleeding into the sky. Set `1` to opt out and restore legacy dilation onto far-plane sky pixels. Applies to Apple families 7–10 (runtime-verified on Apple family 9 only; unmeasured on Apple family 10). |
| `HAYT_METALFX_FG_EDGE` | `1` | With projection and the colour guard enabled, repairs the slow side of a depth and motion boundary during fast-motion MetalFX fallback. Checks that the two motion-adjusted samples agree before replacing a generated pixel. |
| `HAYT_METALFX_FG_GUARD` | `1` | Reduce seams and duplicate outlines in generated frames when both rendered frames agree. It compares the strongest colour channel and leaves alone what the motion explains, so the light of tail lamps on the road is no longer torn while driving, and passing lamps, windows and signs are not broken up. Checked on saved frames of a night drive on Apple family 10 (M5 Pro): 0.34 ms of GPU time a frame against 0.16 before. `old`: the guard before, by brightness only. `0` disables it, if fast-moving detail looks soft. |
| `HAYT_METALFX_FG_HITCH_SKIP` | off | `1` bails out of real-frame pacing hold on moderate hitches (`>1.35×` EMA and `>50 ms`) and skips interpolation on severe hitches (`>2×` EMA and `>80 ms`) so slow frames do not compound into multi-frame stalls. After a moderate hitch the projection keeps its history (it used to start again, with one frame missing and one made by MetalFX, HUD and all) |
| `HAYT_METAL_AMBIENT_RECIP` | on for estimated lighting | `1` computes the estimated lighting weights with reciprocals. Keeps all samples, with small rounding changes. Applies only to `HAYT_AMBIENT=estimate`. |
| `HAYT_METAL_AMBIENT_SHADE` | on for estimated lighting | `1` reuses reciprocals in the full-resolution estimated light pass. Keeps all 12 occlusion samples. Can be combined with `HAYT_METAL_AMBIENT_RECIP`. |
| `HAYT_METAL_AMBIENT_UNROLL_AO` | off | `1` unrolls all 12 occlusion samples using runtime spiral parameters (takes precedence over HAYT_METAL_AMBIENT_OCCLUSION_UNROLL) to preserve texel selection. Compare output and timing with `sh tools/metal/ambient/run.sh ao-cached` or `ao` without cached depth. |
| `HAYT_METAL_AMBIENT_LARGE_GROUPS` | on for estimated lighting | `0` restores 8×8 groups. The launcher uses 32×32 groups for native estimated shading when the pipeline supports 1,024 threads. Falls back to 8×8. |
| `HAYT_METAL_AMBIENT_DEPTH_CACHE` | on for estimated lighting on native Metal | Set `0` to disable. Saves the 160×90 gather depths in a 56.25 KiB GPU buffer for the immediately following estimated lighting pass. Reuse requires the same depth texture and constants. Compiles two additional pipelines on first use and falls back to the original paths if unavailable. |
| `HAYT_METAL_AMBIENT_CACHED_GROUPS` | off | With `HAYT_METAL_AMBIENT_DEPTH_CACHE=1`, set to `1` to use 16×48 groups for cached shading only, falling back to 8×8 if unsupported. Overrides `HAYT_METAL_AMBIENT_LARGE_GROUPS` only for that pass. |
| `HAYT_METAL_AMBIENT_OCCLUSION_UNROLL` | on for M2 Pro | Unroll the 12 occlusion samples in cached estimated lighting with `HAYT_METAL_AMBIENT_SHADE=1`. Set `0` for the original loop or `1` to try it on other GPUs. Compare with `sh tools/metal/ambient/run.sh occlusion`. On M5 Pro this changed four packed pixels in one synthetic scene and slowed two of the four scenes. Leave it off there. |
| `HAYT_METAL_AMBIENT_UNROLL` | on for estimated lighting | `0` restores the compiler default. The launcher asks Metal to unroll the estimated lighting gather loop six iterations at a time. Keeps all 2,304 cells per point. With `HAYT_METAL_AMBIENT_FAR` on it unrolls the 16 cells of a near block instead. |
| `HAYT_METAL_AMBIENT_FAR` | on, every Apple GPU family | `0` sums all 2,304 cells of the estimated light for each point. Otherwise a block of 4x4 cells far from the point, for its size, counts whole, and only near blocks cell by cell. On made-up scenes the light differs by at most 0.7% and on average by under 0.15% (`sh tools/tests/ambient-far.sh`, on any host). The time is not measured on any chip yet: compare with `sh tools/metal/ambient/run.sh far`. |
| `HAYT_AMBIENT_NOISE_MOVES` | off | `1` gives the noise of the estimated light another pattern in every frame, so that the upscaler blends it away. Held still it shows as a fine pattern of dots in rooms and around what stands before a wall (seen at 864x540) |
| `HAYT_METAL_AMBIENT_SMOOTH` | off | `1`, Metal 4 path: the shade of the estimated light is worked out first and smoothed over 5x5 points of the same surface. Its noise is otherwise blended away over the frames only, so the shade behind and under cars that move is grainy |
| `HAYT_AUDIO_STEADY` | on for native Metal | Retry a full spatial audio buffer at 1 ms intervals for up to 40 ms. Set `0` to return the error immediately. |
| `HAYT_AUDIO_PRIORITY` | on for native Metal | The title's mixer thread on macOS's real-time policy and the audio decoder threads at high priority. With `HAYT_PROCESS_PRIORITY` it keeps the mixer at its 187.5 blocks a second while other programs load every core. `0` turns it off; `HAYT_AUDIO_RT=0` keeps the mixer off the real-time policy. |
| `HAYT_PROCESS_PRIORITY` | on for native Metal | The process above normal priority and out of the efficiency mode, so other programs' work does not hold its threads back. `0` turns it off. |
| `HAYT_AUDIO_DIAG` | off | `1` logs mixer timing, opened spatial streams, full buffers, failures and maximum retry time. `mixer_hz` under 187 in an `audio diag` line means the title's mixer made fewer blocks than play in that time (heard as stutter). With the Wine built by `setup.sh`, a `hayt_coreaudio: stream ... ran dry` line says how often the output buffer had less than CoreAudio asked for. Run `python3 tools/macos/underrun-summary.py < run.log` to count reported underruns. Wine omits quiet intervals, so the report count cannot tell you how long the run lasted. |
| `HAYT_SLEEP_DIRECT` | on for native Metal | For sound that stutters while the CPU is busy. Wine yields before every `Sleep`, and on macOS a yield with every core busy can hold a thread back for a 10 ms scheduler quantum: the title's mixer paces its 5.33 ms blocks with `Sleep(2)`, which then took exactly 10 ms again and again. `1`: a timed `Sleep` of any of the title's threads waits without the yield, and `Sleep(0)` on its audio threads returns at once. On its other threads (with `1` and `audio`) the first 16 `Sleep(0)` in a row return at once and each one after them rests 200 µs without a yield, so that a thread that spins does not hold a core (not measured). `0`: Wine's own `Sleep`. `audio`: its audio threads only (the mixer's pacing thread is not one of them, so this was not enough). With 12 busy processes beside the game on an M5 Pro the mixer made 178 blocks a second on average (101.8 at worst) without it and 187.5 (186.0 at worst) with `1`. `HAYT_FRAME_WAITS=1` shows the sleeps: `asked` and `latest ... over` |
| `HAYT_AUDIO_OUTPUT_RT` | off | `1`: the thread that writes each 10 ms period to the output device goes on macOS's real-time policy, as the mixer is. Not measured to help yet |
| `HAYT_AUDIO_CUSHION_MS` | off | `1` to `100`: playback of the title's output stream waits at its start, and after it ran dry, until that many milliseconds are held, and the buffer is that much longer. Adds that much latency. For Macs whose log shows `ran dry` lines again and again; not measured to help yet. Needs the Wine built by `setup.sh`. |
| `HAYT_METAL_ERROR_ENCODERS` | `0` | Set to `1` to log faulted encoders. Compute notes show depth copy modes and direct or indirect pipeline handle changes followed by @ and a command stream word offset. Notes are length limited. An encoder can contain several programs. |
| `HAYT_METAL_RETINA` | `1` | Draws at the display's own pixels. `0` if you get a black window |
| `HAYT_METAL_PRESENT_FILTER` | `nearest` | `linear` or `metalfx` scaling to the window |
| `HAYT_METAL_ASPECT_16_9` | `1` | **Graphics → Aspect ratio** applies on the next launch. **Fit** keeps the picture centered in windowed and fullscreen modes in its own shape (16:9, or the 16:10 or ultrawide `HAYT_OUTPUT` asked for), with black bars only where the window's shape differs. **Stretch to fill** (`0`) uses the entire window, which can distort the picture. |
| `HAYT_METAL_FPS_OVERLAY` | on | `0` hides the counter; `HAYT_METAL_HUD_SCALE=1..6` sizes it. Row 1 shows CPU %, RAM footprint, and macOS thermal pressure `HEAT 0–4` (`0` nominal, `1` moderate, `2` heavy where GPU clocks may throttle, `3` trapping, `4` sleeping; transitions are logged as `hayt_metal: thermal pressure level N (<name>)`) |
| `HAYT_DISPLAY_MODE` | `native` (when unset) | Window display mode: `windowed`, `borderless`, or `native` (macOS native full screen). First launch starts in macOS native full screen (`native`); unset keeps the mode last chosen in game (`F10` or `Option+Enter`, saved in `settings.ini`); an explicit value overrides `settings.ini` for that launch without changing render/output sizes |
| `HAYT_PREFERRED_DISPLAY` | unset | Preferred display target: `auto` (prefer external display, fall back to built-in), `builtin`, `primary`, or a macOS display UUID (`8-4-4-4-12` hex). Unset keeps the choice saved in `settings.ini` |
| `HAYT_DISPLAY_FOLLOW` | `1` | Moves the window onto the preferred display at start-up and follows display disconnects, reconnects, rearrangements, and wake automatically (`0` disables; explicit `HAYT_WINDOW_SECONDARY` takes precedence) |
| `HAYT_DISPLAY_KEEP_OTHER_BARS` | `1` | Keeps the menu bar and Dock visible on other displays when borderless fullscreen runs in a multi-display setup (`0` hides them app-wide across all displays) |
| `HAYT_METAL_NO_APP_NAP` | `1` | Keeps macOS App Nap away from the game's process only, and asks for the best CPU latency and throughput tier for it (all Apple GPU families; the tier's gain is not measured) |
| `HAYT_METAL_CPU_TIMES` | unset | Set to `1` for five-second bridge reports. GPU intervals include MetalFX and presentation. “Before commit” is the part of idle time before the CPU submitted the next buffer. Pacing and loading can contribute. Scratch savings count cumulative requests, not resident memory. The `draw runs` line gives the draws and how many follow the one before with nothing but arguments between them, so could share a draw call (counted only; nothing is merged). The `pass ends` line gives what the title's list does where a render pass ends, how often it then comes back to the same targets, and the share of indirect draw records that drew nothing (read back on the Metal 4 command path only). Unset to disable. |
| `HAYT_METAL_STATS` | unset | Set to `1` for five-second Rust-side `metal cpu breakdown` lines alongside `metal frame summary` (leaving `metal frame summary` unchanged): per-frame queue CPU phases (`exec`, `bitmap_ms`, `sync_ms`, `sub_ms`, `shadow_ms`, `up_full_ms`, `up_un_ms`, `resolve_ms`, `comp_ms`, `reap_ms`, `sub_wait_ms`, `present_wait_ms`) and per-window frame-time percentiles (`p50_ms`, `p95_ms`, `p99_ms`, `max_ms`, `over_100ms`), plus write-watch `take_many` and placed-view cache sweep timing. Summarized by `BUCKETS=1 tools/macos/score-bench.sh` (or `--buckets`). Zero overhead when unset. |
| `HAYT_METAL_BUFFER_CACHE` | `1` | Keeps buffer view entries per recording thread until their own memory goes; `0` off |
| `HAYT_METAL_CANONICAL_SPANS` | on | One canonical owned `MTLBuffer` for each span over several wraps, so the memory has one GPU address (with a one-time resource-alias barrier on transition; spans over physical-heap slices are canonical either way). This includes the commit-step spans of `HAYT_METAL_LAZY_RESIDENCY`, verified clean over water on Apple GPU families 9 (64 GB) and 10 (16 GB) with `HAYT_METAL_LAZY_RESIDENCY=1`; kept as an opt-out escape hatch while Apple families 7-8 soak. `0` returns to the earlier routing. Applies to Apple families 7–10. |
| `HAYT_METAL_LAZY_STEP_MB` | `4` | Step size in MiB (`1..=64`) used by `HAYT_METAL_LAZY_RESIDENCY` when splitting large title commits (`>=64 MiB`). Default `4` MiB across all RAM tiers and Apple GPU families 7–10; smaller steps reduce wired resident memory for sparsely touched commits. |
| `HAYT_METAL_ALIAS_LAZY` | `0` | Splits the alias pool's physical pages into 1 MiB sections wired only on use (`HAYT_METAL_ALIAS_SHARE=1`). Measured on Apple family 10 (16 GB Series S, `~150–200 MiB` lower residency) and Apple family 9 (Series X, `~300–400 MiB` lower early/mid residency) with extra residency allocations; off by default. |
| `HAYT_WATCH_QUIET` | on | A write announced to the write watch (DirectStorage announces each piece it streams) takes the locks of its 4 MiB stripes only where a block is guarded or another thread holds a stripe: measured 2.6 ms less lock waiting a frame, all threads together. `0`: always locked. |
| `HAYT_SINGLE_FLIGHT_SPANS` | off | `1` deduplicates overlapping multi-wrap Metal span creation and drops `WRAPS.read()` across `wrap_writable` so streaming unmaps do not convoy behind Metal buffer wrapping. Applies to Apple families 7–10 (unmeasured on Apple family 10). |
| `HAYT_CPU_WRITE_DRAIN` | off | `1` tracks and drains (or cancels after bounded deadlines) overlapping pending and held Metal CPU completion writes before unmapping/remapping title memory. Off by default to avoid extra waits and tracking overhead on streaming unmaps. Applies to Apple families 7–10 (unmeasured on Apple family 10). |
| `HAYT_HANDLE_FIX` | off | `1` enables the supported build's instance handle-table guard and bounded-lookup fix (adapted from earlier GPL-3.0-or-later projects, see NOTICE) to prevent multi-core frame freezes where the emptier loses finish-job counts or a view lookup probes forever. Not measured on any Apple family yet. |
| `HAYT_METAL_LOOKUP_ARCHIVES` | off | `1` hands the saved pipeline files to Metal 4's compiler too when a pipeline is in none of them, as before. They were already searched, and the compiler is no faster with them, also not for a pipeline whose programs are there with other blending. But its first use opens every file. Measured alone on an M5 Pro (family 10, macOS 27): 0.2 to 0.3 s with 87 files, 0.9 to 1.7 s with 266 (3.8 GB); without it the same compile takes 7 to 10 ms. In play this held the picture for 1.2 to 1.4 s, for example when the pause menu first opened. Other families not measured. |
| `HAYT_MTL4_PRESENT_WHEN_DONE` | off | Metal 4 path: `1` gives a present to the GPU only once the frame it shows is done, instead of at once behind a wait; with frame generation both presents, the made picture's first. For stalls of 4 s: in 15 of 15 (five logs, M5 Pro, Apple family 10, macOS 27) a waiting present and MetalFX's temporal scaler stood still together until the present's wait ran out after 4.0 s. The order is the same, and no fence or event is left out. Costs the time from the event to the commit on the CPU (about 0.1 ms alone). Measured on that Mac only. |
| `HAYT_METAL_SERIAL_COMPUTE` | `pipeline` | How compute dispatches are encoded. `pipeline`: one concurrent compute encoder whose dispatches overlap, with a memory barrier wherever the compute pipeline changes; `direct`: as `pipeline`, but only a direct dispatch changing the pipeline gets that barrier and indirect dispatches overlap until the title's own barrier; `1`: serial dispatch order (every dispatch after the one before it, memory included); `0`: concurrent encoders ordered by the title's barriers alone, which showed all-white frames on Apple 10 and lost frame rate on Apple 8 without a targeted barrier, so use it only with `HAYT_METAL_BARRIER_AFTER_PIPES` or for testing. The bridge treats an empty value as `1`. |
| `HAYT_METAL_BARRIER_AFTER_PIPES` | `d511f57ab09c0a90,a1f6cdf8874960a9` | Comma-separated compute shader hashes after which Metal emits a targeted compute memory barrier. The defaults are the exposure histogram clear and the culling of distant lit windows, whose visibility list and draw arguments later work reads without a barrier from the title (windows at night that flicker or are missing). A value given here replaces the list. Pairing `HAYT_METAL_SERIAL_COMPUTE=0` with `HAYT_METAL_BARRIER_AFTER_PIPES=d511f57ab09c0a90` (the exposure histogram clear) replaces whole-frame direct-dispatch pipeline barriers with one targeted barrier per frame. Not measured on any Apple family yet. |
| `HAYT_METAL_TEX_HEAP_CACHE` | off | `1` caches full private texture heaps so `alloc_private_texture` skips redundant `maxAvailableSizeWithAlignment:` scans until a heap texture is released, and allocates new heaps outside `tex_heap_lock` |
| `HAYT_METAL_HEAP_COMPACT` | on with 24 GB and less | Streamed textures (`HAYT_MIPS_ON_CARD`) lie in heaps of their own, and where those leave more than 96 MiB unused a thread moves the textures out of the emptiest one, 1 MiB or 8 textures a frame at most, so that it is given back. A texture that is still being read in, or used in any way not known, stays. `0` turns it off. Checked outside the title only (`tools/tests/heap-compact.sh`); what it saves in play is not measured |
| `HAYT_TEX_DETACH_GRACE_FRAMES` | `0` | Grace window in frames before detaching a `live_slots == 0` texture's write-watch tracker during `upload_viewed` sweep (capped at `600`). Keeping trackers warm across transient 1-frame descriptor rebuilds avoids detach/re-attach churn. Applies to Apple families 7–10 (runtime-verified on Apple family 9 only; unmeasured on Apple family 10). |
| `HAYT_TEX_REVERIFY_DETACHED` | off | `1` marks textures unverified whenever their write-watch tracker is detached while `live_slots == 0`, forcing full-range page-hash re-verification and invalidating clamped fine-mip hashes on re-bind. Pair with `HAYT_TEX_DETACH_GRACE_FRAMES` (e.g. `30`) to avoid upload churn on transient 1-frame descriptor rebuilds. Applies to Apple families 7–10 (unmeasured on Apple family 10). |
| `HAYT_RES_REMOVE_LAZY` | off | `1` queues residency-set removals instead of forcing immediate residency commits: piggybacks up to `HAYT_RES_REMOVE_SLICE` (default `256`) removals onto addition commits, drains one slice on presents faster than `HAYT_RES_REMOVE_LONG_MS` (default `50` ms), and flushes all queued removals at `HAYT_HELD_LIMIT_MIB` (default `1024` MiB). Applies to Apple families 7–10 (runtime-verified on Apple family 9 only; unmeasured on Apple family 10). |
| `HAYT_REAP_MAX_PER_FRAME` | `0` (uncapped) | Caps how many retired Metal grave items `memory::reap` releases per frame (with a 50,000-item / 64-frame backstop) so large unmap bursts spread smoothly across frames. Applies to Apple families 7–10 (runtime-verified on Apple family 9 only; unmeasured on Apple family 10). |
| `HAYT_EVICT_MAX_PER_PASS` | `0` (default `256`) | Overrides the per-pass texture eviction cap in `texture::evict_unused` and resumes on the next frame when capped so eviction bursts do not stall a single frame. Applies to Apple families 7–10 (runtime-verified on Apple family 9 only; unmeasured on Apple family 10). |
| `HAYT_WATCH_RECHECK` | `64` | Number of takes before a hot-open write-watch page is re-guarded (clamped `8..=4096`; e.g., `360` reduces `VirtualProtect` re-arm frequency on continuously written pages). Applies to Apple families 7–10 (runtime-verified on Apple family 9 only; unmeasured on Apple family 10). |
| `HAYT_METAL_SYNC_SCRATCH` | off | `1` reuses empty descriptor vectors on each recording thread, up to 640 KiB per thread |
| `HAYT_PACKET_REUSE` | off | `1` borrows large single Metal command segments and defers assembly of multi-segment batches to the submit thread. Single segments up to 640 bytes keep the copy path. Retains up to 1 MiB of scratch space. |
| `HAYT_PACKET_WINDOW` | on for native Metal | Set `0` to disable. `1` raises the Metal batch merge threshold from 56,000 to 88,000 words when at least two jobs remain queued and the next is a nonempty batch. Does not wait for more work. |
| `HAYT_BIND_REUSE` | on for native Metal | Set `0` to disable. `1` skips redundant bindings within a Metal encoder. Compares up to 1,024 bytes of compute arguments or 256 bytes per render stage, and reuses vertex and geometry bindings where possible. |
| `HAYT_METAL_HEAP_ASSIST` | off | `1` keeps Metal descriptor passes of up to 4,096 slots on the caller. Larger parallel passes use the existing heap workers with the caller (`HAYT_HEAP_LOCKS=1`, `HAYT_HEAP_SYNC_THREADS=4`), falling back to Rayon if unavailable. |
| `HAYT_GLASS_LIMIT` | off | Experimental highlight control for one static glass mesh/pixel pair. Try `0.25`. RGB peaks above half the limit roll off toward it, with alpha unchanged. Values outside `0.0001` to `64` disable it. Other glass, including vehicle windows, is unaffected. |
| `HAYT_SHADOW_26` | off | Set to `1` to share samples between adjacent pixels of the supported density shadow blur (a 256×256 or 512×512 source into a 256×256 target). After three consecutive texture size or mip mismatches, that axis uses the original shader directly for 60 eligible dispatches before retrying. |
| `HAYT_EXCHANGE_28` | off | On macOS 26+, set to `1` with `HAYT_EXCHANGE_DXIL` pointing to the [locally generated HairOnly variant](frame-replay.md#haironly-simd-exchange). The bridge verifies both shader digests and falls back to the original on incompatible inputs. |
| `HAYT_MIP_BANDS` | off | `1` splits large streamed 2D mip levels across the storage thread and up to three helpers. |
| `HAYT_DEPTH_TWIN_POOL` | off | `1` pools up to 64 released writable depth twin planes for reuse across matching shapes/formats, draining the pool under memory pressure in `evict_unused`. Applies to Apple families 7–10; measured together with `HAYT_METAL_EVICT_IDLE_WRAPS=1` in isolated interleaved A/B vs `main` (Metal 3, ARM64): on Apple family 9 (M4 Max 64 GB), `>100 ms` 3.5 → 0.0, `worst_max` 246 → 100 ms, `p95/p99` 28.1/29.3 → 27.8/28.6 ms, FPS 39.0 → 39.2; on Apple family 10 (M5 Air 16 GB, thermally soaked), neutral median FPS (15.1 → 15.1; `r2` 14.0 → 14.9, `r1` noisy after retry). Apple families 7 and 8 untested. |
| `HAYT_METAL_EVICT_IDLE_WRAPS` | off | `1` unwires cold, untouched, unexposed owned Metal wraps under governor pressure and re-wraps them transparently on demand via `UNWIRED_WRAPS`. Applies to Apple families 7–10; measured together with `HAYT_DEPTH_TWIN_POOL=1` on Apple family 9 (M4 Max 64 GB) and Apple family 10 (M5 Air 16 GB); Apple families 7 and 8 untested. |
| `HAYT_METAL_TARGET_EVICT_ANY` | on (launcher) | With `HAYT_METAL_TARGET_EVICT`, releases a render target the title gave up at any time, not only at a frame reset, once unused for 300 frames and held by nothing else. Stops render targets piling up across cutscenes and new areas. Measured on Apple family 10 (M5 Pro) only. `0` turns it off. |
| `HAYT_RAY_EMPTY_PROGRAMS` | `b58eb3ca6ee46427` with `RAYS=1` (`rays.sh`) | Comma-separated program hashes whose ray queries get the empty top level, so their rays miss at once. The default leaves out the world radiance cache's second tier: Series X at 2304x1440, FSR 4 Balanced, frame generation off, about 0.9 fps (1.2 ms of GPU time) faster with no visible change. Played on Apple family 10 (M5 Pro) only. Empty traces it again. |
| `HAYT_WIRE_OVERLAY` | on (launcher) | Draws overhead wires again at output resolution (MetalFX or FSR 4): the title draws them with conservative rasterization, which Apple GPUs lack, so at render resolution they lose most of their pixels. Right after the title's own pass its wires are drawn again into a coverage target at 9 sub-pixel offsets, and after the upscale the image is darkened by that coverage where the wire is not behind the scene. `HAYT_WIRE_OVERLAY_COLOR` (`0.05`), `_DARK` (`0.2`: a wire is at most this part as bright as what is behind it, so it is seen against a sky at dawn or by night too; `0`: the colour alone), `_SAMPLES` (`1`, `4`, `9`), `_GAIN` (`0.85`), `_BIAS` (`0.01`), `_FADE` (metres, `140`), `_JITTER` (`1`, `0`, `-1`), `_OPACITY` (`4`: how strongly the title's own opacity of a wire counts, so a wire the title fades out is not drawn as a dark shape; `0`: not at all) tune it. `_ONCE=1` (off) leaves the title's own wires out where the overlay draws them: they stay under it as broken lines and trail dark dots in motion, the more the smaller the render size; the fade is 250 metres then. `_SPREAD=1` (off) puts the 9 draws of a wire at 9 heights of the pixel instead of 3. `_SMOOTH` (`1` on Apple family 9, else `0`; needs `_SAMPLES` above `4`, which it is by default) draws a wire 32 times spread softly over two pixels, so one thinner than a pixel has no steps and is as dark in all as before. `_KNEE` (`4` on Apple family 9, else `1`) is the curve a wire is blended in with HDR on; higher makes thin wires fainter against a bright sky. `_EDGE` (`1` on Apple family 9, else `0`) hides a wire beside a leaf or a trunk only by the part of the pixel that is covered, so there is no gap. These three, `_ONCE` and `_SPREAD` come from `HardwarePolicy` on Apple family 9; their GPU time is not measured. The wires are drawn without the upscaler's jitter: their frame's own, settled when the frame goes to the GPU, or the one expected from the frames before (the guess alone was a frame off when the title recorded the upscale before the wires, and the wires flashed); `_STEADY=0` draws them with it and shifts them back afterwards, as before 22 Dec 2026, when they flickered in the jitter's rhythm. Played on Apple family 10 (M5 Pro) only. `0` turns it off. |
| `HAYT_HDR` | off | `1` turns on native HDR10 output with the native Metal backend when a screen has extended dynamic range (EDR) headroom: the title is told HDR is available, with the screen's peak in nits, and renders its scene plane in HDR10 (BT.2020 PQ), which a 10-bit PQ layer shows as it is. The title's UI plane is composited over it (`HAYT_PRESENT_COMPOSITE` defaults on), and SDR pictures (UI, the FPS counter, panels) are shown with white at the paper white. `HAYT_HDR_MAX_NITS` (200 to 10000) replaces the peak told to the title; `HAYT_HDR_PAPER_WHITE` (80 to 500, `203`) sets the paper white. Without headroom the game stays SDR and the log says why. With frame generation, frames are interpolated in PQ values and the opt-in FG colour and edge guards are off. Not yet played. |
| `HAYT_HDR_SLIDERS` | the title's own | With `HAYT_HDR=1`: `<most brightness>/<black levels>/<paper white>`, the title's three HDR sliders (1 to 10000 nits, 0 to 100, 0 to 100), for example `1300/15/45`. The title takes a slider over only when it changes; until then its tone curve runs at 1000 nits, 300 nits of paper white and no black level, whatever its menu shows. So they are given to it once more when its graphics have started; the log then says `the title has taken them over` with the paper white in use (442 nits for the example). Wins over the menu while it is set. |
| `HAYT_HDR_SHADOWS` | off | With `HAYT_HDR=1`: lifts the darkest parts of the title's HDR picture, `0` to `4`. Light far under 2 % of white is shown at up to 1 plus this many times; the lift is gone at about 10 % of white, so lamps, signs and the sky stay as they are, and the UI is not touched. `1.5` makes roads, walls and people readable by night, `4` starts to look flat. |
| `HAYT_HAIR_BLUR` | `0.35` (`1`: all of the title's blur) | Value in `0.0..1.0`: fraction of the title's post-upscale hair blur kept (at `0`, skips the blur and copy draws; between `0` and `1`, blends the hair copy by constant blend factor). Preserves brows, lashes, and facial detail under MetalFX. Measured on Apple family 9 (M4 Max 64 GB, 2560×1440 Balanced, RT on, `FG=1`): `0.35` gave `36.05 med / 35.89 mean fps`, `gpu=28.8/28.8 ms` (~0 ms overhead, `0` hitches, spotless). |
| `HAYT_CONSERVATIVE_GRID` | off | Opt-in. `1` routes conservative, targetless volume-binning draws (vertex program with no input layout, flat pixel inputs) through a synthesized geometry shader so every 32×32-pixel light/fog grid cell touched by a volume runs instead of dropping cells whose centre a box misses. Measured on Apple family 9 (M4 Max 64 GB, 2560×1440 Balanced, RT on, `FG=1`, downtown day/night flyover): with `LAYERS=1`, GPU 29.7/29.2 ms (`34.94 med / 35.42 mean fps`); with `LAYERS=8`, GPU 28.2–28.5 ms (`36.28–36.40 med / 36.11–36.63 mean fps`, parity with off). Kept opt-in pending investigation of a rare non-deterministic crushed-shadow/stall run (`over_100ms=3`, `max=183 ms`, not reproduced on repeat). |
| `HAYT_CONSERVATIVE_GRID_LAYERS` | `8` | With `HAYT_CONSERVATIVE_GRID=1`: power-of-two layer count (up to `64`) used to spread targetless grid volumes across multiple 32×32-pixel tiles so more GPU cores participate in parallel. `1` uses a single layer. Measured on Apple family 9 (M4 Max 64 GB): `LAYERS=8` recovered ~1.5 ms GPU time over `LAYERS=1` (`29.7 → 28.2 ms` median). |
| `HAYT_METAL_GRID_LAYERS` | `16` | The title sorts its lamps into a coarse grid that two GPU cores work out, however many the chip has. With this each drawing goes to one of so many layers (at most `64`), and all cores take part; `0`: as before. Which lamp reaches which cell stays the same. Metal 4 command path only. Measured elsewhere outside the game: 0.10 instead of 0.47 ms on Apple family 10 (M5 Pro), 0.15 instead of 0.64 on family 9 (A17 Pro), 0.23 instead of 0.92 on family 8 (M2); family 7 untested, and not measured in Hayt. |
| `HAYT_METAL_RAY_START` | `1` on Apple family 9 | On M3 and M4 every hang that could be placed began at a program that traces rays right behind a few microseconds of other work. `1`: once the GPU has lost an order, a program of one thread that takes some 100 µs runs ahead of ray tracing until the title is started again, about 0.4 ms a picture; `2`: from the start on; `0`: never. Metal 4 command path only. Not proven to help: the log says from which submission on it is there. |
| `HAYT_METAL_SWEEP_SPREAD` | `1` (baseline) | `1` spreads the periodic look for unused textures over 15 frames, a part of them in each, in place of scanning all shards in every 15th frame. The same textures are released; every 600 frames the log reports the longest step (`texture sweep`). Set `0` for a single-frame sweep. |
| `HAYT_METAL_ASYNC_REAP` | off | `1` offloads Metal grave reaping, deferred unmap drains, and periodic texture/typed-view eviction onto a background `hayt-metal-reap` thread so `m.completed()` / `m.release()` / `VirtualFree` do not stall the submit thread. Applies to Apple families 7–10; isolated interleaved A/B (`OFF→ON→OFF→ON`): on Apple family 9 (M4 Max 64 GB), `reap_ms` 0.19 → 0.00 ms, `p95/p99` 30.4/31.9 → 29.0/30.3 ms, FPS neutral (37.9 → 37.8 med); on Apple family 10 (M5 Air 16 GB, thermally soaked), `reap_ms` 0.88 → 0.01 ms, though `sync_ms` (6.57 → 7.13 ms) and `p95/p99` (85.8/98.3 → 90.4/104.5 ms) rose slightly from background-thread contention. Apple families 7 and 8 untested. |
| `HAYT_TEX_MIP_HYGIENE` | off | `1` skips never-uploaded Metal textures whose `live_slots == 0` (re-uploading before partial GPU copies), atomically resets `min_viewed_mip` when `live_slots` drops to `0`, ignores uncommitted views in `note_viewed_mip`, guards rebinds against redundant mip uploads, and keeps `CopyTextureRegion` source refreshes non-sticky (promoting recurring unwatched copies once). Applies to Apple families 7–10; isolated interleaved A/B vs `main` (`r1/r2`, Metal 3, ARM64): on Apple family 9 (M4 Max 64 GB), FPS 38.8/38.8 → 39.5/40.2 med/mean, `p95/p99` 28.5/30.9 → 27.5/28.6 ms, `>100 ms` 4.0 → 2.0, `worst_max` 257 → 109 ms (`6.7k–7.2k` redundant rebinds saved); on Apple family 10 (M5 Air 16 GB, thermally soaked), mixed/worse solo (`r2`: FPS 16.0 → 14.8, `p95` 85.8 → 95.2 ms, `>100 ms` 65 → 101). Apple families 7 and 8 untested. |
| `HAYT_UPLOAD_ASSIST` | `1` on M1 and M2 Pro, Max and Ultra (Apple families 7 and 8 with 6 or more performance cores), else off | `1` lets the Metal submission thread share dirty texture preparation with three dedicated helpers. Try it for upload stalls during streaming. The extra threads may compete with other CPU work, so chips with 4 performance cores keep it off. Measured outside Hayt on one M1 Pro, together with two other changes: fewer and shorter slow frames; its own share is not known, family 8 is untested, and it is not measured in Hayt. Restart to change it. |
| `HAYT_DSTORAGE_ZLIB` | off | `1` or `zlib-rs` switches DirectStorage zlib inflation from `miniz_oxide` to `zlib-rs` with SIMD Adler-32 |
| `HAYT_DSTORAGE_MEMCACHE` | off | `1` caches decoded file-backed BCPack (and zlib+BCPack) DirectStorage results across 16 LRU shards backed by per-shard private non-LFH Win32 heaps (`HAYT_DSTORAGE_MEMCACHE_MB`, default `256`, clamped `32..=4096`). `HAYT_DSTORAGE_MEMCACHE_ZLIB=1` enables an isolated pool for zlib-only file reads (`HAYT_DSTORAGE_MEMCACHE_ZLIB_MB`, default `256`). `HAYT_DSTORAGE_MEMCACHE_CHECK=1` verifies hits against fresh decodes |
| `HAYT_XMEM_WS_TITLE_ONLY` | off | `1` reports only the title's own committed private reservations, `XMemAllocDefault` heap blocks, and physical pages in `XMemGetWorkingSetStatistics` instead of process-wide `PagefileUsage`, preventing layer caches from triggering early title eviction storms. Applies to Apple families 7–10 (runtime-verified on Apple family 9 only; unmeasured on Apple family 10). |
| `HAYT_DSTORAGE_BATCH` | off | `1` drains DirectStorage status batches shortest-remaining-first (with an aging cap) and stages non-full enqueues in a per-queue mutex off the global scheduler lock |
| `HAYT_XINPUT_ASYNC` | off | `1` polls XInput controllers and dispatches rumble on background threads so Wine HID stalls do not block the title thread |
| `HAYT_METAL_SUBMIT_QOS` | off | `1` promotes the Metal submit and completion worker threads to macOS `QOS_CLASS_USER_INTERACTIVE` via the existing bridge QoS helper so submission and completion do not get preempted by background streaming threads. Applies to Apple families 7–10 (runtime-verified on Apple family 9 only; unmeasured on Apple family 10). |
| `HAYT_THREAD_PRIORITY_CAP` | off | Integer `-15..=15` clamping title `SetThreadPriority` requests above the cap (leaving `THREAD_MODE_BACKGROUND_BEGIN` / `THREAD_MODE_BACKGROUND_END` untouched) so title streaming threads cannot starve the main render/Metal threads. Applies to Apple families 7–10 (runtime-verified on Apple family 9 only; unmeasured on Apple family 10). |
| `HAYT_THREAD_PRIORITY_FLOOR` | `-1` | The least priority the title's own threads get when they ask for less, `-15` to `0`; `-15` gives them what they ask for. macOS starves a thread at the lowest priority while every core is busy, and the title's threads there ask for what is to be loaded. Applies to Apple families 7–10; measured on Apple family 10 (M5 Pro) with an artificial load only, not in the game. |
| `HAYT_MSC_SERIAL` | `1` | One shader conversion at a time: D3DMetal's converter gave damaged programs when several ran at once (pipelines refused, a black screen); `0` lets them overlap |
| `HAYT_EARLY_CACHED` | `1` | Pipelines started early make their programs from the Metal cache only; the others wait for the draw that asks for them. `0` converts them too |
| `HAYT_PREBUILD_COMPUTE_ONLY` | off | `1` restricts `prebuild` to compute pipelines only (skipping graphics pipelines, which then compile live on first sight) for faster targeted warm-up. Applies to Apple families 7–10; measured (`HAYT_PREWARM=recent`, cold Metal archive, single run per arm) on Apple family 9 (M4 Max 64 GB: 43.42 s main → 42.76 s full → 31.80 s compute-only, 1,031 compute resolved) and Apple family 10 (M5 Air 16 GB: 125 s main → 132 s full → 102 s compute-only, 1,022 compute resolved); Apple families 7 and 8 untested. |
| `HAYT_CROWD_DENSITY` | `0.5` | How much of the title's own crowd is about, 0 to 1.5 (`0.5` or `50%`). `1` is the title's own |
| `HAYT_TRAFFIC_DENSITY` | `0.5` | The same for vehicles, on the road and parked |
| `HAYT_WAIT_FOR_CULL` | off | Set to `1` if distant scenery blinks out for a frame. Waits for the GPU before meshlet culling, which can reduce FPS. An explicit `HAYT_DRAIN_BEFORE` overrides it, including an empty value. |
| `HAYT_FRAME_RATE` | the title's own (30) | The most frames a second the title makes, 10 to 240: written into the title's own frame-rate setting, from which it makes both the interval it asks for and the least step of its game clock, so the world keeps its speed (physics, driving, animation) at any limit. Also in F10 (**Frame-rate limit**: 20 to 120) and `settings.ini` (`frame_rate`); an F10 choice wins over this switch. Unlike the test switch `HAYT_FRAME_HZ`, which only speeds the frame clock up and so makes the world run fast. Checked on Apple family 10 (M5 Pro) only |
| `HAYT_DRAW_SCALE` | `0.7` | How far the world's detail is drawn, as a part of the title's own, 0.2 to 1.5. Lower is lighter, and far things appear later. `1` leaves it alone |
| `HAYT_F16_LEAN` | `1` | Shorter exact f16 nearest-even narrowing (f32 addition) and round-to-odd fused `v_fma_f16`, the same bits as the default forms (separate shader cache key, so the first launch translates every shader again). Measured on a 24 GB M5 Pro only, hardware rays, FSR 4, 1920×1080 Balanced, frame generation off: GPU time 30.4 → 27.6 ms a frame standing still (one interleaved pair) and 43.9 → 41.2 ms facing a crowd (separate launches). On for every family because the results are the same; families 7 to 9 (M1 to M4) are not measured for speed (#374). `0` turns it off. |
| `HAYT_NATIVE_F16` | `1` on Apple family 10 (M5), off on other GPUs | Scalar and packed f16 arithmetic, exact rounding ops (`trunc`/`floor`/`ceil`/`rndne`), `v_cvt_f32_f16`, f16 compares, clamped `v.clamp` forms, and f16 `min`/`max`/`min3`/`max3`/`med3` (when paired with `HAYT_FAST_MINMAX=1`) as native DXIL binary16 arithmetic (`half` ALU, separate shader cache key, so the first launch translates every shader again); 16-bit transcendentals (`rcp`/`sqrt`/`rsq`/`log`/`exp`/`fract`) additionally require `HAYT_DXIL_FAST_MATH=1`. Exact where the GPU rounds once to nearest even and keeps denormals. Measured on a 24 GB M5 Pro (facing a crowd, per-program GPU timing: matrix-multiply programs 2.19 → 0.46 ms, compute-graph programs 3.41 → 1.69 ms, no GPU error, no visible change) and on Apple family 9 (M4 Max 36 GB) as part of `m4max-seriesx`. Families 7 and 8 (M1, M2) are not checked: set `1` to try it, `0` turns it off. |
| `HAYT_FAST_MINMAX` | off | `1` lowers float `min`/`max`/`med3` directly to DXIL `FMin`/`FMax` (and `v_med3_f32(x, 0, 1)` to `Saturate`) without bitcast denormal flushes or signed-zero ordering (separate shader cache key). Measured on Apple family 9 (M4 Max 36 GB) as part of `m4max-seriesx`. |
| `HAYT_FAST_LEGACY_MUL` | `1` (baseline) | `1` lowers `v_mul_legacy_f32` directly to `fmul` and `v_mad_legacy_f32`/`v_mac_legacy_f32` to `FMad` where operands are proved finite (keeping the D3D9 zero-exponent `0 * anything = +0` guard wherever an operand can be infinite or NaN and the other can be zero, avoiding NaN/inf leaks into water and lighting; separate shader cache key). Measured on Apple family 9 (M4 Max 36 GB) and Apple family 10 (M5 Pro 48 GB). |
| `HAYT_DXIL_FAST_MATH` | `1` (baseline) | `1` emits LLVM 3.7 `FastMathFlags` (`UnsafeAlgebra | NoSignedZeros | AllowReciprocal`) on DXIL float/half arithmetic, enables float identity/constant folding in the DXIL optimizer, and simplifies emulated RDNA2 float conversions/modifiers (`v_cvt_f32_u32`, `v.omod`, `v_cvt_pkrtz_f16_f32`, `trig_turns`, `v_cvt_flr/rpi_i32_f32`, `ftz`, and native `fpext`/`fptrunc` and 16-bit transcendentals with `HAYT_NATIVE_F16=1`, while keeping exact `fract` clamping below 1.0 so negative values do not wrap to `1.0`; separate shader cache key). Measured on Apple family 9 (M4 Max 36 GB, macOS 27.2.1) and Apple family 10 (M5 Pro 48 GB, macOS 26.6.2). |
| `HAYT_DEPTH_TWIN_GROUPS` | `1` (baseline) | `0` turns off synchronizing compute-written `D16_UNORM` depth textures from their writable twins on enhanced barrier groups (`D3D12_BARRIER_GROUP`), as plain transition barriers already do. Without it, a shader reading the texture via descriptor-heap indexing can read stale shadow data. |
| `HAYT_METAL_BARRIER_FILTER` | off | `1` inspects D3D12 enhanced barrier groups (`D3D12_BARRIER_GROUP`) and skips calls whose entries are all `SYNC_NONE`, split-barrier begin halves, or strictly read-to-read transitions (excluding `COMMON` and `NO_ACCESS` execution/aliasing barriers). Measured on Apple family 9 (M4 Max 36 GB) as part of `m4max-seriesx`. |
| `HAYT_METAL_SCOPED_BARRIERS` | off | `1` intersects `D3D12_BARRIER_SYNC_*` with `D3D12_BARRIER_ACCESS_*` (falling back to sync scope if the intersection is empty) to emit stage- and visibility-scoped Metal 4 barriers (omitting device cache flushes on write-after-read barriers, scoping blit brackets, and preserving TBDR render pipelining across non-render barriers). Measured on Apple family 9 (M4 Max 36 GB) as part of `m4max-seriesx`. |
| `HAYT_MTL4_HOIST_DRAW_CLAMPS` | on (Metal 4) | `0` disables hoisting indirect draw clamp batches across consecutive render passes with no intervening buffer writers or render-write barriers. Measured on Apple family 9 (M4 Max 36 GB, macOS 27.2.1). |
| `HAYT_METAL_ICB_DRAWS` | on (Apple family 9 and newer) | An `ExecuteIndirect` draw of 16 to 16,384 records runs from a Metal indirect command buffer that a compute program fills with only the records that draw, count buffer included. `0` draws one record at a time as before, for comparison; `all` also takes short and dense lists (tests). A list of which more than 40 % drew goes back to the loop. Needs a second form of the pipeline, built in the background the first time; not with `HAYT_LEAN_SHADERS=1` (16 and 24 GB). Families 7 and 8 keep the loop. Not measured yet; `HAYT_METAL_CPU_TIMES=1` prints how many records it took. |
| `HAYT_HALVES_GROUP_SKIP` | off | `1` (with `HAYT_HALVES_WHOLE_WAVE=1`) preserves non-trivial opened `s_cbranch_execz` skips as threadgroup-uniform lockstep branches so empty threadgroups skip the body in hardware (separate shader cache key). Not measured on any Apple family yet. |
| `HAYT_WINE_ARM64` | off | `1`: run on native ARM64 macOS Wine 12 + `arm64ec-pc-windows-msvc` instead of Rosetta CrossOver Wine. Requires the ARM64 Wine build, standalone Metal Shader Converter, and ARM64EC SDK ([macos-arm64.md](macos-arm64.md)) |
| `HAYT_ARM64_TRANSLATOR` | `auto` (when `HAYT_WINE_ARM64=1`) | Selects the default ARM64 Wine prefix when `WINEPREFIX` is unset: `crossarch` (`wineprefix-arm64-play-crossarch`), `fex` (`wineprefix-arm64-play`), or `auto` (prefers CrossArchitecture.framework when `libcrossarchitecture.dll` is installed) |
| `HAYT_WATER_FIX` | `1` | Fixes in the water's own programs, each for memory the console wrote and the host reads unwritten: coloured specks along every edge between water and what stands in front of it (the temporal resolve's two fallback searches took a neighbour's reflected radiance where no ray was traced), black 16x16 blocks along the waterline and dark blocks on open water (a tile's shared words and tile-list slots), and diamond holes in the water's resolve. 7 programs in the supported build, each under a shader cache key of its own; `0` translates them as they are |
| `HAYT_FOG_FIX` | `1` | The atmospheric fog's classifier leaves out the tiles its last group lists past the visible grid: rectangular patches of the previous frame's sky while panning past a bright sky. 1 program, under a shader cache key of its own; `0` translates it as it is |
| `HAYT_DEPTH_OF_FIELD` | `1` | `0` leaves depth of field out: the programs that work out a pixel's circle of confusion make it 0, so the whole picture stays in focus, backgrounds in cutscenes and when aiming included. 12 programs in the supported build |
| `HAYT_DARK_EDGES` | `1` | `0` leaves out the screen gradient behind the dark screen edges (at night the top of the picture is multiplied by 0.1 and the bottom by 0.3), in the composite and in the local-exposure grid's copy of it together. 7 programs |
| `HAYT_VIGNETTE` | `1` | `0` leaves out the composite's vignette, the darker corners. 13 programs |
| `HAYT_HEAT_HAZE` | `1` | `0` takes the early composite's and the in-scattering programs' own no-heat-haze path: no shimmer, with the sky and haze kept. 6 programs |
| `HAYT_GLASS_SMOOTH` | `1` | How many times as much the neighbouring rays count, up to `50`, where the title makes its reflections on glass full size. It traces them at half size each way, takes nearly only the nearest ray and keeps the result for about half a second, so on glass that moves the noise of one frame stays as small blocks. In a model of the title's formula `5` halves that grain and takes about a fifth of the finest detail of a reflection at rest. No extra pass. 1 program |

**Water and fog.** `HAYT_WATER_FIX` and `HAYT_FOG_FIX` come from earlier GPL-3.0-or-later projects (see [NOTICE](../NOTICE)), ported in `crates/hayt-shader/src/emit/water.rs`: stretches of a program's console code are replaced before translation, and only in the program whose code has the length and hash looked for; the resolve's fallback loads get the ray-ID test the program makes everywhere else. The first start after a change of either switch translates those programs again.

**Screen effects.** The last four rows are screen-effect rows from earlier GPL-3.0-or-later projects (see [NOTICE](../NOTICE)), from Darner, ported in `crates/hayt-shader/src/emit/postfx.rs`: the console code of a program is patched before translation, and only where it has exactly the shape looked for. A switch that is off translates only the programs it changes again, under keys of their own; every other program keeps its translation. In Hayt.app they are **Graphics → Screen effects**, and a change applies on the next start. To check a cache's programs: `HAYT_TEST_POSTFX_DIR=<cache>/shader-containers cargo test --release -p hayt-shader --lib postfx::tests::real_containers -- --ignored --nocapture`.

### Switching frame generation during play

To reproduce the M5 Pro launcher test, choose Hardware rays, FSR 4 Lite, 1920×1080 output and Balanced render quality. Start with Frame generation off. Leave the frame clock at the title's requested interval and display sync on. Projection, spacing and the edge repair are on by default. In Hayt.app, add these custom switches for the test.

```text
HAYT_METAL_F16_RNE=1
HAYT_METAL_SINGLE_CLAMP=1
HAYT_METAL_DISPLAY_SYNC=1
```

Enable log retention and add `HAYT_PACE_32=1` for per-frame diagnostics. Toggle frame generation from F10 during play. Check the log for `MetalFX Frame Generation active` and compare `present_ms` across switches. With display sync disabled, presentation stalled for about one second per frame on the tested Mac. Check `projected=1` in the interpolation timings separately to verify that projection actually ran.

### Projected frames

On an Apple family 10 GPU with MetalFX frame generation available, the launchers turn projection on with frame generation (`HAYT_METALFX_FG_PROJECT=1`, with `HAYT_METALFX_FG_SPACING=1` and `HAYT_METALFX_FG_EDGE=1`). Other GPUs keep MetalFX interpolation.

Look for `projected interpolation active` in the terminal. The switch leaves the render size, temporal upscaler, lighting and presentation timing alone. To go back to MetalFX interpolation, set `HAYT_METALFX_FG_PROJECT=0`:

```bash
HAYT_METALFX_FG_PROJECT=0 tools/macos/repro-native.sh "/path/to/<title executable>.exe"
```

The motion guard samples the repaired motion vectors on the GPU. During quick turns or fast local movement, MetalFX takes over until six quiet snapshots have completed. The guard reads completed work asynchronously, so the first frame of a sudden movement can still use projection. The log reports the first 24 changes of state. During sustained fast movement expect the usual MetalFX cost.

When the title supplies a separate overlay plane, the bridge projects the scene and draws the same overlay on both frames. This keeps the overlay out of the motion calculation.

For a single picture, the bridge looks for one final, blended six-vertex draw into the presented RGBA8 texture. It keeps a copy of the scene just before that draw and projects motion toward the middle of the frame interval. Nearer samples win overlaps. Where the final draw changed a pixel, the generated picture uses the current composite. A cut or a change between separated and combined pictures starts a new history.

Every output from 1280×720 to 3840×2160 is eligible with every render quality the launcher offers: a motion grid of up to 4,194,304 pixels, at least 37% of the output on a side and in nearly its shape (`tools/tests/fg-size.sh` checks the rule against the launcher’s choices). At 3840×2160 that ends at about 71%. The first sizes measured were 1120×624 and 1280×720 for 1920×1080 on Apple family 10 (M5 Pro). Other sizes and unrecognized single-plane final passes use the regular MetalFX path (or, with `HAYT_METALFX_FG_SETTLE_UNSPLIT=1`, the settle step). This switch does not select a resolution. The extra motion and depth history plus scratch buffers take about 14 MiB at 1280×720 with RG16F motion (18 MiB with RG32F), or about 56 MiB at 2560×1440 with RG16F motion (70 MiB with RG32F).

The final draw is a heuristic. Earlier UI, transparent details, newly visible surfaces and quick changes of direction can still produce artifacts. The colour guard is skipped on separated pictures because comparing the two scenes can erase the HUD.

Run `tools/tests/fg-projection.sh` to check pass selection. On macOS 26+ with the matching SDK, `tools/metal/fg-projection/run.sh --time` compares the two interpolators using synthetic motion and an independently calculated midpoint. The reported GPU times cover interpolation, including clearing its buffers and updating history. Rendering, frame presentation and CPU preparation are outside the measurement.

### Two generated frames (x3)

With `HAYT_METALFX_FG_FACTOR=3` (off the default, which is `2` on every chip: two made frames add delay between the controller and the screen) frame generation makes two frames between every two rendered ones. It needs Metal 4, `HAYT_METALFX_FG_SETTLE=1`, `HAYT_MTL4_PRESENT_WHEN_DONE=0` and a display with at least three refreshes for each rendered frame: at most 40 rendered frames a second at 120 Hz, 20 at 60 Hz. Otherwise, after a cut, and where the settle step cannot run, one frame is made as with `2`. The change is made after eight frames in a row that ask for it, and the log says so (`FG factor 3: two pictures between every two`).

MetalFX makes the middle frame only, so both are made by the settle step, which takes the time of the frame: motion is linear in time, a camera's turn follows its arc, and where both rendered frames show the same thing the nearer one counts for more. The three pictures of a frame are drawn into textures, and the deferred presenter gives each its own time. `HAYT_METALFX_FG_SPACING` has no part in it.

This has not been measured in Hayt yet. In the project it comes from, on Apple family 10 (one M5 Pro, 1080p output, 30 rendered frames a second), it took 2.8 ms more GPU time for each rendered frame, and the rendered frame reached the screen about 11 ms later than with `2`. The built-in display cannot show 90 frames a second evenly. It was not measured on Apple family 9.

The default, `2`, makes one generated frame. With `HAYT_PACE_32=1` the lines `pace32 thirds` tell when the pictures of a frame were ready and due.

### Texture data and shader cache

**Textures packed in BCPack.** Many of the title's textures are stored in Microsoft's BCPack format. Hayt unpacks them with the format's constant tables, built in (`crates/hayt-formats/src/bcpack-tables.bin`). `HAYT_BCPACK_TABLES=<file>` reads another copy of the tables instead (a macOS or `Z:\...` path); you should not need it.

**Shader cache.** Native Metal launches prepare the pack before play by default. `HAYT_PREWARM=0` skips preparation, `1` forces a rescan and `only` prepares shaders without starting the game. Automatic launches skip completed passes. Use a forced rescan after manually removing individual cache entries. Apple's converter output and the compiled GPU pipelines are kept too, in the `metal` folder beside the translated shaders (`target/wineprefix-play/drive_c/users/crossover/AppData/Local/hayt/cache/metal`), so later starts skip that work as well. New pipelines are saved in small batch files (`pipelines-*.metallib`) every 256 pipelines, 30 s after the first new one, and when the game quits. A new converter (a D3DMetal update) or GPU starts a new folder. `HAYT_METAL_CACHE=<folder>` moves it; `HAYT_METAL_CACHE=0` or `HAYT_METAL_NO_CACHE=1` turns it off.

**Recent Metal pipelines.** After playing, you can prepare matching pipelines from your play history and exit. This is useful after a Metal cache reset if the pipeline history is still available. Use the same rendering options and cache folders as during play. For example, with hardware ray tracing run

```bash
RAYS=1 HAYT_PREWARM=recent tools/macos/repro-native.sh "/path/to/game.exe"
```

In Hayt.app, choose **Graphics → Prepare recent pipelines** for the same one-time operation with your current settings. Follow progress in Session. The command reports progress, archive hits and additions. It can take several minutes. It skips the full shader scan and leaves the usual shader preparation setting unchanged. Without matching history it builds nothing. New scenes and pipelines the pack cannot reproduce still need work during play.

---

### DualSense launch defaults

In Hayt.app, open **Controls**. Just below **Control layout**, choose **Configure…**
next to **DualSense**. This works with PC, Xbox and Legacy layouts.
**Basic** shows native input, grip vibration, driving triggers
and the controller speaker. Selecting **Controller speaker → On** also enables the USB audio
observer and wired speaker trial. Speaker volume appears when these options are enabled.
An explicit **Trace only**, a zero USB strength or a saved F10 mute can still silence it.
**Temporary USB volume** requires separate permission in Advanced.
Expand **Advanced** in the dialog for braking, the speed limiter, prompts, touchpad, lights,
USB setup, radio and diagnostics. Collapsing it leaves all choices in effect.
The controller speaker requires USB. Over Bluetooth, navigation audio stays on the Mac.
The dialog saves changes for the next start. Native input defaults to off. Enable it on Metal
to use a connected DualSense. Wine input and its rumble switch stay separate.
The status line reports GameController capabilities. Only the runtime verifies USB audio, the game
build and the available observers. See [requirements and recovery](macos.md#native-dualsense-experimental-metal-only).

* Explicit pickers override the launcher's inherited environment. Default inherits the variable,
  then the script or runtime default. With the CLI, set the variables directly. Named switch sets
  fill missing values. These controls require no changes to the title profile or `hayt.toml`.
* Live DualSense choices in `settings.ini` override the corresponding launch defaults, including
  CLI levels. Select **Default** on an F10 row to follow the launcher again. An F10 selection
  cannot install a missing observer. The speed limiter requires launch permission even if saved on.
* Touchpad defaults combine `MAP` and `SWIPES`. Light defaults to custom with a six-digit `LIGHT`
  color, then game with `EFFECTS`, otherwise system. Numeric switches use decimal integers.
  Invalid CLI levels fall back to defaults. Check the dialog for invalid saved values before launch.
* **Reset DualSense** restores the dialog's launch settings, including button prompts and any old swipe override.
  Existing Advanced entries for managed switches move to the dialog when loaded. The reset leaves
  the selected control layout, saved F10 choices, Wine input and graphics alone.

### Changes on by default since v0.1.10, by Apple family

**Applies to:** measured on Apple family 10 (M5 Pro, 24 GB) only; families 7 to 9 (M1 to M4) are not tested.
Together they gave +2.0 to +3.2 fps and 3 to 6 ms less GPU time a frame with frame generation off (1920x1080,
Balanced, FSR 4, `RAYS=1`). Each one can be turned off on its own if it misbehaves on your Mac:

| Switch | Off with | What it does |
|---|---|---|
| `HAYT_METAL_GPU_PAGE_PATCH` | `=0` | GPU page-table and released-descriptor patches go through ordered GPU copies, so streamed geometry no longer pops or shows black bands |
| `HAYT_METAL_RT_TOP_REFIT` | `0` | With `RAYS=1`, a number above 0 updates a top-level structure where it stands instead of building it again each frame, at most so many times in a row (12 is a good value). The title builds five a frame. Instances keep a place of their own in it, and the ray programs read the title's index from the instance's ID and contribution, so changing between 0 and a number translates the shaders again. A structure is still built in full when more than one instance in 16 is new. Measured on Apple family 10 (M5 Pro) only, 1728x1080 Balanced, drives on, off, off, on in one start: GPU 28.0 to 27.2 ms by day (twelve drives in two starts), 30.3 to 29.4 by night (eight), 0 GPU errors; 0.2 to 0.4 ms of processor time a frame. By night +1 fps, by day none, where the processor was the limit. |
| `HAYT_METAL_RT_CLAMP_PLAIN`, `HAYT_METAL_RT_SANITIZE_FLOAT3` | `=0` | Out-of-range indices and broken vertices are cleaned before ray-tracing structures are built (`RAYS=1`). Bad vertices become NaN, which the hardware builder of family 9 and 10 and the older builder of families 7 and 8 may treat differently |
| `HAYT_VIEW_SHAPE_PADDING` | `=0` | Unused fields of a view are zeroed so the view-shape table stays small |
| `HAYT_COMPUTE_WAIT_MS` | `100` | Native Metal gives compute passes a separate wait budget per frame. This reduces skipped dispatches that feed later passes, including skinning and blendshapes during pipeline compilation. With `1000` (the default until 21 Dec 2026) a frame could wait a whole second while pipelines were compiled: with a cold pipeline cache the game ran at about 1 fps for some 45 seconds on an M5 Pro (family 10); `100` was fine in play there. Set `0` to use the shared budget. Applies to all Apple GPU families; not measured on families 7 to 9. |
| `HAYT_PREWARM_METAL`, `HAYT_NATIVE_PREBUILD` | `=0` | Shader preparation also builds Metal compute pipelines, natively on Apple Silicon |
| `HAYT_METAL_REQ_TPG` | `=0` | Compute pipelines declare their threadgroup size to Metal |
| `HAYT_METAL_MTL4_COMPILER` | `=0` | Apple families 9 and 10 (M3, M4, M5): pipelines are compiled and cached with Metal 4, also when a warm Metal 3 archive exists (the first launch after the switch prepares shaders again, about 3–4 minutes on an M5 Pro). Family 10: same frame rate and GPU time as Metal 3 on an M5 Pro, about 10 s faster loads. Family 9: a tester's M3 Max built 28,128 of 28,164 pipelines with Metal 4 and no failures and saw fewer freezes; frame rate not compared. Families 7 and 8 (M1, M2) keep a warm Metal 3 archive and move to Metal 4 only with `=1` or Prepare all pipelines; not measured there |
| `HAYT_F16_LEAN` | `=0` | Every family: shorter 16-bit float roundings in translated shaders, the same results. About 2.5 to 3 ms less GPU time a frame on an M5 Pro (families 7 to 9 not measured, #374); the first launch translates every shader again |
| `HAYT_NATIVE_F16` | `=0` | Every family since 20 Dec 2026 (measured on Apple family 10, M5, only): 16-bit float maths in translated shaders on the GPU's own half-float arithmetic. About 1.7 ms less GPU time a frame in the title's compute-graph programs when a crowd is in view (M5 Pro, per-program timing); the first launch translates every shader again. Other families: off, set `=1` to try |
| The performance switches of `m4max-seriesx` (#381): `HAYT_FAST_MATH`, `HAYT_FAST_FLUSH`, `HAYT_FAST_MINMAX`, `HAYT_FAST_LEGACY_MUL`, `HAYT_DXIL_FAST_MATH`, `HAYT_F16_HOST`, `HAYT_HALVES_FAST_FIRST`, `HAYT_HALVES_GROUP_SKIP`, `HAYT_SHADER_CLEAN`, `HAYT_METAL_REFLECTION_OPT`, `HAYT_SHADOW_26`, `HAYT_METAL4_CMD`, `HAYT_MTL4_FX`, `HAYT_METAL_FWD_PROGRESS`, `HAYT_METAL_CONTENTION_RELIEF`, `HAYT_METAL_BARRIER_FILTER`, `HAYT_METAL_SCOPED_BARRIERS`, `HAYT_METAL_DIRECT_INDIRECT_COMPUTE`, `HAYT_METAL_SINGLE_CLAMP`, `HAYT_METAL_TEX_HEAP_CACHE`, `HAYT_METAL_SYNC_SCRATCH`, `HAYT_PACKET_REUSE`, `HAYT_METAL_HEAP_ASSIST`, `HAYT_DSTORAGE_MEMCACHE`, `HAYT_DSTORAGE_BATCH`, `HAYT_HANDLE_FIX`, `HAYT_XINPUT_ASYNC`; `HAYT_METAL_F16_RNE` and `HAYT_METAL_SERIAL_COMPUTE` at `0`; `HAYT_MTL4_BLIT_COALESCE=2`; `HAYT_METAL_BOUNDS=0` and `HAYT_METAL_MTL4_COMPILER=1` on every family; `HAYT_DSTORAGE_MEMCACHE_MB` 1024 (24 GB and more), 512 (16 GB) or 256 | `=0` each (`HAYT_METAL_BOUNDS=1`, `HAYT_METAL_SERIAL_COMPUTE=1` to undo those) | Every family since 20 Dec 2026. Measured on Apple family 10 (24 GB M5 Pro, hardware rays, FSR 4 1920×1080 Balanced, frame generation off, uncapped): 34.4 → 38.5 fps mean, frame time 32.2 → 27.7 ms; by the author on family 9 (M4 Max 36 GB). Families 7 and 8 (M1, M2) are not measured. The fast-maths switches relax float results around zeros, denormals and rounding. The first launch translates every shader again and prepares the Metal 4 pipelines |
| `HAYT_SHADER_CLEAN_PASSES` | `31` (Series X profiles: `991`) | Bitmask selecting IR clean-up passes when `HAYT_SHADER_CLEAN=1`: `1` dead code, `2` fold, `4` reuse, `8` branch facts, `16` block loads, `32` host-table loads, `64` unneeded values, `128` unneeded barriers, `256` flatten small branches (`FLAT`), `512` split re-diverging joins (`JOIN`). Every pass can be requested individually (`0..=1023`). Measured on Apple family 9 (M4 Max 64 GB, 2560×1440 Balanced, RT on, `FG=1`, 2× warm isolated-cache runs each): `223` gave `35.74/35.88 med`, `35.66/36.01 mean`, `gpu=28.9/28.9 ms`, `p99=33.3 ms`; `991` (`223\|256\|512`) gave `36.28/36.80 med`, `36.17/36.40 mean`, `gpu=28.4/28.2 ms`, `p99=29.7/29.5 ms` (`0` errors, `0` hitches, spotless visuals); `1023` (adding `32`) regressed to `35.97/35.88 med`, `gpu=28.8/28.8 ms`, `p99=33.3 ms`. Series X profiles default to `991`; changing the mask re-translates shaders once. |
| `HAYT_OWN_LIGHTS` | `=0` | Apple family 9 (M3, M4), measured on an M3 Max only, before the port to Hayt. In the ray-traced lighting a group of 32 pixels goes through every light that any of them has. On, each pixel goes through its own where the title tests its list anyway; the results are the same. Unset (off) on other families |
| `HAYT_SHADER_BITS` | `=0` | Apple family 9 (M3, M4), measured on an M3 Max only, before the port to Hayt. Numbers nothing reads, and checks that always come out the same, are left out. Same results. Unset (off) on other families |
| `HAYT_CUBE_DIRECT` | `=0` | Apple family 9 (M3, M4), measured on an M3 Max only, before the port to Hayt. A cube map lookup gets the direction itself, not the console's face and coordinates turned back into one. At most 1/255 off in a test picture. Unset (off) on other families |
| `HAYT_TYPED_ONE` | `=0` | Apple family 9 (M3, M4), measured on an M3 Max only, before the port to Hayt. A typed buffer is read and written one way whatever its format, with no lookup and branch. All 40 formats gave the same bits both ways on that GPU. Unset (off) on other families |
| `HAYT_SLOT_NULLS` | `=0` | Apple family 9 (M3, M4), measured on an M3 Max only, before the port to Hayt. A raw or structured buffer is read without first asking whether its slot holds a buffer; empty slots already read as zeros. A wrong index that lands on a ray-tracing structure reads its header, not zeros. Writes are still checked. Needs `HAYT_METAL_BOUNDS=0`, and is turned off without it. Unset (off) on other families |
| `HAYT_METALFX_FG_UI_SPLIT` | (off by default) | Opt-in; see the frame generation rows above |
| `HAYT_METALFX_DROPS` | `=0` (on) | Raindrops leave no small grey boxes in MetalFX's picture: MetalFX gets a depth of its own in which something thin that goes fast along its own length, within 20 m, is as far away as what is behind it. The title's depth, FSR 4 and frame generation are not touched. A wire along the road is taken for a drop too. The author's cost, not measured here: 0.09 ms at 1280x720 on an M5 Pro |
| `HAYT_METALFX_CALM` | `=0` (on at `0.8`) | `0` to `1`: a step after MetalFX's temporal scaler that holds what blinks (railings, lamp arms, far windows: things thinner than a rendered pixel) near what it was, by at most this much. Metal 4 path, reversed depth. 0.2 ms at 2304x1440 on an M5 Pro; 0.8 is what was looked at |
| `HAYT_METALFX_CALM_EDGES` | `=0` (on at `1`) | `1` lets `HAYT_METALFX_CALM` also hold strong flicker (more than 20 %) where the picture has an edge as strong and stands nearly still: thin bars before a bright window |
| `HAYT_METALFX_RIM` | `=0` (on at `1`) | `0` to `1` draws the outlines of what moves against its background smooth along their edge and leaves them unsharpened (Metal 4 path, with `HAYT_METALFX_CALM`). At small render sizes they come out of the scaler in steps of a rendered pixel |
| `HAYT_METALFX_SOFT_LIGHT` | `=0` (on at `1`) | `0` to `1` softens light that moves over things that do not, by about a rendered pixel, and leaves it unsharpened: sun through leaves, the shade of a car, reflections in glass (with `HAYT_METALFX_RIM`). It has no motion vectors, so the scaler frays it |
| `HAYT_METALFX_UNCOVERED` | `=0` (on at `1`) | `0` to `1`, Metal 4 path, with `HAYT_METALFX_RIM`: what comes free behind something that moves (the wall behind a head) is mixed with its own last pictures, softened a little and left unsharpened for 12 frames, fading, as far as it trembles (what is clean at once stays sharp). It has no history in the scaler or in the title's noise filters and trembles for some ten frames otherwise. Measured on Apple family 9 (M4 Max 64 GB, 2560×1440 Balanced, RT on, `FG=1`): `35.94 med / 35.81 mean fps`, `gpu=28.8/28.8 ms` (~0 ms overhead, `0` hitches, spotless). |

### Measured Apple M4 Max Fidelity Impact (2560×1440 Balanced, RT on, `FG=1`, `passes=991`)

Reference baseline (clean runs, `0` hitches, `0` GPU errors): **~36.2 fps median, ~28.5 ms GPU**.

| Configuration / Lever | Med / Mean FPS | GPU med / mean | Delta vs Baseline | Notes |
|---|---|---|---|---|
| `seriesx-1440p-rt` (default: Balanced 58%, draw 0.7, density 0.5) | `36.28 / 36.17` | `28.4 / 28.6 ms` | — | Spotless reference |
| `HAYT_HAIR_BLUR=0.35` | `36.05 / 35.89` | `28.8 / 28.8 ms` | `~0 ms` | Spotless; sharper brows/lashes |
| `HAYT_METALFX_UNCOVERED=1` | `35.94 / 35.81` | `28.8 / 28.8 ms` | `~0 ms` | Spotless; calms disocclusion shimmer |
| `HAYT_GLASS_SMOOTH=5` | `35.22 / 35.21` | `29.5 / 29.4 ms` | `+0.7 ms` | Opt-in only (not a launcher default) |
| `HAYT_UPSCALER_MODE=quality` | `33.09 / 33.12` | `31.2 / 31.2 ms` | `-3.1 fps / +2.7 ms` | Spotless; sharper distant detail |
| `HAYT_DRAW_SCALE=1.0` | `34.85 / 34.80` | `29.7 / 29.6 ms` | `~-1.4 fps / +1.2 ms` | `0` hitches |
| `HAYT_CROWD_DENSITY=1.0` + `HAYT_TRAFFIC_DENSITY=1.0` | `35.11 / 34.92` | `29.5 / 29.6 ms` | `-1.1 fps / +1.0 ms` | Spotless; `0` hitches |
| `seriesx-1440p-high-rt` (`reflection=2`, `GI=2`, `rt_dir_shadows=2`, water `1024×512`) | `33.32 / 34.01` | `31.0 / 30.3 ms` | `-2.5 fps / +1.8–2.5 ms` | Spotless; `over_100ms=0`, `max=45.7 ms` |
| `seriesx-4k-rt` (`3840×2160` Balanced) | `24.70 / 24.37` | `42.4 / 42.4 ms` | `-11.5 fps / +13.9 ms` | Spotless; `0` hitches |

## 7. `settings.ini`

The F10 menu writes `settings.ini` beside the saves:

```
<Wine prefix>/drive_c/users/crossover/AppData/Local/hayt/data/<title id>/settings.ini
```

The default prefix is `target/wineprefix-play` (set `WINEPREFIX` to use another). You can edit the file by hand with the game closed. Example:

```ini
[picture]
upscaler = temporal
frame_generation = on
frame_generation_cleanup = on
present_filter = metalfx
frame_counter = on

[controls]
mouse_speed = 1x

[dualsense]
dualsense_grip = 10
dualsense_boost = light
dualsense_pulses = on
dualsense_split = combined
dualsense_trigger = 10
dualsense_resistance = 20%
dualsense_adaptive = 5
dualsense_light = game
dualsense_audio = default
dualsense_gain = 10
dualsense_touchpad = map
```

With the native Metal launcher, an explicit `HAYT_METALFX_FG=0` or
`HAYT_METALFX_FG=1` overrides `frame_generation` for that launch.
`HAYT_METALFX_FG_CLEAN` works the same way for `frame_generation_cleanup`.
Omit either switch to use its saved setting. Launching leaves the file
unchanged. You can still change and save either option in F10.

A value the option does not take is reported in the log and ignored. Keys from older versions are left in the file and not used.

---

## 8. When something is wrong

Fixes that depend on the chip are marked by Apple GPU family (M1 is 7, M2 is 8, M3 and M4 are 9, M5 is 10); the README's [Known issues and fixes](../README.md#known-issues-and-fixes) lists the ones you may have to switch yourself. An AI agent helping with setup must tell the user the entries for their chip.

| Symptom | Try |
|---|---|
| Input stops right after an update, or the mouse does nothing | Build the Metal bridge again (`sh tools/macos/build-metal-bridge.sh target/metal <mingw compiler>`). A bridge older than the program reads the wrong fields |
| A crash some seconds into the start after an update | The same: rebuild the bridge |
| Skin or other surfaces in one flat colour, `BCPack requests fail` in the log | The BCPack tables did not load: unset `HAYT_BCPACK_TABLES`, or check the file it names (section 6) |
| Very slow first minutes | The in-game `Pipelines` row shows pending Metal pipelines. This queue can grow as you encounter new scenes, even after the shader pack scan finishes. |
| Black window | `HAYT_METAL_RETINA=0` |
| Runs slow down after hours of play | App Nap or the wire limit: see [SLOW-RUNS.md](SLOW-RUNS.md) |
| A pad is not seen | [macos.md](macos.md), game controllers |
| Distant trees or buildings blink out for a frame | `HAYT_WAIT_FOR_CULL=1`, or **Scenery flicker fix** in Hayt.app. It can lower the frame rate: see [Known issues and fixes](../README.md#known-issues-and-fixes) |

More switches, and the problems they solve: [macos.md](macos.md).

## Metal frame pacing diagnostics

Set `HAYT_PACE_32=1` before launch with a rebuilt Metal bridge. Save
stderr and the application's timestamped log together for one session.
Unset the variable and restart to disable the extra logging. Per-frame
logging and callbacks add overhead, so use this mode for diagnosis.

```sh
python3 tools/macos/frame-pace.py session.log > report.json
python3 tools/macos/frame-pace.py session.log --span 100:300 --span 300:500
```

Use actual `metal frame summary` frame numbers as endpoints. The first
endpoint is excluded and the second included. Without `--span`, the tool
uses the first and last summaries. At least two are required. Older logs
without `pace32` ticks still provide summary statistics. Times use UTC.

`interval_ms` measures consecutive bridge ticks. `display_ms` uses sorted
positive presentation timestamps, including generated frames. Missing
callbacks or zero timestamps alone do not prove dropped frames. `longest`
lists up to ten tick intervals with available hitch information. Sample
percentiles use the zero-based index `floor((n-1)*p)`.

For each generated, rendered, next-generated sequence with valid timestamps,
`generated_to_real_ms` and `real_to_generated_ms` give the two display gaps.
`pair_imbalance_ms` measures their absolute difference. Inspect the tail of
`display_ms` as well as the median. `interp_gpu_ms` covers the interpolation
command buffer including its final display pass. It excludes the earlier
motion snapshot and scene capture. `projected` counts projected frames
with valid GPU timing, so a fallback to MetalFX is visible in the report.

`fg_us` and `real_us` measure drawable acquisition. `cb_us`, `rc_us` and
`free_us` accumulate CPU time for command buffer commits, residency commits
and handle releases. Concurrent operations can overlap and counters may
straddle a tick boundary. `pending` and `peak` track outstanding timed
command buffers. Shader translation overlap is elapsed wall time, not a
measurement of time blocked on compilation.

## Metal 4 live command path (macOS 26+)

- **`HAYT_METAL4_CMD=1`** *(default `0`)*: Opts into the Metal 4 command
  submission path (`MTL4CommandQueue`, `MTL4CommandAllocator` ring,
  `MTL4CommandBuffer`, `MTL4ArgumentTable`, unified compute/blit/RT encoding,
  disjoint upload/blit barrier coalescing, and TBDR fragment-only render pass
  pipelining) on macOS 26+ Apple Silicon GPUs supporting `MTLGPUFamilyMetal4`.
  Automatically falls back to Metal 3 on older macOS or GPUs. Works with both
  Metal 3 and Metal 4 (`HAYT_METAL_MTL4_COMPILER=1`) pipeline archives and
  preserves `HAYT_FSR4=1` and `HAYT_METALFX_FG=1` via shared-event
  synchronization. When combined with `HAYT_METAL_GPU_TIMES=1..4`, uses
  pooled `MTL4CounterHeap` timestamp heaps feeding the same per-stage summary.
- **`HAYT_MTL4_TBDR_PIPE`** *(default `1`)*: Fragment-only `MTLFence`
  pipelining between consecutive render passes (`0` forces full render-stage
  waits).
- **`HAYT_MTL4_BLIT_COALESCE`** *(default `1`)*: Coalesces disjoint buffer
  and texture blit barriers (`0` disables, `1` uses 64×64 tile-rounded texture
  regions, `2` uses exact texture boxes).
- **`HAYT_MTL4_WAIT_SECS`** *(default `20`, range `6`–`60`)*: Bounded wait
  before tripping the Metal 4 halt breaker on a stalled ring slot. With queue
  recovery on, 24 s at least, so that a stalled queue is looked at first.
- **`HAYT_MTL4_FX`** *(default `1` when `HAYT_METAL4_CMD=1`)*: Encodes
  `MTL4FXTemporalScaler`, `MTL4FXSpatialScaler`, and
  `MTL4FXFrameInterpolator` inline on the Metal 4 command queue (eliminating
  cross-queue handoffs during upscaling and presentation, while keeping
  `HAYT_FSR4=1` on its shared-event Metal 3 bridge). Set `HAYT_MTL4_FX=0`
  to force the Metal 3 MetalFX fallback for A/B testing. Not measured on any Apple family yet.
- **`HAYT_MTL4_QUEUE_RECOVERY`** *(default `1` when `HAYT_METAL4_CMD=1`)*:
  Replaces a Metal 4 command queue (`mtl4_queue` or `mtl4_disp_queue`) with a
  fresh `MTL4CommandQueue` on the same device when macOS revokes it, hits
  repeated timeouts, or silently ignores submitted work while advancing fences
  (capped at 32 replacements before falling back to the halt breaker), and
  records a lightweight 64-entry GPU submission trail for fault diagnostics.
  Adapted from earlier GPL-3.0-or-later projects (see NOTICE). Set `0`
  to disable queue replacement and trail recording and keep the immediate halt
  breaker. A queue that sends no error and finishes nothing for 8 s, while the
  title or a submission waits for it, is tested; it is replaced if it answers
  nothing and a new queue does. While no queue gets anything done (a busy Mac),
  it is kept. Work already handed to a replaced queue that answered nothing is
  not run again; all later work goes to the new one. Stalls tested on Apple
  family 10 only, and only with made-up ones. Not measured on any Apple family
  yet.
- **`HAYT_MTL4_TEST_QUEUE_REPLACE`** *(default `0`, test-only)*: When set to
  a positive submission count `N`, forces a live `MTL4CommandQueue`
  replacement once `last_serial >= N` and probes the replacement queue.
- **Note on `HAYT_METAL_GPU_TIMES` with `HAYT_METAL4_CMD=1`:** Metal 4
  `MTL4CounterHeap` timestamps (`writeTimestampIntoHeap:`) drain prior GPU work
  in the command buffer; use `HAYT_METAL_GPU_TIMES=1..4` for pass attribution
  and leave it off (`0`) when benchmarking frame rate. For a minute after a
  GPU error the same marks are on by themselves (`bridge/metal/step-marks.h`,
  all Apple families), and a lost submission then says in the log which
  encoders the GPU came out of (`steps of the lost submission`).

---

## Phase 3A performance, sync, and streaming controls

All switches below are shader-cache-neutral (no retranslation required).

- **`HAYT_MTL4_CLAMP_BARRIER`** *(Apple family 9 default `1`, elsewhere `0`)*:
  Uses an intra-encoder `MTLStageDispatch` device barrier after a batch of
  clamped indirect compute arguments instead of closing and reopening the
  Metal 4 compute encoder. Verified offline on M4 Max (`tools/tests/clamp-barrier.sh`:
  `10.65 → 3.02 ms`, 79,684 dispatches exact), in 3v3 interleaved M4 Max
  downtown `FG=0` A/B runs (`36.24/36.00 → 36.40/36.27` fps, `-0.20 ms` mean
  GPU, `-0.63 ms` p99, `0` errors, `0` blinking), and under `FG=1` with
  spotless day/night real and interpolated captures.
- **Evaluated and dropped — GPU BC texture detiling:** Compute-shader detiling
  of 2D non-XOR BC mips was evaluated on M4 Max and removed after isolated
  `FG=1` A/B testing showed it caused crushed shadows, a `+1.2–1.5 ms` GPU
  regression, and `137–179 ms` streaming-burst spikes.
- **`HAYT_DRAIN_GPU`** *(default off)*: Set to `shared` or `1` to order split
  command buffers on `K_DRAIN` purely on the GPU with `MTLSharedEvent` when
  `HAYT_WAIT_FOR_CULL=0`. Kept opt-in because M4 Max Metal 4 A/B runs showed a
  `cpu_gap=0.5 ms` overhead and higher tail latency.
- **`HAYT_METAL_REVOKE_GUARD`** *(default `0`)*: When set to `1`, stops
  acquiring drawables and updating FPS/last-present counters after Metal
  explicitly revokes GPU access on a presentation buffer. Rejected submissions
  keep a separate four-message log budget so earlier faulted encoder notes are
  preserved.
- **`HAYT_NO_SPEED_DROP`** *(default `0`)*: Set to `1` to hold the title's
  texture-streaming speed threshold at `1e6` so distant/road textures are not
  demoted at high camera speeds (supported build only).
- **`HAYT_SPIN_FIXES`** *(default on)*: Low-contention patches for the
  title's critical section spin loop, job queue pop, and frame allocator
  (supported build only; each site byte-checked independently). `0` turns them
  off. Earlier GPU-bound M4 Max runs showed occasional skipped frames in one
  pass; not measured again.
- **`HAYT_SCRIPT_FIXES`** *(default on)*: Mends faults of the title's own
  scripts (missions, minigames, timers) by changing a few bytes of a script
  program as the title loads it (supported build only; a program whose bytes
  differ is left as it is and named once in the log). `0` turns all of them
  off, for a comparison.
- **`HAYT_LIGHTING_SPLIT`** *(default on)*: Records the
  lighting phase in up to four parts on separate threads, with
  `HAYT_LIGHTING_BOOST` and the `HAYT_SUBRENDER_LPT` job order (both on too).
  `0` turns each off. Not measured on any Apple chip with these defaults.
- **`HAYT_LAMP_SHADOWS`** *(default off)*: `<least>[/<ms>]` (for example `3`)
  dynamically scales how many lamps receive a fresh shadow map per frame
  against GPU frame time (supported build only; fades shadows smoothly when
  reduced).
- **`HAYT_FRAME_LEAD`** *(default off)*: `4`–`16` (for example `8`) delays
  frame start until just before the frame-rate limiter target so controller
  input is fresher without changing the present cadence (supported build only).

---

## Direct SSA to AIR (`HAYT_AIR_DIRECT`)

- **`HAYT_AIR_DIRECT`** *(default `0`, `affects_shader_cache: true`)*: Opts into
  the pure-Rust emitter that lowers Hayt's SSA IR directly to AIR 2.7 LLVM
  bitcode wrapped in a minimal `MTLB` v2.8 container (16-byte-aligned wrapped
  bitcode section for `gpuarchiver` compatibility) and embeds it inside the
  cached DXBC container as a `"HAIR"` envelope. Zero ABI bump (`HAYT_METAL_ABI`
  unchanged). When the Metal bridge sees `"HAIR"`, it calls
  `newLibraryWithData:` directly in parallel, bypassing `libmetalirconverter`
  and the global conversion lock; any shader using an unsupported opcode,
  binding layout, or Metal payload constraint falls back cleanly to
  `libmetalirconverter` with zero errors.
- **Stage coverage (M1–M4, Apple family 9 / M4 Max, 1440p RT, `FG=1`):**
  - Supports Tier-1/2/3 compute (`sample*`/`gather*`/`getDimensions`,
    `2d_array`/`3d`/cube textures, `simd_*`/`quad_*` ops, inline ray queries
    via `air.raytracing.*`), vertex (`SV_VertexID`/`SV_InstanceID` base
    subtraction, `SV_ClipDistance`), fragment (implicit-derivative sampling,
    `SV_Position.w` inversion, `SV_IsFrontFace` as `bool`/`i1`,
    `SV_Barycentrics`, `SV_Target` 4-component padding, `discard_fragment`,
    `depth_qualifier`, `air.atomic.fence` without `mem_threadgroup`), and mesh
    (triangle emission, integer vertex attrs, `SV_ClipDistance`, 32,768-byte
    payload guard).
  - Mirrors `HAYT_METAL_BOUNDS`: when `HAYT_METAL_BOUNDS=0` (default on Apple
    9/10), Direct-AIR omits redundant per-access `ptrtoint` + 2-block heap
    buffer bounds-check diamonds so large fragment shaders compile cleanly and
    fast without triggering backend CFG bloat. On Apple 7/8
    (`HAYT_METAL_BOUNDS=1`), bounds checks stay enabled using a single
    `CondBr` diamond per `rawBufferLoad` (clamping partial-straddle OOB lanes
    to the valid first lane and selecting zero) with full Direct-AIR coverage;
    `effective_shader_clean` also masks out `clean::JOIN` (`512`) under
    `HAYT_METAL_BOUNDS=1` to avoid an AGX LLVM backend crash when `JOIN` and
    `NEED` combine with per-load bounds diamonds (default `HAYT_METAL_BOUNDS=0`
    keeps `JOIN` enabled).
  - `HAYT_HAIR_ORDER` (`1` by default on Apple GPU family 7, `0` on Apple
    8+ where hardware 64-bit texture min/max is active, `HAYT_NATIVE_ATOMICS=1`;
    not measured on Apple 8 yet): replaces software
    lock loops for pixel-local 64-bit `umax`/`umin` atomics on 2D `RG32Uint`
    UAVs with TBDR `raster_order_group(0)` anchored at fragment `buffer(5)`
    and `air.fence_texture_2d` before read and after write. Non-pixel-local
    coordinates, `glc` returning atomics, compute stages, MSAA passes, and
    layered (`SV_RenderTargetArrayIndex`) pipelines fall back cleanly to
    software lock loops.
  - Emits standard LLVM VERSION=2 parameter attribute groups (`nounwind`,
    `convergent nounwind`, `nounwind memory(none)`,
    `nounwind memory(argmem: read)`, `convergent nounwind memory(argmem: read)`)
    and constant zero offset vectors (`zeroinitializer`).
- **M4 Max cold prewarm & verification (`--mode only`, 25,783 translated shaders):**
  - Direct-AIR `"HAIR"` coverage: **VS `1,783 / 2,192 (81.3%)`**,
    **PS `8,451 / 12,067 (70.0%)`**, **MS `5,069 / 8,765 (57.8%)`**,
    **CS `1,174 / 2,759 (42.6%)`** (**graphics `15,303 / 23,024 = 66.5%`**,
    **total `16,477 / 25,783 = 63.9%`**).
  - Cold prewarm wall time: **`289.5 s`** vs **`321.2 s`** baseline
    (`-31.7 s`, `-9.9%`); cache size `1,013 MB` (`shards_written=7`,
    `failures=0`); `direct AIR: ok=8196 fail=0 avg=30 µs` vs MSC
    `avg=127,921 µs` (`~4,264×` faster conversion stage).
  - Verification: `0 / 8,443` unique bitcode LLVM verifier errors, `12 / 12`
    live Apple Silicon GPU parity tests passing (`tools/tests/air-direct.sh`),
    `33 / 33` `sample_texture_2d_array_grad >= 10` fragment PSOs passing,
    `30 / 30` largest fragment PSOs passing, and `14 / 14` sampled/largest mesh
    PSOs passing.
  - Live downtown flyover (1440p RT, `FG=1`, `0` hitches, `0` GPU errors,
    `0` `XPC_ERROR_CONNECTION_INTERRUPTED`, `0` refused Direct-AIR pipelines):
    `gpu=28.5/28.8 ms` (`33.92` median FPS with `+105` live flight IR misses) vs
    compute-only `gpu=29.5/29.3 ms` (`34.97` median FPS). Remains opt-in (`0`)
    pending lean-binding and AGX optimization passes.



