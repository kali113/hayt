# Architecture

```
 user's files (outside repo)             Hayt
 ───────────────────────────             ─────────────────────────────────────────
 game assets ──────────────────────────► hayt-pipeline + hayt-game
                                         (hayt-formats, hayt-shader)
                                                    │
                                                    ▼
                                         cache_dir: converted data
                                                    │
 game executable ─► hayt-loader ────► title code (native x86-64 / ARM64EC)
                    prepare, map, bind      │ imports
                                            ▼
                                         hayt-hle ── host Windows (shared APIs)
                                            │ D3D12.X
                                            ▼
                                         hayt-gpu ─► hayt-metal-bridge / hayt-mast-bridge
                                            │             │ (BridgeConfig ABI 42)
                                            ▼             ▼
                                         hayt-shader  bridge/metal/ (Metal 3 / Metal 4)
                                         (Direct-AIR 2.7: MTLB / HAIR)
                                            │
                                            ▼
                                         cache_dir
```

See [Metal frame generation presentation](metal/PRESENTATION.md) for drawable
acquisition, queue ordering, and composition texture ownership.

Shaders are translated when the title creates a pipeline, from the bytes it
passes, wherever it loaded them from (executable, archive, memory).
Converting them ahead of time from files (`hayt translate --cache`) is
only a warm-up: it fills the same cache, under the same key. With
`--pipelines` it also makes the host pipelines of the title's shader pack
into the pipeline library, from the creation streams the engine would pass
(`hayt-game` builds them, `hayt-gpu` reads them as it reads the
title's), so a run finds them under the names it gives them itself.

## Crates

| Crate | Role |
|-------|------|
| `hayt-core` | typed `run_config` resolver, `HardwarePolicy`, asset-policy guard, logging, platform helpers |
| `hayt-pe` | read-only PE32+ and import-library analysis |
| `hayt-loader` | prepare, map, bind and start the title image |
| `hayt-hle` | console API implementations, host pass-through policy |
| `hayt-audio` | audio mixing, spatial audio pacing, and DSP helpers |
| `hayt-input` | controller, keyboard/mouse, and DualSense input handling |
| `hayt-gpu` | D3D12.X objects, command lists, shader cache, and GPU memory → Metal bridge |
| `hayt-metal-proto` | shared `#[repr(C)]` bridge protocol & `BridgeConfig` ABI 42 |
| `hayt-metal-bridge` | guest-side bridge transport (Wine Unix call / Mast in-process direct call) |
| `hayt-mast-bridge` | native ARM64 MBI helper bridge (`libhayt_native_mast.dylib`) for Mast Framework |
| `hayt-shader` | Xbox shader containers → SSA → Direct-AIR 2.7 (`MTLB` / `HAIR`) compiler |
| `hayt-formats` | GPU texture layouts (sizes, tiling, detiling), BCPack, audio codecs |
| `hayt-deflate` | fast zlib/deflate decompression helpers |
| `hayt-pipeline` | converter trait, content-addressed cache |
| `hayt-game` | build identities, hooks and formats |
| `hayt-replay` | frame capture/replay tooling |
| `hayt-ultrawide` | ultrawide aspect-ratio and UI layout patching |
| `apps/hayt` | guest runtime (`hayt-rt.exe`) |
| `apps/hayt-cli` | native macOS host CLI (`hayt`: `run`, `config`, `prewarm`, `install`, `doctor`, `bench`, `test`) |
| `apps/launcher` | SwiftUI launcher (`Hayt.app`) |
| `xtask` | asset-policy check, git hooks |
| `tests/fixtures/hle-probe` | a stand-in "title" (our own code) for loader tests |

Everything except `hayt-game` is platform-level and can be tested with
any Xbox Series title.

## Import resolution

For every `dll!function` the title imports, in order:

1. our implementation in `hayt-hle::modules` (always wins);
2. the host's own function, if `HostPolicy` allows that DLL;
3. an export of a DLL the title ships beside its executable, mapped like
   the executable (only DLLs neither of the above serves);
4. a generated stub that names the import when called (`--unimplemented
   trap` breaks into the debugger and aborts; `zero` logs once and returns 0).

`LoadLibrary*` of a console-only DLL we implement (e.g. `xgameruntime.dll`)
returns a pseudo handle; `GetProcAddress` on it finds our functions.
`LoadLibrary*` of a title DLL returns its mapped image, mapping it first if
nothing imports it. By name, as by import, a title gets only host DLLs
`HostPolicy` passes through, and `GetProcAddress` on one returns our
override where import binding would.
`QueryApiImpl` hands out our runtime objects by provider and interface id
(`hayt-hle::modules::xgameruntime` lists the areas); online areas answer
as an offline console. Game saves are files under `HAYT_DATA_DIR`.

Title storage is a drive on the console, and titles build paths on that.
`hayt-hle::modules::files` binds every path-taking title import
(kernel32 and the C/C++ runtime) and rewrites paths on a virtual drive to
the host folder behind it; persistent local storage is one such drive over
a folder under `HAYT_DATA_DIR`. Other paths reach the host unchanged.

An exe's code reaches its static TLS as slot 0; mapped as a DLL it gets
another slot, so the loader redirects those loads (`hayt-loader::tls`).
`hayt run --execute` installs a crash reporter that names faults as
`module+rva` and unwinds the faulting thread's stack
(`hayt-loader::crash`).

`hayt census` shows this classification without running anything (it
does not map title DLLs; `hayt run` without `--execute` does).

## Shaders

`hayt_shader::ir::build` turns a native program into SSA, one
instruction per machine instruction. `hayt_shader::structure` then
removes EXEC: lane masks become per-lane booleans, wave-wide mask tests
become per-lane branches, and vector instructions keep a guard only where
a lane can reach them with its EXEC bit clear. `hayt_shader::range::build`
runs both, again where a bound on the index of a register-relative move
(`v_movrel*`) is proven on the per-lane form, so the move names only the
registers it can reach. `hayt_shader::resource`
traces each descriptor and scalar memory address to the root parameter it
comes from (table, heap, root descriptor or constant). A descriptor a
waterfall loop reads from the first lane (`v_readfirstlane_b32`) is traced
to the per-lane load or choice that gives each lane its own (a mask's
`v_cndmask_b32`, or an if/else whose arms each set it: traced on the paths
the lanes take, from structurisation), and accessed with a non-uniform heap
index in one pass. `hayt translate`
runs every shader it finds (containers and the title's shader databases) through these and
lists what they cannot handle yet.
