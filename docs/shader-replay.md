# Shader and Metal pipeline record/replay

Record local shader compilation and Metal pipeline creation in a Windows
guest under CrossArchitecture Wine, FEX Wine, or Mast. Replay runs the same
compiler in an offline macOS or Windows probe. Pipeline replay uses the
regular Metal bridge for that runtime.

## Record

Set `HAYT_SHADER_CAPTURE` to a new absolute **guest** path in a writable
directory outside the checkout. The default is empty. For Wine, use a drive
mapped to the intended output directory. For Mast, choose a writable path in
the selected container. Pass the value through the normal launch profile or
environment. Use a fresh shader cache namespace when collecting compiler
attempts. The setting is independent of the shader cache key.

The first recorded call creates the requested file and a `.pso` sidecar.
Both paths must be new. Confirm `shader capture started` in the run log and
reject captures with `shader capture incomplete` warnings. Keep both files
from the same run. They contain private shader bytecode and should stay
outside version control.

The shader stream records one entry per actual compiler attempt, including
refusals, linked and fused variants, code edits, and retries with different
options. Shader cache hits and shader replacements that skip the compiler
produce no entries. The pipeline stream covers compute, graphics, mesh,
fused geometry and wire-overlay calls from the guest. It retains the kind
and cache flags sent to Metal, the inputs, status, and returned thread
dimensions. The streams share a monotonic clock and worker IDs. Each has
independent sequence numbers and can be empty. Serialization happens after
each measured call and adds overhead to the capture run.

Save the effective launch configuration with the trace, including settings
read directly by the host Metal process. In particular, keep
`HAYT_METAL_FWD_PROGRESS`, `HAYT_METAL_CONTENTION_RELIEF`, and
`HAYT_METAL_MTL4_FLEX_PSO` consistent. Retain the archive state separately
for comparisons involving cache-only requests.

## Replay

Build the probe with the same checkout, Rust toolchain and compiler
features used for recording. If the guest was built with shader diagnostics,
build the probe with `--features hayt-shader/diagnostics`.

```sh
cargo build --locked --release -p hayt-metal-bridge --example shader_probe
cargo build --locked --release -p hayt-metal-bridge --example shader_probe \
  --target arm64ec-pc-windows-msvc
cargo build --locked --release -p hayt-metal-bridge --example shader_probe \
  --target x86_64-pc-windows-gnullvm
```

Set `HAYT_GPU=metal` and match the captured compiler context, including
`HAYT_METAL_RT_TOP_REFIT` and any diagnostics loop-limit override. For
pipeline replay, use a separate host archive directory per run via
`HAYT_METAL_CACHE`, seeded from the same baseline if needed. Set the
captured Metal options in both the host environment and the guest where
applicable. Pass both files for combined replay, or omit the sidecar for
compiler-only replay.

```text
shader_probe 8 capture.bin
shader_probe timed capture.bin capture.bin.pso
```

- **macOS** runs `target/release/examples/shader_probe`. For pipeline replay,
  set `HAYT_METAL_DYLIB` to the built native `hayt_metal.dylib`.
- **Wine** runs the ARM64EC example with the installed Wine and a separate
  test prefix configured for the desired Wine translator. For pipeline
  replay, point host `WINEDLLPATH` at the bridge directory containing the
  stamped `aarch64-windows/hayt_metal.dll` and the matching
  `aarch64-unix/hayt_metal.so`. Use paths from that prefix's drive mapping,
  such as `Z:\…` where `Z:` maps to the host root.
- **Mast** runs the x86-64 example with `HAYT_MAST=1` in the guest and
  `MAST_BRIDGE_FOLDER` pointing at the installed compatible bridge set.
  Mount the trace directory with the Mast launcher and pass its mapped
  guest paths.

A worker count drains jobs in recorded start order without delays. `timed`
recreates the recorded workers and start offsets. A delayed call starts
as soon as its worker becomes available. Subtract the recorded start from
the replay start to measure lag in a timed run. Use the host's process
metrics to collect peak physical footprint and peak RSS separately.

`REPLAY` rows contain the sequence, recorded worker, start and duration
(ns), legacy native flag (clear for guest captures), replay worker, start
and wall time (ns), thread CPU time (ns or `-` if unavailable), kind,
result, input identifier, complete output digest and match flag. `PIPE`
rows report sequence, recorded worker, start and duration (ns), original
kind, replay worker, start and duration (ns), recorded status, conversion
and build times (µs), then replay status, corresponding times and match
flag. A mismatch in a shader digest, pipeline status, or successful
thread dimensions fails the run.

Only replay trusted local captures. The reader checks compiler identity,
implicit context, versions, sequence continuity, pipeline checksums and
partial records. Pairing and completeness rely on keeping both files
from the same completed run. Replay passes the recorded pipeline inputs
directly to Metal and releases each successful PSO. The comparison covers
compiler output and pipeline creation.
