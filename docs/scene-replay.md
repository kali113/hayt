# A scene captured in play and run again without the title

Two consecutive frames of the native Metal path are written down while the title runs, with everything they read, and
run again in seconds without the title, Wine or a window: through the real bridge, as often as asked, and through two
builds of it in turns. So a change of the bridge is measured on a real scene without anyone playing.

Recorder: `bridge/metal/scene-capture.h` (format: `scene-format.h`). Replay: `tools/macos/scene-replay.sh`
(`tools/metal/scene-replay/main.m`). Test: `tools/tests/scene-replay.sh`. For the older recorder at the D3D12 boundary
see [Recording a frame](replay.md).

## Capturing

- **F8** (fn+F8 where the keys are set to brightness and sound): this scene, now. It takes the oldest capture's place
  when there is no room.
- **By itself**, at most three times a run: when the world has been drawn for ten seconds with no pipeline made or
  waiting, then not again for five minutes, and only while there is room. It never removes a capture.

The title stands still meanwhile, some seconds; the log says for how long. Captures lie in
`~/Library/Application Support/Hayt-captures/<date>-<time>` (readable by the user alone), at most 20 GiB each and
48 GiB together, and are not made with less than 45 GiB free on the disk. A capture holds the title's data: it stays on
the Mac and out of any source tree. To be rid of them, delete the folder. `HAYT_SCENE_CAPTURE=0` turns the recorder off,
`HAYT_SCENE_CAPTURE_DIR` names another folder, `HAYT_SCENE_CAPTURE_AT=<first>:<count>[:<every>]` captures submissions by
number and `p<n>` presses the key at present n (tests).

Between captures the recorder keeps a list of the live handles, the arguments of samplers, depth states and pipelines,
and each pipeline's program once in a file without a name that ends with the process. That adds about 5 us to a wrap of
70 to 80 (M5 Pro).

## Running one again

    sh tools/macos/scene-replay.sh last                              # this checkout's build
    sh tools/macos/scene-replay.sh last --against ../other/target/metal-arm64
    sh tools/macos/scene-replay.sh last --against target/metal-arm64 --set-against HAYT_METAL_SERIAL_COMPUTE=pipeline

| option | meaning |
| --- | --- |
| `--bridge`, `--against` | the builds A and B: a `hayt_metal.dylib` or the folder `build-metal-bridge.sh` wrote |
| `--loops N` | runs of each (20), in turns AB, BA |
| `--set NAME=V`, `--set-against NAME=V` | a switch of A or of B over the ones the title ran with |
| `--shaders DIR`, `--shaders-against DIR` | programs to take in place of the captured ones: `<hash>.bin` |
| `--programs DIR` | writes the captured programs there under those names |
| `--kinds` | also the bridge's own times by encoder, pass size and pipeline (`HAYT_METAL_GPU_TIMES=1`); give it loops for more than five seconds |
| `--png FILE` | the last picture |
| `--info` | what the capture is, without a GPU |

It says for each frame the GPU time as captured, of A and of B (middle, 10% to 90%), the middle of the pairs' differences
with its uncertainty, and the submissions that differ most; whether each picture is the captured one; and whether memory
at the end holds what it held in play. Not while the title runs, and it needs the memory the title's GPU work needs.

## How it works

**The cut** is at the library's own entries: the word streams of `submit`, and the objects they name. A build with other
encoders, barriers, pass merging or ray builds gets the same words.

**Nothing is relocated.** Streams, view heaps, argument data and page tables hold GPU addresses and resource ids. The
driver gives an allocation the lowest hole it fits and a texture, sampler or ray structure the lowest free id. So the
replay fills the holes below each object with address space, makes it, and it has the address it had; the same with ids.
An object that does not get its own stops the replay. Handles are pointers and are exchanged in the streams.

**Contents are plain bytes.** A compute pass reads and writes private memory by address, so compressed targets, depth,
multisampled and block textures and ray structures are copied as they are: a structure is not built again from inputs
that are long gone. (A ray structure's bytes work only at their old address, a texture's anywhere.)

**What the processor writes between submissions** is found by the GPU: it hashes every shared page ahead of each
submission and behind it, at about 200 GB/s. A page that changed while the submission ran is the GPU's or the
processor's work; it is kept, and a replay leaves out what its own GPU wrote just the same.

**Memory shown twice** (overlapping wraps, sections mapped at two addresses, pool memory shown in the title's) is one
memory in the replay. Which memory a wrap shows is asked when it is made: its address may belong to other memory later,
while the wrap still shows the old.

## What can be compared

- Two builds of the bridge (an older ABI too; a command it does not know is left out, and it says so), or one build with
  a switch changed: encoders, barriers, pass merging, tiles, clamps, indirect commands, upscalers, ray build and refit
  strategy, the Metal pipeline options.
- Other programs for the same pipelines with `--shaders`, if they bind alike.

What cannot:

- The Rust side: what goes into a stream, descriptor syncs, which ray structures are built, processor time, pipelines
  missing at a first visit, and how submissions overlap in time. They run one at a time, as in the capture.
- Translator changes directly: the programs in a capture are already Metal libraries. Translate the same containers with
  both builds and hand the second over by the first one's hash.
- The present: drawing to the window, frame generation there, pacing.
- The upscaler's first picture: its history is the bridge's own and not in the capture. Its time is right, and two builds
  are compared with histories grown alike.
- Another macOS or chip than the capture's: addresses, ids and layouts are the driver's. The replay warns.

Fresh ray structures come out with their nodes in another order from run to run; that is Metal's builder, in play too. They
are counted apart.

## Measured

On an M5 Pro, 24 GB, macOS 27.3, Metal 4, made-up frames (`tools/tests/scene-replay.sh`): the same pictures, pages,
textures and refitted structures bit for bit; GPU time within 1 to 3% of the frame as captured; a build against itself
-0.007 ms (+/- 0.017) over three frames of 3.6 ms; a build made 1 ms slower +1.004 ms (+/- 0.017). 5.4 GiB of contents
took 2.1 s to write (3.8 GiB on disk) and 0.02 s for each later look, loading took 0.8 s and putting memory back 0.03 s
a run.
