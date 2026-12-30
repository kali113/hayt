# Halves apart (`HAYT_HALVES_LOCAL_FOR`)

An A/B branch: **on here by default, for 21 compute programs. Faster, less exact.** It is not part of any all-in-one
branch.

The console runs these programs in waves of 64 lanes. Apple GPUs run at most 32 lanes together, so Hayt splits each
wave into two halves. Normally a value that one half needs from the other is handed over through shared memory, and both
halves wait for each other there; often every lane also walks through code it would have skipped. For the listed
programs this switch leaves that out: each half runs as a wave of its own and answers such reads from its own 32 lanes.
Where the two halves would have decided differently, the result is not the console's.

| Setting | Effect |
| --- | --- |
| unset | the built-in 21 programs, or the list in the title profile's `[shaders]` (`halves_local_for`) |
| `HAYT_HALVES_LOCAL_FOR=` (empty) or `=0` | off: every program exact as before |
| `HAYT_HALVES_LOCAL_FOR=<hash>[,<hash>]` | only these programs (16 hex digits each); a wrong entry turns it off |
| `HAYT_HALVES_LOCAL_FOR=1` | every such program: for measuring only, it brings back the faults listed below |

It needs `HAYT_HALVES_LOCAL=1` (the default). For a listed program it turns off what `HAYT_HALVES_EXCHANGE`,
`HAYT_HALVES_WALK`, `HAYT_HALVES_WHOLE_WAVE`, `HAYT_HALVES_GROUP_SKIP` and `HAYT_HALVES_FAST_FIRST` do. The barriers of
`HAYT_HALVES_ORDER` (writable-image order) and `HAYT_HALVES_LDS_ROUNDS` stay. The shader cache keys on it per program: a
change translates only the programs whose setting changed, and both versions stay cached.

## Is it worth it? A person decides

**No AI model should judge the pictures.** It is recommended that a person compares the picture with the switch on and
off, in the same place and in motion, and decides whether the speed is worth the accuracy. Look at sun shadows in
daylight, hair, and trees. **If shadows, hair or trees flicker, turn it off.**

Speed: 3.4 to 2.0 ms of GPU time a frame, on an M5 (Apple family 10) only, standing still. That figure comes from an
earlier GPL-3.0-or-later project (see NOTICE) and **was for an earlier list of 27 programs**, six of which are no longer
in it. There the barriers of `HAYT_HALVES_ORDER` were off too. This list of 21 has not been measured with Hayt, on any
Apple family.

## The programs

Names are given only where the source of the list or Hayt's own code has them. The last column is what follows from the
program's job, not something seen in a picture.

| Program | Name | What it does | What may get less exact |
| --- | --- | --- | --- |
| `0a5d4f9047b3dce4` | name not known | Not known | Any value one half needs from the other; which effect shows it is not known |
| `11eeb27c2d15980d` | name not known | Not known | Any value one half needs from the other; which effect shows it is not known |
| `136986812880cead` | name not known | Not known | Any value one half needs from the other; which effect shows it is not known |
| `17af15c4015cb4b6` | name not known | Not known | Any value one half needs from the other; which effect shows it is not known. An earlier offline comparison could not judge it: it writes nothing on made-up inputs |
| `191ecaed66eea3b1` | `CS_ShadowRenderTiled*`, Cascades | How much sun reaches each rendered pixel, for one kind of screen tile; writes the sun's shadow mask | The sun's shadows: edges, noise or flicker |
| `2809db6c31de483d` | name not known | Not known | Any value one half needs from the other; which effect shows it is not known |
| `2cc4c197ee29e291` | name not known | Not known | Any value one half needs from the other; which effect shows it is not known |
| `2cfa4a6ad9ef005a` | name not known | Not known | Any value one half needs from the other; which effect shows it is not known |
| `31d703207b51549a` | `CS_ShadowRenderTiled*`, MiscAlpha | How much sun reaches each rendered pixel, for one kind of screen tile; writes the sun's shadow mask | The sun's shadows: edges, noise or flicker |
| `55679a0547649d0b` | name not known | Not known | Any value one half needs from the other; which effect shows it is not known. An earlier offline comparison could not judge it: it writes nothing on made-up inputs |
| `65de113e23fa4fdd` | `CS_ShadowRenderTiled*`, Misc | How much sun reaches each rendered pixel, for one kind of screen tile; writes the sun's shadow mask | The sun's shadows: edges, noise or flicker |
| `7168dd781ca7efb9` | name not known | Not known | Any value one half needs from the other; which effect shows it is not known. It is also one of the programs `HAYT_HALVES_WHOLE_WAVE_LDS` lists for their shared group memory; that order goes with the hand-overs, so one half may read group memory before the other has written it |
| `71883e40620a567a` | `CS_TemporalResolve2_Opaque_FrameStatistics` | By its name, the temporal resolve of opaque surfaces and the frame's statistics | By its name, the resolved picture and values taken over the frame. An earlier offline comparison could not judge it: its results differ from run to run already |
| `7b2c3c1db2298f44` | name not known | Not known | Any value one half needs from the other; which effect shows it is not known |
| `804b342cb4b9d1e9` | `CS_ShadowRenderTiled*`, MiscCB | How much sun reaches each rendered pixel, for one kind of screen tile; writes the sun's shadow mask | The sun's shadows: edges, noise or flicker |
| `a53a7977fe762268` | name not known | Not known | Any value one half needs from the other; which effect shows it is not known |
| `ab5455fc6abb804f` | `CS_ShadowRenderTiled*`, CascadesAlpha | How much sun reaches each rendered pixel, for one kind of screen tile; writes the sun's shadow mask | The sun's shadows: edges, noise or flicker |
| `b7953a05b189dfc1` | name not known | Not known | Any value one half needs from the other; which effect shows it is not known |
| `bad01f53f53248e5` | name not known | Not known | Any value one half needs from the other; which effect shows it is not known. An earlier offline comparison could not judge it: its results differ from run to run already |
| `c4183d3cbee28e8e` | name not known | Not known | Any value one half needs from the other; which effect shows it is not known |
| `fdd56d97a806bcca` | name not known | Not known | Any value one half needs from the other; which effect shows it is not known |

## Left out on purpose

- `2f03a2df10503cef` (`CS_DepthProcessingHBO`): one lane writes a 16x16 tile's depth range for the whole wave. Apart, a
  tile with only sky in its upper 8 rows lost its sun: dark, flickering blocks at roof edges and tree tops.
- `d3e5b737ea7cc150` (`CS_ClusterLightsWorldSpace`), `0c028454b58543f0` (`CS_ShadowUnifiedClearRaster`),
  `51e19585b4753814` (`CS_MotionBlurDownSampleWithVBD`), `2da4beb386509b77` (`CS_AlphTransmissionPrefilterMip`) and
  `5c6224a6bc3a4066` (`CS_AlphaTransmissionDepthTileGenerationMip1`): the same fault, found by reading their code.
- `be6ce5d849d51127` and `922e1d0ee1e19a85`: suspected of flickering tree shadows in sunlight.
