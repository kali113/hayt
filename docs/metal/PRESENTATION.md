# Metal 4 frame generation presentation

Frame generation can produce two pictures per rendered frame. The layer has a finite drawable pool. Even if the producer submits its work first, waiting for either drawable on the render submit worker delays unrelated GPU submissions and can leave the next frame waiting for a display refresh.

## Queues and ordering

1. Before taking the GPU submit lock, reserve one of two slots. Each slot holds a generated and a rendered picture in private textures matching the layer's dimensions and pixel format. A full pool permits a bounded wait, then skips the submission. Switching to inline presentation here could overtake an older pair.
2. The existing shared events and handoff gate order rendering and interpolation before composition on the Metal 4 display queue. The same shaders apply scaling, HUD blending and HDR encoding to the private textures. Composition feedback releases each picture to the serial presentation worker.
3. The worker takes one drawable at a time, generated picture first, after the corresponding composition succeeds. Keep `nextDrawable` outside both the submit lock and the presenter state lock. The layer can withhold drawables while the window is covered.
4. On the dedicated Metal 4 copy queue, call `waitForDrawable`, commit the render pass, call `signalDrawable` once, then request presentation. The wait orders GPU writes against the display's previous use of the surface. Only the composition texture is sampled. The drawable is a render attachment and can remain framebuffer-only. The rendered picture uses the existing minimum duration only when the generated picture was submitted.

See Apple's [drawable lifetime guidance](https://developer.apple.com/library/archive/documentation/3DDrawing/Conceptual/MTLBestPracticesGuide/Drawables.html) and [Metal 4 submission example](https://developer.apple.com/documentation/metal/drawing-a-triangle-with-metal-4).

## Ownership

The display queue's event protects the inputs through composition. The final copy still needs the outputs. A per-slot dispatch group accounts for the producer, the presentation worker and each submitted GPU operation. Keep the group nonempty while either CPU participant can register more GPU work. Recycle the pair only after the last user leaves, or a subsequent frame can overwrite a picture while the GPU reads it.

Each copy uses the layer and slot residency sets. Its feedback handler retains the drawable, command buffer, allocator and argument table through execution. Presentation requests and worker completion do not establish GPU completion.

## Surface changes and recovery

Window, focus, visibility, fullscreen, geometry, HDR and queue changes invalidate queued work by advancing an epoch. Check the epoch again after drawable acquisition and serialize the last check and submission with invalidation. Discard stale work without releasing resources still in flight. An inline submission must wait for already committed copies on the other queue to retire.

A covered or minimized window suspends new drawable requests. A visibility notification refreshes the surface on the main thread. A prolonged slot wait cancels pending work and permits fresh submissions as slots retire. A missing or mismatched drawable triggers surface re-evaluation. Allocation, encoding or final-copy failures and a composition timeout disable deferred presentation for the session. Device and queue faults remain subject to the bridge's recovery policy.

## Selection and cost

The presenter activates automatically with Metal 4 frame generation on a stable, display-synced fixed-refresh layer with a known window, drawable timeouts and a supported SDR or packed HDR format. Metal 3, variable refresh, transaction-based presentation, frame replay, frame-level diagnostics, and the deferred-submit mode retain the inline path. Spaced pairs (`HAYT_METALFX_FG_SPACING`) use the presenter on variable-refresh displays too, unless `HAYT_METAL_DRAWABLE_AHEAD=0`. The presenter leaves layer opacity and display routing to the host.

Budget four full-size color textures plus allocation overhead and one full-surface render pass per presented picture. Queued pictures can add latency. The two slots bound memory and outstanding work.

## Without frame generation

`HAYT_METAL_DRAWABLE_AHEAD` (on unless `0`) keeps `nextDrawable` off the presenting thread with frame generation off. `drawable-ahead.h` has the rules, `drawable-ahead-show.h` the work.

- One thread only fetches. It asks for the next drawable as soon as the last one is taken.
- A drawable that is there is drawn into directly: no private picture and no copy.
- If there is none, the frame goes into a slot's picture (one color texture, made on first need, given back after 600 direct frames). A second thread copies it once the GPU is done with it and a drawable has come. The slots, the copy and the epochs are those of the pairs.
- Frames are presented in order. A direct frame's `present` waits while an older copy is on the GPU.
- Nothing queues up. There is one such picture frame at a time, none while a finished frame still waits for the display, and a newer finished frame drops an older one that has no drawable. Without this rule a title at about the display's rate got one refresh of extra delay in the synthetic test. A title ahead of the display therefore waits for a drawable, as it did in `nextDrawable`.

`tools/tests/drawable-ahead.sh` compares it with the former path on a made-up display. Real delay and pacing are not measured yet.
