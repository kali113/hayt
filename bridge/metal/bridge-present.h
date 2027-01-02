// Part of Hayt's ARM64 Metal bridge (bridge-present.h); included in order by bridge.m.
#pragma once
#include "env-switch.h"
static NTSTATUS panel(void *p)
{
    struct panel_args *a = p;
    a->ok = 0;
    @autoreleasepool {
        if (a->op == 0 && a->slot < PANELS && device && a->width && a->height && a->pixels && a->pitch >= a->width * 4) {
            MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                         width:a->width height:a->height mipmapped:NO];
            d.usage = MTLTextureUsageShaderRead;
            d.storageMode = MTLStorageModeShared;
            // A new texture for a changed picture: a present still on its way keeps the one before.
            id<MTLTexture> t = [device newTextureWithDescriptor:d];
            if (!t) return 0;
            [t replaceRegion:MTLRegionMake2D(0, 0, a->width, a->height) mipmapLevel:0
                   withBytes:(const void *)(uintptr_t)a->pixels bytesPerRow:a->pitch];
            make_resident(t);
            id<MTLTexture> old_panel = nil;
            os_unfair_lock_lock(&panel_lock);
            old_panel = panel_tex[a->slot];
            if (!old_panel) panels_shown++;
            panel_tex[a->slot] = t;
            panel_place[a->slot] = a->place;
            panel_inset[a->slot] = a->inset;
            os_unfair_lock_unlock(&panel_lock);
            if (old_panel) defer_unresident(old_panel);
            a->ok = 1;
        } else if (a->op == 1 && a->slot < PANELS) {
            id<MTLTexture> old_panel = nil;
            os_unfair_lock_lock(&panel_lock);
            old_panel = panel_tex[a->slot];
            if (old_panel) panels_shown--;
            panel_tex[a->slot] = nil;
            os_unfair_lock_unlock(&panel_lock);
            if (old_panel) defer_unresident(old_panel);
            a->ok = 1;
        } else if (a->op == 2 && a->slot == 0) {
            mfx_fg_init();
            int want = a->value == 2 ? (mfx_fg_env != 0) : (a->value != 0);
            int fg_avail = mfx_fg_ok || mfx_redstone_ok;
            pthread_mutex_lock(&submit_lock);
            int was = mfx_fg_enabled || mfx_redstone_enabled;
            int next_rs = (want && mfx_redstone_ok) ? 1 : 0;
            int next_mfx = (want && (next_rs || mfx_fg_ok)) ? 1 : 0;
            mfx_redstone_enabled = next_rs;
            mfx_fg_enabled = next_mfx;
            int now_on = mfx_fg_enabled || mfx_redstone_enabled;
            if (was != now_on) {
                fg_present_stop(NO);
                // A history starts over; turned off, the snapshots of the frame in hand are not used.
                atomic_store_explicit(&fg_snap_valid, 0, memory_order_release);
                atomic_store_explicit(&fg_prev_ready, 0, memory_order_release);
                atomic_store_explicit(&fg_pass_ready, 0, memory_order_release);
                fg_need_reset = 1;
                rs_need_history_reset = 1;
                rs_work_prev_valid = 0;
                fg_drop_projection();
                if (!now_on) {
                    mtl4_fg_project_release();
                    fg_project_release();
                    hud_note_rs_building(0);
                }
                fprintf(stderr, "hayt_metal: %s frame generation %s (the settings)\n",
                        (now_on ? next_rs : (mfx_fg_env == 2)) ? "AMD Redstone" : "MetalFX",
                        now_on ? "on" : "off");
            }
            pthread_mutex_unlock(&submit_lock);
            a->value = now_on ? (next_rs ? 2 : 1) : 0;
            a->ok = fg_avail;
        } else if (a->op == 2 && a->slot == 1) {
            fps_overlay_set(a->value == 2 ? fps_overlay_env() : a->value != 0);
            a->value = fps_overlay_enabled();
            a->ok = 1;
        } else if (a->op == 2 && a->slot == 2) {
            present_filter_mode = a->value >= 3 ? present_filter_env() : (int)a->value;
            a->value = present_filter_mode;
            a->ok = 1;
        } else if (a->op == 2 && a->slot == 3) {
            fg_clean_on = a->value >= 2 ? fg_clean_env() : a->value != 0;
            a->value = fg_clean_on;
            a->ok = 1;
        }
    }
    return 0;
}

// Draw panels over the picture using the counter's vertex program to position them.
static void draw_panels(id<MTLRenderCommandEncoder> encoder, MTLViewport viewport)
{
    if (!panel_pipeline) return;
    id<MTLTexture> snap[PANELS];
    u64 pplace[PANELS], pinset[PANELS];
    int shown = 0;
    os_unfair_lock_lock(&panel_lock);
    shown = panels_shown;
    if (shown) {
        for (int i = 0; i < PANELS; i++) {
            snap[i] = panel_tex[i];
            pplace[i] = panel_place[i];
            pinset[i] = panel_inset[i];
        }
    }
    os_unfair_lock_unlock(&panel_lock);
    if (!shown && !rt_view_tex) return;
    for (int i = 0; i <= PANELS; i++) {
        // After the panels, the structure view's map: top left, 16 pixels in.
        id<MTLTexture> t = i < PANELS ? (shown ? snap[i] : nil) : rt_view_tex;
        if (!t) continue;
        float tw = (float)viewport.width, th = (float)viewport.height, w = (float)t.width, h = (float)t.height;
        float inset = i < PANELS ? (float)pinset[i] : 16.0f;
        struct fps_hud_uniform u;
        memset(&u, 0, sizeof u);
        u64 place = i < PANELS ? pplace[i] : 1;
        u.rect[0] = place == 1 ? inset : floorf((tw - w) * 0.5f);
        u.rect[1] = place == 0 ? floorf((th - h) * 0.5f) : inset;
        u.rect[2] = w;
        u.rect[3] = h;
        u.inv_target[0] = tw > 0.0f ? 1.0f / tw : 0.0f;
        u.inv_target[1] = th > 0.0f ? 1.0f / th : 0.0f;
        [encoder setRenderPipelineState:panel_pipeline];
        [encoder setVertexBytes:&u length:sizeof u atIndex:0];
        [encoder setFragmentTexture:t atIndex:0];
        [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
    }
}

// The frame-rate overlay of the last real frame, for the interpolated one.
static struct fps_hud_uniform fg_hud_last;
static int fg_hud_saved;

// mac: HAYT_METAL_FRAME_LEVELS=1, a measure: each presented frame's picture (the title's plane, without the
// counter or panels) is drawn at 320x180 and read back; its mean grey level (0 to 255, x10) and its count of pixels
// at 250 or over (a lamp's bloom) go to the log, 60 frames a line:
//   hayt_metal: frame levels t=<unix s of the line> n=60 m=<mean,...> w=<white,...>
// so flashing can be counted from the game's own frames whatever is in front of the window. With
// HAYT_METAL_FRAME_SHOTS=<folder> every 250th of those small pictures is also written there (levels-<n>.ppm).
enum { LV_W = 320, LV_H = 180, LV_RING = 4, LV_LINE = 60 };
static id<MTLTexture> lv_tex[LV_RING];
static id<MTLBuffer> lv_buf[LV_RING];
static u64 lv_next;
static os_unfair_lock lv_lock = OS_UNFAIR_LOCK_INIT;
static unsigned lv_mean[LV_LINE], lv_white[LV_LINE];
static u64 lv_done;

// mac: HAYT_METAL_FRAME_SHOTS_AT=<unix s>:<seconds>[,...] (with HAYT_METAL_FRAME_SHOTS): every small picture
// presented inside one of those windows is written too, so local flicker (shadows, light edges) can be counted from
// The title's own frames whatever window is in front. Up to 8 windows.
static int lv_shot_window(long now)
{
    static long from[8], len[8];
    static int count = -1;
    if (count < 0) {
        count = 0;
        const char *e = getenv("HAYT_METAL_FRAME_SHOTS_AT");
        while (e && *e && count < 8) {
            char *end;
            long t = strtol(e, &end, 10);
            if (end == e || *end != ':') break;
            long s = strtol(end + 1, &end, 10);
            from[count] = t; len[count] = s; count++;
            if (*end != ',') break;
            e = end + 1;
        }
    }
    for (int i = 0; i < count; i++)
        if (now >= from[i] && now < from[i] + len[i]) return 1;
    return 0;
}

static int frame_levels_on(void)
{
    static int on = -1;
    if (on < 0) { const char *e = getenv("HAYT_METAL_FRAME_LEVELS"); on = e && e[0] ? atoi(e) : 0; if (on < 0) on = 0; }
    return on;
}

// HAYT_METAL_FRAME_LEVELS=2: also, per frame, the draws of each render pipeline and the dispatches of each compute
// pipeline (by the handle the layer logs as "metal: render/compute pipeline made"), counted as encoded under the submit
// lock; every 60 frames, one line for each pipeline whose count on even frames and on odd frames differs (by 2 or more
// and a fifth of the larger):
//   hayt_metal: frame pipes from=<frame> <handle>=<count,...>
// on the frame numbering of the level lines (from=), so a pass that runs on one frame of two shows against the bloom.
// Blits are counted too, by their destination with a tag in the low bits: 1 buffer copy, 2 fill, 3 upload (to the
// texture), 4 texture copy (to the texture), 5 download (from the texture), 6 UAV clear.
enum { FP_SLOTS = 8192 };
static struct { u64 h; uint16_t c[LV_LINE]; } fp[FP_SLOTS];
static unsigned fp_col;
static u64 fp_rp;
static void fp_count(u64 h)
{
    if (!h) return;
    unsigned at = (unsigned)((h >> 4) * 0x9E3779B1u) & (FP_SLOTS - 1);
    for (int j = 0; j < FP_SLOTS; j++, at = (at + 1) & (FP_SLOTS - 1)) {
        if (fp[at].h == h) { if (fp[at].c[fp_col] < 65535) fp[at].c[fp_col]++; return; }
        if (!fp[at].h) { fp[at].h = h; fp[at].c[fp_col] = 1; return; }
    }
}
// Each render pipeline's instances (or a mesh draw's threadgroups) are summed too, under the handle with 7 in its low bits
// (capped at 65535 a frame); indirect draws add nothing there (their counts are on the GPU).
static void fp_add(u64 h, u64 n)
{
    if (!h || !n) return;
    h |= 7;
    unsigned at = (unsigned)((h >> 4) * 0x9E3779B1u) & (FP_SLOTS - 1);
    for (int j = 0; j < FP_SLOTS; j++, at = (at + 1) & (FP_SLOTS - 1)) {
        if (fp[at].h == h || !fp[at].h) {
            fp[at].h = h;
            u64 v = fp[at].c[fp_col] + n;
            fp[at].c[fp_col] = v > 65535 ? 65535 : (uint16_t)v;
            return;
        }
    }
}
#define FP_COUNT(h) do { if (frame_levels_on() == 2) fp_count(h); } while (0)
#define FP_ADD(h, n) do { if (frame_levels_on() == 2) fp_add(h, n); } while (0)
// At a present, under the submit lock: the work counted since the last is frame `seq`'s.
static void fp_frame(u64 seq)
{
    if (++fp_col < LV_LINE) return;
    char line[LV_LINE * 6 + 96];
    for (int i = 0; i < FP_SLOTS; i++) {
        if (!fp[i].h) continue;
        // Only a pipeline whose even frames and odd frames differ: by 2 or more and a fifth of the larger.
        u64 even = 0, odd = 0;
        for (int j = 0; j < LV_LINE; j++) { if (j & 1) odd += fp[i].c[j]; else even += fp[i].c[j]; }
        u64 big = even > odd ? even : odd, diff = even > odd ? even - odd : odd - even;
        if (diff >= 2 && diff * 5 >= big) {
            int k = snprintf(line, sizeof line, "hayt_metal: frame pipes from=%llu %#llx=", (unsigned long long)(seq + 1 - LV_LINE), (unsigned long long)fp[i].h);
            for (int j = 0; j < LV_LINE; j++) k += snprintf(line + k, sizeof line - k, j ? ",%u" : "%u", fp[i].c[j]);
            fprintf(stderr, "%s\n", line);
        }
    }
    memset(fp, 0, sizeof fp);
    fp_col = 0;
}

// mac: HAYT_METAL_CAPTURE=<folder> (with HAYT_METAL_FRAME_LEVELS, and MTL_CAPTURE_ENABLED=1 in the environment):
// once, when the frame levels see the lamps' bloom alternating (eight frames in a row, every other one with under half
// the near-white pixels of the frames beside it), the next two frames are captured as a GPU trace
// (<folder>/burst-<frame>.gputrace) for Xcode: one lit frame and one dark one, every pass of both.
static _Atomic int cap_state; // 0 waiting, 1 wanted, 2 capturing, 3 done
static u64 cap_from;
static unsigned cap_w[8];
static void cap_note(u64 seq, unsigned white)
{
    static const char *dir = (const char *)1;
    if (dir == (const char *)1) dir = getenv("HAYT_METAL_CAPTURE");
    if (!dir || dir[0] != '/' || atomic_load(&cap_state) != 0) return;
    cap_w[seq % 8] = white;
    if (seq < 8) return;
    unsigned lo[2] = {~0u, ~0u}, hi[2] = {0, 0};
    for (int i = 0; i < 8; i++) {
        unsigned w = cap_w[(seq - i) % 8];
        if (w < lo[i & 1]) lo[i & 1] = w;
        if (w > hi[i & 1]) hi[i & 1] = w;
    }
    int alt = (lo[0] >= 20 && 2 * hi[1] < lo[0]) || (lo[1] >= 20 && 2 * hi[0] < lo[1]);
    if (alt) { int z = 0; atomic_compare_exchange_strong(&cap_state, &z, 1); }
}
// At the end of a present (frame `seq` presented): starts the capture when wanted, stops it two frames later.
static void cap_present(u64 seq)
{
    int st = atomic_load(&cap_state);
    if (st == 1) {
        const char *dir = getenv("HAYT_METAL_CAPTURE");
        MTLCaptureManager *m = [MTLCaptureManager sharedCaptureManager];
        if (![m supportsDestination:MTLCaptureDestinationGPUTraceDocument]) {
            fprintf(stderr, "hayt_metal: HAYT_METAL_CAPTURE: no GPU trace capture here (MTL_CAPTURE_ENABLED=1 unset?)\n");
            atomic_store(&cap_state, 3);
            return;
        }
        MTLCaptureDescriptor *d = [MTLCaptureDescriptor new];
        d.captureObject = device;
        d.destination = MTLCaptureDestinationGPUTraceDocument;
        d.outputURL = [NSURL fileURLWithPath:[NSString stringWithFormat:@"%s/burst-%llu.gputrace", dir, (unsigned long long)seq + 1]];
        NSError *e = nil;
        if ([m startCaptureWithDescriptor:d error:&e]) {
            cap_from = seq;
            atomic_store(&cap_state, 2);
            fprintf(stderr, "hayt_metal: HAYT_METAL_CAPTURE: the lamps alternate; frames %llu and %llu are captured to %s\n",
                    (unsigned long long)seq + 1, (unsigned long long)seq + 2, d.outputURL.path.UTF8String);
        } else {
            fprintf(stderr, "hayt_metal: HAYT_METAL_CAPTURE: the capture did not start: %s\n", e.localizedDescription.UTF8String ?: "?");
            atomic_store(&cap_state, 3);
        }
    } else if (st == 2 && seq >= cap_from + 2) {
        [[MTLCaptureManager sharedCaptureManager] stopCapture];
        atomic_store(&cap_state, 3);
        fprintf(stderr, "hayt_metal: HAYT_METAL_CAPTURE: the capture ended after frame %llu\n", (unsigned long long)seq);
    }
}

static void frame_levels(id<MTLCommandBuffer> commands, id<MTLTexture> plane)
{
    id<MTLRenderPipelineState> pipe = present_linear_pipeline ?: present_pipeline;
    if (!pipe || !plane) return;
    u64 seq = lv_next++;
    unsigned slot = (unsigned)(seq % LV_RING);
    if (frame_levels_on() == 2) fp_frame(seq);
    if (!lv_tex[slot]) {
        MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                     width:LV_W height:LV_H mipmapped:NO];
        d.usage = MTLTextureUsageRenderTarget;
        d.storageMode = MTLStorageModePrivate;
        d.hazardTrackingMode = MTLHazardTrackingModeTracked;
        lv_tex[slot] = [device newTextureWithDescriptor:d];
        lv_buf[slot] = [device newBufferWithLength:LV_W * LV_H * 4 options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeTracked];
        if (!lv_tex[slot] || !lv_buf[slot]) return;
    }
    id<MTLTexture> small = lv_tex[slot];
    id<MTLBuffer> out = lv_buf[slot];
    MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.colorAttachments[0].texture = small;
    pass.colorAttachments[0].loadAction = MTLLoadActionDontCare;
    pass.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> enc = [commands renderCommandEncoderWithDescriptor:pass];
    [enc waitForFence:fence beforeStages:MTLRenderStageFragment];
    [enc setRenderPipelineState:pipe];
    [enc setFragmentTexture:plane atIndex:0];
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [enc updateFence:fence afterStages:MTLRenderStageFragment];
    [enc endEncoding];
    id<MTLBlitCommandEncoder> blit = [commands blitCommandEncoder];
    [blit copyFromTexture:small sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
               sourceSize:MTLSizeMake(LV_W, LV_H, 1) toBuffer:out destinationOffset:0
      destinationBytesPerRow:LV_W * 4 destinationBytesPerImage:LV_W * LV_H * 4];
    [blit endEncoding];
    [commands addCompletedHandler:^(id<MTLCommandBuffer> done) {
        if (done.status != MTLCommandBufferStatusCompleted) return;
        const uint8_t *px = out.contents;
        u64 sum = 0;
        unsigned white = 0;
        for (int i = 0; i < LV_W * LV_H; i++) {
            const uint8_t *p = px + i * 4; // B, G, R, A
            unsigned y = (77u * p[2] + 150u * p[1] + 29u * p[0]) >> 8;
            sum += y;
            white += y >= 250;
        }
        os_unfair_lock_lock(&lv_lock);
        cap_note(seq, white);
        u64 n = seq;
        lv_done++;
        const char *dir = getenv("HAYT_METAL_FRAME_SHOTS");
        if (dir && dir[0] == '/' && (n % 250 == 0 || lv_shot_window(time(NULL)))) {
            char path[1024];
            snprintf(path, sizeof path, "%s/levels-%llu.ppm", dir, (unsigned long long)n);
            FILE *f = fopen(path, "wb");
            if (f) {
                fprintf(f, "P6 %d %d 255\n", LV_W, LV_H);
                for (int i = 0; i < LV_W * LV_H; i++) { uint8_t rgb[3] = {px[i * 4 + 2], px[i * 4 + 1], px[i * 4]}; fwrite(rgb, 1, 3, f); }
                fclose(f);
            }
        }
        lv_mean[seq % LV_LINE] = (unsigned)(sum * 10 / (LV_W * LV_H));
        lv_white[seq % LV_LINE] = white;
        if (seq % LV_LINE == LV_LINE - 1) {
            char line[LV_LINE * 24 + 128];
            int k = snprintf(line, sizeof line, "hayt_metal: frame levels t=%ld n=%d from=%llu m=", (long)time(NULL), LV_LINE,
                             (unsigned long long)(seq + 1 - LV_LINE));
            for (int i = 0; i < LV_LINE; i++) k += snprintf(line + k, sizeof line - k, i ? ",%u" : "%u", lv_mean[i]);
            k += snprintf(line + k, sizeof line - k, " w=");
            for (int i = 0; i < LV_LINE; i++) k += snprintf(line + k, sizeof line - k, i ? ",%u" : "%u", lv_white[i]);
            fprintf(stderr, "%s\n", line);
        }
        os_unfair_lock_unlock(&lv_lock);
    }];
}

// Set 0 to restore the original stretch-to-fill presentation.
static BOOL picture_fit_enabled(void)
{
    return hayt_env_unless_off("HAYT_METAL_ASPECT_16_9");
}

// Fit the picture to the drawable keeping its own shape, so this also works in Wine's borderless fullscreen. The
// shape is the presented texture's (`pw` x `ph`): a 16:10 or ultrawide output (HAYT_OUTPUT=1920x1200) fills a
// screen of its shape instead of being squeezed into 16:9. 0 for either: 16:9.
static MTLViewport picture_viewport(NSUInteger width, NSUInteger height, BOOL fit, NSUInteger pw, NSUInteger ph)
{
    if (!pw || !ph) { pw = 16; ph = 9; }
    double w = width, h = height;
    if (fit && (double)width * ph > (double)height * pw) w = fmax(1, floor(h * pw / ph));
    if (fit && (double)width * ph < (double)height * pw) h = fmax(1, floor(w * ph / pw));
    return (MTLViewport){ floor((width - w) / 2), floor((height - h) / 2), w, h, 0, 1 };
}

static void set_picture_viewport(id<MTLRenderCommandEncoder> encoder, MTLViewport viewport)
{
    [encoder setViewport:viewport];
    // The fullscreen triangle extends outside its viewport before clipping.
    [encoder setScissorRect:(MTLScissorRect){ viewport.originX, viewport.originY, viewport.width, viewport.height }];
}

#include "frame-capture.h"
#include "compute-capture.h"
#include "visual-shot.h"

static u64 capture_frame_number(const char *name)
{
    const char *value = getenv(name);
    if (!value || !*value || value[strspn(value, "0123456789")]) return 0;
    u64 parsed = strtoull(value, NULL, 10);
    return parsed <= UINT32_MAX ? parsed : 0;
}

static BOOL replay_request(unsigned long long frame)
{
    static unsigned long long wanted;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        wanted = capture_frame_number("HAYT_FRAME_AT");
    });
    return wanted && frame == wanted;
}

static _Atomic u64 motion_window;

static u64 motion_request(id<MTLTexture> depthTexture, id<MTLTexture> motionTexture)
{
    static dispatch_once_t once;
    static u64 wanted;
    static BOOL taken;
    dispatch_once(&once, ^{ wanted = capture_frame_number("HAYT_COMPUTE_AT"); });
    if (!wanted || taken || atomic_load(&motion_window) != wanted) return 0;
    MTLPixelFormat depth = depthTexture.pixelFormat, motion = motionTexture.pixelFormat;
    if (depth != MTLPixelFormatR32Float && depth != MTLPixelFormatDepth32Float &&
        depth != MTLPixelFormatDepth32Float_Stencil8) return 0;
    if (motion != MTLPixelFormatRG16Float && motion != MTLPixelFormatRG32Float &&
        motion != MTLPixelFormatRGBA16Float) return 0;
    taken = YES;
    return wanted;
}

// Discord Rich Presence over Discord's local IPC Unix socket (ported from BareMetalVI).
// Off by default; set HAYT_DISCORD_RPC=1 to enable.
// Override application ID with HAYT_DISCORD_CLIENT_ID if desired.
static const char *DISCORD_DEFAULT_CLIENT_ID = "1582337420421111902";
static _Atomic int discord_rpc_running = 0;
static _Atomic int discord_rpc_stop_flag = 0;
static pthread_t discord_rpc_tid;

static int discord_write_all(int fd, const void *buf, size_t len)
{
    const uint8_t *p = (const uint8_t *)buf;
    while (len > 0) {
        ssize_t n = send(fd, p, len, 0);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return -1;
        }
        p += (size_t)n;
        len -= (size_t)n;
    }
    return 0;
}

static int discord_read_exact(int fd, void *buf, size_t len)
{
    uint8_t *p = (uint8_t *)buf;
    while (len > 0) {
        ssize_t n = recv(fd, p, len, 0);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return -1;
        }
        p += (size_t)n;
        len -= (size_t)n;
    }
    return 0;
}

static int discord_write_frame(int fd, uint32_t opcode, const char *payload, size_t len)
{
    uint8_t hdr[8];
    hdr[0] = (uint8_t)(opcode & 0xffu);
    hdr[1] = (uint8_t)((opcode >> 8) & 0xffu);
    hdr[2] = (uint8_t)((opcode >> 16) & 0xffu);
    hdr[3] = (uint8_t)((opcode >> 24) & 0xffu);
    uint32_t l32 = (uint32_t)len;
    hdr[4] = (uint8_t)(l32 & 0xffu);
    hdr[5] = (uint8_t)((l32 >> 8) & 0xffu);
    hdr[6] = (uint8_t)((l32 >> 16) & 0xffu);
    hdr[7] = (uint8_t)((l32 >> 24) & 0xffu);
    if (discord_write_all(fd, hdr, sizeof(hdr)) < 0) return -1;
    if (len > 0 && discord_write_all(fd, payload, len) < 0) return -1;
    return 0;
}

static int discord_read_frame(int fd, uint32_t *op_out, char *buf, size_t cap, size_t *len_out)
{
    uint8_t hdr[8];
    if (discord_read_exact(fd, hdr, sizeof(hdr)) < 0) return -1;
    uint32_t op = (uint32_t)hdr[0] | ((uint32_t)hdr[1] << 8) | ((uint32_t)hdr[2] << 16) | ((uint32_t)hdr[3] << 24);
    uint32_t len = (uint32_t)hdr[4] | ((uint32_t)hdr[5] << 8) | ((uint32_t)hdr[6] << 16) | ((uint32_t)hdr[7] << 24);
    if (len > 1024u * 1024u) return -1;
    size_t keep = len < cap ? len : cap;
    if (keep > 0 && discord_read_exact(fd, buf, keep) < 0) return -1;
    size_t rem = len - keep;
    uint8_t drain[256];
    while (rem > 0) {
        size_t chunk = rem < sizeof(drain) ? rem : sizeof(drain);
        if (discord_read_exact(fd, drain, chunk) < 0) return -1;
        rem -= chunk;
    }
    if (op_out) *op_out = op;
    if (len_out) *len_out = keep;
    return 0;
}

static void discord_escape_json(const char *src, char *dst, size_t cap)
{
    size_t o = 0;
    for (const char *p = src; p && *p && o + 2 < cap; p++) {
        unsigned char c = (unsigned char)*p;
        if (c == '"' || c == '\\') { dst[o++] = '\\'; dst[o++] = (char)c; }
        else if (c == '\n') { dst[o++] = '\\'; dst[o++] = 'n'; }
        else if (c == '\r') { dst[o++] = '\\'; dst[o++] = 'r'; }
        else if (c == '\t') { dst[o++] = '\\'; dst[o++] = 't'; }
        else if (c < 0x20) { dst[o++] = ' '; }
        else { dst[o++] = (char)c; }
    }
    if (cap > 0) dst[o] = '\0';
}

static int discord_connect_socket(const char *path)
{
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    struct timeval tv;
    tv.tv_sec = 2;
    tv.tv_usec = 0;
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    int nosig = 1;
    setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &nosig, sizeof(nosig));
    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    if (strlen(path) >= sizeof(addr.sun_path)) { close(fd); return -1; }
    strncpy(addr.sun_path, path, sizeof(addr.sun_path) - 1);
    if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) < 0) {
        close(fd);
        return -1;
    }
    return fd;
}

static int discord_connect_and_handshake(const char *client_id)
{
    char darwin_tmp[PATH_MAX] = {0};
    confstr(_CS_DARWIN_USER_TEMP_DIR, darwin_tmp, sizeof(darwin_tmp));
    const char *dirs[5] = {
        getenv("XDG_RUNTIME_DIR"),
        getenv("TMPDIR"),
        darwin_tmp[0] ? darwin_tmp : NULL,
        "/tmp",
        NULL
    };
    char cid_esc[128], hello[256], resp[1024];
    discord_escape_json(client_id, cid_esc, sizeof(cid_esc));
    int hlen = snprintf(hello, sizeof(hello), "{\"v\":1,\"client_id\":\"%s\"}", cid_esc);
    if (hlen <= 0) return -1;

    for (int d = 0; d < 4; d++) {
        if (!dirs[d] || !dirs[d][0]) continue;
        size_t dlen = strlen(dirs[d]);
        const char *sep = (dlen > 0 && dirs[d][dlen - 1] == '/') ? "" : "/";
        for (int i = 0; i < 10 && !atomic_load(&discord_rpc_stop_flag); i++) {
            char path[PATH_MAX];
            snprintf(path, sizeof(path), "%s%sdiscord-ipc-%d", dirs[d], sep, i);
            int fd = discord_connect_socket(path);
            if (fd < 0) continue;
            uint32_t op = 0;
            size_t rlen = 0;
            if (discord_write_frame(fd, 0, hello, (size_t)hlen) == 0 &&
                discord_read_frame(fd, &op, resp, sizeof(resp), &rlen) == 0 && op == 1) {
                return fd;
            }
            close(fd);
        }
    }
    return -1;
}

// Menus and loading screens usually stop submitting temporal scene frames.
static _Atomic uint64_t discord_scene_ns;
static int discord_playing(void)
{
    uint64_t last = atomic_load(&discord_scene_ns);
    return last && now_ns() - last < 3000000000ULL;
}

static void *discord_rpc_loop(void *arg)
{
    (void)arg;
    const char *env_cid = getenv("HAYT_DISCORD_CLIENT_ID");
    const char *client_id = (env_cid && env_cid[0]) ? env_cid : DISCORD_DEFAULT_CLIENT_ID;
    long long start_epoch = (long long)time(NULL);
    unsigned int pid = (unsigned int)getpid();
    uint64_t nonce = 1;
    int fd = -1;

    while (!atomic_load(&discord_rpc_stop_flag)) {
        if (fd < 0) {
            fd = discord_connect_and_handshake(client_id);
            if (fd >= 0) {
                fprintf(stderr, "hayt_metal: Discord RPC connected (client_id=%s)\n", client_id);
            }
        }
        int playing = discord_playing();
        if (fd >= 0) {
            char payload[768], resp[1024];
            int plen = snprintf(payload, sizeof(payload),
                "{\"cmd\":\"SET_ACTIVITY\",\"args\":{\"pid\":%u,\"activity\":{\"details\":\"Hayt - %s\",\"timestamps\":{\"start\":%lld}}},\"nonce\":\"%llu\"}",
                pid, playing ? "Playing" : "Menus", start_epoch, (unsigned long long)nonce++);
            uint32_t op = 0;
            size_t rlen = 0;
            int ok = (plen > 0 && discord_write_frame(fd, 1, payload, (size_t)plen) == 0 &&
                      discord_read_frame(fd, &op, resp, sizeof(resp), &rlen) == 0);
            if (ok && op == 3) {
                ok = (discord_write_frame(fd, 4, resp, rlen) == 0);
            } else if (ok && op == 2) {
                ok = 0;
            }
            if (!ok) {
                close(fd);
                fd = -1;
            }
        }
        for (int i = 0; i < 60 && !atomic_load(&discord_rpc_stop_flag); i++) {
            usleep(250000);
            if (fd >= 0 && playing != discord_playing()) break;
        }
    }

    if (fd >= 0) {
        char clear[256];
        int clen = snprintf(clear, sizeof(clear),
            "{\"cmd\":\"SET_ACTIVITY\",\"args\":{\"pid\":%u,\"activity\":null},\"nonce\":\"%llu\"}",
            pid, (unsigned long long)nonce++);
        if (clen > 0) discord_write_frame(fd, 1, clear, (size_t)clen);
        discord_write_frame(fd, 2, "{}", 2);
        close(fd);
    }
    return NULL;
}

static void discord_rpc_stop(void)
{
    if (!atomic_exchange(&discord_rpc_running, 0)) return;
    atomic_store(&discord_rpc_stop_flag, 1);
    pthread_join(discord_rpc_tid, NULL);
}

static void discord_rpc_start(void)
{
    if (!hayt_env_is_1("HAYT_DISCORD_RPC")) return;
    if (atomic_exchange(&discord_rpc_running, 1)) return;
    atomic_store(&discord_rpc_stop_flag, 0);
    if (pthread_create(&discord_rpc_tid, NULL, discord_rpc_loop, NULL) != 0) {
        atomic_store(&discord_rpc_running, 0);
        return;
    }
    atexit(discord_rpc_stop);
}


// `pipes_left` and `pipes_done`: the PE side's pipeline queue, for the counter's pipeline rows.
struct present_args { u64 frame, refit, texture, overlay, ok, width, height, cpu_ns, waited_ns, pipes_left, pipes_done, pq; };
static BOOL fg_drawable_fallback(void)
{
    static dispatch_once_t once;
    static BOOL enabled;
    dispatch_once(&once, ^{
        enabled = hayt_env_is_1("HAYT_METALFX_FG_FALLBACK");
    });
    return enabled;
}

static void mfx_prewarm(void);
#include "command-errors.h"
#include "slow-note.h"
#include "memory-short.h"

static NTSTATUS present(void *p)
{
    struct present_args *al_a = p;
    const u64 al_frame = al_a->frame;
    al_presents(al_frame, al_frame);   // the picture's number is that of its present
    // STATUS_DEVICE_REMOVED. Do not acquire more drawables on a revoked device.
    if (atomic_load(&present_revoked)) return 0xc00002b6u;
    if (tl_on()) { os_unfair_lock_lock(&tl_lock); double nowt = tl_now();
        if (tl_phead && nowt - tl_pres[(tl_phead - 1) % 32] > 0.045 && nowt - tl_slow_at > 6.0 && nowt - tl_last_dump > 2.0) { tl_slow = 1; tl_slow_at = nowt; }
        tl_pres[tl_phead++ % 32] = nowt; os_unfair_lock_unlock(&tl_lock); }
    struct present_args *a = p;
    atomic_store(&motion_window, a->frame + 1);
    atomic_store_explicit(&hud_pipes_left, a->pipes_left, memory_order_relaxed);
    atomic_store_explicit(&hud_pipes_done, a->pipes_done, memory_order_relaxed);
    @autoreleasepool {
        if (!layer) return 0;
        res_note_present();
        slow_note_present();
        memory_short_present();
        static dispatch_once_t prewarm_once;
        dispatch_once(&prewarm_once, ^{ discord_rpc_start(); mfx_prewarm(); });
        u64 start = now_ns();
        if (a->refit | atomic_exchange(&refit_now, 0)) refit_layer();
        u64 asked = now_ns();
        mfx_fg_init();
        int want_fg = (((mfx_fg_enabled && mfx_fg_ok) || mfx_redstone_enabled) && a->texture
                       && (atomic_load_explicit(&fg_snap_valid, memory_order_acquire)
                           || atomic_load_explicit(&fg_pass_ready, memory_order_acquire))
                       && atomic_load_explicit(&fg_prev_ready, memory_order_acquire));
        u64 before_fg = pace_on() ? now_ns() : 0;
        BOOL use_mtl4 = mtl4_cmd_active() && mtl4_fx_enabled()
            && !replay_request(a->frame) && !frame_levels_on();
        HaytFGPresent *job = nil;
        BOOL drop = NO;
        // Room for two made pictures: each gets its own time, so neither the spacing nor a display of variable rate is in the way.
        // They come from MetalFX's settle step (HAYT_METALFX_FG_FACTOR=3); AMD Redstone has its own (HAYT_FG_MULTIPLIER).
        BOOL thirds = use_mtl4 && mfx_fg_enabled && mfx_fg_ok && !mfx_redstone_enabled && mtl4_fg_thirds_now();
        BOOL rs_paced = use_mtl4 && mfx_redstone_enabled && redstone_pacing_enabled() && mtl4_fg_present_available();
        if (rs_paced) {
            int rs_mult = redstone_multiplier();
            unsigned max_made = (unsigned)(rs_mult >= 3 ? rs_mult - 1 : 1);
            job = fg_present_acquire_n(layer, hdr_present_format(), a->frame, want_fg, max_made, YES,
                                       before_fg != 0, &drop, NULL);
            if (job) {
                job->paced_redstone = YES;
                job->hud_fg_kind = HUD_FG_REDSTONE;
                if (want_fg && redstone_neural_asked() && redstone_neural()) {
                    hayt_fn_wait_slot(0.005);
                }
            }
        } else if (thirds) {
            job = fg_present_acquire_n(layer, hdr_present_format(), a->frame, want_fg, 2, YES,
                                       before_fg != 0, &drop, NULL);
            if (job) job->thirds = YES;
        } else if (use_mtl4 && ((mfx_fg_enabled && mfx_fg_ok) || mfx_redstone_enabled) && !spacing_enabled() && mtl4_fg_present_available()) {
            job = fg_present_acquire(layer, hdr_present_format(), a->frame, want_fg, before_fg != 0, &drop);
        }
        // Let already-committed copies schedule their presents before any
        // inline frame on a different GPU queue can overtake them.
        if (drop || (!job && !fg_present_stop(NO))) {
            if (rs_paced && drop) atomic_fetch_add_explicit(&rs_stat_slot_drop, 1, memory_order_relaxed);
            a->cpu_ns = now_ns() - start;
            al_drop(a->frame);
            if (before_fg) pace_frame(a->frame, a->pipes_left, 0, 0, 0);
            return 0;
        }
        id<CAMetalDrawable> drawable_interp = (!job && want_fg) ? [layer nextDrawable] : nil;
        u64 before_real = !job && before_fg && want_fg ? now_ns() : before_fg;
        id<CAMetalDrawable> drawable = job ? nil : [layer nextDrawable];
        a->waited_ns = job ? 0 : now_ns() - asked;
        al_got(a->frame, asked, now_ns());           // window pictures, or a slot of the deferred presenter
        if (!job && (a->waited_ns > 100000000ULL || !drawable)) {
            static dispatch_once_t slow_stats_once;
            static int slow_stats_on;
            static _Atomic u64 slow_draw_logs;
            dispatch_once(&slow_stats_once, ^{
                slow_stats_on = hayt_env_on("HAYT_METAL_STATS");
            });
            if (slow_stats_on && atomic_fetch_add(&slow_draw_logs, 1) < 8) {
                __block unsigned long occ = 0;
                __block int vis = -1, key = -1;
                if (!g_mast_host && metal_view) {
                    void *mv_raw = metal_view;
                    hayt_on_main_thread(^{
                        NSView *mv = (__bridge NSView *)mv_raw;
                        NSWindow *w = [mv isKindOfClass:[NSView class]] ? mv.window : nil;
                        if (w) {
                            occ = (unsigned long)w.occlusionState;
                            vis = w.isVisible ? 1 : 0;
                            key = w.isKeyWindow ? 1 : 0;
                        }
                    });
                }
                fprintf(stderr,
                        "hayt_metal: slow nextDrawable frame=%llu waited_ms=%.1f nil=%d max_drawables=%lu "
                        "display_sync=%d timeout_allowed=%d mtl4_fx=%d mast=%d occ=0x%lx vis=%d key=%d\n",
                        a->frame, (double)a->waited_ns / 1e6, drawable ? 0 : 1,
                        (unsigned long)layer.maximumDrawableCount, (int)layer.displaySyncEnabled,
                        (int)layer.allowsNextDrawableTimeout, mtl4_fx_enabled(), g_mast_host ? 1 : 0,
                        occ, vis, key);
            }
        }
        u64 real_ns = job ? 0 : asked + a->waited_ns - before_real;
        if (!drawable && drawable_interp && fg_drawable_fallback()) {
            drawable = drawable_interp;
            drawable_interp = nil;
        }
        if (!job && !drawable) {
            al_drop(a->frame);
            if (before_fg) pace_frame(a->frame, a->pipes_left, before_real-before_fg, real_ns, 0);
            if (fg_project_enabled || fg_ui_split_enabled || fg_pass_capture_enabled()) {
                pthread_mutex_lock(&submit_lock);
                if (fg_project_enabled) {
                    fg_drop_projection();
                    atomic_store_explicit(&fg_snap_valid, 0, memory_order_release);
                    atomic_store_explicit(&fg_prev_ready, 0, memory_order_release);
                    fg_need_reset = 1;
                } else if (fg_ui_split_enabled) {
                    fg_composite_target = nil;
                }
                if (fg_pass_capture_enabled()) fg_pass_reset_frame();
                pthread_mutex_unlock(&submit_lock);
            }
            drawable_interp = nil;
            a->cpu_ns = now_ns() - start;
            return 0;
        }
        id<MTLTexture> target = job ? job->picture[FG_PRESENT_REAL] : drawable.texture;
        BOOL fit = picture_fit_enabled();
        id<MTLTexture> picture = a->texture ? OBJ(a->texture) : nil;
        NSUInteger picture_w = picture.width, picture_h = picture.height;
        MTLViewport viewport = picture_viewport(target.width, target.height, fit, picture_w, picture_h);
        MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture = target;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderPipelineState> pipeline = a->texture ? make_present_pipeline(a->pq) : nil;
        if (!pipeline && (fps_overlay_enabled() || panels_shown)) make_present_pipeline(0);
        if (fit) {
            pass.colorAttachments[0].loadAction = MTLLoadActionClear;
            pass.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
        } else if (pipeline) {
            pass.colorAttachments[0].loadAction = MTLLoadActionDontCare;
        } else {
            double f = (double)(a->frame % 240) / 240.0;
            pass.colorAttachments[0].loadAction = MTLLoadActionClear;
            pass.colorAttachments[0].clearColor = MTLClearColorMake(0.1 + 0.5 * f, 0.25, 0.6 - 0.5 * f, 1.0);
        }
        // Encoded and committed under the submit lock: Metal orders a fence's
        // waits and updates as they are encoded, so a command buffer must
        // be committed in the order its fence waits were encoded, or one
        // waits for an update committed after it and the queue stalls.
        pthread_mutex_lock(&submit_lock);
        atomic_store_explicit(&rl_due, 1, memory_order_relaxed);
        if (use_mtl4) {
            BOOL handled = present_mtl4_body(a, drawable, drawable_interp, target, fit, viewport,
                                             pipeline, start, before_fg, before_real, real_ns, job, want_fg);
            if (job) fg_present_producer_done(job);
            if (handled) return 0;
            if (job) {
                al_drop(a->frame);
                fg_present_stop(NO);
                pthread_mutex_unlock(&submit_lock);
                return 0;
            }
        }
        id<MTLTexture> src = a->texture ? OBJ(a->texture) : nil;
        int filter = pipeline ? present_filter() : 0;
        id<MTLTexture> present_src = src;
        // The optional overlay is composited independently on both drawables
        // after interpolation. Only the game's final composite belongs in src.
        BOOL split = fg_composite_target && src && fg_curr_color
            && (fg_composite_target == src
                || ((fg_composite_target.parentTexture ?: fg_composite_target) == (src.parentTexture ?: src)
                    && fg_composite_target.width == src.width && fg_composite_target.height == src.height
                    && fg_composite_target.pixelFormat == src.pixelFormat));
        if (before_fg && want_fg && !(a->frame % 120))
            fprintf(stderr, "pace32 projection frame=%llu enabled=%d failed=%d captured=%d split=%d overlay=%d\n",
                    a->frame, (int)fg_project_enabled, (int)fg_project_failed, fg_composite_target != nil, (int)split, !!a->overlay);
        BOOL layered = split && fg_scene_shown;
        if (mfx_redstone_enabled) rs_fg_scene_next(src, a->pq != 0);
        fg_composite_target = nil;
        if (mfx_fg_enabled) fg_ui_note_present(src, split || a->overlay);
        int fg_seeded_this_frame = 0;
        int rs_history_advanced = 0;
        BOOL replayGuard = NO;
        int fg_paced_real = 0, fg_bailed = 0;
        double fg_pace_dt = 0.0;
        id<MTLTexture> fg_seed_dst = nil;
        if (__builtin_expect((mfx_fg_enabled && mfx_fg_ok) || mfx_redstone_enabled, 0)) {
            int has_snap = atomic_exchange_explicit(&fg_snap_valid, 0, memory_order_acq_rel);
            if (fg_pass_capture_enabled()) {
                if (!has_snap && src && pipeline) has_snap = fg_pass_capture_m3(src);
                fg_pass_reset_frame();
            }
            if (fg_history_from_pass != fg_snap_from_pass) {
                fg_need_reset = 1;
                fg_history_from_pass = fg_snap_from_pass;
            }
            NSUInteger snap_w = fg_snap_w, snap_h = fg_snap_h;
            fg_snap_w = 0;
            fg_snap_h = 0;
            BOOL rs_handled = NO;
            if (mfx_redstone_enabled && has_snap && src && pipeline && rs_depth[rs_turn] && rs_motion[rs_motion_turn]) {
                NSUInteger in_w = snap_w, in_h = snap_h;
                NSUInteger out_w = src.width, out_h = src.height;
                MTLPixelFormat rs_net_fmt = rs_hud_net_format(src.pixelFormat);
                char rs_why[256] = "";
                int rs_st = (rs_net_fmt == MTLPixelFormatInvalid)
                    ? -1
                    : (!rs_hud_init(&rs_hud, device) ? -1
                       : redstone_ready(rs_net_fmt, out_w, out_h, in_w, in_h, rs_why, sizeof rs_why));
                hud_note_rs_building(rs_st == 0);
                if (rs_st < 0) {
                    if (rs_net_fmt == MTLPixelFormatInvalid)
                        snprintf(rs_why, sizeof rs_why, "unsupported pixel format %lu", (unsigned long)src.pixelFormat);
                    else if (!rs_hud.ok)
                        snprintf(rs_why, sizeof rs_why, "HUD shader compilation failed");
                    fprintf(stderr, "hayt_metal: AMD Redstone unavailable on Metal 3 for %lux%lu (%s); falling back to MetalFX\n",
                            (unsigned long)out_w, (unsigned long)out_h, rs_why);
                    mfx_redstone_ok = 0;
                    mfx_redstone_enabled = 0;
                } else if (rs_st == 0) {
                    rs_handled = YES;
                    drawable_interp = nil;
                } else {
                    rs_handled = YES;
                    RsHudMode rs_hud_mode = rs_hud_present_mode(src, a->overlay && overlay_pipeline ? OBJ(a->overlay) : nil,
                                                               layered && fg_scene_cover != nil);
                    BOOL rs_layered = rs_hud_mode == RS_HUD_LAYER;
                    BOOL rs_need_conv = (rs_net_fmt != src.pixelFormat);
                    MTLTextureUsage rs_col_u = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
                    id<MTLTexture> rs_prev = fg_prev_color;
                    int rs_prev_ok = atomic_load_explicit(&fg_prev_ready, memory_order_acquire)
                        && rs_prev != nil && fg_prev_w == (u64)out_w && fg_prev_h == (u64)out_h
                        && fg_prev_fmt == (u64)src.pixelFormat;
                    BOOL rs_mode_changed = rs_hud_mode_changed(&rs_hud, rs_prev_hud_mode, rs_hud_mode);
                    int rs_pair_reset = fg_need_reset || fg_snap_reset || rs_mode_changed;
                    if (!rs_prev_ok || !drawable_interp) {
                        id<MTLTexture> seed = mfx_ensure_private_tex(
                            &fg_prev_color, &fg_prev_w, &fg_prev_h, &fg_prev_fmt, &fg_prev_usage,
                            out_w, out_h, src.pixelFormat, rs_col_u, nil);
                        if (seed) {
                            fg_seed_dst = seed;
                            fg_seeded_this_frame = 1;
                            atomic_store_explicit(&fg_prev_ready, 1, memory_order_release);
                            fg_need_reset = 1;
                            rs_need_history_reset = 1;
                            rs_work_prev_valid = 0;
                            rs_prev_hud_mode = rs_hud_mode;
                            fg_timing_seed();
                        }
                        drawable_interp = nil;
                    } else {
                        u64 now_fg = now_ns();
                        double elapsed_s = (fg_prev_time_ns > 0 && now_fg > fg_prev_time_ns)
                            ? (double)(now_fg - fg_prev_time_ns) * 1e-9 : (1.0 / 30.0);
                        double prev_ema = fg_ema_dt > 0.0 ? fg_ema_dt : (1.0 / 30.0);
                        fg_prev_time_ns = now_fg;
                        double gpu_s = fg_sample_gpu_s();
                        if (elapsed_s > 0.25) {
                            fg_need_reset = 1;
                            rs_pair_reset = 1;
                            fg_ema_dt = 1.0 / 30.0;
                            spacing_load_reset(&fg_spacing_load);
                        } else {
                            double clamped_e = elapsed_s < 0.008 ? 0.008 : (elapsed_s > 0.125 ? 0.125 : elapsed_s);
                            fg_ema_dt = 0.85 * fg_ema_dt + 0.15 * clamped_e;
                        }
                        int hitch_skip = fg_hitch_skip_on();
                        int skip_interp = (hitch_skip && elapsed_s > prev_ema * 2.0 && elapsed_s > 0.080) || fg_too_fast();
                        int bail_hold = hitch_skip && elapsed_s > prev_ema * 1.35 && elapsed_s > 0.050;
                        if (skip_interp) {
                            fg_seed_dst = fg_prev_color;
                            fg_seeded_this_frame = 1;
                            fg_need_reset = 1;
                            rs_need_history_reset = 1;
                            rs_work_prev_valid = 0;
                            rs_prev_hud_mode = rs_hud_mode;
                            drawable_interp = nil;
                        } else {
                        // The network needs a reset after repeating frames while the HUD learns.
                        // The HUD can still learn from a valid pair of real frames.
                        int rs_reset = rs_pair_reset || rs_need_history_reset;
                        if (rs_pair_reset) spacing_load_reset(&fg_spacing_load);
                        else spacing_load_update(&fg_spacing_load, elapsed_s, (double)a->waited_ns * 1e-9, gpu_s);
                        NSMutableArray *rs_retain = [NSMutableArray new];
                        id<MTLTexture> rs_cur = mfx_ensure_private_tex(
                            &fg_curr_color, &fg_curr_w, &fg_curr_h, &fg_curr_fmt, &fg_curr_usage,
                            out_w, out_h, src.pixelFormat, rs_col_u, rs_retain);
                        id<MTLTexture> rs_dst = mfx_ensure_private_tex(
                            &rs_out, &rs_out_w, &rs_out_h, &rs_out_fmt, &rs_out_usage,
                            out_w, out_h, src.pixelFormat, rs_col_u | MTLTextureUsageRenderTarget, rs_retain);
                        id<MTLTexture> rs_wcur = rs_cur, rs_wprev = rs_prev;
                        if (rs_need_conv) {
                            rs_wcur = mfx_ensure_private_tex(
                                &rs_work_cur, &rs_work_cw, &rs_work_ch, &rs_work_cfmt, &rs_work_cusage,
                                out_w, out_h, rs_net_fmt, rs_col_u, rs_retain);
                            rs_wprev = mfx_ensure_private_tex(
                                &rs_work_prev, &rs_work_pw, &rs_work_ph, &rs_work_pfmt, &rs_work_pusage,
                                out_w, out_h, rs_net_fmt, rs_col_u, rs_retain);
                            if (!rs_work_prev_valid) rs_reset = 1;
                        }
                        id<MTLTexture> rs_net_out = mfx_ensure_private_tex(
                            &rs_work_out, &rs_work_ow, &rs_work_oh, &rs_work_ofmt, &rs_work_ousage,
                            out_w, out_h, rs_net_fmt, rs_col_u, rs_retain);
                        if (rs_cur && rs_dst && rs_wcur && rs_wprev && rs_net_out) {
                            residency_commit_dirty(NULL);
                            id<MTLCommandBuffer> cb_interp = [queue commandBuffer];
                            mtl4_sync_to_m3(cb_interp);
                            if (!rs_layered) {
                                id<MTLBlitCommandEncoder> rbe = [cb_interp blitCommandEncoder];
                                [rbe waitForFence:fence];
                                [rbe copyFromTexture:src toTexture:rs_cur];
                                [rbe updateFence:fence];
                                [rbe endEncoding];
                            }
                            if (rs_need_conv) {
                                rs_hud_encode_copy(&rs_hud, cb_interp, fence, rs_cur, rs_wcur);
                                if (!rs_work_prev_valid) {
                                    rs_hud_encode_copy(&rs_hud, cb_interp, fence, rs_prev, rs_wprev);
                                    rs_work_prev_valid = 1;
                                }
                            }
                            BOOL rs_hud_ready = rs_hud_mode != RS_HUD_LEARNT
                                || rs_hud_encode_learn(&rs_hud, cb_interp, fence, src, rs_prev, rs_motion[rs_motion_turn], rs_pair_reset);
                            id<MTLTexture> r_depth = rs_depth[rs_turn];
                            int r_prev_turn = (rs_turn + 3) % 4;
                            id<MTLTexture> r_old = (!rs_reset && rs_depth_no[r_prev_turn] == rs_depth_used)
                                ? rs_depth[r_prev_turn] : nil;
                            int made = 0;
                            if (!rs_hud_ready) {
                                // Advance the real-frame history while HUD learning is still in progress.
                                rs_need_history_reset = 1;
                            } else {
                                id<MTLBuffer> wbuf = (rs_wires_valid && rs_wires && rs_wires_w == (u64)out_w && rs_wires_h == (u64)out_h) ? rs_wires : nil;
                                rs_wires_valid = 0;
                                struct redstone_picture rp = {
                                    .now = rs_wcur, .before = rs_wprev, .depth = r_depth, .depth_before = r_old,
                                    .motion = rs_motion[rs_motion_turn], .out = rs_net_out, .fence = fence,
                                    .fov = fg_snap_fov, .reset = rs_reset, .wires = wbuf,
                                };
                                rp.take = redstone_take_args((uint32_t)r_depth.width, (uint32_t)r_depth.height,
                                                             1, 1, fg_snap_near, fg_snap_far, fg_snap_depth_rev);
                                char make_why[256] = "";
                                if (redstone_neural_asked() && redstone_neural()) {
                                    id<MTLCommandBuffer> cb_ane = [queue commandBuffer];
                                    struct redstone_picture rp_ane = rp;
                                    rp_ane.fence = nil;
                                    double budget_s = fg_ema_dt > 0.0 ? fg_ema_dt : (1.0 / 30.0);
                                    int ane_got = hayt_fn_run_split(device, cb_ane, &rp_ane, budget_s, make_why, sizeof make_why);
                                    made = (ane_got == -2) ? redstone_make(cb_interp, &rp, make_why, sizeof make_why) : ane_got;
                                } else {
                                    made = redstone_make(cb_interp, &rp, make_why, sizeof make_why);
                                }
                                if (made < 0) {
                                    fprintf(stderr, "hayt_metal: AMD Redstone failed on Metal 3 (%s); falling back to MetalFX\n", make_why);
                                    mfx_redstone_ok = 0;
                                    mfx_redstone_enabled = 0;
                                    hud_note_rs_building(0);
                                    drawable_interp = nil;
                                } else {
                                    rs_need_history_reset = 0;
                                    if (made > 0) {
                                        rs_hud_encode_output(&rs_hud, cb_interp, fence, rs_hud_mode, rs_net_out,
                                                             src, rs_cur, fg_scene_cover, rs_dst, a->pq != 0);
                                    }
                                }
                            }
                            if (made > 0) {
                                id<MTLTexture> itarget = drawable_interp.texture;
                                MTLRenderPassDescriptor *ipass = [MTLRenderPassDescriptor renderPassDescriptor];
                                ipass.colorAttachments[0].texture = itarget;
                                ipass.colorAttachments[0].storeAction = MTLStoreActionStore;
                                ipass.colorAttachments[0].loadAction = fit ? MTLLoadActionClear : MTLLoadActionDontCare;
                                if (fit) ipass.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
                                MTLViewport iviewport = picture_viewport(itarget.width, itarget.height, fit, picture_w, picture_h);
                                id<MTLRenderCommandEncoder> ienc = [cb_interp renderCommandEncoderWithDescriptor:ipass];
                                if (fit) set_picture_viewport(ienc, iviewport);
                                [ienc waitForFence:fence beforeStages:MTLRenderStageFragment];
                                [ienc setRenderPipelineState:(filter == 1 && present_linear_pipeline) ? present_linear_pipeline : pipeline];
                                [ienc setFragmentTexture:rs_dst atIndex:0];
                                [ienc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                                if (a->overlay && overlay_pipeline) {
                                    [ienc setRenderPipelineState:overlay_pipeline];
                                    [ienc setFragmentTexture:OBJ(a->overlay) atIndex:0];
                                    [ienc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                                }
                                if (fps_overlay_enabled() && fps_hud_pipeline && fg_hud_saved && fg_hud_tex) {
                                    fit_fps_hud_rect(&fg_hud_last, fg_hud_tex, itarget.width, iviewport.width, iviewport.height);
                                    [ienc setRenderPipelineState:fps_hud_pipeline];
                                    [ienc setVertexBytes:&fg_hud_last length:sizeof(fg_hud_last) atIndex:0];
                                    [ienc setFragmentTexture:fg_hud_tex atIndex:0];
                                    [ienc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
                                }
                                draw_panels(ienc, iviewport);
                                [ienc updateFence:fence afterStages:MTLRenderStageFragment];
                                [ienc endEncoding];
                                double half_dt = fg_ema_dt * 0.35;
                                if (half_dt < 0.004) half_dt = 0.004;
                                if (half_dt > 0.014) half_dt = 0.014;
                                if (!bail_hold && spacing_enabled()) {
                                    int was_slow = spacing_slow;
                                    int vrr_high = spacing_display_vrr_high_hz();
                                    int rs_spacing_reset = fg_need_reset || rs_reset;
                                    spacing_slow = spacing_load_active(&fg_spacing_load, was_slow && !rs_spacing_reset, vrr_high);
                                    if (spacing_slow) {
                                        spacing_note_active(vrr_high);
                                        half_dt = spacing_pair(drawable_interp, drawable, a->frame, fg_ema_dt,
                                                               rs_spacing_reset || !was_slow);
                                    } else if (was_slow) {
                                        os_unfair_lock_lock(&spacing_lock);
                                        spacing_delay(&spacing, 0, 1);
                                        os_unfair_lock_unlock(&spacing_lock);
                                    }
                                } else if (spacing_slow && !spacing_enabled()) {
                                    spacing_slow = 0;
                                    os_unfair_lock_lock(&spacing_lock);
                                    spacing_delay(&spacing, 0, 1);
                                    os_unfair_lock_unlock(&spacing_lock);
                                }
                                al_sends(al_frame, 0);
                                [drawable_interp addPresentedHandler:^(id<MTLDrawable> d) { al_shown(al_frame, 0, d.presentedTime); }];
                                [cb_interp addCompletedHandler:^(id<MTLCommandBuffer> done) {
                                    const int al_well = done.status != MTLCommandBufferStatusError;
                                    al_pair_over('g', al_frame, al_well ? done.GPUStartTime : 0, al_well ? done.GPUEndTime : 0, al_well);
                                }];
                                if (before_fg) pace_display(drawable_interp, a->frame, 1);
                                [cb_interp presentDrawable:drawable_interp];
                                AL_PART_M3(cb_interp);
                                commit_timed(cb_interp);
                                fg_note_shown_kind(HUD_FG_REDSTONE);
                                ++fg_interp_count;
                                static dispatch_once_t rs_m3_active_once;
                                dispatch_once(&rs_m3_active_once, ^{
                                    fprintf(stderr, "hayt_metal: AMD Redstone active (m3, %lux%lu -> %lux%lu, %s, hud=%s%s)\n",
                                            (unsigned long)in_w, (unsigned long)in_h,
                                            (unsigned long)out_w, (unsigned long)out_h, redstone_way(),
                                            rs_layered ? "layer" : rs_hud_mode == RS_HUD_PLANE ? "plane" : "learnt",
                                            a->pq ? ", HDR10" : ", SDR");
                                });
                                fg_paced_real = bail_hold ? 0 : 1;
                                fg_pace_dt = bail_hold ? 0.0 : half_dt;
                                present_src = split ? src : rs_cur;
                            } else if (made == 0) {
                                AL_PART_M3(cb_interp);
                                commit_timed(cb_interp);
                            }
                            if (made >= 0) {
                                rs_depth_used = rs_depth_no[rs_turn];
                                rs_history_advanced = 1;
                                fg_need_reset = 0;
                                rs_prev_hud_mode = rs_hud_mode;
                                id<MTLTexture> tmp_t = fg_prev_color; fg_prev_color = fg_curr_color; fg_curr_color = tmp_t;
                                u64 tmp_u;
                                tmp_u = fg_prev_w; fg_prev_w = fg_curr_w; fg_curr_w = tmp_u;
                                tmp_u = fg_prev_h; fg_prev_h = fg_curr_h; fg_curr_h = tmp_u;
                                tmp_u = fg_prev_fmt; fg_prev_fmt = fg_curr_fmt; fg_curr_fmt = tmp_u;
                                tmp_u = fg_prev_usage; fg_prev_usage = fg_curr_usage; fg_curr_usage = tmp_u;
                                if (rs_need_conv) {
                                    tmp_t = rs_work_prev; rs_work_prev = rs_work_cur; rs_work_cur = tmp_t;
                                    tmp_u = rs_work_pw; rs_work_pw = rs_work_cw; rs_work_cw = tmp_u;
                                    tmp_u = rs_work_ph; rs_work_ph = rs_work_ch; rs_work_ch = tmp_u;
                                    tmp_u = rs_work_pfmt; rs_work_pfmt = rs_work_cfmt; rs_work_cfmt = tmp_u;
                                    tmp_u = rs_work_pusage; rs_work_pusage = rs_work_cusage; rs_work_cusage = tmp_u;
                                }
                                drawable_interp = nil;
                            }
                        } else {
                            drawable_interp = nil;
                        }
                        }
                    }
                }
            }
            if (!rs_handled && mfx_fg_enabled && mfx_fg_ok && has_snap && src && pipeline && fg_depth_r32f && fg_motion_snap) {
#if HAYT_HAVE_MFX_FG
                if (@available(macOS 26.0, *)) {
                    NSUInteger in_w = snap_w, in_h = snap_h;
                    NSUInteger out_w = src.width, out_h = src.height;
                    BOOL mfx_split = split;
                    id<MTLFXFrameInterpolator> fg = mfx_get_frame_interpolator(
                        src.pixelFormat, MTLPixelFormatR32Float, fg_motion_snap.pixelFormat,
                        mfx_split ? src.pixelFormat : MTLPixelFormatInvalid, src.pixelFormat,
                        in_w, in_h, out_w, out_h);
                    if (fg) fg_ui_color_extra_usage |= fg.colorTextureUsage;
                    // The native interpolator remains available if projection cannot encode.
                    if (mfx_split && (!fg || (src.usage & fg.uiTextureUsage) != fg.uiTextureUsage
                                      || (fg_curr_color.usage & fg.colorTextureUsage) != fg.colorTextureUsage
                                      || (fg_depth_r32f.usage & fg.depthTextureUsage) != fg.depthTextureUsage
                                      || (fg_motion_snap.usage & fg.motionTextureUsage) != fg.motionTextureUsage)) {
                        static dispatch_once_t m3_split_fb_once;
                        dispatch_once(&m3_split_fb_once, ^{
                            fprintf(stderr, "hayt_metal: FG UI split fallback (m3): fg=%d src_u=0x%lx/0x%lx cur_u=0x%lx/0x%lx\n",
                                    fg != nil, (unsigned long)src.usage, (unsigned long)(fg ? fg.uiTextureUsage : 0),
                                    (unsigned long)fg_curr_color.usage, (unsigned long)(fg ? fg.colorTextureUsage : 0));
                        });
                        BOOL keep_proj_split = fg_project_enabled && !fg_project_failed && fg_split_refusals < 8 && fg
                            && fg_project_color_format(src.pixelFormat)
                            && (fg_curr_color.usage & fg.colorTextureUsage) == fg.colorTextureUsage
                            && (fg_depth_r32f.usage & fg.depthTextureUsage) == fg.depthTextureUsage
                            && (fg_motion_snap.usage & fg.motionTextureUsage) == fg.motionTextureUsage;
                        mfx_split = NO;
                        if (!keep_proj_split) split = NO;
                        fg = mfx_get_frame_interpolator(src.pixelFormat, MTLPixelFormatR32Float,
                            fg_motion_snap.pixelFormat, MTLPixelFormatInvalid, src.pixelFormat, in_w, in_h, out_w, out_h);
                        if (fg) fg_ui_color_extra_usage |= fg.colorTextureUsage;
                    }
                    if (fg
                        && (fg_depth_r32f.usage & fg.depthTextureUsage) == fg.depthTextureUsage
                        && (fg_motion_snap.usage & fg.motionTextureUsage) == fg.motionTextureUsage) {
                        MTLTextureUsage col_u = MTLTextureUsageShaderRead | fg.colorTextureUsage;
                        MTLTextureUsage out_u = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget | fg.outputTextureUsage;
                        // A separate overlay plane already gives us the uncomposited scene.
                        // The normal history blit copies src into cur_c. Passing src as
                        // the comparison texture leaves all scene pixels eligible for
                        // projection. The overlay is drawn once on each drawable below.
                        BOOL fmt_ok = fg_project_color_format(src.pixelFormat);
                        BOOL separate = fg_project_enabled && !fg_project_failed && a->overlay && overlay_pipeline
                            && fg_project_size(in_w, in_h, out_w, out_h)
                            && fmt_ok && fg_project_match(src, src.pixelFormat, out_w, out_h, MTLTextureUsageShaderRead);
                        BOOL project = fg_project_enabled && !fg_project_failed && fmt_ok
                            && ((split && fg_project_size(in_w, in_h, out_w, out_h)
                                 && fg_project_match(src, src.pixelFormat, out_w, out_h, MTLTextureUsageShaderRead))
                                || separate);
                        if (project) out_u |= MTLTextureUsageShaderWrite;
                        BOOL cut = project && (fg_snap_reset || fg_snap_dt > 0.180f
                            || (fg_prev_time_ns && now_ns() - fg_prev_time_ns > 180000000ull));
                        int prev_matches = atomic_load_explicit(&fg_prev_ready, memory_order_acquire)
                            && fg_prev_split == split && !cut
                            && fg_prev_color != nil
                            && fg_prev_w == (u64)out_w && fg_prev_h == (u64)out_h
                            && fg_prev_fmt == (u64)src.pixelFormat
                            && (fg_prev_usage & (u64)col_u) == (u64)col_u;
                        fg_prev_split = split;
                        if (!prev_matches || !drawable_interp) {
                            fg_project_ready = fg_was_projected = NO;
                            id<MTLTexture> seed = mfx_ensure_private_tex(
                                &fg_prev_color, &fg_prev_w, &fg_prev_h, &fg_prev_fmt, &fg_prev_usage,
                                out_w, out_h, src.pixelFormat, col_u, nil);
                            if (seed) {
                                fg_seed_dst = seed;
                                fg_seeded_this_frame = 1;
                                atomic_store_explicit(&fg_prev_ready, 1, memory_order_release);
                                fg_need_reset = 1;
                                fg_timing_seed();
                            } else {
                                atomic_store_explicit(&fg_prev_ready, 0, memory_order_release);
                                fg_need_reset = 1;
                            }
                            drawable_interp = nil;
                        } else {
                            u64 now_fg = now_ns();
                            double elapsed_s = (fg_prev_time_ns > 0 && now_fg > fg_prev_time_ns)
                                ? (double)(now_fg - fg_prev_time_ns) * 1e-9 : (1.0 / 30.0);
                            double prev_ema = fg_ema_dt > 0.0 ? fg_ema_dt : (1.0 / 30.0);
                            fg_prev_time_ns = now_fg;
                            double gpu_s = fg_sample_gpu_s();
                            if (elapsed_s > 0.25) {
                                fg_need_reset = 1;
                                fg_ema_dt = 1.0 / 30.0;
                                spacing_load_reset(&fg_spacing_load);
                            } else {
                                double clamped_e = elapsed_s < 0.008 ? 0.008 : (elapsed_s > 0.125 ? 0.125 : elapsed_s);
                                fg_ema_dt = 0.85 * fg_ema_dt + 0.15 * clamped_e;
                            }
                            int hitch_skip = fg_hitch_skip_on();
                            int skip_interp = (hitch_skip && elapsed_s > prev_ema * 2.0 && elapsed_s > 0.080) || fg_too_fast();
                            int bail_hold = hitch_skip && elapsed_s > prev_ema * 1.35 && elapsed_s > 0.050;
                            if (skip_interp) {
                                // Severe frame hitch: skip interpolation across a discontinuous
                                // gap, re-seed history from this frame, and present immediately.
                                fg_seed_dst = fg_prev_color;
                                fg_seeded_this_frame = 1;
                                fg_need_reset = 1;
                                drawable_interp = nil;
                            } else {
                            if (fg_need_reset || fg_snap_reset) spacing_load_reset(&fg_spacing_load);
                            else spacing_load_update(&fg_spacing_load, elapsed_s, (double)a->waited_ns * 1e-9, gpu_s);
                            NSMutableArray *fg_retain = [NSMutableArray new];
                            id<MTLTexture> cur_c = mfx_ensure_private_tex(
                                &fg_curr_color, &fg_curr_w, &fg_curr_h, &fg_curr_fmt, &fg_curr_usage,
                                out_w, out_h, src.pixelFormat, col_u, fg_retain);
                            id<MTLTexture> out_c = mfx_ensure_private_tex(
                                &fg_interp_out, &fg_out_w, &fg_out_h, &fg_out_fmt, &fg_out_usage,
                                out_w, out_h, src.pixelFormat, out_u, fg_retain);
                            if (cur_c && out_c) {
                                residency_commit_dirty(NULL);

                                int clean = fg_clean();
                                float dt = (clean && fg_snap_dt > 0.0f && isfinite(fg_snap_dt)) ? fg_snap_dt : (float)elapsed_s;
                                if (dt < 0.004f) dt = 0.004f;
                                if (dt > 0.25f) dt = 0.25f;
                                double half_dt = fg_ema_dt * 0.35;
                                if (half_dt < 0.004) half_dt = 0.004;
                                if (half_dt > 0.014) half_dt = 0.014;

                                // MTLFXFrameInterpolator expects motionVectorScale in inputWidth x inputHeight
                                // pixel units and internally scales to outputWidth x outputHeight.
                                float mv_sx = fg_mv_scale_custom ? fg_mv_sx : fg_snap_mv_sx;
                                float mv_sy = fg_mv_scale_custom ? fg_mv_sy : fg_snap_mv_sy;
                                float near_p = (clean && isfinite(fg_snap_near) && fg_snap_near > 0.0f) ? fg_snap_near : 0.1f;
                                float far_p = (clean && isfinite(fg_snap_far) && fg_snap_far > near_p) ? fg_snap_far : 1000.0f;
                                float fov_d = (clean && isfinite(fg_snap_fov) && fg_snap_fov > 0.0f && fg_snap_fov < 180.0f) ? fg_snap_fov : 60.0f;

                                id<MTLCommandBuffer> cb_interp = [queue commandBuffer];
                                mtl4_sync_to_m3(cb_interp);
                                if (!split) {
                                    id<MTLBlitCommandEncoder> fg_blit = [cb_interp blitCommandEncoder];
                                    [fg_blit waitForFence:fence];
                                    [fg_blit copyFromTexture:src sourceSlice:0 sourceLevel:0
                                                sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(out_w, out_h, 1)
                                                   toTexture:cur_c destinationSlice:0 destinationLevel:0
                                           destinationOrigin:MTLOriginMake(0, 0, 0)];
                                    [fg_blit updateFence:fence];
                                    [fg_blit endEncoding];
                                }
                                BOOL reset_fg = fg_need_reset || fg_snap_reset;
                                BOOL risky = project && (reset_fg || atomic_load(&fg_motion_hold));
                                if (project) {
                                    static int last_risk = -1;
                                    static unsigned notices;
                                    if (risky != last_risk && notices < 24) {
                                        fprintf(stderr, "hayt_metal: motion guard frame=%llu %s\n", a->frame,
                                                risky ? "MetalFX (motion or reset)" : "projection eligible");
                                        ++notices;
                                    }
                                    last_risk = risky;
                                }
                                BOOL projected = project && !risky && fg_project_encode(cb_interp, fence, cur_c, fg_prev_color,
                                    src, out_c, fg_depth_r32f, fg_motion_snap, mv_sx, mv_sy, fov_d,
                                    fg_snap_depth_rev != 0, reset_fg);
                                BOOL repeated = !projected && split && !mfx_split;
                                fg_split_refused(split && !mfx_split && !reset_fg && !risky, projected);
                                if (repeated) {
                                    fg_project_ready = NO;
                                    fg_repeat_picture(cb_interp, fence, src, out_c);
                                } else if (!projected) {
                                    fg_project_ready = NO;
                                    fg.colorTexture = cur_c;
                                    fg.prevColorTexture = fg_prev_color;
                                    fg.depthTexture = fg_depth_r32f;
                                    fg.motionTexture = fg_motion_snap;
                                    // The cache keys on UI format. Unsplit entries never bind UI.
                                    if (mfx_split) {
                                        fg.uiTexture = src;
                                        fg.uiTextureComposited = YES;
                                    }
                                    fg.outputTexture = out_c;
                                    fg.motionVectorScaleX = mv_sx;
                                    fg.motionVectorScaleY = mv_sy;
                                    // `src` at present() has already been de-jittered by K_TEMPORAL_UPSCALE
                                    // (MTLFXTemporalScaler), so pass 0 jitter to MTLFXFrameInterpolator.
                                    fg.jitterOffsetX = 0.0f;
                                    fg.jitterOffsetY = 0.0f;
                                    fg.deltaTime = dt;
                                    fg.nearPlane = near_p;
                                    fg.farPlane = far_p;
                                    fg.fieldOfView = fov_d;
                                    fg.aspectRatio = (float)out_w / (float)out_h;
                                    fg.shouldResetHistory = reset_fg || fg_was_projected;
                                    fg.depthReversed = fg_snap_depth_rev ? YES : NO;
                                    fg.fence = fence;
                                    [fg encodeToCommandBuffer:cb_interp];
                                    fg.colorTexture = nil;
                                    fg.prevColorTexture = nil;
                                    fg.depthTexture = nil;
                                    fg.motionTexture = nil;
                                    if (mfx_split) fg.uiTexture = nil;
                                    fg.outputTexture = nil;
                                } else if (!fg_was_projected) {
                                    static dispatch_once_t notice;
                                    dispatch_once(&notice, ^{
                                        fprintf(stderr, "hayt_metal: projected interpolation active (%lux%lu to %lux%lu)\n",
                                            (unsigned long)in_w, (unsigned long)in_h,
                                            (unsigned long)out_w, (unsigned long)out_h);
                                    });
                                }
                                fg_was_projected = projected || repeated; // MetalFX starts afresh after either
                                fg_need_reset = 0;

                                u64 fg_seq = ++fg_interp_count;
                                if (fg_seq == 1) {
                                    fprintf(stderr,
                                            "hayt_metal: %s Frame Generation active (world=%lux%lu fmt=%lu, mv/depth=%lux%lu, mv_scale=%.2f,%.2f, near=%.3f far=%.1f fov=%.1f dt=%.4f, ui_split=%d, drawable=%lux%lu)\n",
                                            projected ? "Projected" : "MetalFX",
                                            (unsigned long)out_w, (unsigned long)out_h, (unsigned long)src.pixelFormat,
                                            (unsigned long)in_w, (unsigned long)in_h, mv_sx, mv_sy,
                                            near_p, far_p, fov_d, dt, (int)split,
                                            (unsigned long)drawable_interp.texture.width, (unsigned long)drawable_interp.texture.height);
                                }
                                if (mfx_split && !projected) {
                                    static dispatch_once_t m3_ui_split_once;
                                    dispatch_once(&m3_ui_split_once, ^{
                                        fprintf(stderr, "hayt_metal: FG single-plane UI split active (m3, %lux%lu fmt=%lu)\n",
                                                (unsigned long)out_w, (unsigned long)out_h, (unsigned long)src.pixelFormat);
                                    });
                                }

                                id<MTLTexture> itarget = drawable_interp.texture;
                                MTLRenderPassDescriptor *ipass = [MTLRenderPassDescriptor renderPassDescriptor];
                                ipass.colorAttachments[0].texture = itarget;
                                ipass.colorAttachments[0].storeAction = MTLStoreActionStore;
                                ipass.colorAttachments[0].loadAction = fit ? MTLLoadActionClear : MTLLoadActionDontCare;
                                if (fit) ipass.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
                                MTLViewport iviewport = picture_viewport(itarget.width, itarget.height, fit, picture_w, picture_h);
                                // The made frame goes through the spatial scaler as the real one does below
                                // (HAYT_METAL_PRESENT_FILTER=metalfx). Drawn nearest, every other frame was
                                // scaled another way than the real ones.
                                id<MTLTexture> iscaled = filter == 2
                                    ? fx_prepare(out_c, itarget.pixelFormat, iviewport.width, iviewport.height) : nil;
                                if (iscaled) {
                                    id<MTLBlitCommandEncoder> iblit = [cb_interp blitCommandEncoder];
                                    [iblit waitForFence:fence];
                                    [iblit copyFromTexture:out_c toTexture:fx_in];
                                    [iblit endEncoding];
                                    fx_scaler.colorTexture = fx_in;
                                    fx_scaler.outputTexture = fx_out;
                                    fx_scaler.inputContentWidth = fx_iw; fx_scaler.inputContentHeight = fx_ih;
                                    [fx_scaler encodeToCommandBuffer:cb_interp];
                                    fx_scaler.colorTexture = nil;
                                    fx_scaler.outputTexture = nil;
                                }
                                id<MTLRenderCommandEncoder> ienc = [cb_interp renderCommandEncoderWithDescriptor:ipass];
                                if (fit) set_picture_viewport(ienc, iviewport);
                                [ienc waitForFence:fence beforeStages:MTLRenderStageFragment];
                                // The guard compares pre-HUD scene colours; under UI split, the split
                                // variants compare src against cur_c and leave HUD texels untouched.
                                id<MTLRenderPipelineState> guard_pso = split ? fg_guard_split_pipeline : fg_guard_pipeline;
                                id<MTLRenderPipelineState> edge_pso = split ? fg_edge_split_pipeline : fg_edge_pipeline;
                                if (guard_pso && !reset_fg && (!split || src)) {
                                    BOOL edge = edge_pso && risky && !projected;
                                    replayGuard = !split && !iscaled && !edge;
                                    uint32_t linear = filter == 1;
                                    [ienc setRenderPipelineState:edge ? edge_pso : guard_pso];
                                    if (edge) {
                                        float params[4] = {mv_sx, mv_sy, fg_snap_depth_rev, 0};
                                        [ienc setFragmentTexture:fg_motion_snap atIndex:3];
                                        [ienc setFragmentTexture:fg_depth_r32f atIndex:4];
                                        if (split) [ienc setFragmentTexture:src atIndex:5];
                                        [ienc setFragmentBytes:params length:sizeof(params) atIndex:1];
                                        static dispatch_once_t notice;
                                        dispatch_once(&notice, ^{
                                            fprintf(stderr, "hayt_metal: FG motion edge guard active\n");
                                        });
                                    } else if (split) {
                                        [ienc setFragmentTexture:src atIndex:3];
                                    }
                                    [ienc setFragmentTexture:fg_prev_color atIndex:1];
                                    [ienc setFragmentTexture:cur_c atIndex:2];
                                    [ienc setFragmentBytes:&linear length:sizeof(linear) atIndex:0];
                                } else {
                                    [ienc setRenderPipelineState:(filter == 1 && present_linear_pipeline) ? present_linear_pipeline : pipeline];
                                }
                                [ienc setFragmentTexture:iscaled ?: out_c atIndex:0];
                                [ienc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                                if (a->overlay && overlay_pipeline) {
                                    [ienc setRenderPipelineState:overlay_pipeline];
                                    [ienc setFragmentTexture:OBJ(a->overlay) atIndex:0];
                                    [ienc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                                }
                                // The frame-rate overlay as the last real frame had it (its samples are the real frames').
                                if (fps_overlay_enabled() && fps_hud_pipeline && fg_hud_saved && fg_hud_tex) {
                                    fit_fps_hud_rect(&fg_hud_last, fg_hud_tex, itarget.width, iviewport.width, iviewport.height);
                                    [ienc setRenderPipelineState:fps_hud_pipeline];
                                    [ienc setVertexBytes:&fg_hud_last length:sizeof(fg_hud_last) atIndex:0];
                                    [ienc setFragmentTexture:fg_hud_tex atIndex:0];
                                    [ienc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
                                }
                                draw_panels(ienc, iviewport);
                                [ienc updateFence:fence afterStages:MTLRenderStageFragment];
                                [ienc endEncoding];

                                [fg_retain addObject:fg];
                                [drawable_interp addPresentedHandler:^(id<MTLDrawable> d) { al_shown(al_frame, 0, d.presentedTime); }];
                                u64 pace_id = before_fg ? a->frame : 0;
                                [cb_interp addCompletedHandler:^(id<MTLCommandBuffer> done) {
                                    const int al_well = done.status != MTLCommandBufferStatusError;
                                    al_pair_over('g', al_frame, al_well ? done.GPUStartTime : 0, al_well ? done.GPUEndTime : 0, al_well);
                                    (void)fg_retain;
                                    if (done.status == MTLCommandBufferStatusError) {
                                        if (error_word) atomic_fetch_add(error_word, 1);
                                        static _Atomic u64 fgsaid;
                                        if (atomic_fetch_add(&fgsaid, 1) < 4)
                                            fprintf(stderr, "hayt_metal: fg interp command buffer failed: code %ld, %s\n",
                                                    (long)done.error.code, done.error.localizedDescription.UTF8String ?: "?");
                                    } else if (gpu_word && done.status == MTLCommandBufferStatusCompleted
                                               && done.GPUEndTime > done.GPUStartTime && (done.GPUEndTime - done.GPUStartTime) < 60.0) {
                                        u64 cb_ns = (u64)((done.GPUEndTime - done.GPUStartTime) * 1e9);
                                        if (pace_id) fprintf(stderr, "pace32 interp frame=%llu projected=%d gpu_ns=%llu\n",
                                                             pace_id, (int)projected, cb_ns);
                                        atomic_fetch_add(gpu_word, cb_ns);
                                    }
                                }];
                                if (!bail_hold && spacing_enabled()) {
                                    int was_slow = spacing_slow;
                                    int vrr_high = spacing_display_vrr_high_hz();
                                    spacing_slow = spacing_load_active(&fg_spacing_load, was_slow && !reset_fg, vrr_high);
                                    if (spacing_slow) {
                                        spacing_note_active(vrr_high);
                                        half_dt = spacing_pair(drawable_interp, drawable, a->frame, fg_ema_dt,
                                                               reset_fg || !was_slow);
                                    } else if (was_slow) {
                                        os_unfair_lock_lock(&spacing_lock);
                                        spacing_delay(&spacing, 0, 1);
                                        os_unfair_lock_unlock(&spacing_lock);
                                    }
                                } else if (spacing_slow && !spacing_enabled()) {
                                    spacing_slow = 0;
                                    os_unfair_lock_lock(&spacing_lock);
                                    spacing_delay(&spacing, 0, 1);
                                    os_unfair_lock_unlock(&spacing_lock);
                                }
                                al_sends(al_frame, 0);
                                if (before_fg) pace_display(drawable_interp, a->frame, 1);
                                [cb_interp presentDrawable:drawable_interp];
                                AL_PART_M3(cb_interp);
                                commit_timed(cb_interp);
                                fg_note_shown_kind(HUD_FG_METALFX);

                                // Swap fg_prev_color <-> fg_curr_color for O(1) history handoff
                                // and keep the original composite for the paced real frame.
                                present_src = split ? src : cur_c;
                                id<MTLTexture> tmp_t = fg_prev_color; fg_prev_color = fg_curr_color; fg_curr_color = tmp_t;
                                u64 tmp_u;
                                tmp_u = fg_prev_w; fg_prev_w = fg_curr_w; fg_curr_w = tmp_u;
                                tmp_u = fg_prev_h; fg_prev_h = fg_curr_h; fg_curr_h = tmp_u;
                                tmp_u = fg_prev_fmt; fg_prev_fmt = fg_curr_fmt; fg_curr_fmt = tmp_u;
                                tmp_u = fg_prev_usage; fg_prev_usage = fg_curr_usage; fg_curr_usage = tmp_u;

                                if (bail_hold) {
                                    fg_paced_real = 0;
                                    fg_bailed = 1; // made all the same: the history stays
                                    fg_pace_dt = 0.0;
                                } else {
                                    fg_paced_real = 1;
                                    fg_pace_dt = half_dt;
                                }
                                drawable_interp = nil;
                            } else {
                                fg_idle(6, "no texture for the frames it works on");
                                drawable_interp = nil;
                            }
                            }
                        }
                    } else {
                        fg_idle(7, fg ? "the snapshot textures lack a usage the interpolator needs"
                                      : "the interpolator was not made for these sizes (see the creation failed line)");
                        drawable_interp = nil;
                    }
                } else {
                    drawable_interp = nil;
                }
#else
                (void)snap_w; (void)snap_h;
                drawable_interp = nil;
#endif
            } else if (!rs_handled) {
                // Frames without a temporal depth/MV snapshot (e.g. menus): reset history.
                atomic_store_explicit(&fg_prev_ready, 0, memory_order_release);
                fg_need_reset = 1;
                drawable_interp = nil;
                // A minute of pictures and never a snapshot: the world is not upscaled by MetalFX temporal.
                static u64 fg_bare;
                if (src && !fg_interp_count && ++fg_bare == 1800)
                    fg_idle(8, "1800 pictures shown and no MetalFX temporal upscale among them (frame generation "
                               "needs the temporal upscaler: upscaler = temporal in settings.ini, HAYT_FIDELITYFX_METALFX=temporal)");
            }
        }
        if (fg_project_enabled && !rs_history_advanced && !fg_seeded_this_frame && !fg_paced_real && !fg_bailed) {
            fg_drop_projection();
            atomic_store_explicit(&fg_prev_ready, 0, memory_order_release);
            fg_need_reset = 1;
        }
        id<MTLCommandBuffer> commands = [queue commandBuffer];
        mtl4_sync_to_m3(commands);
        // The first frame of a history: the presented picture is kept as the frame before the next.
        if (__builtin_expect(fg_seeded_this_frame && fg_seed_dst != nil && present_src != nil, 0)) {
            residency_commit_dirty(NULL);
            id<MTLBlitCommandEncoder> sblit = [commands blitCommandEncoder];
            [sblit waitForFence:fence];
            [sblit copyFromTexture:(split ? fg_curr_color : present_src) sourceSlice:0 sourceLevel:0
                      sourceOrigin:MTLOriginMake(0, 0, 0)
                        sourceSize:MTLSizeMake(present_src.width, present_src.height, 1)
                         toTexture:fg_seed_dst destinationSlice:0 destinationLevel:0
                 destinationOrigin:MTLOriginMake(0, 0, 0)];
            [sblit updateFence:fence];
            [sblit endEncoding];
        }
        id<MTLTexture> plane = pipeline ? present_src : nil;
        id<MTLTexture> scaled = (filter == 2 && plane) ? fx_prepare(plane, target.pixelFormat, viewport.width, viewport.height) : nil;
#ifdef HAYT_HAVE_FSR4
        // Counts presents: an upscale that does not follow the last one by one present starts FSR 4's history again.
        if (fsr4_requested() && atomic_fetch_add(&fsr4_presents, 1) == 1799 && !atomic_load(&fsr4_encoded))
            fprintf(stderr, "hayt_metal: FSR 4 requested but no neural frame encoded in 1800 presents; check the temporal input path\n");
#endif
        if (scaled) {
            id<MTLBlitCommandEncoder> blit = [commands blitCommandEncoder];
            [blit waitForFence:fence];
            [blit copyFromTexture:plane toTexture:fx_in];
            [blit endEncoding];
            fx_scaler.colorTexture = fx_in;
            fx_scaler.outputTexture = fx_out;
            fx_scaler.inputContentWidth = fx_iw; fx_scaler.inputContentHeight = fx_ih;
            [fx_scaler encodeToCommandBuffer:commands];
            fx_scaler.colorTexture = nil;
            fx_scaler.outputTexture = nil;
        }
        id<MTLRenderCommandEncoder> encoder = [commands renderCommandEncoderWithDescriptor:pass];
        if (fit) set_picture_viewport(encoder, viewport);
        // After every encoder submitted before it, and before the next frame
        // overwrites the presented texture (all untracked).
        [encoder waitForFence:fence beforeStages:MTLRenderStageFragment];
        if (pipeline) {
            [encoder setRenderPipelineState:(filter == 1 && present_linear_pipeline && !scaled) ? present_linear_pipeline : pipeline];
            [encoder setFragmentTexture:scaled ?: plane atIndex:0];
            [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            if (a->overlay && overlay_pipeline) {
                [encoder setRenderPipelineState:overlay_pipeline];
                [encoder setFragmentTexture:OBJ(a->overlay) atIndex:0];
                [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            }
        }
        if (fps_overlay_enabled() && fps_hud_pipeline) {
            struct fps_hud_uniform hud;
            int fg_hud_kind = mfx_redstone_enabled ? HUD_FG_REDSTONE
                : ((mfx_fg_enabled && mfx_fg_ok) ? HUD_FG_METALFX : HUD_FG_NONE);
            id<MTLTexture> hud_out = scaled ?: plane;
            uint32_t hud_pw = plane ? (uint32_t)plane.width : 0u;
            uint32_t hud_ph = plane ? (uint32_t)plane.height : 0u;
            uint32_t hud_ow = hud_out ? (uint32_t)hud_out.width : 0u;
            uint32_t hud_oh = hud_out ? (uint32_t)hud_out.height : 0u;
            id<MTLTexture> htex = update_fps_hud(&hud, fg_hud_kind, scaled != nil, a->pq != 0,
                                                 hud_pw, hud_ph, hud_ow, hud_oh,
                                                 target.width, viewport.width, viewport.height);
            if (htex) {
                fg_hud_last = hud;
                fg_hud_tex = htex;
                fg_hud_saved = 1;
                [encoder setRenderPipelineState:fps_hud_pipeline];
                [encoder setVertexBytes:&hud length:sizeof(hud) atIndex:0];
                [encoder setFragmentTexture:htex atIndex:0];
                [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
            }
        }
        draw_panels(encoder, viewport);
        [encoder updateFence:fence afterStages:MTLRenderStageFragment];
        [encoder endEncoding];
        if (replay_request(a->frame)) {
            const char *folder = getenv("HAYT_FRAME_DIR");
            NSString *path = folder && *folder ? [NSString stringWithFormat:@"%s/frame-%llu.wmf1", folder, a->frame] : nil;
            BOOL linear = filter == 1 && present_linear_pipeline && !scaled;
            id<MTLTexture> current = scaled ?: plane;
            NSMutableDictionary *inputs = [NSMutableDictionary dictionary];
            if (current) inputs[@"current"] = current;
            if (replayGuard && !scaled) {
                inputs[@"middle"] = fg_interp_out;
                inputs[@"previous"] = fg_curr_color;
                inputs[@"depth"] = fg_depth_r32f;
                inputs[@"motion"] = fg_motion_snap;
            }
            if (!current || !replay_capture(path, a->frame, commands, inputs, target.width, target.height,
                    linear, fit, linear ? present_linear_pipeline : pipeline,
                    replayGuard && !scaled ? fg_guard_pipeline : nil, fence, NO))
                fprintf(stderr, "frame capture unavailable: check output directory, existing frame, plane and texture formats\n");
        }
        int lv_frame = frame_levels_on() && pipeline && plane && !hdr_on();
        if (lv_frame) frame_levels(commands, plane);
        id<MTLTexture> vshot_tex = nil;
        NSString *vshot_path = nil;
        u64 vshot_frame = a->frame;
        int watch_slot = -1;
        uint64_t watch_seq = 0;
        if (pipeline && (scaled || plane)) {
            id<MTLTexture> ov_shot = (a->overlay && overlay_pipeline) ? OBJ(a->overlay) : nil;
            visual_shot_encode_m3(commands, fence, scaled ?: plane,
                (filter == 1 && present_linear_pipeline && !scaled) ? present_linear_pipeline : pipeline,
                ov_shot, overlay_pipeline,
                vshot_frame, &vshot_tex, &vshot_path);
            watch_slot = flash_watch_encode_m3(commands, fence, scaled ?: plane,
                (filter == 1 && present_linear_pipeline && !scaled) ? present_linear_pipeline : pipeline,
                ov_shot, overlay_pipeline, target.pixelFormat, vshot_frame, &watch_seq);
        }
        NSMutableArray<id<MTLAllocation>> *pres_defer_unres = defer_unresident_take();
        [commands addCompletedHandler:^(id<MTLCommandBuffer> done) {
            const int al_well = done.status != MTLCommandBufferStatusError;
            al_pair_over('p', al_frame, al_well ? done.GPUStartTime : 0, al_well ? done.GPUEndTime : 0, al_well);
            visual_shot_finish(vshot_tex, vshot_path, vshot_frame, done.status == MTLCommandBufferStatusCompleted);
            flash_watch_finish(watch_slot, watch_seq, done.status == MTLCommandBufferStatusCompleted);
            defer_unresident_drain(pres_defer_unres);
            if (done.status == MTLCommandBufferStatusError) {
                note_present_error(done.error);
                static _Atomic u64 psaid;
                if (atomic_fetch_add(&psaid, 1) < 4)
                    fprintf(stderr, "hayt_metal: present command buffer failed: code %ld, %s\n",
                            (long)done.error.code, done.error.localizedDescription.UTF8String ?: "?");
            }
        }];
        // With a frame made in between, the real one follows it by half a frame's time.
        if (!fg_paced_real && spacing_slow) {
            spacing_slow = 0;
            os_unfair_lock_lock(&spacing_lock);
            spacing_delay(&spacing, 0, 1);
            os_unfair_lock_unlock(&spacing_lock);
        }
        al_sends(al_frame, 1);
        [drawable addPresentedHandler:^(id<MTLDrawable> d) { al_shown(al_frame, 1, d.presentedTime); }];
        if (before_fg) pace_display(drawable, a->frame, 0);
        if (fg_paced_real) [commands presentDrawable:drawable afterMinimumDuration:fg_pace_dt];
        else [commands presentDrawable:drawable];
        mtl4_sync_from_m3(commands);
        AL_PART_M3(commands);
        commit_timed(commands);
        if (lv_frame) cap_present(lv_next - 1);
        pthread_mutex_unlock(&submit_lock);
        a->width = target.width;
        a->height = target.height;
        a->cpu_ns = now_ns() - start;
        a->ok = 1;
        if (before_fg) pace_frame(a->frame, a->pipes_left, before_real-before_fg, real_ns, 1);
    }
    return 0;
}

// Wine implements MEM_WRITE_WATCH by keeping untouched pages at Mach
// VM_PROT_READ while VirtualQuery reports PAGE_READWRITE (and
// VirtualProtect(PAGE_READWRITE) leaves VPROT_WRITEWATCH pages
// VM_PROT_READ). On Apple Silicon, newBufferWithBytesNoCopy maps
// VM_PROT_READ pages read-only in the GPU MMU, so a GPU write there
// faults. Lift any writable-max read-only Mach subregions before
// wrapping so every page receives a read-write GPU mapping.
// Returns how many subregions it lifted.
static int lift_readonly(u64 va, u64 len)
{
    int lifted = 0;
    mach_vm_address_t cur = (mach_vm_address_t)va;
    mach_vm_address_t end = cur + (mach_vm_address_t)len;
    natural_t depth = 0;
    while (cur < end) {
        mach_vm_address_t reg_addr = cur;
        mach_vm_size_t reg_size = 0;
        vm_region_submap_info_data_64_t info;
        mach_msg_type_number_t count = VM_REGION_SUBMAP_INFO_COUNT_64;
        kern_return_t kr = mach_vm_region_recurse(mach_task_self(), &reg_addr, &reg_size, &depth,
                                                  (vm_region_recurse_info_t)&info, &count);
        if (kr != KERN_SUCCESS || reg_size == 0) break;
        if (info.is_submap) {
            depth++;
            continue;
        }
        if (reg_addr >= end) break;
        mach_vm_address_t seg_start = reg_addr > cur ? reg_addr : cur;
        mach_vm_address_t seg_end = reg_addr + reg_size;
        if (seg_end > end) seg_end = end;
        if (seg_end <= cur) break;
        if ((info.protection & VM_PROT_READ) && !(info.protection & VM_PROT_WRITE)
            && (info.max_protection & VM_PROT_WRITE)) {
            if (mach_vm_protect(mach_task_self(), seg_start, seg_end - seg_start, FALSE,
                                info.protection | VM_PROT_WRITE) == KERN_SUCCESS)
                lifted++;
        }
        cur = seg_end;
        depth = 0;
    }
    return lifted;
}

// 4: wraps PE memory [va, va + len) as a shared, untracked Metal buffer with
// no copy, and makes it resident. Both ends must be page-aligned. Called with
// `ok` 2 the buffer is made and not made resident: call 17 does that, before
// the first submission whose work reaches it (HAYT_METAL_LAZY_RESIDENCY).
struct wrap_args { u64 va, len, ok, handle, gpu; };
enum { WRAP_RETRIES = 2 };
// HAYT_METAL_CPU_TIMES=1: where a wrap's time goes (lifting the Mach protections, creating the buffer, making it resident).
static _Atomic u64 wrap_split_ns[3];
static NTSTATUS wrap(void *p)
{
    struct wrap_args *a = p;
    int deferred = a->ok == 2;
    a->ok = 0;
    const int split_on = ct_on();
    u64 wt0 = split_on ? now_ns() : 0, wt1 = 0, wt2 = 0;
    @autoreleasepool {
        lift_readonly(a->va, a->len);
        if (split_on) wt1 = now_ns();
        id<MTLBuffer> b = [device newBufferWithBytesNoCopy:(void *)(uintptr_t)a->va length:a->len
                                                    options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked
                                                deallocator:nil];
        // HAYT_METAL_WRAP_RETRY=1: Wine's write watch can set pages read-only
        // again on another thread between the lift and the wrap, and newBufferWithBytesNoCopy then refuses the range,
        // whose views read nothing from then on. Lift again and retry, up to WRAP_RETRIES times, while a lift changes
        // something.
        static int retry_on = -1;
        if (retry_on < 0) { retry_on = hayt_env_on("HAYT_METAL_WRAP_RETRY"); }
        for (int k = 1; retry_on && !b && k <= WRAP_RETRIES; k++) {
            int lifted = lift_readonly(a->va, a->len);
            b = [device newBufferWithBytesNoCopy:(void *)(uintptr_t)a->va length:a->len
                                         options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked
                                     deallocator:nil];
            static _Atomic u64 retry_said;
            if (atomic_fetch_add(&retry_said, 1) < 16) {
                fprintf(stderr, "hayt_metal: wrap retry %d of %d (%d read-only subregions lifted again): %s\n",
                        k, WRAP_RETRIES, lifted, b ? "made" : "still refused");
            }
            if (!b && lifted == 0) break;
        }
        if (split_on) wt2 = now_ns();
        if (!b) {
            static _Atomic u64 refused;
            if (atomic_fetch_add(&refused, 1) < 4) {
                fprintf(stderr, "hayt_metal: refused wrap va=0x%llx len=0x%llx align_rem=0x%llx\n",
                        (unsigned long long)a->va, (unsigned long long)a->len,
                        (unsigned long long)(a->va & 0x3fffull));
                say_memory("a refused wrap");
            }
            return 0;
        }
        b.label = @"w";
        atomic_fetch_add(&mem_wrap, (long long)a->len);
        if (!deferred) make_resident(b);
        a->handle = hand_out(b);
        a->gpu = b.gpuAddress;
        a->ok = 1;
        if (split_on) {
            u64 wt3 = now_ns();
            atomic_fetch_add(&wrap_split_ns[0], wt1 - wt0);
            atomic_fetch_add(&wrap_split_ns[1], wt2 - wt1);
            atomic_fetch_add(&wrap_split_ns[2], wt3 - wt2);
        }
    }
    return 0;
}

// 17: makes a buffer wrapped without it (call 4 with `ok` 2) resident, and is back only when it is: the set is
// committed and asked to be resident here, not at the next submission. Work the GPU already has can reach the
// buffer the moment the caller names it (a page table entry is written in place), and one such submission failed
// with "Invalid Resource" when the buffer was only on the pending list. Making one resident that is already
// does nothing but that commit.
struct resident_args { u64 handle; };
static NTSTATUS resident(void *p)
{
    struct resident_args *a = p;
    @autoreleasepool {
        if (!a->handle) return 0;
        make_resident((id<MTLAllocation>)OBJ(a->handle));
        residency_commit_dirty("resident");
        // Attached to the queue or not: what is in flight was prepared before this buffer was in the set.
        keep_resident_all();
    }
    return 0;
}

// 5: releases a handle (any object this library handed out); a buffer or
// texture also leaves the residency set.
static void prune_empty_tex_heaps(void);
static void keep_heaps(NSUInteger out[3]);
struct release_args { u64 handle; };
// 34: releases `count` handles from `handles` (array of u64) in chunked autorelease pools.
struct release_batch_args { u64 handles; u64 count; };
