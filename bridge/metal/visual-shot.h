// Opt-in remote/lock-safe full-resolution Metal visual capture hook.
// Compiled into target/metal-*-visual via build-visual-bridge.py.
// Completely inactive (zero overhead) unless both HAYT_VISUAL_SHOT_DIR and
// HAYT_VISUAL_SHOT_TRIGGER are set to absolute paths.

#include <ctype.h>
#include <fcntl.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "flash-watch.h"

static int visual_shot_inited = 0;
static int visual_shot_on = 0;
static char visual_shot_dir_buf[1024];
static char visual_shot_trig_buf[1024];

static int visual_shot_rem = 0;
static int visual_shot_total = 0;
static int visual_shot_stride = 1;
static int visual_shot_skip = 0;
static int visual_shot_idx = 0;
static char visual_shot_label[128];

static dispatch_queue_t visual_shot_io_queue(void)
{
    static dispatch_queue_t q = nil;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        dispatch_queue_attr_t attr = dispatch_queue_attr_make_with_qos_class(
            DISPATCH_QUEUE_SERIAL, QOS_CLASS_UTILITY, 0);
        q = dispatch_queue_create("dev.hayt.visual-shot", attr);
    });
    return q;
}

static int visual_shot_enabled(void)
{
    if (__builtin_expect(!visual_shot_inited, 0)) {
#ifdef HAYT_BRIDGE_CONFIG_VERSION
        if (g_bridge_cfg_set && !g_bridge_cfg.visual_shot_enabled) {
            visual_shot_on = 0;
            visual_shot_inited = 1;
            return 0;
        }
#endif
        const char *d = getenv("HAYT_VISUAL_SHOT_DIR");
        const char *t = getenv("HAYT_VISUAL_SHOT_TRIGGER");
        if (d && d[0] == '/' && strlen(d) < sizeof(visual_shot_dir_buf) &&
            t && t[0] == '/' && strlen(t) < sizeof(visual_shot_trig_buf)) {
            strncpy(visual_shot_dir_buf, d, sizeof(visual_shot_dir_buf) - 1);
            visual_shot_dir_buf[sizeof(visual_shot_dir_buf) - 1] = '\0';
            strncpy(visual_shot_trig_buf, t, sizeof(visual_shot_trig_buf) - 1);
            visual_shot_trig_buf[sizeof(visual_shot_trig_buf) - 1] = '\0';
            visual_shot_on = 1;
        }
        visual_shot_inited = 1;
    }
    return visual_shot_on;
}

static int visual_shot_sanitize_label(const char *src, char *dst, size_t cap)
{
    size_t n = 0;
    if (!src || !*src || cap < 2) return 0;
    for (const char *p = src; *p && n + 1 < cap; ++p) {
        unsigned char c = (unsigned char)*p;
        if (isalnum(c) || c == '.' || c == '_' || c == '-') {
            dst[n++] = (char)c;
        }
    }
    dst[n] = '\0';
    if (n == 0 || strstr(dst, "..") != NULL || dst[0] == '.') return 0;
    return 1;
}

static void flash_watch_start(int minutes);

// Polls trigger file and advances burst state. Caller must hold submit_lock.
static NSString *visual_shot_next_path(void)
{
    if (!visual_shot_enabled()) return nil;
    if (access(visual_shot_trig_buf, F_OK) == 0) {
        int fd = open(visual_shot_trig_buf, O_RDONLY);
        char buf[256];
        ssize_t n = 0;
        if (fd >= 0) {
            n = read(fd, buf, sizeof(buf) - 1);
            close(fd);
        }
        unlink(visual_shot_trig_buf);
        if (n > 0) {
            buf[n] = '\0';
            char raw_label[128] = {0};
            int burst = 1;
            int stride = 1;
            int fields = sscanf(buf, "%127s %d %d", raw_label, &burst, &stride);
            if (fields >= 2 && !strcmp(raw_label, ".watch")) { // `hayt snap --watch`; no burst's label starts with a dot
                flash_watch_start(burst);
            } else if (fields >= 1) {
                char clean[97];
                if (visual_shot_sanitize_label(raw_label, clean, sizeof(clean))) {
                    if (burst < 1) burst = 1;
                    if (burst > 16) burst = 16;
                    if (stride < 1) stride = 1;
                    if (stride > 60) stride = 60;
                    strncpy(visual_shot_label, clean, sizeof(visual_shot_label) - 1);
                    visual_shot_label[sizeof(visual_shot_label) - 1] = '\0';
                    visual_shot_rem = burst;
                    visual_shot_total = burst;
                    visual_shot_stride = stride;
                    visual_shot_skip = 0;
                    visual_shot_idx = 0;
#ifdef HAYT_HUD_SNAP_TOAST
                    hud_flash_snap_toast(burst);
#endif
                }
            }
        }
    }
    if (visual_shot_rem <= 0) return nil;
    if (visual_shot_skip > 0) {
        visual_shot_skip--;
        return nil;
    }
    NSString *path = nil;
    if (visual_shot_total <= 1) {
        path = [NSString stringWithFormat:@"%s/%s.png", visual_shot_dir_buf, visual_shot_label];
    } else {
        path = [NSString stringWithFormat:@"%s/%s-b%d.png", visual_shot_dir_buf, visual_shot_label, visual_shot_idx];
    }
    visual_shot_rem--;
    visual_shot_idx++;
    visual_shot_skip = visual_shot_stride - 1;
    return path;
}

static int visual_shot_trigger_hotkey(void)
{
    if (!visual_shot_enabled()) return 0;
    static _Atomic int visual_shot_hk_seq;
    int seq = atomic_fetch_add(&visual_shot_hk_seq, 1) + 1;
    fprintf(stderr, "hayt-snap: id=snap-hk-%02d frames=6 stride=1 source=hotkey\n", seq);
#ifdef HAYT_HUD_SNAP_TOAST
    hud_flash_snap_toast(6);
#endif
    NSString *trigPath = [NSString stringWithUTF8String:visual_shot_trig_buf];
    NSString *payload = [NSString stringWithFormat:@"snap-hk-%02d 6 1\n", seq];
    dispatch_async(visual_shot_io_queue(), ^{
        @autoreleasepool {
            if (!trigPath) return;
            NSString *tmpPath = [trigPath stringByAppendingString:@".hk.tmp"];
            NSError *err = nil;
            if ([payload writeToFile:tmpPath atomically:NO encoding:NSUTF8StringEncoding error:&err]) {
                if (rename(tmpPath.UTF8String, trigPath.UTF8String) != 0) {
                    unlink(tmpPath.UTF8String);
                }
            }
        }
    });
    return 1;
}

static id<MTLTexture> visual_shot_make_tex(id<MTLDevice> dev, NSUInteger w, NSUInteger h)
{
    if (!dev || w == 0 || h == 0) return nil;
    if (w > 3840 || h > 2160) {
        double sx = 3840.0 / (double)w;
        double sy = 2160.0 / (double)h;
        double s = sx < sy ? sx : sy;
        w = (NSUInteger)(w * s);
        h = (NSUInteger)(h * s);
        if (w == 0) w = 1;
        if (h == 0) h = 1;
    }
    MTLTextureDescriptor *desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                    width:w
                                                                                   height:h
                                                                                mipmapped:NO];
    desc.storageMode = MTLStorageModeShared;
    desc.usage = MTLTextureUsageRenderTarget;
    return [dev newTextureWithDescriptor:desc];
}

static int visual_shot_fg_enabled(void)
{
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("HAYT_VISUAL_SHOT_FG");
        on = (e && !strcmp(e, "1")) ? 1 : 0;
    }
    return on;
}

static NSString *visual_shot_fg_path_for(NSString *real_path)
{
    if (!real_path || ![real_path hasSuffix:@".png"]) return nil;
    return [[real_path substringToIndex:real_path.length - 4] stringByAppendingString:@"-fg.png"];
}

#if HAYT_HAVE_MTL4
static BOOL visual_shot_draw_mtl4(
    id<MTL4CommandBuffer> cb,
    id<MTL4ArgumentTable> at_v,
    id<MTL4ArgumentTable> at_f,
    id<MTLTexture> src,
    id<MTLRenderPipelineState> pipe,
    id<MTLTexture> overlay_tex,
    id<MTLRenderPipelineState> overlay_pipe,
    NSMutableArray *retain_arr,
    id<MTLTexture> shot_tex) API_AVAILABLE(macos(26.0))
{
    MTL4RenderPassDescriptor *spass = [MTL4RenderPassDescriptor new];
    spass.colorAttachments[0].texture = shot_tex;
    spass.colorAttachments[0].loadAction = MTLLoadActionDontCare;
    spass.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTL4RenderCommandEncoder> senc = [cb renderCommandEncoderWithDescriptor:spass];
    if (!senc) return NO;
    [senc setArgumentTable:at_v atStages:MTLRenderStageVertex];
    [senc setArgumentTable:at_f atStages:MTLRenderStageFragment];
    [senc setRenderPipelineState:pipe];
    [at_f setTexture:src.gpuResourceID atIndex:0];
    [senc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    if (overlay_tex && overlay_pipe) {
        if (retain_arr) [retain_arr addObject:overlay_tex];
        [senc setRenderPipelineState:overlay_pipe];
        [at_f setTexture:overlay_tex.gpuResourceID atIndex:0];
        [senc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    }
    [senc endEncoding];
    return YES;
}

static void visual_shot_encode_mtl4_path(
    id<MTL4CommandBuffer> cb,
    id<MTL4ArgumentTable> at_v,
    id<MTL4ArgumentTable> at_f,
    id<MTLTexture> src,
    id<MTLRenderPipelineState> pipe,
    id<MTLTexture> overlay_tex,
    id<MTLRenderPipelineState> overlay_pipe,
    u64 frame_id,
    NSString *path,
    NSMutableArray *retain_arr,
    NSMutableArray *__strong *unres_arr,
    id<MTLTexture> __strong *out_tex,
    NSString *__strong *out_path) API_AVAILABLE(macos(26.0))
{
    (void)frame_id;
    if (!visual_shot_enabled() || !cb || !src || !pipe || !path || !out_tex || !out_path) return;
    id<MTLTexture> shot_tex = visual_shot_make_tex(device, src.width, src.height);
    if (!shot_tex) {
        fprintf(stderr, "hayt_metal: visual shot alloc failed for %s\n", path.UTF8String);
        return;
    }
    make_resident(shot_tex);
    if (retain_arr) [retain_arr addObject:shot_tex];
    if (unres_arr) {
        if (!*unres_arr) *unres_arr = [NSMutableArray new];
        [*unres_arr addObject:shot_tex];
    }
    if (!visual_shot_draw_mtl4(cb, at_v, at_f, src, pipe, overlay_tex, overlay_pipe, retain_arr, shot_tex)) return;
    *out_tex = shot_tex;
    *out_path = path;
}

static void visual_shot_encode_mtl4(
    id<MTL4CommandBuffer> cb,
    id<MTL4ArgumentTable> at_v,
    id<MTL4ArgumentTable> at_f,
    id<MTLTexture> src,
    id<MTLRenderPipelineState> pipe,
    id<MTLTexture> overlay_tex,
    id<MTLRenderPipelineState> overlay_pipe,
    u64 frame_id,
    NSMutableArray *retain_arr,
    NSMutableArray *__strong *unres_arr,
    id<MTLTexture> __strong *out_tex,
    NSString *__strong *out_path) API_AVAILABLE(macos(26.0))
{
    if (!visual_shot_enabled() || !cb || !src || !pipe || !out_tex || !out_path) return;
    NSString *path = visual_shot_next_path();
    if (!path) return;
    visual_shot_encode_mtl4_path(cb, at_v, at_f, src, pipe, overlay_tex, overlay_pipe, frame_id, path, retain_arr, unres_arr, out_tex, out_path);
}
#endif

static BOOL visual_shot_draw_m3(
    id<MTLCommandBuffer> cb,
    id<MTLFence> fence,
    id<MTLTexture> src,
    id<MTLRenderPipelineState> pipe,
    id<MTLTexture> overlay_tex,
    id<MTLRenderPipelineState> overlay_pipe,
    id<MTLTexture> shot_tex)
{
    MTLRenderPassDescriptor *spass = [MTLRenderPassDescriptor renderPassDescriptor];
    spass.colorAttachments[0].texture = shot_tex;
    spass.colorAttachments[0].loadAction = MTLLoadActionDontCare;
    spass.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> senc = [cb renderCommandEncoderWithDescriptor:spass];
    if (!senc) return NO;
    if (fence) [senc waitForFence:fence beforeStages:MTLRenderStageFragment];
    [senc setRenderPipelineState:pipe];
    [senc setFragmentTexture:src atIndex:0];
    [senc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    if (overlay_tex && overlay_pipe) {
        [senc setRenderPipelineState:overlay_pipe];
        [senc setFragmentTexture:overlay_tex atIndex:0];
        [senc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    }
    [senc endEncoding];
    return YES;
}

static void visual_shot_encode_m3(
    id<MTLCommandBuffer> cb,
    id<MTLFence> fence,
    id<MTLTexture> src,
    id<MTLRenderPipelineState> pipe,
    id<MTLTexture> overlay_tex,
    id<MTLRenderPipelineState> overlay_pipe,
    u64 frame_id,
    id<MTLTexture> __strong *out_tex,
    NSString *__strong *out_path)
{
    (void)frame_id;
    if (!visual_shot_enabled() || !cb || !src || !pipe || !out_tex || !out_path) return;
    NSString *path = visual_shot_next_path();
    if (!path) return;
    id<MTLTexture> shot_tex = visual_shot_make_tex(device, src.width, src.height);
    if (!shot_tex) {
        fprintf(stderr, "hayt_metal: visual shot alloc failed for %s\n", path.UTF8String);
        return;
    }
    if (!visual_shot_draw_m3(cb, fence, src, pipe, overlay_tex, overlay_pipe, shot_tex)) return;
    *out_tex = shot_tex;
    *out_path = path;
}

static void visual_shot_finish(id<MTLTexture> tex, NSString *path, u64 frame_id, BOOL ok)
{
    if (!tex || !path || !ok) return;
    NSUInteger w = tex.width;
    NSUInteger h = tex.height;
    NSUInteger row = w * 4;
    NSMutableData *raw = [NSMutableData dataWithLength:row * h];
    if (!raw) return;
    [tex getBytes:raw.mutableBytes
      bytesPerRow:row
       fromRegion:MTLRegionMake2D(0, 0, w, h)
      mipmapLevel:0];
    dispatch_async(visual_shot_io_queue(), ^{
        @autoreleasepool {
            NSBitmapImageRep *rep = [[NSBitmapImageRep alloc]
                initWithBitmapDataPlanes:NULL
                              pixelsWide:(NSInteger)w
                              pixelsHigh:(NSInteger)h
                           bitsPerSample:8
                         samplesPerPixel:4
                                hasAlpha:YES
                                isPlanar:NO
                          colorSpaceName:NSDeviceRGBColorSpace
                             bytesPerRow:(NSInteger)row
                            bitsPerPixel:32];
            if (!rep || !rep.bitmapData) {
                fprintf(stderr, "hayt_metal: visual shot bitmap alloc failed: %s\n", path.UTF8String);
                return;
            }
            const uint8_t *src = (const uint8_t *)raw.bytes;
            uint8_t *dst = rep.bitmapData;
            NSUInteger total = row * h;
            for (NSUInteger i = 0; i < total; i += 4) {
                dst[i] = src[i + 2];
                dst[i + 1] = src[i + 1];
                dst[i + 2] = src[i];
                dst[i + 3] = 255;
            }
            NSData *png = [rep representationUsingType:NSBitmapImageFileTypePNG properties:@{}];
            if (!png) {
                fprintf(stderr, "hayt_metal: visual shot PNG encode failed: %s\n", path.UTF8String);
                return;
            }
            NSString *tmpPath = [path stringByAppendingString:@".tmp"];
            NSError *err = nil;
            if (![png writeToFile:tmpPath options:0 error:&err]) {
                fprintf(stderr, "hayt_metal: visual shot write failed (%s): %s\n",
                        tmpPath.UTF8String, err.localizedDescription.UTF8String ?: "?");
                return;
            }
            if (rename(tmpPath.UTF8String, path.UTF8String) != 0) {
                unlink(tmpPath.UTF8String);
                fprintf(stderr, "hayt_metal: visual shot rename failed: %s\n", path.UTF8String);
                return;
            }
            fprintf(stderr, "hayt_metal: visual shot saved %s (%lux%lu frame=%llu)\n",
                    path.UTF8String, (unsigned long)w, (unsigned long)h, (unsigned long long)frame_id);
        }
    });
}

// The flash watch (flash-watch.h). `hayt snap --watch 5` starts it for five minutes; without that nothing here runs or takes
// memory. Each rendered picture is drawn into one of FW_SLOTS shared textures (about 120 MB at 1440p) and judged on a queue of
// its own; the present path never waits, a picture that finds its slot still in use is left out. The pictures around a find
// are saved as watch-NN-b0.png and so on, the names `hayt bench flicker` reads. They stay in this Mac's snaps folder.
enum { FW_MOST = 24 }; // finds saved a watch: then it ends by itself
static id<MTLTexture> fw_tex[FW_SLOTS];
static _Atomic int fw_busy[FW_SLOTS], fw_on, fw_missed;
static u64 fw_frame[FW_SLOTS];
// Under submit_lock:
static NSUInteger fw_w[FW_SLOTS], fw_h[FW_SLOTS]; // of the picture; a very large one is saved smaller
static int fw_resident[FW_SLOTS], fw_kept;
static unsigned fw_next;
static uint64_t fw_seq, fw_until;
// On the watch's queue:
static FwWatch *fw_watch;
static int fw_finds, fw_total;

static dispatch_queue_t flash_watch_queue(void)
{
    static dispatch_queue_t q = nil;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        q = dispatch_queue_create("dev.hayt.flash-watch",
            dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_UTILITY, 0));
    });
    return q;
}

// Gives back the pictures held, and says what there was. On the watch's queue.
static void flash_watch_clear(void)
{
    if (!fw_watch) return;
    fprintf(stderr, "hayt-watch: over: %u pictures, %u with the camera moving (not judged), %d left out, %d finds\n",
            fw_watch->judged, fw_watch->moving, atomic_exchange(&fw_missed, 0), fw_finds);
    for (uint32_t i = 0; i < fw_watch->n; i++) atomic_store(&fw_busy[fw_watch->held[i]], 0);
    free(fw_watch);
    fw_watch = NULL;
}

// `minutes` 0 ends it. Under submit_lock.
static void flash_watch_start(int minutes)
{
    if (minutes > 60) minutes = 60;
    const int on = minutes > 0;
    atomic_store(&fw_on, on);
    fw_until = clock_gettime_nsec_np(CLOCK_UPTIME_RAW) + (uint64_t)(on ? minutes : 0) * 60000000000ull;
    dispatch_async(flash_watch_queue(), ^{
        flash_watch_clear();
        fw_finds = 0;
        if (!on) return;
        fw_watch = calloc(1, sizeof *fw_watch);
        if (!fw_watch) atomic_store(&fw_on, 0);
        else fprintf(stderr, "hayt-watch: on for %d min; it judges only while the camera is still or slow\n", minutes);
    });
}

// The slot for a picture of this size, or -1. Under submit_lock, once a present.
static int flash_watch_slot(NSUInteger w, NSUInteger h, MTLPixelFormat target)
{
    if (atomic_load(&fw_on) && clock_gettime_nsec_np(CLOCK_UPTIME_RAW) >= fw_until) flash_watch_start(0);
    if (!atomic_load(&fw_on)) {
        for (int i = 0; fw_kept && i < FW_SLOTS; i++) {
            if (!fw_tex[i] || atomic_load(&fw_busy[i])) continue;
#if HAYT_HAVE_MTL4
            if (fw_resident[i]) unresident(fw_tex[i]);
#endif
            fw_tex[i] = nil;
            fw_resident[i] = 0;
            fw_kept--;
        }
        return -1;
    }
    if (target != MTLPixelFormatBGRA8Unorm) { // the present programs are made for the screen's format
        fprintf(stderr, "hayt-watch: not with HDR: turn it off and start the watch again\n");
        flash_watch_start(0);
        return -1;
    }
    fw_seq++;
    const int slot = (int)(fw_next % FW_SLOTS);
    if (atomic_load(&fw_busy[slot])) { atomic_fetch_add(&fw_missed, 1); return -1; }
    id<MTLTexture> old = fw_tex[slot];
    if (!old || fw_w[slot] != w || fw_h[slot] != h) {
#if HAYT_HAVE_MTL4
        if (old && fw_resident[slot]) unresident(old);
#endif
        if (old) fw_kept--;
        fw_resident[slot] = 0;
        fw_tex[slot] = visual_shot_make_tex(device, w, h);
        if (!fw_tex[slot]) return -1;
        fw_kept++;
        fw_w[slot] = w;
        fw_h[slot] = h;
    }
    return slot;
}

#if HAYT_HAVE_MTL4
static int flash_watch_encode_mtl4(
    id<MTL4CommandBuffer> cb, id<MTL4ArgumentTable> at_v, id<MTL4ArgumentTable> at_f, id<MTLTexture> src,
    id<MTLRenderPipelineState> pipe, id<MTLTexture> overlay_tex, id<MTLRenderPipelineState> overlay_pipe,
    MTLPixelFormat target, u64 frame_id, NSMutableArray *retain_arr, uint64_t *seq) API_AVAILABLE(macos(26.0))
{
    if (!visual_shot_enabled()) return -1;
    const int slot = flash_watch_slot(src.width, src.height, target);
    if (slot < 0) return -1;
    if (!fw_resident[slot]) { make_resident(fw_tex[slot]); fw_resident[slot] = 1; }
    if (!visual_shot_draw_mtl4(cb, at_v, at_f, src, pipe, overlay_tex, overlay_pipe, retain_arr, fw_tex[slot])) return -1;
    atomic_store(&fw_busy[slot], 1);
    fw_frame[slot] = frame_id;
    *seq = fw_seq;
    fw_next++;
    return slot;
}
#endif

static int flash_watch_encode_m3(
    id<MTLCommandBuffer> cb, id<MTLFence> fence, id<MTLTexture> src,
    id<MTLRenderPipelineState> pipe, id<MTLTexture> overlay_tex, id<MTLRenderPipelineState> overlay_pipe,
    MTLPixelFormat target, u64 frame_id, uint64_t *seq)
{
    if (!visual_shot_enabled()) return -1;
    const int slot = flash_watch_slot(src.width, src.height, target);
    if (slot < 0) return -1;
    if (!visual_shot_draw_m3(cb, fence, src, pipe, overlay_tex, overlay_pipe, fw_tex[slot])) return -1;
    atomic_store(&fw_busy[slot], 1);
    fw_frame[slot] = frame_id;
    *seq = fw_seq;
    fw_next++;
    return slot;
}

// The GPU is done with the picture in `slot`.
static void flash_watch_finish(int slot, uint64_t seq, BOOL ok)
{
    if (slot < 0) return;
    dispatch_async(flash_watch_queue(), ^{
        @autoreleasepool {
            FwWatch *const w = fw_watch;
            if (!ok || !w || !atomic_load(&fw_on)) { atomic_store(&fw_busy[slot], 0); return; }
            id<MTLTexture> tex = fw_tex[slot];
            const NSUInteger width = tex.width, height = tex.height;
            FwPic *pic = &w->pic[slot];
            uint8_t *row = malloc(width * 4);
            if (!row) { atomic_store(&fw_busy[slot], 0); return; }
            uint16_t sum[3][FW_W];
            for (uint32_t y = 0; y < FW_H; y++) for (uint32_t q = 0; q < 2; q++) {
                [tex getBytes:row bytesPerRow:width * 4 fromRegion:MTLRegionMake2D(0, fw_row_at(y, q, (uint32_t)height), width, 1) mipmapLevel:0];
                fw_row(pic, y, q, row, (uint32_t)width, sum);
            }
            free(row);
            pic->seq = seq;
            FwHit hit;
            if (fw_take(w, (uint32_t)slot, &hit)) {
                fw_finds++;
                fw_total++;
                const uint32_t n = hit.len + 2, first = w->n - n;
                fprintf(stderr, "hayt-watch: id=watch-%02d frame=%llu pictures=%u kind=%s cells=%u of %d area=%u,%u-%u,%u%%\n",
                        fw_total, (unsigned long long)fw_frame[w->held[first + 1]], hit.len, hit.black ? "black" : "other",
                        hit.cells, FW_CX * FW_CY, hit.x0, hit.y0, hit.x1, hit.y1);
                for (uint32_t i = 0; i < n; i++) {
                    const int s = w->held[first + i];
                    visual_shot_finish(fw_tex[s], [NSString stringWithFormat:@"%s/watch-%02d-b%u.png", visual_shot_dir_buf, fw_total, i], fw_frame[s], YES);
                }
                if (fw_finds >= FW_MOST) {
                    fprintf(stderr, "hayt-watch: %d finds saved, that is enough\n", FW_MOST);
                    atomic_store(&fw_on, 0);
                    flash_watch_clear();
                    return;
                }
            }
            const int free_slot = fw_drop(w);
            if (free_slot >= 0) atomic_store(&fw_busy[free_slot], 0);
        }
    });
}
