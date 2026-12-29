#import <AVFoundation/AVFoundation.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

// One stream and its own reader: with both outputs on one AVAssetReader, reading one stream far ahead
// of the other can block it.
typedef struct {
    AVAssetTrack *track;
    AVAssetReader *reader;
    AVAssetReaderTrackOutput *out;
    int64_t next_100ns; // where this stream resumes if its reader is rebuilt
    int32_t format;     // video: 0 BGRA, 1 NV12. audio: 0 int16, 1 float32.
} AvfStream;

typedef struct {
    AVURLAsset *asset;
    AvfStream stream[2]; // 0 video, 1 audio
    int32_t width;
    int32_t height;
    int32_t audio_rate;
    int32_t audio_channels;
    int64_t duration_100ns;
} AvfHandle;

static int64_t avf_100ns(CMTime t) {
    return CMTIME_IS_NUMERIC(t) ? (int64_t)(CMTimeGetSeconds(t) * 10000000.0) : 0;
}

// (Re)starts stream `idx` at `pos` in `format`. The old reader stays if this fails.
static int32_t avf_start(AvfHandle *h, int32_t idx, int64_t pos, int32_t format) {
    AvfStream *s = &h->stream[idx];
    if (!s->track) return -1;
    NSError *err = nil;
    AVAssetReader *reader = [[AVAssetReader alloc] initWithAsset:h->asset error:&err];
    if (!reader) return -1;
    if (pos > 0) {
        reader.timeRange = CMTimeRangeMake(CMTimeMake(pos, 10000000), kCMTimePositiveInfinity);
    }
    NSDictionary *settings;
    if (idx == 0) {
        OSType pix = format == 1 ? kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
                                 : kCVPixelFormatType_32BGRA;
        settings = @{ (id)kCVPixelBufferPixelFormatTypeKey: @(pix) };
    } else {
        settings = @{
            AVFormatIDKey: @(kAudioFormatLinearPCM),
            AVLinearPCMBitDepthKey: @(format == 1 ? 32 : 16),
            AVLinearPCMIsFloatKey: @(format == 1),
            AVLinearPCMIsBigEndianKey: @NO,
            AVLinearPCMIsNonInterleaved: @NO,
        };
    }
    AVAssetReaderTrackOutput *out =
        [[AVAssetReaderTrackOutput alloc] initWithTrack:s->track outputSettings:settings];
    out.alwaysCopiesSampleData = YES;
    if (![reader canAddOutput:out]) return -1;
    [reader addOutput:out];
    if (![reader startReading]) return -1;
    [s->reader cancelReading];
    s->reader = reader;
    s->out = out;
    s->format = format;
    s->next_100ns = pos;
    return 0;
}

void avf_close(void *handle);

void *avf_open(
    const char *path,
    int32_t *out_w,
    int32_t *out_h,
    int32_t *out_has_video,
    int32_t *out_has_audio,
    int32_t *out_audio_rate,
    int32_t *out_audio_ch,
    int64_t *out_duration_100ns
) {
    if (!path) return NULL;
    @autoreleasepool {
        NSString *nsPath = [NSString stringWithUTF8String:path];
        if (!nsPath) return NULL;
        NSURL *url = [NSURL fileURLWithPath:nsPath];
        AVURLAsset *asset = [AVURLAsset URLAssetWithURL:url options:nil];
        if (!asset) return NULL;

        AvfHandle *h = (AvfHandle *)calloc(1, sizeof(AvfHandle));
        if (!h) return NULL;
        h->asset = asset;
        h->duration_100ns = avf_100ns(asset.duration);

        AVAssetTrack *vt = [asset tracksWithMediaType:AVMediaTypeVideo].firstObject;
        if (vt) {
            // The reader hands out pixel buffers as stored: no preferredTransform applied.
            h->width = (int32_t)vt.naturalSize.width;
            h->height = (int32_t)vt.naturalSize.height;
            h->stream[0].track = vt;
            if (avf_start(h, 0, 0, 0) != 0) h->stream[0].track = nil;
        }
        AVAssetTrack *at = [asset tracksWithMediaType:AVMediaTypeAudio].firstObject;
        if (at) {
            CMAudioFormatDescriptionRef fd =
                (__bridge CMAudioFormatDescriptionRef)at.formatDescriptions.firstObject;
            const AudioStreamBasicDescription *asbd =
                fd ? CMAudioFormatDescriptionGetStreamBasicDescription(fd) : NULL;
            if (asbd) {
                h->audio_rate = (int32_t)asbd->mSampleRate;
                h->audio_channels = (int32_t)asbd->mChannelsPerFrame;
            }
            h->stream[1].track = at;
            if (avf_start(h, 1, 0, 0) != 0) h->stream[1].track = nil;
        }
        if (!h->stream[0].track && !h->stream[1].track) {
            avf_close(h);
            return NULL;
        }

        if (out_w) *out_w = h->width;
        if (out_h) *out_h = h->height;
        if (out_has_video) *out_has_video = h->stream[0].track != nil;
        if (out_has_audio) *out_has_audio = h->stream[1].track != nil;
        if (out_audio_rate) *out_audio_rate = h->audio_rate;
        if (out_audio_ch) *out_audio_ch = h->audio_channels;
        if (out_duration_100ns) *out_duration_100ns = h->duration_100ns;
        return h;
    }
}

int32_t avf_seek(void *handle, int64_t pos_100ns) {
    if (!handle || pos_100ns < 0) return -1;
    AvfHandle *h = (AvfHandle *)handle;
    int32_t rc = 0;
    @autoreleasepool {
        for (int32_t i = 0; i < 2; i++) {
            if (h->stream[i].track && avf_start(h, i, pos_100ns, h->stream[i].format) != 0) rc = -1;
        }
    }
    return rc;
}

int32_t avf_set_format(void *handle, int32_t stream_idx, int32_t format) {
    if (!handle || stream_idx < 0 || stream_idx > 1) return -1;
    AvfHandle *h = (AvfHandle *)handle;
    AvfStream *s = &h->stream[stream_idx];
    if (s->format == format) return 0;
    @autoreleasepool {
        return avf_start(h, stream_idx, s->next_100ns, format);
    }
}

// Returns: 0 = got sample, 1 = EOF, -1 = error.
int32_t avf_read_sample(
    void *handle,
    int32_t stream_idx,
    uint8_t **out_data,
    uint32_t *out_len,
    int64_t *out_ts_100ns,
    int64_t *out_dur_100ns
) {
    if (!handle || stream_idx < 0 || stream_idx > 1 || !out_data || !out_len) return -1;
    *out_data = NULL;
    *out_len = 0;
    if (out_ts_100ns) *out_ts_100ns = 0;
    if (out_dur_100ns) *out_dur_100ns = 0;

    AvfHandle *h = (AvfHandle *)handle;
    AvfStream *s = &h->stream[stream_idx];
    if (!s->out) return -1;
    @autoreleasepool {
        CMSampleBufferRef sb;
        // Marker buffers carry no samples.
        while ((sb = [s->out copyNextSampleBuffer]) && CMSampleBufferGetNumSamples(sb) == 0) {
            CFRelease(sb);
        }
        if (!sb) {
            return s->reader.status == AVAssetReaderStatusFailed ? -1 : 1;
        }
        int64_t ts = avf_100ns(CMSampleBufferGetPresentationTimeStamp(sb));
        int64_t dur = avf_100ns(CMSampleBufferGetDuration(sb));
        if (dur <= 0) {
            // Decoded video buffers often carry no duration.
            float fps = s->track.nominalFrameRate;
            if (stream_idx == 0 && fps > 0) {
                dur = (int64_t)(10000000.0 / fps);
            } else if (stream_idx == 1 && h->audio_rate > 0) {
                dur = CMSampleBufferGetNumSamples(sb) * 10000000LL / h->audio_rate;
            }
        }
        uint8_t *buf = NULL;
        size_t total = 0;

        if (stream_idx == 0) {
            CVImageBufferRef img = CMSampleBufferGetImageBuffer(sb);
            if (!img) {
                CFRelease(sb);
                return -1;
            }
            CVPixelBufferLockBaseAddress(img, kCVPixelBufferLock_ReadOnly);
            if (s->format == 1) {
                // NV12: the Y plane, then the interleaved UV plane, rows packed tight.
                size_t row[2], rows[2];
                for (size_t p = 0; p < 2; p++) {
                    row[p] = CVPixelBufferGetWidthOfPlane(img, p) * (p + 1);
                    rows[p] = CVPixelBufferGetHeightOfPlane(img, p);
                    total += row[p] * rows[p];
                }
                buf = (uint8_t *)malloc(total);
                uint8_t *dst = buf;
                for (size_t p = 0; buf && p < 2; p++) {
                    const uint8_t *src = (const uint8_t *)CVPixelBufferGetBaseAddressOfPlane(img, p);
                    size_t stride = CVPixelBufferGetBytesPerRowOfPlane(img, p);
                    for (size_t y = 0; y < rows[p]; y++, dst += row[p]) {
                        memcpy(dst, src + y * stride, row[p]);
                    }
                }
            } else {
                size_t ht = CVPixelBufferGetHeight(img);
                size_t src_stride = CVPixelBufferGetBytesPerRow(img);
                size_t dst_stride = CVPixelBufferGetWidth(img) * 4;
                total = dst_stride * ht;
                buf = (uint8_t *)malloc(total);
                const uint8_t *src = (const uint8_t *)CVPixelBufferGetBaseAddress(img);
                for (size_t y = 0; buf && y < ht; y++) {
                    memcpy(buf + y * dst_stride, src + y * src_stride, dst_stride);
                }
            }
            CVPixelBufferUnlockBaseAddress(img, kCVPixelBufferLock_ReadOnly);
        } else {
            CMBlockBufferRef bb = CMSampleBufferGetDataBuffer(sb);
            total = bb ? CMBlockBufferGetDataLength(bb) : 0;
            buf = total > 0 ? (uint8_t *)malloc(total) : NULL;
            if (buf && CMBlockBufferCopyDataBytes(bb, 0, total, buf) != kCMBlockBufferNoErr) {
                free(buf);
                buf = NULL;
            }
        }

        CFRelease(sb);
        if (!buf) return -1;
        *out_data = buf;
        *out_len = (uint32_t)total;
        if (out_ts_100ns) *out_ts_100ns = ts;
        if (out_dur_100ns) *out_dur_100ns = dur;
        s->next_100ns = ts + dur;
        return 0;
    }
}

void avf_free_buffer(uint8_t *ptr) {
    if (ptr) free(ptr);
}

void avf_close(void *handle) {
    if (!handle) return;
    AvfHandle *h = (AvfHandle *)handle;
    @autoreleasepool {
        for (int32_t i = 0; i < 2; i++) {
            [h->stream[i].reader cancelReading];
            h->stream[i].out = nil;
            h->stream[i].reader = nil;
            h->stream[i].track = nil;
        }
        h->asset = nil;
    }
    free(h);
}
