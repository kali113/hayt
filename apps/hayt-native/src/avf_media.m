#import <AVFoundation/AVFoundation.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    AVURLAsset *asset;
    AVAssetReader *reader;
    AVAssetReaderTrackOutput *video_out;
    AVAssetReaderTrackOutput *audio_out;
    int32_t width;
    int32_t height;
    int32_t has_video;
    int32_t has_audio;
    int32_t audio_rate;
    int32_t audio_channels;
} AvfHandle;

static int32_t avf_setup_reader(AvfHandle *h, CMTime start) {
    NSError *err = nil;
    AVAssetReader *reader = [[AVAssetReader alloc] initWithAsset:h->asset error:&err];
    if (!reader || err) return -1;
    if (CMTIME_IS_VALID(start) && CMTimeCompare(start, kCMTimeZero) > 0) {
        reader.timeRange = CMTimeRangeMake(start, kCMTimePositiveInfinity);
    }

    AVAssetReaderTrackOutput *vo = nil;
    int32_t has_v = 0;
    NSArray<AVAssetTrack *> *videoTracks = [h->asset tracksWithMediaType:AVMediaTypeVideo];
    if (videoTracks.count > 0) {
        AVAssetTrack *vt = videoTracks.firstObject;
        CGSize sz = vt.naturalSize;
        CGAffineTransform t = vt.preferredTransform;
        CGSize disp = CGSizeApplyAffineTransform(sz, t);
        h->width = (int32_t)fabs(disp.width);
        h->height = (int32_t)fabs(disp.height);
        NSDictionary *settings = @{
            (id)kCVPixelBufferPixelFormatTypeKey: @(kCVPixelFormatType_32BGRA)
        };
        AVAssetReaderTrackOutput *cand =
            [[AVAssetReaderTrackOutput alloc] initWithTrack:vt outputSettings:settings];
        cand.alwaysCopiesSampleData = YES;
        if ([reader canAddOutput:cand]) {
            [reader addOutput:cand];
            vo = cand;
            has_v = 1;
        }
    }

    AVAssetReaderTrackOutput *ao = nil;
    int32_t has_a = 0;
    NSArray<AVAssetTrack *> *audioTracks = [h->asset tracksWithMediaType:AVMediaTypeAudio];
    if (audioTracks.count > 0) {
        AVAssetTrack *at = audioTracks.firstObject;
        NSDictionary *aSettings = @{
            AVFormatIDKey: @(kAudioFormatLinearPCM),
            AVLinearPCMBitDepthKey: @16,
            AVLinearPCMIsFloatKey: @NO,
            AVLinearPCMIsBigEndianKey: @NO,
            AVLinearPCMIsNonInterleaved: @NO,
        };
        AVAssetReaderTrackOutput *cand =
            [[AVAssetReaderTrackOutput alloc] initWithTrack:at outputSettings:aSettings];
        cand.alwaysCopiesSampleData = YES;
        if ([reader canAddOutput:cand]) {
            [reader addOutput:cand];
            ao = cand;
            has_a = 1;
            NSArray *fmts = at.formatDescriptions;
            if (fmts.count > 0) {
                CMAudioFormatDescriptionRef fd = (__bridge CMAudioFormatDescriptionRef)fmts.firstObject;
                const AudioStreamBasicDescription *asbd =
                    CMAudioFormatDescriptionGetStreamBasicDescription(fd);
                if (asbd) {
                    h->audio_rate = (int32_t)asbd->mSampleRate;
                    h->audio_channels = (int32_t)asbd->mChannelsPerFrame;
                }
            }
        }
    }

    if (!has_v && !has_a) return -1;
    if (![reader startReading]) return -1;

    if (h->reader) {
        [h->reader cancelReading];
    }
    h->reader = reader;
    h->video_out = vo;
    h->audio_out = ao;
    h->has_video = has_v;
    h->has_audio = has_a;
    return 0;
}

void *avf_open(
    const char *path,
    int32_t *out_w,
    int32_t *out_h,
    int32_t *out_has_video,
    int32_t *out_has_audio,
    int32_t *out_audio_rate,
    int32_t *out_audio_ch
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

        if (avf_setup_reader(h, kCMTimeZero) != 0) {
            h->asset = nil;
            free(h);
            return NULL;
        }

        if (out_w) *out_w = h->width;
        if (out_h) *out_h = h->height;
        if (out_has_video) *out_has_video = h->has_video;
        if (out_has_audio) *out_has_audio = h->has_audio;
        if (out_audio_rate) *out_audio_rate = h->audio_rate;
        if (out_audio_ch) *out_audio_ch = h->audio_channels;
        return h;
    }
}

int32_t avf_seek(void *handle, int64_t pos_100ns) {
    if (!handle || pos_100ns < 0) return -1;
    AvfHandle *h = (AvfHandle *)handle;
    @autoreleasepool {
        CMTime start = CMTimeMake(pos_100ns, 10000000);
        return avf_setup_reader(h, start);
    }
}

// Returns: 0 = got sample, 1 = EOF, -1 = error.
int32_t avf_read_sample(
    void *handle,
    int32_t stream_idx,
    uint8_t **out_data,
    uint32_t *out_len,
    int64_t *out_ts_100ns,
    int32_t *out_eof
) {
    if (out_data) *out_data = NULL;
    if (out_len) *out_len = 0;
    if (out_ts_100ns) *out_ts_100ns = 0;
    if (out_eof) *out_eof = 0;
    if (!handle) return -1;

    AvfHandle *h = (AvfHandle *)handle;
    @autoreleasepool {
        AVAssetReaderTrackOutput *out = (stream_idx == 0) ? h->video_out : h->audio_out;
        if (!out) {
            if (out_eof) *out_eof = 1;
            return 1;
        }
        CMSampleBufferRef sb = [out copyNextSampleBuffer];
        if (!sb) {
            if (out_eof) *out_eof = 1;
            return 1;
        }
        CMTime pts = CMSampleBufferGetPresentationTimeStamp(sb);
        if (out_ts_100ns && CMTIME_IS_NUMERIC(pts)) {
            *out_ts_100ns = (int64_t)(CMTimeGetSeconds(pts) * 10000000.0);
        }

        if (stream_idx == 0) {
            CVImageBufferRef img = CMSampleBufferGetImageBuffer(sb);
            if (!img) {
                CFRelease(sb);
                return -1;
            }
            CVPixelBufferLockBaseAddress(img, kCVPixelBufferLock_ReadOnly);
            size_t w = CVPixelBufferGetWidth(img);
            size_t ht = CVPixelBufferGetHeight(img);
            size_t src_stride = CVPixelBufferGetBytesPerRow(img);
            size_t dst_stride = w * 4;
            uint32_t total = (uint32_t)(dst_stride * ht);
            uint8_t *buf = (uint8_t *)malloc(total);
            if (!buf) {
                CVPixelBufferUnlockBaseAddress(img, kCVPixelBufferLock_ReadOnly);
                CFRelease(sb);
                return -1;
            }
            const uint8_t *src = (const uint8_t *)CVPixelBufferGetBaseAddress(img);
            for (size_t y = 0; y < ht; y++) {
                memcpy(buf + y * dst_stride, src + y * src_stride, dst_stride);
            }
            CVPixelBufferUnlockBaseAddress(img, kCVPixelBufferLock_ReadOnly);
            if (out_data) *out_data = buf;
            if (out_len) *out_len = total;
        } else {
            CMBlockBufferRef bb = CMSampleBufferGetDataBuffer(sb);
            if (!bb) {
                CFRelease(sb);
                return -1;
            }
            size_t total = CMBlockBufferGetDataLength(bb);
            uint8_t *buf = total > 0 ? (uint8_t *)malloc(total) : NULL;
            if (total > 0 && !buf) {
                CFRelease(sb);
                return -1;
            }
            if (total > 0) {
                CMBlockBufferCopyDataBytes(bb, 0, total, buf);
            }
            if (out_data) *out_data = buf;
            if (out_len) *out_len = (uint32_t)total;
        }

        CFRelease(sb);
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
        if (h->reader) {
            [h->reader cancelReading];
        }
        h->video_out = nil;
        h->audio_out = nil;
        h->reader = nil;
        h->asset = nil;
    }
    free(h);
}
