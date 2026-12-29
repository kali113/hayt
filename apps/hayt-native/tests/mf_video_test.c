#include <stdint.h>
#include <stddef.h>

typedef int32_t HRESULT;
typedef uint32_t ULONG;
typedef uint32_t DWORD;
typedef int64_t LONGLONG;
typedef struct { uint32_t d1; uint16_t d2, d3; uint8_t d4[8]; } GUID;

#define S_OK 0
#define MF_SOURCE_READER_FIRST_VIDEO_STREAM 0xFFFFFFFCu
#define MF_SOURCE_READER_FIRST_AUDIO_STREAM 0xFFFFFFFDu
#define MF_SOURCE_READERF_ENDOFSTREAM       0x2u

// MF_MT_FRAME_SIZE {1652C33D-D6B2-4012-B834-72030849A37D}
static const GUID kMF_MT_FRAME_SIZE = {
    0x1652C33D, 0xD6B2, 0x4012, {0xB8, 0x34, 0x72, 0x03, 0x08, 0x49, 0xA3, 0x7D}
};
// MF_MT_AUDIO_SAMPLES_PER_SECOND {5FAEEAE7-0290-4C31-9E8A-C534F68D9DBA}
static const GUID kMF_MT_AUDIO_SAMPLES_PER_SECOND = {
    0x5FAEEAE7, 0x0290, 0x4C31, {0x9E, 0x8A, 0xC5, 0x34, 0xF6, 0x8D, 0x9D, 0xBA}
};
// MF_MT_AUDIO_NUM_CHANNELS {37E48BF5-645E-4C5B-89DE-ADA9E29B696A}
static const GUID kMF_MT_AUDIO_NUM_CHANNELS = {
    0x37E48BF5, 0x645E, 0x4C5B, {0x89, 0xDE, 0xAD, 0xA9, 0xE2, 0x9B, 0x69, 0x6A}
};

typedef struct ComObj { void **vtbl; } ComObj;

__declspec(dllimport) HRESULT __stdcall MFCreateSourceResolver(ComObj **ppResolver);
__declspec(dllimport) HRESULT __stdcall MFCreateSourceReaderFromMediaSource(
    ComObj *pMediaSource, ComObj *pAttributes, ComObj **ppSourceReader);

typedef HRESULT (__stdcall *FnRelease)(ComObj *self);
typedef HRESULT (__stdcall *FnCreateObjectFromURL)(
    ComObj *self, const uint16_t *url, DWORD flags, void *props,
    DWORD *outType, ComObj **outObj);
typedef HRESULT (__stdcall *FnGetNativeMediaType)(
    ComObj *self, DWORD streamIdx, DWORD typeIdx, ComObj **outMt);
typedef HRESULT (__stdcall *FnGetUINT32)(ComObj *self, const GUID *key, DWORD *out);
typedef HRESULT (__stdcall *FnGetUINT64)(ComObj *self, const GUID *key, uint64_t *out);
typedef HRESULT (__stdcall *FnReadSample)(
    ComObj *self, DWORD streamIdx, DWORD ctrlFlags,
    DWORD *outActualIdx, DWORD *outFlags, LONGLONG *outTs, ComObj **outSample);
typedef HRESULT (__stdcall *FnGetBufferByIndex)(ComObj *self, DWORD idx, ComObj **outBuf);
typedef HRESULT (__stdcall *FnLock)(ComObj *self, uint8_t **outPtr, DWORD *outMax, DWORD *outCur);
typedef HRESULT (__stdcall *FnUnlock)(ComObj *self);

// UTF-16LE literal helper for /tmp/hayt_test_video.mp4
static const uint16_t kVideoPath[] = {
    '/', 't', 'm', 'p', '/', 'h', 'a', 'y', 't', '_', 't', 'e', 's', 't', '_',
    'v', 'i', 'd', 'e', 'o', '.', 'm', 'p', '4', 0
};

int main(void) {
    ComObj *resolver = NULL;
    if (MFCreateSourceResolver(&resolver) != S_OK || !resolver) return 1;

    DWORD objType = 99;
    ComObj *source = NULL;
    FnCreateObjectFromURL createFromUrl = (FnCreateObjectFromURL)resolver->vtbl[3];
    if (createFromUrl(resolver, kVideoPath, 1 /*MF_RESOLUTION_MEDIASOURCE*/, NULL, &objType, &source) != S_OK) {
        return 2;
    }
    if (objType != 0 /*MF_OBJECT_MEDIASOURCE*/ || !source) return 3;

    ComObj *reader = NULL;
    if (MFCreateSourceReaderFromMediaSource(source, NULL, &reader) != S_OK || !reader) return 4;

    // Verify video media type: 64x64
    ComObj *vmt = NULL;
    FnGetNativeMediaType getNative = (FnGetNativeMediaType)reader->vtbl[5];
    if (getNative(reader, MF_SOURCE_READER_FIRST_VIDEO_STREAM, 0, &vmt) != S_OK || !vmt) return 5;

    uint64_t frameSize = 0;
    FnGetUINT64 getU64 = (FnGetUINT64)vmt->vtbl[8];
    if (getU64(vmt, &kMF_MT_FRAME_SIZE, &frameSize) != S_OK) return 6;
    uint32_t w = (uint32_t)(frameSize >> 32);
    uint32_t h = (uint32_t)(frameSize & 0xFFFFFFFFu);
    if (w != 64 || h != 64) return 7;
    ((FnRelease)vmt->vtbl[2])(vmt);

    // Verify audio media type: rate > 0, channels > 0
    ComObj *amt = NULL;
    if (getNative(reader, MF_SOURCE_READER_FIRST_AUDIO_STREAM, 0, &amt) != S_OK || !amt) return 8;
    DWORD rate = 0, ch = 0;
    FnGetUINT32 getU32 = (FnGetUINT32)amt->vtbl[7];
    if (getU32(amt, &kMF_MT_AUDIO_SAMPLES_PER_SECOND, &rate) != S_OK || rate == 0) return 9;
    if (getU32(amt, &kMF_MT_AUDIO_NUM_CHANNELS, &ch) != S_OK || ch == 0) return 10;
    ((FnRelease)amt->vtbl[2])(amt);

    // Read all video frames; expect 5 frames of 64x64 BGRA green.
    FnReadSample readSample = (FnReadSample)reader->vtbl[9];
    int frames = 0;
    int pixelOk = 0;
    for (int i = 0; i < 32; i++) {
        DWORD actualIdx = 99, flags = 0;
        LONGLONG ts = -1;
        ComObj *sample = NULL;
        HRESULT hr = readSample(reader, MF_SOURCE_READER_FIRST_VIDEO_STREAM, 0,
                                &actualIdx, &flags, &ts, &sample);
        if (hr != S_OK) return 11;
        if (flags & MF_SOURCE_READERF_ENDOFSTREAM) break;
        if (actualIdx != 0 || !sample) return 12;

        ComObj *buf = NULL;
        if (((FnGetBufferByIndex)sample->vtbl[40])(sample, 0, &buf) != S_OK || !buf) return 13;

        uint8_t *ptr = NULL;
        DWORD maxLen = 0, curLen = 0;
        if (((FnLock)buf->vtbl[3])(buf, &ptr, &maxLen, &curLen) != S_OK || !ptr) return 14;
        if (curLen != 64u * 64u * 4u) return 15;

        // Check center pixel (32, 32) in BGRA order: expect green (B low, G high, R low, A=255).
        if (frames == 0) {
            size_t off = (32u * 64u + 32u) * 4u;
            uint8_t b = ptr[off + 0];
            uint8_t g = ptr[off + 1];
            uint8_t r = ptr[off + 2];
            uint8_t a = ptr[off + 3];
            if (b < 40 && g > 200 && r < 40 && a == 255) {
                pixelOk = 1;
            }
        }
        ((FnUnlock)buf->vtbl[4])(buf);
        ((FnRelease)buf->vtbl[2])(buf);
        ((FnRelease)sample->vtbl[2])(sample);
        frames++;
    }
    if (frames != 5) return 16;
    if (!pixelOk) return 17;

    // Read at least 1 audio sample and verify non-empty PCM payload.
    int audioSamples = 0;
    for (int i = 0; i < 64; i++) {
        DWORD actualIdx = 99, flags = 0;
        LONGLONG ts = -1;
        ComObj *sample = NULL;
        HRESULT hr = readSample(reader, MF_SOURCE_READER_FIRST_AUDIO_STREAM, 0,
                                &actualIdx, &flags, &ts, &sample);
        if (hr != S_OK) return 18;
        if (flags & MF_SOURCE_READERF_ENDOFSTREAM) break;
        if (actualIdx != 1 || !sample) return 19;

        ComObj *buf = NULL;
        if (((FnGetBufferByIndex)sample->vtbl[40])(sample, 0, &buf) != S_OK || !buf) return 20;
        uint8_t *ptr = NULL;
        DWORD maxLen = 0, curLen = 0;
        if (((FnLock)buf->vtbl[3])(buf, &ptr, &maxLen, &curLen) != S_OK || !ptr || curLen == 0) return 21;
        ((FnUnlock)buf->vtbl[4])(buf);
        ((FnRelease)buf->vtbl[2])(buf);
        ((FnRelease)sample->vtbl[2])(sample);
        audioSamples++;
    }
    if (audioSamples < 1) return 22;

    ((FnRelease)reader->vtbl[2])(reader);
    ((FnRelease)source->vtbl[2])(source);
    ((FnRelease)resolver->vtbl[2])(resolver);
    return 0;
}
