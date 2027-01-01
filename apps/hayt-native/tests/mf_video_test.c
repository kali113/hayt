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

// MF_MT_MAJOR_TYPE, MF_MT_SUBTYPE, video and audio major types, NV12, H264, Float, MF_PD_DURATION
static const GUID kMF_MT_MAJOR_TYPE = {
    0x48eba18e, 0xf8c9, 0x4687, {0xbf, 0x11, 0x0a, 0x74, 0xc9, 0xf9, 0x6a, 0x8f}
};
static const GUID kMF_MT_SUBTYPE = {
    0xf7e34c9a, 0x42e8, 0x4714, {0xb7, 0x4b, 0xcb, 0x29, 0xd7, 0x2c, 0x35, 0xe5}
};
static const GUID kMFMediaType_Video = {
    0x73646976, 0x0000, 0x0010, {0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71}
};
static const GUID kMFVideoFormat_NV12 = {
    0x3231564e, 0x0000, 0x0010, {0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71}
};
static const GUID kMFVideoFormat_H264 = {
    0x34363248, 0x0000, 0x0010, {0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71}
};
static const GUID kMF_PD_DURATION = {
    0x6c990d33, 0xbb8e, 0x477a, {0x85, 0x98, 0x0d, 0x5d, 0x96, 0xfc, 0xd8, 0x8a}
};

typedef struct ComObj { void **vtbl; } ComObj;

typedef void *HANDLE;
__declspec(dllimport) HANDLE __stdcall CreateFileW(
    const uint16_t *name, DWORD access, DWORD share, void *sa, DWORD disposition, DWORD flags, HANDLE tmpl);
__declspec(dllimport) int __stdcall ReadFile(HANDLE f, void *buf, DWORD len, DWORD *read, void *overlapped);
__declspec(dllimport) int __stdcall CloseHandle(HANDLE h);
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
typedef HRESULT (__stdcall *FnSetCurrentPosition)(
    ComObj *self, const GUID *guidFmt, const void *varPos);
typedef HRESULT (__stdcall *FnBeginCreateObjectFromURL)(
    ComObj *self, const uint16_t *url, DWORD flags, void *props,
    ComObj **outCancel, ComObj *callback, ComObj *state);
typedef HRESULT (__stdcall *FnEndCreateObjectFromURL)(
    ComObj *self, ComObj *result, DWORD *outType, ComObj **outObj);
typedef HRESULT (__stdcall *FnReadSample)(
    ComObj *self, DWORD streamIdx, DWORD ctrlFlags,
    DWORD *outActualIdx, DWORD *outFlags, LONGLONG *outTs, ComObj **outSample);
typedef HRESULT (__stdcall *FnGetBufferByIndex)(ComObj *self, DWORD idx, ComObj **outBuf);
typedef HRESULT (__stdcall *FnLock)(ComObj *self, uint8_t **outPtr, DWORD *outMax, DWORD *outCur);
typedef HRESULT (__stdcall *FnUnlock)(ComObj *self);

static const GUID kGUID_NULL = { 0, 0, 0, {0} };

typedef struct {
    uint16_t vt;
    uint16_t r1, r2, r3;
    int64_t hVal;
} PropVarI8;

static volatile int g_async_invoked = 0;
static volatile HRESULT g_async_hr = -1;
static DWORD g_async_obj_type = 99;
static ComObj *g_async_source = NULL;
static ComObj *g_async_resolver = NULL;

static HRESULT __stdcall cb_qi(ComObj *self, const GUID *riid, void **out) {
    (void)riid;
    *out = self;
    return S_OK;
}
static ULONG __stdcall cb_add_ref(ComObj *self) { (void)self; return 1; }
static ULONG __stdcall cb_release(ComObj *self) { (void)self; return 1; }
static HRESULT __stdcall cb_get_params(ComObj *self, DWORD *flags, DWORD *queue) {
    (void)self; (void)flags; (void)queue;
    return S_OK;
}
static HRESULT __stdcall cb_invoke(ComObj *self, ComObj *asyncResult) {
    (void)self;
    FnEndCreateObjectFromURL endUrl = (FnEndCreateObjectFromURL)g_async_resolver->vtbl[6];
    g_async_hr = endUrl(g_async_resolver, asyncResult, &g_async_obj_type, &g_async_source);
    g_async_invoked = 1;
    return S_OK;
}
static void *g_cb_vtbl[5] = {
    (void *)cb_qi,
    (void *)cb_add_ref,
    (void *)cb_release,
    (void *)cb_get_params,
    (void *)cb_invoke,
};

__declspec(dllimport) HRESULT __stdcall MFCreateMediaType(ComObj **ppType);
__declspec(dllimport) void __stdcall Sleep(DWORD ms);

typedef HRESULT (__stdcall *FnSetGUID)(ComObj *self, const GUID *key, const GUID *value);
typedef HRESULT (__stdcall *FnSetType)(ComObj *self, DWORD idx, DWORD *reserved, ComObj *type);
typedef HRESULT (__stdcall *FnGetPresentation)(ComObj *self, DWORD idx, const GUID *key, void *var);
typedef HRESULT (__stdcall *FnContiguous)(ComObj *self, ComObj **outBuf);
typedef HRESULT (__stdcall *FnGetI64)(ComObj *self, LONGLONG *out);
typedef HRESULT (__stdcall *FnFromStream)(
    ComObj *self, ComObj *stream, const uint16_t *url, DWORD flags, void *props,
    DWORD *outType, ComObj **outObj);
typedef HRESULT (__stdcall *FnCancel)(ComObj *self, ComObj *cookie);

// The video, held in memory and served as an IMFByteStream.
static uint8_t g_file[1 << 20];
static DWORD g_file_len, g_file_pos;
static HRESULT __stdcall bs_seek(ComObj *self, uint64_t pos) {
    (void)self;
    g_file_pos = (DWORD)pos;
    return S_OK;
}
static HRESULT __stdcall bs_read(ComObj *self, uint8_t *out, DWORD cb, DWORD *read) {
    (void)self;
    DWORD n = g_file_len - g_file_pos;
    if (n > cb) n = cb;
    if (n > 1000) n = 1000; // short reads are allowed
    for (DWORD i = 0; i < n; i++) out[i] = g_file[g_file_pos + i];
    g_file_pos += n;
    *read = n;
    return S_OK;
}
static void *g_bs_vtbl[18] = {
    (void *)cb_qi, (void *)cb_add_ref, (void *)cb_release, 0, 0, 0, 0, (void *)bs_seek, 0, (void *)bs_read,
};

static int wait_for_callback(void) {
    for (int i = 0; i < 5000 && !g_async_invoked; i++) Sleep(1);
    return g_async_invoked;
}

// UTF-16LE name of the test video, in the folder the program runs from
static const uint16_t kVideoPath[] = {
    'h', 'a', 'y', 't', '_', 't', 'e', 's', 't', '_',
    'v', 'i', 'd', 'e', 'o', '.', 'm', 'p', '4', 0
};

typedef HRESULT (__stdcall *FnSetSelection)(ComObj *self, DWORD idx, int selected);
typedef HRESULT (__stdcall *FnSetU64)(ComObj *self, const GUID *key, uint64_t value);
typedef HRESULT (__stdcall *FnSetUnknown)(ComObj *self, const GUID *key, ComObj *value);
typedef HRESULT (__stdcall *FnFlush)(ComObj *self, DWORD idx);
__declspec(dllimport) HRESULT __stdcall MFCreateAttributes(ComObj **attrs, DWORD initial);

// MF_SOURCE_READER_ASYNC_CALLBACK {1E3DBEAC-BB43-4C35-B507-CD644464C965}
static const GUID kMF_ASYNC_CALLBACK = {
    0x1e3dbeac, 0xbb43, 0x4c35, {0xb5, 0x07, 0xcd, 0x64, 0x44, 0x64, 0xc9, 0x65}
};

static volatile int g_reads, g_flushed, g_eos, g_bad, g_refs = 1;
static volatile LONGLONG g_last_ts = -1;
static ULONG __stdcall src_add_ref(ComObj *self) { (void)self; return ++g_refs; }
static ULONG __stdcall src_release(ComObj *self) { (void)self; return --g_refs; }
static HRESULT __stdcall on_read_sample(
    ComObj *self, HRESULT hr, DWORD stream, DWORD flags, LONGLONG ts, ComObj *sample) {
    (void)self;
    if (hr != S_OK || stream != 0) g_bad = 1;
    if (flags & MF_SOURCE_READERF_ENDOFSTREAM) g_eos = 1;
    else if (!sample || ts <= g_last_ts) g_bad = 1;
    else g_last_ts = ts;
    g_reads++;
    return S_OK;
}
static HRESULT __stdcall on_flush(ComObj *self, DWORD stream) {
    (void)self; (void)stream;
    g_flushed++;
    return S_OK;
}
static HRESULT __stdcall on_event(ComObj *self, DWORD stream, ComObj *event) {
    (void)self; (void)stream; (void)event;
    return S_OK;
}
static void *g_src_vtbl[6] = {
    (void *)cb_qi, (void *)src_add_ref, (void *)src_release,
    (void *)on_read_sample, (void *)on_flush, (void *)on_event,
};
static int wait_for(volatile int *counter, int want) {
    for (int i = 0; i < 5000 && *counter < want; i++) Sleep(1);
    return *counter == want;
}

// Stream selection, type negotiation and the callback mode of the reader.
static int reader_modes(ComObj *resolver) {
    FnCreateObjectFromURL createFromUrl = (FnCreateObjectFromURL)resolver->vtbl[3];
    ComObj *source = NULL, *reader = NULL;
    DWORD type = 99, actual = 99, flags = 0;
    LONGLONG ts = -1;
    ComObj *sample = NULL;
    if (createFromUrl(resolver, kVideoPath, 1, NULL, &type, &source) != S_OK) return 60;
    if (MFCreateSourceReaderFromMediaSource(source, NULL, &reader) != S_OK) return 61;

    // A deselected stream is not read, and neither is "any stream" with none selected.
    FnReadSample read = (FnReadSample)reader->vtbl[9];
    FnSetSelection select = (FnSetSelection)reader->vtbl[4];
    if (select(reader, 0xFFFFFFFEu /*all*/, 0) != S_OK) return 62;
    if (read(reader, MF_SOURCE_READER_FIRST_VIDEO_STREAM, 0, &actual, &flags, &ts, &sample)
        != (HRESULT)0xC00D36B2 /*MF_E_INVALIDREQUEST*/) return 63;
    if (read(reader, 0xFFFFFFFEu /*any*/, 0, &actual, &flags, &ts, &sample) != (HRESULT)0xC00D36B2) return 64;

    // A frame size we would not deliver is refused.
    ComObj *want = NULL;
    if (MFCreateMediaType(&want) != S_OK) return 65;
    ((FnSetGUID)want->vtbl[24])(want, &kMF_MT_MAJOR_TYPE, &kMFMediaType_Video);
    ((FnSetU64)want->vtbl[22])(want, &kMF_MT_FRAME_SIZE, ((uint64_t)32 << 32) | 32);
    if (((FnSetType)reader->vtbl[7])(reader, MF_SOURCE_READER_FIRST_VIDEO_STREAM, NULL, want)
        != (HRESULT)0xC00D36B4 /*MF_E_INVALIDMEDIATYPE*/) return 66;
    ((FnRelease)want->vtbl[2])(want);
    ((FnRelease)reader->vtbl[2])(reader);

    // With a callback in the attributes, ReadSample returns at once and the samples arrive through it.
    ComObj callback = { g_src_vtbl };
    ComObj *attrs = NULL;
    if (MFCreateAttributes(&attrs, 1) != S_OK) return 67;
    if (((FnSetUnknown)attrs->vtbl[27])(attrs, &kMF_ASYNC_CALLBACK, &callback) != S_OK) return 68;
    if (MFCreateSourceReaderFromMediaSource(source, attrs, &reader) != S_OK) return 69;
    ((FnRelease)attrs->vtbl[2])(attrs);
    read = (FnReadSample)reader->vtbl[9];
    // The synchronous out parameters are not allowed in this mode.
    if (read(reader, MF_SOURCE_READER_FIRST_VIDEO_STREAM, 0, &actual, &flags, &ts, &sample)
        != (HRESULT)0x80070057) return 70;
    for (int i = 0; i < 6; i++) {
        if (read(reader, MF_SOURCE_READER_FIRST_VIDEO_STREAM, 0, NULL, NULL, NULL, NULL) != S_OK) return 71;
    }
    if (!wait_for(&g_reads, 6) || g_bad || !g_eos) return 72;
    if (((FnFlush)reader->vtbl[10])(reader, 0xFFFFFFFEu) != S_OK) return 73;
    if (!wait_for(&g_flushed, 1)) return 74;
    ((FnRelease)reader->vtbl[2])(reader);
    ((FnRelease)source->vtbl[2])(source);
    // The reader lets go of the callback.
    for (int i = 0; i < 5000 && g_refs != 1; i++) Sleep(1);
    return g_refs == 1 ? 0 : 75;
}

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

    // Duration of the file: about 0.33 s (VT_UI8).
    struct { uint16_t vt, r1, r2, r3; uint64_t v; uint64_t pad; } dur = {0};
    FnGetPresentation getPd = (FnGetPresentation)reader->vtbl[12];
    if (getPd(reader, 0xFFFFFFFFu, &kMF_PD_DURATION, &dur) != S_OK) return 33;
    if (dur.vt != 21 || dur.v < 2000000 || dur.v > 6000000) return 34;

    // A format we cannot deliver is refused.
    FnSetType setType = (FnSetType)reader->vtbl[7];
    ComObj *want = NULL;
    if (MFCreateMediaType(&want) != S_OK) return 35;
    FnSetGUID setGuid = (FnSetGUID)want->vtbl[24];
    setGuid(want, &kMF_MT_MAJOR_TYPE, &kMFMediaType_Video);
    setGuid(want, &kMF_MT_SUBTYPE, &kMFVideoFormat_H264);
    if (setType(reader, MF_SOURCE_READER_FIRST_VIDEO_STREAM, NULL, want) == S_OK) return 36;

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

    // NV12: 64x64 Y then 64x32 UV; green has a mid-high Y and low U and V.
    setGuid(want, &kMF_MT_SUBTYPE, &kMFVideoFormat_NV12);
    if (setType(reader, MF_SOURCE_READER_FIRST_VIDEO_STREAM, NULL, want) != S_OK) return 37;
    {
        FnSetCurrentPosition seek = (FnSetCurrentPosition)reader->vtbl[8];
        PropVarI8 zero = { 20, 0, 0, 0, 0 };
        if (seek(reader, &kGUID_NULL, &zero) != S_OK) return 38;
        DWORD actualIdx = 99, flags = 0;
        LONGLONG ts = -1, length = 0;
        ComObj *sample = NULL, *buf = NULL;
        if (readSample(reader, MF_SOURCE_READER_FIRST_VIDEO_STREAM, 0,
                       &actualIdx, &flags, &ts, &sample) != S_OK || !sample) return 39;
        if (((FnGetI64)sample->vtbl[37])(sample, &length) != S_OK || length <= 0) return 40;
        if (((FnContiguous)sample->vtbl[41])(sample, &buf) != S_OK || !buf) return 41;
        uint8_t *ptr = NULL;
        DWORD maxLen = 0, curLen = 0;
        if (((FnLock)buf->vtbl[3])(buf, &ptr, &maxLen, &curLen) != S_OK || !ptr) return 42;
        if (curLen != 64u * 64u * 3u / 2u) return 43;
        if (ptr[32 * 64 + 32] < 100 || ptr[64 * 64 + 16 * 64 + 32] > 100) return 44;
        ((FnRelease)buf->vtbl[2])(buf);
        ((FnRelease)sample->vtbl[2])(sample);
    }
    ((FnRelease)want->vtbl[2])(want);

    // Test SetCurrentPosition: seek to 0.2s (2,000,000 100ns units).
    FnSetCurrentPosition setPos = (FnSetCurrentPosition)reader->vtbl[8];
    PropVarI8 seekPos = { 20 /*VT_I8*/, 0, 0, 0, 2000000LL };
    if (setPos(reader, &kGUID_NULL, &seekPos) != S_OK) return 23;
    {
        DWORD actualIdx = 99, flags = 0;
        LONGLONG ts = -1;
        ComObj *sample = NULL;
        if (readSample(reader, MF_SOURCE_READER_FIRST_VIDEO_STREAM, 0,
                       &actualIdx, &flags, &ts, &sample) != S_OK) return 24;
        if ((flags & MF_SOURCE_READERF_ENDOFSTREAM) || !sample) return 25;
        if (ts < 1500000LL) return 26;
        ((FnRelease)sample->vtbl[2])(sample);
    }

    // Seek back to 0 and verify timestamp returns near 0.
    seekPos.hVal = 0;
    if (setPos(reader, &kGUID_NULL, &seekPos) != S_OK) return 27;
    {
        DWORD actualIdx = 99, flags = 0;
        LONGLONG ts = -1;
        ComObj *sample = NULL;
        if (readSample(reader, MF_SOURCE_READER_FIRST_VIDEO_STREAM, 0,
                       &actualIdx, &flags, &ts, &sample) != S_OK) return 28;
        if ((flags & MF_SOURCE_READERF_ENDOFSTREAM) || !sample) return 29;
        if (ts > 1000000LL) return 30;
        ((FnRelease)sample->vtbl[2])(sample);
    }

    ((FnRelease)reader->vtbl[2])(reader);
    ((FnRelease)source->vtbl[2])(source);

    // Test async BeginCreateObjectFromURL + EndCreateObjectFromURL via callback.
    ComObj asyncCb = { g_cb_vtbl };
    g_async_resolver = resolver;
    g_async_invoked = 0;
    g_async_obj_type = 99;
    g_async_source = NULL;
    FnBeginCreateObjectFromURL beginUrl = (FnBeginCreateObjectFromURL)resolver->vtbl[5];
    if (beginUrl(resolver, kVideoPath, 1 /*MF_RESOLUTION_MEDIASOURCE*/, NULL, NULL, &asyncCb, NULL) != S_OK) {
        return 31;
    }
    if (!wait_for_callback() || g_async_hr != S_OK || g_async_obj_type != 0 || !g_async_source) return 32;
    ((FnRelease)g_async_source->vtbl[2])(g_async_source);

    // The same file as a byte stream. The file is read with the host's own CreateFileW.
    HANDLE file = CreateFileW(kVideoPath, 0x80000000u /*GENERIC_READ*/, 1, NULL, 3 /*OPEN_EXISTING*/, 0, NULL);
    if (file == (HANDLE)-1) return 45;
    if (!ReadFile(file, g_file, sizeof g_file, &g_file_len, NULL) || !g_file_len) return 46;
    CloseHandle(file);
    ComObj stream = { g_bs_vtbl };
    ComObj *fromStream = NULL;
    objType = 99;
    if (((FnFromStream)resolver->vtbl[4])(resolver, &stream, NULL, 1, NULL, &objType, &fromStream) != S_OK) return 47;
    if (!fromStream || objType != 0) return 48;
    ComObj *streamReader = NULL;
    if (MFCreateSourceReaderFromMediaSource(fromStream, NULL, &streamReader) != S_OK) return 49;
    {
        DWORD actualIdx = 99, flags = 0;
        LONGLONG ts = -1;
        ComObj *sample = NULL;
        if (((FnReadSample)streamReader->vtbl[9])(streamReader, MF_SOURCE_READER_FIRST_VIDEO_STREAM, 0,
                &actualIdx, &flags, &ts, &sample) != S_OK || !sample) return 50;
        ((FnRelease)sample->vtbl[2])(sample);
    }
    ((FnRelease)streamReader->vtbl[2])(streamReader);
    ((FnRelease)fromStream->vtbl[2])(fromStream);

    // Cancel: the callback still runs, with either result depending on who was first.
    g_async_invoked = 0;
    g_async_source = NULL;
    ComObj *cookie = NULL;
    if (beginUrl(resolver, kVideoPath, 1, NULL, &cookie, &asyncCb, NULL) != S_OK || !cookie) return 51;
    if (((FnCancel)resolver->vtbl[9])(resolver, cookie) != S_OK) return 52;
    ((FnRelease)cookie->vtbl[2])(cookie);
    if (!wait_for_callback()) return 53;
    if (g_async_hr != S_OK && g_async_hr != (HRESULT)0xC00D36ED) return 54;
    if (g_async_source) ((FnRelease)g_async_source->vtbl[2])(g_async_source);

    int modes = reader_modes(resolver);
    if (modes) return modes;

    ((FnRelease)resolver->vtbl[2])(resolver);
    return 0;
}
