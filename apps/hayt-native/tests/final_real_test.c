#include <stdint.h>
#include <stddef.h>

typedef uint16_t wchar16_t;

__declspec(dllimport) void RtlCaptureContext(uint8_t *);
__declspec(dllimport) const void *RtlLookupFunctionEntry(uint64_t, uint64_t *, void *);
__declspec(dllimport) int32_t SetNamedPipeHandleState(void *, const uint32_t *, const uint32_t *, const uint32_t *);
__declspec(dllimport) int32_t WaitNamedPipeW(const wchar16_t *, uint32_t);
__declspec(dllimport) int32_t CoCreateInstance(const uint8_t *, void *, uint32_t, const uint8_t *, void **);
__declspec(dllimport) uint32_t XGSuggestSwizzleMode(uint32_t, uint32_t, uint64_t, uint32_t, uint16_t, uint16_t, uint32_t, uint32_t);

#define CHECK(cond, code) do { if (!(cond)) return (code); } while (0)

uint64_t _start(void) {
    uint8_t ctx[1232] = {0};
    RtlCaptureContext(ctx);
    uint64_t rip = *(uint64_t *)(ctx + 0xf8);
    CHECK(rip != 0, 10);

    uint64_t base = 0;
    (void)RtlLookupFunctionEntry(rip, &base, NULL);
    CHECK(base != 0, 11);

    CHECK(SetNamedPipeHandleState(NULL, NULL, NULL, NULL) == 0, 12);
    wchar16_t np[] = { '\\','\\','.','\\','p','i','p','e','\\','x', 0 };
    CHECK(WaitNamedPipeW(np, 1) == 0, 13);

    void *obj = (void *)1;
    uint8_t guid[16] = {0};
    CHECK(CoCreateInstance(guid, NULL, 1, guid, &obj) == (int32_t)0x80040154U && obj == NULL, 14);

    /* The audio device enumerator, and a call through its table from translated code: no capture device (slot 4). */
    static const uint8_t clsid[16] = { 0x95,0x03,0xde,0xbc,0x2f,0xe5,0x7c,0x46,0x8e,0x3d,0xc4,0x57,0x92,0x91,0x69,0x2e };
    static const uint8_t iid[16] = { 0xd2,0x64,0x56,0xa9,0x14,0x96,0x35,0x4f,0xa7,0x46,0xde,0x8d,0xb6,0x36,0x17,0xe6 };
    CHECK(CoCreateInstance(clsid, NULL, 1, iid, &obj) == 0 && obj != NULL, 18);
    void *dev = (void *)1;
    int32_t (*endpoint)(void *, uint32_t, uint32_t, void **) = (*(void ***)obj)[4];
    CHECK(endpoint(obj, 1, 0, &dev) == (int32_t)0x80070490U && dev == NULL, 19);
    CHECK(endpoint(obj, 0, 0, &dev) == 0 && dev != NULL, 20);
    CHECK(((uint32_t (*)(void *))(*(void ***)dev)[2])(dev) == 0, 21);
    CHECK(((uint32_t (*)(void *))(*(void ***)obj)[2])(obj) == 0, 22);

    CHECK(XGSuggestSwizzleMode(2, 28, 64, 1, 1, 1, 1, 0) == 0, 15);
    CHECK(XGSuggestSwizzleMode(3, 28, 64, 64, 1, 1, 1, 1) == 11, 16);
    CHECK(XGSuggestSwizzleMode(3, 28, 64, 64, 1, 1, 1, 0) == 5, 17);
    return 0;
}
