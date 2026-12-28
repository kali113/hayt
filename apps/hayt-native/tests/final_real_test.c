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

    CHECK(XGSuggestSwizzleMode(2, 28, 64, 1, 1, 1, 1, 0) == 0, 15);
    CHECK(XGSuggestSwizzleMode(3, 28, 64, 64, 1, 1, 1, 1) == 11, 16);
    CHECK(XGSuggestSwizzleMode(3, 28, 64, 64, 1, 1, 1, 0) == 5, 17);
    return 0;
}
