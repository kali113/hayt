#include <stdint.h>
#include <stddef.h>

typedef uint16_t wchar16_t;

__declspec(dllimport) int32_t ApuCreateHeap(uint32_t, uint32_t);
__declspec(dllimport) int32_t ApuAlloc(void **, void *, uint32_t, uint32_t, uint32_t);
__declspec(dllimport) int32_t ApuFree(void *);
__declspec(dllimport) uint8_t ApuIsVirtualAddressValid(const void *, uint32_t);
__declspec(dllimport) uint64_t ApuMapVirtualAddress(const void *);
__declspec(dllimport) void *ApuMapApuAddress(uint64_t);
__declspec(dllimport) int32_t AcpHalAllocateShapeContexts(const void *, void **);
__declspec(dllimport) int32_t AcpHalReleaseShapeContexts(void *);
__declspec(dllimport) int32_t AcpHalCreate(void **);
__declspec(dllimport) int32_t getaddrinfo(const char *, const char *, const void *, void **);
__declspec(dllimport) void freeaddrinfo(void *);
__declspec(dllimport) int32_t RegisterAppStateChangeNotification(uint64_t, uint64_t, uint64_t *);
__declspec(dllimport) void UnregisterAppStateChangeNotification(uint64_t);
__declspec(dllimport) int32_t RegisterAppConstrainedChangeNotification(uint64_t, uint64_t, uint64_t *);
__declspec(dllimport) void UnregisterAppConstrainedChangeNotification(uint64_t);
__declspec(dllimport) void *LoadLibraryW(const wchar16_t *);
__declspec(dllimport) void *LoadLibraryExW(const wchar16_t *, void *, uint32_t);
__declspec(dllimport) void *LoadLibraryExA(const char *, void *, uint32_t);
__declspec(dllimport) int32_t MFStartup(uint32_t, uint32_t);
__declspec(dllimport) int32_t MFShutdown(void);
__declspec(dllimport) int64_t MFGetSystemTime(void);

#define CHECK(cond, code) do { if (!(cond)) return (code); } while (0)

uint64_t _start(void) {
    CHECK(ApuCreateHeap(65536, 0) == 0, 10);
    void *p = NULL;
    CHECK(ApuAlloc(&p, NULL, 256, 64, 0) == 0 && p != NULL && (((uintptr_t)p & 63) == 0), 11);
    CHECK(ApuIsVirtualAddressValid(p, 256) == 1, 12);
    CHECK(ApuMapApuAddress(ApuMapVirtualAddress(p)) == p, 13);
    CHECK(ApuFree(p) == 0 && ApuIsVirtualAddressValid(p, 256) == 0, 14);
    void *sc = NULL;
    CHECK(AcpHalAllocateShapeContexts(NULL, &sc) == 0 && sc != NULL, 15);
    CHECK(AcpHalReleaseShapeContexts(sc) == 0, 16);
    void *hal = (void *)1;
    CHECK(AcpHalCreate(&hal) != 0 && hal == NULL, 17);

    void *res = (void *)1;
    CHECK(getaddrinfo("example.com", "443", NULL, &res) == 11001 && res == NULL, 20);
    freeaddrinfo(NULL);

    uint64_t h1 = 0, h2 = 0;
    CHECK(RegisterAppStateChangeNotification(1, 2, &h1) == 0 && h1 != 0, 30);
    UnregisterAppStateChangeNotification(h1);
    CHECK(RegisterAppConstrainedChangeNotification(3, 4, &h2) == 0 && h2 != 0, 31);
    UnregisterAppConstrainedChangeNotification(h2);

    wchar16_t missing[] = { 'm','i','s','s','.','d','l','l', 0 };
    CHECK(LoadLibraryW(missing) == NULL, 40);
    CHECK(LoadLibraryExW(missing, NULL, 0) == NULL, 41);
    CHECK(LoadLibraryExA("miss.dll", NULL, 0) == NULL, 42);

    CHECK(MFStartup(0x20070, 0) == 0, 50);
    int64_t t1 = MFGetSystemTime();
    int64_t t2 = MFGetSystemTime();
    CHECK(t2 >= t1, 51);
    CHECK(MFShutdown() == 0, 52);
    return 0;
}
