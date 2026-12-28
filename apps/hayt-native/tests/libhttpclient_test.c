#include <stdint.h>
#include <stddef.h>

__declspec(dllimport) int32_t HCInitialize(const void *);
__declspec(dllimport) int32_t HCCleanupAsync(void *);
__declspec(dllimport) int32_t HCSettingsGetTraceLevel(int32_t *);
__declspec(dllimport) void HCTraceSetEtwEnabled(uint8_t);
__declspec(dllimport) void HCTraceImplMessage(const char *, int32_t, const char *);
__declspec(dllimport) int32_t HCHttpCallCreate(uint64_t *);
__declspec(dllimport) uint64_t HCHttpCallDuplicateHandle(uint64_t);
__declspec(dllimport) int32_t HCHttpCallCloseHandle(uint64_t);
__declspec(dllimport) int32_t HCHttpCallRequestSetUrl(uint64_t, const char *, const char *);
__declspec(dllimport) int32_t HCHttpCallRequestGetUrl(uint64_t, const char **, const char **);
__declspec(dllimport) int32_t HCHttpCallGetRequestUrl(uint64_t, const char **);
__declspec(dllimport) int32_t HCHttpCallRequestSetHeader(uint64_t, const char *, const char *, uint8_t);
__declspec(dllimport) int32_t HCHttpCallRequestGetNumHeaders(uint64_t, uint32_t *);
__declspec(dllimport) int32_t HCHttpCallRequestGetHeaderAtIndex(uint64_t, uint32_t, const char **, const char **);
__declspec(dllimport) int32_t HCHttpCallRequestSetRequestBodyBytes(uint64_t, const uint8_t *, uint32_t);
__declspec(dllimport) int32_t HCHttpCallRequestSetRequestBodyString(uint64_t, const char *);
__declspec(dllimport) int32_t HCHttpCallRequestGetRequestBodyBytes(uint64_t, const uint8_t **, uint32_t *);
__declspec(dllimport) int32_t HCHttpCallRequestSetTimeout(uint64_t, uint32_t);
__declspec(dllimport) int32_t HCHttpCallRequestGetTimeout(uint64_t, uint32_t *);
__declspec(dllimport) int32_t HCHttpCallRequestSetTimeoutWindow(uint64_t, uint32_t);
__declspec(dllimport) int32_t HCHttpCallRequestGetTimeoutWindow(uint64_t, uint32_t *);
__declspec(dllimport) int32_t HCHttpCallRequestSetRetryAllowed(uint64_t, uint8_t);
__declspec(dllimport) int32_t HCHttpCallRequestGetRetryAllowed(uint64_t, uint8_t *);
__declspec(dllimport) int32_t HCHttpCallRequestSetRetryDelay(uint64_t, uint32_t);
__declspec(dllimport) int32_t HCHttpCallRequestGetRetryDelay(uint64_t, uint32_t *);
__declspec(dllimport) int32_t HCHttpCallRequestSetRetryCacheId(uint64_t, uint32_t);
__declspec(dllimport) int32_t HCHttpCallRequestGetRetryCacheId(uint64_t, uint32_t *);
__declspec(dllimport) int32_t HCHttpCallSetTracing(uint64_t, uint8_t);
__declspec(dllimport) int32_t HCHttpCallPerformAsync(uint64_t, void *);
__declspec(dllimport) int32_t HCHttpCallResponseGetStatusCode(uint64_t, uint32_t *);
__declspec(dllimport) int32_t HCHttpCallResponseGetNetworkErrorCode(uint64_t, int32_t *, uint32_t *);
__declspec(dllimport) int32_t HCHttpCallResponseGetPlatformNetworkErrorMessage(uint64_t, const char **);
__declspec(dllimport) int32_t HCHttpCallResponseGetNumHeaders(uint64_t, uint32_t *);
__declspec(dllimport) int32_t HCHttpCallResponseGetHeader(uint64_t, const char *, const char **);
__declspec(dllimport) int32_t HCHttpCallResponseGetHeaderAtIndex(uint64_t, uint32_t, const char **, const char **);
__declspec(dllimport) int32_t HCHttpCallResponseGetResponseBodyBytesSize(uint64_t, size_t *);
__declspec(dllimport) int32_t HCHttpCallResponseGetResponseBodyBytes(uint64_t, size_t, uint8_t *, size_t *);
__declspec(dllimport) int32_t HCHttpCallResponseGetResponseString(uint64_t, const char **);

#define CHECK(cond, code) do { if (!(cond)) return (code); } while (0)

uint64_t _start(void) {
    CHECK(HCInitialize(NULL) == 0, 10);
    int32_t tl = -1;
    CHECK(HCSettingsGetTraceLevel(&tl) == 0 && tl == 0, 11);
    HCTraceSetEtwEnabled(1);
    HCTraceImplMessage("http", 1, "test");

    uint64_t h = 0;
    CHECK(HCHttpCallCreate(&h) == 0 && h != 0, 12);
    uint64_t h2 = HCHttpCallDuplicateHandle(h);
    CHECK(h2 != 0 && h2 != h, 13);

    CHECK(HCHttpCallRequestSetUrl(h, "POST", "https://example.com/test") == 0, 14);
    const char *m = NULL, *u = NULL, *u2 = NULL;
    CHECK(HCHttpCallRequestGetUrl(h, &m, &u) == 0 && m[0] == 'P' && u[0] == 'h', 15);
    CHECK(HCHttpCallGetRequestUrl(h2, &u2) == 0 && u2[0] == 'h', 16);

    CHECK(HCHttpCallRequestSetHeader(h, "X-Test", "abc", 1) == 0, 17);
    uint32_t nh = 0;
    CHECK(HCHttpCallRequestGetNumHeaders(h, &nh) == 0 && nh == 1, 18);
    const char *hn = NULL, *hv = NULL;
    CHECK(HCHttpCallRequestGetHeaderAtIndex(h, 0, &hn, &hv) == 0 && hn[0] == 'X' && hv[0] == 'a', 19);

    CHECK(HCHttpCallRequestSetRequestBodyString(h, "hi") == 0, 20);
    const uint8_t *bp = NULL; uint32_t bl = 0;
    CHECK(HCHttpCallRequestGetRequestBodyBytes(h, &bp, &bl) == 0 && bl == 2 && bp[0] == 'h', 21);
    CHECK(HCHttpCallRequestSetRequestBodyBytes(h, (const uint8_t *)"xyz", 3) == 0, 22);
    CHECK(HCHttpCallRequestGetRequestBodyBytes(h, &bp, &bl) == 0 && bl == 3 && bp[2] == 'z', 23);

    uint32_t v = 0; uint8_t b = 0;
    CHECK(HCHttpCallRequestSetTimeout(h, 45) == 0 && HCHttpCallRequestGetTimeout(h, &v) == 0 && v == 45, 24);
    CHECK(HCHttpCallRequestSetTimeoutWindow(h, 15) == 0 && HCHttpCallRequestGetTimeoutWindow(h, &v) == 0 && v == 15, 25);
    CHECK(HCHttpCallRequestSetRetryAllowed(h, 0) == 0 && HCHttpCallRequestGetRetryAllowed(h, &b) == 0 && b == 0, 26);
    CHECK(HCHttpCallRequestSetRetryDelay(h, 5) == 0 && HCHttpCallRequestGetRetryDelay(h, &v) == 0 && v == 5, 27);
    CHECK(HCHttpCallRequestSetRetryCacheId(h, 9) == 0 && HCHttpCallRequestGetRetryCacheId(h, &v) == 0 && v == 9, 28);
    CHECK(HCHttpCallSetTracing(h, 1) == 0, 29);

    CHECK(HCHttpCallPerformAsync(h, NULL) != 0, 30);
    uint32_t sc = 999, plat = 0; int32_t ne = 0; const char *em = NULL;
    CHECK(HCHttpCallResponseGetStatusCode(h, &sc) == 0 && sc == 0, 31);
    CHECK(HCHttpCallResponseGetNetworkErrorCode(h, &ne, &plat) == 0 && ne != 0 && plat == 12007, 32);
    CHECK(HCHttpCallResponseGetPlatformNetworkErrorMessage(h, &em) == 0 && em[0] == 'o', 33);
    CHECK(HCHttpCallResponseGetNumHeaders(h, &nh) == 0 && nh == 0, 34);
    CHECK(HCHttpCallResponseGetHeader(h, "X-A", &hv) == 0 && hv == NULL, 35);
    CHECK(HCHttpCallResponseGetHeaderAtIndex(h, 0, &hn, &hv) != 0, 36);
    size_t sz = 99; uint8_t buf[8];
    CHECK(HCHttpCallResponseGetResponseBodyBytesSize(h, &sz) == 0 && sz == 0, 37);
    CHECK(HCHttpCallResponseGetResponseBodyBytes(h, 8, buf, &sz) == 0 && sz == 0, 38);
    CHECK(HCHttpCallResponseGetResponseString(h, &em) == 0 && em[0] == 0, 39);

    CHECK(HCHttpCallCloseHandle(h2) == 0 && HCHttpCallCloseHandle(h) == 0, 40);
    CHECK(HCCleanupAsync(NULL) == 0, 41);
    return 0;
}
