#include <stdint.h>
#include <stddef.h>

typedef uint16_t wchar16_t;

struct url_comp_w {
    uint32_t sz, p0;
    wchar16_t *scheme; uint32_t scheme_len; int32_t n_scheme;
    wchar16_t *host; uint32_t host_len; uint16_t port, p1;
    wchar16_t *user; uint32_t user_len, p2;
    wchar16_t *pass; uint32_t pass_len, p3;
    wchar16_t *path; uint32_t path_len, p4;
    wchar16_t *extra; uint32_t extra_len, p5;
};

__declspec(dllimport) int32_t BCryptOpenAlgorithmProvider(uint64_t *, const wchar16_t *, const wchar16_t *, uint32_t);
__declspec(dllimport) int32_t BCryptCloseAlgorithmProvider(uint64_t, uint32_t);
__declspec(dllimport) int32_t BCryptGenRandom(uint64_t, uint8_t *, uint32_t, uint32_t);
__declspec(dllimport) int32_t RegOpenKeyW(uint64_t, const wchar16_t *, uint64_t *);
__declspec(dllimport) int32_t RegQueryValueExW(uint64_t, const wchar16_t *, uint32_t *, uint32_t *, uint8_t *, uint32_t *);
__declspec(dllimport) int32_t RegCloseKey(uint64_t);
__declspec(dllimport) uint64_t WinHttpOpen(const wchar16_t *, uint32_t, const wchar16_t *, const wchar16_t *, uint32_t);
__declspec(dllimport) int32_t WinHttpCloseHandle(uint64_t);
__declspec(dllimport) uint64_t WinHttpConnect(uint64_t, const wchar16_t *, uint16_t, uint32_t);
__declspec(dllimport) uint64_t WinHttpOpenRequest(uint64_t, const wchar16_t *, const wchar16_t *, const wchar16_t *, const wchar16_t *, const wchar16_t *const *, uint32_t);
__declspec(dllimport) int32_t WinHttpSetTimeouts(uint64_t, int32_t, int32_t, int32_t, int32_t);
__declspec(dllimport) int32_t WinHttpSetOption(uint64_t, uint32_t, const void *, uint32_t);
__declspec(dllimport) uint64_t WinHttpSetStatusCallback(uint64_t, uint64_t, uint32_t, size_t);
__declspec(dllimport) int32_t WinHttpAddRequestHeaders(uint64_t, const wchar16_t *, uint32_t, uint32_t);
__declspec(dllimport) int32_t WinHttpSendRequest(uint64_t, const wchar16_t *, uint32_t, const void *, uint32_t, uint32_t, size_t);
__declspec(dllimport) int32_t WinHttpReceiveResponse(uint64_t, void *);
__declspec(dllimport) int32_t WinHttpWriteData(uint64_t, const void *, uint32_t, uint32_t *);
__declspec(dllimport) int32_t WinHttpReadData(uint64_t, void *, uint32_t, uint32_t *);
__declspec(dllimport) int32_t WinHttpQueryDataAvailable(uint64_t, uint32_t *);
__declspec(dllimport) int32_t WinHttpQueryHeaders(uint64_t, uint32_t, const wchar16_t *, void *, uint32_t *, uint32_t *);
__declspec(dllimport) int32_t WinHttpCrackUrl(const wchar16_t *, uint32_t, uint32_t, struct url_comp_w *);

#define CHECK(cond, code) do { if (!(cond)) return (code); } while (0)

uint64_t _start(void) {
    /* bcrypt */
    wchar16_t rng[] = { 'R','N','G', 0 };
    uint64_t bh = 0;
    CHECK(BCryptOpenAlgorithmProvider(&bh, rng, NULL, 0) == 0 && bh != 0, 10);
    uint8_t r[16] = {0};
    CHECK(BCryptGenRandom(bh, r, 16, 0) == 0, 11);
    uint8_t any = 0;
    for (int i = 0; i < 16; i++) any |= r[i];
    CHECK(any != 0, 12);
    CHECK(BCryptCloseAlgorithmProvider(bh, 0) == 0, 13);

    /* ADVAPI32 (honest absent registry) */
    uint64_t hk = 1;
    CHECK(RegOpenKeyW(0x80000002ULL, rng, &hk) == 2 && hk == 0, 20);
    CHECK(RegQueryValueExW(hk, rng, NULL, NULL, NULL, NULL) == 2, 21);
    CHECK(RegCloseKey(0) == 6, 22);

    /* WINHTTP (real handle/URL state + offline send/recv) */
    wchar16_t ua[] = { 'H','a','y','t', 0 };
    wchar16_t host[] = { 'e','x','a','m','p','l','e','.','c','o','m', 0 };
    wchar16_t path[] = { '/','a','p','i', 0 };
    wchar16_t verb[] = { 'G','E','T', 0 };
    wchar16_t hdr[] = { 'X','-','A',':',' ','1', 0 };
    uint64_t s = WinHttpOpen(ua, 0, NULL, NULL, 0);
    CHECK(s != 0, 30);
    CHECK(WinHttpSetTimeouts(s, 1000, 1000, 1000, 1000) == 1, 31);
    CHECK(WinHttpSetOption(s, 1, NULL, 0) == 1, 32);
    CHECK(WinHttpSetStatusCallback(s, 0x1234, 0, 0) == 0, 33);
    uint64_t c = WinHttpConnect(s, host, 443, 0);
    CHECK(c != 0, 34);
    uint64_t q = WinHttpOpenRequest(c, verb, path, NULL, NULL, NULL, 0);
    CHECK(q != 0, 35);
    CHECK(WinHttpAddRequestHeaders(q, hdr, 6, 0) == 1, 36);
    CHECK(WinHttpSendRequest(q, NULL, 0, NULL, 0, 0, 0) == 0, 37);
    CHECK(WinHttpReceiveResponse(q, NULL) == 0, 38);
    uint32_t n = 99;
    CHECK(WinHttpWriteData(q, "a", 1, &n) == 0 && n == 0, 39);
    CHECK(WinHttpReadData(q, r, 1, &n) == 0 && n == 0, 40);
    CHECK(WinHttpQueryDataAvailable(q, &n) == 0 && n == 0, 41);
    CHECK(WinHttpQueryHeaders(q, 0, NULL, NULL, &n, NULL) == 0, 42);
    CHECK(WinHttpCloseHandle(q) == 1 && WinHttpCloseHandle(c) == 1 && WinHttpCloseHandle(s) == 1, 43);

    wchar16_t url[] = { 'h','t','t','p','s',':','/','/','e','x','a','m','p','l','e','.','c','o','m',':','8','4','4','3','/','v','1', 0 };
    wchar16_t sc[16] = {0}, hn[64] = {0}, up[64] = {0};
    struct url_comp_w uc = {0};
    uc.sz = sizeof(uc);
    uc.scheme = sc; uc.scheme_len = 16;
    uc.host = hn; uc.host_len = 64;
    uc.path = up; uc.path_len = 64;
    CHECK(WinHttpCrackUrl(url, 0, 0, &uc) == 1 && uc.n_scheme == 2 && uc.port == 8443 && hn[0] == 'e' && up[0] == '/', 44);
    return 0;
}
