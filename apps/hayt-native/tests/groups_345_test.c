#include <stdint.h>
#include <stddef.h>

typedef uint16_t wchar16_t;

struct systemtime { uint16_t y, mo, dow, d, h, mi, s, ms; };
struct group_affinity { size_t mask; uint16_t group, r[3]; };
struct prop_variant { uint16_t vt, r[3]; void *ptr; uint64_t extra; };
struct wndclassexa {
    uint32_t cb_size, style;
    int64_t (*wnd_proc)(uint64_t, uint32_t, size_t, int64_t);
    int32_t cls_extra, wnd_extra;
    uint64_t inst, icon, cursor, bg;
    const char *menu, *cls;
    uint64_t icon_sm;
};
struct win_msg {
    uint64_t hwnd;
    uint32_t msg, pad;
    size_t wp;
    int64_t lp;
    uint32_t time;
    int32_t x, y;
    uint32_t priv, pad2;
};
struct xmem_stats { uint32_t size, pad; uint64_t committed, phys; };

/* Group 3B */
__declspec(dllimport) size_t VirtualQueryEx(void *, const void *, void *, size_t);
__declspec(dllimport) uint32_t GetModuleFileNameA(void *, char *, uint32_t);
__declspec(dllimport) uint32_t GetModuleFileNameW(void *, wchar16_t *, uint32_t);
__declspec(dllimport) void *GetModuleHandleA(const char *);
__declspec(dllimport) void *GetModuleHandleW(const wchar16_t *);
__declspec(dllimport) int32_t FreeLibrary(void *);
__declspec(dllimport) int32_t GetUserDefaultLocaleName(wchar16_t *, int32_t);
__declspec(dllimport) int32_t GetUserDefaultGeoName(wchar16_t *, int32_t);
__declspec(dllimport) uint32_t LocaleNameToLCID(const wchar16_t *, uint32_t);
__declspec(dllimport) uint32_t FormatMessageA(uint32_t, const void *, uint32_t, uint32_t, char *, uint32_t, const void *);
__declspec(dllimport) int32_t GetDateFormatEx(const wchar16_t *, uint32_t, const struct systemtime *, const wchar16_t *, wchar16_t *, int32_t, const wchar16_t *);
__declspec(dllimport) int32_t GetTimeFormatEx(const wchar16_t *, uint32_t, const struct systemtime *, const wchar16_t *, wchar16_t *, int32_t);
__declspec(dllimport) int32_t GetThreadGroupAffinity(void *, struct group_affinity *);
__declspec(dllimport) int32_t SetThreadGroupAffinity(void *, const struct group_affinity *, struct group_affinity *);
__declspec(dllimport) int32_t GetLogicalProcessorInformation(void *, uint32_t *);
__declspec(dllimport) int32_t SetFileAttributesW(const wchar16_t *, uint32_t);
__declspec(dllimport) int32_t PropVariantClear(struct prop_variant *);
__declspec(dllimport) int32_t WerRegisterFile(const wchar16_t *, int32_t, uint32_t);

/* Group 4 */
__declspec(dllimport) uint16_t RegisterClassExA(const struct wndclassexa *);
__declspec(dllimport) uint64_t CreateWindowExA(uint32_t, const char *, const char *, uint32_t, int32_t, int32_t, int32_t, int32_t, uint64_t, uint64_t, uint64_t, uint64_t);
__declspec(dllimport) int32_t ShowWindow(uint64_t, int32_t);
__declspec(dllimport) int64_t DefWindowProcA(uint64_t, uint32_t, size_t, int64_t);
__declspec(dllimport) int32_t PeekMessageA(struct win_msg *, uint64_t, uint32_t, uint32_t, uint32_t);
__declspec(dllimport) int32_t TranslateMessage(const struct win_msg *);
__declspec(dllimport) int64_t DispatchMessageA(const struct win_msg *);

/* Group 5: xmem */
__declspec(dllimport) void *XMemAlloc(size_t, uint64_t);
__declspec(dllimport) void *XMemAllocDefault(size_t, uint64_t);
__declspec(dllimport) void XMemFree(void *, uint64_t);
__declspec(dllimport) void XMemFreeDefault(void *, uint64_t);
__declspec(dllimport) void *XMemVirtualAlloc(void *, size_t, uint32_t, uint32_t);
__declspec(dllimport) int32_t XMemAllocatePhysicalPages(void *, size_t *, uint64_t *, uint32_t);
__declspec(dllimport) int32_t XMemFreePhysicalPages(void *, size_t, const uint64_t *);
__declspec(dllimport) int32_t XMemMapPhysicalPages(void *, size_t, uint32_t, const uint64_t *);
__declspec(dllimport) int32_t XMemMapPhysicalPagesScatter(void *const *, size_t, uint32_t, const uint64_t *);
__declspec(dllimport) int32_t XMemTransferMemory(void *, const void *, size_t, uint32_t);
__declspec(dllimport) int32_t XMemGetWorkingSetStatistics(struct xmem_stats *);
__declspec(dllimport) int32_t XMemIsToolsMemAvailable(void);

#define CHECK(cond, code) do { if (!(cond)) return (code); } while (0)

static volatile int32_t g_msg_count = 0;
static int64_t my_wndproc(uint64_t hwnd, uint32_t msg, size_t wp, int64_t lp) {
    if (msg == 1 || msg == 0x18) g_msg_count++;
    return DefWindowProcA(hwnd, msg, wp, lp);
}

uint64_t _start(void) {
    /* Group 3B */
    char mpath[260] = {0};
    wchar16_t wmpath[260] = {0};
    CHECK(GetModuleFileNameA(NULL, mpath, 260) > 0, 10);
    CHECK(GetModuleFileNameW(NULL, wmpath, 260) > 0, 11);
    (void)GetModuleHandleA(NULL);
    (void)GetModuleHandleW(NULL);
    CHECK(FreeLibrary((void *)1) == 1, 12);
    wchar16_t loc[32] = {0}, geo[16] = {0};
    CHECK(GetUserDefaultLocaleName(loc, 32) == 6 && loc[0] == 'e', 13);
    CHECK(GetUserDefaultGeoName(geo, 16) == 3 && geo[0] == 'U', 14);
    CHECK(LocaleNameToLCID(loc, 0) == 0x0409, 15);
    char emsg[64] = {0};
    CHECK(FormatMessageA(0, NULL, 2, 0, emsg, 64, NULL) > 0, 16);
    struct systemtime st = { 2026, 12, 1, 28, 14, 30, 5, 0 };
    wchar16_t dbuf[32] = {0}, tbuf[32] = {0};
    CHECK(GetDateFormatEx(NULL, 0, &st, NULL, dbuf, 32, NULL) == 11, 17);
    CHECK(GetTimeFormatEx(NULL, 0, &st, NULL, tbuf, 32) == 9, 18);
    struct group_affinity ga = {0}, prev = {0};
    CHECK(GetThreadGroupAffinity(NULL, &ga) != 0 && ga.mask != 0, 19);
    CHECK(SetThreadGroupAffinity(NULL, &ga, &prev) != 0, 20);
    uint32_t lpi_len = 0;
    (void)GetLogicalProcessorInformation(NULL, &lpi_len);
    CHECK(lpi_len > 0, 21);
    struct prop_variant pv = { 3, {0}, (void *)0x1234, 0 };
    CHECK(PropVariantClear(&pv) == 0 && pv.vt == 0 && pv.ptr == NULL, 22);
    wchar16_t wf[] = { '/','t','m','p','/','x', 0 };
    CHECK(WerRegisterFile(wf, 1, 0) == 0, 23);
    uint8_t mbi[64] = {0};
    (void)VirtualQueryEx(NULL, &st, mbi, 48);
    (void)SetFileAttributesW(wf, 0x80);

    /* Group 4: Window + Message Queue */
    struct wndclassexa wc = {0};
    wc.cb_size = sizeof(wc);
    wc.wnd_proc = my_wndproc;
    wc.cls = "HaytTestWnd";
    CHECK(RegisterClassExA(&wc) != 0, 30);
    uint64_t hwnd = CreateWindowExA(0, "HaytTestWnd", "Title", 0, 0, 0, 64, 64, 0, 0, 0, 0);
    CHECK(hwnd != 0, 31);
    CHECK(ShowWindow(hwnd, 5) == 0, 32);
    struct win_msg msg = {0};
    while (PeekMessageA(&msg, 0, 0, 0, 1)) {
        (void)TranslateMessage(&msg);
        (void)DispatchMessageA(&msg);
    }
    CHECK(g_msg_count == 2, 33);

    /* Group 5: xmem */
    uint64_t align4k = (1ULL << 14);
    void *p1 = XMemAlloc(128, align4k);
    void *p2 = XMemAllocDefault(64, 0);
    CHECK(p1 != NULL && (((uintptr_t)p1 & 0xfff) == 0) && p2 != NULL, 40);
    struct xmem_stats xs = {0};
    CHECK(XMemGetWorkingSetStatistics(&xs) != 0 && xs.committed >= 4096, 41);
    uint8_t src[16] = { 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16 };
    CHECK(XMemTransferMemory(p1, src, 16, 0) != 0 && ((uint8_t *)p1)[15] == 16, 42);
    XMemFree(p1, align4k);
    XMemFreeDefault(p2, 0);
    void *va = XMemVirtualAlloc(NULL, 65536, 0x3000, 0x04);
    CHECK(va != NULL, 43);
    size_t np = 2;
    uint64_t pfns[2] = {0};
    CHECK(XMemAllocatePhysicalPages(NULL, &np, pfns, 0) != 0 && np == 2, 44);
    CHECK(XMemMapPhysicalPages(va, 2, 0, pfns) != 0, 45);
    void *ptrs[2] = { va, (uint8_t *)va + 4096 };
    CHECK(XMemMapPhysicalPagesScatter(ptrs, 2, 0, pfns) != 0, 46);
    CHECK(XMemFreePhysicalPages(NULL, 2, pfns) != 0, 47);
    CHECK(XMemIsToolsMemAvailable() == 0, 48);

    return 0;
}
