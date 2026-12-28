#include <stdint.h>
#include <stddef.h>

typedef uint16_t wchar16_t;
struct filetime { uint32_t low, high; };

__declspec(dllimport) void *CreateEventA(void *, int32_t, int32_t, const char *);
__declspec(dllimport) int32_t SetEvent(void *);
__declspec(dllimport) int32_t ResetEvent(void *);
__declspec(dllimport) uint32_t WaitForSingleObject(void *, uint32_t);
__declspec(dllimport) uint32_t WaitForMultipleObjects(uint32_t, void *const *, int32_t, uint32_t);
__declspec(dllimport) int32_t CloseHandle(void *);
__declspec(dllimport) void *GetProcAddress(void *, const char *);
__declspec(dllimport) void *CreateFileW(const wchar16_t *, uint32_t, uint32_t, void *, uint32_t, uint32_t, void *);
__declspec(dllimport) int32_t SetFileTime(void *, const struct filetime *, const struct filetime *, const struct filetime *);
__declspec(dllimport) int32_t GetFileTime(void *, struct filetime *, struct filetime *, struct filetime *);
__declspec(dllimport) int32_t DeleteFileW(const wchar16_t *);

#define CHECK(cond, code) do { if (!(cond)) return (code); } while (0)

uint64_t _start(void) {
    /* ResetEvent + WaitForMultipleObjects */
    void *e1 = CreateEventA(NULL, 1, 0, NULL);
    void *e2 = CreateEventA(NULL, 1, 1, NULL);
    void *arr[2] = { e1, e2 };
    CHECK(WaitForMultipleObjects(2, arr, 0, 50) == 1, 10);
    CHECK(ResetEvent(e2) != 0, 11);
    CHECK(WaitForSingleObject(e2, 5) == 0x102, 12);
    CHECK(SetEvent(e1) != 0 && SetEvent(e2) != 0, 13);
    CHECK(WaitForMultipleObjects(2, arr, 1, 50) == 0, 14);
    CHECK(CloseHandle(e1) != 0 && CloseHandle(e2) != 0, 15);

    /* GetProcAddress */
    CHECK(GetProcAddress(NULL, "Sleep") != NULL, 20);
    CHECK(GetProcAddress(NULL, "DefinitelyMissingSymbolXYZ") == NULL, 21);

    /* SetFileTime */
    wchar16_t fp[] = { '/','t','m','p','/','h','a','y','t','_','s','f','t','.','b','i','n', 0 };
    void *hf = CreateFileW(fp, 0xC0000000U, 0, NULL, 2, 0, NULL);
    CHECK((intptr_t)hf != -1, 30);
    /* 2023-11-14T22:13:20Z -> Unix 1700000000 -> FILETIME 133444736000000000 */
    uint64_t ft64 = 133444736000000000ULL;
    struct filetime ft = { (uint32_t)ft64, (uint32_t)(ft64 >> 32) };
    CHECK(SetFileTime(hf, NULL, &ft, &ft) != 0, 31);
    struct filetime got = {0};
    CHECK(GetFileTime(hf, NULL, NULL, &got) != 0 && got.low == ft.low && got.high == ft.high, 32);
    CHECK(CloseHandle(hf) != 0 && DeleteFileW(fp) != 0, 33);
    return 0;
}
