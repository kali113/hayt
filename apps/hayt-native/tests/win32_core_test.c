#include <stdint.h>
#include <stddef.h>

typedef uint16_t wchar16_t;

struct filetime { uint32_t low, high; };
struct systemtime { uint16_t y, mo, dow, d, h, mi, s, ms; };
struct memstat {
    uint32_t len, load;
    uint64_t total_phys, avail_phys, total_page, avail_page, total_virt, avail_virt, avail_ext;
};
struct attr_data {
    uint32_t attrs;
    struct filetime c, a, w;
    uint32_t sh, sl;
};
struct find_data {
    uint32_t attrs;
    struct filetime c, a, w;
    uint32_t sh, sl, r0, r1;
    wchar16_t name[260];
    wchar16_t alt[14];
};

__declspec(dllimport) void *GetCurrentProcess(void);
__declspec(dllimport) int32_t GlobalMemoryStatusEx(struct memstat *);
__declspec(dllimport) int32_t CloseHandle(void *);
__declspec(dllimport) uint32_t WaitForSingleObject(void *, uint32_t);
__declspec(dllimport) uint32_t WaitForSingleObjectEx(void *, uint32_t, int32_t);
__declspec(dllimport) uint32_t GetLastError(void);
__declspec(dllimport) void *SetUnhandledExceptionFilter(void *);
__declspec(dllimport) int32_t IsDebuggerPresent(void);
__declspec(dllimport) void InitializeSListHead(uint64_t *);
__declspec(dllimport) const char *GetCommandLineA(void);
__declspec(dllimport) uint32_t GetCurrentThreadId(void);
__declspec(dllimport) uint32_t GetProcessId(void *);
__declspec(dllimport) void GetCurrentThreadStackLimits(size_t *, size_t *);
__declspec(dllimport) int32_t IsProcessorFeaturePresent(uint32_t);
__declspec(dllimport) void GetStartupInfoW(uint8_t *);
__declspec(dllimport) int32_t GetThreadPriority(void *);
__declspec(dllimport) int32_t SetThreadPriority(void *, int32_t);
__declspec(dllimport) int32_t SetProcessPriorityBoost(void *, int32_t);
__declspec(dllimport) int32_t MultiByteToWideChar(uint32_t, uint32_t, const char *, int32_t, wchar16_t *, int32_t);
__declspec(dllimport) int32_t WideCharToMultiByte(uint32_t, uint32_t, const wchar16_t *, int32_t, char *, int32_t, const char *, int32_t *);
__declspec(dllimport) int32_t lstrcmpW(const wchar16_t *, const wchar16_t *);
__declspec(dllimport) void InitializeCriticalSection(void *);
__declspec(dllimport) int32_t InitializeCriticalSectionAndSpinCount(void *, uint32_t);
__declspec(dllimport) void EnterCriticalSection(void *);
__declspec(dllimport) void LeaveCriticalSection(void *);
__declspec(dllimport) void DeleteCriticalSection(void *);
__declspec(dllimport) void AcquireSRWLockExclusive(void *);
__declspec(dllimport) void ReleaseSRWLockExclusive(void *);
__declspec(dllimport) void *CreateEventA(void *, int32_t, int32_t, const char *);
__declspec(dllimport) int32_t SetEvent(void *);
__declspec(dllimport) void *CreateMutexA(void *, int32_t, const char *);
__declspec(dllimport) int32_t ReleaseMutex(void *);
__declspec(dllimport) void *CreateSemaphoreW(void *, int32_t, int32_t, const wchar16_t *);
__declspec(dllimport) int32_t ReleaseSemaphore(void *, int32_t, int32_t *);
__declspec(dllimport) void *CreateThread(void *, size_t, uint32_t (*)(void *), void *, uint32_t, uint32_t *);
__declspec(dllimport) uint64_t GetTickCount64(void);
__declspec(dllimport) void GetSystemTime(struct systemtime *);
__declspec(dllimport) void GetLocalTime(struct systemtime *);
__declspec(dllimport) void GetSystemTimeAsFileTime(struct filetime *);
__declspec(dllimport) int32_t FileTimeToSystemTime(const struct filetime *, struct systemtime *);
__declspec(dllimport) int32_t SystemTimeToFileTime(const struct systemtime *, struct filetime *);
__declspec(dllimport) int32_t FileTimeToLocalFileTime(const struct filetime *, struct filetime *);
__declspec(dllimport) int32_t LocalFileTimeToFileTime(const struct filetime *, struct filetime *);
__declspec(dllimport) int32_t CoInitializeEx(void *, uint32_t);
__declspec(dllimport) void CoUninitialize(void);
__declspec(dllimport) int32_t CoCreateGuid(uint8_t *);
__declspec(dllimport) int32_t StringFromGUID2(const uint8_t *, wchar16_t *, int32_t);
__declspec(dllimport) void *CreateFileW(const wchar16_t *, uint32_t, uint32_t, void *, uint32_t, uint32_t, void *);
__declspec(dllimport) int32_t ReadFile(void *, void *, uint32_t, uint32_t *, void *);
__declspec(dllimport) int32_t WriteFile(void *, const void *, uint32_t, uint32_t *, void *);
__declspec(dllimport) int32_t SetFilePointerEx(void *, int64_t, int64_t *, uint32_t);
__declspec(dllimport) int32_t GetFileSizeEx(void *, int64_t *);
__declspec(dllimport) int32_t SetEndOfFile(void *);
__declspec(dllimport) int32_t FlushFileBuffers(void *);
__declspec(dllimport) int32_t DeleteFileW(const wchar16_t *);
__declspec(dllimport) int32_t CreateDirectoryW(const wchar16_t *, void *);
__declspec(dllimport) int32_t RemoveDirectoryW(const wchar16_t *);
__declspec(dllimport) int32_t MoveFileExW(const wchar16_t *, const wchar16_t *, uint32_t);
__declspec(dllimport) uint32_t GetFileAttributesW(const wchar16_t *);
__declspec(dllimport) uint32_t GetFileAttributesA(const char *);
__declspec(dllimport) int32_t GetFileAttributesExW(const wchar16_t *, int32_t, struct attr_data *);
__declspec(dllimport) int32_t GetFileTime(void *, struct filetime *, struct filetime *, struct filetime *);
__declspec(dllimport) void *FindFirstFileW(const wchar16_t *, struct find_data *);
__declspec(dllimport) int32_t FindNextFileW(void *, struct find_data *);
__declspec(dllimport) int32_t FindClose(void *);
__declspec(dllimport) int32_t GetDiskFreeSpaceExW(const wchar16_t *, uint64_t *, uint64_t *, uint64_t *);

#define CHECK(cond, code) do { if (!(cond)) return (code); } while (0)

static volatile int32_t g_worker_done = 0;
static uint32_t worker_fn(void *p) {
    g_worker_done = (int32_t)(uintptr_t)p;
    return 0;
}

uint64_t _start(void) {
    CHECK(GetCurrentProcess() != NULL, 10);
    CHECK(GetProcessId(GetCurrentProcess()) > 0, 11);
    CHECK(GetCurrentThreadId() != 0, 12);
    CHECK(GetCommandLineA() != NULL, 13);
    CHECK(IsProcessorFeaturePresent(10) == 1, 14);
    uint64_t sl[2] = { 1, 1 };
    InitializeSListHead(sl);
    CHECK(sl[0] == 0 && sl[1] == 0, 15);
    size_t low = 0, high = 0;
    GetCurrentThreadStackLimits(&low, &high);
    CHECK(high > low, 16);
    uint8_t si[104];
    GetStartupInfoW(si);
    CHECK(*(uint32_t *)si == 104, 17);
    struct memstat ms = {0};
    ms.len = sizeof(ms);
    CHECK(GlobalMemoryStatusEx(&ms) != 0 && ms.total_phys > 0, 18);

    /* UTF-8 <-> UTF-16 */
    wchar16_t wb[16] = {0};
    CHECK(MultiByteToWideChar(65001, 0, "abc", 4, wb, 16) == 4, 20);
    CHECK(wb[0] == 'a' && wb[1] == 'b' && wb[2] == 'c' && wb[3] == 0, 21);
    CHECK(lstrcmpW(wb, wb) == 0, 22);
    char nb[16] = {0};
    CHECK(WideCharToMultiByte(65001, 0, wb, 4, nb, 16, NULL, NULL) == 4, 23);
    CHECK(nb[0] == 'a' && nb[2] == 'c' && nb[3] == 0, 24);

    /* Sync + Thread */
    uint64_t cs[8] = {0};
    CHECK(InitializeCriticalSectionAndSpinCount(cs, 100) != 0, 30);
    EnterCriticalSection(cs);
    EnterCriticalSection(cs);
    LeaveCriticalSection(cs);
    LeaveCriticalSection(cs);
    DeleteCriticalSection(cs);

    uint64_t srw = 0;
    AcquireSRWLockExclusive(&srw);
    ReleaseSRWLockExclusive(&srw);

    void *mtx = CreateMutexA(NULL, 1, NULL);
    CHECK(mtx != NULL && ReleaseMutex(mtx) != 0 && CloseHandle(mtx) != 0, 31);

    void *sem = CreateSemaphoreW(NULL, 0, 4, NULL);
    int32_t prev = -1;
    CHECK(sem != NULL && ReleaseSemaphore(sem, 2, &prev) != 0 && prev == 0, 32);
    CHECK(WaitForSingleObject(sem, 100) == 0, 33);
    CHECK(WaitForSingleObjectEx(sem, 100, 0) == 0, 34);
    CHECK(WaitForSingleObject(sem, 1) == 0x102, 35);
    CHECK(CloseHandle(sem) != 0, 36);

    void *ev = CreateEventA(NULL, 1, 0, NULL);
    CHECK(ev != NULL && SetEvent(ev) != 0 && WaitForSingleObject(ev, 100) == 0 && CloseHandle(ev) != 0, 37);

    void *th = CreateThread(NULL, 0, worker_fn, (void *)77, 0, NULL);
    CHECK(th != NULL && WaitForSingleObject(th, 5000) == 0 && CloseHandle(th) != 0, 38);
    CHECK(g_worker_done == 77, 39);

    /* Time + GUID */
    uint64_t t0 = GetTickCount64();
    struct systemtime st = {0};
    GetSystemTime(&st);
    CHECK(st.y >= 2024 && t0 < (1ULL << 50), 40);
    struct filetime ft = {0}, lft = {0};
    GetSystemTimeAsFileTime(&ft);
    CHECK(FileTimeToLocalFileTime(&ft, &lft) != 0 && LocalFileTimeToFileTime(&lft, &ft) != 0, 41);
    CHECK(FileTimeToSystemTime(&ft, &st) != 0 && SystemTimeToFileTime(&st, &ft) != 0, 42);
    CHECK(CoInitializeEx(NULL, 0) == 0, 43);
    uint8_t guid[16] = {0};
    wchar16_t gstr[40] = {0};
    CHECK(CoCreateGuid(guid) == 0 && StringFromGUID2(guid, gstr, 40) == 39 && gstr[0] == '{', 44);
    CoUninitialize();

    /* File I/O & dir */
    wchar16_t dir[] = { '/','t','m','p','/','h','a','y','t','_','w','3','2','_','d', 0 };
    wchar16_t fp[]  = { '/','t','m','p','/','h','a','y','t','_','w','3','2','_','d','/','a','.','b','i','n', 0 };
    wchar16_t fp2[] = { '/','t','m','p','/','h','a','y','t','_','w','3','2','_','d','/','b','.','b','i','n', 0 };
    wchar16_t pat[] = { '/','t','m','p','/','h','a','y','t','_','w','3','2','_','d','/','*', 0 };
    CHECK(CreateDirectoryW(dir, NULL) != 0, 50);
    CHECK(GetFileAttributesW(dir) == 0x10, 51);
    void *hf = CreateFileW(fp, 0xC0000000U, 0, NULL, 2, 0, NULL);
    CHECK((intptr_t)hf != -1, 52);
    uint32_t nw = 0;
    CHECK(WriteFile(hf, "WORLD!", 6, &nw, NULL) != 0 && nw == 6, 53);
    CHECK(FlushFileBuffers(hf) != 0, 54);
    int64_t fsz = 0;
    CHECK(GetFileSizeEx(hf, &fsz) != 0 && fsz == 6, 55);
    int64_t np = -1;
    CHECK(SetFilePointerEx(hf, 0, &np, 0) != 0 && np == 0, 56);
    char fb[8] = {0};
    uint32_t nr = 0;
    CHECK(ReadFile(hf, fb, 6, &nr, NULL) != 0 && nr == 6 && fb[0] == 'W' && fb[5] == '!', 57);
    struct filetime ct = {0};
    CHECK(GetFileTime(hf, &ct, NULL, NULL) != 0 && (ct.low | ct.high) != 0, 58);
    CHECK(SetFilePointerEx(hf, 4, &np, 0) != 0 && SetEndOfFile(hf) != 0, 59);
    CHECK(GetFileSizeEx(hf, &fsz) != 0 && fsz == 4, 60);
    CHECK(CloseHandle(hf) != 0, 61);

    struct attr_data ad = {0};
    CHECK(GetFileAttributesExW(fp, 0, &ad) != 0 && ad.sl == 4, 62);
    CHECK(GetFileAttributesA("/tmp/hayt_w32_d/a.bin") == 0x80, 63);
    struct find_data fd = {0};
    void *hfnd = FindFirstFileW(pat, &fd);
    CHECK((intptr_t)hfnd != -1 && fd.name[0] == 'a', 64);
    CHECK(FindNextFileW(hfnd, &fd) == 0 && GetLastError() == 18, 65);
    CHECK(FindClose(hfnd) != 0, 66);
    CHECK(MoveFileExW(fp, fp2, 1) != 0, 67);
    CHECK(DeleteFileW(fp2) != 0, 68);
    CHECK(RemoveDirectoryW(dir) != 0, 69);

    uint64_t fa = 0, tb = 0, tf = 0;
    CHECK(GetDiskFreeSpaceExW(NULL, &fa, &tb, &tf) != 0 && tb > 0, 70);

    return 0;
}
