/* Waits and threads: a wait for all objects takes all or none, and a thread has one id everywhere. */
#include <stdint.h>
#include <stddef.h>

typedef void *HANDLE;
typedef uint32_t DWORD;
#define IMPORT __declspec(dllimport)
IMPORT HANDLE CreateEventW(void *, int, int, const void *);
IMPORT int SetEvent(HANDLE);
IMPORT HANDLE CreateSemaphoreW(void *, int32_t, int32_t, const void *);
IMPORT int ReleaseSemaphore(HANDLE, int32_t, int32_t *);
IMPORT HANDLE CreateMutexA(void *, int, const char *);
IMPORT int ReleaseMutex(HANDLE);
IMPORT DWORD WaitForSingleObject(HANDLE, DWORD);
IMPORT DWORD WaitForMultipleObjects(DWORD, const HANDLE *, int, DWORD);
IMPORT HANDLE CreateThread(void *, size_t, DWORD (*)(void *), void *, DWORD, DWORD *);
IMPORT DWORD ResumeThread(HANDLE);
IMPORT DWORD GetCurrentThreadId(void);
IMPORT DWORD GetThreadId(HANDLE);
IMPORT int CloseHandle(HANDLE);
IMPORT void Sleep(DWORD);
IMPORT uintptr_t _beginthreadex(void *, unsigned, unsigned (*)(void *), void *, unsigned, unsigned *);

#define CHECK(cond, code) do { if (!(cond)) return (code); } while (0)
#define TIMEOUT 0x102u

static HANDLE g_a, g_b, g_go;
static volatile DWORD g_ids[2];
static volatile int g_ran, g_failed;

/* Two semaphores taken together, named in either order by different threads. */
static DWORD take_both(void *arg) {
    HANDLE pair[2];
    pair[0] = arg ? g_a : g_b;
    pair[1] = arg ? g_b : g_a;
    for (int i = 0; i < 300; i++) {
        if (WaitForMultipleObjects(2, pair, 1, 5000) != 0) {
            g_failed = 1;
            return 1;
        }
        ReleaseSemaphore(g_a, 1, NULL);
        ReleaseSemaphore(g_b, 1, NULL);
    }
    return 0;
}
static DWORD report_id(void *arg) {
    g_ids[(uintptr_t)arg] = GetCurrentThreadId();
    g_ran++;
    WaitForSingleObject(g_go, 5000);
    return 0;
}
static unsigned crt_thread(void *arg) {
    g_ids[(uintptr_t)arg] = GetCurrentThreadId();
    return 0;
}

uint64_t _start(void) {
    /* A wait for all that times out leaves the signalled objects signalled. */
    HANDLE event = CreateEventW(NULL, 0, 1, NULL), never = CreateEventW(NULL, 0, 0, NULL);
    HANDLE pair[2] = { event, never };
    CHECK(WaitForMultipleObjects(2, pair, 1, 30) == TIMEOUT, 10);
    CHECK(WaitForSingleObject(event, 0) == 0, 11);
    HANDLE sem = CreateSemaphoreW(NULL, 1, 1, NULL);
    pair[0] = sem;
    CHECK(WaitForMultipleObjects(2, pair, 1, 30) == TIMEOUT, 12);
    CHECK(WaitForSingleObject(sem, 0) == 0, 13);
    HANDLE mutex = CreateMutexA(NULL, 0, NULL);
    pair[0] = mutex;
    CHECK(WaitForMultipleObjects(2, pair, 1, 30) == TIMEOUT, 14);
    CHECK(ReleaseMutex(mutex) == 0, 15); /* not owned */
    CHECK(SetEvent(never), 16);
    CHECK(WaitForMultipleObjects(2, pair, 1, 30) == 0, 17);
    CHECK(ReleaseMutex(mutex) != 0, 18);
    CHECK(WaitForSingleObject(never, 0) == TIMEOUT, 19); /* consumed by the wait for all */

    /* Two semaphores, several threads, opposite orders. */
    g_a = CreateSemaphoreW(NULL, 1, 1, NULL);
    g_b = CreateSemaphoreW(NULL, 1, 1, NULL);
    HANDLE threads[4];
    for (int i = 0; i < 4; i++) {
        threads[i] = CreateThread(NULL, 0, take_both, (void *)(uintptr_t)(i & 1), 0, NULL);
        CHECK(threads[i] != NULL, 20);
    }
    CHECK(WaitForMultipleObjects(4, threads, 1, 20000) == 0, 21);
    CHECK(!g_failed, 22);

    /* One id per thread; a running thread is not signalled, an ended one stays signalled. */
    g_go = CreateEventW(NULL, 1, 0, NULL);
    DWORD ids[2] = { 0, 0 };
    HANDLE first = CreateThread(NULL, 0, report_id, (void *)0, 0, &ids[0]);
    HANDLE second = CreateThread(NULL, 0, report_id, (void *)1, 0, &ids[1]);
    for (int i = 0; i < 2000 && g_ran < 2; i++) Sleep(1);
    CHECK(ids[0] == g_ids[0] && ids[1] == g_ids[1], 30);
    CHECK(ids[0] != ids[1] && ids[0] != GetCurrentThreadId(), 31);
    CHECK(GetThreadId(first) == ids[0] && GetThreadId(second) == ids[1], 32);
    CHECK(WaitForSingleObject(first, 20) == TIMEOUT, 33);
    SetEvent(g_go);
    CHECK(WaitForSingleObject(first, 5000) == 0 && WaitForSingleObject(first, 0) == 0, 34);
    CHECK(WaitForSingleObject(second, 5000) == 0, 35);
    CHECK(CloseHandle(first), 36);

    /* CREATE_SUSPENDED: nothing runs until the thread is resumed. */
    g_ran = 0;
    HANDLE suspended = CreateThread(NULL, 0, report_id, (void *)0, 4, &ids[0]);
    Sleep(30);
    CHECK(g_ran == 0, 40);
    CHECK(ResumeThread(suspended) == 1, 41);
    CHECK(WaitForSingleObject(suspended, 5000) == 0 && g_ran == 1 && g_ids[0] == ids[0], 42);

    unsigned crt_id = 0;
    HANDLE crt = (HANDLE)_beginthreadex(NULL, 0, crt_thread, (void *)1, 0, &crt_id);
    CHECK(crt != NULL, 50);
    CHECK(WaitForSingleObject(crt, 5000) == 0, 51);
    CHECK(g_ids[1] == crt_id && GetThreadId(crt) == crt_id, 52);
    return 0;
}
