/* Hardware faults in a program's own code reach its handlers: `__except` takes an access violation, also one in
 * a function it calls, and a divide by zero; a vectored handler fixes the cause and continues. */
#include <stdint.h>

typedef struct { uint32_t code, flags; void *next, *address; uint32_t count; uintptr_t info[15]; } Record;
typedef struct { Record *record; void *context; } Pointers;
__declspec(dllimport) void ExitProcess(uint32_t);
__declspec(dllimport) void *AddVectoredExceptionHandler(uint32_t, long (*)(Pointers *));
__declspec(dllimport) uint32_t RemoveVectoredExceptionHandler(void *);
__declspec(dllimport) void *VirtualAlloc(void *, uint64_t, uint32_t, uint32_t);
__declspec(dllimport) int VirtualProtect(void *, uint64_t, uint32_t, uint32_t *);
unsigned long _exception_code(void);
void *_exception_info(void);

#define NOINLINE __declspec(noinline)
static volatile uintptr_t g_bad = 0x10;
static volatile int g_zero;
static volatile uintptr_t g_seen_address, g_seen_write;
static char *volatile g_page;
static volatile int g_handled;

static int note(Pointers *p) {
    g_seen_write = p->record->info[0];
    g_seen_address = p->record->info[1];
    return 1;
}

NOINLINE static int reads(void) {
    __try {
        return *(volatile int *)g_bad;
    } __except (note(_exception_info())) {
        return (int)_exception_code();
    }
}

NOINLINE static void leaf_store(volatile int *p) { *p = 1; }
NOINLINE static int writes_in_callee(void) {
    __try {
        leaf_store((volatile int *)g_bad);
    } __except (note(_exception_info())) {
        return (int)_exception_code();
    }
    return 0;
}

NOINLINE static int divides(int a) {
    __try {
        return a / g_zero;
    } __except (1) {
        return (int)_exception_code();
    }
}

static long make_writable(Pointers *p) {
    uint32_t old;
    if (p->record->code != 0xC0000005u || p->record->info[1] != (uintptr_t)g_page) return 0;
    g_handled++;
    VirtualProtect(g_page, 0x4000, 4 /* PAGE_READWRITE */, &old);
    return -1; /* EXCEPTION_CONTINUE_EXECUTION */
}

NOINLINE static int stores_to_protected_page(void) {
    __try {
        *(volatile int *)g_page = 77;
        return *(volatile int *)g_page;
    } __except (1) {
        return -1;
    }
}

void _start(void) {
    if (reads() != (int)0xC0000005) ExitProcess(10);
    if (g_seen_address != 0x10 || g_seen_write != 0) ExitProcess(11);
    if (writes_in_callee() != (int)0xC0000005) ExitProcess(12);
    if (g_seen_address != 0x10 || g_seen_write != 1) ExitProcess(13);
    if (divides(5) != (int)0xC0000094) ExitProcess(14);
    if (reads() != (int)0xC0000005) ExitProcess(15);

    g_page = VirtualAlloc(0, 0x4000, 0x3000 /* RESERVE|COMMIT */, 1 /* PAGE_NOACCESS */);
    if (!g_page) ExitProcess(20);
    void *handler = AddVectoredExceptionHandler(1, make_writable);
    if (!handler) ExitProcess(21);
    if (stores_to_protected_page() != 77 || g_handled != 1) ExitProcess(22);
    if (!RemoveVectoredExceptionHandler(handler)) ExitProcess(23);
    uint32_t old;
    VirtualProtect(g_page, 0x4000, 1, &old);
    if (stores_to_protected_page() != -1 || g_handled != 1) ExitProcess(24);
    ExitProcess(0);
}
