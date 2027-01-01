/* Structured exception handling as MSVC compiles it: `__except` filters, `__finally` blocks and a continued
 * exception, through `__C_specific_handler`. */
#include <stdint.h>

__declspec(dllimport) void RaiseException(uint32_t, uint32_t, uint32_t, const uintptr_t *);
__declspec(dllimport) void ExitProcess(uint32_t);
unsigned long _exception_code(void);

#define NOINLINE __declspec(noinline)
static volatile int g_log[16], g_n;
static void note(int v) { g_log[g_n++ & 15] = v; }

NOINLINE static void raise(uint32_t code) { RaiseException(code, 0, 0, 0); }

NOINLINE static void with_finally(uint32_t code) {
    __try {
        raise(code);
        note(99);
    } __finally {
        note(1);
    }
}

NOINLINE static int caught(void) {
    __try {
        with_finally(0xE0000001);
    } __except (1) {
        note(2);
        return (int)_exception_code();
    }
    return 0;
}

static volatile int g_filtered;
NOINLINE static int filtered(void) {
    __try {
        __try {
            with_finally(0xE0000002);
        } __except (_exception_code() == 0xE0000009) {
            return 1;
        }
    } __except (g_filtered++, _exception_code() == 0xE0000002) {
        return 2;
    }
    return 3;
}

NOINLINE static int continued(void) {
    volatile int after = 0;
    __try {
        raise(0xE0000003);
        after = 7;
    } __except (-1) {
        return 0;
    }
    return after;
}

NOINLINE static int local_unwind_not_taken(void) {
    int v = 0;
    __try {
        v = 4;
    } __finally {
        v++;
    }
    return v;
}

void _start(void) {
    if (caught() != (int)0xE0000001) ExitProcess(10);
    if (g_n != 2 || g_log[0] != 1 || g_log[1] != 2) ExitProcess(11);
    g_n = 0;
    if (filtered() != 2) ExitProcess(12);
    if (g_filtered != 1 || g_n != 1 || g_log[0] != 1) ExitProcess(13);
    if (continued() != 7) ExitProcess(14);
    if (local_unwind_not_taken() != 5) ExitProcess(15);
    ExitProcess(0);
}
