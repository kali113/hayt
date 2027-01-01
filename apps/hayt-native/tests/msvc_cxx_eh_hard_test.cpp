/* The harder cases of MSVC C++ exception handling, one exit code each. Built for the MSVC ABI against the
 * Microsoft runtime's `_CxxThrowException` and `__CxxFrameHandler3` (see pe_programs.rs). */
#include <stdint.h>

static volatile int g_log[32];
static volatile int g_n;
static void note(int v) { g_log[g_n++ & 31] = v; }
static void reset() { g_n = 0; }

struct Guard {
    int id;
    explicit Guard(int i) : id(i) {}
    ~Guard() { note(id); }
};

struct Base {
    int code;
    explicit Base(int c) : code(c) {}
    Base(const Base &o) : code(o.code) { note(100); }
};
struct Derived : Base {
    explicit Derived(int c) : Base(c) {}
};

#define NOINLINE __attribute__((noinline))

NOINLINE static void thrower(int v) {
    Guard g(1);
    throw v;
}
NOINLINE static void middle(int v) {
    Guard g(2);
    thrower(v);
    note(99);
}

/* A catch below the entry function, which then returns normally. */
NOINLINE static int catches_and_returns() {
    int got = 0;
    {
        Guard outer(5);
        try {
            Guard inner(3);
            middle(7);
        } catch (int e) {
            note(4);
            got = e;
        }
        note(6);
    }
    return got;
}

NOINLINE static int nested() {
    try {
        try {
            middle(11);
        } catch (const char *) {
            return 1;
        }
    } catch (int e) {
        return e;
    }
    return 2;
}

NOINLINE static int rethrown() {
    try {
        try {
            middle(13);
        } catch (int) {
            Guard g(8);
            throw;
        }
    } catch (int e) {
        return e;
    }
    return 0;
}

NOINLINE static int thrown_from_handler() {
    try {
        try {
            throw 1;
        } catch (int) {
            middle(17);
        }
    } catch (int e) {
        return e;
    }
    return 0;
}

NOINLINE static void throw_derived() { throw Derived(23); }

NOINLINE static int by_reference() {
    try {
        throw_derived();
    } catch (Base &b) {
        b.code += 1;
        return b.code;
    }
    return 0;
}

NOINLINE static int catch_all() {
    try {
        middle(29);
    } catch (...) {
        return 29;
    }
    return 0;
}

NOINLINE static int many() {
    int sum = 0;
    for (int i = 0; i < 2000; i++) {
        try {
            middle(i);
        } catch (int e) {
            sum += e;
        }
    }
    return sum;
}

static bool log_is(const int *want, int n) {
    if (g_n != n) return false;
    for (int i = 0; i < n; i++)
        if (g_log[i] != want[i]) return false;
    return true;
}

extern "C" uint64_t _start(void) {
    reset();
    if (catches_and_returns() != 7) return 10;
    {
        static const int want[] = { 1, 2, 3, 4, 6, 5 };
        if (!log_is(want, 6)) return 11;
    }
    if (nested() != 11) return 12;
    reset();
    if (rethrown() != 13) return 13;
    {
        static const int want[] = { 1, 2, 8 };
        if (!log_is(want, 3)) return 14;
    }
    if (thrown_from_handler() != 17) return 15;
    if (by_reference() != 24) return 16;
    if (catch_all() != 29) return 17;
    if (many() != 1999 * 1000) return 18;
    return 0;
}

extern "C" void *const type_info_vftable asm("??_7type_info@@6B@") = 0;
