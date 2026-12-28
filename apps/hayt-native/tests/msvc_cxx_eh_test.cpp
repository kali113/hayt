#include <stdint.h>

/* Compiled with:
 *   /opt/homebrew/opt/llvm/bin/clang++ -target x86_64-pc-windows-msvc -O1 -fno-builtin \
 *       -ffreestanding -fexceptions -fcxx-exceptions -c msvc_cxx_eh_test.cpp -o /tmp/msvc_cxx_eh_test.obj
 * Linked with lld-link against real vcruntime140.dll import lib -> emits real _CxxThrowException + __CxxFrameHandler3!
 */

struct TypeDesc {
    void *pVFTable;
    void *spare;
    char name[16];
};

static int throw_value(int v) {
    if (v == 0) {
        throw 42;
    }
    return v + 1;
}

extern "C" uint64_t _start(void) {
    int caught = 0;
    try {
        (void)throw_value(0);
    } catch (int e) {
        caught = e;
    }
    if (caught != 42) {
        return 10;
    }
    if (throw_value(5) != 6) {
        return 11;
    }
    return 0;
}
