#include <stdint.h>

__declspec(dllexport) int32_t tiny_add_mul(int32_t a, int32_t b, int32_t c) {
    return (a + b) * c;
}

__declspec(dllexport) void tiny_empty_fn(void) {}
