#include <stdint.h>

__declspec(dllimport) int32_t tiny_add_mul(int32_t a, int32_t b, int32_t c);
__declspec(dllimport) void tiny_empty_fn(void);

uint64_t _start(void) {
    tiny_empty_fn();
    int32_t r = tiny_add_mul(3, 4, 6);
    return (r == 42) ? 0 : (uint64_t)r;
}
