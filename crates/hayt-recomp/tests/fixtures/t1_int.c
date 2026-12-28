#include <stdint.h>

__declspec(dllexport) int DllMain(void *h, uint32_t r, void *p) {
    (void)h; (void)r; (void)p;
    return 1;
}

__declspec(dllexport) uint64_t run_test(void) {
    uint64_t acc = 0x123456789abcdef0ULL;
    for (uint64_t i = 1; i <= 100; i++) {
        acc ^= (i * 0x9e3779b97f4a7c15ULL);
        acc = (acc << 7) | (acc >> (64 - 7));
        acc += (acc / (i + 3)) - (acc % (i + 5));
    }
    return acc;
}
