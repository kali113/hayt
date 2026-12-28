#include <stdint.h>

__declspec(dllexport) int DllMain(void *h, uint32_t r, void *p) {
    (void)h; (void)r; (void)p;
    return 1;
}

static uint64_t add6(uint64_t a, uint64_t b, uint64_t c, uint64_t d, uint64_t e, uint64_t f) {
    return a * 1 + b * 2 + c * 3 + d * 5 + e * 7 + f * 11;
}

static uint64_t fib(uint64_t n) {
    if (n <= 1) return n;
    return fib(n - 1) + fib(n - 2);
}

typedef uint64_t (*fn6_t)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);

__declspec(dllexport) uint64_t run_test(void) {
    volatile fn6_t fp = add6;
    uint64_t r1 = fp(10, 20, 30, 40, 50, 60);
    uint64_t r2 = fib(15);
    return r1 * 1000 + r2;
}
