#include <stdint.h>

__declspec(dllexport) int DllMain(void *h, uint32_t r, void *p) {
    (void)h; (void)r; (void)p;
    return 1;
}

__declspec(dllexport) uint64_t run_test(void) {
    float a[4] = {1.5f, 2.25f, 3.75f, 4.0f};
    float b[4] = {0.5f, 1.5f, 2.0f, 9.0f};
    double sum = 0.0;
    for (int i = 0; i < 4; i++) {
        float x = a[i] * b[i] + (a[i] - b[i]);
        float s = __builtin_sqrtf(x > 0.0f ? x : 1.0f);
        sum += (double)s;
    }
    return (uint64_t)(sum * 10000.0);
}
