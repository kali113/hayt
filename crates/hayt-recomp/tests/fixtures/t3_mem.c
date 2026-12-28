#include <stdint.h>

__declspec(dllexport) int DllMain(void *h, uint32_t r, void *p) {
    (void)h; (void)r; (void)p;
    return 1;
}

__declspec(dllexport) uint64_t run_test(void) {
    uint8_t buf[128];
    for (int i = 0; i < 128; i++) {
        buf[i] = (uint8_t)((i * 37 + 13) & 0xff);
    }
    uint64_t total = 0;
    for (int i = 0; i < 120; i += 3) {
        uint64_t v = 0;
        for (int j = 0; j < 8; j++) {
            v |= ((uint64_t)buf[i + j]) << (j * 8);
        }
        total += v;
    }
    return total;
}
