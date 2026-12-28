#include <stdint.h>

static volatile uint64_t g_counter = 0;

__declspec(dllexport) int DllMain(void *h, uint32_t r, void *p) {
    (void)h; (void)r; (void)p;
    return 1;
}

__declspec(dllexport) uint64_t run_test(void) {
    g_counter = 10;
    uint64_t prev = __sync_fetch_and_add(&g_counter, 32);
    uint64_t swapped = __sync_val_compare_and_swap(&g_counter, 42, 100);
    uint64_t old = __sync_lock_test_and_set(&g_counter, 777);
    for (uint64_t i = 0; i < 50; i++) {
        __sync_fetch_and_add(&g_counter, i);
    }
    return prev + swapped + old + g_counter;
}
