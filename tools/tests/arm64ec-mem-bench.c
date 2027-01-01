/* Times Wine's ucrtbase against bridge/arm64ec/mem.c: tools/tests/arm64ec-mem.sh time */
#include <windows.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
void *ours_memmove(void *, const void *, size_t); int ours_memcmp(const void *, const void *, size_t);
typedef void *(__cdecl *mv)(void *, const void *, size_t); typedef int (__cdecl *cm)(const void *, const void *, size_t);
static double now(void) { LARGE_INTEGER c, f; QueryPerformanceCounter(&c); QueryPerformanceFrequency(&f); return (double)c.QuadPart / f.QuadPart; }
int main(void) {
    HMODULE m = GetModuleHandleA("ucrtbase.dll"); if (!m) m = LoadLibraryA("ucrtbase.dll");
    volatile mv wm = (mv)GetProcAddress(m, "memmove"), om = ours_memmove; volatile cm wc = (cm)GetProcAddress(m, "memcmp"), oc = ours_memcmp;
    unsigned char *a = calloc(1, (4 << 20) + 128), *b = calloc(1, (4 << 20) + 128); volatile int sink = 0;
    size_t sizes[] = {16, 64, 256, 4096, 65536, 1048576};
    printf("size offset  copy wine/ours GB/s   cmp wine/ours\n");
    for (int i = 0; i < 6; i++) for (int off = 0; off <= 3; off += 3) {
        size_t n = sizes[i], loops = (256u << 20) / n; if (loops > 4000000) loops = 4000000; double r[4];
        for (int k = 0; k < 4; k++) { double best = 1e9; for (int t = 0; t < 7; t++) { double s = now();
            for (size_t l = 0; l < loops; l++) { switch (k) { case 0: wm(b, a + off, n); break; case 1: om(b, a + off, n); break; case 2: sink += wc(a + off, b + off, n); break; default: sink += oc(a + off, b + off, n); } }
            double d = now() - s; if (d < best) best = d; } r[k] = (double)n * loops / best / 1e9; memset(b, 0, n + 8); }
        printf("%7zu %d   %7.1f / %7.1f   %7.1f / %7.1f\n", n, off, r[0], r[1], r[2], r[3]);
    }
    return 0;
}
