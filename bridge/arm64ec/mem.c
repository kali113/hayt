/* memcpy, memmove and memcmp for the ARM64EC programs (tools/macos/arm64ec-lld-link.sh links them in). Without
 * them Rust's calls go through vcruntime140.dll to Wine 12's ucrtbase.dll, which has vector code for x86-64 only:
 * on ARM64 a copy whose source and destination are not aligned alike goes 8 bytes a turn with shifts, half as
 * fast as NEON, and a comparison 8 bytes a turn (measured on an M5 Pro, Apple family 10, only). memset stays the
 * C runtime's, which is as fast. These are plain NEON with unaligned loads and stores, correct for overlapping
 * memory, and read and write only bytes of the ranges given. tools/tests/arm64ec-mem.sh checks and times them.
 * Compiled with -fno-builtin, or the compiler would make of them calls to themselves. */
#include <arm_neon.h>
#include <stddef.h>
#include <stdint.h>

#ifndef NAME
#define NAME(n) n
#endif

#define LOAD(T, p) ({ T v_; __builtin_memcpy_inline(&v_, (p), sizeof v_); v_; })
#define STORE(T, p, v) ({ T v_ = (v); __builtin_memcpy_inline((p), &v_, sizeof v_); })

void *NAME(memmove)(void *dst, const void *src, size_t n)
{
    uint8_t *d = dst;
    const uint8_t *s = src;

    if (n <= 16) {
        if (n >= 8) {
            uint64_t a = LOAD(uint64_t, s), b = LOAD(uint64_t, s + n - 8);
            STORE(uint64_t, d, a);
            STORE(uint64_t, d + n - 8, b);
        } else if (n >= 4) {
            uint32_t a = LOAD(uint32_t, s), b = LOAD(uint32_t, s + n - 4);
            STORE(uint32_t, d, a);
            STORE(uint32_t, d + n - 4, b);
        } else if (n) {
            uint8_t a = s[0], b = s[n / 2], c = s[n - 1];
            d[0] = a;
            d[n / 2] = b;
            d[n - 1] = c;
        }
        return dst;
    }
    /* From 17 bytes on: everything that is stored last is read first, so overlap is no matter. */
    if (n <= 32) {
        uint8x16_t a = vld1q_u8(s), b = vld1q_u8(s + n - 16);
        vst1q_u8(d, a);
        vst1q_u8(d + n - 16, b);
        return dst;
    }
    if (n <= 64) {
        uint8x16_t a = vld1q_u8(s), b = vld1q_u8(s + 16), y = vld1q_u8(s + n - 32), z = vld1q_u8(s + n - 16);
        vst1q_u8(d, a);
        vst1q_u8(d + 16, b);
        vst1q_u8(d + n - 32, y);
        vst1q_u8(d + n - 16, z);
        return dst;
    }
    if (n <= 128) {
        uint8x16_t a = vld1q_u8(s), b = vld1q_u8(s + 16), c = vld1q_u8(s + 32), e = vld1q_u8(s + 48);
        uint8x16_t w = vld1q_u8(s + n - 64), x = vld1q_u8(s + n - 48), y = vld1q_u8(s + n - 32), z = vld1q_u8(s + n - 16);
        vst1q_u8(d, a);
        vst1q_u8(d + 16, b);
        vst1q_u8(d + 32, c);
        vst1q_u8(d + 48, e);
        vst1q_u8(d + n - 64, w);
        vst1q_u8(d + n - 48, x);
        vst1q_u8(d + n - 32, y);
        vst1q_u8(d + n - 16, z);
        return dst;
    }
    if ((size_t)(d - s) >= n) { /* forwards: the destination does not begin inside the source */
        uint8x16_t w = vld1q_u8(s + n - 64), x = vld1q_u8(s + n - 48), y = vld1q_u8(s + n - 32), z = vld1q_u8(s + n - 16);
        uint8_t *end = d + n;
        uint8x16_t head = vld1q_u8(s);
        size_t skip = 16 - ((uintptr_t)d & 15); /* then the stores are aligned */
        uint8_t *first = d;
        d += skip;
        s += skip;
        uint8x16x4_t v;
        /* Large and apart: pairs with the non-temporal hint, a quarter quicker than plain ones on an M5 from 16 KiB on,
         * as macOS's own copy does it. At least 65 bytes stay for the end below. */
        if (n >= 16384 && (size_t)(s - d) >= n) {
            uint8_t *stop = d + ((size_t)(end - d - 65) & ~(size_t)63);
            vst1q_u8(first, head);
            __asm__ volatile("1: ldnp q0, q1, [%1]\n ldnp q2, q3, [%1, #32]\n stnp q0, q1, [%0]\n stnp q2, q3, [%0, #32]\n"
                             " add %0, %0, #64\n add %1, %1, #64\n cmp %0, %2\n b.lo 1b"
                             : "+r"(d), "+r"(s) : "r"(stop) : "v0", "v1", "v2", "v3", "memory", "cc");
            head = vld1q_u8(s);
            first = d;
        }
        /* The first of the loop is read before the head is stored: they can overlap when moving down. */
        v = (uint8x16x4_t){ { vld1q_u8(s), vld1q_u8(s + 16), vld1q_u8(s + 32), vld1q_u8(s + 48) } };
        vst1q_u8(first, head);
        while ((size_t)(end - d) > 128) {
            s += 64;
            uint8x16x4_t next = { { vld1q_u8(s), vld1q_u8(s + 16), vld1q_u8(s + 32), vld1q_u8(s + 48) } };
            vst1q_u8(d, v.val[0]);
            vst1q_u8(d + 16, v.val[1]);
            vst1q_u8(d + 32, v.val[2]);
            vst1q_u8(d + 48, v.val[3]);
            d += 64;
            v = next;
        }
        /* 65 to 128 bytes are left. */
        vst1q_u8(d, v.val[0]);
        vst1q_u8(d + 16, v.val[1]);
        vst1q_u8(d + 32, v.val[2]);
        vst1q_u8(d + 48, v.val[3]);
        vst1q_u8(end - 64, w);
        vst1q_u8(end - 48, x);
        vst1q_u8(end - 32, y);
        vst1q_u8(end - 16, z);
        return dst;
    }
    /* backwards */
    uint8x16_t a = vld1q_u8(s), b = vld1q_u8(s + 16), c = vld1q_u8(s + 32), e = vld1q_u8(s + 48);
    size_t left = n;
    while (left > 64) {
        const uint8_t *p = s + left - 64;
        uint8x16_t w = vld1q_u8(p), x = vld1q_u8(p + 16), y = vld1q_u8(p + 32), z = vld1q_u8(p + 48);
        vst1q_u8(d + left - 64, w);
        vst1q_u8(d + left - 48, x);
        vst1q_u8(d + left - 32, y);
        vst1q_u8(d + left - 16, z);
        left -= 64;
    }
    vst1q_u8(d, a);
    vst1q_u8(d + 16, b);
    vst1q_u8(d + 32, c);
    vst1q_u8(d + 48, e);
    return dst;
}

void *NAME(memcpy)(void *dst, const void *src, size_t n)
{
    return NAME(memmove)(dst, src, n);
}

int NAME(memcmp)(const void *left, const void *right, size_t n)
{
    const uint8_t *a = left, *b = right;

    while (n >= 64) {
        uint8x16_t x = veorq_u8(vld1q_u8(a), vld1q_u8(b)), y = veorq_u8(vld1q_u8(a + 16), vld1q_u8(b + 16));
        uint8x16_t z = veorq_u8(vld1q_u8(a + 32), vld1q_u8(b + 32)), w = veorq_u8(vld1q_u8(a + 48), vld1q_u8(b + 48));
        if (vmaxvq_u32(vreinterpretq_u32_u8(vorrq_u8(vorrq_u8(x, y), vorrq_u8(z, w))))) break;
        a += 64;
        b += 64;
        n -= 64;
    }
    for (; n >= 8; n -= 8, a += 8, b += 8) {
        uint64_t x = LOAD(uint64_t, a), y = LOAD(uint64_t, b);
        if (x != y) return __builtin_bswap64(x) < __builtin_bswap64(y) ? -1 : 1;
    }
    for (; n; n--, a++, b++)
        if (*a != *b) return *a < *b ? -1 : 1;
    return 0;
}
