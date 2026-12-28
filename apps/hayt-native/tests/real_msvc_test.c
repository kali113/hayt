#include <stdint.h>
#include <stddef.h>

struct std_exc_data { const char *what; uint8_t do_free; };
struct std_ti_data { const char *undec; char dec[32]; };

/* Direct imports from real vcruntime140.dll */
__declspec(dllimport) void *memcpy(void *, const void *, size_t);
__declspec(dllimport) int32_t memcmp(const void *, const void *, size_t);
__declspec(dllimport) void *memset(void *, int32_t, size_t);
__declspec(dllimport) const char *strchr(const char *, int32_t);
__declspec(dllimport) int32_t __std_type_info_compare(const struct std_ti_data *, const struct std_ti_data *);
__declspec(dllimport) void __std_exception_copy(const struct std_exc_data *, struct std_exc_data *);
__declspec(dllimport) void __std_exception_destroy(struct std_exc_data *);

/* Direct imports from real msvcp140.dll */
__declspec(dllimport) void _Mtx_init_in_situ(void *, int32_t);
__declspec(dllimport) void _Mtx_destroy_in_situ(void *);
__declspec(dllimport) int32_t _Mtx_lock(void *);
__declspec(dllimport) int32_t _Mtx_unlock(void *);
__declspec(dllimport) int64_t _Query_perf_counter(void);
__declspec(dllimport) int64_t _Query_perf_frequency(void);
__declspec(dllimport) int64_t _Xtime_get_ticks(void);

#define CHECK(cond, code) do { if (!(cond)) return (code); } while (0)

uint64_t _start(void) {
    /* Execute inside real lifted vcruntime140.dll */
    char buf[32];
    memset(buf, 'Q', 8);
    buf[8] = 0;
    CHECK(buf[0] == 'Q' && buf[7] == 'Q', 10);
    memcpy(buf, "hello!", 7);
    CHECK(memcmp(buf, "hello!", 7) == 0, 11);
    CHECK(strchr(buf, 'l') == buf + 2, 12);
    struct std_ti_data a = { NULL, ".?AVAlpha@@" };
    struct std_ti_data b = { NULL, ".?AVAlpha@@" };
    struct std_ti_data c = { NULL, ".?AVBeta@@" };
    CHECK(__std_type_info_compare(&a, &b) == 0, 13);
    CHECK(__std_type_info_compare(&a, &c) != 0, 14);
    struct std_exc_data e1 = { "real-vcr", 0 }, e2 = { 0, 0 };
    __std_exception_copy(&e1, &e2);
    CHECK(e2.what == e1.what, 15);
    __std_exception_destroy(&e2);
    CHECK(e2.what == NULL, 16);

    /* Execute inside real lifted msvcp140.dll */
    uint64_t mtx[16] = {0};
    _Mtx_init_in_situ(mtx, 0x100);
    CHECK(_Mtx_lock(mtx) == 0, 20);
    CHECK(_Mtx_lock(mtx) == 0, 21);
    CHECK(_Mtx_unlock(mtx) == 0, 22);
    CHECK(_Mtx_unlock(mtx) == 0, 23);
    _Mtx_destroy_in_situ(mtx);
    int64_t freq = _Query_perf_frequency();
    int64_t t1 = _Query_perf_counter();
    int64_t t2 = _Query_perf_counter();
    CHECK(freq > 0 && t2 >= t1, 24);
    CHECK(_Xtime_get_ticks() > 17000000000000000LL, 25);
    return 0;
}
