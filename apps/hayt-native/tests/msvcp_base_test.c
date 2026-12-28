#include <stdint.h>
#include <stddef.h>

__declspec(dllimport) void _Mtx_init_in_situ(void *, int32_t);
__declspec(dllimport) void _Mtx_destroy_in_situ(void *);
__declspec(dllimport) int32_t _Mtx_lock(void *);
__declspec(dllimport) int32_t _Mtx_unlock(void *);
__declspec(dllimport) int64_t _Query_perf_counter(void);
__declspec(dllimport) int64_t _Query_perf_frequency(void);
__declspec(dllimport) int64_t _Xtime_get_ticks(void);

#define CHECK(cond, code) do { if (!(cond)) return (code); } while (0)

uint64_t _start(void) {
    uint64_t mtx[16] = {0};
    _Mtx_init_in_situ(mtx, 0x100 /* recursive */);
    CHECK(_Mtx_lock(mtx) == 0, 10);
    CHECK(_Mtx_lock(mtx) == 0, 11);
    CHECK(_Mtx_unlock(mtx) == 0, 12);
    CHECK(_Mtx_unlock(mtx) == 0, 13);
    _Mtx_destroy_in_situ(mtx);

    int64_t f = _Query_perf_frequency();
    int64_t c1 = _Query_perf_counter();
    int64_t c2 = _Query_perf_counter();
    CHECK(f > 0 && c2 >= c1, 20);
    CHECK(_Xtime_get_ticks() > 17000000000000000LL, 21);
    return 0;
}
