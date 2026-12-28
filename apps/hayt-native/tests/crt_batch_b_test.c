#include <stdint.h>
#include <stddef.h>

typedef uint16_t wchar16_t;

struct win_tm {
    int32_t tm_sec, tm_min, tm_hour, tm_mday, tm_mon, tm_year, tm_wday, tm_yday, tm_isdst;
};

struct win_timeb64 {
    int64_t time;
    uint16_t millitm;
    int16_t timezone;
    int16_t dstflag;
    uint16_t _pad;
};

struct win_stat64 {
    uint32_t st_dev;
    uint16_t st_ino;
    uint16_t st_mode;
    int16_t st_nlink, st_uid, st_gid;
    uint16_t _pad0;
    uint32_t st_rdev, _pad1;
    int64_t st_size, st_atime, st_mtime, st_ctime;
};

struct win_lconv {
    const char *decimal_point;
};

struct onexit_table {
    uint64_t *first, *last, *end;
};

/* Time */
__declspec(dllimport) double _difftime64(int64_t, int64_t);
__declspec(dllimport) void _ftime64(struct win_timeb64 *);
__declspec(dllimport) struct win_tm *_gmtime64(const int64_t *);
__declspec(dllimport) int32_t _gmtime64_s(struct win_tm *, const int64_t *);
__declspec(dllimport) int32_t _localtime64_s(struct win_tm *, const int64_t *);
__declspec(dllimport) int64_t _mkgmtime64(struct win_tm *);
__declspec(dllimport) int64_t _mktime64(struct win_tm *);
__declspec(dllimport) int64_t _time64(int64_t *);
__declspec(dllimport) size_t strftime(char *, size_t, const char *, const struct win_tm *);

/* Stdio & fs */
__declspec(dllimport) void *__acrt_iob_func(uint32_t);
__declspec(dllimport) int32_t *__p__commode(void);
__declspec(dllimport) int32_t _set_fmode(int32_t);
__declspec(dllimport) void *fopen(const char *, const char *);
__declspec(dllimport) void *_wfopen(const wchar16_t *, const wchar16_t *);
__declspec(dllimport) int32_t fclose(void *);
__declspec(dllimport) int32_t fflush(void *);
__declspec(dllimport) int32_t fgetc(void *);
__declspec(dllimport) int32_t fputc(int32_t, void *);
__declspec(dllimport) int32_t ungetc(int32_t, void *);
__declspec(dllimport) size_t fread(void *, size_t, size_t, void *);
__declspec(dllimport) size_t fwrite(const void *, size_t, size_t, void *);
__declspec(dllimport) int32_t fseek(void *, int32_t, int32_t);
__declspec(dllimport) int32_t _fseeki64(void *, int64_t, int32_t);
__declspec(dllimport) int32_t ftell(void *);
__declspec(dllimport) int32_t fgetpos(void *, int64_t *);
__declspec(dllimport) int32_t fsetpos(void *, const int64_t *);
__declspec(dllimport) void rewind(void *);
__declspec(dllimport) int32_t setvbuf(void *, char *, int32_t, size_t);
__declspec(dllimport) int32_t _get_stream_buffer_pointers(void *, char **, char **, int32_t *);
__declspec(dllimport) void _lock_file(void *);
__declspec(dllimport) void _unlock_file(void *);
__declspec(dllimport) int32_t _wstat64(const wchar16_t *, struct win_stat64 *);
__declspec(dllimport) int32_t remove(const char *);

__declspec(dllimport) int32_t __stdio_common_vsprintf(uint64_t, char *, size_t, const char *, void *, const uint64_t *);
__declspec(dllimport) int32_t __stdio_common_vsprintf_s(uint64_t, char *, size_t, const char *, void *, const uint64_t *);
__declspec(dllimport) int32_t __stdio_common_vswprintf(uint64_t, wchar16_t *, size_t, const wchar16_t *, void *, const uint64_t *);
__declspec(dllimport) int32_t __stdio_common_vswprintf_s(uint64_t, wchar16_t *, size_t, const wchar16_t *, void *, const uint64_t *);
__declspec(dllimport) int32_t __stdio_common_vsnwprintf_s(uint64_t, wchar16_t *, size_t, size_t, const wchar16_t *, void *, const uint64_t *);
__declspec(dllimport) int32_t __stdio_common_vsscanf(uint64_t, const char *, size_t, const char *, void *, const uint64_t *);
__declspec(dllimport) int32_t __stdio_common_vswscanf(uint64_t, const wchar16_t *, size_t, const wchar16_t *, void *, const uint64_t *);
__declspec(dllimport) int32_t __stdio_common_vfprintf(uint64_t, void *, const char *, void *, const uint64_t *);
__declspec(dllimport) int32_t __stdio_common_vfwprintf(uint64_t, void *, const wchar16_t *, void *, const uint64_t *);

/* Utility / locale / runtime */
__declspec(dllimport) void qsort(void *, size_t, size_t, int32_t (*)(const void *, const void *));
__declspec(dllimport) void *bsearch(const void *, const void *, size_t, size_t, int32_t (*)(const void *, const void *));
__declspec(dllimport) int32_t _configthreadlocale(int32_t);
__declspec(dllimport) const struct win_lconv *localeconv(void);
__declspec(dllimport) int32_t _set_new_mode(int32_t);
__declspec(dllimport) void __setusermatherr(void *);
__declspec(dllimport) int32_t *__p___argc(void);
__declspec(dllimport) char ***__p___argv(void);
__declspec(dllimport) void _c_exit(void);
__declspec(dllimport) void _cexit(void);
__declspec(dllimport) int32_t _configure_narrow_argv(int32_t);
__declspec(dllimport) int32_t _crt_atexit(void (*)(void));
__declspec(dllimport) const char *_get_narrow_winmain_command_line(void);
__declspec(dllimport) int32_t _initialize_narrow_environment(void);
__declspec(dllimport) int32_t _initialize_onexit_table(struct onexit_table *);
__declspec(dllimport) void _initterm(uint64_t *, uint64_t *);
__declspec(dllimport) int32_t _initterm_e(uint64_t *, uint64_t *);
__declspec(dllimport) void _invalid_parameter_noinfo(void);
__declspec(dllimport) int32_t _register_onexit_function(struct onexit_table *, void (*)(void));
__declspec(dllimport) void _register_thread_local_exe_atexit_callback(void (*)(void));
__declspec(dllimport) int32_t _seh_filter_exe(uint32_t, void *);
__declspec(dllimport) void _set_app_type(int32_t);
__declspec(dllimport) void *_set_invalid_parameter_handler(void *);

#define CHECK(cond, code) do { if (!(cond)) return (code); } while (0)

static int str_eq(const char *a, const char *b) {
    while (*a && *b && *a == *b) { a++; b++; }
    return *a == *b;
}

static int32_t cmp_i32(const void *a, const void *b) {
    int32_t va = *(const int32_t *)a;
    int32_t vb = *(const int32_t *)b;
    return (va > vb) - (va < vb);
}

static int32_t g_log[4];
static int32_t g_log_n = 0;

static void init_fn1(void) { g_log[g_log_n++] = 1; }
static int32_t init_e_ok(void) { g_log[g_log_n++] = 2; return 0; }
static void exit_fn_a(void) { g_log[g_log_n++] = 10; }
static void exit_fn_b(void) { g_log[g_log_n++] = 20; }
static int32_t g_inv_called = 0;
static void inv_handler(const wchar16_t *e, const wchar16_t *f, const wchar16_t *fi, uint32_t l, uintptr_t r) {
    (void)e; (void)f; (void)fi; (void)l; (void)r;
    g_inv_called = 1;
}

uint64_t _start(void) {
    /* Time */
    int64_t epoch = 1700000000LL;
    int64_t now = _time64(NULL);
    CHECK(now > epoch, 10);
    CHECK(_difftime64(100, 40) == 60.0, 11);
    struct win_timeb64 tb = {0};
    _ftime64(&tb);
    CHECK(tb.time > epoch && tb.millitm < 1000, 12);
    struct win_tm gm = {0};
    CHECK(_gmtime64_s(&gm, &epoch) == 0 && gm.tm_year == 123 && gm.tm_mon == 10 && gm.tm_mday == 14, 13);
    struct win_tm *gmp = _gmtime64(&epoch);
    CHECK(gmp != NULL && gmp->tm_hour == gm.tm_hour && gmp->tm_min == gm.tm_min, 14);
    CHECK(_mkgmtime64(&gm) == epoch, 15);
    struct win_tm loc = {0};
    CHECK(_localtime64_s(&loc, &epoch) == 0, 16);
    CHECK(_mktime64(&loc) == epoch, 17);
    char tbuf[32];
    CHECK(strftime(tbuf, sizeof(tbuf), "%Y-%m-%d", &gm) == 10 && str_eq(tbuf, "2023-11-14"), 18);

    /* Stdio & fs */
    CHECK(__acrt_iob_func(1) != NULL && __acrt_iob_func(2) != NULL, 20);
    *__p__commode() = 1;
    CHECK(*__p__commode() == 1, 21);
    CHECK(_set_fmode(0x8000) == 0, 22);

    const char *path = "/tmp/hayt_crt_b_test.bin";
    wchar16_t wpath[] = { '/', 't', 'm', 'p', '/', 'h', 'a', 'y', 't', '_', 'c', 'r', 't', '_', 'b', '_', 't', 'e', 's', 't', '.', 'b', 'i', 'n', 0 };
    wchar16_t wmode[] = { 'r', 'b', 0 };

    void *f = fopen(path, "wb");
    CHECK(f != NULL, 23);
    _lock_file(f);
    CHECK(setvbuf(f, NULL, 0, 0) == 0, 24);
    CHECK(fwrite("HELLO", 1, 5, f) == 5, 25);
    CHECK(fputc('!', f) == '!', 26);
    CHECK(fflush(f) == 0, 27);
    _unlock_file(f);
    char *sb = NULL, *sp = NULL;
    int32_t sc = 0;
    CHECK(_get_stream_buffer_pointers(f, &sb, &sp, &sc) == 0, 28);
    CHECK(fclose(f) == 0, 29);

    struct win_stat64 st = {0};
    CHECK(_wstat64(wpath, &st) == 0 && st.st_size == 6, 30);

    f = _wfopen(wpath, wmode);
    CHECK(f != NULL, 31);
    CHECK(fseek(f, 1, 0) == 0 && ftell(f) == 1, 32);
    CHECK(_fseeki64(f, 0, 0) == 0, 33);
    int64_t pos = -1;
    CHECK(fgetpos(f, &pos) == 0 && pos == 0, 34);
    int ch = fgetc(f);
    CHECK(ch == 'H', 35);
    CHECK(ungetc('Z', f) == 'Z' && fgetc(f) == 'Z', 36);
    rewind(f);
    CHECK(fsetpos(f, &pos) == 0, 37);
    char rbuf[8] = {0};
    CHECK(fread(rbuf, 1, 6, f) == 6 && str_eq(rbuf, "HELLO!"), 38);
    CHECK(fclose(f) == 0, 39);
    CHECK(remove(path) == 0, 40);

    /* Printf / scanf with Windows va_list */
    char pbuf[64];
    uint64_t va1[3] = { 42, (uint64_t)"ok", 0xff };
    CHECK(__stdio_common_vsprintf(0, pbuf, sizeof(pbuf), "%d:%s:%x", NULL, va1) == 8, 41);
    CHECK(str_eq(pbuf, "42:ok:ff"), 42);
    CHECK(__stdio_common_vsprintf_s(0, pbuf, sizeof(pbuf), "%04d", NULL, va1) == 4 && str_eq(pbuf, "0042"), 43);

    wchar16_t wfmt[] = { '%', 'd', ':', '%', 's', 0 };
    wchar16_t wval[] = { 'h', 'i', 0 };
    wchar16_t wout[32] = {0};
    uint64_t va2[2] = { 7, (uint64_t)wval };
    CHECK(__stdio_common_vswprintf(0, wout, 32, wfmt, NULL, va2) == 4, 44);
    CHECK(wout[0] == '7' && wout[1] == ':' && wout[2] == 'h' && wout[3] == 'i' && wout[4] == 0, 45);
    CHECK(__stdio_common_vswprintf_s(0, wout, 32, wfmt, NULL, va2) == 4, 46);
    CHECK(__stdio_common_vsnwprintf_s(0, wout, 32, 32, wfmt, NULL, va2) == 4, 47);

    int32_t sd = 0;
    char sstr[16] = {0};
    uint64_t sva[2] = { (uint64_t)&sd, (uint64_t)sstr };
    CHECK(__stdio_common_vsscanf(0, "123 abc", 7, "%d %s", NULL, sva) == 2, 48);
    CHECK(sd == 123 && str_eq(sstr, "abc"), 49);

    wchar16_t winput[] = { '9', '9', ' ', 'z', 0 };
    wchar16_t wsfmt[] = { '%', 'd', ' ', '%', 'c', 0 };
    int32_t wsd = 0;
    wchar16_t wsc = 0;
    uint64_t wsva[2] = { (uint64_t)&wsd, (uint64_t)&wsc };
    CHECK(__stdio_common_vswscanf(0, winput, 4, wsfmt, NULL, wsva) == 2 && wsd == 99 && wsc == 'z', 50);

    /* Utility: qsort & bsearch with guest comparator */
    int32_t arr[6] = { 42, -5, 17, 0, 99, 3 };
    qsort(arr, 6, sizeof(int32_t), cmp_i32);
    CHECK(arr[0] == -5 && arr[1] == 0 && arr[2] == 3 && arr[3] == 17 && arr[4] == 42 && arr[5] == 99, 60);
    int32_t key = 17;
    int32_t *found = (int32_t *)bsearch(&key, arr, 6, sizeof(int32_t), cmp_i32);
    CHECK(found != NULL && *found == 17, 61);
    int32_t miss = 12345;
    CHECK(bsearch(&miss, arr, 6, sizeof(int32_t), cmp_i32) == NULL, 62);

    /* Locale & heap/math mode */
    CHECK(localeconv()->decimal_point[0] == '.', 70);
    CHECK(_configthreadlocale(1) == 2 && _configthreadlocale(0) == 1, 71);
    CHECK(_set_new_mode(1) == 0 && _set_new_mode(0) == 1, 72);
    __setusermatherr(NULL);

    /* Runtime startup & initterm & onexit */
    CHECK(*__p___argc() == 1 && (*__p___argv())[0] != NULL, 80);
    CHECK(_configure_narrow_argv(1) == 0 && _initialize_narrow_environment() == 0, 81);
    CHECK(_get_narrow_winmain_command_line() != NULL, 82);
    _set_app_type(1);
    CHECK(_seh_filter_exe(0, NULL) == 0, 83);
    _c_exit();

    _set_invalid_parameter_handler((void *)inv_handler);
    _invalid_parameter_noinfo();
    CHECK(g_inv_called == 1, 84);

    uint64_t inits[1] = { (uint64_t)init_fn1 };
    _initterm(inits, inits + 1);
    uint64_t init_es[1] = { (uint64_t)init_e_ok };
    CHECK(_initterm_e(init_es, init_es + 1) == 0, 85);
    struct onexit_table ot = {0};
    CHECK(_initialize_onexit_table(&ot) == 0, 86);
    CHECK(_register_onexit_function(&ot, exit_fn_a) == 0, 87);
    CHECK(_crt_atexit(exit_fn_b) == 0, 88);
    _register_thread_local_exe_atexit_callback(NULL);
    _cexit();
    /* Expect init_fn1 (1), init_e_ok (2), exit_fn_b (20), exit_fn_a (10) */
    CHECK(g_log_n == 4 && g_log[0] == 1 && g_log[1] == 2 && g_log[2] == 20 && g_log[3] == 10, 89);

    return 0;
}
