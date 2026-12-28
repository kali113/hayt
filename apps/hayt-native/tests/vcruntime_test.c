#include <stdint.h>
#include <stddef.h>

typedef uint16_t wchar16_t;

struct std_exc_data {
    const char *what;
    uint8_t do_free;
};

struct std_ti_data {
    const char *undecorated;
    char decorated[32];
};

__declspec(dllimport) const void *memchr(const void *, int32_t, size_t);
__declspec(dllimport) int32_t memcmp(const void *, const void *, size_t);
__declspec(dllimport) void *memcpy(void *, const void *, size_t);
__declspec(dllimport) void *memmove(void *, const void *, size_t);
__declspec(dllimport) void *memset(void *, int32_t, size_t);
__declspec(dllimport) const char *strchr(const char *, int32_t);
__declspec(dllimport) const char *strrchr(const char *, int32_t);
__declspec(dllimport) const char *strstr(const char *, const char *);
__declspec(dllimport) const wchar16_t *wcsrchr(const wchar16_t *, wchar16_t);
__declspec(dllimport) void __std_exception_copy(const struct std_exc_data *, struct std_exc_data *);
__declspec(dllimport) void __std_exception_destroy(struct std_exc_data *);
__declspec(dllimport) int32_t __std_type_info_compare(const struct std_ti_data *, const struct std_ti_data *);
__declspec(dllimport) void *_set_purecall_handler(void *);
__declspec(dllimport) void **__current_exception(void);
__declspec(dllimport) void **__current_exception_context(void);

#define CHECK(cond, code) do { if (!(cond)) return (code); } while (0)

static volatile int32_t g_purecall_flag = 0;
static void dummy_purecall(void) { g_purecall_flag = 1; }

uint64_t _start(void) {
    char buf[32];
    memset(buf, 'A', 10);
    buf[10] = 0;
    CHECK(buf[0] == 'A' && buf[9] == 'A', 10);
    memcpy(buf, "hello", 6);
    CHECK(memcmp(buf, "hello", 6) == 0, 11);
    memmove(buf + 2, buf, 5);
    CHECK(memcmp(buf, "hehell", 6) == 0, 12);
    CHECK(memchr("abcdef", 'd', 6) != NULL, 13);
    CHECK(strchr("ababa", 'b') == &buf[0] ? 0 : strchr("ababa", 'b')[1] == 'a', 14);
    const char *s = "ababa";
    CHECK(strrchr(s, 'b') == s + 3, 15);
    CHECK(strstr("hello world", "wor") != NULL, 16);
    wchar16_t ws[] = { 'a', 'b', 'c', 'b', 'd', 0 };
    CHECK(wcsrchr(ws, 'b') == ws + 3, 17);

    struct std_exc_data e1 = { "boom", 0 };
    struct std_exc_data e2 = { 0, 0 };
    __std_exception_copy(&e1, &e2);
    CHECK(e2.what == e1.what && e2.do_free == 0, 20);
    __std_exception_destroy(&e2);
    CHECK(e2.what == NULL && e2.do_free == 0, 21);

    struct std_ti_data t1 = { NULL, ".?AVFoo@@" };
    struct std_ti_data t2 = { NULL, ".?AVFoo@@" };
    struct std_ti_data t3 = { NULL, ".?AVBar@@" };
    CHECK(__std_type_info_compare(&t1, &t2) == 0, 22);
    CHECK(__std_type_info_compare(&t1, &t3) != 0, 23);

    CHECK(_set_purecall_handler((void *)dummy_purecall) == NULL, 24);
    CHECK(_set_purecall_handler(NULL) == (void *)dummy_purecall, 25);

    void **ce = __current_exception();
    void **cec = __current_exception_context();
    *ce = (void *)0x1234;
    *cec = (void *)0x5678;
    CHECK(*__current_exception() == (void *)0x1234, 26);
    CHECK(*__current_exception_context() == (void *)0x5678, 27);

    return 0;
}
