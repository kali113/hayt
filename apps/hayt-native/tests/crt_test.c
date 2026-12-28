#include <stdint.h>
#include <stddef.h>

typedef uint16_t wchar16_t;

__declspec(dllimport) double acos(double);
__declspec(dllimport) float acosf(float);
__declspec(dllimport) double asin(double);
__declspec(dllimport) float asinf(float);
__declspec(dllimport) double atan(double);
__declspec(dllimport) double atan2(double, double);
__declspec(dllimport) float atan2f(float, float);
__declspec(dllimport) float atanf(float);
__declspec(dllimport) float cbrtf(float);
__declspec(dllimport) float ceilf(float);
__declspec(dllimport) double cos(double);
__declspec(dllimport) float cosf(float);
__declspec(dllimport) float erff(float);
__declspec(dllimport) double exp(double);
__declspec(dllimport) double exp2(double);
__declspec(dllimport) float exp2f(float);
__declspec(dllimport) float expf(float);
__declspec(dllimport) double fmod(double, double);
__declspec(dllimport) float fmodf(float, float);
__declspec(dllimport) double log(double);
__declspec(dllimport) float log10f(float);
__declspec(dllimport) double log2(double);
__declspec(dllimport) float log2f(float);
__declspec(dllimport) float logf(float);
__declspec(dllimport) int32_t lroundf(float);
__declspec(dllimport) double modf(double, double *);
__declspec(dllimport) float modff(float, float *);
__declspec(dllimport) float nextafterf(float, float);
__declspec(dllimport) float nexttowardf(float, double);
__declspec(dllimport) double pow(double, double);
__declspec(dllimport) float powf(float, float);
__declspec(dllimport) float remainderf(float, float);
__declspec(dllimport) double sin(double);
__declspec(dllimport) float sinf(float);
__declspec(dllimport) float sinhf(float);
__declspec(dllimport) double tan(double);
__declspec(dllimport) float tanf(float);
__declspec(dllimport) int32_t _dtest(const double *);
__declspec(dllimport) int32_t _fdtest(const float *);
__declspec(dllimport) int32_t _fdsign(float);

__declspec(dllimport) void *malloc(size_t);
__declspec(dllimport) void *calloc(size_t, size_t);
__declspec(dllimport) void *realloc(void *, size_t);
__declspec(dllimport) void free(void *);

__declspec(dllimport) int32_t _stricmp(const char *, const char *);
__declspec(dllimport) int32_t _strnicmp(const char *, const char *, size_t);
__declspec(dllimport) int32_t _wcsicoll(const wchar16_t *, const wchar16_t *);
__declspec(dllimport) int32_t _wcsnicmp(const wchar16_t *, const wchar16_t *, size_t);
__declspec(dllimport) int32_t isalnum(int32_t);
__declspec(dllimport) int32_t isalpha(int32_t);
__declspec(dllimport) int32_t isdigit(int32_t);
__declspec(dllimport) int32_t islower(int32_t);
__declspec(dllimport) int32_t isspace(int32_t);
__declspec(dllimport) int32_t isxdigit(int32_t);
__declspec(dllimport) char *strcat(char *, const char *);
__declspec(dllimport) int32_t strcat_s(char *, size_t, const char *);
__declspec(dllimport) int32_t strcmp(const char *, const char *);
__declspec(dllimport) char *strcpy(char *, const char *);
__declspec(dllimport) int32_t strcpy_s(char *, size_t, const char *);
__declspec(dllimport) size_t strcspn(const char *, const char *);
__declspec(dllimport) size_t strlen(const char *);
__declspec(dllimport) char *strncat(char *, const char *, size_t);
__declspec(dllimport) int32_t strncmp(const char *, const char *, size_t);
__declspec(dllimport) char *strncpy(char *, const char *, size_t);
__declspec(dllimport) int32_t strncpy_s(char *, size_t, const char *, size_t);
__declspec(dllimport) const char *strpbrk(const char *, const char *);
__declspec(dllimport) char *strtok(char *, const char *);
__declspec(dllimport) char *strtok_s(char *, const char *, char **);
__declspec(dllimport) int32_t tolower(int32_t);
__declspec(dllimport) int32_t toupper(int32_t);
__declspec(dllimport) int32_t wcscat_s(wchar16_t *, size_t, const wchar16_t *);
__declspec(dllimport) int32_t wcscmp(const wchar16_t *, const wchar16_t *);
__declspec(dllimport) int32_t wcscoll(const wchar16_t *, const wchar16_t *);
__declspec(dllimport) size_t wcslen(const wchar16_t *);
__declspec(dllimport) wchar16_t *wcsncpy(wchar16_t *, const wchar16_t *, size_t);

__declspec(dllimport) char *_itoa(int32_t, char *, int32_t);
__declspec(dllimport) int64_t _strtoi64(const char *, const char **, int32_t);
__declspec(dllimport) uint64_t _strtoui64(const char *, const char **, int32_t);
__declspec(dllimport) double atof(const char *);
__declspec(dllimport) int32_t atoi(const char *);
__declspec(dllimport) int64_t atoll(const char *);
__declspec(dllimport) double strtod(const char *, char **);
__declspec(dllimport) float strtof(const char *, char **);
__declspec(dllimport) int32_t strtol(const char *, const char **, int32_t);
__declspec(dllimport) int64_t strtoll(const char *, const char **, int32_t);
__declspec(dllimport) uint32_t strtoul(const char *, const char **, int32_t);
__declspec(dllimport) uint64_t strtoull(const char *, const char **, int32_t);

__declspec(dllimport) int32_t rand(void);
__declspec(dllimport) void srand(uint32_t);

__declspec(dllimport) int32_t *_errno(void);
__declspec(dllimport) int32_t _get_errno(int32_t *);
__declspec(dllimport) int32_t _set_errno(int32_t);

static int near_d(double a, double b, double eps) {
    double d = a - b;
    if (d < 0) d = -d;
    return d <= eps;
}

static int near_f(float a, float b, float eps) {
    float d = a - b;
    if (d < 0) d = -d;
    return d <= eps;
}

#define CHECK(cond, code) do { if (!(cond)) return (code); } while (0)

uint64_t _start(void) {
    /* Math */
    CHECK(near_d(acos(1.0), 0.0, 1e-12), 10);
    CHECK(near_f(acosf(1.0f), 0.0f, 1e-6f), 11);
    CHECK(near_d(asin(0.0), 0.0, 1e-12), 12);
    CHECK(near_f(asinf(0.0f), 0.0f, 1e-6f), 13);
    CHECK(near_d(atan(1.0), 0.7853981633974483, 1e-12), 14);
    CHECK(near_d(atan2(1.0, 1.0), 0.7853981633974483, 1e-12), 15);
    CHECK(near_f(atan2f(1.0f, 1.0f), 0.78539816f, 1e-6f), 16);
    CHECK(near_f(atanf(0.0f), 0.0f, 1e-6f), 17);
    CHECK(near_f(cbrtf(27.0f), 3.0f, 1e-5f), 18);
    CHECK(ceilf(2.1f) == 3.0f, 19);
    CHECK(near_d(cos(0.0), 1.0, 1e-12), 20);
    CHECK(near_f(cosf(0.0f), 1.0f, 1e-6f), 21);
    CHECK(near_f(erff(0.0f), 0.0f, 1e-6f), 22);
    CHECK(near_d(exp(0.0), 1.0, 1e-12), 23);
    CHECK(near_d(exp2(5.0), 32.0, 1e-12), 24);
    CHECK(near_f(exp2f(4.0f), 16.0f, 1e-6f), 25);
    CHECK(near_f(expf(0.0f), 1.0f, 1e-6f), 26);
    CHECK(near_d(fmod(7.5, 2.0), 1.5, 1e-12), 27);
    CHECK(near_f(fmodf(7.5f, 2.0f), 1.5f, 1e-6f), 28);
    CHECK(near_d(log(1.0), 0.0, 1e-12), 29);
    CHECK(near_f(log10f(1000.0f), 3.0f, 1e-5f), 30);
    CHECK(near_d(log2(8.0), 3.0, 1e-12), 31);
    CHECK(near_f(log2f(16.0f), 4.0f, 1e-5f), 32);
    CHECK(near_f(logf(1.0f), 0.0f, 1e-6f), 33);
    CHECK(lroundf(3.6f) == 4, 34);
    double ip = 0.0;
    CHECK(near_d(modf(3.25, &ip), 0.25, 1e-12) && ip == 3.0, 35);
    float ipf = 0.0f;
    CHECK(near_f(modff(2.5f, &ipf), 0.5f, 1e-6f) && ipf == 2.0f, 36);
    CHECK(nextafterf(1.0f, 2.0f) > 1.0f, 37);
    CHECK(nexttowardf(1.0f, 2.0) > 1.0f, 38);
    CHECK(near_d(pow(2.0, 10.0), 1024.0, 1e-9), 39);
    CHECK(near_f(powf(3.0f, 3.0f), 27.0f, 1e-5f), 40);
    CHECK(near_f(remainderf(5.0f, 2.0f), 1.0f, 1e-6f), 41);
    CHECK(near_d(sin(0.0), 0.0, 1e-12), 42);
    CHECK(near_f(sinf(0.0f), 0.0f, 1e-6f), 43);
    CHECK(near_f(sinhf(0.0f), 0.0f, 1e-6f), 44);
    CHECK(near_d(tan(0.0), 0.0, 1e-12), 45);
    CHECK(near_f(tanf(0.0f), 0.0f, 1e-6f), 46);
    double dz = 0.0;
    float fz = 0.0f;
    float fn = -1.0f;
    CHECK(_dtest(&dz) == 0, 47);
    CHECK(_fdtest(&fz) == 0, 48);
    CHECK(_fdsign(fn) == 0x8000 && _fdsign(1.0f) == 0, 49);

    /* Heap */
    uint8_t *p = (uint8_t *)malloc(16);
    CHECK(p != NULL, 50);
    p[0] = 0x5a;
    p = (uint8_t *)realloc(p, 64);
    CHECK(p != NULL && p[0] == 0x5a, 51);
    free(p);
    uint8_t *z = (uint8_t *)calloc(8, 4);
    CHECK(z != NULL && z[0] == 0 && z[31] == 0, 52);
    free(z);

    /* String (narrow + 16-bit wchar_t) */
    char buf[64];
    CHECK(strlen("hello") == 5, 60);
    strcpy(buf, "AbC");
    CHECK(strcmp(buf, "AbC") == 0, 61);
    CHECK(_stricmp(buf, "abc") == 0, 62);
    CHECK(_strnicmp("AbCd", "abCX", 3) == 0, 63);
    CHECK(strcpy_s(buf, sizeof(buf), "hi") == 0, 64);
    CHECK(strcat_s(buf, sizeof(buf), "!") == 0 && strcmp(buf, "hi!") == 0, 65);
    CHECK(strcat(buf, "?") == buf && strcmp(buf, "hi!?") == 0, 66);
    CHECK(strncat(buf, "1234", 2) == buf && strcmp(buf, "hi!?12") == 0, 67);
    CHECK(strncmp(buf, "hi!", 3) == 0, 68);
    strncpy(buf, "xy", 5);
    CHECK(buf[0] == 'x' && buf[1] == 'y' && buf[2] == 0 && buf[4] == 0, 69);
    CHECK(strncpy_s(buf, sizeof(buf), "world", 3) == 0 && strcmp(buf, "wor") == 0, 70);
    CHECK(strcspn("abcdef", "de") == 3, 71);
    CHECK(*strpbrk("abcdef", "ec") == 'c', 72);
    char tokbuf[16];
    strcpy(tokbuf, "a,b,c");
    char *t1 = strtok(tokbuf, ",");
    char *t2 = strtok(NULL, ",");
    CHECK(t1 && t2 && strcmp(t1, "a") == 0 && strcmp(t2, "b") == 0, 73);
    char tok2[16];
    strcpy(tok2, "x:y");
    char *ctx = NULL;
    char *s1 = strtok_s(tok2, ":", &ctx);
    char *s2 = strtok_s(NULL, ":", &ctx);
    CHECK(s1 && s2 && strcmp(s1, "x") == 0 && strcmp(s2, "y") == 0, 74);

    /* ctype */
    CHECK(isalnum('A') && isalpha('z') && isdigit('9') && islower('a') && isspace(' ') && isxdigit('F'), 75);
    CHECK(tolower('G') == 'g' && toupper('g') == 'G', 76);

    /* 16-bit wchar_t */
    wchar16_t wa[16] = { 'H', 'e', 'l', 0 };
    wchar16_t wb[16] = { 'h', 'E', 'L', 0 };
    wchar16_t wc[16] = { 'l', 'o', 0 };
    CHECK(wcslen(wa) == 3, 77);
    CHECK(wcscmp(wa, wa) == 0 && wcscoll(wa, wa) == 0, 78);
    CHECK(_wcsicoll(wa, wb) == 0 && _wcsnicmp(wa, wb, 3) == 0, 79);
    CHECK(wcscat_s(wa, 16, wc) == 0 && wcslen(wa) == 5, 80);
    wchar16_t wd[8] = {0};
    wcsncpy(wd, wc, 2);
    CHECK(wd[0] == 'l' && wd[1] == 'o' && wd[2] == 0, 81);

    /* Convert (32-bit Windows long) */
    char nbuf[32];
    _itoa(-42, nbuf, 10);
    CHECK(strcmp(nbuf, "-42") == 0, 90);
    _itoa(255, nbuf, 16);
    CHECK(strcmp(nbuf, "ff") == 0, 91);
    const char *end = NULL;
    CHECK(atoi("  -123") == -123, 92);
    CHECK(atoll("999999999999") == 999999999999LL, 93);
    CHECK(near_d(atof("3.5"), 3.5, 1e-12), 94);
    CHECK(strtol("0x10", &end, 0) == 16 && *end == 0, 95);
    CHECK(strtoul("4294967295", &end, 10) == 4294967295U, 96);
    CHECK(strtoll("-99999999999", &end, 10) == -99999999999LL, 97);
    CHECK(strtoull("18446744073709551615", &end, 10) == 18446744073709551615ULL, 98);
    CHECK(_strtoi64("-77", &end, 10) == -77, 99);
    CHECK(_strtoui64("77", &end, 10) == 77, 100);
    char *fend = NULL;
    CHECK(near_d(strtod("2.25", &fend), 2.25, 1e-12), 101);
    CHECK(near_f(strtof("1.5", &fend), 1.5f, 1e-6f), 102);

    /* Utility (MSVC LCG) */
    srand(1);
    CHECK(rand() == 41, 110);
    CHECK(rand() == 18467, 111);

    /* Errno */
    CHECK(_set_errno(22) == 0, 120);
    int32_t e = 0;
    CHECK(_get_errno(&e) == 0 && e == 22, 121);
    CHECK(*_errno() == 22, 122);
    *_errno() = 0;

    return 0;
}
