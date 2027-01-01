/* The CRT's onexit tables: a table runs its own functions, last registered first, once. */
#include <stdint.h>

typedef struct { void *first, *last, *end; } Table;
typedef int (*Func)(void);
__declspec(dllimport) int _initialize_onexit_table(Table *);
__declspec(dllimport) int _register_onexit_function(Table *, Func);
__declspec(dllimport) int _execute_onexit_table(Table *);

static volatile int g_log[8], g_n;
static int one(void) { g_log[g_n++] = 1; return 0; }
static int two(void) { g_log[g_n++] = 2; return 0; }
static int other(void) { g_log[g_n++] = 3; return 0; }

uint64_t _start(void) {
    Table a, b;
    if (_initialize_onexit_table(&a) || _initialize_onexit_table(&b)) return 10;
    if (_register_onexit_function(&a, one) || _register_onexit_function(&b, other)) return 11;
    if (_register_onexit_function(&a, two)) return 12;
    if (_execute_onexit_table(&a)) return 13;
    if (g_n != 2 || g_log[0] != 2 || g_log[1] != 1) return 14;
    if (_execute_onexit_table(&a) || g_n != 2) return 15;
    if (_execute_onexit_table(&b) || g_n != 3 || g_log[2] != 3) return 16;
    return 0;
}
