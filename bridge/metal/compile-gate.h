// Compiles and archive saves run beside each other; the retry of a compile that lost the compiler service runs with
// none of them. Plain C, tested by tools/tests/compile-gate.sh.
#ifndef HAYT_COMPILE_GATE_H
#define HAYT_COMPILE_GATE_H
#include <pthread.h>

struct compile_gate {
    pthread_mutex_t lock;
    pthread_cond_t changed;
    int inside;  // compiles and saves under way
    int waiting; // retries that wait; nobody new enters meanwhile
    int alone;   // a retry has it
};
#define COMPILE_GATE_INIT { PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER, 0, 0, 0 }

// Not to be entered twice on one thread: a retry that waits in between would hold up both.
static void compile_gate_enter(struct compile_gate *g)
{
    pthread_mutex_lock(&g->lock);
    while (g->alone || g->waiting) pthread_cond_wait(&g->changed, &g->lock);
    g->inside++;
    pthread_mutex_unlock(&g->lock);
}

static void compile_gate_leave(struct compile_gate *g)
{
    pthread_mutex_lock(&g->lock);
    if (--g->inside == 0) pthread_cond_broadcast(&g->changed);
    pthread_mutex_unlock(&g->lock);
}

static void compile_gate_alone(struct compile_gate *g)
{
    pthread_mutex_lock(&g->lock);
    g->waiting++;
    while (g->alone || g->inside) pthread_cond_wait(&g->changed, &g->lock);
    g->waiting--;
    g->alone = 1;
    pthread_mutex_unlock(&g->lock);
}

static void compile_gate_alone_end(struct compile_gate *g)
{
    pthread_mutex_lock(&g->lock);
    g->alone = 0;
    pthread_cond_broadcast(&g->changed);
    pthread_mutex_unlock(&g->lock);
}
#endif
