#!/bin/sh
# Compiles and archive saves overlap; a retry runs with none of them (bridge/metal/compile-gate.h). Needs no Mac.
set -eu
root=$(cd "$(dirname "$0")/../.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cat > "$tmp/check.c" <<'C'
#include <assert.h>
#include <stdatomic.h>
#include <stdio.h>
#include <unistd.h>
#include "compile-gate.h"

static struct compile_gate gate = COMPILE_GATE_INIT;
static _Atomic int compiling, alone, ready;
static void *worker(void *arg)
{
    const int retries = *(int *)arg;
    // The first compile of every worker is under way at once.
    compile_gate_enter(&gate);
    atomic_fetch_add(&ready, 1);
    while (atomic_load(&ready) < 8) usleep(100);
    compile_gate_leave(&gate);
    for (int i = 0; i < 400; i++) {
        if (retries && i % 8 == 0) {
            compile_gate_alone(&gate);
            assert(atomic_fetch_add(&alone, 1) == 0 && atomic_load(&compiling) == 0);
            usleep(20);
            assert(atomic_load(&compiling) == 0 && atomic_fetch_sub(&alone, 1) == 1);
            compile_gate_alone_end(&gate);
            continue;
        }
        compile_gate_enter(&gate);
        atomic_fetch_add(&compiling, 1);
        assert(atomic_load(&alone) == 0);
        usleep(5);
        atomic_fetch_sub(&compiling, 1);
        compile_gate_leave(&gate);
    }
    return NULL;
}
int main(void)
{
    alarm(60); // a deadlock fails the test
    pthread_t t[8];
    int kind[8] = {0, 0, 0, 0, 0, 1, 1, 1};
    for (int i = 0; i < 8; i++) assert(!pthread_create(&t[i], NULL, worker, &kind[i]));
    for (int i = 0; i < 8; i++) assert(!pthread_join(t[i], NULL));
    assert(gate.inside == 0 && gate.waiting == 0 && gate.alone == 0);
    puts("compile-gate: PASS");
    return 0;
}
C
${CC:-cc} -std=gnu11 -Wall -Wextra -Werror -I"$root/bridge/metal" "$tmp/check.c" -lpthread -o "$tmp/check"
"$tmp/check"
