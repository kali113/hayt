#!/bin/sh
# A compile takes the compiler that is free first (bridge/metal/compiler-slots.h). Needs no Mac.
set -eu
root=$(cd "$(dirname "$0")/../.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cat > "$tmp/check.c" <<'C'
#include <assert.h>
#include <stdio.h>
#include "compiler-slots.h"

static pthread_rwlock_t locks[3];
static _Atomic int queued[3], taken = -1;
static void *taker(void *arg)
{
    (void)arg;
    // The one it would look at first is held for the whole test.
    atomic_store(&taken, compiler_slot_take(locks, queued, 3, 0));
    return NULL;
}

int main(void)
{
    for (int i = 0; i < 3; i++) pthread_rwlock_init(&locks[i], NULL);
    // One whose saving is queued comes last.
    atomic_store(&queued[0], 1);
    assert(compiler_slot_take(locks, queued, 3, 0) == 1);
    assert(compiler_slot_take(locks, queued, 3, 0) == 2);
    assert(compiler_slot_take(locks, queued, 3, 0) == 0);
    // All are taken; the last of them comes free and the first stays taken.
    pthread_t thread;
    pthread_create(&thread, NULL, taker, NULL);
    usleep(20000);
    assert(atomic_load(&taken) == -1);
    pthread_rwlock_unlock(&locks[2]);
    for (int i = 0; i < 2000 && atomic_load(&taken) < 0; i++) usleep(1000);
    assert(atomic_load(&taken) == 2);
    pthread_join(thread, NULL);
    assert(compiler_slots_in_play(1, 3, 12) == 2);
    assert(compiler_slots_in_play(0, 8, 12) == 8);
    assert(compiler_slots_in_play(0, 2, 12) == 4);
    assert(compiler_slots_in_play(0, 24, 12) == 12);
    puts("compiler-slots: PASS");
    return 0;
}
C
"${CC:-cc}" -std=c11 -D_DEFAULT_SOURCE -D_DARWIN_C_SOURCE -Wall -Wextra -Werror -pthread -I"$root/bridge/metal" "$tmp/check.c" -o "$tmp/check"
"$tmp/check"
