// A kind of pipeline has several compilers, each for one compile at a time. A compile takes whichever is free first:
// behind one of them may stand a program that takes 15 s (measured on one Apple 10 Mac), and a compile that had
// picked that one waited for it while the others stood idle. Plain C, tested by tools/tests/compiler-slots.sh.
#ifndef HAYT_COMPILER_SLOTS_H
#define HAYT_COMPILER_SLOTS_H
#include <pthread.h>
#include <stdatomic.h>
#include <unistd.h>

// Takes one of the `n` locks, looking from `first` on, and says which. One whose saving is queued is taken only if
// no other is free: the save would wait for the compile.
static int compiler_slot_take(pthread_rwlock_t *locks, const _Atomic int *save_queued, int n, unsigned first)
{
    for (useconds_t pause = 100;;) {
        for (int pass = 0; pass < 2; pass++) {
            for (int i = 0; i < n; i++) {
                int s = (int)((first + (unsigned)i) % (unsigned)n);
                if (pass == 0 && atomic_load_explicit(&save_queued[s], memory_order_acquire)) continue;
                if (pthread_rwlock_trywrlock(&locks[s]) == 0) return s;
            }
        }
        // A compile takes 20 ms and more.
        usleep(pause);
        if (pause < 1600) pause *= 2;
    }
}

// Compilers of each kind in play: as many as may compile at once (`permits`), so that a place full of one kind is made
// as fast as a mixed one. With 4 for 8 permits 1,000 mesh pipelines took 26 to 30 s, with 8 16 to 17 s (M5 Pro).
static int compiler_slots_in_play(int low_mem, long permits, int most)
{
    if (low_mem) return 2;
    return permits < 4 ? 4 : permits > most ? most : (int)permits;
}
#endif
