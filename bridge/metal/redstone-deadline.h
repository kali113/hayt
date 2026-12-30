// SPDX-License-Identifier: GPL-3.0-or-later
// A thread with work that has to be done by a certain time, for the two sides of AMD Redstone's way over the Neural Engine: the thread that leads a picture through (redstone-late.h) and the
// helpers that move the numbers between the models (redstone-moves.h). C and C++. Adapted from earlier GPL-3.0-or-later projects (see NOTICE).
//
// Under a title there are more threads than processors. Without a deadline the next step after a model waits until one of them makes room. It is what macOS has for sound as well. How much it helps was
// measured on one Apple 10 chip (M5 Pro) by those projects, and not here.
#pragma once
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <mach/thread_policy.h>
#include <pthread.h>

// For the thread that calls: it works for about `works` ms and has to be through `by` ms after it could begin. macOS lets it go ahead of all that did not ask for this. The work has to be short: who
// takes far more than he said is put back among the others. 1: it has it. 0: macOS refuses, and all is as before.
static inline int rs_deadline(double works, double by)
{
    mach_timebase_info_data_t base;
    if (mach_timebase_info(&base) || !base.numer) return 0;
    const double tick = 1e6 * base.denom / base.numer;
    thread_time_constraint_policy_data_t how;
    how.period = 0;                                 // it does not come at even times: whenever the title has a picture
    how.computation = (uint32_t)(works * tick);
    how.constraint = (uint32_t)(by * tick);
    how.preemptible = 1;
    return thread_policy_set(pthread_mach_thread_np(pthread_self()), THREAD_TIME_CONSTRAINT_POLICY, (thread_policy_t)&how, THREAD_TIME_CONSTRAINT_POLICY_COUNT) == KERN_SUCCESS;
}
