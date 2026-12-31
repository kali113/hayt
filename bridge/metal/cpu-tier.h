#pragma once
// The whole process at the kernel's best latency and throughput tier. Needs no administrator rights for one's own process.
// The kernel takes the worse of a thread's tier and the process's one, so this lifts no thread above what it asked for: it
// keeps a worse tier of the process (one it was started with, or App Nap's) from holding its threads back. Where the process
// has none, nothing changes. Tiers steer timer slack and the clocks the system picks, not priorities.
#include <mach/mach.h>
#include <mach/mach_error.h>
#include <mach/task_policy.h>

static kern_return_t cpu_tier_best(void)
{
    struct task_qos_policy q = { LATENCY_QOS_TIER_0, THROUGHPUT_QOS_TIER_0 };
    return task_policy_set(mach_task_self(), TASK_OVERRIDE_QOS_POLICY, (task_policy_t)&q, TASK_QOS_POLICY_COUNT);
}
