#!/bin/sh
# The process-wide CPU tier (bridge/metal/cpu-tier.h): the kernel takes it without administrator rights and says it back.
# Only this small test process is touched, and only while it runs. Whether a game gains by it is not tested.
set -eu
cd "$(dirname "$0")/../.."
[ "$(uname -s)" = Darwin ] || { echo 'cpu-tier: SKIP (macOS only)'; exit 0; }
tmp=$(mktemp -d "${TMPDIR:-/tmp}/hayt-cpu-tier.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
clang -std=c11 -Wall -Wextra -Werror -I. -x c -o "$tmp/tier" - <<'C'
#include <stdio.h>
#include "bridge/metal/cpu-tier.h"
int main(void)
{
    kern_return_t kr = cpu_tier_best();
    if (kr != KERN_SUCCESS) { printf("cpu-tier: not set: %s\n", mach_error_string(kr)); return 1; }
    struct task_qos_policy q = { 0, 0 };
    mach_msg_type_number_t n = TASK_QOS_POLICY_COUNT;
    boolean_t standard = FALSE;
    kr = task_policy_get(mach_task_self(), TASK_OVERRIDE_QOS_POLICY, (task_policy_t)&q, &n, &standard);
    // The kernel keeps the tier's low byte.
    if (kr != KERN_SUCCESS || (q.task_latency_qos_tier & 0xff) != (LATENCY_QOS_TIER_0 & 0xff) || (q.task_throughput_qos_tier & 0xff) != (THROUGHPUT_QOS_TIER_0 & 0xff)) {
        printf("cpu-tier: read back %d, %x %x\n", kr, q.task_latency_qos_tier, q.task_throughput_qos_tier);
        return 1;
    }
    puts("cpu-tier: passed");
    return 0;
}
C
"$tmp/tier"
