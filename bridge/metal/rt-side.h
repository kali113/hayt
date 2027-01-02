// Metal 4 fresh BLAS side-by-side build limiter (HAYT_M4_RT_SIDE).
//
// Large bursts of concurrent fresh (non-refit) acceleration-structure builds in
// a single Metal 4 encoder can wedge Apple's BVH builder. Capping fresh builds
// per intra-encoder AccelerationStructure barrier keeps burst submissions
// bounded while leaving steady-state driving (typically 2-3 new builds/submit)
// and refits unaffected.
//
// Values:
//   unset / empty: default (8 concurrent fresh builds, 4 on a Mac with 16 GB or less)
//   0 or negative: disabled (no side-by-side cap beyond the 256-slot table)
//   1..=256:       maximum concurrent fresh builds before inserting a barrier
//
// Adapted from earlier GPL-3.0-or-later projects (see NOTICE).
#ifndef HAYT_RT_SIDE_H
#define HAYT_RT_SIDE_H

#include <stdio.h>
#include <stdlib.h>

enum { RT_SIDE_DEFAULT = 8, RT_SIDE_MAX = 256 };

static inline int rt_side_limit_parse(const char *e)
{
    if (!e || !*e) return RT_SIDE_DEFAULT;
    char *end = NULL;
    long v = strtol(e, &end, 10);
    if (end == e || *end != '\0') return RT_SIDE_DEFAULT;
    if (v <= 0) return 0;
    if (v > RT_SIDE_MAX) return RT_SIDE_MAX;
    return (int)v;
}

static inline int rt_side_should_barrier(int is_refit, int acc_fresh, int limit)
{
    return !is_refit && limit > 0 && acc_fresh >= limit;
}

#ifdef __OBJC__
static int mtl4_rt_side_limit(void)
{
    static int limit = RT_SIDE_DEFAULT;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        const char *e = getenv("HAYT_M4_RT_SIDE");
        // Unset: the limit of the other build routes (`rt_side`, bridge-pipelines.h: 8, or 4 on 16 GB or less).
        limit = e && *e ? rt_side_limit_parse(e) : rt_side();
        if (e && *e) {
            fprintf(stderr, "hayt_metal: ray tracing fresh BLAS side limit=%d (HAYT_M4_RT_SIDE=%s)\n",
                    limit, e);
        }
    });
    return limit;
}
#endif

#endif // HAYT_RT_SIDE_H
