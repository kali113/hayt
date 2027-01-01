// Part of Hayt's ARM64 Metal bridge: the one reading of an on/off `HAYT_*` variable.
//
// A run exports every setting it resolves, so "set" says nothing: a switch is off when it is set to 0, off, false or
// nothing. Unset, it is what its reader says; an opt-in that has always asked for 1 still does. Settings with more values than these two
// parse their own, and `tools/tests/env-switches.py` lists them.
#pragma once
#include <stdlib.h>
#include <string.h>
#include <strings.h>

static inline int hayt_value_off(const char *v)
{
    return !v[0] || !strcmp(v, "0") || !strcasecmp(v, "off") || !strcasecmp(v, "false");
}

// A switch that is off unless asked for.
static inline int hayt_env_on(const char *name)
{
    const char *v = getenv(name);
    return v && !hayt_value_off(v);
}

// An opt-in that takes 1 and nothing else.
static inline int hayt_env_is_1(const char *name)
{
    const char *v = getenv(name);
    return v && !strcmp(v, "1");
}

// A switch that is on unless turned off.
static inline int hayt_env_unless_off(const char *name)
{
    const char *v = getenv(name);
    return !v || !hayt_value_off(v);
}
