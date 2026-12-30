#!/bin/sh
# The render and output sizes whose generated frames the projection and the settle step make
# (`fg_project_size` in tools/metal/fg-projection/projected.h). Needs no Mac.
set -eu
root=$(cd "$(dirname "$0")/../.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
{
    printf '%s\n' '#include <math.h>' '#include <stdio.h>' 'typedef unsigned long NSUInteger;' 'typedef int BOOL;' 'enum { NO, YES };'
    sed -n '/^static BOOL fg_project_size(/,/^}/p' "$root/tools/metal/fg-projection/projected.h"
    cat <<'C'
int main(void)
{
    // The launcher's outputs at Quality, Balanced and its lowest, as both console profiles round them, and small 16:10.
    static const unsigned yes[][4] = {
        {864, 486, 1280, 720}, {854, 480, 1280, 720}, {768, 432, 1280, 720}, {752, 416, 1280, 720}, {640, 360, 1280, 720},
        {720, 464, 1280, 800}, {720, 464, 1440, 900}, {1120, 630, 1664, 936}, {960, 544, 1664, 936},
        {1152, 720, 1728, 1080}, {1008, 624, 1728, 1080}, {1008, 630, 1728, 1080}, {864, 544, 1728, 1080},
        {1280, 720, 1920, 1080}, {1120, 624, 1920, 1080}, {1120, 630, 1920, 1080}, {960, 544, 1920, 1080},
        {1536, 960, 2304, 1440}, {1344, 840, 2304, 1440}, {1152, 720, 2304, 1440}, {1728, 972, 2560, 1440},
        {1706, 960, 2560, 1440}, {1600, 900, 2560, 1440}, {1472, 828, 2560, 1440}, {1280, 720, 2560, 1440},
        {2560, 1440, 3840, 2160}, {2240, 1260, 3840, 2160}, {1920, 1080, 3840, 2160}};
    static const unsigned no[][4] = {
        {0, 0, 1920, 1080}, {960, 544, 1, 1}, {2560, 1639, 3840, 2160}, {640, 360, 1920, 1080},
        {1280, 800, 1920, 1080}, {1920, 1080, 1280, 720}, {1720, 720, 1920, 1080}};
    int bad = 0;
    for (unsigned i = 0; i < sizeof yes / sizeof *yes; i++)
        if (!fg_project_size(yes[i][0], yes[i][1], yes[i][2], yes[i][3])) { printf("refused %ux%u for %ux%u\n", yes[i][0], yes[i][1], yes[i][2], yes[i][3]); bad = 1; }
    for (unsigned i = 0; i < sizeof no / sizeof *no; i++)
        if (fg_project_size(no[i][0], no[i][1], no[i][2], no[i][3])) { printf("taken %ux%u for %ux%u\n", no[i][0], no[i][1], no[i][2], no[i][3]); bad = 1; }
    puts(bad ? "fg-size: FAILED" : "fg-size: PASS");
    return bad;
}
C
} > "$tmp/check.c"
${CC:-cc} -std=gnu11 -Wall -Wextra -Werror "$tmp/check.c" -lm -o "$tmp/check"
"$tmp/check"
