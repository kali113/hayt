#!/bin/sh
# The exposure MetalFX's temporal scaler is told where the title gives none (mfx_exposure in bridge/metal/bridge-pipelines.h):
# 0.05 for a title that has it found, 1 for one that does not, HAYT_METALFX_EXPOSURE instead of both. The bridge's own text;
# no graphics chip is asked for anything.
set -eu
root=$(cd "$(dirname "$0")/../.." && pwd)
src="$root/bridge/metal/bridge-pipelines.h"
tmp=$(mktemp -d "${TMPDIR:-/tmp}/mfx-exposure.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
{
    printf '#include <stdio.h>\n#include <stdlib.h>\n'
    sed -n '/^static float mfx_exposure(/,/^}/p' "$src"
    cat <<'C'
int main(void)
{
    mfx_exposure(1); mfx_exposure(0); // asked for every picture, told once
    printf("%g %g\n", (double)mfx_exposure(1), (double)mfx_exposure(0));
}
C
} | "${CC:-cc}" -std=c11 -Wall -Werror -x c -o "$tmp/check" -

is() { # value of the switch, the two numbers, lines in the log besides them
    said=$(HAYT_METALFX_EXPOSURE="$1" "$tmp/check" 2>&1)
    [ "$(printf '%s\n' "$said" | tail -1)" = "$2" ] && [ "$(printf '%s\n' "$said" | wc -l | tr -d ' ')" = "$(($3 + 1))" ] ||
        { printf 'wrong with "%s": %s\n' "$1" "$said"; exit 1; }
}
[ "$(env -u HAYT_METALFX_EXPOSURE "$tmp/check" 2>&1)" = '0.05 1' ]
is '' '0.05 1' 0
is 1 '1 1' 1
is 0.03 '0.03 0.03' 1
is 100 '100 100' 1
for none in 0 0.001 101 -1 nan bright 0.1x; do is "$none" '0.05 1' 1; done

# Both ways through the bridge tell which kind of title it is, by its flag for an exposure that is found.
for f in bridge-submit.h mtl4-cmd-submit.h; do
    grep -q '? ensure_mfx_unit_exp((uflags & 0x20ull) != 0) : nil;' "$root/bridge/metal/$f"
done
grep -q '__fp16 value = (__fp16)mfx_exposure(found);' "$src"
echo 'MetalFX exposure checks passed'
