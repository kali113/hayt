#!/bin/sh
# Host test for chip-scaled minimum anisotropic filtering floor in
# bridge/metal/bridge-resources.h.
set -eu

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/hayt-aniso-floor.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

{
    printf '#include <assert.h>\n#include <stdint.h>\n#include <stdio.h>\ntypedef uint64_t u64;\n'
    sed -n '/^static u64 anisotropy_floor(/,/^}/p' "$ROOT/bridge/metal/bridge-resources.h"
    cat <<'C'
int main(void) {
    /* Single-sample (0 or 1) samplers stay untouched on every chip. */
    assert(anisotropy_floor(0, 1007) == 1);
    assert(anisotropy_floor(1, 1007) == 1);
    assert(anisotropy_floor(1, 1009) == 1);
    assert(anisotropy_floor(1, 1010) == 1);

    /* Anisotropic samplers (>= 2) are raised to the chip floor. */
    assert(anisotropy_floor(2, 1007) == 4);
    assert(anisotropy_floor(2, 1008) == 4);
    assert(anisotropy_floor(8, 1007) == 8);
    assert(anisotropy_floor(2, 1009) == 8);
    assert(anisotropy_floor(4, 1009) == 8);
    assert(anisotropy_floor(16, 1009) == 16);
    assert(anisotropy_floor(2, 1010) == 16);
    assert(anisotropy_floor(8, 1010) == 16);
    assert(anisotropy_floor(32, 1007) == 16);
    printf("aniso-floor: PASS\n");
    return 0;
}
C
} > "$TMP/test.c"

clang -Wall -Wextra -Werror "$TMP/test.c" -o "$TMP/test"
"$TMP/test"
HAYT_BRIDGE_ARCH=arm64 sh "$ROOT/tools/macos/build-metal-bridge.sh" "$TMP/out" none >/dev/null
echo "aniso-floor: bridge build PASS"
