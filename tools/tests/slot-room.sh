#!/bin/sh
# When a Metal 4 command slot gives its spare memory back (bridge/metal/slot-room.h). Needs no Mac.
set -eu
root=$(cd "$(dirname "$0")/../.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cat > "$tmp/check.c" <<'C'
#include <assert.h>
#include <stdio.h>
#include "slot-room.h"

int main(void)
{
    const uint64_t s = 1000000000ull, gib = 1ull << 30;
    assert(!memory_tight_at(15 * gib, 16 * gib) && memory_tight_at(15 * gib + 1, 16 * gib));
    assert(!memory_tight_at(~0ull, 0)); // no limit known
    uint64_t last = 0;
    assert(!slot_room_due(0, 100 * s, &last) && last == 0); // room: never
    assert(slot_room_due(1, 100 * s, &last) && last == 100 * s);
    assert(!slot_room_due(1, 104 * s, &last)); // too soon
    assert(slot_room_due(1, 105 * s, &last) && !slot_room_due(0, 200 * s, &last));
    puts("slot-room: PASS");
    return 0;
}
C
${CC:-cc} -std=gnu11 -Wall -Wextra -Werror -I"$root/bridge/metal" "$tmp/check.c" -o "$tmp/check"
"$tmp/check"
# Both places that take a slot ask before they read its allocator.
submit="$root/bridge/metal/mtl4-cmd-submit.h"
for how in 'slot_room(slot, want_tlab);$' 'slot_room(slot, want_tlab); \\$'; do
    grep -A1 "$how" "$submit" | tail -1 | grep -q 'mtl4_alloc\[slot\];' ||
        { echo "slot-room: FAILED: a slot is taken without asking"; exit 1; }
done
