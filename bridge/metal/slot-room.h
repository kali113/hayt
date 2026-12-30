// What the command slots of the Metal 4 queue keep beyond need. An allocator keeps through every reset the memory of the
// largest submission it ever held, and so does a slot's argument buffer. With the device nearly full (`memory_tight`) a
// slot gives both back when it is taken again, at most every five seconds: its last submission is done then. While there
// is room nothing changes. For every Apple family; its author saw what the allocators keep on an M2 Pro (Apple family 8).
// Adapted from an earlier GPL-3.0-or-later project (see NOTICE).
// The first part is plain C, tested by tools/tests/slot-room.sh.
#pragma once
#include <stdint.h>

// Past fifteen sixteenths of what macOS lets the device use: work that needs more is ended with "out of memory".
static inline int memory_tight_at(uint64_t allocated, uint64_t most)
{
    return most && allocated > most / 16 * 15;
}

static inline int slot_room_due(int tight, uint64_t now, uint64_t *last)
{
    if (!tight || (*last && now - *last < 5000000000ull)) return 0;
    *last = now;
    return 1;
}

#ifdef __OBJC__
// Under submit_lock, with the slot's semaphore taken and before its allocator is used.
static void slot_room(int slot, size_t want_tlab) API_AVAILABLE(macos(26.0))
{
    static u64 last[MTL4_CMD_RING], most, given, said;
    if (!most) most = device.recommendedMaxWorkingSetSize;
    if (!slot_room_due(memory_tight_at(device.currentAllocatedSize, most), now_ns(), &last[slot])) return;
    u64 held = [(id<MTL4CommandAllocator>)mtl4_alloc[slot] allocatedSize];
    id<MTL4CommandAllocator> fresh = held > (1ull << 20) ? [device newCommandAllocator] : nil;
    if (fresh) {
        mtl4_alloc[slot] = fresh;
        given += held;
    }
    if (mtl4_tlab_buf[slot] && mtl4_tlab_cap[slot] > 2 * want_tlab) {
        given += mtl4_tlab_cap[slot];
        unresident(mtl4_tlab_buf[slot]);
        mtl4_tlab_buf[slot] = nil; // the slot makes one of the size it wants
        mtl4_tlab_ptr[slot] = NULL;
        mtl4_tlab_gpu[slot] = 0;
        mtl4_tlab_cap[slot] = 0;
    }
    if (given - said >= 64ull << 20) {
        said = given;
        fprintf(stderr, "hayt_metal: the device is nearly full; command slots gave back %llu MiB since the start\n", given >> 20);
    }
}
#endif
