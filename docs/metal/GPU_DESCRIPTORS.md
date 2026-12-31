# Descriptors translated by the GPU

State: the kernel exists and is tested by itself (`bridge/metal/heap-translate.h`, `tools/tests/heap-translate.sh`). The game's path does not run it, and there is no switch for it. A counter says whether wiring it up could pay.

## How a slot becomes an entry today

1. The title writes records of ours: a tag and two words that name the view (`descriptor/inline.rs`), as bytes or through `CopyDescriptors*`.
2. Before each submission, or when a list binds a table, `MetalHeap::collect_changed_ranges` compares the records of the written pages with the key each slot was last made from.
3. `MetalHeap::sync_changed` makes the changed slots, one stripe lock at a time: a kept entry, a plain buffer read from its record, or a view looked up in the table.

## What the GPU can take over, and what it cannot

For a plain buffer the GPU can find the shape and the memory, and store the entry: 52 bytes a slot (two 16-byte halves, the view address, the stride).

The CPU still has to do this for each changed slot, and before the submission is committed:

- compare the record with the slot's key;
- let go of the texture, typed view or acceleration structure the slot showed;
- find the memory, because it has to be pinned for the submission, its page named for computed addresses, and its use noted so that the entry goes when the memory does (`forget_uses`);
- wrap memory not wrapped yet, or join a view that lies over two wraps;
- set the key, which other recording threads look at.

Once the CPU has found the memory, the entry is known. A pass would save the stores and add a pass, a barrier and the lists of spans and slots.

## Order

A pass would have to come first in the submission, with a barrier before all that reads the heap. From when it is recorded until it has run, a second write of the same slot has to go through the GPU too, as `LATE` does for single slots: a lock and a map entry for each slot.

## Is it worth it

Probably not, as far as the code shows. A loop of the stores alone, on one thread of a Linux server (2.6 GHz x86), took 0.14 ms for 30,000 slots in one run and 1.2 ms for 30,000 spread over a million; about 29,000 slots a frame were once counted in the city. The time is in steps 2 and 3's bookkeeping, which stays. Nothing here was measured on a Mac or in the game.

To decide, run the game with `HAYT_METAL_MAKE_KINDS=1`. The log then has, next to the thread time of each part of the syncs:

`metal heap sync slots a frame, by who could write them: ...`

Go on only if `kept writes` and `makings` are over about 2 ms a frame and most slots are the GPU's, in syncs of 1,024 or more. If the time is in `sync_ranges` without `sync_changed`, it is the comparing; if in locks, uses or view records, it is the bookkeeping. The kernel helps with neither.
