// Adapted from earlier GPL-3.0-or-later projects (see NOTICE), changed for Hayt.
// Streamed textures in heaps of their own, and those heaps emptied one by one (HAYT_METAL_HEAP_COMPACT;
// crates/hayt-gpu/src/mips/compact.rs moves the textures). A heap is resident whole, used or not, and goes back only
// when nothing is in it. Included by heap-pools.h behind alloc_private_texture.
//
// 37: by `op`:
// 0: the heap of streamed textures with the least in it, of those less than `below` hundredths full, where all of them
//    leave more than `unused` bytes unused: from now on nothing is placed in it. The `count` heaps at `list` are left
//    out. `heap` 0: none.
// 1: of the `count` textures at `list` (handles, held by the caller), those that lie in that heap, moved to the front;
//    `count` out.
// 2: what is still in it (`used`; 0 too when it was given back).
// 3: textures are placed in it again, if it is still there; empty heaps of streamed textures are given back.
//
// Only a heap whose `usedSize` is 0 is ever given back: a texture a command buffer may still read is not released yet
// (the caller's grave), so it keeps its heap.
struct heap_empty_args { u64 op, list, count, unused, below, heap, used, total, total_used; };
static NTSTATUS heap_empty(void *p)
{
    struct heap_empty_args *a = p;
    @autoreleasepool {
        if (a->op == 1) {
            uintptr_t at = atomic_load(&emptying);
            u64 *list = (u64 *)(uintptr_t)a->list, n = 0;
            for (u64 i = 0; at && i < a->count; i++) {
                id<MTLTexture> t = (__bridge id<MTLTexture>)(void *)(uintptr_t)list[i];
                if ((uintptr_t)(__bridge void *)t.heap == at) list[n++] = list[i];
            }
            a->count = n;
            return 0;
        }
        os_unfair_lock_lock(&tex_heap_lock);
        if (a->op == 0) {
            const u64 *out = (const u64 *)(uintptr_t)a->list;
            id<MTLHeap> least = nil;
            a->total = a->total_used = a->heap = a->used = 0;
            for (id<MTLHeap> h in mip_heaps) {
                u64 used = h.usedSize, size = h.size;
                a->total += size;
                a->total_used += used;
                int left = !used || used * 100 >= size * a->below;
                for (u64 i = 0; i < a->count; i++) left |= out[i] == (u64)(uintptr_t)(__bridge void *)h;
                if (!left && (!least || used < a->used)) { least = h; a->used = used; }
            }
            if (a->total - a->total_used <= a->unused) least = nil;
            a->heap = (u64)(uintptr_t)(__bridge void *)least;
            atomic_store(&emptying, (uintptr_t)a->heap);
        } else if (a->op == 2) {
            a->used = 0;
            for (id<MTLHeap> h in mip_heaps) if ((uintptr_t)(__bridge void *)h == atomic_load(&emptying)) a->used = h.usedSize;
        } else {
            atomic_store(&emptying, 0);
            prune_heap_pool_locked(mip_heaps, 0);
        }
        os_unfair_lock_unlock(&tex_heap_lock);
    }
    return 0;
}
