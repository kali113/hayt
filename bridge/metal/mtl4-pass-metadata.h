// Single-pass Metal 4 render-pass metadata scanner and tile-table lookup cache.
// Combines pass-boundary / indirect-count discovery, in-pass barrier and
// occlusion-query detection, and tile-kinds draw/instance counting into one
// linear walk of the render pass command stream.

struct m4_pass_metadata {
    u64 after, next_indirect;
    struct tile_draw_counts table_draws;
    int barrier, queries;
};

static inline struct m4_pass_metadata m4_collect_pass_metadata(
    const u64 *w, u64 from, u64 words, u64 indirect_seen, int count_tiles)
{
    struct m4_pass_metadata facts = { .after = words, .next_indirect = indirect_seen };
    for (u64 i = from; i < words;) {
        const u64 h = w[i], k = h & 0xffffull, len = (h >> 16) & 0xffffull;
        if (!len || len > words - i) break;
        if (k == K_END_PASS) { facts.after = i + len; break; }
        if (k == K_PASS) { facts.after = i; break; }
        if (k == K_INDIRECT && len == 17) facts.next_indirect++;
        if (k == K_BARRIER) facts.barrier = 1;
        else if (k == K_QUERY_BEGIN || k == K_QUERY_END) facts.queries = 1;
        if (count_tiles) tile_count_draw(&facts.table_draws, k, len, w + i);
        i += len;
    }
    return facts;
}

// Direct-mapped 256-entry cache over the six exact tile_kinds table fields.
// Zero-initialized keys can never match because width and height are non-zero.
// Caller must hold submit_lock.
static uint32_t m4_cached_tile_side(const u64 *o, struct tile_draw_counts counts)
{
    const uint32_t wide = tile_wide_side(gpu_family, o);
    if (wide) return wide;
    const struct tile_table_key key = tile_make_table_key(o, tile_kind_from_draws(o, counts, 0));
    if (!key.width || !key.height || key.width > UINT16_MAX || key.height > UINT16_MAX) return 0;
    const u64 packed = key.width | (key.height << 16) | ((u64)key.colors << 32) | ((u64)key.depth << 36)
        | ((u64)key.draws << 37) | ((u64)key.instances << 41);
    static struct { u64 key; uint32_t side; } cache[256];
    const unsigned slot = (unsigned)((packed * 0x9E3779B97F4A7C15ull) >> 56);
    if (cache[slot].key != packed) {
        cache[slot].key = packed;
        cache[slot].side = tile_table_side(key);
    }
    return cache[slot].side;
}
