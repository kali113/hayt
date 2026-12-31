// Counts why a submission's render passes end, for the HAYT_METAL_CPU_TIMES report: what the title's list does next.
// A pass that ends stores its targets, and one that comes back to them loads them again, so work that stands between
// two passes over the same targets is what could be moved. Only reads the stream; nothing here changes what is drawn.
#pragma once
#include <stdint.h>
#include <string.h>

enum {
    PASS_END_TARGETS, // a pass over other targets
    PASS_END_SAME,    // a pass over the same targets (a barrier or a clear stands between)
    PASS_END_COMPUTE, // a dispatch, or a clear or copy that runs as one
    PASS_END_COPY,    // a copy, fill, upload, download or resolve
    PASS_END_RAYS,    // ray structure work
    PASS_END_SUBMIT,  // the end of the submission, or a drain
    PASS_END_OTHER,
    PASS_ENDS,
};

struct pass_ends {
    u64 passes, why[PASS_ENDS];
    u64 back;   // of those ended by compute, a copy or ray structures: the next pass has the same targets
    u64 splits; // barriers between fragments behind a draw, with more of the pass after them: the encoder ends there too
};

static inline int pass_same_targets(const u64 *a, const u64 *b)
{
    for (int i = 0; i < 10; i++) { // 8 colours, then depth and stencil, 4 words each
        const int at = i < 8 ? 5 * i : 40 + 4 * (i - 8);
        if (a[at] != b[at] || a[at + 1] != b[at + 1]) return 0;
    }
    return memcmp(a + 48, b + 48, 4 * sizeof(u64)) == 0;
}

static inline int pass_end_why(u64 kind)
{
    switch (kind) {
    case K_DISPATCH: case K_INDIRECT: case K_AMBIENT: case K_CLEAR_UAV: case K_CHARACTER_GRAPH: case K_SYNC_DEPTH:
        return PASS_END_COMPUTE;
    case K_COPY: case K_FILL: case K_UPLOAD: case K_DOWNLOAD: case K_COPY_TEXTURE: case K_RESOLVE:
        return PASS_END_COPY;
    case K_BUILD_BOTTOM: case K_BUILD_TOP: case K_RT_DECODE: case K_RT_POSITIONS: case K_RT_COPY: case K_RT_SIZE:
        return PASS_END_RAYS;
    case K_DRAIN:
        return PASS_END_SUBMIT;
    default:
        return PASS_END_OTHER;
    }
}

static void pass_ends_count(const u64 *w, u64 words, struct pass_ends *out)
{
    const u64 *last = NULL; // the pass that is open, or ended last
    int open = 0, asked = 0, away = 0, drew = 0, barred = 0; // asked: the last pass's reason is still to be found
    for (u64 at = 0; at < words;) {
        const u64 kind = w[at] & 0xffff, len = w[at] >> 16 & 0xffff;
        if (!len || len > words - at) break;
        const u64 *o = w + at + 1;
        at += len;
        if (kind == K_PASS && len == 53) {
            const int same = last && pass_same_targets(last, o);
            if (open || asked) out->why[same ? PASS_END_SAME : PASS_END_TARGETS]++;
            else if (away && same) out->back++;
            out->passes++;
            last = o;
            open = 1;
            asked = away = drew = barred = 0;
        } else if (kind == K_END_PASS) {
            if (open) asked = 1;
            open = 0;
        } else if (kind == K_BARRIER) {
            // Bits 3 and 7: after fragments, before fragments; without a scope word, all. Bit 10 asks for none.
            const u64 scope = len == 2 ? o[0] : 0x1ff;
            if (open && drew && !(scope & 1 << 10) && (scope & 8) && (scope & 128)) barred = 1;
        } else if (open) {
            if (barred) {
                out->splits++;
                drew = barred = 0;
            }
            if (kind == K_DRAW || kind == K_DRAW_INDEXED || kind == K_DRAW_MESH || kind == K_DRAW_GEOMETRY || kind == K_INDIRECT) drew = 1;
        } else if (asked && kind != K_DISCARD && kind != K_QUERY_RESOLVE && kind != K_RT_LANE && kind != K_RT_JOIN) {
            const int why = pass_end_why(kind);
            out->why[why]++;
            asked = 0;
            away = why == PASS_END_COMPUTE || why == PASS_END_COPY || why == PASS_END_RAYS;
        }
    }
    if (open || asked) out->why[PASS_END_SUBMIT]++;
}
