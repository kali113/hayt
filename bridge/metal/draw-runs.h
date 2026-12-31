// Counts how many of a submission's draws could share one draw call, for the HAYT_METAL_CPU_TIMES report.
// Only reads the stream; nothing here changes what is drawn.
//
// A draw follows on from the one before it if nothing but arguments was recorded between them in the pass:
// the same pipeline, raster state, viewports, vertex buffers and heaps, and no barrier or query.
// - joinable: indexed triangle lists, the arguments byte for byte the same, whose index ranges follow on.
//   One longer draw replaces both, but for a list that holds the restart index (which only the GPU could see).
// - mesh dispatches: two in a row with the same arguments draw the same picture twice, so what a run needs is
//   one dispatch whose groups look their own draw's arguments up. That takes other shaders, and Metal does not
//   say in which order the groups of one dispatch reach the pixels. So these are only counted, apart by what
//   stands in the way: depth-only passes (order cannot show there), passes with colour targets (order can),
//   and runs whose pixel arguments differ too (they would have to be passed on to the pixel shader).
#pragma once
#include <stdint.h>
#include <string.h>

struct draw_runs {
    u64 draws, mesh, indirect, records; // draw commands, mesh dispatches and indirect ones among them; the calls they make
    u64 joinable, mesh_depth, mesh_color, mesh_pixel; // draws that a run could save
};

static void draw_runs_count(const u64 *w, u64 words, struct draw_runs *out)
{
    const u64 *last = NULL, *args[4] = { NULL, NULL, NULL, NULL };
    int color = 0, cut = 1, moved = 0, pixel = 0; // the pass has colour targets; the run ended; arguments changed; the pixel stage's did
    for (u64 at = 0; at < words;) {
        const u64 kind = w[at] & 0xffff, len = w[at] >> 16 & 0xffff;
        if (!len || len > words - at) return;
        const u64 *o = w + at + 1;
        at += len;
        if (kind == K_ARGS && len == 6 && o[0] < 4) {
            const u64 *was = args[o[0]];
            args[o[0]] = o;
            if (!was || was[3] != o[3] || was[4] != o[4]) cut = 1;
            else if (was[2] != o[2] || (o[2] && memcmp((const void *)(uintptr_t)was[1], (const void *)(uintptr_t)o[1], (size_t)o[2]))) {
                moved = 1;
                if (o[0] == 1) pixel = 1;
            }
            continue;
        }
        const int indirect = kind == K_INDIRECT && len == 17 && o[0] != 2;
        const int mesh = kind == K_DRAW_MESH || (indirect && o[0] == 3);
        if (!indirect && !mesh && kind != K_DRAW && kind != K_DRAW_INDEXED && kind != K_DRAW_GEOMETRY) {
            if (kind == K_PASS && len == 53) {
                color = 0;
                for (int i = 0; i < 8; i++) color |= o[5 * i] != 0;
                memset(args, 0, sizeof(args));
            }
            cut = 1;
            continue;
        }
        const u64 last_kind = last ? last[-1] & 0xffff : 0;
        const int last_mesh = last_kind == K_DRAW_MESH || (last_kind == K_INDIRECT && last[0] == 3);
        out->draws++;
        out->mesh += (u64)mesh;
        out->indirect += (u64)indirect;
        out->records += indirect ? o[4] : 1;
        if (!cut && last && mesh && last_mesh) {
            if (pixel) out->mesh_pixel++;
            else if (color) out->mesh_color++;
            else out->mesh_depth++;
        } else if (!cut && !moved && last && kind == K_DRAW_INDEXED && last_kind == K_DRAW_INDEXED && len == 9
                   && o[0] == 3 && last[0] == 3 && last[1] % 3 == 0 && o[1] % 3 == 0 // whole triangles
                   && o[2] == last[2] && o[3] == last[3] && o[4] == last[4] + last[1] * (o[2] ? 4 : 2)
                   && o[5] == 1 && last[5] == 1 && o[6] == last[6] && o[7] == last[7]) {
            out->joinable++;
        }
        last = o;
        cut = moved = pixel = 0;
    }
}

// The indirect draws of a submission as the clamp program left them for the GPU, to count the records that draw
// nothing once it has run: where a draw's first record is in the clamp buffer, how many it has, and its kind (K_INDIRECT).
struct indirect_drawn { u64 at, records, kind; };

static inline int indirect_draws_nothing(const uint32_t *r, u64 kind)
{
    if (kind >= 4) return !r[5] || !r[6] || !r[7]; // a geometry draw's groups, behind its arguments
    if (kind == 3) return !r[0] || !r[1] || !r[2];
    return !r[0] || !r[1];
}

// `clamped_at`: for each indirect command of the stream, in order, where its records are (0: nowhere). Gives how many
// of `out`'s `most` were filled.
static u64 indirect_drawn_list(const u64 *w, u64 words, const u64 *clamped_at, u64 indirect, struct indirect_drawn *out, u64 most)
{
    u64 n = 0;
    for (u64 at = 0, k = 0; at < words && k < indirect && n < most;) {
        const u64 len = w[at] >> 16 & 0xffff;
        if (!len || len > words - at) break;
        if ((w[at] & 0xffff) == K_INDIRECT && len == 17) {
            const u64 *o = w + at + 1, off = clamped_at[k++];
            if (o[0] != 2 && off && off != ~0ull) out[n++] = (struct indirect_drawn){ off, o[4], o[0] };
        }
        at += len;
    }
    return n;
}

static void indirect_drawn_count(const uint8_t *records, u64 bytes, const struct indirect_drawn *d, u64 n, u64 *all, u64 *empty)
{
    for (u64 i = 0; i < n; i++) {
        const u64 size = d[i].kind >= 4 ? 32 : 20;
        for (u64 r = 0; r < d[i].records && d[i].at + (r + 1) * size <= bytes; r++) {
            ++*all;
            *empty += (u64)indirect_draws_nothing((const uint32_t *)(records + d[i].at + r * size), d[i].kind);
        }
    }
}
