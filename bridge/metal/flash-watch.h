// The flash watch (`hayt snap --watch`): finds what is on the screen wrongly for one to three pictures, such as a black road,
// a lost tile or a thing that blinks out. Pure C, tested by tools/tests/flash-watch.sh; visual-shot.h takes and saves the
// pictures. Adapted from an earlier GPL-3.0-or-later project (see NOTICE).
//
// Each rendered picture is reduced to 320 x 180. A cell (8 x 8, one every 4) counts when the pictures between show nothing
// like it near by, while the picture before and the one after show the same there. A cell that is only lit in another way
// counts a quarter; black is no light.
// It knows colours only, no motion or depth. So it judges only while the camera is still or slow (`fw_calm`): in a drive the
// road's own marks would fill it with false finds. It does not see faults of four pictures or more, faults in made pictures,
// or anything under about 1/25 of the picture's width. Muzzle flashes, lightning and the like are found too: a person judges.
#ifndef HAYT_FLASH_WATCH_H
#define HAYT_FLASH_WATCH_H
#include <stdint.h>
#include <string.h>

enum {
    FW_W = 320, FW_H = 180, FW_CELL = 8, FW_STEP = 4,
    FW_CX = (FW_W - FW_CELL) / FW_STEP + 1, FW_CY = (FW_H - FW_CELL) / FW_STEP + 1,
    FW_NEAR = 4, FW_FAR = 16,       // how far a cell is looked for, in small pixels
    FW_NEW = 192 * 16,              // sums over a cell's 192 values: at least so different in between,
    FW_SAME = 192 * 9,              // and at most so different before and after
    FW_WHOLE = 4, FW_CELLS = 6,     // the weight of a cell; so many whole cells make a find
    FW_DARK = 18, FW_BRIGHT = 45,   // brightness, 0 to 255, for calling a find black
    FW_LONGEST = 3, FW_HELD = FW_LONGEST + 2, FW_SLOTS = 8, FW_QUIET = 3,
};

typedef struct { uint64_t seq; uint8_t c[3][FW_H][FW_W]; } FwPic;
// `len` pictures were wrong; `cells` whole cells of them, from x0, y0 to x1, y1 in percent of the picture.
typedef struct { uint32_t len, cells, black, x0, y0, x1, y1; } FwHit;

// One of the two sample rows of small row `y` (which: 0 or 1): a row of BGRA8 pixels, `w` wide. `sum` is kept between the two.
static inline uint32_t fw_row_at(uint32_t y, uint32_t which, uint32_t h) { return (uint32_t)((uint64_t)(4 * y + 1 + 2 * which) * h / (4 * FW_H)); }
static inline void fw_row(FwPic *p, uint32_t y, uint32_t which, const uint8_t *bgra, uint32_t w, uint16_t sum[3][FW_W])
{
    for (uint32_t x = 0; x < FW_W; x++) {
        const uint8_t *a = bgra + 4 * (size_t)((uint64_t)(4 * x + 1) * w / (4 * FW_W)), *b = bgra + 4 * (size_t)((uint64_t)(4 * x + 3) * w / (4 * FW_W));
        for (int k = 0; k < 3; k++) {
            sum[k][x] = (uint16_t)((which ? sum[k][x] : 0) + a[k] + b[k]);
            if (which) p->c[k][y][x] = (uint8_t)((sum[k][x] + 2) / 4);
        }
    }
}

static inline uint32_t fw_sad(const FwPic *a, int ax, int ay, const FwPic *b, int bx, int by, uint32_t stop)
{
    uint32_t s = 0;
    for (int k = 0; k < 3; k++) {
        for (int y = 0; y < FW_CELL; y++) {
            const uint8_t *p = &a->c[k][ay + y][ax], *q = &b->c[k][by + y][bx];
            for (int x = 0; x < FW_CELL; x++) s += (uint32_t)(p[x] > q[x] ? p[x] - q[x] : q[x] - p[x]);
        }
        if (s >= stop) return s;
    }
    return s;
}

// The least difference of a's cell to anything within r of its place in b; stops looking once it is under `enough`.
static inline uint32_t fw_find(const FwPic *a, int x, int y, const FwPic *b, int r, uint32_t enough)
{
    uint32_t best = fw_sad(a, x, y, b, x, y, UINT32_MAX);
    for (int d = 1; d <= r && best >= enough; d++)
        for (int i = -d; i <= d && best >= enough; i++) {
            const int at[4][2] = { { x + i, y - d }, { x + i, y + d }, { x - d, y + i }, { x + d, y + i } };
            for (int k = 0; k < 4; k++) {
                const int u = at[k][0], v = at[k][1];
                if (u < 0 || v < 0 || u > FW_W - FW_CELL || v > FW_H - FW_CELL) continue;
                const uint32_t s = fw_sad(a, x, y, b, u, v, best);
                if (s < best) best = s;
            }
        }
    return best;
}

// Is q's cell only b's in another light (0.2 to 4 times as bright, the same colour)? Pixel by pixel, for a shadow's edge.
static inline int fw_shade(const FwPic *b, const FwPic *q, int x0, int y0)
{
    uint32_t e = 0;
    for (int y = y0; y < y0 + FW_CELL; y++) for (int x = x0; x < x0 + FW_CELL; x++) {
        int u[3], v[3], bb = 1, bq = 0;
        for (int k = 0; k < 3; k++) { u[k] = b->c[k][y][x]; v[k] = q->c[k][y][x]; bb += u[k] * u[k]; bq += u[k] * v[k]; }
        int f = (int)(((int64_t)bq << 10) / bb);
        f = f < 205 ? 205 : f > 4096 ? 4096 : f;
        for (int k = 0; k < 3; k++) { const int d = (u[k] * f >> 10) - v[k]; e += (uint32_t)(d < 0 ? -d : d); }
    }
    return 2 * e < FW_NEW;
}

static inline int fw_light(const FwPic *p, int x0, int y0)
{
    int s = 0;
    for (int y = y0; y < y0 + FW_CELL; y++) for (int x = x0; x < x0 + FW_CELL; x++) s += p->c[0][y][x] * 29 + p->c[1][y][x] * 150 + p->c[2][y][x] * 77; // B, G, R
    return s / (256 * FW_CELL * FW_CELL);
}

// Does the camera stand still or nearly so? Of the places that have a pattern (a plain sky matches anywhere), 7 of 10 are still
// where they were. With too few patterns: no answer, so no.
static inline int fw_calm(const FwPic *a, const FwPic *b)
{
    uint32_t all = 0, same = 0;
    for (int j = 1; j < FW_CY - 1; j += 2) for (int i = 1; i < FW_CX - 1; i += 2) {
        const int x = i * FW_STEP, y = j * FW_STEP;
        if (fw_sad(a, x, y, a, x - FW_STEP, y, FW_SAME) < FW_SAME && fw_sad(a, x, y, a, x, y - FW_STEP, FW_SAME) < FW_SAME) continue;
        all++;
        same += fw_find(a, x, y, b, 1, FW_SAME) < FW_SAME;
    }
    return all >= 20 && 10 * same >= 7 * all;
}

// g[0..n): the last pictures, oldest first; the newest is the first right one again. Returns whether there is a find.
static inline int fw_judge(const FwPic *const *g, uint32_t n, FwHit *hit)
{
    memset(hit, 0, sizeof *hit);
    for (uint32_t len = 1; len <= FW_LONGEST && len + 2 <= n; len++) {
        const FwPic *const b = g[n - 1], *const a = g[n - 2 - len];
        if (b->seq - a->seq != len + 1) break; // a picture is missing in between
        if (!fw_calm(a, b)) continue;
        uint32_t weight = 0, marked = 0, black = 0;
        int x0 = FW_W, y0 = FW_H, x1 = 0, y1 = 0;
        for (int y = 0; y <= FW_H - FW_CELL; y += FW_STEP) for (int x = 0; x <= FW_W - FW_CELL; x += FW_STEP) {
            int ok = 1, dark = 1;
            for (uint32_t q = 1; q <= len && ok; q++) ok = fw_find(g[n - 1 - q], x, y, b, FW_NEAR, FW_NEW) >= FW_NEW; // most cells end here
            if (!ok || fw_find(b, x, y, a, FW_NEAR, FW_SAME) >= FW_SAME) continue;
            for (uint32_t q = 1; q <= len && ok; q++) {
                const FwPic *const p = g[n - 1 - q];
                // Both ways: what passes by is found again a little further on, and what it covers is not lost.
                ok = fw_find(p, x, y, b, FW_FAR, FW_NEW) >= FW_NEW && fw_find(p, x, y, a, FW_FAR, FW_NEW) >= FW_NEW
                    && fw_find(b, x, y, p, FW_NEAR, FW_NEW) >= FW_NEW;
                dark &= fw_light(p, x, y) < FW_DARK;
            }
            if (!ok) continue;
            weight += fw_shade(b, g[n - 2], x, y) ? 1 : FW_WHOLE;
            marked++;
            black += dark && fw_light(b, x, y) > FW_BRIGHT;
            if (x < x0) x0 = x;
            if (y < y0) y0 = y;
            if (x + FW_CELL > x1) x1 = x + FW_CELL;
            if (y + FW_CELL > y1) y1 = y + FW_CELL;
        }
        const uint32_t cells = weight / FW_WHOLE;
        if (cells >= FW_CELLS && cells > hit->cells)
            *hit = (FwHit){ len, cells, 2 * black >= marked, (uint32_t)x0 * 100 / FW_W, (uint32_t)y0 * 100 / FW_H, (uint32_t)x1 * 100 / FW_W, (uint32_t)y1 * 100 / FW_H };
    }
    return hit->len != 0;
}

// The pictures looked at last, by slot. `moving`: pictures not judged because the camera moved.
typedef struct { FwPic pic[FW_SLOTS]; uint8_t held[FW_HELD]; uint32_t n, quiet, judged, moving; } FwWatch;

// Takes the picture in `slot`, its `c` and `seq` filled in. Returns whether there is a find: its hit->len + 2 pictures are then
// the last ones of `held`. Call fw_drop after the pictures are saved.
static inline int fw_take(FwWatch *w, uint32_t slot, FwHit *hit)
{
    memset(hit, 0, sizeof *hit);
    w->held[w->n++] = (uint8_t)slot;
    const FwPic *g[FW_HELD];
    for (uint32_t i = 0; i < w->n; i++) g[i] = &w->pic[w->held[i]];
    w->judged++;
    if (w->n >= 3 && !fw_calm(g[w->n - 3], g[w->n - 1])) w->moving++;
    if (w->quiet) { w->quiet--; return 0; } // the same fault can end several runs
    if (!fw_judge(g, w->n, hit)) return 0;
    w->quiet = FW_QUIET;
    return 1;
}

// Makes room for the next picture. Returns the slot that is free again, or -1.
static inline int fw_drop(FwWatch *w)
{
    if (w->n < FW_HELD) return -1;
    const int slot = w->held[0];
    memmove(w->held, w->held + 1, --w->n);
    return slot;
}
#endif
