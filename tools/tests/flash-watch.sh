#!/bin/sh
# The flash watch (bridge/metal/flash-watch.h) on drawn pictures: what it finds, and what it must leave alone.
# No Mac, display or title files needed.
set -eu
cd "$(dirname "$0")/../.."
tmp=$(mktemp -d "${TMPDIR:-/tmp}/hayt-flash-watch.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
clang -std=c11 -O2 -Wall -Wextra -Werror -I. -x c -o "$tmp/watch" - <<'C'
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include "bridge/metal/flash-watch.h"
enum { W = 1280, H = 720 };
static uint8_t full[H][W][4];
static FwWatch w;
static uint64_t seq;
static uint32_t next;

static uint32_t noise(int x, int y) { uint32_t h = (uint32_t)x * 374761393u + (uint32_t)y * 668265263u; h = (h ^ h >> 13) * 1274126177u; return h ^ h >> 16; }
static void put(int x, int y, int r, int g, int b) { if (x >= 0 && y >= 0 && x < W && y < H) { full[y][x][0] = (uint8_t)b; full[y][x][1] = (uint8_t)g; full[y][x][2] = (uint8_t)r; full[y][x][3] = 255; } }
static void box(int x0, int y0, int bw, int bh, int r, int g, int b) { for (int y = y0; y < y0 + bh; y++) for (int x = x0; x < x0 + bw; x++) put(x, y, r, g, b); }
// A sky over a town of blocks, moved sideways by `pan` pixels, with grain that changes from picture to picture.
static void scene(int pan)
{
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
        const uint32_t c = noise((x + pan + 100000) / 40, y / 40), n = noise(x + (int)seq * 7919, y) % 7;
        if (y < 200) put(x, y, 120 + (int)n, 160 + (int)n, 220 + (int)n);
        else put(x, y, 60 + (int)(c % 150) + (int)n, 60 + (int)(c / 256 % 150) + (int)n, 60 + (int)(c / 65536 % 150) + (int)n);
    }
}
static void start(void) { memset(&w, 0, sizeof w); next = 0; seq += 100; }
static int give(FwHit *hit)
{
    const uint32_t slot = next++ % FW_SLOTS;
    uint16_t sum[3][FW_W];
    for (uint32_t i = 0; i < w.n; i++) assert(w.held[i] != slot); // a held picture is never written over
    for (uint32_t y = 0; y < FW_H; y++) for (uint32_t q = 0; q < 2; q++) { const uint32_t at = fw_row_at(y, q, H); assert(at < H); fw_row(&w.pic[slot], y, q, full[at][0], W, sum); }
    w.pic[slot].seq = seq++;
    const int found = fw_take(&w, slot, hit);
    fw_drop(&w);
    return found;
}
typedef void (*Draw)(int);
// Draws `n` pictures, the fault in the pictures from..to-1; returns the finds, the last one in *out.
static int run(int n, int from, int to, int pan, Draw fault, FwHit *out)
{
    int finds = 0;
    start();
    for (int i = 0; i < n; i++) {
        FwHit hit;
        scene(i * pan);
        if (fault && i >= from && i < to) fault(i);
        if (give(&hit)) { finds++; *out = hit; }
    }
    return finds;
}
static void black_road(int i) { (void)i; box(320, 480, 640, 240, 0, 0, 0); }
static void lost_tile(int i) { (void)i; box(640, 320, 64, 64, 255, 0, 255); }
static void dot(int i) { (void)i; box(640, 320, 16, 16, 255, 0, 255); }
static void whole(int i) { (void)i; box(0, 0, W, H, 0, 0, 0); }
static void passer(int i) { box(i * 24, 400, 120, 160, 200, 20, 20); }
static void shade(int i) { (void)i; for (int y = 500; y < 660; y++) for (int x = 400; x < 520; x++) for (int k = 0; k < 3; k++) full[y][x][k] /= 2; }

int main(void)
{
    FwHit h;
    assert(run(20, 0, 0, 0, NULL, &h) == 0 && w.judged == 20 && w.moving == 0);
    for (int len = 1; len <= 3; len++) {
        assert(run(20, 9, 9 + len, 0, black_road, &h) == 1 && (int)h.len == len && h.black);
        assert(h.x0 >= 22 && h.x0 <= 28 && h.x1 >= 72 && h.x1 <= 78 && h.y0 >= 64 && h.y0 <= 70 && h.y1 >= 97);
    }
    assert(run(20, 9, 13, 0, black_road, &h) == 0);                 // four pictures: not a flash
    assert(run(20, 9, 20, 0, black_road, &h) == 0);                 // it stays: not a flash
    assert(run(20, 9, 10, 0, lost_tile, &h) == 1 && !h.black && h.cells < 30);
    assert(run(20, 9, 10, 0, dot, &h) == 0);                        // too small to say
    assert(run(20, 9, 10, 0, whole, &h) == 1 && h.black && h.cells > 1000);
    assert(run(20, 0, 20, 0, passer, &h) == 0);                     // it moves on
    assert(run(20, 9, 10, 0, shade, &h) == 0 || h.cells < 30);      // the same thing in shadow weighs a quarter
    assert(run(20, 9, 10, 1, black_road, &h) == 1);                 // a slow camera is still judged
    assert(run(20, 9, 10, 40, black_road, &h) == 0 && w.moving > 15); // a fast one is not
    assert(run(20, 0, 0, 40, NULL, &h) == 0);
    // A picture that was left out breaks the row: nothing is said about a gap.
    start();
    for (int i = 0; i < 12; i++) { scene(0); if (i == 6) black_road(i); if (i == 7) { seq++; continue; } assert(!give(&h)); }
    // A new place (a cut) is no flash.
    start();
    for (int i = 0; i < 12; i++) { scene(i < 6 ? 0 : 5000); assert(!give(&h)); }
    puts("flash-watch: PASS");
    return 0;
}
C
"$tmp/watch"
