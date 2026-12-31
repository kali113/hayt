#!/bin/sh
# Unit tests for the draw run and empty record counts in bridge/metal/draw-runs.h and the pass end counts in
# bridge/metal/pass-ends.h (no Metal needed).
set -eu
root=$(cd "$(dirname "$0")/../.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
{
    printf 'typedef unsigned long long u64;\n'
    sed -nE 's/^    (K_[A-Z_]+) = ([0-9]+),.*/enum { \1 = \2 };/p' "$root/bridge/metal/bridge-pipelines.h"
    cat <<'C'
#include <assert.h>
#include <stdio.h>
#include "draw-runs.h"
#include "pass-ends.h"

static u64 w[4096], n;
static void put(u64 kind, u64 count, const u64 *o)
{
    w[n++] = kind | (count + 1) << 16;
    for (u64 i = 0; i < count; i++) w[n++] = o ? o[i] : 0;
}
static void pass(int color)
{
    u64 o[52] = { 0 };
    o[0] = (u64)color; o[40] = 1;
    n = 0;
    put(K_PASS, 52, o);
}
static void args(u64 stage, const u64 *bytes, u64 heap) { put(K_ARGS, 5, (u64[]){ stage, (u64)(uintptr_t)bytes, 8, heap, 1 }); }
static void mesh(void) { put(K_DRAW_MESH, 6, (u64[]){ 2, 1, 1, 32, 1, 1 }); }
static void indirect(u64 kind, u64 records) { put(K_INDIRECT, 16, (u64[16]){ kind, 1, 0, 12, records }); }
static void indexed(u64 count, u64 at) { put(K_DRAW_INDEXED, 8, (u64[]){ 3, count, 0, 9, at, 1, 0, 0 }); }
static struct draw_runs count(void) { struct draw_runs r = { 0 }; draw_runs_count(w, n, &r); return r; }

static void pass_over(u64 color, u64 depth)
{
    u64 o[52] = { 0 };
    o[0] = color; o[40] = depth;
    put(K_PASS, 52, o);
}
static void end_pass(void) { put(K_END_PASS, 0, 0); }
static void barrier(u64 scope) { put(K_BARRIER, 1, &scope); }

static void pass_end_checks(void)
{
    const u64 fragments = 8 | 128;
    struct pass_ends e = { 0 };
    n = 0;
    pass_over(1, 2); mesh(); end_pass(); barrier(fragments); // the same targets again
    pass_over(1, 2); mesh(); end_pass(); put(K_DISCARD, 3, 0); put(K_DISPATCH, 11, 0); put(K_COPY, 5, 0); // compute, and back
    pass_over(1, 2); mesh(); end_pass(); put(K_COPY, 5, 0); // a copy, then other targets
    pass_over(1, 3); mesh(); end_pass(); // other targets
    pass_over(4, 3); mesh(); end_pass(); put(K_BUILD_TOP, 8, 0); // ray structures, and back
    pass_over(4, 3); mesh(); end_pass(); put(K_DRAIN, 1, 0);
    pass_over(4, 3); mesh(); end_pass(); put(K_SPATIAL_UPSCALE, 6, 0);
    pass_over(4, 3); mesh(); // cut off by the submission's end
    pass_ends_count(w, n, &e);
    assert(e.passes == 8 && e.why[PASS_END_SAME] == 1 && e.why[PASS_END_COMPUTE] == 1 && e.why[PASS_END_COPY] == 1);
    assert(e.why[PASS_END_TARGETS] == 1 && e.why[PASS_END_RAYS] == 1 && e.why[PASS_END_SUBMIT] == 2 && e.why[PASS_END_OTHER] == 1);
    assert(e.back == 2 && !e.splits);

    // Barriers inside a pass: before any draw, between draws (two are one), of other stages, tracking only, before the end.
    memset(&e, 0, sizeof(e));
    n = 0;
    pass_over(1, 2);
    barrier(fragments); mesh(); barrier(fragments); barrier(fragments); mesh(); barrier(1 | 16); mesh();
    barrier(fragments | 1 << 10); mesh(); put(K_BARRIER, 0, 0); mesh(); barrier(fragments); end_pass();
    pass_ends_count(w, n, &e);
    assert(e.passes == 1 && e.splits == 2 && e.why[PASS_END_SUBMIT] == 1);
}

static void empty_checks(void)
{
    static uint32_t records[64];
    struct indirect_drawn d[8];
    // Draws of kind 1 (2 records), 3 (1), 5 (2) and one that was not clamped, with a dispatch among them.
    n = 0;
    pass_over(1, 2);
    indirect(1, 2); indirect(3, 1); end_pass(); indirect(2, 1); pass_over(1, 2); indirect(5, 2); indirect(0, 1);
    const u64 at[5] = { 16, 64, 80, 96, 0 };
    assert(indirect_drawn_list(w, n, at, 5, d, 8) == 3 && d[2].at == 96 && d[2].kind == 5 && d[2].records == 2);
    assert(indirect_drawn_list(w, n, at, 5, d, 2) == 2 && indirect_drawn_list(w, n, at, 5, d, 8) == 3);
    records[4] = 3; records[5] = 1; // drawn; the second has no instances
    records[9] = 3;
    records[16] = 1; records[17] = 1; records[18] = 1; // drawn
    records[24 + 5] = records[24 + 6] = records[24 + 7] = 1; // drawn; the second is all zero
    u64 all = 0, empty = 0;
    indirect_drawn_count((const uint8_t *)records, sizeof(records), d, 3, &all, &empty);
    assert(all == 5 && empty == 2);
    // Never past the buffer.
    all = empty = 0;
    indirect_drawn_count((const uint8_t *)records, 100, d, 3, &all, &empty);
    assert(all == 3 && empty == 1);
}

int main(void)
{
    pass_end_checks();
    empty_checks();
    const u64 a = 1, b = 2, a2 = 1;
    struct draw_runs r;
    // Depth only: three dispatches, their mesh arguments apart, one of them indirect.
    pass(0);
    args(2, &a, 5); mesh(); args(2, &b, 5); mesh(); args(2, &a, 5); indirect(3, 4);
    r = count();
    assert(r.draws == 3 && r.mesh == 3 && r.indirect == 1 && r.records == 6 && r.mesh_depth == 2);
    assert(!r.mesh_color && !r.mesh_pixel && !r.joinable);
    // The same with a colour target, then with the pixel stage's arguments apart too.
    pass(1);
    args(2, &a, 5); args(1, &a, 5); mesh(); args(2, &b, 5); args(1, &a2, 5); mesh(); args(2, &a, 5); args(1, &b, 5); mesh();
    r = count();
    assert(r.mesh_color == 1 && r.mesh_pixel == 1 && !r.mesh_depth);
    // A pipeline, a barrier, another heap and a new pass each end a run.
    pass(0);
    args(2, &a, 5); mesh();
    put(K_RENDER_PIPELINE, 2, 0); args(2, &b, 5); mesh();
    put(K_BARRIER, 0, 0); args(2, &a, 5); mesh();
    args(2, &a, 6); mesh();
    u64 o[52] = { 0 };
    put(K_END_PASS, 0, 0); put(K_PASS, 52, o); args(2, &a, 6); mesh();
    r = count();
    assert(r.draws == 5 && !r.mesh_depth && !r.mesh_color && !r.mesh_pixel);
    // Index ranges that follow on, with the same arguments; then a gap, and arguments that differ.
    pass(1);
    args(0, &a, 5); indexed(6, 0); args(0, &a2, 5); indexed(3, 12); args(0, &a, 5); indexed(3, 20); args(0, &b, 5); indexed(3, 26);
    r = count();
    assert(r.draws == 4 && r.joinable == 1);
    // Not whole triangles; a mesh dispatch between; an indirect dispatch is no draw.
    pass(1);
    args(0, &a, 5); indexed(4, 0); indexed(3, 8); mesh(); indexed(3, 14);
    put(K_END_PASS, 0, 0); indirect(2, 1);
    r = count();
    assert(r.draws == 4 && !r.joinable && !r.indirect);
    // A cut stream stops the count.
    pass(1); mesh(); w[n++] = K_DRAW | 6 << 16;
    r = count();
    assert(r.draws == 1);
    puts("draw-runs: PASS");
    return 0;
}
C
} > "$tmp/check.c"
clang -Wall -Wextra -Werror -I"$root/bridge/metal" "$tmp/check.c" -o "$tmp/check"
"$tmp/check"
