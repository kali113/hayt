#!/bin/sh
# Unit tests for the draw run counts in bridge/metal/draw-runs.h (no Metal needed).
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

int main(void)
{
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
