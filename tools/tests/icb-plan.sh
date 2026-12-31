#!/bin/sh
# The parts of bridge/metal/icb-draws.h that need no Metal: which indirect draws fit, the density check, and the program
# that writes the commands, built as C++ with 64 threads for its lanes and held against a plain loop over the records.
set -eu
root=$(cd "$(dirname "$0")/../.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
{
    printf 'typedef unsigned long long u64;\n'
    sed -nE 's/^    (K_[A-Z_]+) = ([0-9]+),.*/enum { \1 = \2 };/p' "$root/bridge/metal/bridge-pipelines.h"
    cat <<'C'
#include <assert.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "icb-draws.h"

int main(int argc, char **argv)
{
    (void)argv;
    if (argc > 1) return fputs(ICB_SOURCE, stdout) < 0;
    u64 o[16] = { 0, 1, 0, 20, 16 };
    assert(icb_fits(o, ICB_LEAST) && !icb_fits(o, 17));
    o[4] = ICB_MOST + 1; assert(!icb_fits(o, 1));
    o[4] = 64; o[1] = 0; assert(!icb_fits(o, 1));
    o[1] = 1; o[0] = 1; assert(!icb_fits(o, 1)); // no index buffer
    o[10] = 5; assert(icb_fits(o, 1));
    o[0] = 3; assert(icb_fits(o, 1));
    o[0] = 2; assert(!icb_fits(o, 1));
    o[0] = 4; assert(!icb_fits(o, 1));
    o[0] = 5; assert(!icb_fits(o, 1));

    struct icb_need n = { { 0 }, 0, 0 };
    o[0] = 0; icb_need_step(&n, K_INDIRECT, 17, o, ICB_LEAST);
    o[0] = 3; icb_need_step(&n, K_INDIRECT, 17, o, ICB_LEAST);
    icb_need_step(&n, K_EXPAND_RECTS_INDIRECT, 9, o, ICB_LEAST);
    o[0] = 0; icb_need_step(&n, K_INDIRECT, 17, o, ICB_LEAST); // rectangles: the loop
    icb_need_step(&n, K_INDIRECT, 17, o, ICB_LEAST);
    assert(n.draws == 3 && n.commands[0] == 128 && n.commands[1] == 64);
    icb_need_step(&n, K_INDIRECT, 17, o, ~0ull); // switched off
    assert(n.draws == 3);

    const uint32_t key = icb_key(0x123456780, 64);
    assert(key < 1024 && icb_worth(key));
    icb_saw(key, 25, 64); assert(icb_worth(key)); // 39 %
    icb_saw(key, 60, 64);
    int again = 0;
    for (int i = 0; i < 2 * ICB_AGAIN; i++) again += icb_worth(key);
    assert(again == 2);
    icb_saw(key, 65, 64); assert(!icb_worth(key)); // not a count
    icb_saw(key, 1, 64); assert(icb_worth(key));
    return 0;
}
C
} > "$tmp/plan.c"
cc -std=gnu11 -Wall -Wextra -Werror -I"$root/bridge/metal" "$tmp/plan.c" -o "$tmp/plan"
"$tmp/plan"

mkdir "$tmp/inc"
cat > "$tmp/inc/metal_stdlib" <<'CPP'
#pragma once
#include <algorithm>
#include <barrier>
#include <cstdint>
#include <vector>
#define device
#define threadgroup static
#define kernel static
namespace metal {
using std::min;
using ushort = uint16_t; using uint = uint32_t; using ulong = uint64_t;
struct uint3;
struct packed_uint3 { uint x, y, z; };
struct uint3 { uint x, y, z; explicit uint3(uint v) : x(v), y(v), z(v) {} uint3(uint a, uint b, uint c) : x(a), y(b), z(c) {} uint3(packed_uint3 p) : x(p.x), y(p.y), z(p.z) {} };
enum class primitive_type { point, line, line_strip, triangle, triangle_strip };
struct command { int kind = -1; std::vector<uint64_t> words; bool operator==(const command &o) const { return kind == o.kind && words == o.words; } };
struct command_buffer { command *all; };
struct render_command {
    command &c;
    render_command(command_buffer b, uint i) : c(b.all[i]) {}
    void reset() { c = command(); }
    void draw_primitives(primitive_type p, uint first, uint n, uint instances, uint base) { c = { 0, { (uint64_t)p, first, n, instances, base } }; }
    template <class T> void draw_indexed_primitives(primitive_type p, uint n, const T *at, uint instances, uint vertex, uint base) { c = { 1, { (uint64_t)p, n, (uint64_t)at, instances, vertex, base } }; }
    void draw_mesh_threadgroups(uint3 g, uint3 o, uint3 m) { c = { 3, { g.x, g.y, g.z, o.x, o.y, o.z, m.x, m.y, m.z } }; }
};
enum class mem_flags { mem_threadgroup };
extern std::barrier<> lanes;
inline void threadgroup_barrier(mem_flags) { lanes.arrive_and_wait(); }
}
CPP
"$tmp/plan" print > "$tmp/icb.metal"
cat > "$tmp/run.cpp" <<'CPP'
#include <cassert>
#include <cstddef>
#include <cstdio>
#include <random>
#include <thread>
#include <metal_stdlib>
std::barrier<> metal::lanes(64);
namespace plain {
#include "icb.metal"
}
#define ICB_MESH
namespace mesh {
#include "icb.metal"
}
using namespace metal;
template <class Job, class F> static void check(F program, std::mt19937 &roll, bool meshes)
{
    static_assert(sizeof(Job) == 64 && offsetof(Job, live) == 4 && offsetof(Job, commands) == 16 && offsetof(Job, mesh) == 52);
    const uint count = 1 + roll() % (roll() % 4 ? 200 : 3), full = roll() % 5; // full: 0 draws nothing, 4 all
    std::vector<uint> r(count * 5);
    for (uint i = 0; i < count; i++) {
        for (uint k = 0; k < 5; k++) r[i * 5 + k] = 1 + roll() % 300;
        if (roll() % 4 >= full) r[i * 5 + roll() % (meshes ? 3 : 2)] = 0;
    }
    const uint kind = meshes ? 3 : roll() % 2, base = roll() % 50, wide = roll() % 2, shape = roll() % 5, indices = roll() % 800;
    std::vector<command> made(base + count + 1), want(made.size());
    Job job = { base, 77, count, kind, { made.data() }, (ulong)r.data(), 0x10000, shape, wide, indices, { 7, 5, 3 } };
    uint live = 0;
    for (uint i = 0; i < count; i++) {
        const uint *d = &r[i * 5];
        uint n = d[0];
        if (!d[0] || !d[1] || (meshes && !d[2])) continue;
        if (kind == 1) n = d[2] < indices ? min(n, indices - d[2]) : 0;
        if (!n) continue;
        command &c = want[base + live++];
        if (meshes) c = { 3, { d[0], d[1], d[2], 1, 1, 1, 7, 5, 3 } };
        else if (kind == 0) c = { 0, { shape, d[2], n, d[1], d[3] } };
        else c = { 1, { shape, n, 0x10000ull + d[2] * (wide ? 4ull : 2ull), d[1], d[3], d[4] } };
    }
    std::vector<std::thread> lanes;
    for (uint lane = 0; lane < 64; lane++) lanes.emplace_back([&, lane] { program(&job, 0, lane); });
    for (auto &t : lanes) t.join();
    assert(job.live == live && job.base == base && made == want);
}
int main()
{
    std::mt19937 roll(7);
    for (int i = 0; i < 120; i++) {
        check<plain::IcbJob>(plain::icb_draws, roll, false);
        check<mesh::IcbJob>(mesh::icb_draws, roll, true);
    }
    puts("icb-plan: PASS");
}
CPP
c++ -std=c++20 -O1 -pthread -Wno-unknown-attributes -Wno-attributes -I"$tmp/inc" "$tmp/run.cpp" -o "$tmp/run"
"$tmp/run"
