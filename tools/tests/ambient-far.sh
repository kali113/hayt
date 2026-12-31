#!/bin/sh
# HAYT_METAL_AMBIENT_FAR (bridge/metal/ambient-source.h): the estimated light's gather with far blocks of 16 cells taken
# whole, against the sum of all 2,304. The text of the Metal functions themselves (far_block, ambient_gather) is built as
# C++ with a few stand-ins for Metal's types, so this runs on any host and needs no GPU. It checks the arithmetic, not
# the time nor Metal's own rounding: tools/metal/ambient/run.sh far does that on a real GPU.
set -eu
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
TMP=$(mktemp -d "${TMPDIR:-/tmp}/ambient-far.XXXXXX")
trap 'rm -rf "$TMP"' EXIT
printf '#include <stdio.h>\n#include "ambient-source.h"\nint main(void) { fputs(AMBIENT_SOURCE, stdout); return 0; }\n' > "$TMP/print.c"
${CC:-clang} -iquote "$ROOT/bridge/metal" "$TMP/print.c" -o "$TMP/print"
"$TMP/print" > "$TMP/all.metal"
# A function or struct goes from the line that begins it to the next line that begins with a brace.
awk '/^constant uint CX/ { print; next }
     /^struct AmbientSet|^static inline float luma|^static inline float3 seen|^constant float FAR_REACH|^static inline void far_block|^kernel void ambient_gather/ { on = 1 }
     on { print }
     on && (/^}/ || /^static inline float luma/ || /^constant float/) { on = 0 }' "$TMP/all.metal" > "$TMP/part.metal"
for name in FAR_REACH far_block ambient_gather; do grep -q "$name" "$TMP/part.metal"; done

cat > "$TMP/test.cpp" <<'CPP'
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "scenes.h"
typedef unsigned uint;
template <class T> struct v2 { T x, y; v2(T a, T b) : x(a), y(b) {} template <class U> explicit v2(v2<U> o) : x(T(o.x)), y(T(o.y)) {} };
typedef v2<float> float2; typedef v2<int> int2; typedef v2<uint> uint2;
#define OP2(o) static inline float2 operator o(float2 a, float2 b) { return float2(a.x o b.x, a.y o b.y); } \
    static inline float2 operator o(float2 a, float b) { return float2(a.x o b, a.y o b); }
OP2(+) OP2(-) OP2(*) OP2(/)
static inline int2 operator-(int2 a, int b) { return int2(a.x - b, a.y - b); }
struct float3 { float x, y, z; float3() {} explicit float3(float a) : x(a), y(a), z(a) {} float3(float a, float b, float c) : x(a), y(b), z(c) {} };
#define OP3(o) static inline float3 operator o(float3 a, float3 b) { return float3(a.x o b.x, a.y o b.y, a.z o b.z); } \
    static inline float3 operator o(float3 a, float b) { return a o float3(b); } \
    static inline float3 operator o(float a, float3 b) { return float3(a) o b; } \
    static inline float3 &operator o##=(float3 &a, float3 b) { return a = a o b; } \
    static inline float3 &operator o##=(float3 &a, float b) { return a = a o b; }
OP3(+) OP3(-) OP3(*) OP3(/)
struct float4 { union { struct { float x, y, z; }; float3 xyz; }; float w; float4() {} float4(float a, float b, float c, float d) : xyz(a, b, c), w(d) {} float4(float3 a, float b) : xyz(a), w(b) {} };
static_assert(sizeof(float4) == 16, "float4");
static inline float dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline float3 fma(float3 a, float3 b, float3 c) { return float3(std::fma(a.x, b.x, c.x), std::fma(a.y, b.y, c.y), std::fma(a.z, b.z, c.z)); }
static inline float max(float a, float b) { return std::max(a, b); }
static inline float min(float a, float b) { return std::min(a, b); }
static inline int2 clamp(int2 a, int2 b, int2 c) { return int2(std::min(std::max(a.x, b.x), c.x), std::min(std::max(a.y, b.y), c.y)); }
static inline uint ctz(uint a) { return uint(__builtin_ctz(a)); }
namespace fast { static inline float divide(float a, float b) { return a / b; } static inline float rsqrt(float a) { return 1.0f / std::sqrt(a); } }
using std::sqrt;
enum { W = 640, H = 360 };
namespace access { enum { read }; }
template <class T, int A> struct texture2d { const float *at; float4 read(uint2 p) const { return float4(at[p.y * W + p.x], 0, 0, 0); } };
#define kernel static
#define device
#define threadgroup
#define constant const
namespace whole {
#define AMBIENT_FAR 0
#include "part.metal"
#undef AMBIENT_FAR
}
namespace blocks {
#define AMBIENT_FAR 1
#include "part.metal"
}
using blocks::CELLS; using blocks::CCELLS; using blocks::FAR_P; using blocks::FAR_Q; using blocks::FAR_L; using blocks::FAR_REACH;

static std::vector<float4> cells(FAR_CELLS_LENGTH / 16, float4(0, 0, 0, 0));
static float depth[W * H];

static void blocks_made(void)
{
    // As ambient_place does it: groups of 8x4 cells, each of two blocks.
    for (uint gy = 0; gy < 9; gy++) for (uint gx = 0; gx < 8; gx++) {
        float3 l[32], p[32];
        for (uint i = 0; i < 32; i++) {
            uint c = (gy * 4 + i / 8) * 64 + gx * 8 + i % 8;
            l[i] = cells[c].xyz; p[i] = cells[CELLS + 1 + c].xyz;
        }
        for (uint x = 0; x < 8; x += 4) blocks::far_block(cells.data(), gy * 16 + gx * 2 + x / 4, l + x, p + x);
    }
}
// The bound that ambient-source.h gives, for every point and far block, in doubles; the share of blocks that are near.
static double bound(const std::vector<float3> &from, double *low, double *high)
{
    u_long near = 0;
    const float part[3] = { 0.2126f, 0.7152f, 0.0722f };
    for (float3 p : from) for (uint b = 0; b < CCELLS; b++) {
        double r2 = 0.25 + 0.0025 * p.z * p.z;
        float4 c = cells[FAR_P + b], e = cells[FAR_Q + b], sum = cells[FAR_L + b];
        auto to = [&](float3 a) { double x = (double)a.x - p.x, y = (double)a.y - p.y, z = (double)a.z - p.z; return x * x + y * y + z * z + r2; };
        double d = to(c.xyz), g = to(e.xyz);
        if (!(c.w > 0 && e.w < d && sum.w < g)) { near++; continue; }
        double weight = 0, light = 0;
        for (uint k = 0; k < 16; k++) {
            uint i = ((b >> 4) * 4 + k / 4) * 64 + (b & 15) * 4 + k % 4;
            float4 q = cells[CELLS + 1 + i]; float3 l = cells[i].xyz;
            double w = q.w / to(q.xyz);
            weight += w; light += w * (part[0] * l.x + part[1] * l.y + part[2] * l.z);
        }
        double mine = (part[0] * sum.x + part[1] * sum.y + part[2] * sum.z) / g;
        for (double r : { weight / (c.w / d), mine > 1e-3 * c.w / g ? light / mine : 1.0 }) { *low = std::min(*low, r); *high = std::max(*high, r); }
    }
    return (double)near / (from.size() * CCELLS);
}

int main(void)
{
    blocks::AmbientSet s = {}; s.width = W; s.height = H; s.near_z = 0.1f; s.tan_y = FAR_TAN_Y;
    whole::AmbientSet t; memcpy(&t, &s, sizeof t);
    double r = FAR_REACH, r2 = r * r, least = 1 / (1 + r2), most = 1 + r2 * (4 - r2) / ((1 - r2) * (1 - r2));
    int bad = 0;
    for (int scene = 0; scene < FAR_SCENES; scene++) {
        float light[3];
        for (int i = 0; i < W * H; i++)
            depth[i] = 0.1f / far_scene(scene, (i % W + 0.5f) / W * 2 - 1, 1 - (i / W + 0.5f) / H * 2, light);
        for (uint i = 0; i < CELLS; i++) {
            float x = (i % 64 + 0.5f) / 64 * 2 - 1, y = 1 - (i / 64 + 0.5f) / 36 * 2, z = far_scene(scene, x, y, light);
            cells[i] = float4(light[0], light[1], light[2], 1);
            cells[CELLS + 1 + i] = float4(x * FAR_TAN_Y * FAR_ASPECT * z, y * FAR_TAN_Y * z, z, z * z);
        }
        blocks_made();
        static float4 want[160 * 90 * 3], got[160 * 90 * 3];
        texture2d<float, access::read> image = { depth };
        std::vector<float3> from;
        for (uint y = 0; y < 90; y++) for (uint x = 0; x < 160; x++) {
            whole::ambient_gather(cells.data(), want, t, image, uint2(x, y));
            blocks::ambient_gather(cells.data(), got, s, image, uint2(x, y));
            from.push_back(blocks::seen(image, int2((x + 0.5f) * W / 160, (y + 0.5f) * H / 90), float2(W, H), s.near_z, s.tan_y));
        }
        double low = 1, high = 1, near = bound(from, &low, &high);
        far_error e = far_compare(&want[0].x, &got[0].x);
        printf("%-18s light %.3f%% (most %.2f%%)  direction %.3f%% (most %.2f%%)  near blocks %.0f of 144, %.0f sums in place of 2304  a block's own error %.3f to %.3f\n",
               far_scene_names[scene], 100 * e.light, 100 * e.light_most, 100 * e.turn, 100 * e.turn_most, 144 * near, 144 + 2304 * near, low, high);
        if (!far_good(e)) { printf("  too far from the sum of every cell\n"); bad = 1; }
        if (low < least - 1e-3 || high > most + 1e-3) { printf("  outside the bound, %.3f to %.3f\n", least, most); bad = 1; }
        // The noise is what blocks cannot help with; the rest must be worth it.
        if (scene != 4 && near > 0.45) { printf("  too many near blocks\n"); bad = 1; }

        // Blocks that were never made, or are not finite, leave every cell to be summed.
        if (scene) continue;
        for (float v : { 0.0f, NAN }) {
            for (uint i = FAR_P; i < FAR_L + CCELLS; i++) cells[i] = float4(v, v, v, v);
            for (uint y = 0; y < 90; y++) for (uint x = 0; x < 160; x++) blocks::ambient_gather(cells.data(), got, s, image, uint2(x, y));
            e = far_compare(&want[0].x, &got[0].x);
            if (!(e.light_most < 1e-4 && e.turn_most < 1e-4)) { printf("  blocks of %g were used\n", v); bad = 1; }
        }
    }
    puts(bad ? "ambient-far: FAILED" : "ambient-far: PASS");
    return bad;
}
CPP
for recip in 0 1; do
    ${CXX:-clang++} -std=c++17 -O2 -Wall -Wno-unknown-attributes -Wno-ignored-attributes -Wno-unknown-pragmas -Wno-unused-function -Wno-unused-const-variable \
        -DAMBIENT_RECIP=$recip -DAMBIENT_UNROLL=$recip -I "$TMP" -I "$ROOT/tools/metal/ambient" "$TMP/test.cpp" -o "$TMP/test"
    "$TMP/test"
done
