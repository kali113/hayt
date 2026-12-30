// The player's car and camera jumps in made frames, for the settle step (fg-settle-source.h). The kernels fo_lost, fo_cam
// and fo_car and what they use are copied from an earlier GPL-3.0-or-later project's frame maker (see NOTICE); fc_prep is
// its first pass cut down, and the encoding is Hayt's. Included by mtl4-fx.h, inside its Metal 4 part; its caller holds submit_lock.
//
// Two things the settle step could not tell on its own:
//   - The camera is somewhere else at once and the title does not say so: the rendered frame is shown, no mix of the two.
//   - The view swings about the car, or the car slides: what goes with it moves on the picture by another way at every place.
//     A turn and a shift are fitted to it, and the settle step takes that motion only where it makes both rendered pictures
//     show the same thing and the one it had does not. So where the fit is wrong, the picture is as before.
#pragma once
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

typedef struct {
    float in_w, in_h, sx, sy;
    uint32_t reverse, unused;
    float t, eye; // eye: 2 tan(half the camera's angle upright)
} FGCarParams;
_Static_assert(sizeof(FGCarParams) == 32, "metal car layout");
enum { FG_CAR_FOUND = 40 * 16 }; // bytes: what the passes say, 40 float4

static NSString *const FG_CAR_SOURCE =
    @"#include <metal_stdlib>\n"
    @"using namespace metal;\n"
    @"struct Args { float2 in_size; float2 mv_scale; uint edge; uint ride; float t, eye; }; // t: when, 0 the frame before, 1 the next; eye: how wide the camera sees, 2 tan(half its angle upright), 0 not known\n"
    @"#define SEEN \\\n"
    @"    texture2d<float, access::read> A [[texture(3)]], \\\n"
    @"    texture2d<float, access::read> B [[texture(6)]], \\\n"
    @"    texture2d<float, access::read> C [[texture(7)]]\n"
    @"constant float SKY = 19.5f;\n"
    @"static bool in(float2 p, constant Args &a) { return all(p >= 0) && all(p < a.in_size); }\n"
    @"constant int RIDE = 20, WHO = 34, TRUST = 33, SUNNY = 35, SUN = 37, LAG = 38;\n"
    @"static float3 space(float2 at, float z, constant Args &a) { return float3((at - 0.5f * a.in_size) / a.in_size.y * z, z); }\n"
    @"static float3 by(constant float4 *m, float3 v) { return float3(dot(m[0], float4(v, 1)), dot(m[1], float4(v, 1)), dot(m[2], float4(v, 1))); }\n"
    @"static float2 on_picture(float3 v, constant Args &a) { return v.z > 0 ? v.xy / v.z * a.in_size.y + 0.5f * a.in_size : float2(-1e4f); }\n"
    @"static float middle(threadgroup float *x, threadgroup float *res, int slot, int t, float v, int of = 2)\n"
    @"{\n"
    @"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    @"    int before = 0, valid = 0;\n"
    @"    for (int k = 0; k < 256; k++) { before += x[k] < v || (x[k] == v && k < t); valid += x[k] < 1e8f; }\n"
    @"    if (!t) res[slot] = 0;\n"
    @"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    @"    if (valid > 8 && before == valid / of) res[slot] = v;\n"
    @"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    @"    return res[slot];\n"
    @"}\n"
    @"constant int LOST = 31;\n"
    @"// A cut the title does not tell of: the camera is somewhere else at once, and a frame between would be torn from both. Of 256\n"
    @"// places all over the picture few find anything near their own distance where their motion leads, or few their colour (168\n"
    @"// pairs of frames of the title: never under 0.36 and 0.60, in fast swings too). found[CUT]: x now, y the time before.\n"
    @"// fo_make then shows the real frame that is nearer in time.\n"
    @"constant int CUT = 32;\n"
    @"kernel void fo_lost(\n"
    @"    texture2d<float, access::sample> before [[texture(1)]],\n"
    @"    texture2d<float, access::sample> next [[texture(2)]],\n"
    @"    texture2d<float, access::read> raw [[texture(5)]],\n"
    @"    texture2d<float, access::read> B [[texture(6)]],\n"
    @"    constant Args &a [[buffer(0)]],\n"
    @"    device float4 *found [[buffer(1)]],\n"
    @"    uint me [[thread_index_in_threadgroup]],\n"
    @"    threadgroup float *x [[threadgroup(0)]], threadgroup float *y [[threadgroup(1)]], threadgroup float *how [[threadgroup(2)]],\n"
    @"    threadgroup float *res [[threadgroup(3)]])\n"
    @"{\n"
    @"    int t = me;\n"
    @"    uint2 g = uint2((float2(0.25f, 0.12f) + float2(0.5f, 0.76f) * (float2(t % 16, t / 16) + 0.5f) / 16) * a.in_size);\n"
    @"    float4 v = raw.read(g);\n"
    @"    float2 b = float2(g) + 0.5f + v.xy;\n"
    @"    bool player = v.z < 5.95f;\n"
    @"    int seen = !player ? 0 : 1 + 2 * (in(b, a) && fabs(B.read(uint2(max(b, 0.0f))).z - v.z) < 0.085f) + 4 * (fabs(B.read(g).z - v.z) < 0.085f);\n"
    @"    constexpr sampler LIN(filter::linear, address::clamp_to_edge);\n"
    @"    float2 c = floor((float2(t % 16, t / 16) + 0.5f) / 16 * a.in_size) + 0.5f;\n"
    @"    float4 w = raw.read(uint2(c));\n"
    @"    float2 to = c + w.xy;\n"
    @"    if (w.z < 17 && in(to, a)) {\n"
    @"        float3 off = fabs(clamp(next.sample(LIN, c / a.in_size, level(0)).rgb, 0, 1) - clamp(before.sample(LIN, to / a.in_size, level(0)).rgb, 0, 1));\n"
    @"        seen += 8 + 16 * (fabs(B.read(uint2(to)).z - w.z) < 0.5f) + 32 * (max3(off.x, off.y, off.z) < 0.12f);\n"
    @"    }\n"
    @"    how[t] = seen;\n"
    @"    x[t] = player ? v.x : 1e9f;\n"
    @"    float mx = middle(x, res, 0, t, x[t]);\n"
    @"    x[t] = player ? v.y : 1e9f;\n"
    @"    float my = middle(x, res, 1, t, x[t]);\n"
    @"    if (t) return;\n"
    @"    int all_of = 0, told = 0, still = 0, solid = 0, near = 0, same = 0;\n"
    @"    for (int k = 0; k < 256; k++) {\n"
    @"        int h = int(how[k]);\n"
    @"        all_of += h & 1; told += h >> 1 & 1; still += h >> 2 & 1; solid += h >> 3 & 1; near += h >> 4 & 1; same += h >> 5 & 1;\n"
    @"    }\n"
    @"    found[CUT] = float4(solid >= 60 && (near < 0.33f * solid || same < 0.56f * solid), found[CUT].x, near, same);\n"
    @"    // Whether the player is on foot, 1, or in a car, 2: x what three frames in a row have said, y how many the last ones\n"
    @"    // agree, w what they say, z what the frame before this one said (fo_car).\n"
    @"    float4 who = found[CUT].x > 0 ? float4(0) : found[WHO];\n"
    @"    if (who.z > 0) {\n"
    @"        who.y = who.z == who.w ? who.y + 1 : 1;\n"
    @"        who.w = who.z;\n"
    @"        if (who.y >= 3) who.x = who.z;\n"
    @"        who.z = 0;\n"
    @"    }\n"
    @"    found[WHO] = who;\n"
    @"    found[LOST] = float4(all_of >= 40 && told * 5 < all_of && still * 5 > all_of * 2 && length(float2(mx, my)) > 40, mx, my, 0);\n"
    @"}\n"
    @"// The camera's way between two frames from 256 places, a group for each of the two steps: least squares over how it turned\n"
    @"// and where it went, what moves by itself counts less each time. The unknowns: the first two rows of the map (by x, y, 1 and\n"
    @"// nearness), the third's but its 1. Each thread has a place of its own, the sums are made across them.\n"
    @"kernel void fo_cam(\n"
    @"    SEEN,\n"
    @"    constant Args &a [[buffer(0)]],\n"
    @"    device float4 *found [[buffer(1)]],\n"
    @"    uint me [[thread_index_in_threadgroup]], uint step [[threadgroup_position_in_grid]],\n"
    @"    uint lane [[thread_index_in_simdgroup]], uint row [[simdgroup_index_in_threadgroup]], uint rows [[simdgroups_per_threadgroup]],\n"
    @"    threadgroup float *x [[threadgroup(0)]], threadgroup float *res [[threadgroup(3)]])\n"
    @"{\n"
    @"    enum { N = 11, SUMS = 15, TURNS = 7 };\n"
    @"    threadgroup float4 part[SUMS * 32], sum[SUMS];\n"
    @"    threadgroup float p[N];\n"
    @"    int t = me;\n"
    @"    uint2 g = uint2((float2(t % 16, t / 16) + 0.5f) / 16 * a.in_size);\n"
    @"    float4 v = step ? B.read(g) : A.read(g);\n"
    @"    float2 at = (float2(g) + 0.5f - 0.5f * a.in_size) / a.in_size.y, b = at + v.xy / a.in_size.y;\n"
    @"    bool good = v.w < 1.5f && in(float2(g) + 0.5f + v.xy, a); // not a wire whose motion is not known yet\n"
    @"    x[t] = good && v.z < SKY ? exp2(-v.z) : 1e9f;\n"
    @"    float scale = max(middle(x, res, 0, t, x[t]), 1e-6f);\n"
    @"    float3 f = float3(at, exp2(-v.z) / scale);\n"
    @"    float4 u = float4(at, 1, f.z);\n"
    @"    // Begun with a level turn as wide as the middle place moved: from none a fast swing (a seventh of a circle a step) is not found.\n"
    @"    float open = a.eye > 0.1f && a.eye < 3 ? a.eye * a.eye : 1;\n"
    @"    float2 first;\n"
    @"    x[t] = good ? b.x - at.x : 1e9f; first.x = middle(x, res, 1, t, x[t]);\n"
    @"    x[t] = good ? b.y - at.y : 1e9f; first.y = middle(x, res, 2, t, x[t]);\n"
    @"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    @"    if (t < N) p[t] = t == 2 ? first.x : t == 6 ? first.y : t == 8 ? -open * first.x : t == 9 ? -open * first.y : 0;\n"
    @"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    @"    for (int turn = 0;; turn++) {\n"
    @"        float2 pos = float2(dot(u, float4(p[0], p[1], p[2], p[3])), dot(u, float4(p[4], p[5], p[6], p[7]))) + at;\n"
    @"        float k = 1 + dot(f, float3(p[8], p[9], p[10])), e = k > 0.02f ? length(pos / k - b) * a.in_size.y : 1e3f;\n"
    @"        x[t] = good ? e : 1e9f;\n"
    @"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    @"        if (turn == TURNS) break;\n"
    @"        float far = e / max(1.5f * middle(x, res, 1, t, x[t], turn ? 3 : 2), 0.5f);\n"
    @"        float w = !good ? 0 : (turn ? 1 / ((1 + far * far) * (1 + far * far)) : 1 / (1 + 4 * f.z * f.z)) / max(k * k, 0.05f);\n"
    @"        float2 off = b * k - pos;\n"
    @"        float4 mine[SUMS];\n"
    @"        for (int i = 0; i < 4; i++) mine[i] = w * u[i] * u;\n"
    @"        for (int i = 0; i < 3; i++) {\n"
    @"            mine[4 + i] = -w * b.x * f[i] * u;\n"
    @"            mine[7 + i] = -w * b.y * f[i] * u;\n"
    @"            mine[10 + i] = w * f[i] * float4(dot(b, b) * f, -dot(b, off));\n"
    @"        }\n"
    @"        mine[13] = w * off.x * u;\n"
    @"        mine[14] = w * off.y * u;\n"
    @"        for (int i = 0; i < SUMS; i++) {\n"
    @"            float4 all_of = simd_sum(mine[i]);\n"
    @"            if (!lane) part[row * SUMS + i] = all_of;\n"
    @"        }\n"
    @"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    @"        if (t < SUMS) {\n"
    @"            float4 total = 0;\n"
    @"            for (uint l = 0; l < rows; l++) total += part[l * SUMS + t];\n"
    @"            sum[t] = total;\n"
    @"        }\n"
    @"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    @"        if (!t) {\n"
    @"            float m[N][N + 1], d[N];\n"
    @"            for (int i = 0; i < 4; i++) {\n"
    @"                for (int j = 0; j < 4; j++) { m[i][j] = m[4 + i][4 + j] = sum[i][j]; m[i][4 + j] = m[4 + i][j] = 0; }\n"
    @"                for (int j = 0; j < 3; j++) { m[i][8 + j] = m[8 + j][i] = sum[4 + j][i]; m[4 + i][8 + j] = m[8 + j][4 + i] = sum[7 + j][i]; }\n"
    @"                m[i][N] = sum[13][i];\n"
    @"                m[4 + i][N] = sum[14][i];\n"
    @"            }\n"
    @"            for (int i = 0; i < 3; i++) { for (int j = 0; j < 3; j++) m[8 + i][8 + j] = sum[10 + i][j]; m[8 + i][N] = sum[10 + i].w; }\n"
    @"            // What the places say little of (over a flat road a turn and a lean of the road look alike) goes to the turn\n"
    @"            // nearest to what is there, not to none: at a fast swing none is pixels off.\n"
    @"            float wide = a.eye > 0.1f && a.eye < 3 ? a.eye * a.eye : 1, roll = 0.5f * (p[1] - p[4]);\n"
    @"            float turned[N] = { 0, roll, p[2], p[3], -roll, 0, p[6], p[7], -wide * p[2], -wide * p[6], p[10] };\n"
    @"            for (int i = 0; i < N; i++) {\n"
    @"                float pull = i % 4 > 1 ? 2.56e-4f : 0.256f;\n"
    @"                m[i][i] += pull;\n"
    @"                m[i][N] -= pull * (i % 4 > 1 ? p[i] : p[i] - turned[i]);\n"
    @"            }\n"
    @"            for (int i = 0; i < N; i++) for (int r = i + 1; r < N; r++) {\n"
    @"                float q = m[r][i] / m[i][i];\n"
    @"                for (int j = i; j <= N; j++) m[r][j] -= q * m[i][j];\n"
    @"            }\n"
    @"            for (int i = N - 1; i >= 0; i--) {\n"
    @"                d[i] = m[i][N];\n"
    @"                for (int j = i + 1; j < N; j++) d[i] -= m[i][j] * d[j];\n"
    @"                d[i] /= m[i][i];\n"
    @"            }\n"
    @"            for (int i = 0; i < N; i++) p[i] += d[i];\n"
    @"        }\n"
    @"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    @"    }\n"
    @"    if (t) return;\n"
    @"    // It holds if it tells most of what is seen: x[] still has how far each place is off.\n"
    @"    int seen = 0, near = 0;\n"
    @"    for (int s = 0; s < 256; s++) { seen += x[s] < 1e8f; near += x[s] < 2; }\n"
    @"    float4 r0 = float4(1 + p[0], p[1], p[2], p[3] / scale), r1 = float4(p[4], 1 + p[5], p[6], p[7] / scale), r2 = float4(p[8], p[9], 1, p[10] / scale);\n"
    @"    device float4 *out = found + (step ? 14 : 8);\n"
    @"    out[0] = r0;\n"
    @"    out[1] = r1;\n"
    @"    out[2] = r2;\n"
    @"    float3 c0 = cross(r1.xyz, r2.xyz), c1 = cross(r2.xyz, r0.xyz), c2 = cross(r0.xyz, r1.xyz), way = float3(r0.w, r1.w, r2.w);\n"
    @"    float det = dot(r0.xyz, c0);\n"
    @"    if (!step) for (int i = 0; i < 3; i++) {\n"
    @"        float3 r = float3(c0[i], c1[i], c2[i]) / det;\n"
    @"        out[3 + i] = float4(r, -dot(r, way));\n"
    @"    }\n"
    @"    bool holds = seen > 64 && near * 5 > seen * 2 && det > 0.5f && det < 2 && all(isfinite(way));\n"
    @"    found[17 + step] = float4(holds, float(near) / max(seen, 1), 0, 0);\n"
    @"}\n"
    @"\n"
    @"// A turn and a shift from the next frame to the one before, `turn_of` and `shift_of`, made better by 256 places that move\n"
    @"// as one thing: `p` in the next frame, `b` where it was on the picture, `to` that place in space. Least squares over what is\n"
    @"// off on the picture, what does not fit counts less each time; the turn is about `c`.\n"
    @"struct Fit { float3 turn_of[3], shift_of; float wide; };\n"
    @"static float3 moved(threadgroup Fit &f, float3 p) { return float3(dot(f.turn_of[0], p), dot(f.turn_of[1], p), dot(f.turn_of[2], p)) + f.shift_of; }\n"
    @"static void turned_by(threadgroup float3 *turn_of, float3 w)\n"
    @"{\n"
    @"    float angle = length(w);\n"
    @"    if (angle < 1e-7f) return;\n"
    @"    w /= angle;\n"
    @"    angle = min(angle, 0.3f);\n"
    @"    float cs = cos(angle), sn = sin(angle);\n"
    @"    float3 f[3] = { float3(cs, -sn * w.z, sn * w.y) + (1 - cs) * w.x * w, float3(sn * w.z, cs, -sn * w.x) + (1 - cs) * w.y * w,\n"
    @"                    float3(-sn * w.y, sn * w.x, cs) + (1 - cs) * w.z * w }, o[3] = { turn_of[0], turn_of[1], turn_of[2] };\n"
    @"    for (int i = 0; i < 3; i++) turn_of[i] = f[i].x * o[0] + f[i].y * o[1] + f[i].z * o[2];\n"
    @"}\n"
    @"enum { SUMS = 8 };\n"
    @"static void fit(threadgroup Fit &f, threadgroup float4 *part, threadgroup float4 *sum, float3 c, float3 p, float3 to, float2 b, bool good,\n"
    @"                float3 eye, constant Args &a, int t, uint lane, uint row, uint rows)\n"
    @"{\n"
    @"    for (int turn = 0; turn < 9; turn++) {\n"
    @"        float3 v = moved(f, p), y = v - c, ray = to / to.z, e = float3(ray.xy * v.z - v.xy, to.z - v.z);\n"
    @"        float far = length(on_picture(v / eye, a) - b) / f.wide, k = 1 + far * far, h = good ? 1 / (k * k * p.z * p.z) : 0;\n"
    @"        // Every place its share of the sums: six unknowns' products (a turn about `c` and a shift), then what is off; the\n"
    @"        // distance is known less well than the place.\n"
    @"        float J[3][6] = { { 0, y.z, -y.y, 1, 0, 0 }, { -y.z, 0, y.x, 0, 1, 0 }, { y.y, -y.x, 0, 0, 0, 1 } };\n"
    @"        for (int i = 0; i < 6; i++) { J[0][i] -= ray.x * J[2][i]; J[1][i] -= ray.y * J[2][i]; }\n"
    @"        float4 mine[SUMS];\n"
    @"        int n = 0;\n"
    @"        for (int i = 0; i < 6; i++) for (int j = i; j < 7; j++, n++) {\n"
    @"            float m = 0;\n"
    @"            for (int d = 0; d < 3; d++) m += (d == 2 ? 0.02f : 1) * J[d][i] * (j < 6 ? J[d][j] : e[d]);\n"
    @"            mine[n / 4][n % 4] = h * m;\n"
    @"        }\n"
    @"        for (; n < SUMS * 4; n++) mine[n / 4][n % 4] = n == 27 ? h : n == 28 ? h * dot(y, y) : 0;\n"
    @"        for (int i = 0; i < SUMS; i++) {\n"
    @"            float4 all_of = simd_sum(mine[i]);\n"
    @"            if (!lane) part[row * SUMS + i] = all_of;\n"
    @"        }\n"
    @"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    @"        if (t < SUMS) {\n"
    @"            float4 total = 0;\n"
    @"            for (uint l = 0; l < rows; l++) total += part[l * SUMS + t];\n"
    @"            sum[t] = total;\n"
    @"        }\n"
    @"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    @"        if (!t) {\n"
    @"            float M[6][7], all_of = sum[27 / 4][27 % 4] + 1e-12f, round = sum[28 / 4][28 % 4], g[6];\n"
    @"            for (int i = 0, n = 0; i < 6; i++) for (int j = i; j < 7; j++, n++) M[i][j] = sum[n / 4][n % 4];\n"
    @"            // What the places say little of stays as it is.\n"
    @"            for (int i = 0; i < 6; i++) { M[i][i] += i < 3 ? 0.02f * round + 1e-12f : 1e-6f * all_of; for (int j = 0; j < i; j++) M[i][j] = M[j][i]; }\n"
    @"            for (int i = 0; i < 6; i++) for (int j = i + 1; j < 6; j++) { float o = M[j][i] / M[i][i]; for (int k = i; k < 7; k++) M[j][k] -= o * M[i][k]; }\n"
    @"            for (int i = 5; i >= 0; i--) { g[i] = M[i][6]; for (int j = i + 1; j < 6; j++) g[i] -= M[i][j] * g[j]; g[i] /= M[i][i]; }\n"
    @"            float3 was[3] = { f.turn_of[0], f.turn_of[1], f.turn_of[2] };\n"
    @"            turned_by(f.turn_of, float3(g[0], g[1], g[2]));\n"
    @"            // About `c`: the shift turns along as far as it is off it.\n"
    @"            float3 x = f.shift_of - c;\n"
    @"            float3 n0 = was[0], n1 = was[1], n2 = was[2];\n"
    @"            float3 in_was = float3(dot(float3(n0.x, n1.x, n2.x), x), dot(float3(n0.y, n1.y, n2.y), x), dot(float3(n0.z, n1.z, n2.z), x));\n"
    @"            f.shift_of = float3(dot(f.turn_of[0], in_was), dot(f.turn_of[1], in_was), dot(f.turn_of[2], in_was)) + c + float3(g[3], g[4], g[5]);\n"
    @"            f.wide = max(1.5f, 0.5f * f.wide);\n"
    @"        }\n"
    @"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    @"    }\n"
    @"}\n"
    @"// The way of what goes with the player, from 256 places ahead of the camera that do not stand still in the world: a turn and\n"
    @"// a shift, whether the view swings about the car or the car slides and turns by itself. Begun with a part of the camera's own\n"
    @"// turn. That one is not what fo_cam has: over a flat road a turn and a lean of the road look alike there, which is as good\n"
    @"// for the road and wrong for what stands on it. So first the turn of what stands still, by its distances.\n"
    @"kernel void fo_car(\n"
    @"    SEEN,\n"
    @"    constant Args &a [[buffer(0)]],\n"
    @"    device float4 *found [[buffer(1)]],\n"
    @"    uint me [[thread_index_in_threadgroup]],\n"
    @"    uint lane [[thread_index_in_simdgroup]], uint row [[simdgroup_index_in_threadgroup]], uint rows [[simdgroups_per_threadgroup]],\n"
    @"    threadgroup float *x [[threadgroup(0)]], threadgroup float *res [[threadgroup(3)]])\n"
    @"{\n"
    @"    threadgroup float4 part[SUMS * 32], sum[SUMS];\n"
    @"    threadgroup float4 off[256], turned[256]; // from the next frame to the one before, by the whole turn; w a weight\n"
    @"    threadgroup Fit f;\n"
    @"    threadgroup bool holds;\n"
    @"    int t = me;\n"
    @"    device float4 *cam = found + 8, *out = found + RIDE;\n"
    @"    if (!t) { holds = cam[9].x > 0; out[9] = 0; }\n"
    @"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    @"    if (!holds) return;\n"
    @"    // `space` takes a place a picture's height aside at the distance 1 for 1 aside: in what follows as wide as it is.\n"
    @"    float3 eye = float3(a.eye > 0.1f && a.eye < 3 ? float2(a.eye) : float2(1), 1), p, to, e, body, cam_turn[3];\n"
    @"    float2 at, b;\n"
    @"    float z, zb;\n"
    @"    bool good;\n"
    @"    for (int pass = 0; pass < 2; pass++) {\n"
    @"        float2 grid = (float2(t % 16, t / 16) + 0.5f) / 16;\n"
    @"        uint2 g = uint2((pass ? float2(0.30f, 0.42f) + float2(0.40f, 0.43f) * grid : grid) * a.in_size);\n"
    @"        float4 v = A.read(g);\n"
    @"        at = float2(g) + 0.5f; b = at + v.xy;\n"
    @"        z = exp2(v.z); zb = z;\n"
    @"        good = v.z < SKY && in(b, a);\n"
    @"        p = space(at, z, a);\n"
    @"        float3 w = float3(dot(cam[0], float4(p, 1)), dot(cam[1], float4(p, 1)), dot(cam[2], float4(p, 1)));\n"
    @"        if (good) {\n"
    @"            zb = exp2(B.read(uint2(b)).z);\n"
    @"            bool still = w.z > 0 && length(on_picture(w, a) - b) < 1.5f + 0.04f * length(v.xy);\n"
    @"            good = fabs(zb - z) < 0.35f * z && still == !pass;\n"
    @"        }\n"
    @"        x[t] = good ? z : 1e9f;\n"
    @"        if (pass) {\n"
    @"            float mid = middle(x, res, 0, t, x[t]);\n"
    @"            good = good && z < 1.6f * mid;\n"
    @"        }\n"
    @"        p *= eye; to = space(b, zb, a) * eye; e = to - p;\n"
    @"        for (int c = 0; c < 3; c++) { x[t] = good ? p[c] : 1e9f; body[c] = middle(x, res, 0, t, x[t]); }\n"
    @"        if (pass) break;\n"
    @"        if (!t) {\n"
    @"            float3 r0 = cam[0].xyz * float3(1, 1, eye.x), r1 = cam[1].xyz * float3(1, 1, eye.x), r2 = cam[2].xyz / eye;\n"
    @"            for (int i = 0; i < 3; i++) { f.turn_of[i] = 0; f.turn_of[i][i] = 1; }\n"
    @"            turned_by(f.turn_of, 0.5f * float3(r2.y - r1.z, r0.z - r2.x, r1.x - r0.y));\n"
    @"            f.shift_of = 0;\n"
    @"            f.wide = 24;\n"
    @"        }\n"
    @"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    @"        float3 m = to - moved(f, p), s;\n"
    @"        for (int c = 0; c < 3; c++) { x[t] = good ? m[c] : 1e9f; s[c] = middle(x, res, 0, t, x[t]); }\n"
    @"        if (!t) f.shift_of = s;\n"
    @"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    @"        fit(f, part, sum, body, p, to, b, good, eye, a, t, lane, row, rows);\n"
    @"        for (int i = 0; i < 3; i++) cam_turn[i] = f.turn_of[i];\n"
    @"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    @"    }\n"
    @"    float3 d = float3(dot(cam_turn[0], p), dot(cam_turn[1], p), dot(cam_turn[2], p)) - p, foot = 0;\n"
    @"    // Where to begin: the best of three parts of the turn with the middle shift of each.\n"
    @"    float least = 1e9f;\n"
    @"    float4 start = 0;\n"
    @"    for (int k = 0; k < 3; k++) {\n"
    @"        float l = 0.5f * k;\n"
    @"        float3 s, m = e - l * d;\n"
    @"        for (int c = 0; c < 3; c++) { x[t] = good ? m[c] : 1e9f; s[c] = middle(x, res, 0, t, x[t]); }\n"
    @"        x[t] = good ? length(on_picture((p + l * d + s) / eye, a) - b) : 1e9f;\n"
    @"        float far = middle(x, res, 0, t, x[t]);\n"
    @"        if (k == 2) foot = s;\n"
    @"        if (far < least) { least = far; start = float4(s, l); }\n"
    @"    }\n"
    @"    x[t] = good ? length(p - body) : 1e9f;\n"
    @"    float size_of = middle(x, res, 0, t, x[t]);\n"
    @"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    @"    if (!t) {\n"
    @"        for (int i = 0; i < 3; i++) { f.turn_of[i] = start.w * cam_turn[i]; f.turn_of[i][i] += 1 - start.w; }\n"
    @"        f.shift_of = start.xyz;\n"
    @"        f.wide = clamp(1.5f * least, 1.5f, 24.0f);\n"
    @"    }\n"
    @"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    @"    if (least > 1) fit(f, part, sum, body, p, to, b, good, eye, a, t, lane, row, rows);\n"
    @"    // For fo_sun: moving less than this the car's own turn is a guess, good enough for the car but not for what follows from it.\n"
    @"    if (!t) found[LAG].w = smoothstep(1.0f, 2.0f, least);\n"
    @"    float3 there = moved(f, p);\n"
    @"    float far = length(on_picture(there / eye, a) - b);\n"
    @"    off[t] = float4(p, !good ? -1 : far < 2 ? 1 : 0);\n"
    @"    turned[t] = float4(there - f.shift_of - p, z);\n"
    @"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    @"    if (t) return;\n"
    @"    int fits = 0, all_of = 0;\n"
    @"    float3 car = 0, way = 0;\n"
    @"    for (int i = 0; i < 256; i++) { all_of += off[i].w >= 0; if (off[i].w > 0) { fits++; car += off[i].xyz; way += turned[i].xyz; } }\n"
    @"    if (all_of >= 12 && size_of >= 12) out[9].z = 1; // too large for someone on foot, whatever it is\n"
    @"    // On foot (fg_ride finds no car): arms and legs go their own ways and no one turn fits them. The shadow goes over the\n"
    @"    // ground with the player and does not turn with them: the camera's own turn, about the player.\n"
    @"    bool walks = found[0].z < 0 || found[LOST].x > 0;\n"
    @"    if (all_of >= 12) {\n"
    @"        // Seen from above fg_ride takes someone on foot for a car. How far the player went over the ground tells, in near planes,\n"
    @"        float4 o = float4(body / eye, 1);\n"
    @"        float3 stood = float3(dot(cam[0], o), dot(cam[1], o), dot(cam[2], o)) * eye, went = float3(dot(cam_turn[0], body), dot(cam_turn[1], body), dot(cam_turn[2], body)) + foot;\n"
    @"        float over = length(stood - went);\n"
    @"        if (!walks) walks = fits < 0.85f * all_of && over < 4.0f; // and a car moves as one piece\n"
    @"        // A palm right before the camera hides half of the car, and what is left of it is no larger than someone on foot.\n"
    @"        else if (fits > 0.97f * all_of && (size_of > 9 || over > 7)) walks = false;\n"
    @"    }\n"
    @"    if (walks) walks = size_of < 12; // near planes: in the title 6 to 9 for a person, 18 to 23 for a car\n"
    @"    // In a single frame all of someone running can happen to go one way, and nobody is in a car for one frame.\n"
    @"    bool held = false;\n"
    @"    if (all_of >= 12) {\n"
    @"        found[WHO].z = walks ? 1 : 2;\n"
    @"        held = !walks && size_of < 12 && found[WHO].x == 1 && found[WHO].w == 1;\n"
    @"        if (held) walks = true;\n"
    @"    }\n"
    @"    if (walks) {\n"
    @"        if (all_of < 12) return;\n"
    @"        for (int i = 0; i < 3; i++) f.turn_of[i] = cam_turn[i];\n"
    @"        f.shift_of = foot;\n"
    @"    } else if (fits < 20 || fits * 2 < all_of) return;\n"
    @"    car /= max(fits, 1); way /= max(fits, 1);\n"
    @"    float reach = 0, swings = 0;\n"
    @"    for (int i = 0; i < 256; i++) if (off[i].w > 0) { reach += length(off[i].xyz - car) / fits; swings += length(turned[i].xyz - way) / turned[i].w * a.in_size.y / fits; }\n"
    @"    // Back as `space` has it.\n"
    @"    float3 m[3] = { f.turn_of[0] / float3(1, 1, eye.x), f.turn_of[1] / float3(1, 1, eye.x), f.turn_of[2] * eye }, shift_of = f.shift_of / eye;\n"
    @"    body /= eye; car /= eye;\n"
    @"    for (int k = 0; k < 2; k++) { // the way back of the whole step, then of the part after the time between\n"
    @"        float3 n[3], s = shift_of * (k ? 1 - a.t : 1);\n"
    @"        for (int i = 0; i < 3; i++) { n[i] = m[i] * (k ? 1 - a.t : 1); if (k) n[i][i] += a.t; else out[i] = float4(n[i], s[i]); }\n"
    @"        float3 c0 = cross(n[1], n[2]), c1 = cross(n[2], n[0]), c2 = cross(n[0], n[1]);\n"
    @"        float det = dot(n[0], c0);\n"
    @"        for (int i = 0; i < 3; i++) { float3 r = float3(c0[i], c1[i], c2[i]) / det; out[3 + 3 * k + i] = float4(r, -dot(r, s)); }\n"
    @"    }\n"
    @"    // out[9]: x it holds, y 2 on foot: then for the shadow on the ground alone.\n"
    @"    out[10] = walks ? float4(body, 0.7f * body.z) : float4(car, 2.2f * reach);\n"
    @"    // Below a pixel of turn over the car one motion for all of it (fg_ride) does as well.\n"
    @"    out[9] = float4(walks || swings > 1 || found[0].z < 0, walks ? 2 : start.w, swings, held ? min(0.8f, float(fits) / all_of) : float(fits) / all_of);\n"
    @"}\n"
    @"// Every place takes the motion of the nearest thing about it, and its distance as log2 of near planes (20: the sky).\n"
    @"kernel void fc_prep(\n"
    @"    texture2d<float, access::read> mv [[texture(3)]],\n"
    @"    texture2d<float, access::read> depth [[texture(4)]],\n"
    @"    texture2d<float, access::write> A [[texture(8)]],\n"
    @"    constant Args &a [[buffer(0)]],\n"
    @"    uint2 g [[thread_position_in_grid]])\n"
    @"{\n"
    @"    int2 top = int2(a.in_size) - 1, at = int2(g);\n"
    @"    float best = -1;\n"
    @"    for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {\n"
    @"        int2 q = clamp(int2(g) + int2(x, y), int2(0), top);\n"
    @"        float d = depth.read(uint2(q)).x;\n"
    @"        d = isfinite(d) ? saturate(a.edge ? d : 1 - d) : 0; // edge: the depth is reversed\n"
    @"        if (all(q == int2(g))) { if (d * 1.02f >= best) { best = d; at = q; } }\n"
    @"        else if (d > best * 1.02f) { best = d; at = q; }\n"
    @"    }\n"
    @"    float2 v = mv.read(uint2(at)).xy * a.mv_scale;\n"
    @"    if (!all(isfinite(v)) || any(fabs(v) >= a.in_size)) v = 0;\n"
    @"    A.write(float4(v, min(-log2(max(best, 1e-6f)), 20.0f), 0), g);\n"
    @"}\n"
    @"";

enum { FC_PREP, FC_LOST, FC_CAM, FC_CAR, FC_COUNT };
static id<MTLComputePipelineState> fg_car_pso[FC_COUNT];
static BOOL fg_car_failed;

// All four or none. Without them the settle step makes its pictures as before.
static BOOL fg_car_compile(id<MTLDevice> d)
{
    if (fg_car_failed) return NO;
    if (fg_car_pso[FC_CAR]) return YES;
    NSError *e = nil;
    MTLCompileOptions *opts = [MTLCompileOptions new];
    opts.mathMode = MTLMathModeSafe;
    id<MTLLibrary> lib = [d newLibraryWithSource:FG_CAR_SOURCE options:opts error:&e];
    NSString *names[FC_COUNT] = { @"fc_prep", @"fo_lost", @"fo_cam", @"fo_car" };
    for (int i = 0; i < FC_COUNT; i++) {
        id<MTLFunction> f = [lib newFunctionWithName:names[i]];
        fg_car_pso[i] = f ? [d newComputePipelineStateWithFunction:f error:&e] : nil;
        if (!fg_car_pso[i] || (i != FC_PREP && fg_car_pso[i].maxTotalThreadsPerThreadgroup < 256)) {
            fprintf(stderr, "hayt_metal: FG car and camera jumps unavailable: %s\n", e.localizedDescription.UTF8String ?: "shape");
            for (int k = 0; k <= i; k++) fg_car_pso[k] = nil;
            fg_car_failed = YES;
            return NO;
        }
    }
    return YES;
}

static id<MTLTexture> fg_car_seen[2]; // the two rendered frames as the car passes want them (fg-car.h), under submit_lock
static id<MTLBuffer> fg_car_found; // what they say; bound to the settle step whether they ran or not
static BOOL fg_car_fresh; // it holds nothing yet
static void fg_car_release(void)
{
    for (int i = 0; i < 2; i++)
        if (fg_car_seen[i]) { defer_unresident(fg_car_seen[i]); fg_car_seen[i] = nil; }
    if (fg_car_found) { defer_unresident(fg_car_found); fg_car_found = nil; }
}

static BOOL fg_car_ready(id<MTLDevice> d, NSUInteger w, NSUInteger h)
{
    if (!fg_car_compile(d)) return NO;
    if (fg_car_found && fg_car_seen[0].width == w && fg_car_seen[0].height == h) return YES;
    fg_car_release();
    MTLTextureDescriptor *t = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float width:w height:h mipmapped:NO];
    t.storageMode = MTLStorageModePrivate;
    t.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    for (int i = 0; i < 2; i++) fg_car_seen[i] = [d newTextureWithDescriptor:t];
    fg_car_found = [d newBufferWithLength:FG_CAR_FOUND options:MTLResourceStorageModePrivate];
    if (!fg_car_seen[0] || !fg_car_seen[1] || !fg_car_found) { fg_car_release(); return NO; }
    make_resident(fg_car_seen[0]);
    make_resident(fg_car_seen[1]);
    make_resident(fg_car_found);
    residency_commit_dirty(NULL);
    fg_car_fresh = YES;
    return YES;
}

// Both rendered frames prepared, then: a camera jump and who is played (fo_lost), the camera's way (fo_cam), the turn and
// shift of what goes with the car (fo_car). Whoever binds the table after this binds all it uses again.
static void fg_car_encode(id<MTL4ComputeCommandEncoder> ce, id<MTL4ArgumentTable> at, u64 args, id<MTLTexture> depth, id<MTLTexture> mv,
                          id<MTLTexture> old_depth, id<MTLTexture> old_mv, id<MTLTexture> current, id<MTLTexture> previous) API_AVAILABLE(macos(26.0))
{
    void (^then)(void) = ^{
        [ce barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
    };
    const MTLSize group = MTLSizeMake(8, 8, 1), one = MTLSizeMake(1, 1, 1), all = MTLSizeMake(256, 1, 1);
    [at setAddress:args atIndex:0];
    [at setAddress:fg_car_found.gpuAddress atIndex:1];
    [ce setComputePipelineState:fg_car_pso[FC_PREP]];
    for (int i = 0; i < 2; i++) {
        [at setTexture:(i ? old_mv : mv).gpuResourceID atIndex:3];
        [at setTexture:(i ? old_depth : depth).gpuResourceID atIndex:4];
        [at setTexture:fg_car_seen[i].gpuResourceID atIndex:8];
        [ce dispatchThreads:MTLSizeMake(mv.width, mv.height, 1) threadsPerThreadgroup:group];
    }
    then();
    [at setTexture:previous.gpuResourceID atIndex:1];
    [at setTexture:current.gpuResourceID atIndex:2];
    [at setTexture:fg_car_seen[0].gpuResourceID atIndex:3];
    [at setTexture:fg_car_seen[0].gpuResourceID atIndex:5];
    [at setTexture:fg_car_seen[1].gpuResourceID atIndex:6];
    [at setTexture:fg_car_seen[1].gpuResourceID atIndex:7];
    for (NSUInteger m = 0; m < 3; m++) [ce setThreadgroupMemoryLength:256 * (m ? 4 : 8) atIndex:m];
    [ce setThreadgroupMemoryLength:48 atIndex:3];
    for (int k = FC_LOST; k < FC_COUNT; k++) {
        [ce setComputePipelineState:fg_car_pso[k]];
        [ce dispatchThreadgroups:one threadsPerThreadgroup:all];
        then();
    }
}
