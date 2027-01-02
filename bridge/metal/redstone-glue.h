// SPDX-License-Identifier: GPL-3.0-or-later
// The bridge's side of AMD's frame generation (redstone.h). Not a header: tools/macos/build-metal-bridge.sh compiles this one file as Objective-C++.
// It finds the camera and hands the wires over; redstone-net.h makes the picture.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "redstone.h"
#include "redstone-net.h"
#include "redstone-times.h"
#include "redstone-engine.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cstddef>
#include <cstring>
#include <dlfcn.h>
#include <memory>
#include <mutex>
#include <string>

namespace {

#define RS_CODE(...) #__VA_ARGS__
const char *const CAMERA =
#include "redstone-camera.h"
;
#undef RS_CODE

const char *const HEAD = "#include <metal_stdlib>\nusing namespace metal;\n";

const char *const PROGRAMS = R"METAL(
struct Take { uint w; uint h; float mv_sx; float mv_sy; float z_scale; float z_bias; };
static inline float raw(depth2d<float, access::read> d, uint2 at) { return d.read(at); }
static inline float raw(texture2d<float, access::read> d, uint2 at) { return d.read(at).x; }
static inline float distance_of(float z, constant Take &a) { return isfinite(z) ? saturate(z * a.z_scale + a.z_bias) : 0.0f; }
static inline bool left_out(float2 m, constant Take &a)
{
    const float2 px = m * float2(a.mv_sx, a.mv_sy);
    return !isfinite(px.x) || !isfinite(px.y) || abs(px.x) > float(a.w) || abs(px.y) > float(a.h);
}
// A motion vector the title left out becomes that of the nearest surface around it, every other one stays as it is.
template <typename D>
static inline void take(D d, texture2d<float, access::read> m, texture2d<float, access::write> to_d, texture2d<float, access::write> to_m,
                        constant Take &a, uint2 at)
{
    if (at.x >= a.w || at.y >= a.h) return;
    to_d.write(float4(distance_of(raw(d, at), a), 0, 0, 1), at);
    float2 v = m.read(at).xy;
    if (left_out(v, a)) {
        const int2 lo = max(int2(at) - 3, int2(0));
        const int2 hi = min(int2(at) + 3, int2(int(a.w), int(a.h)) - 1);
        float best = -1;
        v = 0;
        for (int y = lo.y; y <= hi.y; y++)
            for (int x = lo.x; x <= hi.x; x++) {
                const uint2 p = uint2(uint(x), uint(y));
                const float2 w = m.read(p).xy;
                if (left_out(w, a)) continue;
                const float z = distance_of(raw(d, p), a);
                if (z > best) { best = z; v = w; }
            }
    }
    to_m.write(float4(v * float2(a.mv_sx, a.mv_sy), 0, 1), at);
}
kernel void rs_take_depth(depth2d<float, access::read> d [[texture(0)]], texture2d<float, access::read> m [[texture(1)]],
    texture2d<float, access::write> to_d [[texture(2)]], texture2d<float, access::write> to_m [[texture(3)]],
    constant Take &a [[buffer(0)]], uint2 at [[thread_position_in_grid]]) { take(d, m, to_d, to_m, a, at); }
kernel void rs_take_r32f(texture2d<float, access::read> d [[texture(0)]], texture2d<float, access::read> m [[texture(1)]],
    texture2d<float, access::write> to_d [[texture(2)]], texture2d<float, access::write> to_m [[texture(3)]],
    constant Take &a [[buffer(0)]], uint2 at [[thread_position_in_grid]]) { take(d, m, to_d, to_m, a, at); }

struct View { float tx; float ty; float Tx; float Ty; float pixels; uint fresh; uint w; uint h; };
// The first 208 bytes are read by the steps (redstone-net.h): from the picture before to this one, from the picture before to the one before that, the size shown, and `last`.
struct State { float to_current[16]; float to_older[16]; uint shown[4]; float last[16]; float share; uint pictures; float cam_r[9]; float cam_t[3]; float scale; };

// One threadgroup finds the camera (redstone-camera.h). Every thread has its share of the points and of the guesses.
kernel void rs_camera(texture2d<float, access::read> depth [[texture(0)]], texture2d<float, access::read> motion [[texture(1)]],
    constant View &v [[buffer(0)]], device State &out [[buffer(1)]],
    threadgroup RsPoint *points [[threadgroup(0)]], threadgroup float *sums [[threadgroup(1)]], threadgroup RsPose *poses [[threadgroup(2)]],
    uint me [[thread_index_in_threadgroup]], uint3 size [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint group [[simdgroup_index_in_threadgroup]], uint groups [[simdgroups_per_threadgroup]])
{
    const uint crew = size.x;
    if (v.fresh != 0) {
        if (me == 0) {
            for (int i = 0; i < 16; i++) out.to_current[i] = out.to_older[i] = out.last[i] = i % 5 == 0 ? 1.0f : 0.0f;
            out.share = 0;
        }
        return;
    }
    const float2 part = float2(2, -2) / float2(float(v.w), float(v.h));
    float squares = 0;
    float here = 0;
    for (uint i = me; i < uint(RS_POINTS); i += crew) {
        const uint2 at = uint2((2 * (i % uint(RS_COLUMNS)) + 1) * v.w / uint(2 * RS_COLUMNS), (2 * (i / uint(RS_COLUMNS)) + 1) * v.h / uint(2 * RS_ROWS));
        const float2 now = (float2(at) + 0.5f) * part + float2(-1, 1);
        const float2 before = now + motion.read(at).xy * part;
        const float d = depth.read(at).x;
        RsPoint p;
        p.x = now.x * v.tx; p.y = now.y * v.ty; p.X = before.x * v.Tx; p.Y = before.y * v.Ty;
        p.d = isfinite(d) && isfinite(p.X) && isfinite(p.Y) ? max(d, 0.0f) : -1.0f;
        if (p.d >= 0) { squares += p.d * p.d; here += 1; }
        points[i] = p;
    }
    squares = simd_sum(squares);
    here = simd_sum(here);
    if (lane == 0) { sums[group * 2] = squares; sums[group * 2 + 1] = here; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    squares = 0;
    here = 0;
    for (uint g = 0; g < groups; g++) { squares += sums[g * 2]; here += sums[g * 2 + 1]; }
    const float scale = 1 / sqrt(max(squares / max(here, 1.0f), 1e-12f));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Its best guess of all this thread makes, then the best of its SIMD group, then of all.
    float best = -1;
    RsPose mine = rs_rest();
    for (uint g = me; g < uint(RS_GUESSES); g += crew) {
        RsPoint three[3];
        for (int k = 0; k < 3; k++) { three[k] = points[rs_pick(int(g), k)]; if (three[k].d >= 0) three[k].d *= scale; }
        RsPose guess;
        if (!rs_guess(three, guess)) continue;
        float agree = 0;
        for (int i = 0; i < RS_POINTS / 4; i++) {
            RsPoint p = points[i * 4 + ((i >> 3) & 3)];
            if (p.d < 0) continue;
            p.d *= scale;
            agree += rs_agrees(rs_off(guess, p, v.pixels));
        }
        if (agree > best) { best = agree; mine = guess; }
    }
    const float top = simd_max(best);
    const uint who = simd_min(best == top ? lane : 1000u);
    if (lane == who) { sums[group] = top; poses[group] = mine; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (me == 0) {
        uint first = 0;
        for (uint g = 1; g < groups; g++) if (sums[g] > sums[first]) first = g;
        const RsPose won = poses[first];
        poses[0] = won;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int round = 0; round < RS_ROUNDS; round++) {
        RsPose c = poses[0];
        float s[27];
        for (int k = 0; k < RS_SUMS; k++) s[k] = 0;
        for (uint i = me; i < uint(RS_POINTS); i += crew) {
            RsPoint p = points[i];
            if (p.d < 0) continue;
            p.d *= scale;
            rs_add(s, c, p, rs_weight(round, rs_off(c, p, v.pixels)));
        }
        for (int k = 0; k < RS_SUMS; k++) {
            const float whole = simd_sum(s[k]);
            if (lane == 0) sums[group * uint(RS_SUMS) + uint(k)] = whole;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (me == 0) {
            float z[6];
            for (int k = 0; k < RS_SUMS; k++) {
                s[k] = 0;
                for (uint g = 0; g < groups; g++) s[k] += sums[g * uint(RS_SUMS) + uint(k)];
            }
            if (rs_solve(s, z)) { rs_move(c, z); poses[0] = c; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const RsPose c = poses[0];
    float fit = 0;
    for (uint i = me; i < uint(RS_POINTS); i += crew) {
        RsPoint p = points[i];
        if (p.d < 0) continue;
        p.d *= scale;
        if (rs_off(c, p, v.pixels) < 1) fit += 1;
    }
    fit = simd_sum(fit);
    if (lane == 0) sums[group] = fit;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (me != 0) return;
    fit = 0;
    for (uint g = 0; g < groups; g++) fit += sums[g];
    const float share = fit / float(RS_POINTS);
    float there[16];
    float back[16];
    rs_matrix(c, scale, v.tx, v.ty, v.Tx, v.Ty, there);
    const RsPose home = rs_back(c);
    rs_matrix(home, scale, v.Tx, v.Ty, v.tx, v.ty, back);
    bool good = share >= 0.3f;
    for (int i = 0; i < 16; i++) good = good && isfinite(there[i]) && isfinite(back[i]);
    // Not found: a camera at rest. The network then goes by the motion vectors, wherever the two differ.
    for (int i = 0; i < 16; i++) {
        const float still = i % 5 == 0 ? 1.0f : 0.0f;
        out.to_older[i] = out.last[i];
        out.to_current[i] = good ? back[i] : still;
        out.last[i] = good ? there[i] : still;
    }
    out.share = share;
    out.pictures += 1;
    for (int i = 0; i < 9; i++) out.cam_r[i] = c.r[i];
    for (int i = 0; i < 3; i++) out.cam_t[i] = c.t[i];
    out.scale = scale;
}

struct Wires { uint groups[3]; uint count; uint2 at[1]; };
struct Reach { float z_scale; float z_bias; float over_x; float over_y; uint w; uint h; };
// Whole wires (redstone.h) in our depth and motion. They stand still in the world, so they move by the camera just found; without one they stay out.
kernel void rs_wires(texture2d<float, access::write> depth [[texture(0)]], texture2d<float, access::write> motion [[texture(1)]],
    const device Wires &wires [[buffer(0)]], const device State &camera [[buffer(1)]], constant Reach &r [[buffer(2)]], uint i [[thread_position_in_grid]])
{
    if (i >= wires.count || camera.share < 0.3f) return;
    const uint2 wire = wires.at[i];
    const float2 size = float2(float(r.w), float(r.h));
    const float2 x = (float2(float(wire.x & 0xFFFFu), float(wire.x >> 16u)) + 0.5f) * float2(r.over_x, r.over_y);
    const float d = saturate(as_type<float>(wire.y) * r.z_scale + r.z_bias);
    if (!(d > 0) || any(x >= size)) return;
    const device float *T = camera.last;                  // from this picture to the one before
    const float2 n = x / size * float2(2, -2) + float2(-1, 1);
    const float w = T[3] * n.x + T[7] * n.y + T[11] * d + T[15];
    const float2 to = float2(T[0] * n.x + T[4] * n.y + T[8] * d + T[12], T[1] * n.x + T[5] * n.y + T[9] * d + T[13]) / w;
    const float2 m = (to - n) * float2(0.5f, -0.5f) * size;
    if (!isfinite(m.x) || !isfinite(m.y)) return;
    depth.write(float4(d, 0, 0, 1), uint2(x));
    motion.write(float4(m, 0, 1), uint2(x));
}
)METAL";

struct TakeArgs { uint32_t w, h; float mv_sx, mv_sy, z_scale, z_bias; };
static_assert(sizeof(TakeArgs) == sizeof(redstone_take), "the take program's arguments");
struct ViewArgs { float tx, ty, Tx, Ty, pixels; uint32_t fresh, w, h; };
struct ReachArgs { float z_scale, z_bias, over_x, over_y; uint32_t w, h; };
struct State { float to_current[16], to_older[16]; uint32_t shown[4]; float last[16], share; uint32_t pictures; float cam_r[9], cam_t[3], scale; };
static_assert(offsetof(State, last) == 144 && offsetof(State, share) == 208, "what the steps read of the camera");

constexpr float NEAR_PLANE = 0.1f;

// What makes the pictures of one size and format, gone when the last command buffer that uses it is done.
struct Config { MTLPixelFormat format; unsigned width, height, render_width, render_height; };
struct Pictures {
    RSNet *net = nullptr;
    Config config = {};
    __strong id<MTLBuffer> camera[2] = { nil, nil };
    __strong id<MTLBuffer> extrap_splat = nil;
    uint32_t extrap_gw = 0, extrap_gh = 0;
    int cam_turn = 0;
    float tx = 0, ty = 0;                        // half the view as the last picture had it
    std::atomic<int> timed{0};                   // 0 not asked, 1 compiling, 2 ready, 3 refused
    std::shared_ptr<rsnet::Times> times;         // pictures at arbitrary t in (0, 1)
    std::shared_ptr<rsengine::Engine> engine;    // ANE backend, released after RSNet
    double takes = 0;                            // paced time from Setup's test (s)
    ~Pictures() { rs_close(net); }
};

id<MTLDevice> gpu;
std::string folder;
__strong id<MTLComputePipelineState> take_program[2], camera_program, wires_program;
__strong id<MTLComputePipelineState> extrap_splat_program, extrap_warp_program;
std::atomic<int> extrap_programs{0};             // 0 not asked, 1 ready, 2 failed
std::atomic<int> programs{0};                    // 0 not asked for, 1 being made, 2 there, 3 not to be had

std::mutex lock;                                 // the five below, handed over by the thread that makes them
std::shared_ptr<Pictures> made;
Config wanted;
bool making = false, refused = false;
std::string reason, way;

std::atomic<float> share{0};

// What the plan has steps for (DISPLAYS in bridge/redstone/layout.py), rendered at any size from a third of it on.
bool makes(uint64_t w, uint64_t h, uint64_t in_w, uint64_t in_h)
{
    const bool shown = (w == 1920 && h == 1080) || (w == 2560 && h == 1440) || (w == 3840 && h == 2160)
        || (w == 1280 && h == 720) || (w == 1664 && h == 936)
        || (w == 1728 && h == 1080) || (w == 2304 && h == 1440) || (w == 2560 && h == 1600)
        || (w == 3440 && h == 1440);
    return shown && in_w <= w && in_h <= h && 3 * in_w >= w && 3 * in_h >= h;
}

bool same(const Config &a, const Config &b)
{
    return a.format == b.format && a.width == b.width && a.height == b.height && a.render_width == b.render_width && a.render_height == b.render_height;
}

void say(char *why, size_t room, const std::string &text) { if (why && room) snprintf(why, room, "%s", text.c_str()); }

void make_programs()
{
    int none = 0;
    if (!programs.compare_exchange_strong(none, 1)) return;
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^{
        @autoreleasepool {
            NSError *error = nil;
            MTLCompileOptions *options = [MTLCompileOptions new];
            options.mathMode = MTLMathModeSafe;  // it asks for numbers that are none
            id<MTLLibrary> library = [gpu newLibraryWithSource:[NSString stringWithFormat:@"%s%s%s", HEAD, CAMERA, PROGRAMS] options:options error:&error];
            NSString *const names[4] = { @"rs_take_depth", @"rs_take_r32f", @"rs_camera", @"rs_wires" };
            id<MTLComputePipelineState> all[4] = { nil, nil, nil, nil };
            for (int i = 0; i < 4 && library; i++) {
                id<MTLFunction> function = [library newFunctionWithName:names[i]];
                if (function) all[i] = [gpu newComputePipelineStateWithFunction:function error:&error];
            }
            const bool good = all[0] && all[1] && all[2] && all[3];
            if (!good) fprintf(stderr, "hayt_metal: Redstone's own programs were not made: %s\n", error.localizedDescription.UTF8String ?: "?");
            take_program[0] = all[0]; take_program[1] = all[1]; camera_program = all[2]; wires_program = all[3];
            programs.store(good ? 2 : 3, std::memory_order_release);
        }
    });
}

// Configured once from reserved[0] of hayt_bridge_config (no new env switch):
//   low byte: 2 = AMD Redstone (0/1 = MetalFX)
//   byte 1: math policy (0 = auto, 1 = m5, 2 = simd [M3/M4], 3 = simd32 [M1/M2])
std::atomic<uint64_t> g_mode{0};

const char *way_asked()
{
    switch ((g_mode.load(std::memory_order_relaxed) >> 8) & 0xffu) {
    case 1:
        // The neural-core kernels are Metal 4.1. Before macOS 27 an M5 takes the M3 and M4 way instead of none.
        if (@available(macOS 27.0, *)) return "m5";
        return "simd";
    case 2: return "simd";
    case 3: return "simd32";
    default: return nullptr;
    }
}
const char *way_said(const char *name)
{
    return !strcmp(name, "m5") ? "the chip's neural cores" : !strcmp(name, "simd32") ? "the way for M1 and M2" : "the way for M3 and M4";
}

std::string engine_binary(const char *name)
{
    Dl_info here;
    if (!dladdr(reinterpret_cast<const void *>(&redstone_asked), &here) || !here.dli_fname) return "";
    const std::string path = here.dli_fname;
    const size_t end = path.rfind('/');
    return end == std::string::npos ? "" : path.substr(0, end + 1) + name;
}
double tested_takes(const std::string &files)
{
    @autoreleasepool {
        NSData *data = [NSData dataWithContentsOfFile:@((files + "/redstone.json").c_str())];
        id all = data.length ? [NSJSONSerialization JSONObjectWithData:data options:0 error:nil] : nil;
        id tested = [all isKindOfClass:NSDictionary.class] ? all[@"tested"] : nil, ms = [tested isKindOfClass:NSDictionary.class] ? tested[@"paced"] : nil;
        return [ms isKindOfClass:NSNumber.class] && [ms doubleValue] > 0 ? [ms doubleValue] * 1e-3 : 0;
    }
}
bool clean_vetoes_neural()
{
    const char *e = getenv("HAYT_REDSTONE_CLEAN");
    return e && !strcmp(e, "1");
}
void open_engine(Pictures &with)
{
    const auto began = std::chrono::steady_clock::now();
    const std::string size = std::to_string(with.config.width) + "x" + std::to_string(with.config.height), files = folder + "/neural/" + size;
    const bool use_worker = redstone_neural_asked() == 3;
    const std::string bin = engine_binary(use_worker ? "redstone-ane-worker" : "redstone-engine.dylib");
    std::string why;
    with.engine = rsengine::opened(bin.c_str(), files.c_str(), with.config.width, with.config.height, false, 30, why, use_worker);
    if (with.engine) {
        RSSurface surfaces[rsnet::SURFACES];
        for (int i = 0; i < rsnet::SURFACES; i++) surfaces[i].surface = with.engine->surface(i, surfaces[i].w, surfaces[i].h);
        char wrong[400] = "";
        if (!rs_neural_open(with.net, @(folder.c_str()), @(files.c_str()), surfaces, wrong, sizeof wrong)) { why = wrong[0] ? wrong : "no reason given"; with.engine = nullptr; }
        else if (clean_vetoes_neural() && !rs_neural_has_clean(with.net)) {
            why = "HAYT_REDSTONE_CLEAN=1 requires zero-scratch rs_clean_other_neural in neural.metal";
            with.engine = nullptr;
        }
        else if (rs_neural_dormant_gpu(with.net, true)) {
            fprintf(stderr, "hayt_metal: AMD Redstone GPU fallback memory marked dormant (zero-scratch ANE active, clean=%s)\n",
                    rs_neural_has_clean(with.net) ? "yes" : "no");
        }
        with.takes = tested_takes(files);
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - began).count();
    if (rs_neural(with.net)) fprintf(stderr, "hayt_metal: AMD Redstone's networks for %s are on the Neural Engine, opened in %.0f ms\n", size.c_str(), ms);
    else fprintf(stderr, "hayt_metal: AMD Redstone's networks for %s stay on the graphics chip: %s\n", size.c_str(), why.c_str());
}

} // namespace

extern "C" void redstone_configure(uint64_t mode)
{
    g_mode.store(mode, std::memory_order_relaxed);
}

extern "C" int redstone_asked(void)
{
    return (g_mode.load(std::memory_order_relaxed) & 0xffu) == 2u;
}

extern "C" int redstone_adaptive(void)
{
    const uint64_t mode = g_mode.load(std::memory_order_relaxed);
    const unsigned packed = unsigned((mode >> 16) & 0xffu);
    if (packed == 5u) return 1;
    if (packed >= 2u && packed <= 4u) return 0;
    const char *env = getenv("HAYT_FG_MULTIPLIER");
    return env && strcasecmp(env, "auto") == 0;
}

extern "C" int redstone_multiplier(void)
{
    const uint64_t mode = g_mode.load(std::memory_order_relaxed);
    const unsigned packed = unsigned((mode >> 16) & 0xffu);
    if (packed == 5u) return 4;
    if (packed == 3u || packed == 4u) return int(packed);
    if (packed == 2u) return 2;
    const char *env = getenv("HAYT_FG_MULTIPLIER");
    if (env && strcasecmp(env, "auto") == 0) return 4;
    if (env && (env[0] == '3' || env[0] == '4') && (env[1] == '\0' || env[1] == 'x' || env[1] == 'X'))
        return env[0] - '0';
    return 2;
}

extern "C" int redstone_pacing_enabled(void)
{
    const uint64_t mode = g_mode.load(std::memory_order_relaxed);
    const unsigned packed = unsigned((mode >> 24) & 0xffu);
    if (packed == 1u) return 1;
    if (packed == 2u) return 0;
    const char *env = getenv("HAYT_FG_PACING");
    if (env && (!strcmp(env, "0") || !strcasecmp(env, "off") || !strcasecmp(env, "false") || !strcasecmp(env, "old")))
        return 0;
    return 1;
}

extern "C" int redstone_neural_asked(void)
{
    const int cfg = int((g_mode.load(std::memory_order_relaxed) >> 32) & 0xffu);
    if (cfg > 0) return cfg;
    const char *e = getenv("HAYT_REDSTONE_NEURAL");
    if (!e || !e[0] || !strcmp(e, "0") || !strcasecmp(e, "off")) return 0;
    if (!strcmp(e, "1") || !strcasecmp(e, "on") || !strcasecmp(e, "true")) return 1;
    if (!strcmp(e, "2") || !strcasecmp(e, "force")) return 2;
    if (!strcmp(e, "3") || !strcasecmp(e, "worker")) return 3;
    return 0;
}

extern "C" int redstone_there(id<MTLDevice> device, char *why, size_t room)
{
    gpu = device;
    const char *override_root = getenv("HAYT_REDSTONE_ROOT");
    std::string root;
    if (override_root && override_root[0] == '/') {
        root = override_root;
    } else {
        const char *home = getenv("HOME");
        if (!home || home[0] != '/') { say(why, room, "HOME is unset; cannot locate AMD Redstone folder"); return 0; }
        root = std::string(home) + "/Library/Application Support/Hayt/redstone";
    }
    if (![device supportsFamily:MTLGPUFamilyApple7]) { say(why, room, "AMD Redstone needs an Apple graphics chip"); return 0; }
    for (const char *file : { "redstone.json", "plan.json" }) {      // the rest is read and checked when the pictures are made ready
        const std::string path = root + "/" + file;
        if (FILE *f = fopen(path.c_str(), "rb")) { fclose(f); continue; }
        say(why, room, std::string("AMD Redstone's file ") + file + " is not there or cannot be read (run sh bridge/redstone/install.sh)");
        return 0;
    }
    folder = root;
    return 1;
}

extern "C" id<MTLComputePipelineState> redstone_take_program(int depth_is_r32f)
{
    make_programs();
    return programs.load(std::memory_order_acquire) == 2 ? take_program[depth_is_r32f ? 1 : 0] : nil;
}

// Of a title's depth z: near / distance is z (1 - near / far) + near / far where the far plane is 0, and 1 - z (1 - near / far) where it is 1.
extern "C" struct redstone_take redstone_take_args(uint32_t w, uint32_t h, float mv_sx, float mv_sy, float near_plane, float far_plane, int reversed)
{
    const float n = std::isfinite(near_plane) && near_plane > 0 ? near_plane : NEAR_PLANE;
    const float beyond = std::isfinite(far_plane) && far_plane > n ? n / far_plane : 0;
    const float unit = NEAR_PLANE / n;
    redstone_take a = { w, h, mv_sx, mv_sy, 0, 0 };
    a.z_scale = (reversed ? 1 : -1) * (1 - beyond) * unit;
    a.z_bias = (reversed ? beyond : 1) * unit;
    return a;
}

extern "C" int redstone_ready(MTLPixelFormat format, uint64_t w, uint64_t h, uint64_t in_w, uint64_t in_h, char *why, size_t room)
{
    make_programs();
    if (programs.load(std::memory_order_acquire) == 3) { say(why, room, "AMD Redstone's own programs were not made (see the line before)"); return -1; }
    if (!makes(w, h, in_w, in_h)) {
        char no[256];
        snprintf(no, sizeof no,
                 "AMD Redstone supports 1280x720, 1664x936, 1728x1080, 1920x1080, 2304x1440, 2560x1440, 2560x1600, 3440x1440, and 3840x2160 from 1/3x render size up, not %ux%u out of %ux%u",
                 unsigned(w), unsigned(h), unsigned(in_w), unsigned(in_h));
        say(why, room, no);
        return -1;
    }
    const Config c = { format, unsigned(w), unsigned(h), unsigned(in_w), unsigned(in_h) };
    std::lock_guard<std::mutex> hold(lock);
    if (made && same(made->config, c)) return programs.load(std::memory_order_acquire) == 2;
    if (making) return 0;
    if (refused && same(wanted, c)) { say(why, room, "AMD Redstone refused this picture: " + reason); return -1; }
    wanted = c;
    making = true;
    refused = false;
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^{
        @autoreleasepool {
            const auto began = std::chrono::steady_clock::now();
            char wrong[400] = "";
            auto fresh = std::make_shared<Pictures>();
            fresh->config = c;
            fresh->net = rs_open(gpu, @(folder.c_str()), c.format, { c.width, c.height, c.render_width, c.render_height }, way_asked(), wrong, sizeof wrong);
            fresh->camera[0] = [gpu newBufferWithLength:sizeof(State) options:MTLResourceStorageModeShared];
            fresh->camera[1] = [gpu newBufferWithLength:sizeof(State) options:MTLResourceStorageModeShared];
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - began).count();
            const bool good = fresh->net && fresh->camera[0] && fresh->camera[1];
            if (good && redstone_neural_asked()) open_engine(*fresh);
            const std::string how = good ? way_said(rs_way(fresh->net)) : "", error = wrong[0] ? wrong : "no memory";
            if (good) {
                for (int ci = 0; ci < 2; ci++) {
                    auto *state = static_cast<State *>(fresh->camera[ci].contents);
                    memset(state, 0, sizeof *state);
                    state->shown[0] = c.width; state->shown[1] = c.height;
                }
                fprintf(stderr, "hayt_metal: AMD Redstone %ux%u -> %ux%u made in the background in %.0f ms (%s)\n",
                        c.render_width, c.render_height, c.width, c.height, ms, how.c_str());
            } else fprintf(stderr, "hayt_metal: AMD Redstone %ux%u -> %ux%u refused after %.0f ms: %s\n",
                           c.render_width, c.render_height, c.width, c.height, ms, error.c_str());
            std::lock_guard<std::mutex> hold(lock);
            making = false;
            refused = !good;
            reason = error;
            if (good) { made = fresh; way = how; }
        }
    });
    return 0;
}

namespace {

struct Asked { RSInput in; RSFrame frame; float tx, ty; };
Asked prepare_asked(const std::shared_ptr<Pictures> &with, const struct redstone_picture *p)
{
    const Config &c = with->config;
    const float fov = std::isfinite(p->fov) && p->fov > 1 && p->fov < 179 ? p->fov * float(M_PI) / 180 : 1.0471975512f;
    const float ty = std::tan(fov / 2), tx = ty * float(c.render_width) / float(c.render_height);
    const bool fresh = p->reset || with->ty <= 0;
    const float Tx = fresh ? tx : with->tx, Ty = fresh ? ty : with->ty;
    const ViewArgs view = { tx, ty, Tx, Ty, float(c.render_height) / (2 * Ty), fresh ? 1u : 0u, c.render_width, c.render_height };

    // The depth of the last picture and the wires are for our own last step alone (1280x720 -> 1920x1080).
    const bool own = rs_own_last(with->net);
    static std::atomic<bool> told{false};
    if (p->depth_before && !own && !told.exchange(true))
        fprintf(stderr, "hayt_metal: custom last step is for 1280x720 -> 1920x1080 alone; %ux%u -> %ux%u keeps AMD's own last step\n",
                c.render_width, c.render_height, c.width, c.height);

    Asked a = { {}, rs_frame(), tx, ty };
    a.frame.near_plane = NEAR_PLANE;
    a.frame.fov_y = fov;
    a.frame.reset = fresh;
    RSInput &in = a.in;
    in.color = p->now;
    in.color_before = p->before;
    in.depth = p->depth;
    in.depth_before = own ? p->depth_before : nil;
    in.motion = p->motion;
    in.output = p->out;
    int cam_idx = with->cam_turn;
    id<MTLBuffer> camera = with->camera[cam_idx];
    in.camera = camera;
    in.fence = p->fence;
    id<MTLTexture> depth = p->depth, motion = p->motion;
    id<MTLBuffer> wires = fresh || !own ? nil : p->wires;
    const ReachArgs reach = { p->take.z_scale, p->take.z_bias, float(c.render_width) / float(c.width), float(c.render_height) / float(c.height), c.render_width, c.render_height };
    in.prelude = ^(id<MTLComputeCommandEncoder> e) {
        const NSUInteger wide = camera_program.threadExecutionWidth;
        const NSUInteger crew = std::max<NSUInteger>(std::min<NSUInteger>(256, camera_program.maxTotalThreadsPerThreadgroup) / wide, 1) * wide;
        [e setComputePipelineState:camera_program];
        [e setTexture:depth atIndex:0];
        [e setTexture:motion atIndex:1];
        [e setBytes:&view length:sizeof view atIndex:0];
        [e setBuffer:camera offset:0 atIndex:1];
        [e setThreadgroupMemoryLength:864 * 20 atIndex:0];
        [e setThreadgroupMemoryLength:((crew / wide) * 27 * 4 + 15) & ~15ul atIndex:1];
        [e setThreadgroupMemoryLength:(crew / wide) * 48 atIndex:2];
        [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(crew, 1, 1)];
        if (!wires) return;
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
        [e setComputePipelineState:wires_program];
        [e setTexture:depth atIndex:0];
        [e setTexture:motion atIndex:1];
        [e setBuffer:wires offset:0 atIndex:0];
        [e setBuffer:camera offset:0 atIndex:1];
        [e setBytes:&reach length:sizeof reach atIndex:2];
        [e dispatchThreadgroupsWithIndirectBuffer:wires indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    };
    return a;
}
void carry_camera_gpu(id<MTLCommandBuffer> commands, const std::shared_ptr<Pictures> &with,
                      id<MTLBuffer> dst_cam, bool fresh, id<MTLFence> fence)
{
    if (!rs_neural(with->net) || fresh || !commands || commands.status >= MTLCommandBufferStatusCommitted) return;
    id<MTLBuffer> src_cam = with->camera[!with->cam_turn];
    if (!src_cam || !dst_cam || src_cam == dst_cam) return;
    id<MTLBlitCommandEncoder> blit = [commands blitCommandEncoder];
    if (!blit) return;
    if (fence) [blit waitForFence:fence];
    [blit copyFromBuffer:src_cam sourceOffset:0 toBuffer:dst_cam destinationOffset:0 size:sizeof(State)];
    if (fence) [blit updateFence:fence];
    [blit endEncoding];
}
void finish_encoded(const std::shared_ptr<Pictures> with, const Asked &a, id<MTLCommandBuffer> commands)
{
    with->tx = a.tx;
    with->ty = a.ty;
    id<MTLBuffer> cam = a.in.camera;
    if (rs_neural(with->net)) with->cam_turn = !with->cam_turn;
    [commands addCompletedHandler:^(id<MTLCommandBuffer> done) {
        (void)with;
        if (done.status == MTLCommandBufferStatusCompleted) share.store(static_cast<const State *>(cam.contents)->share);
    }];
}
std::shared_ptr<Pictures> current_pictures()
{
    std::lock_guard<std::mutex> hold(lock);
    return programs.load(std::memory_order_acquire) == 2 ? made : nullptr;
}

} // namespace

extern "C" int redstone_make(id<MTLCommandBuffer> commands, const struct redstone_picture *p, char *why, size_t room)
{
    const std::shared_ptr<Pictures> with = current_pictures();
    if (!with) { say(why, room, "AMD Redstone was not ready"); return -1; }
    const Asked a = prepare_asked(with, p);
    carry_camera_gpu(commands, with, a.in.camera, a.frame.reset, p->fence);
    char wrong[300] = "";
    const int got = rs_encode(with->net, commands, &a.in, &a.frame, wrong, sizeof wrong);
    if (got < 0) { say(why, room, std::string("AMD Redstone refused a picture: ") + wrong); return -1; }
    finish_encoded(with, a, commands);
    return got;
}

extern "C" int redstone_times_ready(MTLPixelFormat format, uint64_t w, uint64_t h)
{
    std::shared_ptr<Pictures> with;
    { std::lock_guard<std::mutex> hold(lock); with = made; }
    if (!with || with->config.format != format || with->config.width != w || with->config.height != h) return 0;
    int is = 0;
    if (!with->timed.compare_exchange_strong(is, 1)) return is == 2 ? 1 : is == 3 ? -1 : 0;
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^{
        @autoreleasepool {
            const auto began = std::chrono::steady_clock::now();
            std::string wrong;
            with->times = rsnet::times_open(with->net, wrong);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - began).count();
            if (with->times)
                fprintf(stderr, "hayt_metal: AMD Redstone multi-frame synthesis ready for %ux%u in %.0f ms\n",
                        with->config.width, with->config.height, ms);
            else
                fprintf(stderr, "hayt_metal: AMD Redstone multi-frame synthesis unavailable: %s\n", wrong.c_str());
            with->timed.store(with->times ? 2 : 3, std::memory_order_release);
        }
    });
    return 0;
}

extern "C" int redstone_times_ex(id<MTLCommandBuffer> commands, float t, id<MTLTexture> before, id<MTLTexture> now,
                                 id<MTLTexture> middle, id<MTLTexture> out, id<MTLFence> fence, int from_neural, char *why, size_t room)
{
    std::shared_ptr<Pictures> with;
    { std::lock_guard<std::mutex> hold(lock); with = made; }
    if (!with || with->timed.load(std::memory_order_acquire) != 2) { say(why, room, "multi-frame synthesis is not ready"); return 0; }
    const char *wrong = "";
    if (!rsnet::times_put(with->net, *with->times, commands, t, before, now, middle, out, fence, wrong, from_neural != 0)) {
        say(why, room, wrong);
        return 0;
    }
    [commands addCompletedHandler:^(id<MTLCommandBuffer>) { (void)with; }];
    return 1;
}

extern "C" int redstone_times(id<MTLCommandBuffer> commands, float t, id<MTLTexture> before, id<MTLTexture> now,
                              id<MTLTexture> middle, id<MTLTexture> out, id<MTLFence> fence, char *why, size_t room)
{
    return redstone_times_ex(commands, t, before, now, middle, out, fence, 0, why, room);
}

namespace {
const char *const EXTRAP_SRC = R"METAL(
struct ExtrapArgs { uint rw; uint rh; uint gw; uint gh; uint w; uint h; float tx; float ty; float t_extra; uint pad; };
struct StateEx { float to_current[16]; float to_older[16]; uint shown[4]; float last[16]; float share; uint pictures; float cam_r[9]; float cam_t[3]; float scale; };
constexpr sampler ex_soft(coord::normalized, address::clamp_to_edge, filter::linear);

kernel void rs_extrap_splat(texture2d<float, access::read> depth [[texture(0)]],
                            texture2d<float, access::read> motion [[texture(1)]],
                            device const StateEx &st [[buffer(0)]],
                            device atomic_ulong *splat [[buffer(1)]],
                            constant ExtrapArgs &a [[buffer(2)]],
                            uint2 at [[thread_position_in_grid]])
{
    if (at.x >= a.rw || at.y >= a.rh) return;
    const float2 rsize = float2(float(a.rw), float(a.rh));
    const float2 uv = (float2(at) + 0.5f) / rsize;
    const float d = max(depth.read(at).x, 0.0f);
    const float2 m_px = motion.read(at).xy;
    float2 v_fwd = -m_px * (a.t_extra / rsize);
    if (st.share >= 0.3f && st.scale > 0.0f && d > 0.0f) {
        RsPose c;
        for (int i = 0; i < 9; i++) c.r[i] = st.cam_r[i];
        for (int i = 0; i < 3; i++) c.t[i] = st.cam_t[i];
        const RsPose ext = rs_extrap_pose(c, a.t_extra);
        float M[16];
        rs_matrix(ext, st.scale, a.tx, a.ty, a.tx, a.ty, M);
        const float2 ndc = uv * float2(2.0f, -2.0f) + float2(-1.0f, 1.0f);
        const float w = M[3] * ndc.x + M[7] * ndc.y + M[11] * d + M[15];
        if (w > 1e-4f) {
            const float2 to_ndc = float2(M[0] * ndc.x + M[4] * ndc.y + M[8] * d + M[12],
                                         M[1] * ndc.x + M[5] * ndc.y + M[9] * d + M[13]) / w;
            const float2 v_cam = (to_ndc - ndc) * float2(0.5f, -0.5f);
            if (isfinite(v_cam.x) && isfinite(v_cam.y)) {
                const float2 diff_px = (v_fwd - v_cam) * rsize;
                if (dot(diff_px, diff_px) <= 6.25f) v_fwd = v_cam;
            }
        }
    }
    if (!isfinite(v_fwd.x) || !isfinite(v_fwd.y)) return;
    const float2 dst_uv = uv + v_fwd;
    if (any(dst_uv < 0.0f) || any(dst_uv >= 1.0f)) return;
    const uint2 q = min(uint2(dst_uv * float2(float(a.gw), float(a.gh))), uint2(a.gw - 1u, a.gh - 1u));
    const ulong key = ulong(as_type<uint>(d) + 1u);
    const ulong payload = ulong(as_type<uint>(half2(v_fwd)));
    const ulong packed = (key << 32) | payload;
    atomic_max_explicit(&splat[q.y * a.gw + q.x], packed, memory_order_relaxed);
}

kernel void rs_extrap_warp(texture2d<half> now [[texture(0)]],
                           texture2d<half, access::write> out [[texture(1)]],
                           device const ulong *splat [[buffer(0)]],
                           constant ExtrapArgs &a [[buffer(1)]],
                           uint2 p [[thread_position_in_grid]])
{
    if (p.x >= a.w || p.y >= a.h) return;
    const float2 size = float2(float(a.w), float(a.h));
    const float2 gsize = float2(float(a.gw), float(a.gh));
    const float2 uv = (float2(p) + 0.5f) / size;
    const int2 c = clamp(int2(uv * gsize), int2(0), int2(int(a.gw) - 1, int(a.gh) - 1));
    ulong best = 0u;
    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            const int2 q = clamp(c + int2(dx, dy), int2(0), int2(int(a.gw) - 1, int(a.gh) - 1));
            const ulong v = splat[uint(q.y) * a.gw + uint(q.x)];
            if ((v >> 32) > (best >> 32)) best = v;
        }
    }
    if (best == 0u) {
        // Disoccluded hole: fill using farthest background neighbor velocity.
        uint far_key = 0xFFFFFFFFu;
        for (int r = 2; r <= 8 && far_key == 0xFFFFFFFFu; r *= 2) {
            for (int k = 0; k < 8; k++) {
                const int ox = (k == 0 || k == 4 || k == 5) ? r : (k == 1 || k == 6 || k == 7) ? -r : 0;
                const int oy = (k == 2 || k == 4 || k == 6) ? r : (k == 3 || k == 5 || k == 7) ? -r : 0;
                const int2 q = clamp(c + int2(ox, oy), int2(0), int2(int(a.gw) - 1, int(a.gh) - 1));
                const ulong v = splat[uint(q.y) * a.gw + uint(q.x)];
                const uint key = uint(v >> 32);
                if (key > 0u && key < far_key) { far_key = key; best = v; }
            }
        }
    }
    const float2 v_fwd = (best != 0u) ? float2(as_type<half2>(uint(best & 0xFFFFFFFFu))) : float2(0.0f);
    const float2 src_uv = clamp(uv - v_fwd, float2(0.0f), float2(1.0f));
    out.write(half4(now.sample(ex_soft, src_uv, level(0)).xyz, 1.0h), p);
}
)METAL";

bool ensure_extrap_programs(char *why, size_t room)
{
    int st = extrap_programs.load(std::memory_order_acquire);
    if (st == 1) return true;
    if (st == 2) { say(why, room, "6-DOF extrapolation shaders failed to compile"); return false; }
    std::lock_guard<std::mutex> hold(lock);
    st = extrap_programs.load(std::memory_order_relaxed);
    if (st != 0) return st == 1;
    std::string src = std::string(HEAD) + CAMERA + EXTRAP_SRC;
    NSError *err = nil;
    id<MTLLibrary> lib = [gpu newLibraryWithSource:@(src.c_str()) options:nil error:&err];
    id<MTLFunction> fs = lib ? [lib newFunctionWithName:@"rs_extrap_splat"] : nil;
    id<MTLFunction> fw = lib ? [lib newFunctionWithName:@"rs_extrap_warp"] : nil;
    extrap_splat_program = fs ? [gpu newComputePipelineStateWithFunction:fs error:&err] : nil;
    extrap_warp_program = fw ? [gpu newComputePipelineStateWithFunction:fw error:&err] : nil;
    if (!extrap_splat_program || !extrap_warp_program) {
        fprintf(stderr, "hayt_metal: 6-DOF extrapolation compile failed: %s\n",
                err.localizedDescription.UTF8String ?: "?");
        extrap_programs.store(2, std::memory_order_release);
        say(why, room, "6-DOF extrapolation shaders failed to compile");
        return false;
    }
    extrap_programs.store(1, std::memory_order_release);
    return true;
}
} // namespace

extern "C" int redstone_extrapolate(id<MTLCommandBuffer> commands, const struct redstone_picture *p, float t_extra, char *why, size_t room)
{
    const std::shared_ptr<Pictures> with = current_pictures();
    if (!with) { say(why, room, "AMD Redstone was not ready"); return -1; }
    if (!ensure_extrap_programs(why, room)) return -1;
    const Config &c = with->config;
    const uint32_t gw = (c.render_width + 2u) / 3u;
    const uint32_t gh = (c.render_height + 2u) / 3u;
    if (!with->extrap_splat || with->extrap_gw != gw || with->extrap_gh != gh) {
        with->extrap_splat = [gpu newBufferWithLength:size_t(gw) * size_t(gh) * sizeof(uint64_t)
                                              options:MTLResourceStorageModePrivate];
        with->extrap_gw = gw;
        with->extrap_gh = gh;
        if (!with->extrap_splat) { say(why, room, "6-DOF extrapolation buffer alloc failed"); return -1; }
    }
    const float fov = std::isfinite(p->fov) && p->fov > 1 && p->fov < 179 ? p->fov * float(M_PI) / 180 : 1.0471975512f;
    const float ty = std::tan(fov / 2), tx = ty * float(c.render_width) / float(c.render_height);
    const bool fresh = p->reset || with->ty <= 0;
    const float Tx = fresh ? tx : with->tx, Ty = fresh ? ty : with->ty;
    const ViewArgs view = { tx, ty, Tx, Ty, float(c.render_height) / (2 * Ty), fresh ? 1u : 0u, c.render_width, c.render_height };
    struct ExtrapArgs { uint32_t rw, rh, gw, gh, w, h; float tx, ty, t_extra; uint32_t pad; };
    const ExtrapArgs ex = { c.render_width, c.render_height, gw, gh, c.width, c.height, tx, ty, t_extra, 0u };
    id<MTLBuffer> camera = with->camera[with->cam_turn];
    id<MTLBuffer> splat = with->extrap_splat;

    id<MTLBlitCommandEncoder> blit = [commands blitCommandEncoder];
    if (p->fence) [blit waitForFence:p->fence];
    [blit fillBuffer:splat range:NSMakeRange(0, size_t(gw) * size_t(gh) * sizeof(uint64_t)) value:0];
    if (p->fence) [blit updateFence:p->fence];
    [blit endEncoding];

    id<MTLComputeCommandEncoder> enc = [commands computeCommandEncoder];
    if (p->fence) [enc waitForFence:p->fence];
    const NSUInteger wide = camera_program.threadExecutionWidth;
    const NSUInteger crew = std::max<NSUInteger>(std::min<NSUInteger>(256, camera_program.maxTotalThreadsPerThreadgroup) / wide, 1) * wide;
    [enc setComputePipelineState:camera_program];
    [enc setTexture:p->depth atIndex:0];
    [enc setTexture:p->motion atIndex:1];
    [enc setBytes:&view length:sizeof view atIndex:0];
    [enc setBuffer:camera offset:0 atIndex:1];
    [enc setThreadgroupMemoryLength:864 * 20 atIndex:0];
    [enc setThreadgroupMemoryLength:((crew / wide) * 27 * 4 + 15) & ~15ul atIndex:1];
    [enc setThreadgroupMemoryLength:(crew / wide) * 48 atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(crew, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    [enc setComputePipelineState:extrap_splat_program];
    [enc setTexture:p->depth atIndex:0];
    [enc setTexture:p->motion atIndex:1];
    [enc setBuffer:camera offset:0 atIndex:0];
    [enc setBuffer:splat offset:0 atIndex:1];
    [enc setBytes:&ex length:sizeof ex atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((c.render_width + 7u) / 8u, (c.render_height + 7u) / 8u, 1)
        threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    [enc setComputePipelineState:extrap_warp_program];
    [enc setTexture:p->now atIndex:0];
    [enc setTexture:p->out atIndex:1];
    [enc setBuffer:splat offset:0 atIndex:0];
    [enc setBytes:&ex length:sizeof ex atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake((c.width + 7u) / 8u, (c.height + 7u) / 8u, 1)
        threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
    if (p->fence) [enc updateFence:p->fence];
    [enc endEncoding];

    with->tx = tx;
    with->ty = ty;
    [commands addCompletedHandler:^(id<MTLCommandBuffer> done) {
        (void)with;
        if (done.status == MTLCommandBufferStatusCompleted) share.store(static_cast<const State *>(camera.contents)->share);
    }];
    return fresh ? 0 : 1;
}

// ---- Over the Neural Engine ----
struct redstone_ahead {
    std::shared_ptr<Pictures> with;
    rsnet::Turn turn;
    // Hold snapshot handles alive until Act 2 completes or redstone_let_go runs.
    __strong id<MTLTexture> color = nil, color_before = nil, depth = nil, depth_before = nil, motion = nil;
    __strong id<MTLBuffer> camera = nil;
};

extern "C" int redstone_neural(void)
{
    if (!redstone_neural_asked()) return 0;
    const std::shared_ptr<Pictures> with = current_pictures();
    return with && rs_neural(with->net);
}
extern "C" double redstone_neural_takes(void)
{
    const std::shared_ptr<Pictures> with = current_pictures();
    return with ? with->takes : 0;
}
extern "C" int redstone_ahead(id<MTLCommandBuffer> commands, const struct redstone_picture *p, struct redstone_ahead **to, char *why, size_t room)
{
    *to = nullptr;
    const std::shared_ptr<Pictures> with = current_pictures();
    if (!with) { say(why, room, "AMD Redstone was not ready"); return -1; }
    const Asked a = prepare_asked(with, p);
    carry_camera_gpu(commands, with, a.in.camera, a.frame.reset, p->fence);
    rsnet::Turn turn;
    char wrong[300] = "";
    const int got = rs_act(with->net, 0, commands, &a.in, &a.frame, turn, wrong, sizeof wrong);
    if (got < 0) { say(why, room, std::string("AMD Redstone refused a picture: ") + wrong); return -1; }
    finish_encoded(with, a, commands);
    if (got > 0) *to = new struct redstone_ahead { with, std::move(turn), p->now, p->before, p->depth, p->depth_before, p->motion, a.in.camera };
    return got;
}
extern "C" int redstone_act(struct redstone_ahead *of, int act, id<MTLCommandBuffer> commands, id<MTLFence> fence, char *why, size_t room)
{
    char wrong[300] = "";
    of->turn.in.fence = fence;
    if (rs_act(of->with->net, act, commands, &of->turn.in, nullptr, of->turn, wrong, sizeof wrong) == 1) return 1;
    say(why, room, std::string("AMD Redstone refused an act: ") + wrong);
    return 0;
}
extern "C" int redstone_network(struct redstone_ahead *of, int which, char *why, size_t room)
{
    std::string wrong;
    if (which ? of->with->engine->second(wrong) : of->with->engine->first(wrong)) return 1;
    say(why, room, wrong);
    return 0;
}
extern "C" void redstone_let_go(struct redstone_ahead *of) { delete of; }

extern "C" float redstone_camera_share(void) { return share.load(); }

extern "C" const char *redstone_way(void)
{
    static char text[64];
    std::lock_guard<std::mutex> hold(lock);
    snprintf(text, sizeof text, "%s", way.c_str());
    return text;
}
