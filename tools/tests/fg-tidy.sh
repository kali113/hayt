#!/bin/sh
# The clean-ups of projected frames (HAYT_METALFX_FG_TIDY, tools/metal/fg-projection/projected.h) without a GPU and without title
# files: the programs' own text is compiled as C++ beside a small stand-in for Metal's library and run on drawn scenes whose
# middle picture is known. Correctness only: what a clean-up is for must get closer to the truth, and nothing else further from
# it. How it looks in the title is for a person to judge. Half floats count as floats here. On a Mac with macOS 26 the
# real programs follow (probe.m), at the sizes of Apple families 7 and 8.
set -eu
cd "$(dirname "$0")/../.."
tmp=$(mktemp -d "${TMPDIR:-/tmp}/hayt-tidy.XXXXXX")
trap 'rm -rf "$tmp"' EXIT

# The Objective-C string back to the text it holds, and what C++ spells differently: vectors made of parts, `h` numbers.
awk '/NSString \*code =/{on=1; next} on{print} on && /@"}\\n";$/{exit}' tools/metal/fg-projection/projected.h |
    perl -ne 'next if /metal_stdlib/ || /^\s*@"using namespace metal/; s/^\s*@"(.*)\\n";?.*$/$1/; s/\b((?:float|half|int|uint)[234])\(/mk<$1>(/g;
        s/(\d\.\d+)h/$1f/g; s/constexpr float2 way/const float2 way/; s/\[\[[a-z_]+(?:\(\d+\))?\]\]//g; print' > "$tmp/kernels.inc"
test "$(grep -c '^kernel void' "$tmp/kernels.inc")" = 4
# The size rule, and the scenes of probe.m.
sed -n '/^static BOOL fg_project_adaptive;/,/^}/p' tools/metal/fg-projection/projected.h > "$tmp/size.inc"
sed -n '/^\/\/ Each layer has an analytic world-space pattern/,/^static inline BOOL overlay/p' tools/metal/fg-projection/probe.m | sed '$d' > "$tmp/scenes.inc"

cat > "$tmp/metal.h" <<'CPP'
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>
#include <condition_variable>
#include <mutex>
#include <type_traits>
typedef uint32_t uint;
typedef float half;
#define V(T, n) typedef T T##n __attribute__((ext_vector_type(n)));
V(float, 2) V(float, 3) V(float, 4) V(half, 2) V(half, 3) V(half, 4) V(int, 2) V(int, 3) V(int, 4) V(uint, 2) V(uint, 3) V(uint, 4)
#undef V
template <class T> struct dim { static constexpr int n = 1; };
template <class T, int N> using ext = T __attribute__((ext_vector_type(N)));
template <class T, int N> struct dim<ext<T, N>> { static constexpr int n = N; };
template <class T> using part = std::remove_cv_t<std::remove_reference_t<decltype(std::declval<T &>()[0])>>;
template <class R> void put(R &r, int &at) { (void)r; (void)at; }
template <class R, class A, class... B> void put(R &r, int &at, A a, B... b)
{
    if constexpr (dim<A>::n == 1) r[at++] = (part<R>)a;
    else for (int i = 0; i < dim<A>::n; i++) r[at++] = (part<R>)a[i];
    put(r, at, b...);
}
template <class R, class A, class... B> R mk(A a, B... b)
{
    R r;
    if constexpr (!sizeof...(B) && dim<A>::n == 1) for (int i = 0; i < dim<R>::n; i++) r[i] = (part<R>)a;
    else { int at = 0; put(r, at, a, b...); if (at != dim<R>::n) abort(); }
    return r;
}
template <class A> auto item(A a, int i) { if constexpr (dim<A>::n == 1) return a; else return a[i]; }
#define EACH(name, F) template <class A> A name(A a) { if constexpr (dim<A>::n == 1) return F(a); else { A r; for (int i = 0; i < dim<A>::n; i++) r[i] = F(a[i]); return r; } }
EACH(abs, std::abs)
template <class A, class B> A max(A a, B b) { if constexpr (dim<A>::n == 1) return a < (A)b ? (A)b : a; else { A r; for (int i = 0; i < dim<A>::n; i++) r[i] = std::fmax(a[i], item(b, i)); return r; } }
template <class A, class B> A min(A a, B b) { if constexpr (dim<A>::n == 1) return (A)b < a ? (A)b : a; else { A r; for (int i = 0; i < dim<A>::n; i++) r[i] = std::fmin(a[i], item(b, i)); return r; } }
template <class A, class B, class C> A clamp(A a, B lo, C hi)
{
    if constexpr (dim<A>::n == 1) return a < (A)lo ? (A)lo : (A)hi < a ? (A)hi : a;
    else { for (int i = 0; i < dim<A>::n; i++) a[i] = clamp(a[i], (part<A>)item(lo, i), (part<A>)item(hi, i)); return a; }
}
inline float max3(float a, float b, float c) { return max(max(a, b), c); }
template <class A, class C> A mix(A a, A b, C t) { return a + (b - a) * t; }
inline float saturate(float a) { return clamp(a, 0.0f, 1.0f); }
inline float smoothstep(float a, float b, float x) { x = saturate((x - a) / (b - a)); return x * x * (3 - 2 * x); }
inline float fract(float a) { return a - std::floor(a); }
template <class A, class B> float dot(A a, B b) { float s = 0; for (int i = 0; i < dim<A>::n; i++) s += a[i] * item(b, i); return s; }
template <class A> float length(A a) { return std::sqrt(dot(a, a)); }
template <class A> A normalize(A a) { return a / length(a); }
template <class A> bool any(A a) { for (int i = 0; i < dim<A>::n; i++) if (a[i]) return true; return false; }
template <class A> bool all(A a) { for (int i = 0; i < dim<A>::n; i++) if (!a[i]) return false; return true; }
template <class A> auto isfinite(A a) { if constexpr (dim<A>::n == 1) return std::isfinite(a); else { ext<int, dim<A>::n> r; for (int i = 0; i < dim<A>::n; i++) r[i] = std::isfinite(a[i]); return r; } }
template <class R, class A> R as_type(A a) { R r; memcpy(&r, &a, sizeof r); return r; }
using std::sqrt; using std::log; using std::tan; using std::atan;
#define access metal_access // (unistd.h has one)
enum class access { read, write, sample };
enum class coord { pixel }; enum class filter { linear }; enum class address { clamp_to_edge };
struct sampler { constexpr sampler(coord, filter, address) {} };
template <class T, access> struct texture2d {
    float *d; int w, h;
    typedef ext<T, 4> P;
    uint get_width() const { return w; }
    uint get_height() const { return h; }
    P read(uint2 p) const { if (p.x >= (uint)w || p.y >= (uint)h) return mk<P>(0); P r; memcpy(&r, d + ((size_t)p.y * w + p.x) * 4, 16); return r; }
    void write(P v, uint2 p) const { if (p.x < (uint)w && p.y < (uint)h) memcpy(d + ((size_t)p.y * w + p.x) * 4, &v, 16); }
    P sample(sampler, float2 at) const
    {
        float x = at.x - 0.5f, y = at.y - 0.5f, fx = std::floor(x), fy = std::floor(y);
        auto g = [&](float a, float b) { return read(mk<uint2>(clamp(a, 0.0f, w - 1.0f), clamp(b, 0.0f, h - 1.0f))); };
        return mix(mix(g(fx, fy), g(fx + 1, fy), x - fx), mix(g(fx, fy + 1), g(fx + 1, fy + 1), x - fx), y - fy);
    }
};
typedef uint atomic_uint;
using std::memory_order_relaxed;
template <class M> void atomic_fetch_max_explicit(atomic_uint *p, uint v, M) { uint o = __atomic_load_n(p, __ATOMIC_RELAXED); while (o < v && !__atomic_compare_exchange_n(p, &o, v, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {} }
enum class mem_flags { mem_threadgroup };
struct Gate { std::mutex m; std::condition_variable c; int n = 0; unsigned round = 0; } inline group;
inline void threadgroup_barrier(mem_flags)
{
    std::unique_lock<std::mutex> l(group.m); unsigned r = group.round;
    if (++group.n == 128) { group.n = 0; group.round++; group.c.notify_all(); } else group.c.wait(l, [&] { return group.round != r; });
}
template <class F> void rows(int h, F f)
{
    int n = std::thread::hardware_concurrency(); if (n < 1) n = 4;
    std::vector<std::thread> t;
    for (int k = 0; k < n; k++) t.emplace_back([=] { for (int y = k; y < h; y += n) f(y); });
    for (auto &x : t) x.join();
}
#define kernel
#define device
#define constant const
#define threadgroup static
CPP

cat > "$tmp/kind.inc" <<'CPP'
namespace KIND {
#include "kernels.inc"
static void run(Frame &f)
{
    MotionParams a = { (uint)f.w, (uint)f.h, (uint)f.W, (uint)f.H, 1, 1, 1, f.history ? 1u : 0u, f.focal, 1 / f.focal, (float)(f.W * f.h) / (float)(f.H * f.w), f.shift };
    texture2d<float, access::read> z = { f.z.data(), f.w, f.h }, m = { f.m.data(), f.w, f.h }, oz = { f.oz.data(), f.w, f.h }, om = { f.om.data(), f.w, f.h };
    texture2d<half, access::sample> cur = { f.cur.data(), f.W, f.H }, old = { f.old.data(), f.W, f.H };
    texture2d<half, access::read> ui = { f.ui.data(), f.W, f.H };
    texture2d<half, access::write> out = { f.out.data(), f.W, f.H };
    if (!f.history) { oz = z; om = m; }
    std::vector<uint> mid((size_t)f.w * f.h * 2);
    float4 camera[2] = {};
    std::vector<std::thread> t;
    for (uint i = 0; i < 128; i++) t.emplace_back([&, i] {
#if FG_SUDDEN
        wmCamera(m, camera, om, a, i);
#else
        wmCamera(m, camera, a, i);
#endif
    });
    for (auto &x : t) x.join();
    rows(f.h, [&](int y) { for (int x = 0; x < f.w; x++) wmProject(z, m, oz, om, mid.data(), camera, a, mk<uint2>(x, y)); });
    rows(f.H, [&](int y) { for (int x = 0; x < f.W; x++) wmSynthesize(z, m, cur, old, ui, out, oz, om, mid.data(), camera, a, mk<uint2>(x, y)); });
}
}
#undef KIND
#undef FG_CRACKS
#undef FG_STAY
#undef FG_SUDDEN
#undef FG_CALM
#undef FG_EDGE
CPP

cat > "$tmp/test.cpp" <<'CPP'
#include "metal.h"
#include "size.h"
struct Frame { int w, h, W, H; bool history; float focal, shift; std::vector<float> z, m, oz, om, cur, old, ui, out; };
#define KIND none
#include "kind.inc"
#define KIND cracks
#define FG_CRACKS 1
#include "kind.inc"
#define KIND stay
#define FG_STAY 1
#include "kind.inc"
#define KIND sudden
#define FG_CRACKS 1 // (asked for with it: fg_tidy_macros)
#define FG_SUDDEN 1
#include "kind.inc"
#define KIND calm
#define FG_CALM 1
#include "kind.inc"
#define KIND edge
#define FG_EDGE 1
#include "kind.inc"
#define KIND whole
#define FG_CRACKS 1
#define FG_STAY 1
#define FG_SUDDEN 1
#define FG_CALM 1
#define FG_EDGE 1
#include "kind.inc"
enum { NONE, CRACKS, STAY, SUDDEN, CALM, EDGE, WHOLE, KINDS };
static void (*const run[])(Frame &) = { none::run, cracks::run, stay::run, sudden::run, calm::run, edge::run, whole::run };
static const char *const kind[] = { "none", "cracks", "stay", "sudden", "calm", "edge", "all" };
#undef kernel
#undef device
#undef constant
#undef threadgroup

// A place in a scene: its colour, its depth (nearer is larger) and how it got here since the picture before.
struct Point { float r, g, b, z, dx, dy; };
static float hash(int x, int y, int s) { uint n = (uint)x * 374761393u + (uint)y * 668265263u + (uint)s * 2147483647u; n = (n ^ (n >> 13)) * 1274126177u; return ((n ^ (n >> 16)) & 0xffff) / 65535.0f; }
static float cloth(float x, float y, int s) // smooth noise, 9 and 31 pixels wide
{
    float v = 0;
    for (int k = 0; k < 2; k++) { float d = k ? 31 : 9, a = std::floor(x / d), b = std::floor(y / d), u = x / d - a, w = y / d - b; int i = a, j = b;
        v += 0.5f * mix(mix(hash(i, j, s + k), hash(i + 1, j, s + k), u), mix(hash(i, j + 1, s + k), hash(i + 1, j + 1, s + k), u), w); }
    return v;
}
enum { STILL, GROWS, RECEDES, SHADE, TURN, TREE, BARS, SCENES };
static const char *const what[] = { "still", "grows", "recedes", "shade", "turn", "tree", "bars" };
enum { OW = 1920, OH = 1080, GW = 960, GH = 544 }; // what M1 and M2 draw for 1080p
static Point at(int scene, float x, float y, float t)
{
    if (scene == STILL) { float c = cloth(x, y, 1); return { c, 1 - c, 0.5f, 0.01f, 0, 0 }; }
    if (scene == GROWS || scene == RECEDES) { // a wall comes closer, or goes, before a ground that stands
        float k = scene == GROWS ? 0.25f : -0.2f, s = 1.25f + k * t, s0 = s - k, u = (x - 900) / s, v = (y - 500) / s;
        if (std::fabs(u) < 420 && std::fabs(v) < 230) { float c = cloth(u + 900, v + 900, 3); return { 0.5f + 0.4f * c, 0.4f * c, 0.2f, 0.03f * s, u * (s - s0), v * (s - s0) }; }
        float c = cloth(x, y, 5); return { 0.1f, 0.2f + 0.3f * c, 0.8f, 0.002f, 0, 0 };
    }
    if (scene == SHADE) { // a road runs under a shade that keeps its place
        float d = 26, c = 0.45f + 0.3f * cloth(x, y - d * t, 7); bool in = x > 700 && x < 1250 && y > 420 && y < 800; c *= in ? 0.35f : 1; return { c, c, c * 1.1f, 0.05f, 0, d };
    }
    if (scene == TURN) { // everything runs to the left, three times as fast since the last picture; a post is nearer
        auto way = [](float t) { return t < 0 ? 14 * t : 42 * t; };
        float p = x + 1.6f * way(t); if (std::fmod(p + 6000, 480) < 40) return { 0.9f, 0.8f, 0.1f + 0.2f * cloth(p, y, 9), 0.05f, -1.6f * (way(t) - way(t - 1)), 0 };
        p = x + way(t); float c = cloth(p, y, 11); return { c, 0.3f + 0.5f * c, 1 - c, 0.004f, -(way(t) - way(t - 1)), 0 };
    }
    if (scene == TREE) { // far leaves before the sky, about a pixel of the small picture each
        float lx = x - 12.8f * t, ly = y - 1.4f * t; int i = std::floor(lx / 3.4f), j = std::floor(ly / 3.4f);
        if (hash(i, j, 13) < 0.5f) { float g = 0.10f + 0.22f * hash(i, j, 14); return { g * 0.7f, g, g * 0.45f, 0.0012f, 12.8f, 1.4f }; }
        return { 0.62f, 0.72f, 0.88f, 0, 12.2f, 1.4f };
    }
    // bars pass by before a wall
    float p = x - 40 * t; if (std::fmod(p + 6000, 90) < 14) return { 0.95f, 0.9f, 0.3f, 0.1f, 40, 0 };
    p = x - 6 * t; float c = cloth(p, y, 17); return { 0.2f * c, 0.6f * c, 0.4f + 0.4f * c, 0.01f, 6, 0 };
}
template <class S> static void picture(std::vector<float> &o, int W, int H, int n, S s)
{
    rows(H, [&](int y) { for (int x = 0; x < W; x++) { float c[3] = {}; for (int i = 0; i < n * n; i++) { Point p = s(x + (i % n + 0.5f) / n, y + (i / n + 0.5f) / n); c[0] += p.r; c[1] += p.g; c[2] += p.b; }
        float *q = &o[((size_t)y * W + x) * 4]; for (int k = 0; k < 3; k++) q[k] = std::round(c[k] / (n * n) * 255) / 255; q[3] = 1; } });
}
template <class S> static void small(std::vector<float> &z, std::vector<float> &m, int w, int h, int W, int H, S s)
{
    rows(h, [&](int y) { for (int x = 0; x < w; x++) { Point p = s((x + 0.5f) * W / w, (y + 0.5f) * H / h); size_t i = ((size_t)y * w + x) * 4; z[i] = p.z; m[i] = -p.dx * w / W; m[i + 1] = -p.dy * h / H; } });
}
static int bad;
#define EXPECT(yes, ...) do { if (!(yes)) { bad++; printf("FAILED: " __VA_ARGS__); puts(""); } } while (0)
// Fills f for the pair of pictures at 0 and 1, with the motion of both. `panel`: something of the HUD, which must stay.
static bool panel(int x, int y) { return x > 60 && x < 260 && y > 900 && y < 1000; }
template <class S> static void fill(Frame &f, float fov, float shift, int n, S s)
{
    size_t N = (size_t)f.W * f.H * 4, M = (size_t)f.w * f.h * 4;
    for (auto *v : { &f.cur, &f.old, &f.ui, &f.out }) v->assign(N, 0);
    for (auto *v : { &f.z, &f.m, &f.oz, &f.om }) v->assign(M, 0);
    f.history = true; f.shift = shift; f.focal = 0.5f * f.h / std::tan(fov * (float)(M_PI / 360));
    picture(f.cur, f.W, f.H, n, [&](float x, float y) { return s(x, y, 1.0f); });
    picture(f.old, f.W, f.H, n, [&](float x, float y) { return s(x, y, 0.0f); });
    small(f.z, f.m, f.w, f.h, f.W, f.H, [&](float x, float y) { return s(x, y, 1.0f); });
    small(f.oz, f.om, f.w, f.h, f.W, f.H, [&](float x, float y) { return s(x, y, 0.0f); });
    f.ui = f.cur;
    for (int y = 0; y < f.H; y++) for (int x = 0; x < f.W; x++) if (panel(x, y)) { float *q = &f.ui[((size_t)y * f.W + x) * 4]; q[0] = 1; q[1] = q[2] = 0; }
}
struct Miss { double mean, large; };
static Miss miss(const Frame &f, const std::vector<float> &truth, const char *name)
{
    double sum = 0, large = 0; size_t n = 0, wrong = 0;
    for (int y = 0; y < f.H; y++) for (int x = 0; x < f.W; x++) { size_t i = ((size_t)y * f.W + x) * 4; const float *o = &f.out[i];
        for (int k = 0; k < 4; k++) wrong += !(o[k] >= 0 && o[k] <= 1);
        wrong += o[3] != 1; // written
        if (panel(x, y)) { wrong += o[0] != 1 || o[1] != 0 || o[2] != 0; continue; }
        double e = 0; for (int k = 0; k < 3; k++) { double d = std::fabs(o[k] - truth[i + k]) * 255; sum += d; e = std::fmax(e, d); } large += e > 24; n++; }
    EXPECT(!wrong, "%s: %zu values wrong, not written or in the HUD", name, wrong);
    return { sum / (3.0 * n), 100 * large / n };
}
// probe.m's scenes: moving planes, crossing edges, yaw and pitch, with its own limits.
namespace probe {
typedef struct { uint8_t r, g, b, a; } RGBA;
typedef int BOOL;
enum { W = OW, H = OH, PAN_Y = 8 };
static float measuredFov;
#include "scenes.inc"
static Point point(int mode, float x, float y, float t) { SceneCoord p = scene(mode, x, y, t); RGBA c = surface(p); return { c.r / 255.0f, c.g / 255.0f, c.b / 255.0f, p.z, p.dx, p.dy }; }
}
static void sizes(void)
{
    assert_size(960, 544, 1920, 1080, 0, 1); assert_size(960, 544, 2560, 1440, 0, 1); assert_size(1120, 624, 1920, 1080, 1, 1);
    assert_size(640, 360, 1280, 720, 1, 1); assert_size(1008, 624, 1728, 1080, 1, 1); assert_size(1920, 1080, 1920, 1080, 0, 1);
    assert_size(640, 368, 1920, 1080, 0, 0);   // too small
    assert_size(960, 720, 1920, 1080, 0, 0);   // another shape
    assert_size(2560, 1639, 3840, 2160, 0, 0); // more than 22 bits of pixels
    assert_size(0, 0, 1920, 1080, 0, 0); assert_size(960, 544, 800, 450, 0, 0); assert_size(2560, 1440, 1920, 1080, 0, 0); assert_size(1920, 1080, 5120, 2880, 0, 0);
}
int main(void)
{
    sizes();
    Frame f = {}; f.w = GW; f.h = GH; f.W = OW; f.H = OH;
    std::vector<float> truth((size_t)OW * OH * 4);
    double all[SCENES][KINDS];
    for (int k = 0; k < SCENES; k++) {
        auto s = [k](float x, float y, float t) { return at(k, x, y, t); };
        fill(f, 60, 0, 2, s); picture(truth, OW, OH, 2, [&](float x, float y) { return s(x, y, 0.5f); });
        printf("%-7s", what[k]);
        for (int i = 0; i < KINDS; i++) { run[i](f); Miss e = miss(f, truth, what[k]); all[k][i] = e.mean; printf(" %s %.3f (%.2f%%)", kind[i], e.mean, e.large); }
        puts("");
        if (k == STILL) for (int i = 0; i < KINDS; i++) EXPECT(all[k][i] == 0, "%s changes a still picture", kind[i]);
        // One made at a third, as for two made pictures, and one without an older picture's motion: whole and in range.
        for (int j = 0; j < 2; j++) { f.shift = j ? 0 : 1 / 6.0f; f.history = !j; f.out.assign(f.out.size(), 0); whole::run(f); miss(f, f.old, what[k]); }
    }
    // What each is for.
    static const struct { int scene, kind; double to; } aim[] = { { RECEDES, CRACKS, 0.9 }, { SHADE, STAY, 0.9 }, { TURN, SUDDEN, 0.9 }, { TREE, CALM, 0.9 }, { TURN, EDGE, 0.95 } };
    for (auto &g : aim) EXPECT(all[g.scene][g.kind] < g.to * all[g.scene][NONE], "%s does not help in %s: %.3f, %.3f without", kind[g.kind], what[g.scene], all[g.scene][g.kind], all[g.scene][NONE]);
    // 0.03 of 255: an outline of a cell of half size may fall on the other side.
    for (int k = 0; k < SCENES; k++) EXPECT(all[k][WHOLE] <= 1.02 * all[k][NONE] + 0.03, "all together are worse in %s: %.3f, %.3f without", what[k], all[k][WHOLE], all[k][NONE]);
    for (int mode = 0; mode < 10; mode++) {
        probe::measuredFov = mode == 6 ? 46.4f : mode == 7 ? 76 : mode == 8 ? 37 : mode == 9 ? 91 : 60;
        auto s = [mode](float x, float y, float t) { return probe::point(mode, x, y, t); };
        fill(f, probe::measuredFov, 0, 1, s); picture(truth, OW, OH, 1, [&](float x, float y) { return s(x, y, 0.5f); });
        none::run(f); Miss a = miss(f, truth, "probe"); whole::run(f); Miss b = miss(f, truth, "probe");
        printf("probe %d none %.3f (%.2f%%) all %.3f (%.2f%%)\n", mode, a.mean, a.large, b.mean, b.large);
        EXPECT(b.mean < (mode == 0 ? 1e-6 : mode == 1 ? 0.08 : mode < 6 ? 5.0 : 1.0), "over the limit of probe.m in case %d: %.3f", mode, b.mean);
        if (mode >= 6) EXPECT(b.mean < 1.05 * a.mean, "a turn is worse in case %d: %.3f, %.3f without", mode, b.mean, a.mean);
    }
    return bad != 0;
}
CPP
cat > "$tmp/size.h" <<'CPP'
typedef int BOOL; typedef unsigned long NSUInteger;
enum { NO, YES };
#include "size.inc"
static void assert_size(int w, int h, int W, int H, int before, int now)
{
    for (int i = 0; i < 2; i++) { fg_project_any_size = i; if (fg_project_size(w, h, W, H) != (i ? now : before)) { printf("FAILED: size %dx%d for %dx%d, any=%d\n", w, h, W, H, i); exit(1); } }
}
CPP
${CXX:-clang++} -std=c++20 -O2 -ffp-contract=off -Wno-ignored-attributes -Wno-c++11-narrowing -Wno-deprecated-enum-float-conversion -Wno-unknown-pragmas -pthread -I"$tmp" "$tmp/test.cpp" -o "$tmp/test"
"$tmp/test"
echo 'FG tidy: the clean-ups passed on drawn scenes'

if [ "$(uname)" = Darwin ] && [ "$(sw_vers -productVersion | cut -d. -f1)" -ge 26 ]; then
    for shape in EARLY EARLY_WQHD; do
        clang -O2 -Wall -Wextra -Werror -fobjc-arc -D"$shape" -mmacosx-version-min=26.0 \
            -framework Metal -framework MetalFX -framework Foundation tools/metal/fg-projection/probe.m -o "$tmp/probe"
        for tidy in 0 1; do HAYT_METALFX_FG_TIDY=$tidy "$tmp/probe" 0; done
    done
fi
