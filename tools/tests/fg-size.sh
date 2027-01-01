#!/bin/sh
# Generated frames at every render size (fg_project_size, tools/metal/fg-projection/projected.h) without a GPU and without title
# files. First the rule: each output and render quality the launcher offers, as both console profiles round them, and what it
# must turn down. Then the bounds: the programs' own text (projection, what stands around, the settle step) is compiled as C++
# beside a small stand-in for Metal's library and run at the smallest, odd and largest sizes, with motion that goes everywhere,
# in buffers of exactly the sizes the bridge asks for. Pages that may not be touched lie on both sides of each buffer, and the
# stand-in counts the steps outside a texture. Not how it looks, and not the optical flow's own programs. Half floats count as floats here.
set -eu
cd "$(dirname "$0")/../.."
tmp=$(mktemp -d "${TMPDIR:-/tmp}/hayt-fg-size.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
src=tools/metal/fg-projection/projected.h

sed -n '/^static BOOL fg_project_size(/,/^}/p' "$src" > "$tmp/size.inc"
grep -q 'NSUInteger outH' "$tmp/size.inc"
# The launcher's own lists.
sed -n 's/^ *Option("OUTPUT", "Output size", "\([^"]*\)".*/\1/p' apps/launcher/Launch.swift | tr '|' '\n' |
    sed -n 's/^\([0-9]*\)x\([0-9]*\):.*/{ \1, \2 },/p' > "$tmp/outputs.inc"
test "$(wc -l < "$tmp/outputs.inc")" -ge 7
grep -q '"quality:Quality|" + (50\.\.\.66)' apps/launcher/Launch.swift # the percentages tried below
# The Objective-C strings back to the text they hold, and what C++ spells differently: vectors made of parts, `h` numbers.
{
    awk '/NSString \*code =/{on=1; next} on{print} on && /@"}\\n";$/{exit}' "$src"
    awk '/FG_SETTLE_SOURCE =$/{on=1; next} on && /@"";$/{exit} on{print}' bridge/metal/fg-settle-source.h
} | perl -ne 'next if /metal_stdlib/ || /^\s*@"using namespace metal/; s/^\s*@"(.*)\\n";?.*$/$1/; s/\b((?:float|half|int|uint)[234])\(/mk<$1>(/g;
        s/(?<![\w.])(\d*\.?\d+(?:e-?\d+)?)h\b/float($1)/g; s/\bisfinite\(/finite_all(/g; s/constexpr ((?:float|int)2 \w+\[)/const $1/; s/\[\[[a-z_]+(?:\(\d+\))?\]\]//g; print' > "$tmp/kernels.inc"
for name in wmCamera wmProject wmAround wmHudSeen wmHudIs wmUiTrack wmUiSplat wmSettle wmSynthesize; do grep -q "^kernel void $name(" "$tmp/kernels.inc"; done
# The bridge's own sizes of the buffers, in bytes.
long() { sed -n "s/^ *$1 = \[d[a-z]* newBufferWithLength:\(.*\) options:.*/#define $1_BYTES (\1)/p" "$2"; }
{
    long fg_project_map "$src"
    for b in fg_flow_field fg_flow_scene fg_hud_tiles fg_ui_vel fg_flow_around; do long "$b" bridge/metal/fg-settle.h; done
} > "$tmp/bytes.h"
test "$(wc -l < "$tmp/bytes.h")" -eq 6

cat > "$tmp/metal.h" <<'CPP'
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>
#include <csignal>
#include <sys/mman.h>
#include <unistd.h>
typedef uint32_t uint;
typedef float half;
#define V(T, n) typedef T T##n __attribute__((ext_vector_type(n)));
V(float, 2) V(float, 3) V(float, 4) V(half, 2) V(half, 3) V(half, 4) V(int, 2) V(int, 3) V(int, 4) V(uint, 2) V(uint, 3) V(uint, 4)
#undef V
struct packed_float3 { float v[3]; float &operator[](int i) { return v[i]; } float operator[](int i) const { return v[i]; } };
template <class T> struct dim { static constexpr int n = 1; };
template <class T, int N> using ext = T __attribute__((ext_vector_type(N)));
template <class T, int N> struct dim<ext<T, N>> { static constexpr int n = N; };
template <class T> using part = std::remove_cv_t<std::remove_reference_t<decltype(std::declval<T &>()[0])>>;
// Metal clamps a number that does not fit an integer; in C++ that is undefined.
template <class R, class A> R fit(A a)
{
    if constexpr (std::is_integral_v<R> && std::is_floating_point_v<A>) return !(a == a) ? 0 : a <= (double)std::numeric_limits<R>::min() ? std::numeric_limits<R>::min() : a >= (double)std::numeric_limits<R>::max() ? std::numeric_limits<R>::max() : (R)a;
    else return (R)a;
}
template <class R> void put(R &, int &) {}
template <class R, class A, class... B> void put(R &r, int &at, A a, B... b)
{
    if constexpr (dim<A>::n == 1) r[at++] = fit<part<R>>(a);
    else for (int i = 0; i < dim<A>::n; i++) r[at++] = fit<part<R>>((part<A>)a[i]);
    put(r, at, b...);
}
template <class R, class A, class... B> R mk(A a, B... b)
{
    R r;
    if constexpr (!sizeof...(B) && dim<A>::n == 1) for (int i = 0; i < dim<R>::n; i++) r[i] = fit<part<R>>(a);
    else { int at = 0; put(r, at, a, b...); if (at != dim<R>::n) abort(); }
    return r;
}
template <class A> auto item(A a, int i) { if constexpr (dim<A>::n == 1) return a; else return (part<A>)a[i]; }
#define EACH(name, F) template <class A> A name(A a) { if constexpr (dim<A>::n == 1) return F(a); else { A r; for (int i = 0; i < dim<A>::n; i++) r[i] = F((part<A>)a[i]); return r; } }
EACH(abs, std::abs) EACH(floor, std::floor) EACH(round, std::round) EACH(log, std::log) EACH(exp, std::exp) EACH(sqrt, std::sqrt)
template <class A> A fract(A a) { return a - floor(a); }
template <class A> A pow(A a, float b) { if constexpr (dim<A>::n == 1) return std::pow(a, b); else { for (int i = 0; i < dim<A>::n; i++) a[i] = std::pow((float)a[i], b); return a; } }
template <class A, class B> A max(A a, B b) { if constexpr (dim<A>::n == 1) return a < (A)b ? (A)b : a; else { A r; for (int i = 0; i < dim<A>::n; i++) r[i] = max((part<A>)a[i], item(b, i)); return r; } }
template <class A, class B> A min(A a, B b) { if constexpr (dim<A>::n == 1) return (A)b < a ? (A)b : a; else { A r; for (int i = 0; i < dim<A>::n; i++) r[i] = min((part<A>)a[i], item(b, i)); return r; } }
template <class A, class B, class C> A clamp(A a, B lo, C hi)
{
    if constexpr (dim<A>::n == 1) return a < (A)lo ? (A)lo : (A)hi < a ? (A)hi : a;
    else { for (int i = 0; i < dim<A>::n; i++) a[i] = clamp((part<A>)a[i], (part<A>)item(lo, i), (part<A>)item(hi, i)); return a; }
}
inline float max3(float a, float b, float c) { return max(max(a, b), c); }
inline float min3(float a, float b, float c) { return min(min(a, b), c); }
template <class A, class C> A mix(A a, A b, C t) { return a + (b - a) * t; }
template <class A> A saturate(A a) { return clamp(a, 0.0f, 1.0f); }
inline float smoothstep(float a, float b, float x) { x = saturate((x - a) / (b - a)); return x * x * (3 - 2 * x); }
template <class A, class M> A select(A a, A b, M m) { A r; for (int i = 0; i < dim<A>::n; i++) r[i] = m[i] ? b[i] : a[i]; return r; }
template <class A, class B> float dot(A a, B b) { float s = 0; for (int i = 0; i < dim<A>::n; i++) s += a[i] * item(b, i); return s; }
template <class A> float length(A a) { return std::sqrt(dot(a, a)); }
template <class A, class B> float distance(A a, B b) { return length(a - b); }
template <class A> A normalize(A a) { return a / length(a); }
template <class A> bool any(A a) { for (int i = 0; i < dim<A>::n; i++) if (a[i]) return true; return false; }
template <class A> bool all(A a) { for (int i = 0; i < dim<A>::n; i++) if (!a[i]) return false; return true; }
// (a name of its own: some C++ libraries have a template of that name)
template <class A> auto finite_all(A a) { if constexpr (dim<A>::n == 1) return std::isfinite(a); else { ext<int, dim<A>::n> r; for (int i = 0; i < dim<A>::n; i++) r[i] = std::isfinite((float)a[i]); return r; } }
template <class R, class A> R as_type(A a) { R r; memcpy(&r, &a, sizeof r); return r; }
using std::tan; using std::atan;
#define access metal_access // (unistd.h has one)
enum class access { read, write, sample };
enum class coord { pixel }; enum class filter { linear }; enum class address { clamp_to_edge };
struct sampler { constexpr sampler(coord, filter, address) {} };
inline std::atomic<long> outside{0}; // steps outside a texture
template <class T, access> struct texture2d {
    float *d; int w, h;
    typedef ext<T, 4> P;
    uint get_width() const { return w; }
    uint get_height() const { return h; }
    P read(uint2 p) const { if (p.x >= (uint)w || p.y >= (uint)h) { outside++; return mk<P>(0); } P r; memcpy(&r, d + ((size_t)p.y * w + p.x) * 4, 16); return r; }
    void write(P v, uint2 p) const { if (p.x >= (uint)w || p.y >= (uint)h) outside++; else memcpy(d + ((size_t)p.y * w + p.x) * 4, &v, 16); }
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
template <class M> void atomic_store_explicit(atomic_uint *p, uint v, M) { __atomic_store_n(p, v, __ATOMIC_RELAXED); }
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
CPP

cat > "$tmp/kind.inc" <<'CPP'
#define kernel
#define device
#define constant const
#define threadgroup static
#define thread
namespace KIND {
#include "kernels.inc"
}
#undef kernel
#undef device
#undef constant
#undef threadgroup
#undef thread
CPP

cat > "$tmp/test.cpp" <<'CPP'
#include "metal.h"
#include "bytes.h"
#define KIND middle
#include "kind.inc"
#undef KIND
#define KIND thirds
#define FG_THIRDS 1
#include "kind.inc"
typedef int BOOL; typedef unsigned long NSUInteger;
enum { NO, YES };
#include "size.inc"
static int bad;
#define EXPECT(yes, ...) do { if (!(yes)) { bad++; printf("FAILED: " __VA_ARGS__); puts(""); } } while (0)

static void rule(void)
{
    static const int outputs[][2] = {
#include "outputs.inc"
    };
    int tried = 0;
    auto takes = [&](NSUInteger w, NSUInteger h, NSUInteger W, NSUInteger H) {
        tried++;
        EXPECT(fg_project_size(w, h, W, H), "%lux%lu for %lux%lu is turned down", w, h, W, H);
    };
    for (auto &o : outputs) {
        const NSUInteger W = o[0], H = o[1];
        for (int p = 50; p <= 67; p++) { // 67: Quality
            takes((W * p + 800) / 1600 * 16, (H * p + 800) / 1600 * 16, W, H); // Series S: each side to 16 pixels (scaled_side)
            NSUInteger w = (W * p + 800) / 1600 * 16; // Series X: the width to 16, an even height (whole_tiles)
            takes(w, (w * H / W) & ~1ul, W, H);
            takes(W * p / 100, H * p / 100, W, H);    // a scale given by hand
        }
        for (int p = 40; p < 50; p++) takes((W * p + 800) / 1600 * 16, (H * p + 800) / 1600 * 16, W, H); // HAYT_UPSCALER_MODE
        takes(W * 2 / 3, H * 2 / 3, W, H);
    }
    // The sizes of the list this rule took the place of.
    static const int before[][4] = {
        {640, 360, 1280, 720}, {752, 416, 1280, 720}, {768, 432, 1280, 720}, {854, 480, 1280, 720}, {1120, 624, 1920, 1080}, {1120, 630, 1920, 1080},
        {1280, 720, 1920, 1080}, {960, 544, 1920, 1080}, {1008, 624, 1728, 1080}, {1008, 630, 1728, 1080}, {1344, 840, 2304, 1440}, {1280, 720, 2560, 1440},
        {1472, 828, 2560, 1440}, {1600, 900, 2560, 1440}, {1706, 960, 2560, 1440}, {1728, 972, 2560, 1440}, {2240, 1260, 3840, 2160}, {2560, 1440, 3840, 2160} };
    for (auto &s : before) takes(s[0], s[1], s[2], s[3]);
    // M1's and M2's (ab/nv-frames), ultrawide, a Mac screen's own sizes, no upscaling.
    static const int others[][4] = { {960, 544, 2560, 1440}, {1984, 832, 3440, 1440}, {720, 464, 1440, 900}, {1120, 704, 1920, 1200}, {1920, 1080, 1920, 1080} };
    for (auto &s : others) takes(s[0], s[1], s[2], s[3]);
    static const int not_[][4] = {
        {0, 0, 1920, 1080}, {0, 544, 1920, 1080}, {640, 360, 1920, 1080}, {960, 720, 1920, 1080}, {1280, 800, 1920, 1080}, {1120, 400, 1920, 1080},
        {2560, 1639, 3840, 2160}, {3840, 2160, 3840, 2160}, {2560, 1440, 1920, 1080}, {960, 544, 1, 1}, {600, 340, 800, 450}, {2560, 1440, 5120, 2880} };
    for (auto &s : not_) EXPECT(!fg_project_size(s[0], s[1], s[2], s[3]), "%dx%d for %dx%d is taken", s[0], s[1], s[2], s[3]);
    EXPECT(!fg_project_size(1ul << 33, 1ul << 33, 1920, 1080), "a size that wraps around is taken");
    printf("FG size: %d sizes taken\n", tried);
}

static uint mixed(uint x) { x = (x ^ (x >> 16)) * 0x45d9f3bu; x = (x ^ (x >> 16)) * 0x45d9f3bu; return x ^ (x >> 16); }
static float rnd(uint a, uint b) { return (mixed(a * 0x9e3779b9u + b) & 0xffffff) / 16777215.0f; }
typedef std::vector<float> Plane;
// A buffer that ends where a closed page begins. Before it is another, after less than a page that must stay as it was.
template <class T> struct Exactly {
    size_t page = getpagesize(), bytes, room; char *all; T *at;
    explicit Exactly(size_t n) : bytes(n), room((n + page - 1) / page * page)
    {
        all = (char *)mmap(nullptr, room + 2 * page, PROT_NONE, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (all == MAP_FAILED || mprotect(all + page, room, PROT_READ | PROT_WRITE)) { perror("FG size"); exit(1); }
        at = (T *)(all + page + room - bytes);
        memset(all + page, 0x5a, room - bytes);
    }
    Exactly(const Exactly &) = delete;
    ~Exactly()
    {
        for (char *p = all + page; p < (char *)at; p++) if (*p != 0x5a) { bad++; puts("FAILED: written before a buffer"); break; }
        munmap(all, room + 2 * page);
    }
    T *get() const { return at; }
    T &operator[](size_t i) const { return at[i]; }
};
static char running[128];
static void fell(int) { (void)!write(1, running, strlen(running)); _exit(1); }

struct Case { int w, h, W, H; };
#define RUN(KIND, name) \
static void name(const Case &s, Plane &z, Plane &m, Plane &cur, Plane &old, Plane &ui, float shift, int motion, int div) \
{ \
    using namespace KIND; \
    const uint w = s.w, h = s.h, outW = s.W, outH = s.H, cells = w * h, area = cells, blocks = ((outW / div + 7) / 8) * ((outH / div + 7) / 8); \
    const float f = 0.5f * h / std::tan(60 * (float)(M_PI / 360)); \
    MotionParams a = { w, h, outW, outH, 1, 1, 1, 1, f, 1 / f, (float)(outW * h) / (float)(outH * w), shift }; \
    texture2d<float, access::read> tz = { z.data(), s.w, s.h }, tm = { m.data(), s.w, s.h }; \
    texture2d<half, access::sample> tc = { cur.data(), s.W, s.H }, to = { old.data(), s.W, s.H }, tu = { ui.data(), s.W, s.H }; \
    texture2d<half, access::read> tr = { ui.data(), s.W, s.H }; \
    Plane made((size_t)outW * outH * 4, -1); \
    texture2d<half, access::write> out = { made.data(), s.W, s.H }; \
    Exactly<uint> map(fg_project_map_BYTES), field(fg_flow_field_BYTES), vel(fg_ui_vel_BYTES); \
    Exactly<uint2> around(fg_flow_around_BYTES); Exactly<float> scene(fg_flow_scene_BYTES); Exactly<packed_float3> tiles(fg_hud_tiles_BYTES); \
    snprintf(running, sizeof running, "FAILED: %ux%u for %ux%u, motion %d: a step outside a buffer\n", w, h, outW, outH, motion); \
    float4 camera = {}; \
    std::vector<std::thread> t; \
    for (uint i = 0; i < 128; i++) t.emplace_back([&, i] { wmCamera(tm, &camera, a, i); }); \
    for (auto &x : t) x.join(); \
    /* The corners and edges, and a part of what is between. */ \
    auto some = [](uint n, uint step) { std::vector<uint> v; for (uint i = 0; i < n; i++) if (i < 9 || i + 9 >= n || i % step == 0) v.push_back(i); return v; }; \
    const auto xs = some(outW, 23), ys = some(outH, 17); \
    for (uint i = 0; i < 2 * blocks; i++) field[i] = (1u + mixed(i) % 1022u) << 21 | (mixed(i + 7) % 32u) << 16 | (uint((int)(rnd(i, 3) * 200) - 100) & 0xffffu); \
    for (size_t i = 64; i < (size_t)fg_flow_scene_BYTES / 4; i++) scene[i] = rnd(i, 5); \
    const uint tw = (outW + 7) / 8, th = (outH + 7) / 8; \
    rows(h, [&](int y) { for (uint x = 0; x < w; x++) wmProject(tz, tm, tz, tm, map.get(), &camera, a, mk<uint2>(x, y)); }); \
    rows(ys.size(), [&](int j) { for (uint x : xs) wmSynthesize(tz, tm, tc, to, tr, out, tz, tm, map.get(), &camera, a, mk<uint2>(x, ys[j])); }); \
    a.flags = 3; /* the settle step: it uses the first half of the map alone */ \
    rows(h, [&](int y) { for (uint x = 0; x < w; x++) wmAround(map.get(), a, around.get(), mk<uint2>(x, y)); }); \
    for (int on : { 3, 3 | 8, 3 | 16, 3 | 32 | 64 }) { \
        const int4 fl = { (int)((outW / div + 7) / 8), (int)((outH / div + 7) / 8), div, on }; \
        memset(tiles.get(), 0, fg_hud_tiles_BYTES); \
        if (on & 8) for (int k = 0; k < 2; k++) rows(th, [&](int y) { for (uint x = 0; x < tw; x++) { if (k) wmHudIs(a, tiles.get(), mk<uint2>(x, y)); else wmHudSeen(tm, tc, to, a, tiles.get(), mk<uint2>(x, y)); } }); \
        if (on & 64) { \
            rows(th, [&](int y) { for (uint x = 0; x < tw; x++) if (x < 2 || y < 2 || x + 2 >= tw || y + 2u >= th || x % 5 == 0) wmUiTrack(tm, tc, to, tu, tu, a, &camera, field.get(), fl, vel.get(), mk<uint2>(x, y)); }); \
            for (uint i = 0; i < tw * th; i += 3) if (!vel[i]) vel[i] = packUiVel(mk<float2>(rnd(i, 1) * 2000 - 1000, rnd(i, 2) * 2000 - 1000), 40); \
            rows(th, [&](int y) { for (uint x = 0; x < tw; x++) wmUiSplat(vel.get(), a, (atomic_uint *)tiles.get(), mk<uint2>(x, y)); }); \
        } \
        for (float &v : made) v = -1; \
        rows(ys.size(), [&](int j) { for (uint x : xs) wmSettle(tz, tm, tc, to, tu, out, tz, tm, around.get(), &camera, a, field.get(), scene.get(), fl, tiles.get(), tu, mk<uint2>(x, ys[j])); }); \
        long holes = 0; /* (a picture in whole numbers clamps what is above 1) */ \
        for (uint y : ys) for (uint x : xs) for (int k = 0; k < 4; k++) { float v = made[((size_t)y * outW + x) * 4 + k]; holes += v == -1 || !std::isfinite(v); } \
        EXPECT(!holes, "%ux%u for %ux%u, motion %d, parts %d: %ld values not written or no number", w, h, outW, outH, motion, on, holes); \
    } \
    EXPECT(!outside.exchange(0), "%ux%u for %ux%u, motion %d: a step outside a texture", w, h, outW, outH, motion); \
}
RUN(middle, in_the_middle)
RUN(thirds, at_a_third)

static void bounds(void)
{
    // 50, 53 and 66% of 1664x936, the smallest and the odd ones, a 16:10 one, and nearly all 22 bits of a pixel's number.
    static const Case cases[] = { {832, 464, 1664, 936}, {880, 495, 1664, 936}, {1104, 624, 1664, 936}, {474, 267, 1280, 720}, {853, 479, 1281, 721}, {1141, 713, 1728, 1080}, {2730, 1535, 3840, 2160} };
    for (auto &s : cases) {
        EXPECT(fg_project_size(s.w, s.h, s.W, s.H), "%dx%d for %dx%d is turned down", s.w, s.h, s.W, s.H);
        const size_t n = (size_t)s.w * s.h, N = (size_t)s.W * s.H;
        Plane z(n * 4), m(n * 4), cur(N * 4), old(N * 4), ui;
        for (size_t i = 0; i < N * 4; i++) { cur[i] = i % 4 == 3 ? 1 : rnd(i / 64, i % 4); old[i] = i % 4 == 3 ? 1 : rnd(i / 64 + 3, i % 4); }
        ui = cur;
        for (size_t i = 0; i < N; i += 97) ui[i * 4] = 1 - ui[i * 4]; // a HUD here and there
        for (int motion = 0; motion < 3; motion++) { // everywhere, a pan that leaves the picture, and a turn of the camera with numbers that are none
            for (int y = 0; y < s.h; y++) for (int x = 0; x < s.w; x++) {
                const size_t i = (size_t)y * s.w + x;
                z[i * 4] = i % 311 ? rnd(i, 9) * 0.1f : NAN;
                float vx = (rnd(i, 1) * 2 - 1) * s.w, vy = (rnd(i, 2) * 2 - 1) * s.h;
                if (motion == 1) { vx = 0.3f * s.w; vy = -0.2f * s.h; }
                if (motion == 2) {
                    const float f = 0.5f * s.h / std::tan(60 * (float)(M_PI / 360)), px = x + 0.5f - 0.5f * s.w, py = y + 0.5f - 0.5f * s.h, c = std::cos(0.1f), d = std::sin(0.1f), r = c * f - d * px;
                    vx = f * (c * px + d * f) / r - px; vy = f * py / r - py;
                    if (i % 4099 == 0) vx = i & 1 ? NAN : INFINITY;
                }
                m[i * 4] = vx; m[i * 4 + 1] = vy;
            }
            in_the_middle(s, z, m, cur, old, ui, 0, motion, 2);
            at_a_third(s, z, m, cur, old, ui, 1 / 6.0f, motion, 4);
            at_a_third(s, z, m, cur, old, ui, -1 / 6.0f, motion, 4);
        }
        printf("FG size: %dx%d for %dx%d stays inside\n", s.w, s.h, s.W, s.H);
    }
}

int main(void)
{
    signal(SIGSEGV, fell); signal(SIGBUS, fell);
    setvbuf(stdout, nullptr, _IOLBF, 0);
    rule();
    bounds();
    return bad != 0;
}
CPP
${CXX:-clang++} -std=c++20 -O2 -ffp-contract=off -Wno-ignored-attributes -Wno-c++11-narrowing \
    -Wno-deprecated-enum-float-conversion -Wno-unknown-pragmas -pthread -I"$tmp" "$tmp/test.cpp" -o "$tmp/test"
"$tmp/test"
echo 'FG size: every size of the launcher is taken, and the programs stay inside their buffers'
