#!/bin/sh
# SPDX-License-Identifier: GPL-3.0-or-later
# AMD Redstone's two networks both ways on one Mac, on made-up pictures: on the graphics chip (on Apple family 10 in the neural accelerators of its cores,
# through tensor operations) and on the Neural Engine in a process of its own.
#   tools/tests/redstone-ways.sh            the pictures of both ways held against each other and against the known truth: every size, odd render sizes,
#                                           the first picture, a reset in between, many pictures in a row
#   tools/tests/redstone-ways.sh --all      the same, and at every other size the product offers
#   tools/tests/redstone-ways.sh --bench    times, on a Mac that does nothing else: about 90 s after everything is made ready
# It needs the folder Setup makes out of AMD's file (HAYT_REDSTONE_ROOT, or the one in Application Support), which is only read, and skips without it or
# on a chip without neural accelerators. The models for the Neural Engine are made in a folder of its own that goes away at the end.
set -eu
repo="$(cd "$(dirname "$0")/../.." && pwd)"
mode=test
more=
case "${1:-}" in
    "") ;;
    --bench) mode=bench ;;
    --all) more="1280x720 1664x936 1728x1080 2304x1440 2560x1600 3440x1440" ;;
    *) echo "usage: $0 [--bench | --all]" >&2; exit 2 ;;
esac
root="${HAYT_REDSTONE_ROOT:-$HOME/Library/Application Support/Hayt/redstone}"
skip() { echo "redstone-ways: skipped, $1"; exit 0; }
[ -f "$root/plan.json" ] && [ -f "$root/amd/model.bin" ] || skip "no Redstone folder"
[ "$(sw_vers -productVersion | cut -d. -f1)" -ge 27 ] || skip "the neural accelerator kernels need macOS 27"
case "$(sysctl -n machdep.cpu.brand_string)" in *"Apple M1"*|*"Apple M2"*|*"Apple M3"*|*"Apple M4"*) skip "no neural accelerators in this graphics chip" ;; esac
work="$(mktemp -d "${TMPDIR:-/tmp}/hayt-redstone-ways.XXXXXX")"
trap 'rm -r "$work"' EXIT
mkdir "$work/rs"
for f in "$root"/*; do [ "$(basename "$f")" = neural ] || ln -s "$f" "$work/rs/$(basename "$f")"; done
sizes="1920x1080 2560x1440 3840x2160"
# A folder that an earlier Setup made has fewer sizes: those it has not are named and left out
have="$(/usr/bin/python3 -I -c 'import json, sys; print(" ".join(json.load(open(sys.argv[1]))["displays"]))' "$root/plan.json")"
kept=
for size in $more; do
    case " $have " in *" $size "*) kept="$kept $size" ;; *) echo "redstone-ways: no $size in this folder (made by an earlier Setup), left out" ;; esac
done
more="${kept# }"
sizes="$sizes $more"
for size in $sizes; do
    /usr/bin/python3 -E -s -B "$repo/bridge/redstone/neural.py" --make "$work/rs" "$size" > "$work/said" || { cat "$work/said"; exit 1; }
done
sh "$repo/bridge/redstone/engine.sh" --worker "$work/worker"
cat > "$work/ways.mm" <<'MM'
#include "redstone-engine.h"
#include "redstone-net.h"
#include <algorithm>
#include <cmath>
#include <ctime>
#include <thread>
using rsnet::text;
static double now() { return double(clock_gettime_nsec_np(CLOCK_UPTIME_RAW)) / 1e6; }
[[noreturn]] static void fail(const std::string &why) { printf("redstone-ways: FAIL: %s\n", why.c_str()); fflush(stdout); _exit(1); }
static id<MTLDevice> device;
static id<MTLCommandQueue> queue, behind;
static double finish(id<MTLCommandBuffer> c)
{
    [c waitUntilCompleted];
    if (c.status != MTLCommandBufferStatusCompleted) fail("the graphics chip gave up: " + rsnet::string_of(c.error));
    return (c.GPUEndTime - c.GPUStartTime) * 1e3;
}
static double run(id<MTLCommandBuffer> c) { [c commit]; return finish(c); }
static id<MTLTexture> texture(MTLPixelFormat format, int w, int h)
{
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:NSUInteger(w) height:NSUInteger(h) mipmapped:NO];
    d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    d.storageMode = MTLStorageModeShared;
    id<MTLTexture> t = [device newTextureWithDescriptor:d];
    if (!t) fail("no memory");
    return t;
}

// A wall with a pattern goes by, a box before it goes its own way, and in a window something moves that no motion vector tells of (as in
// bridge/redstone/smoke.sh). t: in half pictures. Where the picture between two of them has to be is known.
struct Scene {
    int W, H, SW, SH, frames;
    std::vector<std::vector<uint8_t>> real;                     // the made picture's truth, before picture k
    __strong id<MTLTexture> color[16], depth[16], motion;
    __strong id<MTLBuffer> camera;
    int part(int n) const { return n * H / 1080; }
    bool in_box(int x, int y, int t) const { return x >= part(1400) - 12 * t && x < part(1730) - 12 * t && y >= part(420) + 6 * t && y < part(680) + 6 * t; }
    static uint32_t dot(int x, int y) { uint32_t h = uint32_t(x) * 73856093u ^ uint32_t(y) * 19349663u; h ^= h >> 13; h *= 0x5bd1e995u; return (h ^ (h >> 15)) & 63; }
    static int soft(int x, int y, int cell)
    {
        const int a = x / cell, b = y / cell, fx = x % cell, fy = y % cell;
        return int((dot(a, b) * uint32_t((cell - fx) * (cell - fy)) + dot(a + 1, b) * uint32_t(fx * (cell - fy)) + dot(a, b + 1) * uint32_t((cell - fx) * fy) + dot(a + 1, b + 1) * uint32_t(fx * fy)) / uint32_t(cell * cell));
    }
    std::vector<uint8_t> picture(int t) const
    {
        std::vector<uint8_t> p(size_t(W) * size_t(H) * 4);
        uint8_t *const to = p.data();                          // a block captures a vector as a copy of its own
        dispatch_apply(size_t(H), DISPATCH_APPLY_AUTO, ^(size_t row) {
            const int y = int(row);
            for (int x = 0; x < W; x++) {
                const bool box = in_box(x, y, t), window = !box && x >= part(240) && x < part(880) && y >= part(560) && y < part(960);
                const int u = box ? x + 12 * t : window ? x - 3 * t + 640 : x + 6 * t + 64, v = box ? y - 6 * t : window ? y + 2 * t : y;
                const int n = soft(u, v, 7), m = soft(u, v, 40);
                uint8_t *c = to + (row * size_t(W) + size_t(x)) * 4;
                c[0] = uint8_t(box ? 20 + n : window ? 110 + 2 * m : 60 + n + m);
                c[1] = uint8_t(box ? 40 + 80 * ((u / 18 + v / 18) & 1) + n : 40 + n + 2 * m);
                c[2] = uint8_t(box ? 170 + n : 60 + 70 * ((u / 24 + v / 24) & 1) + n);
                c[3] = 255;
            }
        });
        return p;
    }
    static uint16_t half_of(float v) { const __fp16 h = __fp16(v); uint16_t bits; memcpy(&bits, &h, 2); return bits; }
    Scene(int w, int h, int sw, int sh, int n, bool truth) : W(w), H(h), SW(sw), SH(sh), frames(n)
    {
        motion = texture(MTLPixelFormatRG16Float, SW, SH);
        for (int k = 0; k < frames; k++) @autoreleasepool {
            color[k] = texture(MTLPixelFormatBGRA8Unorm, W, H);
            depth[k] = texture(MTLPixelFormatR32Float, SW, SH);
            [color[k] replaceRegion:MTLRegionMake2D(0, 0, NSUInteger(W), NSUInteger(H)) mipmapLevel:0 withBytes:picture(2 * k).data() bytesPerRow:NSUInteger(W) * 4];
            std::vector<float> z(size_t(SW) * size_t(SH));
            for (int y = 0; y < SH; y++) for (int x = 0; x < SW; x++) z[size_t(y) * size_t(SW) + size_t(x)] = in_box((2 * x + 1) * W / (2 * SW), (2 * y + 1) * H / (2 * SH), 2 * k) ? 0.0625f : 0.015625f;
            [depth[k] replaceRegion:MTLRegionMake2D(0, 0, NSUInteger(SW), NSUInteger(SH)) mipmapLevel:0 withBytes:z.data() bytesPerRow:NSUInteger(SW) * 4];
            real.push_back(truth && k ? picture(2 * k - 1) : std::vector<uint8_t>());
        }
        camera = [device newBufferWithLength:208 options:MTLResourceStorageModeShared];
        float *m = static_cast<float *>(camera.contents);
        memset(m, 0, 208);
        for (int k : { 0, 16, 36 }) for (int i = 0; i < 4; i++) m[k + 5 * i] = 1;
        const float step = 2 * 12.0f * 64 / float(W);
        m[8] = -step; m[16 + 8] = step; m[36 + 8] = step;
        const uint32_t shown[2] = { uint32_t(W), uint32_t(H) };
        memcpy(m + 32, shown, 8);
    }
    // The motion of picture k: the box's own where it is then
    void move(int k) const
    {
        std::vector<uint16_t> v(size_t(SW) * size_t(SH) * 2);
        for (int y = 0; y < SH; y++) for (int x = 0; x < SW; x++) {
            const bool box = in_box((2 * x + 1) * W / (2 * SW), (2 * y + 1) * H / (2 * SH), 2 * k);
            const size_t at = size_t(y) * size_t(SW) + size_t(x);
            v[2 * at] = half_of(float(box ? 24 : 12) * float(SW) / float(W));
            v[2 * at + 1] = half_of(float(box ? -12 : 0) * float(SH) / float(H));
        }
        [motion replaceRegion:MTLRegionMake2D(0, 0, NSUInteger(SW), NSUInteger(SH)) mipmapLevel:0 withBytes:v.data() bytesPerRow:NSUInteger(SW) * 4];
    }
    RSInput input(int k, id<MTLTexture> out) const
    {
        RSInput in = {};
        in.color = color[k];
        in.color_before = color[(k + frames - 1) % frames];
        in.depth = depth[k];
        in.depth_before = depth[(k + frames - 1) % frames];
        in.motion = motion;
        in.output = out;
        in.camera = camera;
        return in;
    }
};

// One way: its net, its history, and for the Neural Engine the engine beside it
struct Way {
    bool ane;
    std::shared_ptr<rsengine::Engine> engine;
    RSNet *net = nullptr;
    __strong id<MTLTexture> out = nil;
    Way(bool neural, const char *folder, const Scene &s) : ane(neural)
    {
        char why[400] = "";
        const RSSize size = { unsigned(s.W), unsigned(s.H), unsigned(s.SW), unsigned(s.SH) };
        net = rs_open(device, @(folder), MTLPixelFormatBGRA8Unorm, size, "m5", why, sizeof why);
        if (!net) fail(std::string("the graphics chip's way: ") + why);
        out = texture(MTLPixelFormatBGRA8Unorm, s.W, s.H);
        if (!ane) return;
        const std::string models = std::string(folder) + "/neural/" + std::to_string(s.W) + "x" + std::to_string(s.H);
        std::string wrong;
        engine = rsengine::opened(getenv("REDSTONE_WORKER_BIN"), models.c_str(), size.shown_w, size.shown_h, true, 600, wrong, true);
        if (!engine) fail("the Neural Engine: " + wrong);
        RSSurface fields[rsnet::SURFACES];
        for (int i = 0; i < rsnet::SURFACES; i++) fields[i].surface = engine->surface(i, fields[i].w, fields[i].h);
        if (!rs_neural_open(net, @(folder), @(models.c_str()), fields, why, sizeof why)) fail(why);
        rs_neural_dormant_gpu(net, true);
    }
    ~Way() { rs_close(net); }
    struct Took { double gpu = 0, first = 0, second = 0, wall = 0; int got = 0; };
    // A picture as a title would have it made. load: the title's own work of the same frame, put into the graphics chip's queue by the caller
    template <typename Load> Took picture(const Scene &s, int k, bool reset, Load load)
    {
        Took t;
        char why[400] = "";
        std::string wrong;
        RSInput in = s.input(k, out);
        RSFrame frame = rs_frame();
        frame.reset = reset;
        const double began = now();
        if (!ane) {
            NSArray *title = load();
            id<MTLCommandBuffer> c = [queue commandBuffer];
            t.got = rs_encode(net, c, &in, &frame, why, sizeof why);
            if (t.got < 0) fail(why);
            t.gpu = run(c);
            for (id<MTLCommandBuffer> one in title) finish(one);
        } else {
            rsnet::Turn turn;
            id<MTLCommandBuffer> c = [queue commandBuffer];
            t.got = rs_act(net, 0, c, &in, &frame, turn, why, sizeof why);
            if (t.got < 0) fail(why);
            t.gpu = run(c);
            NSArray *title = load();
            for (int act = 1; t.got && act < rsnet::ACTS; act++) {
                const double asked = now();
                if (!(act == 1 ? engine->first(wrong) : engine->second(wrong))) fail("the Neural Engine gave up: " + wrong);
                (act == 1 ? t.first : t.second) = now() - asked;
                c = [behind commandBuffer];
                if (rs_act(net, act, c, nullptr, nullptr, turn, why, sizeof why) != 1) fail(why);
                t.gpu += run(c);
            }
            for (id<MTLCommandBuffer> one in title) finish(one);
        }
        t.wall = now() - began;
        return t;
    }
    // The graphics chip's way again, cut where the two networks begin and end, each piece in an order of its own: its own GPU time
    void pieces(const Scene &s, int k, double out_ms[2])
    {
        char why[400] = "";
        RSInput in = s.input(k, out);
        RSFrame frame = rs_frame();
        const std::vector<rsnet::Step> &steps = net->way.steps;
        const auto at = [&](const char *name) { for (size_t i = 0; i < steps.size(); i++) if (steps[i].at == name) return i; fail(std::string("no step ") + name); };
        const size_t cut[6] = { 0, at("1"), at("149"), at("153"), at("190"), steps.size() };
        rsnet::Turn t;
        const char *wrong = "";
        id<MTLCommandBuffer> first = [queue commandBuffer];
        if (!rsnet::begin(net, first, &in, &frame, true, t, wrong) || !rs_ensure_gpu_ready(net, first, *std::make_unique<std::string>())) fail(wrong);
        (void)why;
        for (int i = 0; i < 5; i++) {
            id<MTLCommandBuffer> c = i ? [queue commandBuffer] : first;
            id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
            rsnet::put(net, e, steps.data() + cut[i], steps.data() + cut[i + 1], t);
            [e endEncoding];
            const double ms = run(c);
            if (i == 1) out_ms[0] = ms;
            if (i == 3) out_ms[1] = ms;
        }
        rsnet::passed(net, first, &frame, t.reset);
    }
};
static NSArray *nothing() { return @[]; }

static std::vector<uint8_t> read(id<MTLTexture> t)
{
    std::vector<uint8_t> p(t.width * t.height * 4);
    [t getBytes:p.data() bytesPerRow:t.width * 4 fromRegion:MTLRegionMake2D(0, 0, t.width, t.height) mipmapLevel:0];
    return p;
}
struct Apart { double mean = 0; int most = 0; double over4 = 0; };
// Of 255, without the edge: what comes in there nobody can know
static Apart apart(const std::vector<uint8_t> &a, const std::vector<uint8_t> &b, int W, int H)
{
    Apart d;
    uint64_t sum = 0, far = 0, n = 0;
    for (int y = 48; y < H - 48; y++) for (int x = 48; x < W - 48; x++) {
        const size_t at = (size_t(y) * size_t(W) + size_t(x)) * 4;
        int worst = 0;
        for (size_t i = 0; i < 3; i++) { const int v = abs(a[at + i] - b[at + i]); sum += uint64_t(v); worst = std::max(worst, v); }
        far += worst > 4; n++;
        d.most = std::max(d.most, worst);
    }
    d.mean = double(sum) / double(3 * n);
    d.over4 = 100.0 * double(far) / double(n);
    return d;
}

static int check(const char *folder, int W, int H, int SW, int SH, int pictures)
{
    Scene s(W, H, SW, SH, std::min(pictures, 16), true);
    Way chip(false, folder, s), engine(true, folder, s);
    double mean = 0, over = 0, off[2] = {}, early = 0, late = 0;
    int most = 0, counted = 0;
    const int again = pictures / 2;                             // a reset in the middle
    for (int k = 0; k < pictures; k++) @autoreleasepool {
        const int at = k % s.frames;
        s.move(at);
        const bool reset = k == 0 || k == again || at == 0;
        const Way::Took a = chip.picture(s, at, reset, nothing), b = engine.picture(s, at, reset, nothing);
        if (a.got != !reset || b.got != !reset) fail(text("%dx%d, picture %d: the history is not as asked", W, H, k));
        if (reset) continue;
        const std::vector<uint8_t> one = read(chip.out), other = read(engine.out);
        const Apart d = apart(one, other, W, H);
        mean = std::max(mean, d.mean); over = std::max(over, d.over4); most = std::max(most, d.most);
        off[0] = std::max(off[0], apart(one, s.real[size_t(at)], W, H).mean);
        off[1] = std::max(off[1], apart(other, s.real[size_t(at)], W, H).mean);
        (counted++ < 3 ? early : late) = std::max(counted <= 3 ? early : late, d.mean);
    }
    printf("%4dx%-4d from %4dx%-4d: %2d pictures; chip / engine off the truth %.2f / %.2f; apart: mean %.3f (first three %.3f, later %.3f), %.3f %% of points by more than 4, most %d\n",
           W, H, SW, SH, counted, off[0], off[1], mean, early, late, over, most);
    // The same bounds as bridge/redstone/smoke.sh --neural. No picture is the truth to the last bit: 0 would be pictures that show nothing.
    return off[0] > 0 && off[1] > 0 && off[0] <= 1.6 && off[1] <= 1.6 && mean <= 1.0 ? 0 : 1;
}

static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v.empty() ? 0 : v[v.size() / 2]; }
static std::string spread(std::vector<double> v)
{
    std::sort(v.begin(), v.end());
    if (v.empty()) return "-";
    return text("%6.2f [%5.2f %5.2f]", v[v.size() / 2], v[v.size() / 10], v[v.size() * 9 / 10]);
}

// A stand-in for the title's own work of a frame: arithmetic alone, in four orders
static id<MTLComputePipelineState> busy;
static id<MTLBuffer> busy_into;
static uint32_t busy_rounds = 64;
static NSArray *title()
{
    NSMutableArray *all = [NSMutableArray array];
    for (int i = 0; i < 4; i++) {
        id<MTLCommandBuffer> c = [queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
        [e setComputePipelineState:busy];
        [e setBuffer:busy_into offset:0 atIndex:0];
        [e setBytes:&busy_rounds length:4 atIndex:1];
        [e dispatchThreads:MTLSizeMake(1 << 18, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [e endEncoding];
        [c commit];
        [all addObject:c];
    }
    return all;
}

// name: what is compared. A is the graphics chip, B the Neural Engine, A B B A; `again`: a second net of the graphics chip in B's place, the control
static void bench(const char *folder, int W, int H, int SW, int SH, double seconds)
{
    Scene s(W, H, SW, SH, 4, false);
    Way a(false, folder, s), b(true, folder, s), again(false, folder, s);
    s.move(1);
    for (int k = 0; k < 24; k++) { a.picture(s, k % 4, k == 0, nothing); b.picture(s, k % 4, k == 0, nothing); again.picture(s, k % 4, k == 0, nothing); }
    std::vector<double> alone[3][2], loaded[3][2], net[2][2], parts[3];       // [A, B, A'][GPU ms, wall ms]; [network][chip, engine]
    int k = 0;
    const auto block = [&](Way &w, std::vector<double> *into, std::vector<double> *parts_of, bool load) {
        for (int i = 0; i < 8; i++, k++) @autoreleasepool {
            const Way::Took t = load ? w.picture(s, k % 4, false, title) : w.picture(s, k % 4, false, nothing);
            if (i < 2) continue;                                              // the chip comes up to speed
            into[0].push_back(t.gpu);
            into[1].push_back(t.wall);
            if (parts_of) { parts_of[0].push_back(t.first); parts_of[1].push_back(t.second); }
        }
    };
    const double part = seconds * 1e3 / 3;
    for (double began = now(); now() - began < part;) {                  // the whole step, nothing else to do
        block(a, alone[0], nullptr, false); block(b, alone[1], parts, false); block(b, alone[1], parts, false); block(a, alone[0], nullptr, false);
        block(again, alone[2], nullptr, false);
    }
    for (double began = now(); now() - began < part;) {                  // beside the title's work
        block(a, loaded[0], nullptr, true); block(b, loaded[1], nullptr, true); block(b, loaded[1], nullptr, true); block(a, loaded[0], nullptr, true);
        block(again, loaded[2], nullptr, true);
    }
    for (double began = now(); now() - began < part;) @autoreleasepool {  // the graphics chip's two networks by themselves
        double ms[2] = {};
        a.pieces(s, k++ % 4, ms);
        net[0][0].push_back(ms[0]);
        net[1][0].push_back(ms[1]);
    }
    printf("\n%dx%d from %dx%d, ms, median [10th 90th], %zu pictures a way\n", W, H, SW, SH, alone[0][0].size());
    printf("  network 1, the way between    chip (A) %s GPU    engine (B) %s wall, its warps with it\n", spread(net[0][0]).c_str(), spread(parts[0]).c_str());
    printf("  network 2, the blend          chip (A) %s GPU    engine (B) %s wall\n", spread(net[1][0]).c_str(), spread(parts[1]).c_str());
    const char *const name[3] = { "A  chip     ", "B  engine   ", "A' chip     " };
    for (int i = 0; i < 3; i++)
        printf("  whole step %s GPU %s   there after %s   beside the title's work, both done after %s\n", name[i], spread(alone[i][0]).c_str(), spread(alone[i][1]).c_str(), spread(loaded[i][1]).c_str());
    printf("  B / A: GPU %.3f, there after %.3f, beside the title %.3f     A' / A (control): %.3f, %.3f, %.3f\n",
           median(alone[1][0]) / median(alone[0][0]), median(alone[1][1]) / median(alone[0][1]), median(loaded[1][1]) / median(loaded[0][1]),
           median(alone[2][0]) / median(alone[0][0]), median(alone[2][1]) / median(alone[0][1]), median(loaded[2][1]) / median(loaded[0][1]));
    fflush(stdout);
}

int main(int, char **argv)
{
    @autoreleasepool {
        setvbuf(stdout, nullptr, _IOLBF, 0);
        device = MTLCreateSystemDefaultDevice();
        if (![device supportsFamily:MTLGPUFamily(1010)]) { printf("redstone-ways: skipped, no neural accelerators in this graphics chip\n"); return 0; }
        queue = [device newCommandQueue];
        behind = [device newCommandQueue];
        const char *folder = argv[1];
        const bool timed = !strcmp(argv[2], "bench");
        if (timed) {
            NSError *error = nil;
            id<MTLLibrary> library = [device newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal; kernel void busy(device float *o [[buffer(0)]], constant uint &n [[buffer(1)]], uint i [[thread_position_in_grid]]) {"
                                       " float4 x = float4(float(i & 7)); for (uint k = 0; k < n; k++) x = fma(x, float4(0.999f), float4(0.5f)); if (i < 1024) o[i] = x.x; }" options:nil error:&error];
            busy = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"busy"] error:&error];
            busy_into = [device newBufferWithLength:4096 options:MTLResourceStorageModePrivate];
            if (!busy || !busy_into) fail("the stand-in for the title was not made");
            // About 12 ms of the graphics chip for a frame of the stand-in
            for (int i = 0; i < 6; i++) {
                double ms = 0;
                for (id<MTLCommandBuffer> c in title()) ms += finish(c);
                busy_rounds = uint32_t(std::max(16.0, double(busy_rounds) * 12 / std::max(ms, 0.05)));
            }
            bench(folder, 1920, 1080, 1280, 720, 24);
            bench(folder, 2560, 1440, 1706, 960, 24);
            bench(folder, 3840, 2160, 2560, 1440, 24);
            return 0;
        }
        int bad = 0;
        // Two thirds of the size shown, then render sizes that no step of the plan divides evenly
        bad += check(folder, 1920, 1080, 1280, 720, 40);
        bad += check(folder, 1920, 1080, 961, 541, 10);
        bad += check(folder, 1920, 1080, 1919, 1079, 10);
        bad += check(folder, 2560, 1440, 1707, 961, 10);
        bad += check(folder, 3840, 2160, 2259, 1271, 8);
        const std::string list = argv[3];
        for (size_t at = 0; at < list.size();) {
            const size_t end = std::min(list.find(' ', at), list.size());
            int w = 0, h = 0;
            if (sscanf(list.substr(at, end - at).c_str(), "%dx%d", &w, &h) == 2) bad += check(folder, w, h, w * 2 / 3, h * 2 / 3, 8);
            at = end + 1;
        }
        printf("redstone-ways: %s\n", bad ? "FAIL" : "ok");
        return bad != 0;
    }
}
MM
/usr/bin/clang++ -arch arm64 -std=c++20 -mmacosx-version-min=15.0 -O2 -fobjc-arc -Wall -Wextra -I"$repo/bridge/metal" "$work/ways.mm" -framework Metal -framework Foundation -framework IOSurface -o "$work/ways"
[ "$mode" = test ] || echo "redstone-ways: $(sysctl -n machdep.cpu.brand_string), macOS $(sw_vers -productVersion), A: graphics chip (tensor operations), B: Neural Engine"
REDSTONE_WORKER_BIN="$work/worker" "$work/ways" "$work/rs" "$mode" "$more"
