#!/bin/sh
# SPDX-License-Identifier: GPL-3.0-or-later
# How AMD Redstone's two networks do on this Mac's Neural Engine, without the graphics chip and without a title:
#   bridge/redstone/neural.sh REDSTONE [--size 2560x1440] [--seconds 180] [--fps 30] [--processor] [--again] [--record] [--json]
# REDSTONE is the folder Setup makes out of AMD's file. neural.py writes the five models of that size to REDSTONE/neural/SIZE, macOS compiles them, and both networks run on
# made-up numbers as they would for a picture: first as fast as they go, then at the pace given, with the processor as busy as with a title: a chip that rests between two pictures gets slower. What the
# Neural Engine makes is held against what the processor makes of the same numbers. And it says up to how many frames a second a made picture is in time (bridge/metal/redstone-spare.h).
# --again: macOS compiles the models anew, as it has to after an update of itself. --processor: everything on the processor, to compare. The graphics chip gets no work; Core ML
# only looks up its name. 0: it works here. 1: it does not, and the line says why: the numbers are too far off, macOS gives the models to the processor instead, or it all takes too long.
set -e
folder="$1"
[ -n "$folder" ] || { echo "usage: $0 REDSTONE [--size 2560x1440] [--seconds 180] [--fps 30] [--processor] [--again] [--record] [--json]" >&2; exit 2; }
shift
here="$(cd "$(dirname "$0")" && pwd)"
size=1920x1080; before=; again=; quant=fp16; no_concat=; act_scale=; quant_all=; record=; on_proc=
for a in "$@"; do
    case "$before" in
        --size) size="$a" ;;
        --quant) quant="$a" ;;
        --act-scale) act_scale="$a" ;;
    esac
    [ "$a" != --again ] || again=1
    [ "$a" != --no-concat ] || no_concat=1
    [ "$a" != --quant-all ] || quant_all=1
    [ "$a" != --record ] || record=1
    [ "$a" != --processor ] || on_proc=1
    before="$a"
done
work="$(mktemp -d)"
trap 'rm -r "$work"' EXIT
# Models that another state of neural.py wrote, or that somebody changed, are made again.
make_opts="--quant $quant"
[ -z "$no_concat" ] || make_opts="$make_opts --no-concat"
[ -z "$quant_all" ] || make_opts="$make_opts --quant-all"
[ -z "$act_scale" ] || make_opts="$make_opts --act-scale $act_scale"
if [ "$quant" != fp16 ] || [ -n "$no_concat" ] || [ -n "$act_scale" ]; then
    said="$(/usr/bin/python3 -E -s -B "$here/neural.py" --make "$folder" $make_opts "$size")" || { echo "$said"; exit 1; }
    # Build untouched FP16 reference into $work/fp16 so quantized outputs are always compared to FP16 CPU ref.
    mkdir -p "$work/fp16/amd"
    ln -s "$folder/amd/model.bin" "$work/fp16/amd/model.bin"
    ln -s "$folder/redstone.json" "$work/fp16/redstone.json"
    [ ! -f "$folder/picture.metal" ] || ln -s "$folder/picture.metal" "$work/fp16/picture.metal"
    [ ! -f "$folder/clean.metal" ] || ln -s "$folder/clean.metal" "$work/fp16/clean.metal"
    /usr/bin/python3 -E -s -B "$here/neural.py" --make "$work/fp16" --quant fp16 "$size" > /dev/null
    ref_flag="--ref $work/fp16/neural/$size"
elif ! /usr/bin/python3 -E -s -B "$here/neural.py" --check "$folder" "$size" > /dev/null; then
    said="$(/usr/bin/python3 -E -s -B "$here/neural.py" --make "$folder" "$size")" || { echo "$said"; exit 1; }
elif [ -n "$again" ]; then
    for part in "$folder/neural/$size/"*.mlmodelc; do [ ! -d "$part" ] || rm -r "$part"; done
fi
cat > "$work/neural.mm" <<'MM'
#include "redstone-neural.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <ctime>
#include <mach/mach.h>
#include <memory>
#include <sys/resource.h>
#include <thread>
#include <unistd.h>
using namespace rsneural;
static double now() { return double(clock_gettime_nsec_np(CLOCK_UPTIME_RAW)) / 1e6; }
static double processor() { rusage r; getrusage(RUSAGE_SELF, &r); return double(r.ru_utime.tv_sec + r.ru_stime.tv_sec) * 1e3 + double(r.ru_utime.tv_usec + r.ru_stime.tv_usec) / 1e3; }
static double held() { task_vm_info_data_t t; mach_msg_type_number_t n = TASK_VM_INFO_COUNT; return task_info(mach_task_self(), TASK_VM_INFO, task_info_t(&t), &n) ? 0 : double(t.phys_footprint) / 1e6; }
static bool as_json = false;
static int non_ane_ops_total = -1;
static int audit_compute_plan(NSString *folder)
{
    int total = 0;
    MLModelConfiguration *cfg = [MLModelConfiguration new];
    cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
    if (@available(macOS 14.4, *)) {
        cfg.optimizationHints.reshapeFrequency = MLReshapeFrequencyHintInfrequent;
        const char *spec = getenv("HAYT_REDSTONE_NEURAL_SPEC");
        cfg.optimizationHints.specializationStrategy = (spec && !strcmp(spec, "fast"))
            ? MLSpecializationStrategyFastPrediction : MLSpecializationStrategyDefault;
        for (int p = 0; p < PARTS; p++) {
            @autoreleasepool {
                NSURL *url = [NSURL fileURLWithPath:[folder stringByAppendingPathComponent:[NSString stringWithFormat:@"%s.mlmodelc", told(p).name]]];
                __block MLComputePlan *plan = nil;
                __block NSError *err = nil;
                dispatch_semaphore_t sem = dispatch_semaphore_create(0);
                [MLComputePlan loadContentsOfURL:url configuration:cfg completionHandler:^(MLComputePlan *pl, NSError *e) {
                    plan = pl; err = e; dispatch_semaphore_signal(sem);
                }];
                dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
                if (!plan || !plan.modelStructure.program) { total = -1; break; }
                MLModelStructureProgramFunction *fn = plan.modelStructure.program.functions[@"main"];
                if (!fn) { total = -1; break; }
                int bad = 0;
                for (MLModelStructureProgramOperation *op in fn.block.operations) {
                    if ([op.operatorName isEqualToString:@"const"] || [op.operatorName isEqualToString:@"ios16.constexpr_affine_dequantize"]) continue;
                    MLComputePlanDeviceUsage *usage = [plan computeDeviceUsageForMLProgramOperation:op];
                    if (!usage || ![usage.preferredComputeDevice isKindOfClass:MLNeuralEngineComputeDevice.class]) {
                        bad++;
                        if (!as_json) printf("  CPU-FALLBACK %s: %s (%s)\n", told(p).name, op.operatorName.UTF8String, usage ? usage.preferredComputeDevice.description.UTF8String : "none");
                    }
                }
                total += bad;
            }
        }
    }
    return total;
}
[[noreturn]] static void no(const std::string &why)
{
    if (as_json) printf("{\"ok\":false,\"why\":\"%s\"}\n", [[@(why.c_str()) stringByReplacingOccurrencesOfString:@"\"" withString:@"'"] UTF8String]);
    else printf("AMD Redstone's networks do not run on the Neural Engine here: %s\n", why.c_str());
    exit(1);
}
template <typename F> static void each(Field &f, bool write, F what)
{
    CVPixelBufferLockBaseAddress(f.pixels, write ? 0 : kCVPixelBufferLock_ReadOnly);
    auto *p = static_cast<uint8_t *>(CVPixelBufferGetBaseAddress(f.pixels));
    for (size_t y = 0; y < size_t(f.shape.channels) * f.shape.height; y++) what(reinterpret_cast<__fp16 *>(p + y * f.row()), y);
    CVPixelBufferUnlockBaseAddress(f.pixels, write ? 0 : kCVPixelBufferLock_ReadOnly);
}
// Soft hills between 0 and 1 with a little noise, others in every channel, the same on every Mac
static void fill(Field &f)
{
    uint32_t r = 1;
    each(f, true, [&](__fp16 *row, size_t y) {
        const unsigned c = unsigned(y / f.shape.height), at = unsigned(y % f.shape.height);
        for (unsigned x = 0; x < f.shape.width; x++) {
            r = r * 1664525 + 1013904223;
            row[x] = __fp16(0.5f + 0.4f * sinf(float(x) * 0.05f + float(c)) * cosf(float(at) * 0.04f - float(c)) + float(r >> 24) / 5120);
        }
    });
}
// Mean distance, in percent of the mean size of the numbers: of the whole field, and of the worst square of 16 points in it. A model that macOS translated wrongly was
// right in every second square.
struct Off { double all, square; };
static Off off(Field &a, Field &b)
{
    std::vector<__fp16> kept;
    each(b, false, [&](__fp16 *row, size_t) { kept.insert(kept.end(), row, row + b.shape.width); });
    double sum = 0, size = 0;
    const unsigned wide = (a.shape.width + 15) / 16, high = (a.shape.height + 15) / 16;
    std::vector<double> squares(size_t(wide) * high);
    each(a, false, [&](__fp16 *row, size_t y) {
        double *const line = &squares[y % a.shape.height / 16 * wide];
        for (unsigned x = 0; x < a.shape.width; x++) { const double v = kept[y * a.shape.width + x], d = fabs(double(row[x]) - v); sum += d; line[x / 16] += d; size += fabs(v); }
    });
    if (!(size > 0) || !std::isfinite(sum)) return { 1e9, 1e9 };
    size /= double(a.shape.channels) * a.shape.width * a.shape.height;
    double worst = 0;
    for (size_t i = 0; i < squares.size(); i++) {
        const unsigned w = std::min(16u, a.shape.width - unsigned(i % wide) * 16), h = std::min(16u, a.shape.height - unsigned(i / wide) * 16);
        worst = std::max(worst, squares[i] / (double(a.shape.channels) * w * h));
    }
    return { 100 * sum / (double(a.shape.channels) * a.shape.width * a.shape.height) / size, 100 * worst / size };
}
struct Times {
    std::vector<double> all, part[2];
    static double at(std::vector<double> v, double where) { std::sort(v.begin(), v.end()); return v.empty() ? 0 : v[size_t(double(v.size() - 1) * where)]; }
    void picture(Networks &n)
    {
        std::string why;
        double sum = 0;
        for (int p = 0; p < 2; p++) {
            const double t = now();
            if (!(p ? n.second(why) : n.first(why))) no(why);
            part[p].push_back(now() - t);
            sum += part[p].back();
        }
        all.push_back(sum);
    }
};
int main(int argc, char **argv)
{
    @autoreleasepool {
        unsigned w = 1920, h = 1080;
        double seconds = 5, fps = 30;
        bool on_processor = false;
        NSString *ref_folder = nil;
        const char *record_out = nullptr;
        for (int i = 2; i < argc; i++) {
            const std::string a = argv[i];
            if (a == "--json") as_json = true;
            else if (a == "--again" || a == "--no-concat" || a == "--quant-all" || a == "--record") continue;
            else if (a == "--processor") on_processor = true;
            else if (i + 1 < argc && (a == "--quant" || a == "--act-scale")) { ++i; continue; }
            else if (i + 1 < argc && a == "--ref") ref_folder = @(argv[++i]);
            else if (i + 1 < argc && a == "--record-out") record_out = argv[++i];
            else if (i + 1 < argc && a == "--size") { if (sscanf(argv[++i], "%ux%u", &w, &h) != 2) no("what size is that?"); }
            else if (i + 1 < argc && a == "--seconds") seconds = atof(argv[++i]);
            else if (i + 1 < argc && a == "--fps") fps = std::max(1.0, atof(argv[++i]));
            else no("unknown: " + a);
        }
        NSString *folder = [NSString stringWithFormat:@"%s/neural/%ux%u", argv[1], w, h];
        std::string why;
        const double empty = held(), t0 = now();
        auto n = std::make_unique<Networks>();
        if (!n->open(folder, w, h, why, on_processor)) no(why);
        const double opened = now() - t0, memory = held() - empty;
        if (!on_processor) non_ane_ops_total = audit_compute_plan(folder);
        fill(n->in(Look));
        fill(n->in(Blend));
        Times fast, paced;
        const double c0 = processor();
        for (int i = 0; i < 60; i++) fast.picture(*n);
        const double cost = (processor() - c0) / 60;
        double wrong = 0, square = 0;
        const char *most = "";
        if (!on_processor) {
            auto other = std::make_unique<Networks>();
            if (!other->open(ref_folder ? ref_folder : folder, w, h, why, true)) no(why);
            // Each model by itself, on what the Neural Engine had. Because Flow4 aliases Flow3's
            // input/output IOSurfaces, re-run and compare Flow3 explicitly before Flow4 overwrites them.
            const auto check_part = [&](int p) {
                std::vector<__fp16> kept;
                each(n->in(p), false, [&](__fp16 *row, size_t) { kept.insert(kept.end(), row, row + n->in(p).shape.width); });
                each(other->in(p), true, [&](__fp16 *row, size_t y) { memcpy(row, &kept[y * other->in(p).shape.width], other->in(p).shape.width * sizeof *row); });
                if (!other->run(p, why)) no(why);
                for (int i = 0; i < 2 && told(p).out[i]; i++) {
                    const Off is = off(n->out(p, i), other->out(p, i));
                    wrong = std::max(wrong, is.all);
                    if (is.square > square) { square = is.square; most = told(p).name; }
                }
            };
            check_part(Look);
            check_part(Flow2);
            // Rebuild Flow3 input directly via Flow2 -> Moves::full, run & verify Flow3 before Flow4 aliases it.
            // Keep a single Moves instance alive so mv.flow carries from Flow3 into Flow4.
            {
                const Shape s = shape(Look, 0, w, h);
                Moves mv(s.width, s.height);
                {
                    Held p0(n->in(Look), false), f0(n->out(Look, 0), true), l1(n->out(Look, 1), false), i2(n->in(Flow2), true), o2(n->out(Flow2), false), i3(n->in(Flow3), true);
                    mv.take(p0.rows, f0.rows);
                    mv.half(l1.rows, i2.rows);
                    mv.full(o2.rows, i3.rows);
                }
                if (!n->run(Flow3, why)) no(why);
                check_part(Flow3);
                {
                    Held o3(n->out(Flow3), false), i4(n->in(Flow4), true);
                    mv.again(o3.rows, i4.rows);
                }
                if (!n->run(Flow4, why)) no(why);
                check_part(Flow4);
            }
            check_part(Blend);
        }
        // Without a title nothing keeps the processor awake, and it moves the pictures between the models: on an iPhone 15 Pro its part then took five times as long.
        std::atomic<bool> over{ false };
        std::thread busy[2];
        for (std::thread &t : busy) t = std::thread([&over] { for (volatile unsigned x = 0; !over; ) x = x + 1; });
        rs_deadline(3, 10);                         // as the thread that does it for the title has (fg-neural.h)
        const double begin = now();
        for (int i = 0; now() - begin < seconds * 1e3; i++) {
            const double next = begin + i * 1e3 / fps;
            if (next > now()) usleep(useconds_t((next - now()) * 1e3));
            paced.picture(*n);
            if (!as_json && (i + 1) % int(fps * 30) == 0) {
                std::vector<double> last(paced.all.end() - int(fps * 30), paced.all.end());
                printf("  after %3.0f s: %.2f ms for a picture, 99 of 100 within %.2f, the longest %.2f\n", (now() - begin) / 1e3, Times::at(last, .5), Times::at(last, .99), Times::at(last, 1));
                fflush(stdout);
            }
        }
        over = true;
        for (std::thread &t : busy) t.join();
        // Of three parts the best one: what else the Mac does for a moment is not the chip's, and this counts until the next update of macOS.
        double half = 1e9;
        for (size_t i = 0, n = paced.all.size(); i < 3; i++) if (n >= 3) half = std::min(half, Times::at({ paced.all.begin() + long(i * n / 3), paced.all.begin() + long((i + 1) * n / 3) }, .5));
        const std::string no_good = on_processor ? "" : refused(square, Times::at(fast.all, .5), cost, half);
        const bool good = no_good.empty();
        if (record_out) {
            if (FILE *rf = fopen(record_out, "wb")) {
                fprintf(rf, "{\"ok\":%s,\"paced\":%.2f}\n", good ? "true" : "false", half);
                fclose(rf);
            }
        }
        if (as_json) printf("{\"ok\":%s,\"ms\":%.2f,\"paced\":%.2f,\"worst\":%.2f,\"processor_ms\":%.2f,\"open_s\":%.2f,\"mb\":%.0f,\"off\":%.2f,\"non_ane_ops\":%d,\"why\":\"%s\"}\n", good ? "true" : "false", Times::at(fast.all, .5),
                            half, Times::at(paced.all, 1), cost, opened / 1e3, memory, square, non_ane_ops_total, no_good.c_str());
        else {
            printf("%ux%u, %s: opened in %.1f s, %.0f MB\n  one after the other: %.2f ms for a picture", w, h, on_processor ? "on the processor" : "on the Neural Engine", opened / 1e3, memory, Times::at(fast.all, .5));
            printf(", %.2f to find the way and %.2f to blend, %.2f ms of the processor for each", Times::at(fast.part[0], .5), Times::at(fast.part[1], .5), cost);
            printf("\n  %.0f in a second for %.0f s: %.2f ms, 99 of 100 within %.2f, the longest %.2f: in time for a title of up to %.0f frames a second\n", fps, seconds, half, Times::at(paced.all, .99), Times::at(paced.all, 1), rs_paces(half * 1e-3));
            if (!on_processor) printf("  %.2f %% off what the processor makes of the same numbers, %.2f %% in the worst square (%s): %s\n", wrong, square, most, good ? "good" : no_good.c_str());
        }
        return good ? 0 : 1;
    }
}
MM
/usr/bin/clang++ -arch arm64 -std=c++20 -mmacosx-version-min=15.0 -O2 -fobjc-arc -Wall -Wextra -I"$here/../metal" "$work/neural.mm" -framework CoreML -framework CoreVideo -framework IOSurface -framework Foundation -o "$work/neural"
record_flag=
if [ -n "$record" ] && [ -z "$on_proc" ] && [ "$quant" = fp16 ] && [ -z "$no_concat" ] && [ -z "$act_scale" ] && [ -z "$quant_all" ]; then
    record_flag="--record-out $work/result.json"
fi
set +e
"$work/neural" "$folder" $ref_flag $record_flag "$@"
rc=$?
set -e
if [ -n "$record_flag" ] && [ -f "$work/result.json" ]; then
    /usr/bin/python3 -E -s -B - "$here/neural.py" "$folder" "$size" "$work/result.json" <<'PY' >/dev/null
import json, subprocess, sys
script, folder, size, res_path = sys.argv[1:5]
res = json.loads(open(res_path).read())
cmd = [sys.executable, '-E', '-s', '-B', script, '--record', folder, size]
if res.get('ok'):
    cmd += ['--ok', '--paced', str(res.get('paced', 0))]
else:
    cmd += ['--fail']
r = subprocess.run(cmd)
sys.exit(r.returncode)
PY
fi
exit "$rc"
