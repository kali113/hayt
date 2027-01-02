#!/bin/sh
# Compile the local, pinned FSR4 runtime. No installation, fetching or model generation.
#   sh build.sh --check <folder>   only says (by its exit code) whether the folder holds a supported source
set -eu
check=0
if [ "$#" -eq 2 ] && [ "$1" = --check ]; then
    check=1
    shift
    set -- "$1" ""
    [ -d "$1/src" ] || exit 1
elif [ "$#" -ne 2 ] || [ ! -d "$1/src" ] || [ ! -d "$1/build" ]; then
    echo 'Usage: sh build.sh /absolute/path/to/fsr4-native-macos /path/to/adapter.o' >&2
    echo '       sh build.sh --check /absolute/path/to/fsr4-native-macos' >&2
    exit 2
fi
root=$(cd "$1" && pwd -P)
here=$(cd "$(dirname "$0")" && pwd -P)
out=$2
tmp=--check
if [ "$check" = 0 ]; then
    dest=$(dirname "$out")
    tmp=$(mktemp -d "$dest/.hayt-fsr4.XXXXXXXX")
    trap 'rm -rf "$tmp"' EXIT
fi

# Supported source is fsr4-native-macos at v5.3 (4.1.2 INT8 Lite + 4.1.1 +
# reduced-grid path). Copy only verified sources. Insert the upstream encoder
# into Hayt's existing fence chain and disallow running graph preparation
# subprocesses.
python3 - "$root" "$tmp" "$here" <<'PY'
import hashlib
from pathlib import Path
import sys

root = Path(sys.argv[1])
check = sys.argv[2] == "--check"
out = Path(sys.argv[2])
manifest = """ba33b860b0a4686a0b57702315b30b24cb6c93e619b503a847e59792770a5762  src/fsr41x/fsr411_runtime.h
d921446ad45ae98562c8b2e96f41389e960453afb106390d910eea4e1037a8ba  src/fsr41x/fsr412_session.inc
865e5c4af516f0419bf84a399456cb2707fb9f3d2923ab3235888abca11d29e8  src/fsr41x/shaders/fsr411_mpp.metal
fc5cfe7ead42348be7ad9950c6c3b3f43799667b650d0d7dd201358a1ec73286  src/fsr41x/shaders/fsr411_simd.metal
afda6b32cd4f3f02ce7d84084e31a46b7a121c4d8191c1c979e1bc08beb3b436  src/fsr41x/shaders/fsr411_helpers.metal
381ceba4d69d3083397536c337694085da4af12dac88a4b0672abd2b389ac322  src/fsr41x/fsr411_mpp_policy.h
452e465d5878f1627052ec0f88dc2e661b68080c76c4be7b9048d044eb452569  src/fsr41x/fsr411_model.h
2e345c14d57bca459416381d08088960e6bad5139967e0384631ba8e25cfb77f  src/fsr41x/fsr412_neural_tile.h
2e5cc01aec6f919e39773b896adbcd77047758629bca6efb040b982b2158f872  src/fsr41x/fsr41x_reduced_grid.h
867f733a9f60cf565bdda7e6edeb05c7d569bb80069b583994a5e766c0882f33  src/fsr41x/fsr411_simd_weights.h
771f8806e4cbfc2edeb2df0123f8448ce22692b19a159ccf9c7f89ff0adf93c7  src/fsr41x/fsr411_scratch_layout.h
486daef1dc04f9ec801279b742f20f2a20ece17c98025b588a78d6fc6097466e  src/common/fsr4_input.h
83865571ce5630f98485b5541528617fb64f2398cf4ad4e251f62ad3de689a85  src/common/fsr4_log.h
b246624677133ecd3740923965db87dcf310f659f6618e6f7963ca482566805e  src/fsr41x/shaders/fsr41x_reduced_grid.metal
07d85b5152a616bf9c8d8e7df44b15ce73c2b26cf1aa71719893f7da81c3b438  src/fsr41x/shaders/fsr41x_rg_heads_mpp.metal
"""
for line in manifest.splitlines():
    sha, name = line.split()
    try:
        data = (root / name).read_bytes()
    except OSError:
        data = b""
    if hashlib.sha256(data).hexdigest() != sha:
        sys.exit(f"Hayt FSR4 requires FSR4Mac v5.3 for {name}: {root} is outdated or unsupported"
                 " (reinstall via System -> FSR 4 upscaler or sh bridge/fsr4/install.sh)")
    if not check and name.endswith((".h", ".inc")):
        (out / Path(name).name).write_bytes(data)
if check:
    sys.exit(0)
# GRAPH_V5: the fsr41x layout, with the reduced-grid options.
(out / "hayt_version.h").write_text("#define HAYT_FSR4_GRAPH_V5 1\n#define HAYT_FSR4_WIDE 0\n")

path = out / "fsr411_runtime.h"
source = path.read_text()
targets = "if (!ensure_targets(view, *session, p, frame, options, prepareColor, rgGeom, rgPre, rgZeroTargets,"
color_size = "p.rw,p.rh,metal4)"
# One invalid HDR sample can poison both the exposure reduction and history.
# Reuse the runtime's region copy, tracked scratch textures and barrier. Only
# scene color gets the finite check. A half source needs no wider staging.
finite_color = """
kernel void hayt_color(texture2d<float, access::read> src [[texture(0)]],
                         texture2d<float, access::write> dst [[texture(1)]],
                         constant Region &r [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {
    if (any(p >= r.source.zw)) return;
    uint4 bits = as_type<uint4>(src.read(p + r.source.xy));
    bool4 bad = (bits & 0x7f800000u) == 0x7f800000u;
    dst.write(as_type<float4>(select(bits, uint4(0), bad)), p + r.destination.xy);
}
"""
for old, new in [
    (targets,
     """if (frame.color.pixelFormat == MTLPixelFormatRGBA16Float ||
            frame.color.pixelFormat == MTLPixelFormatRGBA32Float ||
            frame.color.pixelFormat == MTLPixelFormatRG11B10Float)
            p.copyMask |= FSR4_INPUT_COPY_COLOR;
        """ + targets),
    ("fit(v.colorCopy,MTLPixelFormatRGBA32Float," + color_size,
     """fit(v.colorCopy,
            f.color.pixelFormat == MTLPixelFormatRGBA16Float ? MTLPixelFormatRGBA16Float : MTLPixelFormatRGBA32Float,
            """ + color_size),
    ('"fsr411_copy","fsr411_copy_depth",', '"fsr411_copy","hayt_color","fsr411_copy_depth",'),
    ('depth?"fsr411_copy_depth":"fsr411_copy"', 'depth?"fsr411_copy_depth":tag=="copyColor"?"hayt_color":"fsr411_copy"'),
    ("MTLCompileOptions *co=[MTLCompileOptions new]; co.languageVersion=MTLLanguageVersion2_3;",
     'source = [source stringByAppendingString:[NSString stringWithUTF8String:R"msl(' + finite_color + ')msl"]];\n'
     '        MTLCompileOptions *co=[MTLCompileOptions new]; co.languageVersion=MTLLanguageVersion2_3;'),
    ("struct Frame {", "struct Frame {\n    id<MTLFence> fence = nil;"),
    ("if (m4) queue_before(enc);", "if (frame.fence) [enc waitForFence:frame.fence];\n            if (m4) queue_before(enc);"),
    ("if (m4) queue_after(enc);", "if (frame.fence) [enc updateFence:frame.fence];\n            if (m4) queue_after(enc);"),
    ("@try { [enc endEncoding]; } @catch (NSException *) {}\n            return fail(",
     "@try { if (frame.fence) [enc updateFence:frame.fence]; [enc endEncoding]; } @catch (NSException *) {}\n            return fail(")
]:
    if source.count(old) != 1:
        sys.exit("Hayt FSR4 encountered an incompatible runtime layout")
    source = source.replace(old, new)
# Hayt's version of the simdgroup kernels (M1 to M4): the same output byte for byte in less time.
sys.dont_write_bytecode = True
sys.path.insert(0, sys.argv[3])
from simd_kernels import patch
source = patch(source, Path(sys.argv[3]), out)
start = source.index("    bool run(NSArray<NSString *> *args,")
end = source.index("\n    }", start)
source = source[:start] + """    bool run(NSArray<NSString *> *, std::string &error) {
        error = "Hayt FSR4 requires a prepared local graph";
        return false;""" + source[end:]
if "NSTask" in source or "executableURL" in source:
    sys.exit("Unexpected external task runner in native FSR runtime")
path.write_text(source)
PY
[ "$check" = 0 ] || exit 0

cat > "$tmp/hayt_fsr4.h" <<'HEADER'
#pragma once
#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>
#import <objc/message.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// All textures use origin (0,0). Color is linear, motion is previous minus
// current in pixels after scaling, jitter in input pixels. Output is RGBA16F.
// The caller owns a retained, uncommitted command buffer on one serial queue.
// owner is a stable identity for one temporal stream, never dereferenced.
typedef struct HaytFSR4Frame {
    const void *owner;
    __unsafe_unretained id<MTLTexture> color, depth, motion, output, exposure;
    __unsafe_unretained id<MTLFence> fence;
    uint32_t inWidth, inHeight, outWidth, outHeight;
    float jitterX, jitterY, mvScaleX, mvScaleY, preExposure;
    int reset, depthReversed, jitteredMV, outputResMV, autoExposure;
} HaytFSR4Frame;

// Returns 1 for an encoded neural frame, 0 to run the unchanged fallback.
// Neither entry commits the buffer. Call invalidate on a skipped frame.
int hayt_fsr4_encode_frame(id<MTLCommandBuffer> cb, const HaytFSR4Frame *frame);
int hayt_fsr4_encode(id<MTLCommandBuffer> cb, id<MTLFXTemporalScaler> scaler, uint64_t flags);
// The same frame on a Metal 4 command buffer that has no encoder open, in line with the caller's own work on its
// queue (`key` is that queue: a change of queue starts the stream again). The frame's fence must be nil: the port
// orders itself against the queue with barriers. The caller keeps the textures alive until the buffer completes.
int hayt_fsr4_encode_mtl4(id cb4, id key, id<MTLDevice> device, const HaytFSR4Frame *frame);
void hayt_fsr4_invalidate(void);
// Makes ahead what the first frame would otherwise make (kernels, weights, pipelines), for the kind of frame an earlier
// run left in the file `path`, and keeps this run's kind there for the next one. Blocks: call it on a thread of its
// own. Without the file, or for a frame of another kind, the first frame makes them as before (HAYT_FSR4_PREPARE=0:
// always). Adapted from earlier GPL-3.0-or-later projects (see NOTICE).
void hayt_fsr4_prepare(id<MTLDevice> device, NSString *path);
// Classifies a failed Metal 3 command buffer error. Returns 0 when ignored as an
// innocent victim of another queue's recovery (scheduling history reset), 1 when
// FSR 4 is disabled for the session.
int hayt_fsr4_note_cb_error(NSError *error);

#ifdef __cplusplus
}
#endif
HEADER

arch="${HAYT_BRIDGE_ARCH:-x86_64}"
case "$arch" in
    arm64|aarch64) arch=arm64 ;;
    x86_64) ;;
    *) echo "unsupported HAYT_BRIDGE_ARCH: $arch" >&2; exit 2 ;;
esac
/usr/bin/clang++ -arch "$arch" -std=c++17 -fobjc-arc -mmacosx-version-min=26.0 \
    -O2 -fvisibility=hidden -I"$tmp" -c -x objective-c++ - -o "$tmp/adapter.o" <<'SOURCE'
#include "hayt_fsr4.h"
#include "hayt_version.h"
#include "fsr411_runtime.h"
#include <atomic>
#include <mutex>
#include <memory>
#include <unistd.h>

namespace {
struct State {
    __strong id queue;
    const void *owner = nullptr;
    fsr411::Runtime runtime;
    fsr411::View view;
    fsr411::Options options;
    // Simdgroup kernels that cannot be set up on this GPU would be compiled again for every frame: until a first
    // frame is encoded, three failures in a row leave one try in 300 frames.
    unsigned failures = 0, waited = 0;
    bool encoded = false;
    // Made by hayt_fsr4_prepare: the first real frame's queue takes it over.
    bool prepared = false;

    State(id q, id<MTLDevice> device, const std::string &root, const std::string &mode)
        : queue(q), runtime(device, root, root + "/build") {
        options.allowCompile = false;
#if HAYT_FSR4_GRAPH_V5
        // The port's reduced grid: the same model and weights on a coarser grid every frame, with its own final
        // pass (cheaper, and lossy). Never a skipped frame: frame generation takes every picture.
        options.reducedGrid.enabled = mode == "lite-rg" || mode == "full-rg";
#endif
        // HAYT_FSR4_MODE: which of the port's models upscales. Each needs its own prepared graphs.
        options.modelLite = mode == "lite" || mode == "lite-pixfix" || mode == "lite-rg";
        options.pixelFix = mode == "lite-pixfix";
        options.profile = mode == "full" || mode == "full-rg" ? fsr411::Profile::ExactFast
            : mode == "full-exact" ? fsr411::Profile::Exact
            : mode == "full-lossy" ? fsr411::Profile::Lossy : fsr411::Profile::Int8Lite;
        // Apple GPU family 10 (M5) has INT8 tensor instructions. M1 to M4 run the same model through the port's
        // simdgroup kernels. Never Auto: it can fall through to the scalar kernels, far too slow for play.
        options.backend = [device supportsFamily:static_cast<MTLGPUFamily>(1010)]
            ? fsr411::Backend::Native : fsr411::Backend::Simd;
    }
};

// lite: FSR 4.1.2 INT8 Lite. lite-pixfix: the same with the port's pixelization fix. full: the FSR 4.1.1 model
// with fast pre and post math. full-exact: the same with exact math. full-lossy: the 4.1.1 model run on fewer frames.
// lite-rg and full-rg: the Lite and the full model on the port's reduced grid, which its v4.7 release brought.
const char *requested_mode() {
    const char *mode = getenv("HAYT_FSR4_MODE");
    if (!mode || !*mode) return "lite";
    for (const char *known : {"lite", "lite-pixfix", "full", "full-exact", "full-lossy",
#if HAYT_FSR4_GRAPH_V5
                              "lite-rg", "full-rg",
#endif
                              })
        if (!strcmp(mode, known)) return known;
    return nullptr;
}

std::mutex gate;
std::unique_ptr<State> active;
std::atomic<bool> gpuFailed{false};
std::atomic<bool> resetHistory{false};

long iogpu_error_code(NSError *err, int depth) {
    if (!err || depth > 4) return 0;
    if ([err.domain isEqualToString:@"IOGPUCommandQueueErrorDomain"]) return (long)err.code;
    NSError *under = err.userInfo[NSUnderlyingErrorKey];
    if ([under isKindOfClass:[NSError class]]) {
        long c = iogpu_error_code(under, depth + 1);
        if (c) return c;
    }
    NSArray *multi = err.userInfo[NSMultipleUnderlyingErrorsKey];
    if ([multi isKindOfClass:[NSArray class]]) {
        for (id item in multi) {
            if ([item isKindOfClass:[NSError class]]) {
                long c = iogpu_error_code((NSError *)item, depth + 1);
                if (c) return c;
            }
        }
    }
    return 0;
}

bool is_innocent_victim(NSError *err) {
    if (!err) return false;
    if (iogpu_error_code(err, 0) == 5) return true;
    if ([err.domain isEqualToString:MTLCommandBufferErrorDomain]) {
        if (err.code == 5) return true;
        if (err.code == MTLCommandBufferErrorInternal) {
            NSString *desc = err.localizedDescription;
            if (desc && [desc containsString:@"kIOGPUCommandBufferCallbackErrorInnocentVictim"])
                return true;
        }
    }
    return false;
}

// What the prepared kernels and the stand-in textures follow from; as kept on disk.
struct FrameKind {
    uint32_t version, inWidth, inHeight, outWidth, outHeight, color, depth, motion, exposure;
    uint32_t depthReversed, jitteredMV, outputResMV, autoExposure;
};
constexpr uint32_t kFrameKindVersion = 1;
__strong NSString *kindPath = nil;

FrameKind kind_of(const HaytFSR4Frame &f) {
    return {kFrameKindVersion, f.inWidth, f.inHeight, f.outWidth, f.outHeight, uint32_t(f.color.pixelFormat),
            uint32_t(f.depth.pixelFormat), uint32_t(f.motion.pixelFormat), uint32_t(f.exposure ? f.exposure.pixelFormat : 0),
            uint32_t(!!f.depthReversed), uint32_t(!!f.jitteredMV), uint32_t(!!f.outputResMV), uint32_t(!!f.autoExposure)};
}

// Keeps `f`'s kind for the next start, off the frame's thread, when it is not the one kept last.
void keep_kind(const HaytFSR4Frame &f) {
    static FrameKind last = {};
    const FrameKind now = kind_of(f);
    if (!kindPath || !memcmp(&last, &now, sizeof now)) return;
    last = now;
    NSData *bytes = [NSData dataWithBytes:&now length:sizeof now];
    NSString *path = kindPath;
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^{ [bytes writeToFile:path atomically:YES]; });
}

int skip(const char *reason) {
    if (active) active->view.invalidate();
    static std::string last;
    static unsigned warnings = 0;
    if (warnings < 8 && last != reason) {
        fprintf(stderr, "hayt_fsr4: fallback (%s)\n", reason);
        last = reason;
        ++warnings;
    }
    return 0;
}

Fsr4InputSurface surface(id<MTLTexture> tex) {
    return {uint32_t(tex.width), uint32_t(tex.height), 0, 0};
}

bool readable(id<MTLTexture> t) {
    return t && !t.framebufferOnly && (!t.usage || (t.usage & MTLTextureUsageShaderRead));
}

// `m4`: `anycb` is a Metal 4 command buffer of the queue `key`; otherwise a Metal 3 one, whose queue is the key.
int encode(id anycb, id key, id<MTLDevice> device, bool m4, const HaytFSR4Frame &f) {
    if (gpuFailed.load(std::memory_order_acquire)) return skip("GPU command failed");
    if (resetHistory.exchange(false, std::memory_order_acq_rel) && active)
        active->view.invalidate();
    id<MTLCommandBuffer> cb = m4 ? nil : (id<MTLCommandBuffer>)anycb;
    if (!f.owner || !anycb || !key || !device)
        return skip("invalid stream, fence or command buffer");
    if (m4 ? f.fence != nil
           : (cb.status != MTLCommandBufferStatusNotEnqueued || !cb.retainedReferences ||
              (f.fence && f.fence.device != cb.device)))
        return skip("invalid stream, fence or command buffer");
    if (!readable(f.color) || !readable(f.depth) || !readable(f.motion) ||
        (f.exposure && !readable(f.exposure)) || f.output == f.color ||
        f.output == f.depth || f.output == f.motion || f.output == f.exposure ||
        f.output.pixelFormat != MTLPixelFormatRGBA16Float || f.output.framebufferOnly ||
        (f.output.usage && !(f.output.usage & MTLTextureUsageShaderWrite)))
        return skip("incompatible input or output textures");
    // The graph reads floating-point views. In particular packed R32Uint
    // scene color must already have been reinterpreted as RGB9E5Float.
    switch (f.color.pixelFormat) {
        case MTLPixelFormatRGBA16Float: case MTLPixelFormatRGBA32Float:
        case MTLPixelFormatRGB9E5Float: case MTLPixelFormatRG11B10Float:
        case MTLPixelFormatRGBA8Unorm: case MTLPixelFormatBGRA8Unorm:
        case MTLPixelFormatRGBA8Unorm_sRGB: case MTLPixelFormatBGRA8Unorm_sRGB:
            break;
        default: return skip("unsupported scene color format");
    }
    switch (f.depth.pixelFormat) {
        case MTLPixelFormatDepth32Float: case MTLPixelFormatDepth32Float_Stencil8:
        case MTLPixelFormatDepth16Unorm: case MTLPixelFormatR32Float:
        case MTLPixelFormatR16Float: case MTLPixelFormatR16Unorm:
            break;
        default: return skip("unsupported depth format");
    }
    switch (f.motion.pixelFormat) {
        case MTLPixelFormatRG16Float: case MTLPixelFormatRG32Float:
        case MTLPixelFormatRG16Snorm: case MTLPixelFormatRGBA16Float:
        case MTLPixelFormatRGBA32Float:
            break;
        default: return skip("unsupported signed motion format");
    }
    if (f.exposure && (f.autoExposure || f.exposure.width != 1 || f.exposure.height != 1 ||
        (f.exposure.pixelFormat != MTLPixelFormatR16Float && f.exposure.pixelFormat != MTLPixelFormatR32Float)))
        return skip("incompatible exposure");
    if (!f.inWidth || !f.inHeight || f.outWidth < f.inWidth || f.outHeight < f.inHeight ||
        f.outWidth != f.output.width || f.outHeight != f.output.height ||
        !f.mvScaleX || !f.mvScaleY)
        return skip("invalid resolution or motion scale");
    if (active && active->prepared && active->queue != key) {
        active->queue = key;
        active->prepared = false;
    }
    if (!active || active->queue != key) {
        std::string rootPath;
        const char *envRoot = getenv("HAYT_FSR4_ROOT");
        if (envRoot && *envRoot == '/') {
            rootPath = envRoot;
        } else if (const char *home = getenv("HOME"); home && *home == '/') {
            std::string def = std::string(home) + "/Library/Application Support/Hayt/fsr4-native-macos-v5.3";
            if (access((def + "/build/fsr412_native_1080").c_str(), R_OK) == 0 &&
                access((def + "/src/fsr41x/shaders/fsr41x_rg_heads_mpp.metal").c_str(), R_OK) == 0)
                rootPath = std::move(def);
        }
        if (rootPath.empty()) return skip("set HAYT_FSR4_ROOT to the native runtime folder");
        const char *model = requested_mode();
        if (!model) return skip("unknown HAYT_FSR4_MODE (lite-rg and full-rg need the port's v5.3 release:"
                                " sh bridge/fsr4/install.sh)");
#if HAYT_FSR4_GRAPH_V5
        if (!strcmp(model, "lite-rg") &&
            access((rootPath + "/build/rg_heads_lite_normal.bin").c_str(), R_OK) != 0) {
            fprintf(stderr, "hayt_fsr4: lite-rg weights missing, falling back to lite\n");
            model = "lite";
        }
#endif
        active = std::make_unique<State>(key, device, rootPath.c_str(), model);
    }

    auto &s = *active;
    if (s.owner != f.owner) {
        s.view.invalidate();
        s.owner = f.owner;
    }
    if (s.options.backend == fsr411::Backend::Simd && !s.encoded && s.failures >= 3 && ++s.waited % 300)
        return skip("setup failed, trying again now and then");
    fsr411::Frame frame;
    frame.color = f.color;
    frame.depth = f.depth;
    frame.motion = f.motion;
    frame.output = f.output;
    frame.exposure = f.exposure;
    frame.fence = f.fence;
    Fsr4InputDesc &i = frame.input;
    i.geometry.color = surface(f.color);
    i.geometry.depth = surface(f.depth);
    i.geometry.motion = surface(f.motion);
    i.geometry.output = surface(f.output);
    i.geometry.maxInputWidth = i.geometry.color.width;
    i.geometry.maxInputHeight = i.geometry.color.height;
    i.rw = f.inWidth;
    i.rh = f.inHeight;
    i.uw = f.outWidth;
    i.uh = f.outHeight;
    i.jitterX = f.jitterX;
    i.jitterY = f.jitterY;
    i.mvScaleX = f.mvScaleX;
    i.mvScaleY = f.mvScaleY;
    i.preExposure = f.preExposure;
    i.reset = f.reset;
    i.depthReversed = f.depthReversed;
    i.jitteredMV = f.jitteredMV;
    i.outputResMV = f.outputResMV;
    i.autoExposure = f.autoExposure;
    i.hasExposureTexture = f.exposure != nil;
    i.inputContentProperties = i.rw != f.color.width || i.rh != f.color.height;

    std::string error;
    if (!s.runtime.encode(anycb, s.view, frame, s.options, error)) {
        ++s.failures;
        return skip(error.c_str());
    }
    s.encoded = true;
    keep_kind(f);
    static std::string last;
    if (last != s.view.variantKey) {
        last = s.view.variantKey;
#if HAYT_FSR4_WIDE
        fprintf(stderr, "hayt_fsr4: encoded %s (%s) inline=%d wide=%d tensor=%d tuned=%u features=%x rg=%d\n",
                last.c_str(), s.view.backendLabel.c_str(), (int)s.view.inlineTileColor, (int)s.view.widePost,
                (int)s.view.preTensorProjection, s.view.mppFastPasses, s.view.mppFeatures, s.view.rgActive);
#elif HAYT_FSR4_GRAPH_V5
        fprintf(stderr, "hayt_fsr4: encoded %s (%s) tuned=%u features=%x rg=%d\n",
                last.c_str(), s.view.backendLabel.c_str(), s.view.mppFastPasses, s.view.mppFeatures, s.view.rgActive);
#else
        fprintf(stderr, "hayt_fsr4: encoded %s (%s)\n", last.c_str(), s.view.backendLabel.c_str());
#endif
    }
    // A Metal 4 buffer reports through its commit's feedback, which is the caller's.
    if (!m4) [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
        if (done.status == MTLCommandBufferStatusError)
            hayt_fsr4_note_cb_error(done.error);
    }];
    return 1;
}
} // namespace

void hayt_fsr4_invalidate(void) {
    std::lock_guard<std::mutex> lock(gate);
    if (active) active->view.invalidate();
}

int hayt_fsr4_note_cb_error(NSError *error) {
    if (gpuFailed.load(std::memory_order_acquire)) return 1;
    if (is_innocent_victim(error)) {
        resetHistory.store(true, std::memory_order_release);
        static std::atomic<unsigned> victimLogs{0};
        if (victimLogs.fetch_add(1) < 8)
            fprintf(stderr, "hayt_fsr4: ignoring innocent-victim GPU error (%s); resetting history\n",
                    error.localizedDescription.UTF8String ?: "unknown");
        return 0;
    }
    if (!gpuFailed.exchange(true, std::memory_order_acq_rel))
        fprintf(stderr, "hayt_fsr4: disabling after GPU error %s\n",
                error ? (error.localizedDescription.UTF8String ?: "unknown") : "unknown");
    return 1;
}

static int encode_guarded(id cb, id key, id<MTLDevice> device, bool m4, const HaytFSR4Frame *f) {
    std::lock_guard<std::mutex> lock(gate);
    const char *mode = getenv("HAYT_FSR4");
    if (!mode || !strcmp(mode, "0") || !*mode) {
        if (active) active->view.invalidate();
        return 0;
    }
    if (!f) return skip("missing frame");
    if (strcmp(mode, "1") && strcmp(mode, "412")) return skip("unknown HAYT_FSR4 mode");
    @try {
        try {
            return encode(cb, key, device, m4, *f);
        } catch (const std::exception &e) {
            return skip(e.what());
        }
    } @catch (NSException *exception) {
        return skip(exception.reason.UTF8String);
    }
}

void hayt_fsr4_prepare(id<MTLDevice> device, NSString *path) {
    const char *on = getenv("HAYT_FSR4_PREPARE");
    if (!device || !path || (on && !strcmp(on, "0"))) return;
    std::lock_guard<std::mutex> lock(gate);
    kindPath = path;
    if (active) return;
    FrameKind k = {};
    NSData *kept = [NSData dataWithContentsOfFile:path];
    if (kept.length != sizeof k) return;
    memcpy(&k, kept.bytes, sizeof k);
    if (k.version != kFrameKindVersion || !k.inWidth || !k.inHeight || k.outWidth < k.inWidth || k.outHeight < k.inHeight ||
        k.outWidth > 8192 || k.outHeight > 8192)
        return;
    const uint64_t began = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    int ok = 0;
    @autoreleasepool {
        @try {
            try {
                auto texture = [&](uint32_t format, uint32_t w, uint32_t h, MTLTextureUsage usage) {
                    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:(MTLPixelFormat)format
                                                                                                 width:w height:h mipmapped:NO];
                    d.storageMode = MTLStorageModePrivate;
                    d.usage = usage;
                    return [device newTextureWithDescriptor:d];
                };
                id<MTLTexture> color = texture(k.color, k.inWidth, k.inHeight, MTLTextureUsageShaderRead);
                id<MTLTexture> depth = texture(k.depth, k.inWidth, k.inHeight, MTLTextureUsageShaderRead);
                const bool wide = k.outputResMV;
                id<MTLTexture> motion = texture(k.motion, wide ? k.outWidth : k.inWidth, wide ? k.outHeight : k.inHeight,
                                                MTLTextureUsageShaderRead);
                id<MTLTexture> output = texture(MTLPixelFormatRGBA16Float, k.outWidth, k.outHeight,
                                                MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite);
                id<MTLTexture> exposure = k.exposure ? texture(k.exposure, 1, 1, MTLTextureUsageShaderRead) : nil;
                id<MTLCommandQueue> queue = [device newCommandQueue];
                // Recorded and dropped, never committed: only what recording it makes is wanted.
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                static char stream;
                HaytFSR4Frame f = {};
                f.owner = &stream;
                f.color = color;
                f.depth = depth;
                f.motion = motion;
                f.output = output;
                f.exposure = exposure;
                f.inWidth = k.inWidth;
                f.inHeight = k.inHeight;
                f.outWidth = k.outWidth;
                f.outHeight = k.outHeight;
                f.mvScaleX = f.mvScaleY = f.preExposure = 1;
                f.reset = 1;
                f.depthReversed = k.depthReversed;
                f.jitteredMV = k.jitteredMV;
                f.outputResMV = k.outputResMV;
                f.autoExposure = k.autoExposure;
                if (queue && cb && color && depth && motion && output) ok = encode(cb, queue, device, false, f);
            } catch (const std::exception &e) {
                skip(e.what());
            }
        } @catch (NSException *exception) {
            skip(exception.reason.UTF8String);
        }
        if (ok) {
            // The stream starts as new: its targets and slots were the dropped buffer's.
            active->view = fsr411::View();
            active->owner = nullptr;
            active->prepared = true;
        } else {
            active.reset();
        }
    }
    fprintf(stderr, "hayt_fsr4: prepared ahead for %ux%u -> %ux%u in %.0f ms (HAYT_FSR4_PREPARE)%s\n", k.inWidth, k.inHeight,
            k.outWidth, k.outHeight, (clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - began) / 1e6, ok ? "" : ": failed");
}

int hayt_fsr4_encode_frame(id<MTLCommandBuffer> cb, const HaytFSR4Frame *f) {
    return encode_guarded(cb, cb.commandQueue, cb.device, false, f);
}

int hayt_fsr4_encode_mtl4(id cb4, id key, id<MTLDevice> device, const HaytFSR4Frame *f) {
    return encode_guarded(cb4, key, device, true, f);
}

int hayt_fsr4_encode(id<MTLCommandBuffer> cb, id<MTLFXTemporalScaler> scaler, uint64_t flags) {
    if (!scaler) return hayt_fsr4_encode_frame(cb, nullptr);
    if (scaler.reactiveMaskTexture) {
        std::lock_guard<std::mutex> lock(gate);
        return skip("reactive mask requires the original scaler");
    }
    HaytFSR4Frame f = {};
    f.owner = (__bridge const void *)scaler;
    f.color = scaler.colorTexture;
    f.depth = scaler.depthTexture;
    f.motion = scaler.motionTexture;
    f.output = scaler.outputTexture;
    // The MetalFX path can substitute a unit texture to avoid black frames
    // from non-finite highlights. Keep that workaround local to MetalFX.
    // FidelityFX enable-auto-exposure is a context flag, even when the
    // fallback has already been configured with that dummy texture.
    f.exposure = (flags & 0x20u) ? nil : scaler.exposureTexture;
    f.fence = scaler.fence;
    f.inWidth = (uint32_t)scaler.inputContentWidth;
    f.inHeight = (uint32_t)scaler.inputContentHeight;
    f.outWidth = (uint32_t)scaler.outputWidth;
    f.outHeight = (uint32_t)scaler.outputHeight;
    f.jitterX = scaler.jitterOffsetX;
    f.jitterY = scaler.jitterOffsetY;
    f.mvScaleX = scaler.motionVectorScaleX;
    f.mvScaleY = scaler.motionVectorScaleY;
    f.preExposure = scaler.preExposure;
    f.reset = scaler.reset;
    // macOS 27.2 names the private scaler's getter depthReversed while the header still says
    // isDepthReversed: ask before reading, and fall back to the bridge's own flag bit (8).
    if ([scaler respondsToSelector:@selector(isDepthReversed)])
        f.depthReversed = scaler.depthReversed;
    else if ([scaler respondsToSelector:@selector(depthReversed)])
        f.depthReversed = ((BOOL (*)(id, SEL))objc_msgSend)(scaler, @selector(depthReversed));
    else
        f.depthReversed = !!(flags & 8);
    f.outputResMV = !!(flags & 2);
    f.jitteredMV = !!(flags & 4);
    f.autoExposure = f.exposure == nil;
    return hayt_fsr4_encode_frame(cb, &f);
}
SOURCE

mv -f "$tmp/hayt_fsr4.h" "$dest/hayt_fsr4.h"
mv -f "$tmp/adapter.o" "$out"
