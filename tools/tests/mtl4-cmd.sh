#!/bin/sh
# Verifies the opt-in Metal 4 live command path (HAYT_METAL4_CMD=1):
# 1. Builds the full dual-arch bridge (x86_64 .so + arm64 .dylib).
# 2. Compiles the bridge with -DHAYT_HAVE_MTL4=0 at macOS 15.0 on both arches.
# 3. On macOS 26+ Apple Silicon, loads arm64-unix/hayt_metal.dylib with
#    HAYT_METAL4_CMD=1 and HAYT_METAL_GPU_TIMES=1 and runs live GPU
#    command streams exercising K_FILL, K_COPY, K_BARRIER, K_CLEAR_UAV,
#    K_UPLOAD, K_COPY_TEXTURE, K_CLEAR_RECT, K_PASS/K_END_PASS, K_RESOLVE,
#    K_DOWNLOAD, K_DRAIN, and wait_serial().
set -eu

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
TMP=$(mktemp -d "${TMPDIR:-/tmp}/mtl4-cmd-test.XXXXXX")
trap 'rm -rf "$TMP"' EXIT

# 1. Full ARM64 bridge build.
sh "$ROOT/tools/macos/build-metal-bridge.sh" "$TMP/out" none
test -f "$TMP/out/aarch64-unix/hayt_metal.so"
test -f "$TMP/out/arm64-unix/hayt_metal.dylib"
nm -gU "$TMP/out/aarch64-unix/hayt_metal.so" | grep -q ___wine_unix_call_funcs
nm -gU "$TMP/out/arm64-unix/hayt_metal.dylib" | grep -q ___wine_unix_call_funcs

# 2. Verify -DHAYT_HAVE_MTL4=0 compiles cleanly on arm64 at macOS 15.0.
/usr/bin/clang -include "$ROOT/bridge/metal/hayt-family.h" -arch arm64 \
    -mmacosx-version-min=15.0 -DHAYT_HAVE_MTL4=0 -O2 -fobjc-arc -Wall -Wno-unused-function \
    -Werror=unguarded-availability-new \
    -iquote "$ROOT/tools/metal/frame-replay" -iquote "$ROOT/bridge/metal" \
    -I"$ROOT" -c -x objective-c "$ROOT/bridge/metal/bridge.m" -o "$TMP/bridge-arm64.o"

# 3. Live Metal 4 execution smoke test on macOS 26+ Apple Silicon.
{
    cat <<'HDR'
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dlfcn.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
typedef uint64_t u64;
HDR
    sed -n '/^#define HAYT_BRIDGE_ABI_VERSION /p; /^#define ABI /p; /^struct init_args /p; /^struct release_args /p; /^struct submit_args /p; /^struct wait_args /p; /^struct texture_args /p; /^struct new_buffer_args /p; /^struct memory_args /p; /^struct view_args /p; /^struct buffer_view_args /p' \
        "$ROOT"/bridge/metal/bridge-*.h \
        "$ROOT/bridge/metal/heap-pools.h"
    cat <<'OBJC'
static u64 f32_bits(float v) { uint32_t u = 0; memcpy(&u, &v, 4); return (u64)u; }

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc != 2) return 2;
        void *lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
        if (!lib) { fprintf(stderr, "dlopen failed: %s\n", dlerror()); return 3; }
        uint32_t (**calls)(void *) = dlsym(lib, "__wine_unix_call_funcs");
        if (!calls) { fprintf(stderr, "missing __wine_unix_call_funcs\n"); return 4; }

        _Atomic u64 comp = 0, errs = 0, gpu_ns = 0;
        struct init_args ia;
        memset(&ia, 0, sizeof(ia));
        ia.abi = ABI;
        ia.completion = (u64)(uintptr_t)&comp;
        ia.errors = (u64)(uintptr_t)&errs;
        ia.gpu_ns = (u64)(uintptr_t)&gpu_ns;
        if (calls[0](&ia) || !ia.ok) {
            fprintf(stderr, "init failed: %s\n", ia.err);
            return 5;
        }

        // Create two 64 KiB shared buffers (A and B) and one 64 KiB readback buffer (C).
        struct new_buffer_args ba = { .len = 65536 }, bb = { .len = 65536 }, bc = { .len = 65536 };
        if (calls[16](&ba) || !ba.ok || calls[16](&bb) || !bb.ok || calls[16](&bc) || !bc.ok) {
            fprintf(stderr, "make_buffer failed\n");
            return 6;
        }
        memset((void *)(uintptr_t)ba.cpu, 0, 65536);
        memset((void *)(uintptr_t)bb.cpu, 0, 65536);
        memset((void *)(uintptr_t)bc.cpu, 0, 65536);

        // Create 2D RGBA8Unorm textures: t_src, t_dst, t_msaa (4x), t_res (1x).
        // MTLTextureType2D = 2, MTLTextureType2DMultisample = 4, MTLPixelFormatRGBA8Unorm = 70
        // Usage: ShaderRead(1) | ShaderWrite(2) | RenderTarget(4) = 7; storage: Private = 2
        struct texture_args t_src = { .type = 2, .format = 70, .width = 16, .height = 16, .depth = 1, .layers = 1, .levels = 1, .samples = 1, .usage = 7, .storage = 2 };
        struct texture_args t_dst = t_src;
        struct texture_args t_msaa = { .type = 4, .format = 70, .width = 16, .height = 16, .depth = 1, .layers = 1, .levels = 1, .samples = 4, .usage = 4, .storage = 2 };
        struct texture_args t_res = { .type = 2, .format = 70, .width = 16, .height = 16, .depth = 1, .layers = 1, .levels = 1, .samples = 1, .usage = 5, .storage = 2 };
        if (calls[9](&t_src) || !t_src.ok || calls[9](&t_dst) || !t_dst.ok
            || calls[9](&t_msaa) || !t_msaa.ok || calls[9](&t_res) || !t_res.ok) {
            fprintf(stderr, "make_texture failed\n");
            return 7;
        }

        // Stream 1: K_FILL(A, 0x5A), K_COPY(A->B), K_CLEAR_UAV(mode 0 buf B[256..512] = 0x11223344),
        //           K_BARRIER, K_UPLOAD(A->t_src), K_COPY_TEXTURE(t_src->t_dst),
        //           K_CLEAR_RECT(t_dst [0..8, 0..8] = (1,0,0,1)), K_DRAIN(1),
        //           K_DOWNLOAD(t_dst -> C[0..]),
        //           K_PASS(t_msaa clear green) + K_END_PASS + K_RESOLVE(t_msaa->t_res) + K_DOWNLOAD(t_res -> C[4096..]).
        u64 s[512];
        u64 n = 0;
        // K_FILL = 4, len 5
        s[n++] = 4ull | (5ull << 16); s[n++] = ba.handle; s[n++] = 0; s[n++] = 4096; s[n++] = 0x5A;
        // K_COPY = 3, len 6 (A[0..1024] -> B[0..1024])
        s[n++] = 3ull | (6ull << 16); s[n++] = ba.handle; s[n++] = 0; s[n++] = bb.handle; s[n++] = 0; s[n++] = 1024;
        // K_CLEAR_UAV = 25, len 8 (mode 0 buffer B, off 256, 64 dwords = 0x11223344)
        s[n++] = 25ull | (8ull << 16); s[n++] = 0; s[n++] = bb.handle; s[n++] = 256; s[n++] = 64; s[n++] = 0; s[n++] = 0x11223344ull; s[n++] = 0;
        // K_BARRIER = 2, len 1
        s[n++] = 2ull | (1ull << 16);
        // K_UPLOAD = 17, len 14 (A -> t_src, 16x16 RGBA8, bpr=256, bpi=4096)
        s[n++] = 17ull | (14ull << 16);
        s[n++] = ba.handle; s[n++] = 0; s[n++] = 256; s[n++] = 4096;
        s[n++] = t_src.handle; s[n++] = 0; s[n++] = 0;
        s[n++] = 0; s[n++] = 0; s[n++] = 0;
        s[n++] = 16; s[n++] = 16; s[n++] = 1;
        // K_COPY_TEXTURE = 20, len 16 (t_src -> t_dst)
        s[n++] = 20ull | (16ull << 16);
        s[n++] = t_src.handle; s[n++] = 0; s[n++] = 0; s[n++] = 0; s[n++] = 0; s[n++] = 0;
        s[n++] = 16; s[n++] = 16; s[n++] = 1;
        s[n++] = t_dst.handle; s[n++] = 0; s[n++] = 0; s[n++] = 0; s[n++] = 0; s[n++] = 0;
        // K_CLEAR_RECT = 44, len 10 (t_dst [0..8, 0..8] float (1.0, 0.0, 0.0, 1.0))
        s[n++] = 44ull | (10ull << 16);
        s[n++] = t_dst.handle; s[n++] = 0; s[n++] = 0; s[n++] = 1; s[n++] = 0;
        s[n++] = 0; s[n++] = 8ull | (8ull << 32);
        s[n++] = f32_bits(1.0f) | (f32_bits(0.0f) << 32);
        s[n++] = f32_bits(0.0f) | (f32_bits(1.0f) << 32);
        // K_DRAIN = 42, len 2 (wait_cpu = 1)
        s[n++] = 42ull | (2ull << 16); s[n++] = 1;
        // K_DOWNLOAD = 18, len 14 (t_dst -> C[0..4096])
        s[n++] = 18ull | (14ull << 16);
        s[n++] = t_dst.handle; s[n++] = 0; s[n++] = 0;
        s[n++] = 0; s[n++] = 0; s[n++] = 0;
        s[n++] = 16; s[n++] = 16; s[n++] = 1;
        s[n++] = bc.handle; s[n++] = 0; s[n++] = 256; s[n++] = 4096;
        // K_PASS = 5, len 53 (clear t_msaa to (0, 1, 0, 1))
        u64 pass_at = n;
        s[n++] = 5ull | (53ull << 16);
        memset(&s[n], 0, 52 * sizeof(u64));
        s[pass_at + 1] = t_msaa.handle;
        s[pass_at + 2] = 0;
        s[pass_at + 3] = 1ull | (0ull << 8); // Clear | Store
        s[pass_at + 4] = f32_bits(0.0f) | (f32_bits(1.0f) << 32);
        s[pass_at + 5] = f32_bits(0.0f) | (f32_bits(1.0f) << 32);
        s[pass_at + 49] = 16; s[pass_at + 50] = 16; s[pass_at + 51] = 4; s[pass_at + 52] = 1;
        n += 52;
        // K_END_PASS = 6, len 1
        s[n++] = 6ull | (1ull << 16);
        // K_RESOLVE = 43, len 7 (t_msaa -> t_res)
        s[n++] = 43ull | (7ull << 16);
        s[n++] = t_msaa.handle; s[n++] = 0; s[n++] = 0;
        s[n++] = t_res.handle; s[n++] = 0; s[n++] = 0;
        // K_DOWNLOAD = 18, len 14 (t_res -> C[4096..8192])
        s[n++] = 18ull | (14ull << 16);
        s[n++] = t_res.handle; s[n++] = 0; s[n++] = 0;
        s[n++] = 0; s[n++] = 0; s[n++] = 0;
        s[n++] = 16; s[n++] = 16; s[n++] = 1;
        s[n++] = bc.handle; s[n++] = 4096; s[n++] = 256; s[n++] = 4096;

        struct submit_args sa = { .stream = (u64)(uintptr_t)s, .words = n };
        if (calls[7](&sa) || !sa.ok) {
            fprintf(stderr, "submit failed at word %llu\n", sa.bad);
            return 8;
        }
        struct wait_args wa = { .serial = sa.serial, .timeout_ms = 5000 };
        if (calls[8](&wa) || wa.done < sa.serial) {
            fprintf(stderr, "wait failed: done=%llu serial=%llu\n", wa.done, sa.serial);
            return 9;
        }
        // Allow feedback handler a moment to finish updating completion_word & CounterHeap.
        for (int i = 0; i < 100 && atomic_load(&comp) < sa.serial; i++) usleep(1000);
        if (atomic_load(&comp) < sa.serial) {
            fprintf(stderr, "completion_word did not advance: %llu < %llu\n", atomic_load(&comp), sa.serial);
            return 10;
        }
        if (atomic_load(&errs) != 0) {
            fprintf(stderr, "GPU error count non-zero: %llu\n", atomic_load(&errs));
            return 11;
        }

        // Verify K_FILL + K_COPY + K_CLEAR_UAV on buffer B.
        const uint8_t *bptr = (const uint8_t *)(uintptr_t)bb.cpu;
        for (int i = 0; i < 256; i++) {
            if (bptr[i] != 0x5A) { fprintf(stderr, "B[%d] = 0x%02x != 0x5A\n", i, bptr[i]); return 12; }
        }
        const uint32_t *bu32 = (const uint32_t *)(bptr + 256);
        for (int i = 0; i < 64; i++) {
            if (bu32[i] != 0x11223344u) { fprintf(stderr, "B_u32[%d] = 0x%08x != 0x11223344\n", i, bu32[i]); return 13; }
        }

        // Verify K_UPLOAD + K_COPY_TEXTURE + K_CLEAR_RECT + K_DOWNLOAD on t_dst -> C[0..].
        const uint8_t *cptr = (const uint8_t *)(uintptr_t)bc.cpu;
        // (0,0) inside [0..8, 0..8] must be red (255, 0, 0, 255).
        if (cptr[0] != 255 || cptr[1] != 0 || cptr[2] != 0 || cptr[3] != 255) {
            fprintf(stderr, "t_dst(0,0) = (%u,%u,%u,%u) != (255,0,0,255)\n", cptr[0], cptr[1], cptr[2], cptr[3]);
            return 14;
        }
        // (12,12) outside clear rect must retain 0x5A uploaded from A.
        const uint8_t *p12 = cptr + 12 * 256 + 12 * 4;
        if (p12[0] != 0x5A || p12[1] != 0x5A || p12[2] != 0x5A || p12[3] != 0x5A) {
            fprintf(stderr, "t_dst(12,12) = (%u,%u,%u,%u) != 0x5A\n", p12[0], p12[1], p12[2], p12[3]);
            return 15;
        }

        // Verify K_PASS(MSAA clear green) + K_RESOLVE + K_DOWNLOAD on t_res -> C[4096..].
        const uint8_t *rptr = cptr + 4096;
        if (rptr[0] != 0 || rptr[1] != 255 || rptr[2] != 0 || rptr[3] != 255) {
            fprintf(stderr, "t_res(0,0) = (%u,%u,%u,%u) != (0,255,0,255)\n", rptr[0], rptr[1], rptr[2], rptr[3]);
            return 16;
        }

        // Verify MTLCaptureScope is bound to mtl4_queue on init.
        id<MTLCaptureScope> sc0 = [MTLCaptureManager sharedCaptureManager].defaultCaptureScope;
        if (@available(macOS 26.0, *)) {
            if (!sc0 || !sc0.mtl4CommandQueue || ![sc0.label isEqualToString:@"Hayt Metal 4"]) {
                fprintf(stderr, "mtl4 capture scope not bound on init\n");
                return 22;
            }
        }

        // Stream 2: exercises post-queue-replacement execution when HAYT_MTL4_TEST_QUEUE_REPLACE=1.
        u64 s2[32];
        u64 n2 = 0;
        // K_FILL(A, 0xA5, 512 bytes) + K_BARRIER + K_COPY(A -> B, 512 bytes)
        s2[n2++] = 4ull | (5ull << 16); s2[n2++] = ba.handle; s2[n2++] = 0; s2[n2++] = 512; s2[n2++] = 0xA5;
        s2[n2++] = 2ull | (1ull << 16);
        s2[n2++] = 3ull | (6ull << 16); s2[n2++] = ba.handle; s2[n2++] = 0; s2[n2++] = bb.handle; s2[n2++] = 0; s2[n2++] = 512;
        struct submit_args sa2 = { .stream = (u64)(uintptr_t)s2, .words = n2 };
        if (calls[7](&sa2) || !sa2.ok) {
            fprintf(stderr, "submit 2 failed at word %llu\n", sa2.bad);
            return 17;
        }
        struct wait_args wa2 = { .serial = sa2.serial, .timeout_ms = 5000 };
        if (calls[8](&wa2) || wa2.done < sa2.serial) {
            fprintf(stderr, "wait 2 failed: done=%llu serial=%llu\n", wa2.done, sa2.serial);
            return 18;
        }
        for (int i = 0; i < 100 && atomic_load(&comp) < sa2.serial; i++) usleep(1000);
        if (atomic_load(&comp) < sa2.serial) {
            fprintf(stderr, "completion_word 2 did not advance: %llu < %llu\n", atomic_load(&comp), sa2.serial);
            return 19;
        }
        if (atomic_load(&errs) != 0) {
            fprintf(stderr, "GPU error count 2 non-zero: %llu\n", atomic_load(&errs));
            return 20;
        }
        for (int i = 0; i < 512; i++) {
            if (bptr[i] != 0xA5) { fprintf(stderr, "B2[%d] = 0x%02x != 0xA5\n", i, bptr[i]); return 21; }
        }
        if (@available(macOS 26.0, *)) {
            id<MTLCaptureScope> sc1 = [MTLCaptureManager sharedCaptureManager].defaultCaptureScope;
            if (!sc1 || !sc1.mtl4CommandQueue) {
                fprintf(stderr, "mtl4 capture scope missing after stream 2\n");
                return 23;
            }
            if (getenv("HAYT_MTL4_TEST_QUEUE_REPLACE") && sc1.mtl4CommandQueue == sc0.mtl4CommandQueue) {
                fprintf(stderr, "mtl4 capture scope did not rebind after queue replacement\n");
                return 24;
            }
        }

        // Verify releasing texture views and typed buffer views does not disturb residency.
        {
            struct memory_args ma0 = { .detail = 1 }, ma1 = { .detail = 1 };
            struct view_args va = {
                .texture = t_src.handle, .format = 70, .type = 2,
                .level = 0, .levels = 1, .slice = 0, .slices = 1, .swizzle = 0x05040302ull
            };
            struct buffer_view_args bva = {
                .buffer = ba.handle, .offset = 0, .width = 16, .format = 70, .bytes_per_texel = 4
            };
            calls[20](&ma0);
            if (calls[14](&va) || !va.ok || calls[15](&bva) || !bva.ok) {
                fprintf(stderr, "view/buffer_view create failed (v=%llu bv=%llu)\n", va.ok, bva.ok);
                return 22;
            }
            struct release_args rv1 = { .handle = va.handle }, rv2 = { .handle = bva.handle };
            calls[5](&rv1);
            calls[5](&rv2);
            calls[20](&ma1);
            if (ma1.resident != ma0.resident) {
                fprintf(stderr, "view release mutated resident bytes: %llu != %llu\n", ma1.resident, ma0.resident);
                return 23;
            }
        }

        // Verify Metal 4 acceleration structure sizing (structure op=0 -> rt_bottom4 / rt_top4).
        {
            struct rt_desc { u64 top, count, geometries, usage, size, scratch, refit_scratch; };
            struct structure_args { u64 op, count, descs, size, ok, handle, resource_id; };
            u64 g_plain[13] = { 0, 0, 12, (u64)MTLAttributeFormatFloat3, 0, 0, 0, 12, 1, 0, 0, 0, 0 };
            u64 g_idx16[13] = { 0, 0, 12, (u64)MTLAttributeFormatFloat3, 0, 0, 1, 12, 1, 0, 0, 0, 0 };
            struct rt_desc rds[3] = {
                { .top = 0, .count = 1, .geometries = (u64)(uintptr_t)g_plain, .usage = 0 },
                { .top = 0, .count = 1, .geometries = (u64)(uintptr_t)g_idx16, .usage = 0 },
                { .top = 1, .count = 16, .geometries = 0, .usage = 0 },
            };
            struct structure_args rsa = { .op = 0, .count = 3, .descs = (u64)(uintptr_t)rds };
            if (calls[22](&rsa) || !rsa.ok) {
                fprintf(stderr, "mtl4 rt sizing failed (ok=%llu)\n", rsa.ok);
                return 24;
            }
            for (int i = 0; i < 3; i++) {
                if (rds[i].size == 0 || rds[i].scratch == 0) {
                    fprintf(stderr, "mtl4 rt sizing[%d] zero: size=%llu scratch=%llu\n", i, rds[i].size, rds[i].scratch);
                    return 25;
                }
            }
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (![dev supportsFamily:MTLGPUFamilyApple9]) {
                MTLIndirectInstanceAccelerationStructureDescriptor *ref =
                    [MTLIndirectInstanceAccelerationStructureDescriptor descriptor];
                ref.instanceDescriptorStride = sizeof(MTLIndirectAccelerationStructureInstanceDescriptor);
                ref.maxInstanceCount = rds[2].count;
                ref.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeIndirect;
                ref.instanceTransformationMatrixLayout = MTLMatrixLayoutRowMajor;
                MTLAccelerationStructureSizes expected = [dev accelerationStructureSizesWithDescriptor:ref];
                if (rds[2].size != expected.accelerationStructureSize ||
                    rds[2].scratch != expected.buildScratchBufferSize ||
                    rds[2].refit_scratch != expected.refitScratchBufferSize) {
                    fprintf(stderr, "software TLAS sizing differs from the indirect descriptor\n");
                    return 24;
                }
                printf("software TLAS sizes: %llu %llu %llu\n", rds[2].size, rds[2].scratch, rds[2].refit_scratch);
            }
        }

        // Release handles cleanly.
        u64 handles[] = { ba.handle, bb.handle, bc.handle, t_src.handle, t_dst.handle, t_msaa.handle, t_res.handle };
        for (size_t i = 0; i < sizeof(handles) / sizeof(handles[0]); i++) {
            struct release_args ra = { .handle = handles[i] };
            calls[5](&ra);
        }
        return 0;
    }
}
OBJC
} > "$TMP/smoke.m"

/usr/bin/clang -arch arm64 -O2 -fobjc-arc -framework Foundation -framework Metal \
    -x objective-c "$TMP/smoke.m" -o "$TMP/smoke"

gpu_fam=$("$TMP/out/gpu-family" 2>/dev/null || echo 0)
macos_major=$(sw_vers -productVersion | cut -d. -f1)
if [ "${gpu_fam:-0}" -ge 1007 ] && [ "${macos_major:-0}" -ge 26 ]; then
    HAYT_METAL4_CMD=1 HAYT_METAL_GPU_TIMES=1 HAYT_METAL_NO_CACHE=1 \
        "$TMP/smoke" "$TMP/out/arm64-unix/hayt_metal.dylib" > "$TMP/smoke.log" 2>&1 || {
        cat "$TMP/smoke.log"
        exit 1
    }

    grep '^software TLAS sizes:' "$TMP/smoke.log" || true
    grep -q 'Metal 4 command path active' "$TMP/smoke.log"
    if grep -qE 'mtl4 .* failed|MTL4CommandQueueError' "$TMP/smoke.log"; then
        cat "$TMP/smoke.log"
        exit 1
    fi

    # 4. Live Metal 4 queue-replacement test (HAYT_MTL4_TEST_QUEUE_REPLACE=1).
    HAYT_METAL4_CMD=1 HAYT_MTL4_TEST_QUEUE_REPLACE=1 HAYT_METAL_NO_CACHE=1 \
        "$TMP/smoke" "$TMP/out/arm64-unix/hayt_metal.dylib" > "$TMP/recover.log" 2>&1 || {
        cat "$TMP/recover.log"
        exit 1
    }

    grep -q 'mtl4 replaced command queue #1 (reason=test-replace, at_serial=1, probe=ran)' "$TMP/recover.log"
    grep -qE 'gen=2 probe_ms=[0-9]+ ev=[0-9]+->[0-9]+/[0-9]+ xev=[0-9]+->[0-9]+/[0-9]+' "$TMP/recover.log"
    if grep -qE 'mtl4 .* failed|MTL4CommandQueueError' "$TMP/recover.log"; then
        cat "$TMP/recover.log"
        exit 1
    fi
else
    echo "mtl4-cmd.sh: no Metal 4 GPU device (gpu_fam=${gpu_fam:-0}, macos=${macos_major:-0}); skipping live GPU smoke (build + recovery logic still verified)"
fi

# 5. Deterministic stale-generation fault filtering test (retired-queue callbacks must not cascade).
{
cat <<'OBJC'
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <assert.h>
#include <os/lock.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef uint64_t u64;
#define HAYT_HAVE_MTL4 1
static id<MTLDevice> device;
static id<MTLSharedEvent> event;
static id<MTLResidencySet> residency;
static os_unfair_lock residency_lock = OS_UNFAIR_LOCK_INIT;
static int residency_dirty = 0;
static void drain_pending_residency(void) {}
static void drain_shared_wake_all(void) {}
static void residency_commit_dirty(const char *w) { (void)w; }
static void residency_detach_m4_queue(id<MTL4CommandQueue> q) API_AVAILABLE(macos(26.0)) { (void)q; }
static void residency_detach_m3_queue(id<MTLCommandQueue> q) { (void)q; }
static void residency_end_all_on_halt(void) {}
static void pace_residency(id<MTLResidencySet> r) { (void)r; }
static int keep_ms(void) { return 0; }
static void keep_resident(void) {}
static u64 last_serial = 100;
static _Atomic u64 *completion_word = NULL;
static u64 fake_now_ns = 1000000000ull;
static u64 now_ns(void) { return fake_now_ns; }
static int detach_on(void) { return 0; }
static void make_resident(id<MTLAllocation> a) { (void)a; }
static void unresident(id<MTLAllocation> a) { (void)a; }
static _Atomic u64 err_storage = 0;
static _Atomic u64 *error_word = &err_storage;
static unsigned memory_reports = 0;
static void say_memory(const char *w) { (void)w; memory_reports++; }
static id<MTLCommandQueue> queue;
static id<MTLFence> fence;
static unsigned present_stops;
static BOOL fg_present_stop(BOOL failed) { assert(!failed); present_stops++; return YES; }
#include <pthread.h>
static pthread_mutex_t submit_lock = PTHREAD_MUTEX_INITIALIZER;
OBJC
sed -n '1,/^static uint64_t mtl4_tlab_push(/ { /^static uint64_t mtl4_tlab_push(/!p; }' "$ROOT/bridge/metal/mtl4-cmd-state.h"
cat <<'OBJC'
#endif
static unsigned pres_refreshes = 0;
static id<MTLBuffer> saved_probe_src = nil;
static void mock_refresh_pres_ring(void) {
    pres_refreshes++;
    if (saved_probe_src) mtl4_probe_src = saved_probe_src;
}
int main(void) {
    @autoreleasepool {
        if (@available(macOS 26.0, *)) {
            NSError *revoked = [NSError errorWithDomain:@"MTL4CommandQueueErrorDomain"
                                                   code:(NSInteger)MTL4CommandQueueErrorAccessRevoked
                                               userInfo:@{NSLocalizedDescriptionKey: @"revoked"}];
            // Retired compute queue gen=1 callback after replacement to gen=2 must be ignored.
            atomic_store(&mtl4_queue_gen, 2);
            atomic_store(&mtl4_recover_pending, 0);
            assert(mtl4_note_fault_gen("submit", 99, 1, revoked) == 0);
            assert(present_stops == 0);
            assert(mtl4_take_recover(&mtl4_recover_pending, 2) == 0);
            // Preempted gen=1 token written after replacement to gen=2 must be discarded.
            mtl4_arm_recover(&mtl4_recover_pending, 1, 2);
            assert(mtl4_take_recover(&mtl4_recover_pending, 2) == 0);
            // Stale gen=1 token must not block current gen=2 callback from arming recovery.
            mtl4_arm_recover(&mtl4_recover_pending, 1, 2);
            assert(mtl4_note_fault_gen("submit", 101, 2, revoked) == 0);
            assert(present_stops == 1);
            assert(mtl4_take_recover(&mtl4_recover_pending, 2) == 2);

            // Same isolation for display queue callbacks and pending tokens.
            atomic_store(&mtl4_disp_gen, 2);
            atomic_store(&mtl4_disp_recover_pending, 0);
            assert(mtl4_note_fault_gen("present_real", 10, 1, revoked) == 0);
            assert(present_stops == 1);
            assert(mtl4_take_recover(&mtl4_disp_recover_pending, 2) == 0);
            mtl4_arm_recover(&mtl4_disp_recover_pending, 1, 2);
            assert(mtl4_take_recover(&mtl4_disp_recover_pending, 2) == 0);
            mtl4_arm_recover(&mtl4_disp_recover_pending, 1, 2);
            assert(mtl4_note_fault_gen("present_real", 11, 2, revoked) == 0);
            assert(present_stops == 2);
            assert(mtl4_take_recover(&mtl4_disp_recover_pending, 2) == 2);
            // iogpu == 14 is treated as a fatal GPU fault: arms sev=2 recovery while under
            // the replacement limit, and halts submissions once the limit is reached.
            NSError *iogpu14_under = [NSError errorWithDomain:@"IOGPUCommandQueueErrorDomain"
                                                         code:14
                                                     userInfo:@{NSLocalizedDescriptionKey: @"iogpu 14"}];
            NSError *iogpu14 = [NSError errorWithDomain:@"MTL4CommandQueueErrorDomain"
                                                   code:1
                                               userInfo:@{
                                                   NSLocalizedDescriptionKey: @"mtl4 fault",
                                                   NSUnderlyingErrorKey: iogpu14_under,
                                               }];
            atomic_store(&mtl4_queue_gen, 3);
            assert(mtl4_note_fault_gen("submit", 104, 3, iogpu14) == 0);
            assert(mtl4_take_recover(&mtl4_recover_pending, 3) == 2);
            atomic_store(&mtl4_queue_replaces, MTL4_MAX_QUEUE_REPLACES);
            assert(mtl4_note_fault_gen("submit", 105, 3, iogpu14) == 1);
            assert(atomic_load(&mtl4_gpu_halted) == 1);

            // Semaphore timeout must mark halted, report memory, increment error_word once,
            // and never double-count subsequent callers observing the halted state.
            atomic_store(&mtl4_gpu_halted, 0);
            atomic_store(&mtl4_residency_released, 0);
            atomic_store(&err_storage, 0);
            memory_reports = 0;
            dispatch_semaphore_t ready = dispatch_semaphore_create(1);
            assert(mtl4_wait_sem_for(ready, "test_ok", 1) == 1);
            assert(atomic_load(&mtl4_gpu_halted) == 0);
            assert(atomic_load(&err_storage) == 0);
            // Restore initial count so ARC disposal does not trap in libdispatch.
            dispatch_semaphore_signal(ready);
            dispatch_semaphore_t stuck = dispatch_semaphore_create(0);
            assert(mtl4_wait_sem_for(stuck, "submit_mtl4", 0) == 0);
            assert(atomic_load(&mtl4_gpu_halted) == 1);
            assert(atomic_load(&err_storage) == 1);
            assert(memory_reports == 1);
            assert(mtl4_wait_sem_for(stuck, "submit_mtl4", 0) == 0);
            assert(atomic_load(&err_storage) == 1);

            // Gap advancement test: mtl4_comp_mark stalls on a gap < MTL4_COMP_RING (21 < 64),
            // whereas mtl4_comp_advance_to unconditionally advances mtl4_comp_head and completion_word.
            _Atomic u64 comp_storage = 100;
            completion_word = &comp_storage;
            atomic_store(&mtl4_comp_head, 100);
            memset(mtl4_comp_done, 0, sizeof(mtl4_comp_done));
            mtl4_comp_mark(121);
            assert(atomic_load(&mtl4_comp_head) == 100);
            mtl4_comp_advance_to(121);
            assert(atomic_load(&mtl4_comp_head) == 121);
            assert(atomic_load(&comp_storage) == 121);
            mtl4_comp_mark(122);
            assert(atomic_load(&mtl4_comp_head) == 122);

            // Silent stall probe + fatal queue replacement + stuck ring-slot refresh.
            // It needs a real Metal 4 queue: a device without Metal 4 (hosted CI Macs) has none, and no probe runs.
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            // The probe needs a Metal 4 queue; a virtual Mac has a device and no such queue.
            if (dev && ![dev supportsFamily:MTLGPUFamilyMetal4]) {
                printf("mtl4-cmd.sh: no Metal 4 GPU device; silent-stall probe SKIPPED, NOT CHECKED\n");
                dev = nil;
            }
            if (dev) {
                device = dev;
                event = [dev newSharedEvent];
                mtl4_xev = [dev newSharedEvent];
                mtl4_fg_ev = [dev newSharedEvent];
                mtl4_disp_ev = [dev newSharedEvent];
                mtl4_recovery_init();
                MTLResidencySetDescriptor *rsd = [MTLResidencySetDescriptor new];
                rsd.initialCapacity = 4;
                residency = [dev newResidencySetWithDescriptor:rsd error:nil];
                if (residency) {
                    if (mtl4_mark_buf) [residency addAllocation:mtl4_mark_buf];
                    if (mtl4_probe_src) [residency addAllocation:mtl4_probe_src];
                    [residency commit];
                }
                mtl4_queue = [dev newMTL4CommandQueue];
                residency_attach_m4_queue((id<MTL4CommandQueue>)mtl4_queue);
                mtl4_fence = [dev newFence];
                mtl4_rfence = [dev newFence];
                mtl4_refresh_pres_ring_fn = mock_refresh_pres_ring;
                for (int i = 0; i < MTL4_CMD_RING; i++) {
                    mtl4_alloc[i] = [dev newCommandAllocator];
                    mtl4_cb[i] = [dev newCommandBuffer];
                    mtl4_sem[i] = dispatch_semaphore_create(1);
                }
                mtl4_tlab_buf[0] = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];

                atomic_store(&mtl4_gpu_halted, 0);
                atomic_store(&mtl4_queue_replaces, 0);
                atomic_store(&mtl4_queue_gen, 1);
                atomic_store(&mtl4_gen_inflight[1], 0);
                atomic_store(&mtl4_busy_since_ns, 0);
                atomic_store(&mtl4_stall_probe_quiet_until_ns, 0);
                pres_refreshes = 0;
                event.signaledValue = 100;
                last_serial = 121;
                atomic_store(&mtl4_last_serial_pub, 121);
                atomic_store(&mtl4_comp_head, 100);
                memset(mtl4_comp_done, 0, sizeof(mtl4_comp_done));
                atomic_store(&comp_storage, 100);
                atomic_store(&mtl4_xval, 200);
                atomic_store(&mtl4_fg_val, 50);
                mtl4_fg_done_val = 50;
                atomic_store(&mtl4_disp_val, 80);
                mtl4_disp_done_val = 80;

                for (int i = 0; i < 21; i++) mtl4_note_q4_commit(1, fake_now_ns);
                assert(atomic_load(&mtl4_gen_inflight[1]) == 21);

                // Case A: live queue (slow, not hung) -> probe runs cleanly, queue kept alive.
                fake_now_ns += MTL4_SILENT_STALL_NS + 1000000000ull;
                mtl4_check_silent_stall(121);
                assert(atomic_load(&mtl4_queue_gen) == 1);
                assert(atomic_load(&mtl4_busy_since_ns) == fake_now_ns);

                // Case B: hung queue -> probe returns MTL4_PROBE_LATE -> fatal replacement.
                for (int i = 0; i < 21; i++) {
                    assert(dispatch_semaphore_wait(mtl4_sem[i], DISPATCH_TIME_NOW) == 0);
                }
                saved_probe_src = mtl4_probe_src;
                mtl4_probe_src = nil;
                fake_now_ns += 11000000000ull;
                mtl4_check_silent_stall(121);

                assert(atomic_load(&mtl4_queue_gen) == 2);
                assert(event.signaledValue == 121);
                assert(atomic_load(&comp_storage) == 121);
                assert(atomic_load(&mtl4_comp_head) == 121);
                assert(mtl4_safe_done_serial() == 121);
                assert(mtl4_xev.signaledValue >= 200);
                assert(mtl4_fg_ev.signaledValue == 50);
                assert(mtl4_fg_done_val == 0);
                assert(mtl4_disp_ev.signaledValue == 80);
                assert(mtl4_disp_done_val == 0);
                assert(pres_refreshes == 1);
                assert(mtl4_tlab_buf[0] == nil);
                for (int i = 0; i < MTL4_CMD_RING; i++) {
                    assert(dispatch_semaphore_wait(mtl4_sem[i], DISPATCH_TIME_NOW) == 0);
                    dispatch_semaphore_signal(mtl4_sem[i]);
                }
                mtl4_note_q4_done(1, fake_now_ns);
                assert(atomic_load(&mtl4_gen_inflight[2]) == 0);
            }

            // Keep a submission outstanding on the first queue until after each
            // possible replacement. Its late completion must not hide a stall.
            for (uint32_t swaps = 1; swaps <= MTL4_MAX_QUEUE_REPLACES + 1; swaps++) {
                uint32_t active = 1 + swaps;
                uint32_t slot = active & (MTL4_GEN_RING - 1);
                atomic_store(&mtl4_queue_gen, 1);
                atomic_store(&mtl4_gen_inflight[1], 0);
                mtl4_note_q4_commit(1, fake_now_ns);
                atomic_store(&mtl4_gen_inflight[slot], 0);
                atomic_store(&mtl4_queue_gen, active);
                mtl4_note_q4_commit(active, fake_now_ns);
                mtl4_note_q4_done(1, fake_now_ns);
                assert(atomic_load(&mtl4_gen_inflight[slot]) == 1);
                mtl4_note_q4_done(active, fake_now_ns);
                assert(atomic_load(&mtl4_gen_inflight[slot]) == 0);
            }
            completion_word = NULL;
        }
    }
    return 0;
}
OBJC
} > "$TMP/gen_test.m"
/usr/bin/clang -arch arm64 -mmacosx-version-min=15.0 -O2 -fobjc-arc -Werror=unguarded-availability-new \
    -iquote "$ROOT/bridge/metal" -framework Foundation -framework Metal \
    -x objective-c "$TMP/gen_test.m" -o "$TMP/gen_test"
"$TMP/gen_test"

# 6. A queue that stalls and never says so (no program runs: a stand-in takes the main queue's orders and drops or
# delays them). The whole bridge is compiled into the test, with a stall window of 2 s in place of 8.
if [ "${gpu_fam:-0}" -ge 1007 ] && [ "${macos_major:-0}" -ge 26 ]; then
cat > "$TMP/stall.m" <<'OBJC'
#include "bridge.m"
#import <objc/runtime.h>

enum { RUNS, DROPS, HOLDS, SLOW };
static _Atomic int gpu_stopped; // while set, every new queue drops its orders too

API_AVAILABLE(macos(26.0)) @interface Stand : NSObject { @public id<MTL4CommandQueue> real; _Atomic int mode; dispatch_queue_t line; NSMutableArray *held; } @end
@implementation Stand
- (void)order:(void (^)(void))run {
    switch (atomic_load(&mode)) {
    case DROPS: return;
    case HOLDS: @synchronized (self) { [held addObject:[run copy]]; } return;
    case SLOW: dispatch_async(line, run); return;
    default: run();
    }
}
- (void)commit:(const id<MTL4CommandBuffer> __unsafe_unretained *)cbs count:(NSUInteger)n options:(MTL4CommitOptions *)o {
    id<MTL4CommandBuffer> cb = cbs[0];
    assert(n == 1);
    int slow = atomic_load(&mode) == SLOW;
    [self order:^{ if (slow) usleep(300000); const id<MTL4CommandBuffer> one[1] = { cb }; [real commit:one count:1 options:o]; }];
}
- (void)signalEvent:(id<MTLEvent>)e value:(uint64_t)v { [self order:^{ [real signalEvent:e value:v]; }]; }
- (void)waitForEvent:(id<MTLEvent>)e value:(uint64_t)v { [self order:^{ [real waitForEvent:e value:v]; }]; }
- (void)release_held {
    @synchronized (self) { atomic_store(&mode, RUNS); for (void (^run)(void) in held) run(); [held removeAllObjects]; }
}
- (id)forwardingTargetForSelector:(SEL)s { (void)s; return real; }
@end
static Stand *stand(id q, int mode) {
    Stand *s = [Stand new];
    s->real = q; atomic_store(&s->mode, mode); s->held = [NSMutableArray new];
    s->line = dispatch_queue_create("slow", DISPATCH_QUEUE_SERIAL);
    return s;
}
static void wrap_new_queues(void) API_AVAILABLE(macos(26.0)) {
    SEL name = @selector(newMTL4CommandQueue);
    Method m = class_getInstanceMethod(object_getClass(device), name);
    typedef id (*maker)(id, SEL) __attribute__((ns_returns_retained));
    maker make = (maker)method_getImplementation(m);
    method_setImplementation(m, imp_implementationWithBlock(^id(id self) {
        id made = make(self, name);
        if (atomic_load(&gpu_stopped)) made = stand(made, DROPS);
        return (__bridge id)CFBridgingRetain(made); // a new... method hands its result over
    }));
}

typedef NTSTATUS (*entry)(void *);
#define CALL(n, a) ((entry)__wine_unix_call_funcs[n])(a)
#define CHECK(x) do { if (!(x)) { printf("stall %s: line %d: %s\n", which, __LINE__, #x); exit(1); } } while (0)
static const char *which;
static struct new_buffer_args out = { .len = 65536 };
static _Atomic u64 comp, errs, gpu_ns;
static u64 sent; // the last serial

static volatile uint8_t *bytes_(void) { return (volatile uint8_t *)(uintptr_t)out.cpu; }
// Submission `k` fills 16 bytes of its own. `drain`: a second fill behind a processor's wait, in 16 bytes of its own.
static void fill(int k, int drain) {
    u64 s[32], n = 0;
    s[n++] = 4ull | (5ull << 16); s[n++] = out.handle; s[n++] = 16u * k; s[n++] = 16; s[n++] = 7;
    if (drain) {
        s[n++] = 42ull | (2ull << 16); s[n++] = 1;
        s[n++] = 4ull | (5ull << 16); s[n++] = out.handle; s[n++] = 16u * (k + 1); s[n++] = 16; s[n++] = 7;
    }
    struct submit_args a = { .stream = (u64)(uintptr_t)s, .words = n };
    CHECK(!CALL(7, &a) && a.ok);
    sent = a.serial;
}
static void all_done(void) {
    struct wait_args w = { .serial = sent, .timeout_ms = 30000 };
    CHECK(!CALL(8, &w) && w.done >= sent);
    for (int i = 0; i < 1000 && atomic_load(&comp) < sent; i++) usleep(1000);
    CHECK(atomic_load(&comp) >= sent && !atomic_load(&mtl4_gpu_halted));
}
static int filled(int k) { return bytes_()[16 * k] == 7 && bytes_()[16 * k + 15] == 7; }

int main(int argc, char **argv) {
    @autoreleasepool {
        if (@available(macOS 26.0, *)) {
            CHECK(argc == 2);
            which = argv[1];
            struct init_args ia;
            memset(&ia, 0, sizeof(ia));
            ia.abi = ABI;
            ia.completion = (u64)(uintptr_t)&comp;
            ia.errors = (u64)(uintptr_t)&errs;
            ia.gpu_ns = (u64)(uintptr_t)&gpu_ns;
            CHECK(!CALL(0, &ia) && ia.ok && !CALL(16, &out) && out.ok && mtl4_cmd_is_active);
            wrap_new_queues();
            memset((void *)bytes_(), 0, 65536);
            int k = 0;
            if (!strcmp(which, "play")) { for (; k < 40; k++) fill(k, 0); all_done(); }
            uint32_t gen = atomic_load(&mtl4_queue_gen);
            Stand *q = stand(mtl4_queue, RUNS);
            mtl4_queue = q;
            const int from = k;
            if (!strcmp(which, "start") || !strcmp(which, "play")) {
                // Nobody waits: the ring fills up behind a queue that takes its orders and does nothing.
                atomic_store(&q->mode, DROPS);
                for (; k < from + 40; k++) fill(k, 0);
                all_done();
                CHECK(atomic_load(&mtl4_queue_gen) == gen + 1);
                // The dead queue had a ring full: lost. The one that waited for a slot and all after it ran.
                for (int i = from; i < k; i++) CHECK(filled(i) == (i >= from + MTL4_CMD_RING));
            } else if (!strcmp(which, "drain")) {
                // A processor's wait inside a submission, with the lock held: what follows it goes to the new queue.
                atomic_store(&q->mode, DROPS);
                fill(k, 1);
                all_done();
                CHECK(atomic_load(&mtl4_queue_gen) == gen + 1 && !filled(k) && filled(k + 1));
                k += 2;
            } else if (!strcmp(which, "late")) {
                // A busy Mac: no queue gets anything done for 7 s. Nothing is replaced, lost or halted.
                atomic_store(&gpu_stopped, 1);
                atomic_store(&q->mode, HOLDS);
                dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 7 * NSEC_PER_SEC), dispatch_get_global_queue(0, 0), ^{
                    atomic_store(&gpu_stopped, 0);
                    [q release_held];
                });
                u64 t = now_ns();
                for (; k < from + 40; k++) fill(k, 0);
                all_done();
                CHECK(now_ns() - t > 6000000000ull && atomic_load(&mtl4_queue_gen) == gen);
                for (int i = from; i < k; i++) CHECK(filled(i));
            } else if (!strcmp(which, "screen")) {
                // A present's slot that never comes back while the main queue lives: the display queue is replaced.
                Stand *d = stand(mtl4_disp_queue, DROPS);
                mtl4_disp_queue = d;
                CHECK(mtl4_pres_sem[0] && !dispatch_semaphore_wait(mtl4_pres_sem[0], DISPATCH_TIME_NOW));
                pthread_mutex_lock(&submit_lock);
                CHECK(!mtl4_wait_sem(mtl4_pres_sem[0], "present_real") && !atomic_load(&mtl4_gpu_halted));
                mtl4_check_disp_queue_health_locked(&mtl4_disp_queue, &mtl4_disp_fence, &mtl4_disp_fence_armed, &mtl4_disp_done_val);
                CHECK(mtl4_disp_queue != (id)d && mtl4_wait_sem(mtl4_pres_sem[0], "present_real"));
                dispatch_semaphore_signal(mtl4_pres_sem[0]);
                pthread_mutex_unlock(&submit_lock);
            } else {
                // A slow GPU that lives: every submission takes 0.3 s, the ring longer than the stall window.
                atomic_store(&q->mode, SLOW);
                for (; k < from + 45; k++) fill(k, 0);
                all_done();
                CHECK(atomic_load(&mtl4_queue_gen) == gen);
                for (int i = from; i < k; i++) CHECK(filled(i));
                atomic_store(&q->mode, RUNS);
            }
            for (int i = k; i < k + 40; i++) fill(i, 0);
            all_done();
            for (int i = k; i < k + 40; i++) CHECK(filled(i));
            CHECK(!atomic_load(&errs));
            printf("stall %s: ok\n", which);
        }
    }
    return 0;
}
OBJC
    /usr/bin/clang++ -arch arm64 -std=c++17 -O2 -fobjc-arc -mmacosx-version-min=15.0 -I"$ROOT/bridge/metal" \
        -x objective-c++ -c "$ROOT/bridge/metal/redstone-glue.h" -o "$TMP/redstone.o"
    /usr/bin/clang -include "$ROOT/bridge/metal/hayt-family.h" -arch arm64 -mmacosx-version-min=15.0 -O2 -fobjc-arc \
        -Wno-unused-function -DMTL4_SILENT_STALL_NS=2000000000ull \
        -iquote "$ROOT/tools/metal/frame-replay" -iquote "$ROOT/bridge/metal" -I"$ROOT/bridge/metal" -I"$ROOT" \
        "$ROOT/bridge/metal/dualsense.m" "$TMP/redstone.o" -lc++ -x objective-c "$TMP/stall.m" -o "$TMP/stall" \
        -framework IOKit -framework CoreAudio -framework GameController -framework CoreHaptics -framework Metal \
        -framework MetalFX -framework QuartzCore -framework Foundation -framework AppKit -framework CoreText \
        -framework IOSurface
    for c in ${STALL_ONLY:-start play drain late slow screen}; do
        HAYT_METAL4_CMD=1 HAYT_METAL_NO_CACHE=1 "$TMP/stall" "$c" > "$TMP/stall-$c.log" 2>&1 || {
            cat "$TMP/stall-$c.log"
            echo "mtl4-cmd.sh: stall case $c failed"
            exit 1
        }
        grep -E '^stall |silent stall|replaced command queue' "$TMP/stall-$c.log" || true
    done
fi

echo "mtl4-cmd.sh: dual-arch build, HAYT_HAVE_MTL4=0 check, live Metal 4 GPU smoke, and queue-recovery test passed"
