#!/bin/sh
# SPDX-License-Identifier: GPL-3.0-or-later
# Tests the out-of-process arm64 ANE worker (bridge/metal/redstone-worker.h):
#   - parent process never loads CoreML.framework
#   - zero-copy IOSurface round-trip over public Mach port + socketpair + 4 KB shared page
#   - 1,000-iteration IPC ping latency (p50/p95/p99)
#   - SIGKILL hang recovery within timeout
#   - host + worker phys_footprint before / open / after kill
# Optional: sh tools/tests/redstone-worker.sh --redstone DIR [--size 1920x1080]
set -eu

here="$(cd "$(dirname "$0")/../.." && pwd)"
redstone=""
size="1920x1080"
before=""
for a in "$@"; do
    case "$before" in
        --redstone) redstone="$a" ;;
        --size) size="$a" ;;
    esac
    before="$a"
done

work="$(mktemp -d "${TMPDIR:-/tmp}/hayt-worker-test.XXXXXX")"
trap 'rm -rf "$work"' EXIT

worker="$work/redstone-ane-worker"
sh "$here/bridge/redstone/engine.sh" --worker "$worker"
codesign -s - -f "$worker" 2>/dev/null || true

cat > "$work/test.mm" <<'MM'
#include "redstone-worker.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mach-o/dyld.h>
#include <vector>

static bool loaded(const char *what)
{
    for (uint32_t i = 0; i < _dyld_image_count(); i++)
        if (strstr(_dyld_get_image_name(i), what)) return true;
    return false;
}

static double pct(std::vector<double> v, double p)
{
    std::sort(v.begin(), v.end());
    return v.empty() ? 0.0 : v[size_t(double(v.size() - 1) * p)];
}

int main(int argc, char **argv)
{
    const char *worker_bin = argv[1];
    const char *redstone = argc > 2 && argv[2][0] ? argv[2] : nullptr;
    unsigned w = 1920, h = 1080;
    if (argc > 3) sscanf(argv[3], "%ux%u", &w, &h);

    if (loaded("CoreML.framework")) {
        fprintf(stderr, "FAIL: CoreML.framework already loaded in parent\n");
        return 1;
    }

    const double host_before = rsworker::phys_footprint_mb();
    const bool synthetic = (redstone == nullptr);
    rsworker::Client client;
    std::string why;
    if (!client.open(worker_bin, redstone ? redstone : "", w, h, true, why, synthetic)) {
        fprintf(stderr, "FAIL: open(%s) failed: %s\n", synthetic ? "synthetic" : redstone, why.c_str());
        return 1;
    }
    if (loaded("CoreML.framework")) {
        fprintf(stderr, "FAIL: CoreML.framework leaked into parent process!\n");
        return 1;
    }

    const double host_open = rsworker::phys_footprint_mb();
    const double worker_open = client.last_worker_mb();

    // Zero-copy IOSurface round-trip verification (synthetic XOR test or live ANE first/second call).
    unsigned sw = 0, sh = 0;
    IOSurfaceRef s0 = client.surface(0, sw, sh);
    IOSurfaceRef s1 = client.surface(1, sw, sh);
    if (!s0 || !s1) { fprintf(stderr, "FAIL: missing IOSurface\n"); return 1; }
    if (synthetic) {
        IOSurfaceLock(s0, 0, nullptr);
        static_cast<uint16_t *>(IOSurfaceGetBaseAddress(s0))[0] = 0x55AA;
        IOSurfaceUnlock(s0, 0, nullptr);
        if (!client.first(why)) { fprintf(stderr, "FAIL: synthetic first(): %s\n", why.c_str()); return 1; }
        IOSurfaceLock(s1, kIOSurfaceLockReadOnly, nullptr);
        uint16_t got = static_cast<const uint16_t *>(IOSurfaceGetBaseAddress(s1))[0];
        IOSurfaceUnlock(s1, kIOSurfaceLockReadOnly, nullptr);
        if (got != (0x55AA ^ 0x1234)) {
            fprintf(stderr, "FAIL: IOSurface round-trip got=0x%04x expected=0x%04x\n", got, 0x55AA ^ 0x1234);
            return 1;
        }
    } else {
        if (!client.first(why) || !client.second(why)) {
            fprintf(stderr, "FAIL: live worker inference: %s\n", why.c_str());
            return 1;
        }
    }

    // 1,000-iteration IPC ping latency.
    std::vector<double> us;
    us.reserve(1000);
    for (int i = 0; i < 1000; i++) {
        auto t0 = std::chrono::steady_clock::now();
        if (!client.ping(why)) { fprintf(stderr, "FAIL: ping %d: %s\n", i, why.c_str()); return 1; }
        us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
    }

    // Verify hang timeout triggers SIGKILL and clean recovery.
    auto th0 = std::chrono::steady_clock::now();
    bool hung_ok = client.trigger_hang_test(why, 100);
    double kill_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - th0).count();
    if (hung_ok || bool(client)) {
        fprintf(stderr, "FAIL: hang test did not kill worker (hung_ok=%d alive=%d)\n", hung_ok, bool(client));
        return 1;
    }

    const double host_after = rsworker::phys_footprint_mb();
    if (loaded("CoreML.framework")) {
        fprintf(stderr, "FAIL: CoreML.framework loaded in parent after hang!\n");
        return 1;
    }

    printf("redstone-worker: ok (%s) coreml_in_parent=0 ipc_us p50=%.1f p95=%.1f p99=%.1f kill_ms=%.1f host_mb=%.1f/%.1f/%.1f worker_mb=%.1f->0.0\n",
           synthetic ? "synthetic" : "live",
           pct(us, 0.50), pct(us, 0.95), pct(us, 0.99), kill_ms,
           host_before, host_open, host_after, worker_open);
    return 0;
}
MM

/usr/bin/clang++ -arch arm64 -std=c++20 -mmacosx-version-min=15.0 -O2 -Wall -Wextra -Werror \
    -I"$here/bridge/metal" "$work/test.mm" -framework IOSurface -framework CoreFoundation -o "$work/test"

if [ -n "$redstone" ]; then
    "$work/test" "$worker" "$redstone/neural/$size" "$size"
else
    "$work/test" "$worker" "" "$size"
fi
