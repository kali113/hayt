#!/bin/sh
# SPDX-License-Identifier: GPL-3.0-or-later
# Builds the library or standalone out-of-process worker that runs AMD Redstone's two networks on the Neural Engine:
#   bridge/redstone/engine.sh FILE.dylib
#   bridge/redstone/engine.sh --worker FILE
# Only for arm64: under Rosetta macOS gives the Neural Engine to nobody. It stands alone, so that Core ML is only loaded by who opens it (redstone-engine.h).
set -e
here="$(cd "$(dirname "$0")" && pwd)"
if [ "$1" = "--worker" ]; then
    to="$2"
    [ -n "$to" ] || { echo "usage: $0 --worker FILE" >&2; exit 2; }
    echo '#include "redstone-worker.h"' | /usr/bin/clang++ -arch arm64 -std=c++20 -mmacosx-version-min=15.0 -O2 -fobjc-arc -Wall -Wextra -DREDSTONE_WORKER \
        -I"$here/../metal" -x objective-c++ - -framework CoreML -framework CoreVideo -framework IOSurface \
        -framework Foundation -o "$to"
    exit 0
fi
to="$1"
[ -n "$to" ] || { echo "usage: $0 FILE.dylib | --worker FILE" >&2; exit 2; }
echo '#include "redstone-neural.h"' | /usr/bin/clang++ -arch arm64 -std=c++20 -mmacosx-version-min=15.0 -O2 -fobjc-arc -fvisibility=hidden -Wall -Wextra -DREDSTONE_ENGINE \
    -I"$here/../metal" -dynamiclib -install_name @rpath/redstone-engine.dylib -x objective-c++ - -framework CoreML -framework CoreVideo -framework IOSurface \
    -framework Foundation -o "$to"
