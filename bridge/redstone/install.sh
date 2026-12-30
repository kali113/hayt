#!/bin/sh
# Sets up optional AMD Redstone ML frame generation for Hayt:
#   sh bridge/redstone/install.sh
# Downloads AMD's FidelityFX SDK 2.4.0 frame-generation DLL and Khronos SPIRV-Cross
# (pinned SHA-256) into a temporary directory, extracts and converts the model and
# shaders into ~/Library/Application Support/Hayt/redstone,
# checks the converted folder on this Mac's GPU via smoke.sh, and deletes AMD's DLL.
# Nothing from AMD or generated from it ever enters the git repository.
# Safe to run again: an up-to-date folder is kept; a stale one is rebuilt from amd/.
# On M3 and newer (Apple 9+) it then prepares both networks for the Neural Engine at each output size and
# tests them there. They are only used where they are right and faster than this Mac's graphics chip; after
# a macOS update run this again, until then the graphics chip does all of it as before.
# Needs macOS 15+ (Metal 3.1+; M5 uses Metal 4.1), Xcode Command Line Tools, Python 3.9+.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
[ -f "$repo/tools/macos/host-banner.sh" ] && sh "$repo/tools/macos/host-banner.sh" "$repo" >&2 || true

default_root="$HOME/Library/Application Support/Hayt/redstone"
root="$default_root"

python_bin=""
for cand in /usr/bin/python3 python3; do
    if command -v "$cand" >/dev/null 2>&1; then
        python_bin="$cand"
        break
    fi
done
[ -n "$python_bin" ] || { echo "redstone: python3 is missing" >&2; exit 1; }

if [ -x /usr/bin/clang++ ]; then
    :
else
    echo "redstone: Xcode Command Line Tools are missing (xcode-select --install)" >&2
    exit 1
fi

"$python_bin" -E -s -B - "$here" "$root" <<'PY'
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

here = Path(sys.argv[1])
root = Path(sys.argv[2])
sys.path.insert(0, str(here))

import setup as rs
import stuecke



def neural_engine():
    """An extra: whatever goes wrong here, Redstone itself is installed and runs on the graphics chip."""
    try:
        rs.neural(root)
    except (OSError, ValueError, KeyError, TypeError) as e:
        print(f"redstone: the Neural Engine is not used: {e}")


rs.aufraeumen(root)
state = rs.pruefen(root)
if state == "gut" and rs.bereit(root):
    print(f"redstone: already installed and verified at {root}")
    neural_engine()
    sys.exit(0)

cache = root.parent / ".redstone-cache"
cache.mkdir(parents=True, exist_ok=True)
cross_bin = root.parent / ".redstone-tools" / "spirv-cross"
staging = root.with_name(f"{rs.ORDNER}.new")
shutil.rmtree(staging, ignore_errors=True)

try:
    if state == "alt" and (root / "amd/model.bin").is_file():
        print(f"redstone: rebuilding {root} from existing amd/ files (no download)")
        source = root
    else:
        print(f"redstone: downloading AMD FidelityFX SDK 2.4.0 frame generation file ({rs.DLL.byte // (1024*1024)} MiB)")
        stuecke.holen([rs.DLL, rs.LIZENZ], cache, sag=print)
        source = stuecke.ort(cache, rs.DLL)

    try:
        rs.umwandeln(source, staging, cross_bin)
    except rs.AndererUebersetzer:
        print(f"redstone: fetching and building pinned spirv-cross ({rs.KHRONOS_MARKE})")
        stuecke.holen(rs.khronos(), cache, sag=print)
        took = rs.uebersetzer_bauen(cache, cross_bin, cache / "spirv-cross-build.log")
        print(f"redstone: built spirv-cross in {took:.1f} s")
        rs.umwandeln(source, staging, cross_bin)

    rs.lizenz(cache, root if root.is_dir() else None, staging)

    print("redstone: running GPU smoke test (smoke.sh --json)")
    r = rs.lauf(["/bin/sh", str(rs.PROBE), str(staging), "--json"], 300)
    res = rs.antwort(r.stdout)
    if r.returncode != 0 or not res.get("ok"):
        why = res.get("why") or (r.stderr.strip().splitlines() or [f"exit {r.returncode}"])[-1]
        raise rs.Fehler(f"GPU smoke test failed: {why}")
    rs.eintragen(staging, res)

    root.parent.mkdir(parents=True, exist_ok=True)
    rs.tauschen(staging, root)
    print(f"redstone: ready at {root} (way={res.get('way')}, {res.get('ms')} ms/frame)")
    neural_engine()
finally:
    shutil.rmtree(staging, ignore_errors=True)
    # Never keep AMD's DLL once converted (keep only LICENSE text in root/amd/).
    dll_path = stuecke.ort(cache, rs.DLL)
    if dll_path.exists():
        dll_path.unlink(missing_ok=True)
PY
