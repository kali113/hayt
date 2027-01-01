#!/bin/sh
# Everything that needs a real Mac, in one run. It never starts the game.
# All at once, with more work queued than there are cores: the game translated and compiled from nothing, and the tests
# of the branches that have not run on a real chip. Tests that measure speed, and any that failed, run one at a time after.
# Each part has its own log in ~/hayt-mac-batch/logs, and all of it goes to one file to send back.
#   sh tools/macos/mac-batch.sh ["/path/to/game.exe"]
# For the missed-code test: brew install llvm lld mingw-w64 (without them it says NOT RUN).
#   sh tools/macos/mac-batch.sh quick      only what the last run left to check again, without the game
set -u
repo=$(cd "$(dirname "$0")/../.." && pwd)
results="$HOME/hayt-mac-batch-results.txt"
logs="$HOME/hayt-mac-batch/logs"
tmp=$(mktemp -d)
mkdir "$tmp/running"
load="$logs/load.txt"
trap 'rm -rf "$tmp"' EXIT
# Ctrl-C has to stop the parts running in the background too.
trap 'trap "" TERM; kill 0; exit 130' INT TERM
unset CARGO_TARGET_DIR

quick=
exe=${1-}
if [ "$exe" = quick ]; then
    quick=1
    exe=
elif [ -z "$exe" ]; then
    printf 'Drag the game .exe here and press Return (or just Return to skip the game part): '
    # Without -r, the backslashes Terminal adds when a file is dragged in are undone.
    read exe || exe=
fi
if [ -n "$exe" ] && [ ! -f "$exe" ]; then
    echo "No file at: $exe (the game part is skipped)"
    exe=
fi
if [ -n "$exe" ]; then
    exe=$(cd "$(dirname "$exe")" && pwd)/$(basename "$exe")
fi
cd "$repo" || exit 1
mkdir -p "$logs"
rm -f "$logs"/*.log

say() { echo "$*" | tee -a "$results"; }

# part ID NAME command...   Runs a command into its own log, then adds it to the results in one piece.
# With show=1 the output is also printed while it runs.
part() {
    id=$1
    name=$2
    shift 2
    log="$logs/$id.log"
    echo ">>> started: $name"
    : > "$tmp/running/$id"
    start=$(date +%s)
    if [ "${show:-0}" = 1 ]; then
        { "$@" 2>&1; echo $? > "$tmp/$id.rc"; } | tee "$log"
    else
        "$@" > "$log" 2>&1
        echo $? > "$tmp/$id.rc"
    fi
    rc=$(cat "$tmp/$id.rc")
    rm -f "$tmp/running/$id"
    took=$(($(date +%s) - start))
    until mkdir "$tmp/lock" 2>/dev/null; do sleep 1; done
    {
        echo ""
        echo "=== $name"
        # The end of a long output is where errors and totals are.
        if [ "$rc" != 0 ]; then
            grep -m 40 'error' "$log" | sed "s|$HOME|~|g"
        fi
        tail -n 120 "$log" | sed "s|$HOME|~|g"
        echo "--- $name: exit $rc, $took s"
    } >> "$results"
    rmdir "$tmp/lock"
    echo ">>> finished: $name (exit $rc, $took s)"
    return "$rc"
}

begun=$(date +%s)
: > "$results"
say "hayt mac batch, $(date)"
say "commit $(git rev-parse --short HEAD 2>/dev/null)"
say "$(sysctl -n machdep.cpu.brand_string), $(($(sysctl -n hw.memsize) / 1073741824)) GB, macOS $(sw_vers -productVersion)"
# Keeps the Mac awake until this script ends.
caffeinate -i -w $$ &

# Every 5 s: how busy the processors are, memory pressure (1 is normal), swap, and the parts running.
cores=$(sysctl -n hw.ncpu)
(
    t=0
    while [ -d "$tmp/running" ]; do
        cpu=$(ps -A -o %cpu= 2>/dev/null | awk -v n="$cores" '{ s += $1 } END { printf "%d", s / n }')
        pressure=$(sysctl -n kern.memorystatus_vm_pressure_level 2>/dev/null)
        swap=$(sysctl -n vm.swapusage 2>/dev/null | sed 's/.*used = \([^ ]*\).*/\1/')
        echo "${t}s cpu ${cpu}% pressure ${pressure} swap ${swap} : $(ls "$tmp/running" 2>/dev/null | tr '\n' ' ')"
        t=$((t + 5))
        sleep 5
    done
) > "$load" &
sampler=$!

branches="ab/everything ab/everything-risky ab/heap-compact ab/path-tracing"
# Branches not inside the four above, each with the checks of its own that no graphics run has covered. Three lines of
# work, so that they share build output without building over each other.
t=tools/tests
lane1="ab/big-own-compute:$t/own-compute.sh
ab/big-metalfx:$t/mfx-calm.sh,$t/mfx-drops.sh,$t/mfx-motion.sh
ab/aniso-floor:$t/aniso-floor.sh
ab/mfx-exposure:$t/mfx-exposure.sh"
lane2="ab/big-sun-clouds:tools/macos/tests/cloud-motion.sh
ab/big-hdr:$t/hdr-tone.sh,$t/bridge-config-apply.sh,$t/window-display-abi.sh
ab/new-wm-picture:$t/fg-size.sh
ab/tex-plain:$t/placed-atomic.sh"
lane3="ab/big-outdoor-shade:$t/ambient-open.sh,$t/ambient-hold-cache.sh,$t/ambient-smooth.sh
ab/more-pic:$t/cones-smooth.sh
ab/new-hm-picture:$t/picture-viewport.sh"
# Then the Rust tests of every branch not inside those four (ab/everything first, to compare against), and the whole host
# tests of ab/x3-combined. "crates" stands for the Rust tests, "all" for the whole host tests.
lane1="$lane1
$(printf 'ab/%s:crates\n' everything everything-risky anti-lag arm-fast-paths bcpack-neon big-fades big-made-frames big-probe-loop far-shadow-cull)
ab/anti-lag:tools/macos/tests/anti-lag.sh,$t/fg-drawable.sh
ab/big-made-frames:$t/fg-sun.sh,$t/fg-settle.sh"
lane2="$lane2
$(printf 'ab/%s:crates\n' halves-apart idle-thread-rest kept-pipelines lighting-split more-mem-picture more-zver-picture new-hm-shade no-pixel-format-view)"
lane3="$lane3
$(printf 'ab/%s:crates\n' probe-spacing queue-turn sweep-picture tequila title-loops update-rollback wake-for-work watch-quiet x3-combined)
ab/update-rollback:$t/bridge-config-apply.sh
ab/x3-combined:all"
# The branches pushed after that: their own checks and Rust tests; the whole host tests where a branch changes much.
lane1="$lane1
ab/eh-early-submit:tools/macos/tests/anti-lag.sh
ab/eh-early-submit:crates
ab/mw-fast-blas:crates
ab/mw-lod-test:$t/as-heap.sh,$t/sampler-lod-bias.sh
ab/mw-lod-test:crates
pr/dpad-stick:all
pr/dpad-stick:crates"
lane2="$lane2
ab/mw-m2-atomics:$t/air-direct.sh,$t/placed-atomic.sh
ab/mw-m2-atomics:crates
ab/zver-put-off:crates
ab/zver-rects:$t/air-direct.sh,$t/single-clamp.sh
ab/zver-rects:crates
pr/drain-clamp:all
pr/drain-clamp:crates"
lane3="$lane3
ab/zver-mesh-more:all
ab/zver-mesh-more:crates
pr/first-lane:all
pr/first-lane:crates
pr/read-retry:all
pr/read-retry:crates"
# What ab/everything-risky does not hold: the M1/M2 made frames a person still has to judge, the translator for the
# native route and the drawables fetched ahead. The rest of the night of Dec 31 is inside it, tested whole above.
lane1="$lane1
ab/nv-frames:all
ab/nv-frames:crates"
lane2="$lane2
ab/xn-native:translator"
# Left out of ab/everything-risky: its timing check was uneven on GitHub's virtual Mac, so a real chip has to say.
lane3="$lane3
ab/drawable:tools/tests/drawable-ahead.sh,tools/tests/fg-presenter.sh
ab/drawable:crates"
if [ -n "$quick" ]; then
    # What the run of Jan 1 left: the branches an older Mast stopped in their setup, the translator, and the Rust tests
    # of ab/everything-risky.
    branches="ab/everything ab/everything-risky"
    lane1="ab/everything-risky:crates
pr/dpad-stick:all
pr/drain-clamp:all"
    lane2="pr/first-lane:all
pr/read-retry:all"
    lane3="ab/nv-frames:all
ab/xn-native:translator"
fi
own=$(printf '%s\n%s\n%s\n' "$lane1" "$lane2" "$lane3" | sed 's/:.*//' | sort -u)
# Toolchain and downloads first, one at a time, so that no build waits for another's.
cargo --version > /dev/null
cargo fetch -q
# shellcheck disable=SC2086
part get "download the branches" bash tools/macos/mac-batch-host-tests.sh prepare $branches $own ab/native-o3

if [ -n "$exe" ]; then
    (
        # The lighter whole-program step, on many cores: the full one runs mostly on one. Turning it off does not
        # link on macOS.
        part build-native "build native" env CARGO_PROFILE_RELEASE_LTO=thin CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 \
            cargo build --release -p hayt-native || exit 1
        # A home of its own gives an empty object cache, so everything is compiled and nothing of yours is removed.
        # It is kept when this part fails, so that the next run only does what is left.
        home="$HOME/hayt-mac-batch/compile-home"
        mkdir -p "$home"
        show=1
        part compile "translate and compile the game from nothing, beside the tests (not started)" \
            env HOME="$home" ./target/release/hayt-native lift-dll "$exe" --out "$tmp/translate" || exit 1
        rm -rf "$HOME/hayt-mac-batch/compile-home"
        # The same game again with the branch that optimises harder, after the first so that memory is not shared.
        o3="$HOME/hayt-mac-batch/scout/wt/native-o3"
        part build-o3 "build native with -O3 and ThinLTO game code (ab/native-o3)" env \
            CARGO_PROFILE_RELEASE_LTO=thin CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 \
            cargo build --release -p hayt-native --manifest-path "$o3/Cargo.toml" --target-dir "$o3/target" || exit 1
        mkdir -p "$home-o3"
        part compile-o3 "compile and link the game with -O3, this chip's tuning and ThinLTO (not started)" \
            env HOME="$home-o3" "$o3/target/release/hayt-native" lift-dll "$exe" --out "$tmp/translate-o3" || exit 1
        rm -rf "$home-o3"
    ) &
    game=$!
fi

pids=
for branch in $branches; do
    part "${branch#ab/}" "tests of $branch, several at once" bash tools/macos/mac-batch-host-tests.sh side "$branch" &
    pids="$pids $!"
done
# The four tested branches build in their own trees. Every other tree borrows a line's build output for one part:
# moved in, not linked, as tests tell paths inside the checkout from paths outside it. Its sources are touched, or
# cargo would take another branch's newer output for its own.
borrow() {
    tree="$HOME/hayt-mac-batch/scout/wt/${1#ab/}"
    kept="$HOME/hayt-mac-batch/scout/target-lane$2"
    borrowed=0
    [ ! -L "$tree/target" ] || rm "$tree/target"
    case " $branches " in
    *" $1 "*) ;;
    *)
        if [ -d "$tree" ]; then
            rm -rf "$tree/target"
            [ ! -d "$kept" ] || mv "$kept" "$tree/target"
            (cd "$tree" && git ls-files -z | xargs -0 touch)
            borrowed=1
        fi ;;
    esac
}
give_back() {
    [ "$borrowed" = 0 ] || [ ! -d "$tree/target" ] || mv "$tree/target" "$kept"
}
lane() {
    n=$1
    printf '%s\n' "$2" | while IFS=: read -r branch list; do
        borrow "$branch" "$n"
        id=$(echo "${branch#ab/}" | tr / -)
        case $list in
        translator)
            # Made-up code only: each piece of x86-64 against its translation, and title code the lifter missed.
            part "$id" "translator tests of $branch" sh -c '
                cd "$1" || exit 1
                PATH="/opt/homebrew/opt/llvm/bin:/opt/homebrew/opt/lld/bin:$PATH"
                rc=0
                cargo test -q --no-fail-fast -p hayt-recomp || rc=1
                # The host in release, as it is run: without optimisation its tests do not link on a Mac.
                CARGO_PROFILE_RELEASE_LTO=thin CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 \
                    cargo test -q --release --no-fail-fast -p hayt-native || rc=1
                if [ -x /opt/homebrew/opt/llvm/bin/llvm-dlltool ] && [ -x /opt/homebrew/opt/lld/bin/ld.lld ] &&
                    [ -d /opt/homebrew/opt/mingw-w64 ]; then
                    cargo test -q -p hayt-rt --test missed || rc=1
                else
                    echo "error: NOT RUN, the missed-code test needs: brew install llvm lld mingw-w64"
                    rc=1
                fi
                exit $rc' sh "$tree" < /dev/null ;;
        bare:*)
            # The check alone: it needs nothing from the branch's setup.
            part "$id" "own check of $branch" sh "$tree/${list#bare:}" < /dev/null ;;
        crates)
            part "crates-$id" "Rust tests of $branch" \
                bash tools/macos/mac-batch-host-tests.sh crates "$branch" < /dev/null ;;
        all)
            part "$id" "tests of $branch, several at once" \
                bash tools/macos/mac-batch-host-tests.sh side "$branch" < /dev/null ;;
        *)
            # shellcheck disable=SC2046
            part "$id" "own checks of $branch" \
                bash tools/macos/mac-batch-host-tests.sh side "$branch" $(echo "$list" | tr ',' ' ') < /dev/null ;;
        esac
        give_back
    done
}
n=0
for list in "$lane1" "$lane2" "$lane3"; do
    n=$((n + 1))
    lane "$n" "$list" &
    pids="$pids $!"
done
if [ -z "$quick" ]; then
    part contact "contact shadow and sun ray pipelines (ab/path-tracing)" \
        sh tools/macos/mac-batch-contact.sh "$HOME/hayt-mac-batch/scout/wt/path-tracing" &
    pids="$pids $!"
fi

for pid in $pids; do
    wait "$pid"
done
if [ -n "$exe" ]; then
    wait $game
    say "$(grep -E '^hayt-native: ([0-9]+ s,|slowest:|linked|tuning)' "$logs/compile.log" 2>/dev/null)"
    say "with -O3 and ThinLTO:"
    say "$(grep -E '^hayt-native: ([0-9]+ s,|slowest:|linked|tuning)' "$logs/compile-o3.log" 2>/dev/null)"
else
    say ""
    skipped="no .exe given"
    [ -z "$quick" ] || skipped="quick run"
    say "=== game part skipped: $skipped"
fi

# From here on, one thing at a time: the Mac is meant to be quiet.
echo ">>> now the speed tests and any that failed, one at a time (low CPU is expected)"
for branch in $branches; do
    part "${branch#ab/}-alone" "tests of $branch that measure speed or failed, one at a time" \
        bash tools/macos/mac-batch-host-tests.sh alone "$branch"
done

kill "$sampler" 2>/dev/null
printf '%s\n%s\n%s\n' "$lane1" "$lane2" "$lane3" | while IFS=: read -r branch list; do
    case $list in crates | translator | bare:*) continue ;; esac
    [ "$list" != all ] || list=
    if [ -s "$HOME/hayt-mac-batch/scout/wt/${branch#ab/}.out/failed.txt" ] ||
        [ ! -s "$HOME/hayt-mac-batch/scout/wt/${branch#ab/}.out/env.sh" ]; then
        borrow "$branch" 1
        # The command line tool the tests run has to be this branch's.
        (cd "$tree" && cargo build -q -p hayt-cli) > /dev/null 2>&1 < /dev/null
        # shellcheck disable=SC2046
        part "$(echo "${branch#ab/}" | tr / -)-alone" "own checks of $branch that failed, one at a time" \
            bash tools/macos/mac-batch-host-tests.sh alone "$branch" $(echo "$list" | tr ',' ' ') < /dev/null
        give_back
    fi
done
if [ -z "$quick" ]; then
    part intersect "intersector against ray query on this chip, speed and same answers (ab/everything)" \
        sh "$HOME/hayt-mac-batch/scout/wt/everything/tools/macos/intersect-check.sh"
fi

say ""
say "=== load every 5 s"
cat "$load" >> "$results"
say ""
say "Done in $((($(date +%s) - begun) / 60)) minutes. Send back: $results"
