#!/bin/sh
# The saves folder: one folder, outside every Wine prefix, for what the game keeps between sessions (saves, the
# in-game F10 settings, controls.ini, title profiles, screenshots). Rosetta 2 and native ARM64 Wine each use their own
# Wine prefix, so before this folder each runtime saw only its own saves. Not chip-specific.
#
#   tools/macos/saves-folder.sh path                 prints the folder
#   tools/macos/saves-folder.sh prepare              brings in the saves of every Wine prefix not brought in yet, then
#                                                    prints the folder (hayt.sh runs this before every start)
#   tools/macos/saves-folder.sh sync-mast-in <dir>   prepares, rescues any newer saves in Mast's <dir>, and mirrors
#                                                    the shared folder into <dir> (touches .hayt-synced-at)
#   tools/macos/saves-folder.sh sync-mast-out <dir>  copies updated saves/settings/controls from Mast's <dir> back
#                                                    into the shared folder (touches .hayt-synced-at)
#   tools/macos/saves-folder.sh import [--preview] <folder>
#                                                    non-destructively merges saves from a Saves folder, title folder,
#                                                    support folder, Wine prefix, CrossOver bottle, or Mast container
#                                                    (--preview is read-only and prints what would change)
#   tools/macos/saves-folder.sh set <folder>         copies the current folder's contents into <folder>, then uses it
#   tools/macos/saves-folder.sh reset                the same, back to the default folder
#
# The default is ~/Library/Application Support/Hayt/Saves; `set` records another in
# ~/Library/Application Support/Hayt/saves-folder. Nothing here deletes or overwrites a save: when two copies of a
# title's saves differ, the one with the newest save file is used and the other is copied to Backups/ in the saves
# folder. A Wine prefix's own copy is left where it was. Each prefix is brought in once (listed in
# ~/Library/Application Support/Hayt/imported-prefixes), so a prefix's older saves never come back later.
set -eu

support="${HAYT_SUPPORT_DIR:-$HOME/Library/Application Support/Hayt}"
pointer="$support/saves-folder"
imported="$support/imported-prefixes"
stamp=$(date +%Y%m%d-%H%M%S)

say() { printf 'saves folder: %s\n' "$*" >&2; }

folder() {
    if [ -s "$pointer" ]; then
        f=$(head -n 1 "$pointer")
        case "$f" in /*) printf '%s\n' "$f"; return ;; esac
    fi
    printf '%s\n' "$support/Saves"
}

# Seconds since 1970 of the newest file under <title dir>/saves, or 0 when it has none.
newest() {
    [ -d "$1/saves" ] || { echo 0; return; }
    n=$(find "$1/saves" -type f -exec stat -f %m {} + 2>/dev/null | sort -n | tail -n 1)
    echo "${n:-0}"
}

# Copies a file or folder to <dst>, which must not exist, through a temporary name so that a failed copy leaves
# nothing half-written under the real name. Clones on APFS.
copy() {
    tmp="$(dirname "$2")/.copying-$$-$(basename "$2")"
    rm -rf "$tmp"
    if ! cp -cRp "$1" "$tmp" 2>/dev/null; then
        rm -rf "$tmp"
        cp -Rp "$1" "$tmp" || { rm -rf "$tmp"; return 1; }
    fi
    mv "$tmp" "$2"
}

# Copies <src> into <dst> via a temp path in the same directory, swapping <dst> atomically when it exists.
replace_atomically() {
    src=$1 dst=$2
    parent=$(dirname "$dst")
    base=$(basename "$dst")
    mkdir -p "$parent"
    tmp="$parent/.copying-$$-$base"
    old="$parent/.old-$$-$base"
    rm -rf "$tmp" "$old"
    if ! cp -cRp "$src" "$tmp" 2>/dev/null; then
        rm -rf "$tmp"
        cp -Rp "$src" "$tmp" || { rm -rf "$tmp"; return 1; }
    fi
    if [ -e "$dst" ]; then
        mv "$dst" "$old" || { rm -rf "$tmp"; return 1; }
        if ! mv "$tmp" "$dst"; then
            mv "$old" "$dst" || true
            rm -rf "$tmp"
            return 1
        fi
        rm -rf "$old"
    else
        mv "$tmp" "$dst" || { rm -rf "$tmp"; return 1; }
    fi
}

# True when <marker> is missing or any file under <dir> (excluding temp/, marker, .DS_Store, crashes.log) is newer than <marker>.
has_newer_than_marker() {
    dir=$1 marker=$2
    [ -f "$marker" ] || return 0
    found=$(find "$dir" -path '*/temp' -prune -o -type f ! -name '.hayt-synced-at' ! -name '.DS_Store' ! -name 'crashes.log' ! -name '.copying-*' ! -name '.old-*' -newer "$marker" -print -quit 2>/dev/null || true)
    [ -n "$found" ]
}

# Mirrors the shared saves folder <src_dest> into Mast container saves directory <mast_saves>.
mirror_to_mast() {
    src_dest=$1 mast_saves=$2
    mkdir -p "$mast_saves"
    for item in "$src_dest"/* "$src_dest"/.[!.]*; do
        [ -e "$item" ] || continue
        name=$(basename "$item")
        case "$name" in .copying-*|.old-*|Backups|.DS_Store|.hayt-synced-at) continue ;; esac
        if [ -d "$item" ]; then
            if [ -d "$mast_saves/$name" ] && diff -rq -x temp -x .DS_Store -x crashes.log "$item" "$mast_saves/$name" >/dev/null 2>&1; then
                rm -f "$mast_saves/$name/crashes.log"
                continue
            fi
            replace_atomically "$item" "$mast_saves/$name" || return 1
            rm -f "$mast_saves/$name/crashes.log"
        elif [ -f "$item" ]; then
            if [ -f "$mast_saves/$name" ] && cmp -s "$item" "$mast_saves/$name"; then
                continue
            fi
            replace_atomically "$item" "$mast_saves/$name" || return 1
        fi
    done
    touch "$mast_saves/.hayt-synced-at"
}

# Validates whether a title's <saves_dir> matches Hayt's XGameSave layout under XUID 0009000000000001.
# Outputs: "ok", "xuid:<other>", or "foreign". Shortened test fixtures (e.g. saves/0009/...) stay "ok".
check_saves_layout() {
    sdir=$1
    [ -d "$sdir" ] || { printf 'ok\n'; return 0; }
    if [ -d "$sdir/0009000000000001" ]; then
        for scid in "$sdir/0009000000000001"/*; do
            [ -d "$scid" ] || continue
            for cont in "$scid"/*; do
                [ -d "$cont" ] || continue
                cname=$(basename "$cont")
                case "$cname" in
                    *~*)
                        for ver in "$cont"/v*; do
                            [ -f "$ver/manifest" ] && { printf 'ok\n'; return 0; }
                        done
                        ;;
                    *.*) ;;
                    *)
                        if [ -n "$(find "$cont" -maxdepth 1 -type f ! -name '.*' ! -name '*.*' -print -quit 2>/dev/null || true)" ]; then
                            printf 'ok\n'
                            return 0
                        fi
                        ;;
                esac
            done
        done
    fi
    other_xuid=""
    for child in "$sdir"/*; do
        [ -d "$child" ] || continue
        chname=$(basename "$child")
        case "$chname" in
            [0-9A-Fa-f][0-9A-Fa-f][0-9A-Fa-f][0-9A-Fa-f][0-9A-Fa-f][0-9A-Fa-f][0-9A-Fa-f][0-9A-Fa-f][0-9A-Fa-f][0-9A-Fa-f][0-9A-Fa-f][0-9A-Fa-f][0-9A-Fa-f][0-9A-Fa-f][0-9A-Fa-f][0-9A-Fa-f])
                ch_upper=$(printf '%s' "$chname" | tr 'a-f' 'A-F')
                if [ "$ch_upper" != "0009000000000001" ]; then
                    other_xuid=$chname
                    break
                fi
                ;;
        esac
    done
    if [ -n "$other_xuid" ]; then
        printf 'xuid:%s\n' "$other_xuid"
        return 0
    fi
    if [ -n "$(find "$sdir" -maxdepth 1 -type f -name '*.*' ! -name '.DS_Store' -print -quit 2>/dev/null || true)" ]; then
        printf 'foreign\n'
        return 0
    fi
    printf 'ok\n'
}

# Warns if someone manually copied saves/ or data/ directly into the shared saves root instead of <TitleID>/saves/.
warn_misnested() {
    wd=$1
    for bad in saves Saves data Data; do
        if has_exact_dir "$wd" "$bad"; then
            say "warning: found top-level '$bad/' inside $wd — title saves belong under $wd/<TitleID>/saves/ (for example, $wd/7952987A/saves/)"
        fi
    done
}

# Exact case-sensitive directory check (avoids APFS case-insensitive confusion between Saves/ and saves/).
has_exact_dir() {
    [ -d "$1" ] || return 1
    ls -1 "$1" 2>/dev/null | grep -Fqx "$2" && [ -d "$1/$2" ]
}

# True when <name> is an 8-digit hex title ID.
is_hex_title() {
    case "$1" in
        [0-9A-Fa-f][0-9A-Fa-f][0-9A-Fa-f][0-9A-Fa-f][0-9A-Fa-f][0-9A-Fa-f][0-9A-Fa-f][0-9A-Fa-f]) return 0 ;;
        *) return 1 ;;
    esac
}

# Returns <path> if unused, otherwise <path>-2, <path>-3, ... so same-second backups never collide.
unique_path() {
    cand=$1
    if [ ! -e "$cand" ]; then
        printf '%s\n' "$cand"
        return 0
    fi
    n=2
    while [ -e "$cand-$n" ]; do
        n=$((n + 1))
    done
    printf '%s\n' "$cand-$n"
}

# Copies only valid title parts (saves, storage, settings.ini) into <dst_title> atomically, skipping temp/.
copy_title_parts() {
    src_t=$1 dst_t=$2
    parent=$(dirname "$dst_t")
    base=$(basename "$dst_t")
    mkdir -p "$parent"
    tmp="$parent/.copying-$$-$base"
    rm -rf "$tmp"
    mkdir -p "$tmp" || return 1
    for part in saves storage settings.ini; do
        if [ -e "$src_t/$part" ]; then
            if ! cp -cRp "$src_t/$part" "$tmp/$part" 2>/dev/null; then
                rm -rf "$tmp/$part"
                cp -Rp "$src_t/$part" "$tmp/$part" || { rm -rf "$tmp"; return 1; }
            fi
        fi
    done
    mv "$tmp" "$dst_t" || { rm -rf "$tmp"; return 1; }
}

# Copies a title's saves, storage and settings to a unique path under Backups/<stamp>-<label>/<title> (not temp/).
backup() {
    dst=$(unique_path "$dest/Backups/$stamp-$3/$2")
    mkdir -p "$dst"
    for part in saves storage settings.ini; do
        [ -e "$1/$part" ] && [ ! -e "$dst/$part" ] && { copy "$1/$part" "$dst/$part" || return 1; }
    done
    say "kept the other copy of $2 in $dst"
}

# True when controls.ini binds anything itself: the first run writes every line commented out.
customized() { grep -q -v -E '^[[:space:]]*(;|$)' "$1" 2>/dev/null; }

# Counters populated by merge_title / merge / merge_import_root (used by `import` for its summary line).
import_applied=0
import_replaced=0
import_backed_up=0
import_identical=0
import_controls=0

# Merges one title directory <src_title> into $dest/<title_name>.
merge_title() {
    item=$1 name=$2 label=$3
    [ -d "$item/saves" ] || return 0
    s=$(newest "$item")
    [ "$s" -gt 0 ] || return 0
    if [ ! -e "$dest/$name" ]; then
        copy_title_parts "$item" "$dest/$name" || return 1
        import_applied=$((import_applied + 1))
        return 0
    fi
    if diff -rq "$item/saves" "$dest/$name/saves" >/dev/null 2>&1; then
        import_identical=$((import_identical + 1))
        return 0
    fi
    d=$(newest "$dest/$name")
    if [ "$s" -gt "$d" ]; then
        # The source has the newer saves: the folder's copy moves to a unique Backups/ path and the source's takes its place.
        bak=$(unique_path "$dest/Backups/$stamp-before-$label/$name")
        mkdir -p "$(dirname "$bak")"
        mv "$dest/$name" "$bak"
        if ! copy_title_parts "$item" "$dest/$name"; then
            mv "$bak" "$dest/$name"
            return 1
        fi
        import_applied=$((import_applied + 1))
        if [ "$d" -gt 0 ]; then
            import_replaced=$((import_replaced + 1))
            say "$name: newer saves from $label; the older ones are in $bak"
        fi
    else
        backup "$item" "$name" "$label" || return 1
        import_backed_up=$((import_backed_up + 1))
    fi
}

# True when <dir> looks like a saves root (contains a non-empty <title>/saves directory or a customized controls.ini).
has_saves_root() {
    cand=$1
    [ -d "$cand" ] || return 1
    if [ -f "$cand/controls.ini" ] && customized "$cand/controls.ini"; then
        return 0
    fi
    for sub in "$cand"/*; do
        [ -d "$sub" ] || continue
        subname=$(basename "$sub")
        case "$subname" in .copying-*|.old-*|Backups) continue ;; esac
        if has_exact_dir "$sub" saves && [ "$(newest "$sub")" -gt 0 ]; then
            return 0
        fi
    done
    return 1
}

# Safe merge used by explicit `import`: copies ONLY valid title parts (saves, storage, settings.ini) and customized controls.ini.
merge_import_root() {
    src=$1 label=$2
    for item in "$src"/* "$src"/.[!.]*; do
        [ -e "$item" ] || continue
        name=$(basename "$item")
        case "$name" in .copying-*|.old-*|Backups|.DS_Store|.hayt-synced-at) continue ;; esac
        if [ "$name" = controls.ini ]; then
            if [ ! -e "$dest/controls.ini" ]; then
                customized "$item" || continue
                copy "$item" "$dest/controls.ini" || return 1
                import_controls=$((import_controls + 1))
            elif customized "$item" && ! customized "$dest/controls.ini"; then
                bak_dir=$(unique_path "$dest/Backups/$stamp-$label")
                mkdir -p "$bak_dir"
                mv "$dest/controls.ini" "$bak_dir/controls.ini.replaced"
                copy "$item" "$dest/controls.ini" || return 1
                import_controls=$((import_controls + 1))
            elif customized "$item" && ! cmp -s "$item" "$dest/controls.ini"; then
                bak_dir=$(unique_path "$dest/Backups/$stamp-$label")
                mkdir -p "$bak_dir"
                cp -p "$item" "$bak_dir/controls.ini"
                import_controls=$((import_controls + 1))
            fi
            continue
        fi
        [ -d "$item" ] || continue
        if has_exact_dir "$item" saves; then
            merge_title "$item" "$name" "$label" || return 1
        fi
    done
    return 0
}

# Brings the data folder <src> into $dest. <label> names it in Backups/.
merge() {
    src=$1 label=$2
    for item in "$src"/* "$src"/.[!.]*; do
        [ -e "$item" ] || continue
        name=$(basename "$item")
        case "$name" in .copying-*|.old-*|Backups|.DS_Store|.hayt-synced-at) continue ;; esac
        if [ ! -e "$dest/$name" ]; then
            copy "$item" "$dest/$name" || return 1
            if [ -d "$item/saves" ]; then
                import_applied=$((import_applied + 1))
            elif [ "$name" = controls.ini ] && customized "$item"; then
                import_controls=$((import_controls + 1))
            fi
            continue
        fi
        if [ "$name" = controls.ini ]; then
            # Keep the folder's own keys; take the source's only when the folder's are the untouched template.
            if customized "$item" && ! customized "$dest/$name"; then
                bak_dir=$(unique_path "$dest/Backups/$stamp-$label")
                mkdir -p "$bak_dir"
                mv "$dest/$name" "$bak_dir/controls.ini.replaced"
                copy "$item" "$dest/$name" || return 1
                import_controls=$((import_controls + 1))
            elif customized "$item" && ! cmp -s "$item" "$dest/$name"; then
                bak_dir=$(unique_path "$dest/Backups/$stamp-$label")
                mkdir -p "$bak_dir"
                cp -p "$item" "$bak_dir/controls.ini"
                import_controls=$((import_controls + 1))
            fi
            continue
        fi
        [ -d "$item/saves" ] || continue  # A title's folder; anything else already there stays.
        merge_title "$item" "$name" "$label" || return 1
    done
    return 0
}

# Emits deduplicated import targets (`title:<path>` or `root:<path>`) inside <src_canon>, excluding <dest>.
discover_import_targets() {
    src_c=$1 dest_c=$2
    src_b=$(basename "$src_c")
    found_any=0
    {
        # 1. Direct single title folder containing lowercase saves/ (not itself named Saves/saves).
        if has_exact_dir "$src_c" saves && [ "$(newest "$src_c")" -gt 0 ]; then
            case "$src_b" in
                [Ss][Aa][Vv][Ee][Ss]) ;;
                *)
                    if ! has_saves_root "$src_c/saves"; then
                        printf 'title:%s\n' "$src_c"
                        found_any=1
                    fi
                    ;;
            esac
        fi
        # 2. Direct saves root.
        if [ "$found_any" -eq 0 ] && has_saves_root "$src_c"; then
            printf 'root:%s\n' "$src_c"
            found_any=1
        fi
        # 3. Known sub-layouts (support folders, Mast containers, Wine prefixes, CrossOver bottles).
        if [ "$found_any" -eq 0 ]; then
            for cand in "$src_c"/Saves \
                        "$src_c"/data \
                        "$src_c"/Data \
                        "$src_c"/*/saves \
                        "$src_c"/Containers/*/*/saves \
                        "$src_c"/drive_c/users/*/AppData/Local/*/data \
                        "$src_c"/drive_c/users/*/AppData/Local/*/saves \
                        "$src_c"/drive_c/users/*/AppData/Roaming/*/data \
                        "$src_c"/Bottles/*/drive_c/users/*/AppData/Local/*/data \
                        "$src_c"/target/wineprefix*/drive_c/users/*/AppData/Local/*/data; do
                [ -d "$cand" ] || continue
                case "$cand" in */users/Public/*) continue ;; esac
                cand_c=$(cd "$cand" && pwd -P)
                case "$cand_c/" in "$dest_c"/*) continue ;; esac
                has_saves_root "$cand_c" || continue
                printf 'root:%s\n' "$cand_c"
                found_any=1
            done
        fi
        # 4. Bounded generic fallback scan for nested 8-hex title folders with lowercase saves/.
        if [ "$found_any" -eq 0 ]; then
            find "$src_c" -maxdepth 12 \
                \( -name .git -o -name Backups -o -name temp -o -name cache -o -name shaders -o -name 'metal-cache-*' -o -name node_modules \) -prune \
                -o -type d -name saves -print 2>/dev/null | while IFS= read -r sdir; do
                [ "$(basename "$sdir")" = "saves" ] || continue
                tdir=$(dirname "$sdir")
                tname=$(basename "$tdir")
                is_hex_title "$tname" || continue
                tdir_c=$(cd "$tdir" && pwd -P)
                case "$tdir_c/" in "$dest_c"/*) continue ;; esac
                [ "$(newest "$tdir_c")" -gt 0 ] || continue
                printf 'title:%s\n' "$tdir_c"
            done
        fi
    } | awk '!seen[$0]++'
}

# The hayt data folders of every Wine prefix this checkout or the shared ARM64 cache has, the current one too.
prefixes() {
    root=$(cd "$(dirname "$0")/../.." && pwd -P)
    {
        for pfx in "$root"/target/wineprefix-play "$root"/target/wineprefix-arm64-play \
                   "$root"/target/wineprefix-arm64-play-crossarch \
                   "$HOME"/Library/Caches/hayt-macos-arm64/target/wineprefix-arm64-play \
                   "$HOME"/Library/Caches/hayt-macos-arm64/target/wineprefix-arm64-play-crossarch \
                   ${WINEPREFIX:+"$WINEPREFIX"}; do
            for data in "$pfx"/drive_c/users/*/AppData/Local/hayt/data \
                        "$pfx"/drive_c/users/*/AppData/Local/winmac/data; do
                [ -d "$data" ] || continue
                case "$data" in */users/Public/*) continue ;; esac
                (cd "$data" && pwd -P)
            done
        done
        if [ -s "$HOME/Library/Application Support/WinMac/saves-folder" ]; then
            wm_custom=$(head -n 1 "$HOME/Library/Application Support/WinMac/saves-folder")
            case "$wm_custom" in /*) [ -d "$wm_custom" ] && (cd "$wm_custom" && pwd -P) ;; esac
        fi
        if [ -d "$HOME/Library/Application Support/WinMac/Saves" ]; then
            (cd "$HOME/Library/Application Support/WinMac/Saves" && pwd -P)
        fi
        for mast_data in "$HOME/Library/Application Support/Mast/Containers"/*/*/saves; do
            [ -d "$mast_data" ] || continue
            has_saves_root "$mast_data" || continue
            (cd "$mast_data" && pwd -P)
        done
    } | awk '!seen[$0]++'
}

lock() {
    mkdir -p "$support"
    i=0
    until mkdir "$support/.lock" 2>/dev/null; do
        # A lock left by a killed run.
        if [ -n "$(find "$support/.lock" -maxdepth 0 -mmin +10 2>/dev/null)" ]; then rmdir "$support/.lock" 2>/dev/null || true; fi
        i=$((i + 1))
        [ "$i" -le 30 ] || { say "another Hayt is moving saves; try again"; exit 1; }
        sleep 1
    done
    trap 'rmdir "$support/.lock" 2>/dev/null || true' EXIT
}

prepare() {
    dest=$(folder)
    mkdir -p "$dest"
    dest=$(cd "$dest" && pwd -P)
    touch "$imported"
    list=$(prefixes)
    while IFS= read -r data; do
        [ -n "$data" ] && [ "$data" != "$dest" ] || continue
        grep -Fxq "$data" "$imported" && continue
        label=$(printf '%s' "$data" | sed -E 's#.*/(wineprefix[^/]*)/drive_c/users/([^/]*)/.*#\1-\2#; s#.*/Mast/Containers/([A-Za-z0-9]{8})[^/]*/([^/]+)/saves$#mast-\1-\2#; s#.*/WinMac/Saves$#winmac#; s#[^A-Za-z0-9._-]#_#g')
        if ! merge "$data" "$label"; then
            say "could not copy the saves of $data; left them there"
            return 1
        fi
        printf '%s\n' "$data" >> "$imported"
        say "brought in the saves of $data (left in place as they were)"
    done <<EOF
$list
EOF
    warn_misnested "$dest"
}

case "${1:-}" in
    path) folder ;;
    prepare)
        lock
        prepare
        folder
        ;;
    sync-mast-in)
        [ $# -eq 2 ] || { echo "usage: $0 sync-mast-in <mast_saves_dir>" >&2; exit 2; }
        case "$2" in /*) mast_saves=$2 ;; *) mast_saves="$PWD/$2" ;; esac
        lock
        prepare
        dest=$(folder)
        mkdir -p "$dest"
        dest=$(cd "$dest" && pwd -P)
        if [ -d "$mast_saves" ] && has_newer_than_marker "$mast_saves" "$mast_saves/.hayt-synced-at"; then
            mast_canon=$(cd "$mast_saves" && pwd -P)
            label=$(printf '%s' "$mast_canon" | sed -E 's#.*/Mast/Containers/([A-Za-z0-9]{8})[^/]*/([^/]+)/saves$#mast-\1-\2#; s#.*#mast#')
            case "$mast_canon" in
                */Mast/Containers/*/*/saves) ;;
                *) label="mast" ;;
            esac
            if ! merge "$mast_canon" "$label"; then
                say "could not merge saves from $mast_canon; left them there"
                exit 1
            fi
            touch "$imported"
            grep -Fxq "$mast_canon" "$imported" || printf '%s\n' "$mast_canon" >> "$imported"
        fi
        mirror_to_mast "$dest" "$mast_saves"
        folder
        ;;
    sync-mast-out)
        [ $# -eq 2 ] || { echo "usage: $0 sync-mast-out <mast_saves_dir>" >&2; exit 2; }
        case "$2" in /*) mast_saves=$2 ;; *) mast_saves="$PWD/$2" ;; esac
        lock
        if [ ! -d "$mast_saves" ]; then
            folder
            exit 0
        fi
        dest=$(folder)
        mkdir -p "$dest"
        dest=$(cd "$dest" && pwd -P)
        marker="$mast_saves/.hayt-synced-at"
        for item in "$mast_saves"/* "$mast_saves"/.[!.]*; do
            [ -e "$item" ] || continue
            name=$(basename "$item")
            case "$name" in .copying-*|.old-*|Backups|.DS_Store|.hayt-synced-at|temp) continue ;; esac
            if [ "$name" = controls.ini ]; then
                if [ ! -e "$dest/controls.ini" ] || { ! cmp -s "$item" "$dest/controls.ini" && [ "$item" -nt "$dest/controls.ini" ]; }; then
                    replace_atomically "$item" "$dest/controls.ini" || exit 1
                fi
                continue
            fi
            if [ -d "$item/saves" ]; then
                if [ ! -e "$dest/$name" ]; then
                    copy "$item" "$dest/$name" || exit 1
                    continue
                fi
                s=$(newest "$item")
                d=$(newest "$dest/$name")
                if ! diff -rq "$item/saves" "$dest/$name/saves" >/dev/null 2>&1; then
                    if [ "$s" -ge "$d" ]; then
                        replace_atomically "$item/saves" "$dest/$name/saves" || exit 1
                    else
                        backup "$item" "$name" "mast-out" || exit 1
                    fi
                fi
                if [ -f "$item/settings.ini" ] && { [ ! -e "$dest/$name/settings.ini" ] || { ! cmp -s "$item/settings.ini" "$dest/$name/settings.ini" && [ "$item/settings.ini" -nt "$dest/$name/settings.ini" ]; }; }; then
                    replace_atomically "$item/settings.ini" "$dest/$name/settings.ini" || exit 1
                fi
                if [ -d "$item/storage" ]; then
                    if [ ! -d "$dest/$name/storage" ]; then
                        copy "$item/storage" "$dest/$name/storage" || exit 1
                    elif ! diff -rq -x .DS_Store "$item/storage" "$dest/$name/storage" >/dev/null 2>&1 && has_newer_than_marker "$item/storage" "$marker"; then
                        replace_atomically "$item/storage" "$dest/$name/storage" || exit 1
                    fi
                fi
            elif [ ! -e "$dest/$name" ]; then
                copy "$item" "$dest/$name" || exit 1
            fi
            if [ -d "$item" ] && [ -s "$item/crashes.log" ]; then
                if [ ! -f "$dest/$name/crashes.log" ] || { ! cmp -s "$item/crashes.log" "$dest/$name/crashes.log" && { [ "$item/crashes.log" -nt "$dest/$name/crashes.log" ] || [ ! -f "$marker" ] || [ "$item/crashes.log" -nt "$marker" ]; }; }; then
                    mkdir -p "$dest/$name"
                    replace_atomically "$item/crashes.log" "$dest/$name/crashes.log" || exit 1
                fi
            fi
        done
        touch "$marker"
        folder
        ;;
    import)
        preview=0
        if [ "${2:-}" = "--preview" ]; then
            [ $# -eq 3 ] || { echo "usage: $0 import [--preview] <folder>" >&2; exit 2; }
            preview=1
            src_arg=$3
        else
            [ $# -eq 2 ] || { echo "usage: $0 import [--preview] <folder>" >&2; exit 2; }
            src_arg=$2
        fi
        [ -d "$src_arg" ] || { say "folder not found: $src_arg"; exit 1; }
        src_canon=$(cd "$src_arg" && pwd -P)
        if [ "$preview" -eq 1 ]; then
            dest=$(folder)
            if [ -d "$dest" ]; then
                dest=$(cd "$dest" && pwd -P)
            fi
        else
            lock
            prepare
            dest=$(folder)
            mkdir -p "$dest"
            dest=$(cd "$dest" && pwd -P)
        fi
        if [ "$src_canon" = "$dest" ]; then
            say "that is already your current Hayt saves folder"
            exit 1
        fi
        case "$src_canon/" in "$dest"/*) say "choose a folder outside the current Hayt saves folder"; exit 1 ;; esac
        case "$dest/" in "$src_canon"/*) say "choose a folder that does not contain the current Hayt saves folder"; exit 1 ;; esac
        src_name=$(basename "$src_canon")
        label=$(printf 'import-%s' "$src_name" | sed -E 's#[^A-Za-z0-9._-]#_#g')
        targets=$(discover_import_targets "$src_canon" "$dest")
        if [ -z "$targets" ]; then
            say "no saves found in $src_canon — choose a Saves folder, a title folder containing saves/, or a Wine prefix / container"
            exit 1
        fi
        layout_warning=""
        note_layout() {
            nl_res=$(check_saves_layout "$1/saves")
            case "$nl_res" in
                xuid:*)
                    nl_other=${nl_res#xuid:}
                    nl_msg="Note: found XUID $nl_other instead of Hayt's 0009000000000001; the title will ignore saves from another XUID until under 0009000000000001."
                    case "$layout_warning" in *"$nl_msg"*) ;; *) layout_warning="${layout_warning:+$layout_warning }$nl_msg" ;; esac
                    ;;
                foreign)
                    nl_msg="Note: files in saves/ do not match Hayt's XGameSave container format (saves/0009000000000001/<scid>/<Container>~<hash>/v<N>/manifest); the title may not read them."
                    case "$layout_warning" in *"$nl_msg"*) ;; *) layout_warning="${layout_warning:+$layout_warning }$nl_msg" ;; esac
                    ;;
            esac
        }
        if [ "$preview" -eq 1 ]; then
            will_add=0
            will_update=0
            will_backup_only=0
            will_match=0
            will_controls=0
            titles=""
            preview_title() {
                pt_dir=$1 pt_name=$2
                [ -d "$pt_dir/saves" ] || return 0
                ps=$(newest "$pt_dir")
                [ "$ps" -gt 0 ] || return 0
                note_layout "$pt_dir"
                case " $titles " in *" $pt_name "*) ;; *) titles="${titles:+$titles }$pt_name" ;; esac
                if [ ! -e "$dest/$pt_name" ]; then
                    will_add=$((will_add + 1))
                elif diff -rq "$pt_dir/saves" "$dest/$pt_name/saves" >/dev/null 2>&1; then
                    will_match=$((will_match + 1))
                else
                    pd=$(newest "$dest/$pt_name")
                    if [ "$ps" -gt "$pd" ]; then
                        will_update=$((will_update + 1))
                    else
                        will_backup_only=$((will_backup_only + 1))
                    fi
                fi
            }
            while IFS= read -r entry; do
                [ -n "$entry" ] || continue
                kind=${entry%%:*}
                tpath=${entry#*:}
                if [ "$kind" = title ]; then
                    preview_title "$tpath" "$(basename "$tpath")"
                else
                    for item in "$tpath"/*; do
                        [ -e "$item" ] || continue
                        iname=$(basename "$item")
                        case "$iname" in .copying-*|.old-*|Backups|.DS_Store|.hayt-synced-at) continue ;; esac
                        if [ "$iname" = controls.ini ]; then
                            customized "$item" && will_controls=$((will_controls + 1))
                        elif [ -d "$item" ] && has_exact_dir "$item" saves; then
                            preview_title "$item" "$iname"
                        fi
                    done
                fi
            done <<EOF
$targets
EOF
            title_label=${titles:-saves}
            if [ "$will_update" -gt 0 ]; then
                msg="Found newer saves for $title_label from $src_name. Your current copy will be backed up to Backups/ before importing. Nothing in the source folder will be modified."
            elif [ "$will_add" -gt 0 ]; then
                msg="Found saves for $title_label from $src_name to add to your Hayt Saves folder. Nothing in the source folder will be modified."
            elif [ "$will_backup_only" -gt 0 ]; then
                msg="Your current saves for $title_label are newer. The copy from $src_name will be saved to Backups/ only. Nothing in the source folder will be modified."
            elif [ "$will_controls" -gt 0 ]; then
                msg="Found customized controls.ini in $src_name to merge safely. Nothing in the source folder will be modified."
            else
                msg="Saves for $title_label from $src_name already match your current Hayt Saves. Nothing in the source folder will be modified."
            fi
            [ -n "$layout_warning" ] && msg="$msg $layout_warning"
            printf '%s\n' "$msg"
            exit 0
        fi
        import_applied=0
        import_replaced=0
        import_backed_up=0
        import_identical=0
        import_controls=0
        while IFS= read -r entry; do
            [ -n "$entry" ] || continue
            kind=${entry%%:*}
            tpath=${entry#*:}
            if [ "$kind" = title ]; then
                note_layout "$tpath"
                merge_title "$tpath" "$(basename "$tpath")" "$label" || { say "could not import saves from $tpath"; exit 1; }
            else
                for nitem in "$tpath"/*; do
                    [ -d "$nitem" ] || continue
                    niname=$(basename "$nitem")
                    case "$niname" in .copying-*|.old-*|Backups) continue ;; esac
                    has_exact_dir "$nitem" saves && [ "$(newest "$nitem")" -gt 0 ] && note_layout "$nitem"
                done
                merge_import_root "$tpath" "$label" || { say "could not import saves from $tpath"; exit 1; }
            fi
        done <<EOF
$targets
EOF
        if [ "$import_applied" -gt 0 ]; then
            msg="Imported saves from $src_name into Hayt Saves."
            if [ "$import_replaced" -gt 0 ]; then
                msg="$msg Previous saves were kept in Backups/."
            elif [ "$import_backed_up" -gt 0 ]; then
                msg="$msg Older copies were kept in Backups/."
            fi
        elif [ "$import_backed_up" -gt 0 ]; then
            msg="Your current saves are newer; kept the copy from $src_name in Backups/."
        elif [ "$import_controls" -gt 0 ]; then
            msg="Imported controls.ini from $src_name."
        elif [ "$import_identical" -gt 0 ]; then
            msg="Saves from $src_name already match your current Hayt Saves."
        else
            msg="No new saves found in $src_name."
        fi
        [ -n "$layout_warning" ] && msg="$msg $layout_warning"
        printf '%s\n' "$msg"
        ;;
    set|reset)
        if [ "$1" = set ]; then
            [ $# -eq 2 ] || { echo "usage: $0 set <folder>" >&2; exit 2; }
            case "$2" in /*) new=$2 ;; *) new="$PWD/$2" ;; esac
        else
            new="$support/Saves"
        fi
        lock
        prepare
        old=$(folder)
        mkdir -p "$new"
        new=$(cd "$new" && pwd -P)
        old=$(cd "$old" && pwd -P)
        case "$new/" in "$old"/*) [ "$new" = "$old" ] || { say "choose a folder outside the current saves folder"; exit 1; } ;; esac
        case "$old/" in "$new"/*) [ "$new" = "$old" ] || { say "choose a folder that is not around the current saves folder"; exit 1; } ;; esac
        if [ "$new" != "$old" ]; then
            dest=$new
            merge "$old" "previous-folder" || { say "could not copy into $new; still using $old"; exit 1; }
            say "copied $old into $new; the old folder is left as it was"
        fi
        if [ "$new" = "$(cd "$support" && pwd -P)/Saves" ]; then rm -f "$pointer"; else printf '%s\n' "$new" > "$pointer"; fi
        folder
        ;;
    *)
        sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//' >&2
        exit 2
        ;;
esac
