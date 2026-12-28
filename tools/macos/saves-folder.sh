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

# True when <marker> is missing or any file under <dir> (excluding temp/, marker, .DS_Store) is newer than <marker>.
has_newer_than_marker() {
    dir=$1 marker=$2
    [ -f "$marker" ] || return 0
    found=$(find "$dir" -path '*/temp' -prune -o -type f ! -name '.hayt-synced-at' ! -name '.DS_Store' ! -name '.copying-*' ! -name '.old-*' -newer "$marker" -print -quit 2>/dev/null || true)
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
            if [ -d "$mast_saves/$name" ] && diff -rq -x temp -x .DS_Store "$item" "$mast_saves/$name" >/dev/null 2>&1; then
                continue
            fi
            replace_atomically "$item" "$mast_saves/$name" || return 1
        elif [ -f "$item" ]; then
            if [ -f "$mast_saves/$name" ] && cmp -s "$item" "$mast_saves/$name"; then
                continue
            fi
            replace_atomically "$item" "$mast_saves/$name" || return 1
        fi
    done
    touch "$mast_saves/.hayt-synced-at"
}

# Copies a title's saves, storage and settings to Backups/<stamp>-<label>/<title> (not its temp/ crash dumps).
backup() {
    dst="$dest/Backups/$stamp-$3/$2"
    mkdir -p "$dst"
    for part in saves storage settings.ini; do
        [ -e "$1/$part" ] && [ ! -e "$dst/$part" ] && { copy "$1/$part" "$dst/$part" || return 1; }
    done
    say "kept the other copy of $2 in $dst"
}

# True when controls.ini binds anything itself: the first run writes every line commented out.
customized() { grep -q -v -E '^[[:space:]]*(;|$)' "$1" 2>/dev/null; }

# Brings the data folder <src> into $dest. <label> names it in Backups/.
merge() {
    src=$1 label=$2
    for item in "$src"/* "$src"/.[!.]*; do
        [ -e "$item" ] || continue
        name=$(basename "$item")
        case "$name" in .copying-*|.old-*|Backups|.DS_Store|.hayt-synced-at) continue ;; esac
        if [ ! -e "$dest/$name" ]; then
            copy "$item" "$dest/$name" || return 1
            continue
        fi
        if [ "$name" = controls.ini ]; then
            # Keep the folder's own keys; take the source's only when the folder's are the untouched template.
            if customized "$item" && ! customized "$dest/$name"; then
                mkdir -p "$dest/Backups/$stamp-$label"
                mv "$dest/$name" "$dest/Backups/$stamp-$label/controls.ini.replaced"
                copy "$item" "$dest/$name" || return 1
            elif customized "$item" && ! cmp -s "$item" "$dest/$name"; then
                mkdir -p "$dest/Backups/$stamp-$label"
                cp -p "$item" "$dest/Backups/$stamp-$label/controls.ini"
            fi
            continue
        fi
        [ -d "$item/saves" ] || continue  # A title's folder; anything else already there stays.
        s=$(newest "$item")
        [ "$s" -gt 0 ] || continue
        diff -rq "$item/saves" "$dest/$name/saves" >/dev/null 2>&1 && continue
        d=$(newest "$dest/$name")
        if [ "$s" -gt "$d" ]; then
            # The source has the newer saves: the folder's copy moves to Backups/ and the source's takes its place.
            mkdir -p "$dest/Backups/$stamp-before-$label"
            mv "$dest/$name" "$dest/Backups/$stamp-before-$label/$name"
            if ! copy "$item" "$dest/$name"; then
                mv "$dest/Backups/$stamp-before-$label/$name" "$dest/$name"
                return 1
            fi
            [ "$d" -gt 0 ] && say "$name: newer saves from $label; the older ones are in $dest/Backups/$stamp-before-$label/$name"
        else
            backup "$item" "$name" "$label" || return 1
        fi
    done
    return 0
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
            for data in "$pfx"/drive_c/users/*/AppData/Local/hayt/data; do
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
        for mast_data in "$HOME/Library/Application Support/Mast/Containers"/*/hayt/saves; do
            [ -d "$mast_data" ] || continue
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
        label=$(printf '%s' "$data" | sed -E 's#.*/(wineprefix[^/]*)/drive_c/users/([^/]*)/.*#\1-\2#; s#.*/Mast/Containers/([A-Za-z0-9]{8})[^/]*/hayt/saves$#mast-\1#; s#.*/WinMac/Saves$#winmac#; s#[^A-Za-z0-9._-]#_#g')
        if ! merge "$data" "$label"; then
            say "could not copy the saves of $data; left them there"
            return 1
        fi
        printf '%s\n' "$data" >> "$imported"
        say "brought in the saves of $data (left in place as they were)"
    done <<EOF
$list
EOF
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
            label=$(printf '%s' "$mast_canon" | sed -E 's#.*/Mast/Containers/([A-Za-z0-9]{8})[^/]*/hayt/saves$#mast-\1#; s#.*#mast#')
            case "$mast_canon" in
                */Mast/Containers/*/hayt/saves) ;;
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
        done
        touch "$marker"
        folder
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
