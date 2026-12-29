#!/bin/sh
# tools/macos/saves-folder.sh: Rosetta 2 and native ARM64 prefixes share one saves folder, and no save is lost on the
# way: the newest copy is used, every other copy that differs is kept in Backups/, a prefix's own copy stays.
set -eu
repo=$(cd "$(dirname "$0")/../.." && pwd)
work=$(cd "$(mktemp -d "${TMPDIR:-/tmp}/saves folder.XXXXXX")" && pwd -P)  # A space, as in Application Support.
trap 'rm -rf "$work"' EXIT
fail() { echo "FAIL: $*" >&2; exit 1; }

root="$work/check out"
mkdir -p "$root/tools/macos"
cp "$repo/tools/macos/saves-folder.sh" "$root/tools/macos/"
export HOME="$work/home"
support="$HOME/Library/Application Support/Hayt"
run() { sh "$root/tools/macos/saves-folder.sh" "$@" 2>>"$work/log"; }

data() { echo "$root/target/$1/drive_c/users/$2/AppData/Local/hayt/data"; }
rosetta=$(data wineprefix-play crossover)
arm=$(data wineprefix-arm64-play-crossarch "$(id -un)")
# save <data dir> <slot> <text> <touch time>
save() {
    mkdir -p "$1/7952987A/saves/0009/$2"
    printf '%s' "$3" > "$1/7952987A/saves/0009/$2/0"
    touch -t "$4" "$1/7952987A/saves/0009/$2/0"
}
template='; jump = SPACE
; sprint = SHIFT
'

# 1. Saves only under Rosetta, an ARM64 prefix that started with none (what players hit): the folder gets Rosetta's.
save "$rosetta" slot1 rosetta-progress 202612191656
printf 'upscaler = temporal\n' > "$rosetta/7952987A/settings.ini"
printf '%sreload = C\n' "$template" > "$rosetta/controls.ini"
mkdir -p "$arm/7952987A/saves/0009" "$arm/7952987A/temp"
printf 'upscaler = fsr4\n' > "$arm/7952987A/settings.ini"
printf '%s' "$template" > "$arm/controls.ini"
touch -t 202612192042 "$arm/controls.ini"
folder=$(run prepare)
[ "$folder" = "$support/Saves" ] || fail "default folder is $folder"
[ "$(cat "$folder/7952987A/saves/0009/slot1/0")" = rosetta-progress ] || fail "Rosetta saves not brought in"
grep -q temporal "$folder/7952987A/settings.ini" || fail "settings did not follow the saves"
grep -q '^reload = C' "$folder/controls.ini" || fail "customized controls replaced by the template"
[ "$(cat "$rosetta/7952987A/saves/0009/slot1/0")" = rosetta-progress ] || fail "Rosetta prefix changed"
[ -d "$arm/7952987A" ] || fail "ARM64 prefix changed"
[ "$(run path)" = "$folder" ] || fail "path differs from prepare"

# 2. A prefix is brought in once: its old saves never replace what was played since.
save "$folder" slot1 played-later 202612200900
touch -t 202612210000 "$rosetta/7952987A/saves/0009/slot1/0"
run prepare >/dev/null
[ "$(cat "$folder/7952987A/saves/0009/slot1/0")" = played-later ] || fail "a prefix was brought in twice"

# 3. A new prefix with newer saves wins; the folder's copy goes to Backups/.
fex=$(data wineprefix-arm64-play "$(id -un)")
save "$fex" slot1 fex-newest 202612221200
run prepare >/dev/null
[ "$(cat "$folder/7952987A/saves/0009/slot1/0")" = fex-newest ] || fail "newer saves not used"
find "$folder/Backups" -path '*before-wineprefix-arm64-play-*/7952987A/saves/0009/slot1/0' -exec grep -l played-later {} + | grep -q . \
    || fail "the replaced saves were not kept"

# 4. A new prefix with older saves: the folder keeps its own; the prefix's copy is kept in Backups/.
other="$root/other prefix"
mkdir -p "$other/drive_c/users/crossover/AppData/Local/hayt/data"
save "$other/drive_c/users/crossover/AppData/Local/hayt/data" slot1 old-elsewhere 202612010000
WINEPREFIX="$other" run prepare >/dev/null
[ "$(cat "$folder/7952987A/saves/0009/slot1/0")" = fex-newest ] || fail "older saves replaced newer ones"
find "$folder/Backups" -name 0 -exec grep -l old-elsewhere {} + | grep -q . || fail "older saves were not kept"

# 5. Identical saves (a cloned prefix) add no backup.
before=$(find "$folder/Backups" -type f | wc -l)
clone="$root/clone"
mkdir -p "$clone/drive_c/users/crossover/AppData/Local/hayt"
cp -Rp "$folder" "$clone/drive_c/users/crossover/AppData/Local/hayt/data"
rm -rf "$clone/drive_c/users/crossover/AppData/Local/hayt/data/Backups"
WINEPREFIX="$clone" run prepare >/dev/null
[ "$(find "$folder/Backups" -type f | wc -l)" = "$before" ] || fail "identical saves were backed up"

# 6. set copies into another folder, keeps the old one and is remembered; reset goes back without losing anything.
moved="$work/External Drive/Hayt Saves"
[ "$(run set "$moved")" = "$moved" ] || fail "set did not print the new folder"
[ "$(run path)" = "$moved" ] || fail "the new folder was not remembered"
[ "$(cat "$moved/7952987A/saves/0009/slot1/0")" = fex-newest ] || fail "saves not copied to the new folder"
[ -f "$folder/7952987A/saves/0009/slot1/0" ] || fail "the old folder was emptied"
save "$moved" slot2 on-the-drive 202612230000
[ "$(run reset)" = "$folder" ] || fail "reset did not go back"
[ ! -e "$support/saves-folder" ] || fail "reset left the pointer"
[ "$(cat "$folder/7952987A/saves/0009/slot2/0")" = on-the-drive ] || fail "reset lost saves made in the other folder"
run set "$folder/inside" >/dev/null 2>&1 && fail "accepted a folder inside the saves folder"

# 7. A folder that cannot be written is refused; nothing is recorded.
mkdir -p "$work/locked"; chmod 500 "$work/locked"
run set "$work/locked/x" >/dev/null 2>&1 && fail "set into an unwritable folder succeeded"
[ "$(run path)" = "$folder" ] || fail "a failed set changed the folder"
chmod 700 "$work/locked"
# 8. Mast container saves are discovered and imported without mutating the container.
mast_data="$HOME/Library/Application Support/Mast/Containers/abcd1234ef567890/hayt/saves"
save "$mast_data" slot3 mast-progress 202612241200
run prepare >/dev/null
[ "$(cat "$folder/7952987A/saves/0009/slot3/0")" = mast-progress ] || fail "Mast container saves not imported"
[ "$(cat "$mast_data/7952987A/saves/0009/slot3/0")" = mast-progress ] || fail "Mast container saves were modified"

# 9. WinMac saves (both default Saves/ and custom saves-folder pointer) are imported non-destructively.
winmac_support="$HOME/Library/Application Support/WinMac"
mkdir -p "$winmac_support"
winmac_default="$winmac_support/Saves"
save "$winmac_default" slot4 winmac-default 202612251200
winmac_custom="$work/Custom WinMac Saves"
save "$winmac_custom" slot5 winmac-custom 202612261200
printf '%s\n' "$winmac_custom" > "$winmac_support/saves-folder"
run prepare >/dev/null
[ "$(cat "$folder/7952987A/saves/0009/slot5/0")" = winmac-custom ] || fail "WinMac custom saves not imported"
[ "$(cat "$winmac_default/7952987A/saves/0009/slot4/0")" = winmac-default ] || fail "WinMac default saves modified"
[ "$(cat "$winmac_custom/7952987A/saves/0009/slot5/0")" = winmac-custom ] || fail "WinMac custom saves modified"
find "$folder/Backups" -path '*winmac*/7952987A/saves/0009/slot4/0' -exec grep -l winmac-default {} + | grep -q . \
    || fail "WinMac default saves backup missing winmac label"

# 10. sync-mast-in / sync-mast-out: merge existing newer Mast saves, sync back without backup spam, push restored saves, and rescue crash saves.
mast_sync="$HOME/Library/Application Support/Mast/Containers/1234567890abcdef/hayt/saves"
save "$mast_sync" slot6 mast-newer-first 202612271200
touch "$support/imported-prefixes"
printf '%s\n' "$mast_sync" >> "$support/imported-prefixes"
run sync-mast-in "$mast_sync" >/dev/null
[ "$(cat "$folder/7952987A/saves/0009/slot6/0")" = mast-newer-first ] || fail "sync-mast-in missed newer Mast saves without marker"
[ "$(cat "$mast_sync/7952987A/saves/0009/slot6/0")" = mast-newer-first ] || fail "sync-mast-in lost Mast saves"
[ -f "$mast_sync/.hayt-synced-at" ] || fail "sync-mast-in did not create marker"

# Gameplay updates saves, settings.ini and controls.ini -> sync-mast-out copies back without adding Backups/.
backups_before=$(find "$folder/Backups" -type f | wc -l)
sleep 1
save "$mast_sync" slot7 played-in-mast 202612280800
printf 'upscaler = mast-updated\n' > "$mast_sync/7952987A/settings.ini"
printf '%ssprint = V\n' "$template" > "$mast_sync/controls.ini"
run sync-mast-out "$mast_sync" >/dev/null
[ "$(cat "$folder/7952987A/saves/0009/slot7/0")" = played-in-mast ] || fail "sync-mast-out did not copy saves back"
grep -q mast-updated "$folder/7952987A/settings.ini" || fail "sync-mast-out did not copy settings.ini back"
grep -q '^sprint = V' "$folder/controls.ini" || fail "sync-mast-out did not copy controls.ini back"
[ "$(find "$folder/Backups" -type f | wc -l)" = "$backups_before" ] || fail "sync-mast-out added unexpected Backups/"

# Restoring an older save in the shared folder pushes cleanly into Mast because nothing in Mast is newer than the marker.
rm -rf "$folder/7952987A/saves/0009/slot7"
save "$folder" slot6 restored-older 202612200100
run sync-mast-in "$mast_sync" >/dev/null
[ ! -e "$mast_sync/7952987A/saves/0009/slot7" ] || fail "sync-mast-in did not push restored saves into Mast"
[ "$(cat "$mast_sync/7952987A/saves/0009/slot6/0")" = restored-older ] || fail "sync-mast-in did not replace Mast save with restored copy"

# Simulated crash: newer save written inside Mast (newer than marker) without sync-mast-out is rescued on next sync-mast-in.
sleep 1
save "$mast_sync" slot8 rescued-after-crash "$(date +%Y%m%d%H%M.%S)"  # Now: a fixed date would grow older than the marker.
run sync-mast-in "$mast_sync" >/dev/null
[ "$(cat "$folder/7952987A/saves/0009/slot8/0")" = rescued-after-crash ] || fail "sync-mast-in did not rescue newer Mast save after crash"
[ ! -e "$folder/.hayt-synced-at" ] || fail "sync-mast-in leaked .hayt-synced-at into shared saves folder"

echo "saves folder: ok"
