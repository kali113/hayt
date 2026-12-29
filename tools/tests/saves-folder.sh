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
base_epoch=$(python3 -c 'import time; print(int(time.time()))')
stamp_at() {
    python3 -c 'import sys, time; print(time.strftime("%Y%m%d%H%M.%S", time.localtime(int(sys.argv[1]) + int(sys.argv[2]))))' "$base_epoch" "$1"
}
# save <data dir> <slot> <text> <offset_seconds | now>
save() {
    mkdir -p "$1/7952987A/saves/0009/$2"
    printf '%s' "$3" > "$1/7952987A/saves/0009/$2/0"
    if [ "$4" != "now" ]; then
        touch -t "$(stamp_at "$4")" "$1/7952987A/saves/0009/$2/0"
    fi
}
template='; jump = SPACE
; sprint = SHIFT
'

# 1. Saves only under Rosetta, an ARM64 prefix that started with none (what players hit): the folder gets Rosetta's.
save "$rosetta" slot1 rosetta-progress -864000
printf 'upscaler = temporal\n' > "$rosetta/7952987A/settings.ini"
printf '%sreload = C\n' "$template" > "$rosetta/controls.ini"
mkdir -p "$arm/7952987A/saves/0009" "$arm/7952987A/temp"
printf 'upscaler = fsr4\n' > "$arm/7952987A/settings.ini"
printf '%s' "$template" > "$arm/controls.ini"
touch -t "$(stamp_at 3600)" "$arm/controls.ini"
folder=$(run prepare)
[ "$folder" = "$support/Saves" ] || fail "default folder is $folder"
[ "$(cat "$folder/7952987A/saves/0009/slot1/0")" = rosetta-progress ] || fail "Rosetta saves not brought in"
grep -q temporal "$folder/7952987A/settings.ini" || fail "settings did not follow the saves"
grep -q '^reload = C' "$folder/controls.ini" || fail "customized controls replaced by the template"
[ "$(cat "$rosetta/7952987A/saves/0009/slot1/0")" = rosetta-progress ] || fail "Rosetta prefix changed"
[ -d "$arm/7952987A" ] || fail "ARM64 prefix changed"
[ "$(run path)" = "$folder" ] || fail "path differs from prepare"

# 2. A prefix is brought in once: its old saves never replace what was played since.
save "$folder" slot1 played-later -777600
touch -t "$(stamp_at -691200)" "$rosetta/7952987A/saves/0009/slot1/0"
run prepare >/dev/null
[ "$(cat "$folder/7952987A/saves/0009/slot1/0")" = played-later ] || fail "a prefix was brought in twice"

# 3. A new prefix with newer saves wins; the folder's copy goes to Backups/.
fex=$(data wineprefix-arm64-play "$(id -un)")
save "$fex" slot1 fex-newest -604800
run prepare >/dev/null
[ "$(cat "$folder/7952987A/saves/0009/slot1/0")" = fex-newest ] || fail "newer saves not used"
find "$folder/Backups" -path '*before-wineprefix-arm64-play-*/7952987A/saves/0009/slot1/0' -exec grep -l played-later {} + | grep -q . \
    || fail "the replaced saves were not kept"

# 4. A new prefix with older saves: the folder keeps its own; the prefix's copy is kept in Backups/.
other="$root/other prefix"
mkdir -p "$other/drive_c/users/crossover/AppData/Local/hayt/data"
save "$other/drive_c/users/crossover/AppData/Local/hayt/data" slot1 old-elsewhere -2592000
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
save "$moved" slot2 on-the-drive -518400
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
save "$mast_data" slot3 mast-progress -432000
run prepare >/dev/null
[ "$(cat "$folder/7952987A/saves/0009/slot3/0")" = mast-progress ] || fail "Mast container saves not imported"
[ "$(cat "$mast_data/7952987A/saves/0009/slot3/0")" = mast-progress ] || fail "Mast container saves were modified"

# 9. WinMac saves (both default Saves/ and custom saves-folder pointer) are imported non-destructively.
winmac_support="$HOME/Library/Application Support/WinMac"
mkdir -p "$winmac_support"
winmac_default="$winmac_support/Saves"
save "$winmac_default" slot4 winmac-default -345600
winmac_custom="$work/Custom WinMac Saves"
save "$winmac_custom" slot5 winmac-custom -259200
printf '%s\n' "$winmac_custom" > "$winmac_support/saves-folder"
run prepare >/dev/null
[ "$(cat "$folder/7952987A/saves/0009/slot5/0")" = winmac-custom ] || fail "WinMac custom saves not imported"
[ "$(cat "$winmac_default/7952987A/saves/0009/slot4/0")" = winmac-default ] || fail "WinMac default saves modified"
[ "$(cat "$winmac_custom/7952987A/saves/0009/slot5/0")" = winmac-custom ] || fail "WinMac custom saves modified"
find "$folder/Backups" -path '*winmac*/7952987A/saves/0009/slot4/0' -exec grep -l winmac-default {} + | grep -q . \
    || fail "WinMac default saves backup missing winmac label"

# 10. sync-mast-in / sync-mast-out: merge existing newer Mast saves, sync back without backup spam, push restored saves, and rescue crash saves.
mast_sync="$HOME/Library/Application Support/Mast/Containers/1234567890abcdef/hayt/saves"
save "$mast_sync" slot6 mast-newer-first -172800
touch "$support/imported-prefixes"
printf '%s\n' "$mast_sync" >> "$support/imported-prefixes"
run sync-mast-in "$mast_sync" >/dev/null
[ "$(cat "$folder/7952987A/saves/0009/slot6/0")" = mast-newer-first ] || fail "sync-mast-in missed newer Mast saves without marker"
[ "$(cat "$mast_sync/7952987A/saves/0009/slot6/0")" = mast-newer-first ] || fail "sync-mast-in lost Mast saves"
[ -f "$mast_sync/.hayt-synced-at" ] || fail "sync-mast-in did not create marker"

# Gameplay updates saves, settings.ini and controls.ini -> sync-mast-out copies back without adding Backups/.
backups_before=$(find "$folder/Backups" -type f | wc -l)
sleep 1
save "$mast_sync" slot7 played-in-mast now
printf 'upscaler = mast-updated\n' > "$mast_sync/7952987A/settings.ini"
printf '%ssprint = V\n' "$template" > "$mast_sync/controls.ini"
run sync-mast-out "$mast_sync" >/dev/null
[ "$(cat "$folder/7952987A/saves/0009/slot7/0")" = played-in-mast ] || fail "sync-mast-out did not copy saves back"
grep -q mast-updated "$folder/7952987A/settings.ini" || fail "sync-mast-out did not copy settings.ini back"
grep -q '^sprint = V' "$folder/controls.ini" || fail "sync-mast-out did not copy controls.ini back"
[ "$(find "$folder/Backups" -type f | wc -l)" = "$backups_before" ] || fail "sync-mast-out added unexpected Backups/"

# Restoring an older save in the shared folder pushes cleanly into Mast because nothing in Mast is newer than the marker.
rm -rf "$folder/7952987A/saves/0009/slot7"
save "$folder" slot6 restored-older -800000
run sync-mast-in "$mast_sync" >/dev/null
[ ! -e "$mast_sync/7952987A/saves/0009/slot7" ] || fail "sync-mast-in did not push restored saves into Mast"
[ "$(cat "$mast_sync/7952987A/saves/0009/slot6/0")" = restored-older ] || fail "sync-mast-in did not replace Mast save with restored copy"

# Simulated crash: newer save written inside Mast (newer than marker) without sync-mast-out is rescued on next sync-mast-in.
sleep 1
save "$mast_sync" slot8 rescued-after-crash now
run sync-mast-in "$mast_sync" >/dev/null
[ "$(cat "$folder/7952987A/saves/0009/slot8/0")" = rescued-after-crash ] || fail "sync-mast-in did not rescue newer Mast save after crash"
[ ! -e "$folder/.hayt-synced-at" ] || fail "sync-mast-in leaked .hayt-synced-at into shared saves folder"

# 11. Explicit import: handles other Mast apps, read-only --preview, saves roots without sibling junk,
#     re-import of previously imported folders, single title folders, support folders with Saves/ (APFS safe),
#     CrossOver bottles, deeply nested generic project folders, same-second multi-source collision safety,
#     empty title dirs, older/identical saves, and rejects invalid folders.
other_mast="$HOME/Library/Application Support/Mast/Containers/feedface00001111/otherapp/saves"
save "$other_mast" slot8b other-mast-save 600
run prepare >/dev/null
[ "$(cat "$folder/7952987A/saves/0009/slot8b/0")" = other-mast-save ] || fail "other Mast app container saves not imported"

ext_root="$work/OtherLauncher Saves"
save "$ext_root" slot9 from-saves-root 1200
mkdir -p "$ext_root/logs"
printf 'should-not-copy\n' > "$ext_root/logs/junk.txt"

# --preview is strictly read-only and describes what would happen.
backups_pre=$(find "$folder/Backups" -type f | wc -l)
pmsg=$(run import --preview "$ext_root")
printf '%s\n' "$pmsg" | grep -q 'Found newer saves for 7952987A' || fail "unexpected preview summary: $pmsg"
[ ! -e "$folder/7952987A/saves/0009/slot9" ] || fail "import --preview wrote to destination"
[ "$(find "$folder/Backups" -type f | wc -l)" = "$backups_pre" ] || fail "import --preview wrote to Backups/"

msg=$(run import "$ext_root")
printf '%s\n' "$msg" | grep -q 'Imported saves' || fail "unexpected import summary: $msg"
printf '%s\n' "$msg" | grep -q 'Backups/' || fail "import summary did not mention Backups/: $msg"
[ "$(cat "$folder/7952987A/saves/0009/slot9/0")" = from-saves-root ] || fail "import did not copy newer saves root"
[ "$(cat "$ext_root/7952987A/saves/0009/slot9/0")" = from-saves-root ] || fail "import mutated source saves root"
[ ! -e "$folder/logs" ] || fail "import copied unrelated sibling logs/ folder"

# Re-importing a folder already listed in imported-prefixes brings in newer saves anyway.
save "$winmac_default" slot10 winmac-reimported 1800
msg=$(run import "$winmac_default")
printf '%s\n' "$msg" | grep -q 'Imported saves' || fail "re-import summary unexpected: $msg"
[ "$(cat "$folder/7952987A/saves/0009/slot10/0")" = winmac-reimported ] || fail "re-import did not pull newer WinMac saves"

# Single title folder directly containing lowercase saves/.
single_title="$work/single-wrap/7952987A"
save "$work/single-wrap" slot11 single-title-save 2400
msg=$(run import "$single_title")
printf '%s\n' "$msg" | grep -q 'Imported saves' || fail "single title import summary unexpected: $msg"
[ "$(cat "$folder/7952987A/saves/0009/slot11/0")" = single-title-save ] || fail "single title import failed"

# Support folder containing a Saves/ subdirectory (case-insensitive APFS trap check).
support_wrap="$work/SomeApp"
save "$support_wrap/Saves" slot12 support-wrap-save 3000
msg=$(run import "$support_wrap")
printf '%s\n' "$msg" | grep -q 'Imported saves' || fail "support wrapper import summary unexpected: $msg"
[ "$(cat "$folder/7952987A/saves/0009/slot12/0")" = support-wrap-save ] || fail "support wrapper import failed"

# CrossOver-style Bottles/.../drive_c/... layout.
bottle_wrap="$work/CrossOverLike"
save "$bottle_wrap/Bottles/MyBottle/drive_c/users/player/AppData/Local/otherlauncher/data" slot13 bottle-save 3600
msg=$(run import "$bottle_wrap")
printf '%s\n' "$msg" | grep -q 'Imported saves' || fail "bottle import summary unexpected: $msg"
[ "$(cat "$folder/7952987A/saves/0009/slot13/0")" = bottle-save ] || fail "bottle import failed"

# Deeply nested generic project folder with 8-hex title ID.
nested_wrap="$work/OtherProject"
save "$nested_wrap/Sub/Nested" slot14 nested-project-save 4200
msg=$(run import "$nested_wrap")
printf '%s\n' "$msg" | grep -q 'Imported saves' || fail "nested project import summary unexpected: $msg"
[ "$(cat "$folder/7952987A/saves/0009/slot14/0")" = nested-project-save ] || fail "nested project import failed"

# Multi-source same-second collision: two different prefixes imported in one call preserve BOTH backups.
multi_wrap="$work/MultiPrefixes"
save "$multi_wrap/prefixA/drive_c/users/player/AppData/Local/projA/data" slot15a multi-old -4320000
save "$multi_wrap/prefixB/drive_c/users/player/AppData/Local/projB/data" slot15b multi-newest 4800
msg=$(run import "$multi_wrap")
printf '%s\n' "$msg" | grep -q 'Imported saves' || fail "multi-source import summary unexpected: $msg"
[ "$(cat "$folder/7952987A/saves/0009/slot15b/0")" = multi-newest ] || fail "multi-source import did not keep newest save"
find "$folder/Backups" -path '*import-MultiPrefixes*/7952987A/saves/0009/slot15a/0' -exec grep -l multi-old {} + | grep -q . \
    || fail "multi-source import dropped older backup"
find "$folder/Backups" -path '*before-import-MultiPrefixes*/7952987A/saves/0009/slot14/0' -exec grep -l nested-project-save {} + | grep -q . \
    || fail "multi-source import dropped replaced backup"

# Empty title saves/ dir never overwrites existing saves or creates junk.
empty_title_wrap="$work/EmptyTitleWrap"
mkdir -p "$empty_title_wrap/7952987A/saves"
run import "$empty_title_wrap" >/dev/null 2>&1 && fail "import accepted empty saves/ directory"
[ "$(cat "$folder/7952987A/saves/0009/slot15b/0")" = multi-newest ] || fail "empty title dir touched existing saves"

# Older imported saves leave current saves active and keep the older copy in Backups/.
older_src="$work/Older Backup"
save "$older_src" slot_old very-old-save -5184000
msg=$(run import "$older_src")
printf '%s\n' "$msg" | grep -q 'current saves are newer' || fail "older import summary unexpected: $msg"
[ "$(cat "$folder/7952987A/saves/0009/slot15b/0")" = multi-newest ] || fail "older import replaced newer saves"
find "$folder/Backups" -path '*import-Older_Backup*/7952987A/saves/0009/slot_old/0' -exec grep -l very-old-save {} + | grep -q . \
    || fail "older import was not kept in Backups/"

# Identical saves add zero backup files.
backups_before=$(find "$folder/Backups" -type f | wc -l)
msg=$(run import "$multi_wrap/prefixB")
printf '%s\n' "$msg" | grep -q 'already match' || fail "identical import summary unexpected: $msg"
[ "$(find "$folder/Backups" -type f | wc -l)" = "$backups_before" ] || fail "identical import created unexpected backup"

# Empty/unrelated folder and self/subdirectory paths are refused.
mkdir -p "$work/empty-dir"
run import "$work/empty-dir" >/dev/null 2>&1 && fail "import accepted empty folder"
run import "$folder" >/dev/null 2>&1 && fail "import accepted current saves folder"
run import "$folder/7952987A" >/dev/null 2>&1 && fail "import accepted subdirectory of current saves folder"

# 12. Format/XUID warnings, mis-nested top-level saves/ warning, and Mast crashes.log sync-out (never mirrored back in).
xuid_mismatch="$work/WrongXuid/7952987A"
mkdir -p "$xuid_mismatch/saves/0009000000000002/default/Slot~1234/v1"
printf 'x' > "$xuid_mismatch/saves/0009000000000002/default/Slot~1234/v1/manifest"
xw=$(run import --preview "$xuid_mismatch")
printf '%s\n' "$xw" | grep -q '0009000000000002' || fail "preview did not warn on mismatched XUID: $xw"

foreign_wrap="$work/ForeignSaves/7952987A"
mkdir -p "$foreign_wrap/saves"
printf 'idx' > "$foreign_wrap/saves/containers.index"
printf 'dat' > "$foreign_wrap/saves/savegame.dat"
fw=$(run import --preview "$foreign_wrap")
printf '%s\n' "$fw" | grep -q 'XGameSave container format' || fail "preview did not warn on foreign saves layout: $fw"

mkdir -p "$folder/saves"
: > "$work/warn.err"
sh "$root/tools/macos/saves-folder.sh" prepare >/dev/null 2>"$work/warn.err"
grep -q "warning: found top-level 'saves/'" "$work/warn.err" || fail "prepare did not warn on mis-nested top-level saves/"
rmdir "$folder/saves"

# Mast crashes.log syncs out to shared saves folder without being mirrored back in on next sync-mast-in.
printf 'Hayt: unhandled exception 0xc0000005\n' > "$mast_sync/7952987A/crashes.log"
run sync-mast-out "$mast_sync" >/dev/null
[ -s "$folder/7952987A/crashes.log" ] || fail "sync-mast-out did not copy crashes.log to shared saves folder"
grep -q '0xc0000005' "$folder/7952987A/crashes.log" || fail "synced crashes.log content mismatch"
rm -f "$mast_sync/7952987A/crashes.log"
save "$folder" slot16 after-crash-save 5400
run sync-mast-in "$mast_sync" >/dev/null
[ ! -e "$mast_sync/7952987A/crashes.log" ] || fail "sync-mast-in mirrored stale crashes.log back into Mast"
[ -s "$folder/7952987A/crashes.log" ] || fail "sync-mast-in deleted synced crashes.log in shared saves folder"

# sync-mast-in removes stale crashes.log even when saves did NOT change since the previous sync.
printf 'stale crash\n' > "$mast_sync/7952987A/crashes.log"
run sync-mast-in "$mast_sync" >/dev/null
[ ! -e "$mast_sync/7952987A/crashes.log" ] || fail "sync-mast-in left stale crashes.log when saves were unchanged"
grep -q '0xc0000005' "$folder/7952987A/crashes.log" || fail "sync-mast-in altered shared crashes.log"

# First-run sync-mast-out for a brand-new title ID with both saves/ and crashes.log copies BOTH.
mkdir -p "$mast_sync/1234ABCD/saves/0009/slot1"
printf 'brandnew' > "$mast_sync/1234ABCD/saves/0009/slot1/0"
printf 'first-run crash\n' > "$mast_sync/1234ABCD/crashes.log"
run sync-mast-out "$mast_sync" >/dev/null
[ -f "$folder/1234ABCD/saves/0009/slot1/0" ] || fail "first-run sync-mast-out dropped saves/ when crashes.log was present"
grep -q 'first-run crash' "$folder/1234ABCD/crashes.log" || fail "first-run sync-mast-out dropped crashes.log"

echo "saves folder: ok"
