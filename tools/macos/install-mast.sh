#!/bin/zsh
# Automatic, idempotent Mast Framework setup for Hayt on Apple Silicon Macs.
#
#   tools/macos/install-mast.sh
#
# Installs upstream's signed & notarized Mast.app (verified via TeamID TQK8H7V7RP
# and SHA-256 on direct DMG fallback), builds Hayt's Metal and native ARM64 Mast
# bridges without needing llvm-mingw or Wine loader signing, builds the x86_64
# runtime (hayt-rt.exe), and compiles the native `hayt` host CLI.
set -eu

ROOT="${0:A:h}/../.."
ROOT="${ROOT:A}"
cd "$ROOT"

say() { print -nP "%F{cyan}==>%f "; print -r -- "$*"; }
warn() { print -nP "%F{yellow}note:%f " >&2; print -r -- "$*" >&2; }
die() { print -nP "%F{red}error:%f " >&2; print -r -- "$*" >&2; exit 1; }

MAST_VERSION="1.0.40"
MAST_TEAM_ID="TQK8H7V7RP"
MAST_DMG_ARM64_URL="https://github.com/metalsharp/mast/releases/download/v${MAST_VERSION}/Mast-${MAST_VERSION}-arm64.dmg"
MAST_DMG_ARM64_SHA="6f38665042bd09b063748e455d3963772c8428b764c1df535f3b010c5976e511"
MAST_DMG_X64_URL="https://github.com/metalsharp/mast/releases/download/v${MAST_VERSION}/Mast-${MAST_VERSION}-x86_64.dmg"
MAST_DMG_X64_SHA="5744f629e6dc4fd896a7dea65276f026935cb0554ef69992b62f501658d1f5a9"

# 1. Machine and tool checks.
[[ $(uname -m) == arm64 ]] || die "this needs an Apple Silicon Mac (M1 or newer)"
macos_major="${$(sw_vers -productVersion)%%.*}"
UPGRADE_MAST_ONLY=0
if [[ ${1:-} == "--upgrade-mast-only" ]]; then
  UPGRADE_MAST_ONLY=1
fi
if (( ! UPGRADE_MAST_ONLY )); then
  xcode-select -p > /dev/null 2>&1 || die "Xcode Command Line Tools are missing. Install them with: xcode-select --install"
  command -v brew > /dev/null || die "Homebrew is missing. Install it from https://brew.sh and run ./setup.sh again"

  rt_exe="$ROOT/target/x86_64-pc-windows-gnullvm/release/hayt-rt.exe"
  if [[ ! -f $rt_exe ]]; then
    free_gb=$(( $(df -Pk "$ROOT" | awk 'NR == 2 { print $4 }') / 1024 / 1024 ))
    (( free_gb >= 4 )) || die "first-time Mast setup needs about 4 GB free and this disk has ${free_gb} GB. Free some space and re-run ./setup.sh"
  fi

  # 2. Minimal Homebrew formulas for cross-compiling x86_64-pc-windows-gnullvm hayt-rt.exe.
  BREW="$(brew --prefix)"
  wanted=(rustup llvm lld mingw-w64)
  missing=()
  for f in $wanted; do brew list --formula "$f" > /dev/null 2>&1 || missing+=("$f"); done
  if (( ${#missing} )); then
    say "installing ${missing[*]} with Homebrew"
    NONINTERACTIVE=1 HOMEBREW_NO_AUTO_UPDATE=1 brew install "${missing[@]}" || true
    failed=()
    for f in $missing; do brew list --formula "$f" > /dev/null 2>&1 || failed+=("$f"); done
    (( ${#failed} == 0 )) || die "Homebrew could not install ${failed[*]}. Fix the error above and re-run ./setup.sh"
  fi
  export PATH="$BREW/opt/rustup/bin:$BREW/bin:$PATH"

  # 3. Rust toolchain and x86_64-pc-windows-gnullvm target.
  say "setting up Rust (x86_64-pc-windows-gnullvm)"
  rustup show active-toolchain > /dev/null 2>&1 || rustup toolchain install "$(sed -n 's/^channel = "\(.*\)"/\1/p' rust-toolchain.toml)" --profile minimal
  rustup target add x86_64-pc-windows-gnullvm > /dev/null
fi

# 4. Locate or install official signed Mast.app.
find_mast_app() {
  if [[ -n ${HAYT_MAST_DIR:-} && -d ${HAYT_MAST_DIR} && ( -x "${HAYT_MAST_DIR}/Contents/Frameworks/mast.framework/Versions/Current/Helpers/mast" || -x "${HAYT_MAST_DIR}/Contents/Frameworks/mast.framework/Helpers/mast" ) ]]; then
    print -r -- "$HAYT_MAST_DIR"
    return 0
  fi
  local best="" best_ver="" cand ver
  for cand in \
    "/Applications/Mast.app" \
    "$HOME/Applications/Mast.app"; do
    [[ -d $cand && ( -x "$cand/Contents/Frameworks/mast.framework/Versions/Current/Helpers/mast" || -x "$cand/Contents/Frameworks/mast.framework/Helpers/mast" ) ]] || continue
    ver="$(mast_app_version "$cand")"
    if [[ -z $best ]]; then
      best="$cand"
      best_ver="$ver"
    elif [[ -n $ver ]] && ( [[ -z $best_ver ]] || mast_version_lt "$best_ver" "$ver" ); then
      best="$cand"
      best_ver="$ver"
    fi
  done
  [[ -n $best ]] || return 1
  print -r -- "$best"
}

find_mast_fw() {
  local cand
  for cand in \
    "${HAYT_MAST_DIR:-}" \
    "${HAYT_MAST_DIR:+$HAYT_MAST_DIR/Contents/Frameworks/mast.framework}" \
    "${HAYT_MAST_DIR:+$HAYT_MAST_DIR/mast.framework}" \
    "$ROOT/target/mast/mast.framework"; do
    [[ -n $cand && ( -x "$cand/Versions/Current/Helpers/mast" || -x "$cand/Helpers/mast" ) ]] && {
      print -r -- "$cand"
      return 0
    }
  done
  local best_app
  if best_app="$(find_mast_app)"; then
    print -r -- "$best_app/Contents/Frameworks/mast.framework"
    return 0
  fi
  cand="/Library/Frameworks/mast.framework"
  [[ -x "$cand/Versions/Current/Helpers/mast" || -x "$cand/Helpers/mast" ]] && {
    print -r -- "$cand"
    return 0
  }
  return 1
}

verify_mast_app() {
  local app="$1"
  codesign --verify --strict "$app" > /dev/null 2>&1 \
    || die "Mast.app signature check failed at $app"
  local team
  team="$(codesign -dvv "$app" 2>&1 | awk -F= '/^TeamIdentifier=/{print $2; exit}')"
  if [[ $team != "$MAST_TEAM_ID" ]]; then
    die "unexpected TeamIdentifier '$team' for $app (expected $MAST_TEAM_ID)"
  fi
}

mast_app_version() {
  local app="$1"
  [[ -f "$app/Contents/Info.plist" ]] || return 0
  /usr/libexec/PlistBuddy -c "Print :CFBundleShortVersionString" "$app/Contents/Info.plist" 2>/dev/null || true
}

mast_version_lt() {
  local installed="$1" wanted="$2"
  [[ -n $installed && -n $wanted ]] || return 1
  autoload -Uz is-at-least
  ! is-at-least "$wanted" "$installed"
}

mast_has_disable_lib_val() {
  local fw="$1" rel helper ent
  for rel in \
    Versions/Current/Helpers/mast-host-own-game.app \
    Versions/Current/Helpers/mast-host-own.app \
    Versions/Current/Helpers/mast-host-arm-game.app \
    Versions/Current/Helpers/mast-host-arm.app \
    Versions/Current/Helpers/mast-host-game.app \
    Versions/Current/Helpers/mast-host.app \
    Helpers/mast-host-own-game.app \
    Helpers/mast-host-own.app \
    Helpers/mast-host-arm-game.app \
    Helpers/mast-host-arm.app \
    Helpers/mast-host-game.app \
    Helpers/mast-host.app; do
    helper="$fw/$rel"
    [[ -d $helper ]] || continue
    ent="$(codesign -d --entitlements - "$helper" 2>/dev/null || true)"
    if python3 - "$ent" <<'PY'
import sys
key = "com.apple.security.cs.disable-library-validation"
t = sys.argv[1]
i = t.find(key)
if i < 0:
    sys.exit(1)
for idx, line in enumerate(t[i + len(key):].splitlines()[:4]):
    if idx > 0 and ("<key>" in line or "[Key]" in line):
        sys.exit(1)
    if "<false/>" in line or "[Bool] false" in line:
        sys.exit(1)
    if "<true/>" in line or "[Bool] true" in line:
        sys.exit(0)
sys.exit(1)
PY
    then
      return 0
    fi
  done
  return 1
}

find_dev_signing_match() {
  local udid
  udid="$(system_profiler SPHardwareDataType 2>/dev/null | awk '/Provisioning UDID/{print $3; exit}')"
  python3 - "$udid" "${WINE_SIGNING_IDENTITY:-}" "${WINE_PROVISIONING_PROFILE:-}" <<'PY'
import datetime, glob, hashlib, os, plistlib, re, subprocess, sys
udid, explicit_id, explicit_prof = (a.strip() for a in sys.argv[1:4])
try:
    id_out = subprocess.check_output(
        ["security", "find-identity", "-v", "-p", "codesigning"],
        stderr=subprocess.DEVNULL, text=True,
    )
except Exception:
    sys.exit(1)
ids = []
for line in id_out.splitlines():
    m = re.match(r'^\s*\d+\)\s+([0-9A-Fa-f]{40})\s+"([^"]+)"', line)
    if not m:
        continue
    sha1, name = m.group(1).upper(), m.group(2)
    if not (name.startswith("Apple Development:") or name.startswith("Developer ID Application:")):
        continue
    if explicit_id and explicit_id not in (name, sha1) and explicit_id.upper() != sha1:
        continue
    ids.append((sha1, name))
if not ids:
    sys.exit(1)
cands = [explicit_prof] if explicit_prof else []
if not cands:
    for pat in (
        os.path.expanduser("~/.config/hayt-macos/*.provisionprofile"),
        os.path.expanduser("~/Downloads/*.provisionprofile"),
        os.path.expanduser("~/Library/MobileDevice/Provisioning Profiles/*.provisionprofile"),
        os.path.expanduser("~/Library/Developer/Xcode/UserData/Provisioning Profiles/*.provisionprofile"),
    ):
        cands.extend(sorted(glob.glob(pat), key=os.path.getmtime, reverse=True))
now = datetime.datetime.now(datetime.timezone.utc)
for path in cands:
    if not os.path.isfile(path):
        continue
    try:
        pl = plistlib.loads(subprocess.check_output(["security", "cms", "-D", "-i", path], stderr=subprocess.DEVNULL))
    except Exception:
        continue
    ent = pl.get("Entitlements", {})
    if not ent.get("com.apple.developer.cross-architecture-support"):
        continue
    exp = pl.get("ExpirationDate")
    if exp is not None:
        if exp.tzinfo is None:
            exp = exp.replace(tzinfo=datetime.timezone.utc)
        if exp < now:
            continue
    app_id = ent.get("com.apple.application-identifier", "")
    bundle = app_id.split(".", 1)[1] if "." in app_id else app_id
    if not bundle or "*" in bundle:
        continue
    team = app_id.split(".", 1)[0] if "." in app_id else ""
    devs = pl.get("ProvisionedDevices", [])
    if udid and devs and udid not in devs:
        continue
    sha1s = {hashlib.sha1(c).hexdigest().upper() for c in pl.get("DeveloperCertificates", [])}
    hit = next((name for s, name in ids if s in sha1s), None)
    if hit:
        print(f"{path}\t{team}\t{bundle}\t{hit}")
        sys.exit(0)
sys.exit(1)
PY
}

resign_local_mast_framework() {
  local src_fw="$1" prof="$2" team="$3" bundle="$4" sign_id="$5"
  local dst_root="$ROOT/target/mast"
  local dst_fw="$dst_root/mast.framework"
  local ent_plist
  ent_plist="$(mktemp "${TMPDIR:-/tmp}/hayt-mast-ent.XXXXXX")"
  {
    cat > "$ent_plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>com.apple.application-identifier</key>
  <string>${team}.${bundle}</string>
  <key>com.apple.developer.team-identifier</key>
  <string>${team}</string>
  <key>com.apple.developer.cross-architecture-support</key>
  <true/>
  <key>com.apple.security.cs.allow-jit</key>
  <true/>
  <key>com.apple.security.cs.allow-unsigned-executable-memory</key>
  <true/>
  <key>com.apple.security.cs.disable-library-validation</key>
  <true/>
  <key>com.apple.security.device.audio-input</key>
  <true/>
</dict>
</plist>
EOF

    say "staging locally signed Mast framework in target/mast/mast.framework"
    mkdir -p "$dst_root"
    rm -rf "$dst_fw.new"
    ditto "$src_fw" "$dst_fw.new" || die "failed to copy mast.framework to $dst_fw.new"
    xattr -dr com.apple.quarantine "$dst_fw.new" 2>/dev/null || true

    local dylib app
    for dylib in "$dst_fw.new"/Versions/Current/Libraries/*.dylib \
                 "$dst_fw.new"/Versions/Current/Libraries/Bundled/*.dylib \
                 "$dst_fw.new"/Versions/Current/Bridges/*/*.dylib(N); do
      [[ -f $dylib ]] || continue
      codesign --force --options runtime --timestamp=none --sign "$sign_id" "$dylib" \
        || die "failed to re-sign $dylib"
    done
    for app in "$dst_fw.new"/Versions/Current/Helpers/*.app(N); do
      [[ -d $app ]] || continue
      cp -f "$prof" "$app/Contents/embedded.provisionprofile"
      plutil -replace CFBundleIdentifier -string "$bundle" "$app/Contents/Info.plist"
      codesign --force --options runtime --timestamp=none --entitlements "$ent_plist" --sign "$sign_id" "$app" \
        || die "failed to re-sign $app"
    done
    local helper_bin helper_id
    for helper_bin in "$dst_fw.new"/Versions/Current/Helpers/mast "$dst_fw.new"/Versions/Current/Helpers/mast-stub; do
      [[ -f $helper_bin ]] || continue
      helper_id="$(codesign -dvv "$helper_bin" 2>&1 | awk -F= '/^Identifier=/{print $2; exit}')"
      if [[ -n $helper_id ]]; then
        codesign --force --options runtime --timestamp=none --identifier "$helper_id" --sign "$sign_id" "$helper_bin" \
          || die "failed to re-sign $helper_bin"
      else
        codesign --force --options runtime --timestamp=none --sign "$sign_id" "$helper_bin" \
          || die "failed to re-sign $helper_bin"
      fi
    done
    if [[ -f "$dst_fw.new/Versions/Current/mast" ]]; then
      codesign --force --options runtime --timestamp=none --sign "$sign_id" "$dst_fw.new/Versions/Current/mast" \
        || die "failed to re-sign mast framework binary"
    fi

    rm -rf "$dst_fw"
    mv "$dst_fw.new" "$dst_fw"
  } always {
    rm -f "$ent_plist"
  }
}

install_mast_direct_dmg() {
  local url sha dmg_name dest_dir
  if (( macos_major >= 27 )); then
    url="$MAST_DMG_ARM64_URL"
    sha="$MAST_DMG_ARM64_SHA"
    dmg_name="Mast-${MAST_VERSION}-arm64.dmg"
  else
    url="$MAST_DMG_X64_URL"
    sha="$MAST_DMG_X64_SHA"
    dmg_name="Mast-${MAST_VERSION}-x86_64.dmg"
  fi
  local work dmg mount_pt
  work="$(mktemp -d "${TMPDIR:-/tmp}/hayt-mast-install.XXXXXX")"
  dmg="$work/$dmg_name"
  mount_pt="$work/mnt"
  mkdir -p "$mount_pt"
  cleanup_dmg() {
    hdiutil detach -quiet "$mount_pt" 2> /dev/null || true
    rm -rf "$work"
  }
  trap cleanup_dmg EXIT

  say "downloading signed Mast ${MAST_VERSION} (${dmg_name})"
  curl -fL --retry 3 -o "$dmg.part" "$url" \
    || die "failed to download $url"
  local got_sha
  got_sha="$(shasum -a 256 "$dmg.part" | awk '{print $1}')"
  [[ $got_sha == "$sha" ]] \
    || die "Mast DMG checksum mismatch (expected $sha, got $got_sha)"
  mv -f "$dmg.part" "$dmg"

  hdiutil attach -quiet -nobrowse -readonly -mountpoint "$mount_pt" "$dmg" \
    || die "could not mount $dmg_name"
  [[ -d "$mount_pt/Mast.app" ]] || die "Mast.app missing inside $dmg_name"
  verify_mast_app "$mount_pt/Mast.app"

  if [[ -w /Applications && ( ! -e /Applications/Mast.app || -w /Applications/Mast.app ) ]]; then
    dest_dir="/Applications"
  else
    dest_dir="$HOME/Applications"
    mkdir -p "$dest_dir"
  fi
  say "installing Mast.app to $dest_dir/Mast.app"
  rm -rf "$dest_dir/Mast.app.new"
  ditto "$mount_pt/Mast.app" "$dest_dir/Mast.app.new" \
    || die "failed to copy Mast.app into $dest_dir"
  verify_mast_app "$dest_dir/Mast.app.new"
  rm -rf "$dest_dir/Mast.app"
  mv "$dest_dir/Mast.app.new" "$dest_dir/Mast.app"
  xattr -dr com.apple.quarantine "$dest_dir/Mast.app" 2> /dev/null || true

  cleanup_dmg
  trap - EXIT
}

install_or_upgrade_mast() {
  local action="${1:-install}"
  local installed=0
  if [[ ${HAYT_MAST_DIRECT_DMG:-0} != 1 ]] && command -v brew > /dev/null 2>&1; then
    if [[ $action == upgrade ]]; then
      say "upgrading Mast Framework via Homebrew cask (metalsharp/tap/mast)"
      local tap_repo
      tap_repo="$(brew --repository metalsharp/tap 2>/dev/null || true)"
      if [[ -n $tap_repo && -d "$tap_repo/.git" ]]; then
        git -C "$tap_repo" pull --ff-only --quiet 2>/dev/null || true
      fi
      if NONINTERACTIVE=1 HOMEBREW_NO_AUTO_UPDATE=1 brew upgrade --cask metalsharp/tap/mast \
        || NONINTERACTIVE=1 HOMEBREW_NO_AUTO_UPDATE=1 brew install --cask --force metalsharp/tap/mast; then
        installed=1
        local upgraded_app upgraded_ver
        upgraded_app="$(find_mast_app || true)"
        upgraded_ver="${upgraded_app:+$(mast_app_version "$upgraded_app")}"
        if [[ -n $upgraded_ver ]] && mast_version_lt "$upgraded_ver" "$MAST_VERSION"; then
          warn "Homebrew cask left Mast ${upgraded_ver}; falling back to direct signed release DMG"
          installed=0
        fi
      else
        warn "Homebrew cask upgrade failed; falling back to direct signed release DMG"
      fi
    else
      say "installing Mast Framework via Homebrew cask (metalsharp/tap/mast)"
      if NONINTERACTIVE=1 HOMEBREW_NO_AUTO_UPDATE=1 brew install --cask metalsharp/tap/mast; then
        installed=1
      else
        warn "Homebrew cask install failed; falling back to direct signed release DMG"
      fi
    fi
  fi
  if (( ! installed )); then
    install_mast_direct_dmg
  fi
}

if (( UPGRADE_MAST_ONLY )); then
  mast_app="$(find_mast_app || true)"
  installed_ver="${mast_app:+$(mast_app_version "$mast_app")}"
  mast_fw="${mast_app:+$mast_app/Contents/Frameworks/mast.framework}"
  if [[ -n $mast_app && -n $installed_ver ]] \
    && ! mast_version_lt "$installed_ver" "$MAST_VERSION" \
    && mast_has_disable_lib_val "$mast_fw"; then
    verify_mast_app "$mast_app"
    say "Mast Framework is already up to date (v${installed_ver})."
    exit 0
  fi
  if [[ -n $installed_ver ]]; then
    say "upgrading Mast Framework ($installed_ver -> ${MAST_VERSION}+)"
  else
    say "installing Mast Framework (${MAST_VERSION}+)"
  fi
  install_or_upgrade_mast upgrade
  mast_app="$(find_mast_app)" || die "Mast.app was not found after upgrade"
  verify_mast_app "$mast_app"
  new_ver="$(mast_app_version "$mast_app")"
  if [[ -n $new_ver ]] && mast_version_lt "$new_ver" "$MAST_VERSION"; then
    die "Mast.app at $mast_app is still v${new_ver} after upgrade (expected ${MAST_VERSION}+)"
  fi
  new_fw="$mast_app/Contents/Frameworks/mast.framework"
  mast_has_disable_lib_val "$new_fw" \
    || die "Upgraded Mast.app at $mast_app lacks disable-library-validation on mast-host"
  say "Mast Framework upgraded to v${new_ver:-$MAST_VERSION} ($mast_app)."
  exit 0
fi

mast_fw=""
if mast_fw="$(find_mast_fw)"; then
  say "Mast Framework already installed at $mast_fw"
  if mast_app="$(find_mast_app)"; then
    installed_ver="$(mast_app_version "$mast_app")"
    if [[ -z ${HAYT_MAST_DIR:-} && ( "$mast_fw" == "/Applications/Mast.app/"* || "$mast_fw" == "$HOME/Applications/Mast.app/"* ) ]] \
      && mast_version_lt "$installed_ver" "$MAST_VERSION"; then
      say "upgrading Mast Framework ($installed_ver -> ${MAST_VERSION}+)"
      install_or_upgrade_mast upgrade
      mast_fw="$(find_mast_fw)" || die "Mast Framework was not found after upgrade"
      mast_app="$(find_mast_app)" || true
    fi
    if [[ -n ${mast_app:-} ]]; then
      verify_mast_app "$mast_app"
      say "verified Mast.app signature (TeamID $MAST_TEAM_ID)"
    fi
  fi
else
  install_or_upgrade_mast install
  mast_fw="$(find_mast_fw)" || die "Mast Framework was not found after installation"
  if mast_app="$(find_mast_app)"; then
    verify_mast_app "$mast_app"
    say "verified Mast.app signature (TeamID $MAST_TEAM_ID)"
  fi
fi

# 4b. Check whether Mast's host helper allows loading third-party bridges natively.
if mast_has_disable_lib_val "$mast_fw"; then
  say "Mast supports third-party bridges natively (disable-library-validation present) — no signing needed."
elif [[ -x "$ROOT/target/mast/mast.framework/Versions/Current/Helpers/mast" ]] &&
     local_id="$(codesign -dvv "$ROOT/target/mast/mast.framework/Versions/Current/Helpers/mast-host-arm-game.app" 2>&1 | awk -F= '/^Authority=/{print $2; exit}')" &&
     [[ -n $local_id ]]; then
  mast_fw="$ROOT/target/mast/mast.framework"
  export WINE_SIGNING_IDENTITY="$local_id"
  say "reusing locally signed Mast framework in target/mast/mast.framework ($local_id)"
elif match_line="$(find_dev_signing_match)"; then
  prof="${match_line%%	*}"; rest="${match_line#*	}"
  team="${rest%%	*}"; rest="${rest#*	}"
  bundle="${rest%%	*}"; sign_id="${rest#*	}"
  resign_local_mast_framework "$mast_fw" "$prof" "$team" "$bundle" "$sign_id"
  mast_fw="$ROOT/target/mast/mast.framework"
  export WINE_SIGNING_IDENTITY="$sign_id"
  say "signed local Mast framework and bridges with: $sign_id"
elif [[ -z ${HAYT_MAST_DIR:-} && ( "$mast_fw" == "/Applications/Mast.app/"* || "$mast_fw" == "$HOME/Applications/Mast.app/"* ) ]]; then
  warn "installed Mast at $mast_fw lacks disable-library-validation on mast-host; upgrading to Mast ${MAST_VERSION}+"
  install_or_upgrade_mast upgrade
  mast_fw="$(find_mast_fw)" || die "Mast Framework was not found after upgrade"
  if mast_app="$(find_mast_app)"; then
    verify_mast_app "$mast_app"
    say "verified Mast.app signature (TeamID $MAST_TEAM_ID)"
  fi
  if mast_has_disable_lib_val "$mast_fw"; then
    say "Mast supports third-party bridges natively (disable-library-validation present) — no signing needed."
  else
    print >&2
    die "The installed Mast Framework at $mast_fw does not include com.apple.security.cs.disable-library-validation on mast-host, so stock Mast.app cannot load third-party bridges without a local Apple Developer certificate and cross-architecture-support provisioning profile. Run './setup.sh --wine' for Native ARM64 Wine now, or update Mast.app to ${MAST_VERSION}+."
  fi
else
  print >&2
  die "The installed Mast Framework at $mast_fw does not include com.apple.security.cs.disable-library-validation on mast-host, so stock Mast.app cannot load third-party bridges without a local Apple Developer certificate and cross-architecture-support provisioning profile. Run './setup.sh --wine' for Native ARM64 Wine now, or update Mast.app to ${MAST_VERSION}+."
fi

# 5. Build Hayt's Metal bridge (no llvm-mingw required for Mast; build Wine DLL too if available).
cc_arg="none"
if [[ -n ${HAYT_LLVM_MINGW:-} && -x $HAYT_LLVM_MINGW/bin/arm64ec-w64-mingw32-clang ]]; then
  cc_arg="$HAYT_LLVM_MINGW/bin/arm64ec-w64-mingw32-clang"
else
  for cand in \
    "$ROOT/target/llvm-mingw" \
    "$HOME/Library/Caches/hayt-macos-arm64/target/llvm-mingw"; do
    if [[ -x $cand/bin/arm64ec-w64-mingw32-clang ]]; then
      cc_arg="$cand/bin/arm64ec-w64-mingw32-clang"
      break
    fi
  done
fi

say "building Metal bridge for Mast (cc=${cc_arg:t})"
HAYT_BRIDGE_ARCH=arm64 sh "$ROOT/tools/macos/build-metal-bridge.sh" "$ROOT/target/metal-arm64" "$cc_arg" \
  || die "Metal bridge build failed"

# Base FSR 4 v5.3 upscaler setup (source-only, no full Xcode required; non-fatal if offline).
fsr_noted="$(cat "$ROOT/target/metal-arm64-fsr4/fsr4-root" 2>/dev/null || true)"
fsr_root="${HAYT_FSR4_ROOT:-${fsr_noted:-}}"
if [[ -z $fsr_root ]]; then
  cand="$HOME/Library/Application Support/Hayt/fsr4-native-macos-v5.3"
  [[ -d $cand/src && -d $cand/build/fsr412_native_1080 ]] && fsr_root="$cand"
fi
fsr_just_installed=0
if [[ -z $fsr_root ]]; then
  say "setting up FSR 4 v5.3 upscaler (source-only, no full Xcode required)"
  if sh "$ROOT/bridge/fsr4/install.sh"; then
    fsr_just_installed=1
    fsr_root="$(cat "$ROOT/target/metal-arm64-fsr4/fsr4-root" 2>/dev/null || printf '%s' "$HOME/Library/Application Support/Hayt/fsr4-native-macos-v5.3")"
  else
    warn "FSR 4 v5.3 setup failed; MetalFX temporal upscales until sh bridge/fsr4/install.sh succeeds"
  fi
fi
if [[ $fsr_just_installed -eq 0 && -n $fsr_root && -d $fsr_root/src && -d $fsr_root/build/fsr412_native_1080 ]] && sh "$ROOT/bridge/fsr4/build.sh" --check "$fsr_root" >/dev/null 2>&1; then
  say "building FSR 4 v5.3 Metal bridge for Mast"
  HAYT_BRIDGE_ARCH=arm64 HAYT_FSR4_ROOT="$fsr_root" HAYT_BUILD_FSR4=1 \
    sh "$ROOT/tools/macos/build-metal-bridge.sh" "$ROOT/target/metal-arm64-fsr4" "$cc_arg" \
    && printf '%s\n' "$fsr_root" > "$ROOT/target/metal-arm64-fsr4/fsr4-root" \
    && sh "$ROOT/tools/macos/build-mast-native.sh" "$ROOT/target/metal-arm64-fsr4" \
    || warn "FSR 4 bridge build failed; MetalFX temporal upscales until sh bridge/fsr4/install.sh succeeds"
fi

# 6. Build native ARM64 Mast MBI bridge plugin.
say "building native ARM64 Mast bridge (hayt-native)"
sh "$ROOT/tools/macos/build-mast-native.sh" "$ROOT/target/metal-arm64" \
  || die "native ARM64 Mast bridge build failed"

if [[ ! -f "$HOME/Library/Application Support/Hayt/redstone/plan.json" ]]; then
  say "setting up AMD Redstone frame generation"
  sh "$ROOT/bridge/redstone/install.sh" \
    || warn "AMD Redstone setup failed; MetalFX frame generation will be used until sh bridge/redstone/install.sh succeeds"
fi

# 7. Build x86_64 Windows runtime (hayt-rt.exe) and native host CLI (hayt).
say "building x86_64 runtime (hayt-rt.exe)"
cargo build --release --target x86_64-pc-windows-gnullvm -p hayt-runtime \
  || die "failed to build x86_64-pc-windows-gnullvm hayt-rt.exe"

say "building native Hayt host CLI (hayt)"
[[ -f hayt.toml ]] || cp hayt.example.toml hayt.toml
cargo build --release -p hayt-cli || die "failed to build hayt CLI"

if [[ ${HAYT_SKIP_LAUNCHER_BUILD:-0} != 1 ]]; then
  say "building Hayt.app launcher"
  bash "$ROOT/Build Launcher.command" || warn "Hayt.app build failed; you can still launch titles with ./target/release/hayt run --runtime mast"
fi
sh "$ROOT/tools/macos/install-app-link.sh" || true

"$ROOT/target/release/hayt" doctor || true

print
print -P "%F{green}Hayt Mast setup finished.%f"
print "Runtime: Mast Framework ($mast_fw) — no Apple Developer account or Wine loader signing required."
print "Open Hayt.app next to setup.sh, or start a title from Terminal with:"
print "  ./target/release/hayt run --runtime mast \"/path/to/<title>.exe\""
