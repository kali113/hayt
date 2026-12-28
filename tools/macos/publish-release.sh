#!/bin/bash
# Maintainer helper: verify an SSH-signed release tag, package and test the Apple Silicon ZIP,
# push the tag, publish the GitHub release (verifying GitHub's SHA-256 digest), and sync Radicle.
# Usage: tools/macos/publish-release.sh vMAJOR.MINOR.PATCH [--dry-run] [--skip-radicle]
set -euo pipefail
cd "$(dirname "$0")/../.."
export PATH="/opt/homebrew/opt/rustup/bin:/opt/homebrew/bin:$HOME/.cargo/bin:$PATH"

tag=""
dry_run=0
skip_radicle=0
for arg in "$@"; do
    case "$arg" in
        --dry-run) dry_run=1 ;;
        --skip-radicle) skip_radicle=1 ;;
        -h|--help)
            echo "Usage: tools/macos/publish-release.sh vMAJOR.MINOR.PATCH [--dry-run] [--skip-radicle]"
            exit 0
            ;;
        *)
            [[ -z "$tag" ]] || { echo "Unexpected argument: $arg" >&2; exit 1; }
            tag="$arg"
            ;;
    esac
done

[[ "$tag" =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]] || {
    echo "Usage: tools/macos/publish-release.sh vMAJOR.MINOR.PATCH [--dry-run] [--skip-radicle]" >&2
    exit 1
}

[[ -z "$(git status --porcelain --untracked-files=no)" ]] || {
    echo "Working tree has uncommitted changes. Commit or stash before releasing." >&2
    exit 1
}

version=$(awk -F'"' '/^version = "/ {print $2; exit}' Cargo.toml)
[[ "$tag" == "v$version" ]] || {
    echo "Cargo.toml workspace version is $version, expected ${tag#v} for tag $tag." >&2
    exit 1
}

if ! git show-ref -q --verify "refs/tags/$tag"; then
    cat >&2 <<EOF
Tag $tag does not exist locally. Create an SSH-signed annotated tag on HEAD first:
  git tag -s $tag -m "Hayt $tag"
EOF
    exit 1
fi

[[ "$(git cat-file -t "refs/tags/$tag")" == tag ]] || {
    echo "Tag $tag must be an annotated SSH-signed tag (git tag -s $tag -m \"Hayt $tag\")." >&2
    exit 1
}

tag_commit=$(git rev-parse "refs/tags/$tag^{commit}")
head_commit=$(git rev-parse HEAD)
[[ "$tag_commit" == "$head_commit" ]] || {
    echo "Tag $tag points to $tag_commit, but HEAD is $head_commit." >&2
    exit 1
}

[[ "$(git cat-file tag "refs/tags/$tag" | sed -n 's/^tag //p')" == "$tag" ]] || {
    echo "Tag $tag header does not match its ref name." >&2
    exit 1
}

git -c gpg.format=ssh -c gpg.minTrustLevel=fully \
    -c gpg.ssh.allowedSignersFile=apps/launcher/release-signers.txt \
    verify-tag "refs/tags/$tag"

cargo xtask policy
tools/macos/package-release.sh "$tag"

zip="Hayt-$tag-macOS-arm64.zip"
zip_path="target/release-assets/$zip"
sha_path="$zip_path.sha256"
[[ -f "$zip_path" && -f "$sha_path" ]] || {
    echo "Expected release assets missing under target/release-assets/." >&2
    exit 1
}
local_sha=$(awk '{print $1; exit}' "$sha_path")
[[ "$local_sha" =~ ^[0-9a-f]{64}$ ]] || {
    echo "Invalid SHA-256 digest in $sha_path." >&2
    exit 1
}

repo="${HAYT_RELEASE_REPO:-}"
if [[ -z "$repo" ]]; then
    origin_url=$(git remote get-url origin)
    repo=$(printf '%s\n' "$origin_url" | sed -E 's#^(git@[^:]+:|https://[^/]+/)##; s#\.git$##')
fi

release_notes="Download **$zip** and extract the whole folder. Open **START HERE.txt** before launching Hayt.app. Keep the app beside setup.sh.

Requires Apple Silicon, macOS 15 or later, 16 GB+ unified memory, and your own title files. Shaders compile natively via built-in Direct-AIR 2.7 with no Apple Metal Shader Converter or GPTK .dmg required (GPTK 4.0 beta 4+ or CrossOver Preview is optional for Apple CrossArchitecture.framework; FEX-darwin and Mast work without it). Hayt.app or setup.sh guides the first-time ARM64 setup.

This build is ad-hoc signed and unnotarized. Read [Apple's guidance](https://support.apple.com/en-us/102445) before approving any security exception."

if [[ "$dry_run" == 1 ]]; then
    echo "Dry run complete for $tag ($repo):"
    echo "  verified SSH-signed tag $tag -> $tag_commit"
    echo "  verified asset $zip_path (sha256:$local_sha)"
    echo "Would run:"
    echo "  git push origin refs/tags/$tag"
    echo "  gh release create $tag $zip_path $sha_path --repo $repo --verify-tag --title \"Hayt $tag for Apple Silicon\" --generate-notes --notes ..."
    if [[ "$skip_radicle" == 0 ]]; then
        echo "  bash tools/macos/radicle-sync.sh"
    fi
    exit 0
fi

gh auth status >/dev/null
if gh release view "$tag" --repo "$repo" >/dev/null 2>&1; then
    echo "Release $tag already exists on $repo." >&2
    exit 1
fi

git push origin "refs/tags/$tag"
gh release create "$tag" "$zip_path" "$sha_path" \
    --repo "$repo" --verify-tag --title "Hayt $tag for Apple Silicon" \
    --generate-notes --notes "$release_notes"

remote_digest=$(gh release view "$tag" --repo "$repo" --json assets \
    --jq ".assets[] | select(.name == \"$zip\") | .digest")
expected_digest="sha256:$local_sha"
[[ "$remote_digest" == "$expected_digest" ]] || {
    echo "GitHub asset digest mismatch for $zip: expected $expected_digest, got ${remote_digest:-<empty>}" >&2
    exit 1
}
echo "Verified GitHub asset digest for $zip: $remote_digest"

if [[ "$skip_radicle" == 0 ]] && git remote get-url rad >/dev/null 2>&1; then
    bash tools/macos/radicle-sync.sh
fi
