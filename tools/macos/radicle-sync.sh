#!/bin/bash
# Maintainer only: make the Radicle mirror a copy of GitHub's branches and tags. Needs the `rad` remote that
# `rad init` adds and a running Radicle node (`rad node start`), which announces the push to the seeds.
set -euo pipefail
cd "$(dirname "$0")/../.."
git remote get-url rad >/dev/null 2>&1 || { echo "No 'rad' remote. See DEVELOPING.md, Mirror on Radicle." >&2; exit 1; }
git fetch --prune --tags origin
# Branches as GitHub has them, including deletions and rewrites. Tags are only added: a published tag never moves.
specs=()
while read -r ref; do
    [[ $ref == refs/remotes/origin/HEAD ]] || specs+=("+$ref:refs/heads/${ref#refs/remotes/origin/}")
done < <(git for-each-ref --format='%(refname)' refs/remotes/origin)
while read -r _ ref; do
    git show-ref -q --verify "refs/remotes/origin/${ref#refs/heads/}" || specs+=(":$ref")
done < <(git ls-remote --heads rad)
git push rad "${specs[@]}"
# Push only v* release tags that exist on origin (never leak local tags fetched from other remotes).
tag_specs=()
while read -r _ ref; do
    [[ -n $ref ]] && tag_specs+=("$ref:$ref")
done < <(git ls-remote --tags --refs origin 'refs/tags/v*')
if [[ ${#tag_specs[@]} -gt 0 ]]; then
    git push rad "${tag_specs[@]}"
fi
if command -v rad >/dev/null; then rad sync --announce || echo "The node didn't reach a seed yet. Run rad sync later." >&2; fi
