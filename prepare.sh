#!/usr/bin/env bash
# Assemble only in a new local checkout. Do not modify an installed Strata.
set -euo pipefail
cd -- "$(dirname -- "$0")"
pin=209be8e612f987e3f1ccb76f74e2dd16368106eb
expected=a4bcdd82e3a6c1e804f7e6fe61a5919803cb08db
if [[ -e .strata || -L .strata ]]; then
  echo 'Refusing to overwrite .strata. Move it aside before preparing a new copy.' >&2
  exit 1
fi
work=$(mktemp -d "$PWD/.strata-prep.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
git -C "$work" init -q
git -C "$work" fetch --no-tags --depth=1 https://github.com/Niko1221/Strata.git "$pin"
git -C "$work" checkout -q --detach FETCH_HEAD
test "$(git -C "$work" rev-parse HEAD)" = "$pin"
git -C "$work" apply --index --check "$PWD/patches/qwen4-tap-steer.patch"
git -C "$work" apply --index "$PWD/patches/qwen4-tap-steer.patch"
tree=$(git -C "$work" write-tree)
test "$(git -C "$work" rev-parse "$tree:engine")" = "$expected" || { echo 'Unexpected engine source tree' >&2; exit 1; }
mv -T -- "$work" .strata
trap - EXIT
echo "Verified patched engine: $expected. See README.md for build and test commands."
