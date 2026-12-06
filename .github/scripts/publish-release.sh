#!/usr/bin/env bash
set -euo pipefail

: "${TAG:?missing release tag}"
[[ "$TAG" =~ ^v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$ ]]

cd dist
archives=(
  "Vision-Studio-${TAG}-macos-arm64.zip"
  "Vision-Studio-${TAG}-macos-x64.zip"
  "Vision-Studio-${TAG}-ubuntu24.04-x64.tar.gz"
  "Vision-Studio-${TAG}-windows-x64.zip"
)
for archive in "${archives[@]}"; do
  test -s "$archive"
done
sha256sum "${archives[@]}" > SHA256SUMS.txt
assets=("${archives[@]}" SHA256SUMS.txt)

if existing=$(gh release view "$TAG" --json isDraft,assets,url); then
  if [[ $(jq -r .isDraft <<< "$existing") == false ]]; then
    for asset in "${assets[@]}"; do
      jq -e --arg name "$asset" '.assets | any(.name == $name and .size > 0)' <<< "$existing" >/dev/null
    done
    jq -r .url <<< "$existing"
    exit 0
  fi
else
  gh release create "$TAG" --verify-tag --draft --title "Vision Studio $TAG" \
    --generate-notes --notes-file ../.github/release-notes.md
fi

gh release upload "$TAG" "${assets[@]}" --clobber
release_url=$(gh release view "$TAG" --json apiUrl --jq .apiUrl)
uploaded=$(gh api "$release_url")
for asset in "${assets[@]}"; do
  checksum=$(sha256sum "$asset")
  digest="sha256:${checksum%% *}"
  jq -e --arg name "$asset" --arg digest "$digest" \
    '.assets | any(.name == $name and .state == "uploaded" and .digest == $digest)' \
    <<< "$uploaded" >/dev/null
done
gh release edit "$TAG" --draft=false
gh release view "$TAG" --json url --jq .url
