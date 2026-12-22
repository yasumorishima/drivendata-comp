#!/bin/bash
# cloud セッションで DrivenData のデータを使えるようにする。
#   usage: bash tools/cloud_setup.sh [name ...]     (省略時: 下書きリリースにある全部)
# 下書きリリース "data-cache" の添付 "<name>__<file>" を <env>/data/<name>/<file> に取る。
# <env> は DD_ENV があればそれ（Actions は runner ごとに別なので平らに置く）、
# 無ければ添付名から決めたコンペのフォルダ ~/drivendata-env/<コンペ>/（12-06 user 指示：コンペごとに整理）。
#   コンペの決め方は tools/dd_comp.sh（新しい添付は頭に wf- などを付ける）。
# 分割（<file>.partNN）は結合し、<name>__SHA256SUMS.txt で確認する。取得済みは飛ばす。
# 添付を置くのは .github/workflows/data-cache.yml（DrivenData から）か
# tools/local_push.sh（ユーザーの PC から）。
# $DD_ENV の中身は repo に入れない（DrivenData の規約で再配布禁止）。
set -euo pipefail

REPO="${DD_REPO:-yasumorishima/drivendata-comp}"
TAG="${DD_TAG:-data-cache}"

rel=$(gh api "repos/$REPO/releases?per_page=100")
id=$(printf '%s' "$rel" | python3 -c 'import json,sys; r=[x for x in json.load(sys.stdin) if x.get("draft") and x.get("tag_name")==sys.argv[1]]; print(r[0]["id"] if r else "")' "$TAG")
[ -n "$id" ] || { echo "no draft release data-cache: push requests/data-cache.json or run tools/local_push.sh on the PC"; exit 1; }
# page by number: --paginate follows "repositories/<id>" links, which the cloud proxy refuses
assets=""
for page in $(seq 1 50); do
  got=$(gh api "repos/$REPO/releases/$id/assets?per_page=100&page=$page" --jq '.[] | {id, size, name} | tostring')
  [ -n "$got" ] || break
  assets="$assets${assets:+
}$got"
done

want=("$@")
if [ -z "${DD_ENV:-}" ]; then  # sort the names into competition folders, then run once per folder
  if [ ${#want[@]} -eq 0 ]; then
    mapfile -t want < <(printf '%s' "$assets" | python3 -c '
import json,sys
for line in sys.stdin:
    if line.strip():
        n=json.loads(line)["name"]
        if "__" in n: print(n.split("__",1)[0])' | sort -u)
  fi
  [ ${#want[@]} -gt 0 ] || { echo "no assets"; exit 0; }
  root="$HOME/drivendata-env"
  for comp in $(for n in "${want[@]}"; do bash "$(dirname "$0")/dd_comp.sh" "$n"; done | sort -u); do
    group=()
    for n in "${want[@]}"; do [ "$(bash "$(dirname "$0")/dd_comp.sh" "$n")" = "$comp" ] && group+=("$n"); done
    DD_ENV="$root/$comp" bash "$0" "${group[@]}"
  done
  exit 0
fi
ENVD="$DD_ENV"
mkdir -p "$ENVD/data" "$ENVD/dl"
names=$(printf '%s' "$assets" | python3 -c '
import json,sys
want=set(sys.argv[1:])
for line in sys.stdin:
    if not line.strip(): continue
    a=json.loads(line); n=a["name"]
    if "__" in n and (not want or n.split("__",1)[0] in want):
        print(a["id"], a["size"], n)' "${want[@]}")

fetch() {  # asset-id out-file   (curl: release files are served from another host)
  # in the cloud the agent proxy adds the credential; on Actions/PC pass the token
  local auth=()
  [ -n "${GH_TOKEN:-${GITHUB_TOKEN:-}}" ] && auth=(-H "Authorization: Bearer ${GH_TOKEN:-${GITHUB_TOKEN:-}}")
  curl -fsSL --retry 5 --retry-all-errors --max-time 3600 "${auth[@]}" -H "Accept: application/octet-stream" \
       "https://api.github.com/repos/$REPO/releases/assets/$1" -o "$2"
}

while read -r aid size n; do
  [ -n "${aid:-}" ] || continue
  out="$ENVD/dl/$n"
  # up to date = same size and same asset id (an asset uploaded again gets a new id); large files without an id are kept
  if [ -f "$out" ] && [ "$(stat -c %s "$out")" = "$size" ]; then
    if [ "$(cat "$out.id" 2>/dev/null || true)" = "$aid" ] || { [ ! -f "$out.id" ] && [ "$size" -gt 1000000 ]; }; then continue; fi
  fi
  echo "downloading $n ($((size/1024/1024)) MB)"
  fetch "$aid" "$out" && echo "$aid" > "$out.id"
done <<< "$names"

# join parts, check hashes, place under data/<name>/
for sums in "$ENVD"/dl/*__SHA256SUMS.txt; do
  [ -f "$sums" ] || continue
  comp=$(basename "$sums" | sed 's/__SHA256SUMS.txt$//')
  mkdir -p "$ENVD/data/$comp"
  while read -r h base; do
    f="${base#${comp}__}"
    dst="$ENVD/data/$comp/$f"
    if [ -f "$dst" ] && [ -f "$dst.ok" ]; then  # .ok holds the hash; an older empty .ok is checked once
      [ -s "$dst.ok" ] || sha256sum "$dst" | cut -d' ' -f1 > "$dst.ok"
      [ "$(cat "$dst.ok")" = "$h" ] && continue
    fi
    if ls "$ENVD/dl/$base".part* > /dev/null 2>&1; then
      cat "$ENVD/dl/$base".part* > "$dst"
    elif [ -f "$ENVD/dl/$base" ]; then
      cp "$ENVD/dl/$base" "$dst"
    else
      echo "missing $base"; continue
    fi
    echo "$h  $dst" | sha256sum -c --quiet - && echo "$h" > "$dst.ok" && echo "ok $comp/$f"
  done < "$sums"
done

echo "data under: $ENVD/data"
du -sh "$ENVD/data"/* 2>/dev/null || true
echo "（展開が必要な zip はここで unzip する。展開先も repo の外に置く）"
