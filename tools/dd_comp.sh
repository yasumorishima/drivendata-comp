#!/bin/bash
# data-cache の添付名（"<name>__<file>" の <name>）からコンペのフォルダ名を出す。
#   usage: bash tools/dd_comp.sh <name>   → wild-features / whats-up-docs / pasketti / common
# 新しい添付は kin-/kout- の後ろか頭に wf-（Wild Features）・wud-（What's Up Docs）を付ける。
# 頭の無い古い添付は下の一覧で決める（対応表は notes/data-map.md）。
n="${1:?name}"
b="${n#kin-}"; b="${b#kout-}"
case "$b" in
  wf-*|wild-features*|forced-v1-s*|forced-sent-v1-s*|emb-v1-s*|kid-*|phone-v1-s*) echo wild-features ;;
  wud-*|whats-up-docs|join-whats-up-docs|submit-whats-up-docs|llm-*|lora-*|tf-cpu-*|v9-oof.pkl) echo whats-up-docs ;;
  phonetic*|submit-literacy-speech-modeling|pasketti*) echo pasketti ;;
  *) echo common ;;   # pages など、コンペをまたぐもの
esac
