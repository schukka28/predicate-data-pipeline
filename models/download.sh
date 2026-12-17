#!/usr/bin/env bash
# Download what is too large for git from the team bucket into this repository:
#   weights   the fine-tuned models' weight files (and the two large tokenizers) into models/<model>/   (~4.9 GB)
#   embeddings the saved corpus and query vectors into data/embeddings/<model>/                          (~7.1 GB,
#              of which nomic-li-ft is 5.9 GB; pass a model name to fetch just that one)
# Every file, its size and its MD5 are listed in models/remote_files.csv. Needs gcloud with read access to the bucket.
#
# Usage (from the repository root):
#   bash models/download.sh weights
#   bash models/download.sh embeddings [f2llm-v2-0.6b-ft splade-v2-distill-ft ...]
set -euo pipefail
cd "$(dirname "$0")/.."
what=${1:?usage: download.sh weights|embeddings [model ...]}; shift || true
case "$what" in
  weights)    prefix=models/ ;;
  embeddings) prefix=embeddings/ ;;
  *) echo "unknown target: $what" >&2; exit 2 ;;
esac
tail -n +2 models/remote_files.csv | tr -d "\r" | while IFS=, read -r path bytes md5 uri; do
  [[ "$path" == "$prefix"* ]] || continue
  if [ "$#" -gt 0 ]; then
    model=${path#"$prefix"}; model=${model%%/*}
    [[ " $* " == *" $model "* ]] || continue
  fi
  dest=$path; [ "$what" = embeddings ] && dest=data/$path
  if [ -f "$dest" ] && [ "$(wc -c < "$dest")" -eq "$bytes" ]; then continue; fi
  mkdir -p "$(dirname "$dest")"
  gcloud storage cp "$uri" "$dest"
done
echo "done: $what"
