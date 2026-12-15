#!/bin/bash
# Score F2LLM-ft, SPLADE-ft, TF-IDF, EmbeddingGemma-ft and the RRF ensembles on the brand-masked test queries
# (masked_test_eval.py) on one GPU VM that deletes itself when done. Results: gs://BUCKET/runs/masked-test/RUN/out/.
#
#   PROJECT=... BUCKET=... APPLICANTS=gs://.../device-510k.json.zip vm/launch_masked_test.sh
# Optional: RUN (default UTC timestamp), MACHINES (tried in order; default g2-standard-16 = 1x L4, 64 GB RAM, then
#           a2-highgpu-1g = 1x A100 40 GB, 85 GB RAM),
#           TIMEOUT (default 2h), MAX_HOURS (default 3, hard limit), ZONES, RETRY_MINUTES (default 30), DRY_RUN=1
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
: "${PROJECT:?}" "${BUCKET:?}" "${APPLICANTS:?}"
RUN=${RUN:-$(date -u +%Y%m%d-%H%M%S)}
ZONES=${ZONES:-"us-central1-a us-central1-b us-central1-c"}
MACHINES=${MACHINES:-"g2-standard-16 a2-highgpu-1g"}   # L4 first; A100 when no L4 is free
IMAGE_FAMILY=${IMAGE_FAMILY:-pytorch-2-9-cu129-ubuntu-2404-nvidia-580}
MAX_HOURS=${MAX_HOURS:-3}
TIMEOUT=${TIMEOUT:-2h}
PREFIX=gs://$BUCKET/runs/masked-test/$RUN
[[ "$TIMEOUT" =~ ^[0-9]+(\.[0-9]+)?[smhd]?$ ]] || { echo "TIMEOUT must be one number with one unit (e.g. 90m), got $TIMEOUT"; exit 1; }
STAGE=gs://$BUCKET/runs/emb-designs/staging

gcloud storage ls "$STAGE/wheels/requirements.txt" >/dev/null || { echo "staging missing: run vm/stage.sh"; exit 1; }
gcloud storage ls "$APPLICANTS" >/dev/null || { echo "no applicant file at $APPLICANTS"; exit 1; }
gcloud storage ls "gs://$BUCKET/v2/queries_masked.parquet" >/dev/null || { echo "no masked queries (mask_queries.py)"; exit 1; }
for m in f2llm-v2-0.6b-ft splade-v2-distill-ft embeddinggemma-300m-510k-ft; do
  gcloud storage ls "gs://$BUCKET/models/$m/modules.json" >/dev/null 2>&1 || gcloud storage ls "gs://$BUCKET/models/$m/final/modules.json" >/dev/null \
    || { echo "no model $m"; exit 1; }
  gcloud storage ls "gs://$BUCKET/embeddings/$m/DONE" >/dev/null || { echo "no complete embeddings for $m"; exit 1; }
done
if gcloud storage ls "$PREFIX/" >/dev/null 2>&1; then echo "run prefix $PREFIX exists; choose another RUN"; exit 1; fi
echo "run $RUN on the first free of [$MACHINES], results to $PREFIX/out/"
if [ "${DRY_RUN:-0}" = "1" ]; then echo "DRY_RUN=1: nothing uploaded or created"; exit 0; fi

TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
cp "$HERE"/{masked_test_eval.py,masked_eval.py,ensemble.py,evallib.py,embed.py,designs.py,requirements.txt} "$TMP/"
mkdir "$TMP/predx" && cp "$ROOT"/predx/*.py "$TMP/predx/"
git -C "$HERE" rev-parse HEAD > "$TMP/git_commit.txt" 2>/dev/null || true
(cd "$TMP" && sha256sum ./*.py requirements.txt predx/*.py > code_sha256.txt)
gcloud storage cp -q -r "$TMP"/* "$PREFIX/code/"
echo "code uploaded to $PREFIX/code/"

END=$(( $(date +%s) + ${RETRY_MINUTES:-30} * 60 ))
while :; do
for MACHINE in $MACHINES; do
for Z in $ZONES; do
  echo "trying $MACHINE in $Z"
  if gcloud compute instances create "mtest-$RUN" --project "$PROJECT" --zone "$Z" --machine-type "$MACHINE" \
      --image-family "$IMAGE_FAMILY" --image-project deeplearning-platform-release --boot-disk-size 150GB \
      --no-address --maintenance-policy TERMINATE --scopes cloud-platform \
      --max-run-duration "${MAX_HOURS}h" --instance-termination-action DELETE \
      --labels purpose=masked-test,run="$RUN" \
      --metadata bucket="$BUCKET",run-id="$RUN",applicants="$APPLICANTS",timeout="$TIMEOUT" \
      --metadata-from-file "startup-script=$HERE/vm/masked_test_startup.sh"; then
    echo "started mtest-$RUN in $Z; log: $PREFIX/vm.log (every 5 min), status: $PREFIX/status.json"
    exit 0
  fi
done
done
[ "$(date +%s)" -lt "$END" ] || break
echo "no zone had capacity; retrying in 90 s"; sleep 90
done
echo "no zone had capacity"; exit 1
