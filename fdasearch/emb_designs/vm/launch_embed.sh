#!/bin/bash
# Embed the corpus and the dev/test queries with every model in gs://BUCKET/models/ (embed.py) on one VM, and save
# them to gs://BUCKET/embeddings/<name>/. Uploads the code to gs://BUCKET/runs/embed/RUN/code/ and starts a
# g2-standard-8 (1x L4) VM running vm/embed_startup.sh, which deletes itself when done. Reuses the wheels staged for
# the training runs (vm/stage.sh). Models already in gs://BUCKET/embeddings/<name>/ (with DONE) are skipped by the VM.
#
#   PROJECT=coms-4705-final-project-515500 BUCKET=coms4705-510k-data-515500 vm/launch_embed.sh
# Optional: MODELS (space-separated names under gs://BUCKET/models/; default: all of them), EMBED_ARGS,
#           RUN (default: UTC timestamp), DEVICE (gpu | cpu; cpu also needs MACHINE, e.g. n2-standard-32),
#           EMBED_TIMEOUT (default 3h), MAX_HOURS (default 4, hard limit: the VM is deleted then),
#           ZONES (default us-central1-a,b,c), RETRY_MINUTES (default 30), DRY_RUN=1 (print, create nothing)
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
: "${PROJECT:?}" "${BUCKET:?}"
RUN=${RUN:-$(date -u +%Y%m%d-%H%M%S)}
ZONES=${ZONES:-"us-central1-a us-central1-b us-central1-c"}   # us-central1-f has no G2 machines
DEVICE=${DEVICE:-gpu}
MACHINE=${MACHINE:-g2-standard-8}
IMAGE_FAMILY=${IMAGE_FAMILY:-pytorch-2-9-cu129-ubuntu-2404-nvidia-580}
MAX_HOURS=${MAX_HOURS:-4}
EMBED_TIMEOUT=${EMBED_TIMEOUT:-3h}
# bge-base-primary-1ep has no train_config.json: its dev check is against the milestone's primary Hit@10
EMBED_ARGS=${EMBED_ARGS:-"--expect bge-base-primary-1ep=0.7457"}
PREFIX=gs://$BUCKET/runs/embed/$RUN
STAGE=gs://$BUCKET/runs/emb-designs/staging
if [ "$DEVICE" = "cpu" ] && [[ "$MACHINE" == g2-* ]]; then echo "DEVICE=cpu needs a CPU MACHINE (e.g. n2-standard-32)"; exit 1; fi

gcloud storage ls "$STAGE/wheels/requirements.txt" >/dev/null || { echo "staging missing: run vm/stage.sh"; exit 1; }
if gcloud storage ls "$PREFIX/" >/dev/null 2>&1; then echo "run prefix $PREFIX exists; choose another RUN"; exit 1; fi
if [ -z "${MODELS:-}" ]; then
  MODELS=$(gcloud storage ls "gs://$BUCKET/models/" | sed -n "s|^gs://$BUCKET/models/\([^/]*\)/$|\1|p" | tr '\n' ' ')
fi
TODO=""
for m in $MODELS; do   # the VM skips these too; here only to show what will run
  if gcloud storage ls "gs://$BUCKET/embeddings/$m/DONE" >/dev/null 2>&1; then echo "$m: already embedded, skipping"
  elif ! gcloud storage ls "gs://$BUCKET/models/$m/modules.json" >/dev/null 2>&1; then echo "$m: no modules.json, not a model; skipping"
  else TODO="$TODO $m"; fi
done
TODO=${TODO# }
[ -n "$TODO" ] || { echo "nothing to embed"; exit 0; }
echo "run $RUN: embedding [$TODO] on $DEVICE ($MACHINE), args: $EMBED_ARGS"
if [ "${DRY_RUN:-0}" = "1" ]; then echo "DRY_RUN=1: nothing uploaded or created"; exit 0; fi

TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
cp "$HERE"/{embed.py,designs.py,evallib.py,requirements.txt} "$TMP/"
(cd "$HERE" && git rev-parse HEAD 2>/dev/null; git -C "$HERE" status --porcelain 2>/dev/null | head -20) > "$TMP/git_commit.txt" || true
(cd "$TMP" && sha256sum embed.py designs.py evallib.py requirements.txt > code_sha256.txt)
printf '%s' "$EMBED_ARGS" > "$TMP/embed_args.txt"
gcloud storage cp -q "$TMP"/* "$PREFIX/code/"
echo "code uploaded to $PREFIX/code/"

ACCEL=()
[ "$DEVICE" = "gpu" ] && ACCEL=(--maintenance-policy TERMINATE)
END=$(( $(date +%s) + ${RETRY_MINUTES:-30} * 60 ))   # L4 stockouts are common: retry the zones until then
while :; do
for Z in $ZONES; do
  echo "trying $Z"
  if gcloud compute instances create "embed-$RUN" --project "$PROJECT" --zone "$Z" --machine-type "$MACHINE" \
      --image-family "$IMAGE_FAMILY" --image-project deeplearning-platform-release --boot-disk-size 150GB \
      --no-address "${ACCEL[@]}" --restart-on-failure --scopes cloud-platform \
      --max-run-duration "${MAX_HOURS}h" --instance-termination-action DELETE \
      --labels purpose=embed,run="$RUN" \
      --metadata bucket="$BUCKET",run-id="$RUN",models="$TODO",device="$DEVICE",timeout="$EMBED_TIMEOUT" \
      --metadata-from-file "startup-script=$HERE/vm/embed_startup.sh,embed-args=$TMP/embed_args.txt"; then
    echo "started embed-$RUN in $Z; log: $PREFIX/vm.log (every 5 min), status: $PREFIX/status.json,"
    echo "embeddings: gs://$BUCKET/embeddings/<name>/ (complete when DONE is there)"
    exit 0
  fi
done
[ "$(date +%s)" -lt "$END" ] || break
echo "no zone had capacity; retrying in 90 s"; sleep 90
done
echo "no zone had capacity"; exit 1
