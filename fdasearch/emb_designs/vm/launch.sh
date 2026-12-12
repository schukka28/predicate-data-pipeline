#!/bin/bash
# Upload this run's code to gs://BUCKET/runs/emb-designs/RUN/code/ and start one g2-standard-8 (1x L4) VM running
# vm/startup.sh. The VM has no external IP (org policy), so it is created in us-central1, the region whose subnet has
# Private Google Access, and it needs the staged wheels and models (vm/stage.sh) in the bucket.
#
#   PROJECT=coms-4705-final-project-515500 BUCKET=coms4705-510k-data-515500 vm/launch.sh
# Optional: RUN (default: UTC timestamp), RUNNER_ARGS, IMPORT_MODELS, MAX_HOURS (default 24, hard limit: the VM is deleted then),
#           ZONES (default us-central1-a,b,c), RETRY_MINUTES (default 30)
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
: "${PROJECT:?}" "${BUCKET:?}"
RUN=${RUN:-$(date -u +%Y%m%d-%H%M%S)}
ZONES=${ZONES:-"us-central1-a us-central1-b us-central1-c"}   # us-central1-f has no G2 machines
MACHINE=${MACHINE:-g2-standard-8}
IMAGE_FAMILY=${IMAGE_FAMILY:-pytorch-2-9-cu129-ubuntu-2404-nvidia-580}
MAX_HOURS=${MAX_HOURS:-24}
RUNNER_ARGS=${RUNNER_ARGS:-}
IMPORT_MODELS=${IMPORT_MODELS:-}   # space-separated gs://BUCKET/models/<name> folders from an earlier run (for --import-designs)
PREFIX=gs://$BUCKET/runs/emb-designs/$RUN
STAGE=gs://$BUCKET/runs/emb-designs/staging

gcloud storage ls "$STAGE/wheels/requirements.txt" "$STAGE/models/MANIFEST.sha256" >/dev/null || { echo "staging missing: run vm/stage.sh"; exit 1; }
if gcloud storage ls "$PREFIX/" >/dev/null 2>&1; then echo "run prefix $PREFIX exists; choose another RUN"; exit 1; fi

TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
cp "$HERE"/{runner.py,designs.py,train_lib.py,evallib.py,requirements.txt} "$TMP/"
(cd "$HERE" && git rev-parse HEAD 2>/dev/null; git -C "$HERE" status --porcelain 2>/dev/null | head -20) > "$TMP/git_commit.txt" || true
(cd "$TMP" && sha256sum runner.py designs.py train_lib.py evallib.py requirements.txt > code_sha256.txt)
printf '%s' "$RUNNER_ARGS" > "$TMP/runner_args.txt"
gcloud storage cp -q "$TMP"/* "$PREFIX/code/"
echo "code uploaded to $PREFIX/code/"

END=$(( $(date +%s) + ${RETRY_MINUTES:-30} * 60 ))   # L4 stockouts are common: retry the zones until then
while :; do
for Z in $ZONES; do
  echo "trying $Z"
  if gcloud compute instances create "emb-designs-$RUN" --project "$PROJECT" --zone "$Z" --machine-type "$MACHINE" \
      --image-family "$IMAGE_FAMILY" --image-project deeplearning-platform-release --boot-disk-size 200GB \
      --no-address --maintenance-policy TERMINATE --restart-on-failure --scopes cloud-platform \
      --max-run-duration "${MAX_HOURS}h" --instance-termination-action DELETE \
      --labels purpose=emb-designs,run="$RUN" \
      --metadata bucket="$BUCKET",run-id="$RUN",import-models="$IMPORT_MODELS" \
      --metadata-from-file "startup-script=$HERE/vm/startup.sh,runner-args=$TMP/runner_args.txt"; then
    echo "started emb-designs-$RUN in $Z; logs: $PREFIX/vm.log (every 5 min), status: $PREFIX/status.json"
    exit 0
  fi
done
[ "$(date +%s)" -lt "$END" ] || break
echo "no zone had capacity; retrying in 90 s"; sleep 90
done
echo "no zone had capacity"; exit 1
