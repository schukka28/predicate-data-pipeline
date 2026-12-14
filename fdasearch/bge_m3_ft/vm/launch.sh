#!/bin/bash
# Launch the bge-m3 fine-tuning VM. Needs an authenticated gcloud (CLOUDSDK_AUTH_ACCESS_TOKEN or a login) with
# Compute Admin and Storage on the project. Uploads the runner code to gs://BUCKET/runs/bge-m3-ft/RUN/code/ and creates
# one g2-standard-8 (1x NVIDIA L4) VM that runs vm/startup.sh, uploads its results and deletes itself.
# Hard limits: --max-run-duration deletes the VM after MAX_HOURS whatever happens; runner.py --budget-hours skips a
# training config that would not finish in time; startup.sh stops the runner after 14 h.
# Usage: PROJECT=... BUCKET=... [RUN=...] [ZONES="us-central1-a us-central1-b ..."] [RUNNER_ARGS="..."] vm/launch.sh
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
PROJECT=${PROJECT:?}; BUCKET=${BUCKET:?}
RUN=${RUN:-$(date -u +%Y%m%d-%H%M%S)}
ZONES=${ZONES:-"us-central1-a us-central1-b us-central1-c us-east4-a us-east4-c us-east1-c us-east1-d us-west1-a us-west1-b"}
MACHINE=${MACHINE:-g2-standard-8}
IMAGE_FAMILY=${IMAGE_FAMILY:-pytorch-2-9-cu129-ubuntu-2404-nvidia-580}
MAX_HOURS=${MAX_HOURS:-16}
RUNNER_ARGS=${RUNNER_ARGS:-}
PREFIX=gs://$BUCKET/runs/bge-m3-ft/$RUN
NAME=bge-m3-ft-$(echo "$RUN" | tr 'A-Z_' 'a-z-')

if gcloud storage ls "$PREFIX/" >/dev/null 2>&1; then echo "run $RUN already exists at $PREFIX"; exit 1; fi
TMP=$(mktemp -d)
cp "$HERE/runner.py" "$HERE/evallib.py" "$HERE/requirements.txt" "$TMP/"
( cd "$HERE" && git rev-parse HEAD 2>/dev/null || echo unknown ) > "$TMP/git_commit.txt"
( cd "$HERE" && sha256sum runner.py evallib.py requirements.txt ) > "$TMP/code_sha256.txt"
printf '%s' "$RUNNER_ARGS" > "$TMP/runner_args.txt"   # a file: values with commas cannot go in --metadata
gcloud storage cp -q "$TMP"/* "$PREFIX/code/"
echo "code uploaded to $PREFIX/code/"; cat "$TMP/code_sha256.txt"

for Z in $ZONES; do
  echo "trying $Z"
  if gcloud compute instances create "$NAME" --project "$PROJECT" --zone "$Z" --machine-type "$MACHINE" \
      --provisioning-model STANDARD --maintenance-policy TERMINATE --restart-on-failure \
      --image-family "$IMAGE_FAMILY" --image-project deeplearning-platform-release \
      --boot-disk-size 200GB --boot-disk-type pd-balanced --scopes cloud-platform \
      --max-run-duration "${MAX_HOURS}h" --instance-termination-action DELETE \
      --metadata "bucket=$BUCKET,run-id=$RUN" \
      --metadata-from-file "startup-script=$HERE/vm/startup.sh,runner-args=$TMP/runner_args.txt" --labels purpose=bge-m3-ft,run="$NAME"; then
    echo "created $NAME in $Z; logs: $PREFIX/vm.log, status: $PREFIX/status.json"
    exit 0
  fi
done
echo "no zone had capacity"; exit 1
