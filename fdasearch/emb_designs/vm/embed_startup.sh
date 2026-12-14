#!/bin/bash
# GCE startup script for the embedding job (embed.py); launched by vm/launch_embed.sh. Same offline setup as
# vm/startup.sh: no external IP, wheels from the staging folder, everything else from the bucket.
#
#   gs://BUCKET/runs/emb-designs/staging/wheels/   pinned wheels (shared with the training runs)
#   gs://BUCKET/runs/embed/RUN/code/               embed.py, designs.py, evallib.py, requirements.txt
#   gs://BUCKET/models/<name>/                     the models to embed (metadata `models`, space-separated)
#   gs://BUCKET/v2/                                the data bundle (sha256 checked against v2/manifest.json)
#
# 1. a model whose gs://BUCKET/embeddings/<name>/DONE exists is skipped (already embedded)
# 2. embed.py writes out/<name>/ for each model and checks the saved files reproduce its dev numbers
# 3. each finished model is published to gs://BUCKET/embeddings/<name>/ (or <name>-RUN if that folder holds anything),
#    never overwriting; every file's size is verified and DONE is uploaded last
# 4. on every exit path: logs and status.json uploaded, then this VM deletes itself
#
# Metadata: bucket, run-id, models, embed-args, device (gpu | cpu), timeout (default 3h), keep-vm (1 = do not delete)
# For local tests every external command can be overridden: GCLOUD, CURL_MD, NVIDIA_SMI, PYTHON3, WORKDIR, SHUTDOWN.
set -uo pipefail

GCLOUD=${GCLOUD:-gcloud}
NVIDIA_SMI=${NVIDIA_SMI:-nvidia-smi}
PYTHON3=${PYTHON3:-/usr/bin/python3}
SHUTDOWN=${SHUTDOWN:-"shutdown -h now"}
W=${WORKDIR:-/opt/embjob}
MDURL=http://metadata.google.internal/computeMetadata/v1/instance
md() { if [ -n "${CURL_MD:-}" ]; then $CURL_MD "$1"; else curl -sf -H "Metadata-Flavor: Google" "$MDURL/$1"; fi; }

mkdir -p "$W"
LOG=$W/vm.log
exec >>"$LOG" 2>&1
echo "===== boot $(date -u +%FT%TZ)"
NAME=$(md name); ZONE=$(md zone | awk -F/ '{print $NF}')
BUCKET=$(md attributes/bucket); RUN=$(md attributes/run-id); MODELS=$(md attributes/models || true)
ARGS=$(md attributes/embed-args || true); DEVICE=$(md attributes/device || echo gpu); KEEP=$(md attributes/keep-vm || echo 0)
TIMEOUT=$(md attributes/timeout || echo 3h)
STAGE=gs://$BUCKET/runs/emb-designs/staging
PREFIX=gs://$BUCKET/runs/embed/$RUN
DEST=gs://$BUCKET/embeddings
echo "instance $NAME zone $ZONE bucket $BUCKET run $RUN device $DEVICE timeout $TIMEOUT models: $MODELS args: $ARGS"
if [ -z "$BUCKET" ] || [ -z "$RUN" ] || [ -z "$NAME" ] || [ -z "$MODELS" ]; then echo "missing metadata"; exit 2; fi

push_logs() {
  $GCLOUD storage cp -q "$LOG" "$PREFIX/vm.log" >/dev/null 2>&1
}

verify() {  # every local file except DONE is in the bucket with the same size
  "$W/venv/bin/python" - "$1" "$2" "$GCLOUD" <<'EOF' || { echo "upload verification failed for $2"; return 1; }
import os, subprocess, sys
root, dest, gcloud = sys.argv[1:4]
out = subprocess.run([gcloud, "storage", "ls", "-l", "-r", dest + "/**"], capture_output=True, text=True).stdout
have = {l.split()[-1][len(dest) + 1:]: int(l.split()[0]) for l in out.splitlines() if l.strip() and l.split()[0].isdigit()}
n = 0
for f in sorted(os.listdir(root)):
    if f == "DONE" or f.startswith("."):
        continue
    n += 1
    assert have.get(f) == os.path.getsize(os.path.join(root, f)), (dest, f, have.get(f))
print("verified", n, "files in", dest)
EOF
}

PUBLISHED=""
publish() {
  [ -d "$W/out" ] || return 0
  local rc=0
  for p in "$W"/out/*/; do
    local m; m=$(basename "$p")
    [ -f "$p/DONE" ] || continue
    local D=$DEST/$m
    if $GCLOUD storage ls "$D/" >/dev/null 2>&1; then D=$D-$RUN; fi
    # everything but DONE, sizes verified, then DONE: a folder with DONE is complete
    local files=(); mapfile -d '' files < <(find "$p" -maxdepth 1 -type f ! -name DONE ! -name '.*' -print0)
    if $GCLOUD storage cp -q --no-clobber "${files[@]}" "$D/" && verify "$p" "$D" \
        && $GCLOUD storage cp -q --no-clobber "$p/DONE" "$D/DONE"; then
      PUBLISHED="$PUBLISHED $D"; echo "published $m -> $D"
    else
      echo "publishing $m failed"; rc=20
    fi
  done
  return $rc
}

# shellcheck disable=SC2329   # invoked by the EXIT trap
finish() {
  rc=$?
  trap - EXIT
  [ -n "${PUSHER:-}" ] && kill "$PUSHER" 2>/dev/null
  echo "===== finish rc=$rc $(date -u +%FT%TZ)"
  if [ "${AGAIN:-0}" != "1" ]; then   # after a reboot of a finished VM, the first status.json stands
    printf '{"rc": %s, "time": "%s", "instance": "%s", "boot": %s, "published": "%s"}\n' \
      "$rc" "$(date -u +%FT%TZ)" "$NAME" "${BOOT:-0}" "${PUBLISHED:-}" > "$W/status.json"
    $GCLOUD storage cp -q "$W/status.json" "$PREFIX/status.json"
  fi
  push_logs
  if [ "$KEEP" = "1" ]; then echo "keep-vm=1: leaving the VM running"; return; fi
  $GCLOUD compute instances delete "$NAME" --zone "$ZONE" --quiet || $SHUTDOWN
}
trap finish EXIT

BOOT=$(( $(cat "$W/boots" 2>/dev/null || echo 0) + 1 )); echo "$BOOT" > "$W/boots"
if [ "$BOOT" -gt 3 ]; then echo "booted $BOOT times: giving up"; exit 9; fi
if [ -f "$W/finished" ]; then echo "already finished earlier"; AGAIN=1; exit 0; fi

# the pusher must not inherit the EXIT trap (see vm/startup.sh)
trap - EXIT
( while sleep 300; do push_logs; done ) & PUSHER=$!
trap finish EXIT

# ---------------------------------------------------------------- environment (offline: wheels from the bucket)
if [ "$DEVICE" = "gpu" ]; then $NVIDIA_SMI || { echo "no GPU visible"; exit 10; }; fi
mkdir -p "$W/code" "$W/data" "$W/wheels" "$W/models"
$GCLOUD storage cp -q "$PREFIX/code/*" "$W/code/" || { echo "cannot fetch code"; exit 12; }
[ -f "$W/wheels/requirements.txt" ] || $GCLOUD storage cp -q -r "$STAGE/wheels/*" "$W/wheels/" || { echo "cannot fetch wheels"; exit 12; }
# shellcheck disable=SC2012
if [ ! -x "$W/venv/bin/pip" ]; then
  rm -rf "$W/venv"
  $PYTHON3 -m venv "$W/venv" 2>/dev/null || { rm -rf "$W/venv" && $PYTHON3 -m venv --without-pip "$W/venv" && \
    "$W/venv/bin/python" "$(ls "$W"/wheels/pip-*.whl | head -1)/pip" install -q --no-index --find-links "$W/wheels" pip; } \
    || { echo "cannot create venv"; exit 11; }
fi
"$W/venv/bin/pip" install -q --no-index --find-links "$W/wheels" -r "$W/code/requirements.txt" || { echo "pip install failed"; exit 13; }
if [ "$DEVICE" = "gpu" ]; then
  "$W/venv/bin/python" -c "import torch; assert torch.cuda.is_available(), 'CUDA not available'; print('torch', torch.__version__, torch.cuda.get_device_name(0))" \
    || { echo "torch cannot see the GPU"; exit 14; }
  ARGS="$ARGS --require-gpu"
else
  ARGS="$ARGS --cpu"
fi

# ---------------------------------------------------------------- models (skipping those already embedded) and data
TODO=""
for m in $MODELS; do
  if $GCLOUD storage ls "$DEST/$m/DONE" >/dev/null 2>&1; then echo "$m: already embedded in $DEST/$m, skipping"; continue; fi
  [ -f "$W/models/$m/.fetched" ] || { rm -rf "$W/models/$m" && mkdir -p "$W/models/$m" \
    && $GCLOUD storage cp -q -r "gs://$BUCKET/models/$m/*" "$W/models/$m/" && touch "$W/models/$m/.fetched"; } \
    || { echo "cannot fetch model $m"; exit 15; }
  TODO="$TODO,$m"
done
TODO=${TODO#,}
if [ -z "$TODO" ]; then echo "nothing to embed"; touch "$W/finished"; exit 0; fi
for f in corpus.parquet queries.parquet manifest.json; do
  [ -s "$W/data/$f" ] || $GCLOUD storage cp -q "gs://$BUCKET/v2/$f" "$W/data/" || { echo "cannot fetch $f"; exit 15; }
done
"$W/venv/bin/python" - "$W/data" <<'EOF' || { echo "data checksum mismatch"; exit 16; }
import hashlib, json, os, sys
d = sys.argv[1]; man = {f["path"]: f["sha256"] for f in json.load(open(os.path.join(d, "manifest.json")))["files"]}
for rel in ("corpus.parquet", "queries.parquet"):
    h = hashlib.sha256(open(os.path.join(d, rel), "rb").read()).hexdigest()
    assert h == man[rel], (rel, h, man[rel]); print("sha256 ok", rel)
EOF

# ---------------------------------------------------------------- run
cd "$W/code" || exit 17
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=$W/hf PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# shellcheck disable=SC2086
timeout --signal=TERM "$TIMEOUT" "$W/venv/bin/python" -W ignore::FutureWarning embed.py --data "$W/data" --models-dir "$W/models" \
  --out "$W/out" --models "$TODO" --source-prefix "gs://$BUCKET/models" $ARGS
rc=$?
echo "embed.py exit $rc (0 = all embedded and checked, 4 = a dev check failed (still published, flagged in its manifest), 5 = a model failed)"
publish || exit $?
touch "$W/finished"
exit "$rc"
