#!/bin/bash
# GCE startup script for the three-design run (runs as root at every boot; launched by vm/launch.sh).
#
# The project forbids external IPs, so the VM has no internet: it reaches only Google APIs (Private Google Access on
# the us-central1 subnet). Everything comes from the bucket:
#   gs://BUCKET/runs/emb-designs/staging/wheels/   pinned Python wheels (cp312, manylinux x86_64) + requirements.txt
#   gs://BUCKET/runs/emb-designs/staging/models/   the three base models as plain directories + MANIFEST.sha256
#   gs://BUCKET/runs/emb-designs/RUN/code/         this run's code (uploaded by launch.sh)
#   gs://BUCKET/v2/                                the data bundle (sha256 checked against v2/manifest.json)
#
# 1. venv from the wheelhouse, GPU check, models and data checked against their manifests
# 2. runner.py (stages resume after a reboot); logs and small outputs synced to gs://BUCKET/runs/emb-designs/RUN/ every
#    5 min, and each design's package copied there as soon as it is complete (so a lost VM loses no finished design)
# 3. every complete design is published, never overwriting: models/<name>/ (or <name>-RUN) and results/emb_designs/
#    (or results/emb_designs_RUN/); the top-level results/ft_<design>.json files only where none exists yet
# 4. on every exit path: upload logs and status.json, then delete this VM (shut down if deletion fails)
#
# Metadata: bucket, run-id, runner-args, import-models (optional), keep-vm (1 = do not delete, for debugging)
# For local tests every external command can be overridden: GCLOUD, CURL_MD, NVIDIA_SMI, PYTHON3, WORKDIR, SHUTDOWN.
set -uo pipefail

GCLOUD=${GCLOUD:-gcloud}
NVIDIA_SMI=${NVIDIA_SMI:-nvidia-smi}
PYTHON3=${PYTHON3:-/usr/bin/python3}
SHUTDOWN=${SHUTDOWN:-"shutdown -h now"}
W=${WORKDIR:-/opt/embrun}
MDURL=http://metadata.google.internal/computeMetadata/v1/instance
md() { if [ -n "${CURL_MD:-}" ]; then $CURL_MD "$1"; else curl -sf -H "Metadata-Flavor: Google" "$MDURL/$1"; fi; }

mkdir -p "$W"
LOG=$W/vm.log
exec >>"$LOG" 2>&1
echo "===== boot $(date -u +%FT%TZ)"
NAME=$(md name); ZONE=$(md zone | awk -F/ '{print $NF}')
BUCKET=$(md attributes/bucket); RUN=$(md attributes/run-id); ARGS=$(md attributes/runner-args || true)
KEEP=$(md attributes/keep-vm || echo 0)
IMPORTS=$(md attributes/import-models || true)   # space-separated gs:// model folders published by an earlier run
STAGE=gs://$BUCKET/runs/emb-designs/staging
PREFIX=gs://$BUCKET/runs/emb-designs/$RUN
echo "instance $NAME zone $ZONE bucket $BUCKET run $RUN args: $ARGS"
if [ -z "$BUCKET" ] || [ -z "$RUN" ] || [ -z "$NAME" ]; then echo "missing metadata"; exit 2; fi

push_logs() {
  $GCLOUD storage cp -q "$LOG" "$PREFIX/vm.log" >/dev/null 2>&1
  if [ -d "$W/out" ]; then
    # small files only (metrics, states, logs, selections, ranks), then every complete package
    $GCLOUD storage rsync -q -r -x '^(emb|ckpt|top|package|smoke)/.*' "$W/out" "$PREFIX/out" >/dev/null 2>&1
    for p in "$W"/out/package/*/; do
      [ -f "$p/DONE" ] && [ ! -f "$p/.pushed" ] && $GCLOUD storage rsync -q -r "$p" "$PREFIX/package/$(basename "$p")" >/dev/null 2>&1 \
        && touch "$p/.pushed"
    done
  fi
}

PUBLISHED=""
publish() {
  # every complete design package and the report, never overwriting an existing object
  local P=$W/out/package RDEST=gs://$BUCKET/results/emb_designs TOP
  [ -d "$P" ] || return 0
  if $GCLOUD storage ls "$RDEST/" >/dev/null 2>&1; then RDEST=gs://$BUCKET/results/emb_designs_$RUN; fi
  for p in "$P"/*/; do
    local d; d=$(basename "$p")
    [ -f "$p/DONE" ] || continue
    if [ -d "$p/model" ]; then
      local MDEST; MDEST=gs://$BUCKET/models/$(cat "$p/NAME")
      if $GCLOUD storage ls "$MDEST/" >/dev/null 2>&1; then MDEST=$MDEST-$RUN; fi
      $GCLOUD storage cp -q -r --no-clobber "$p/model/*" "$MDEST/" || { echo "model upload failed for $d"; return 19; }
      verify "$p/model" "$MDEST" || return 21
      PUBLISHED="$PUBLISHED $MDEST"
      TOP=1   # per design: its top-level results/ files only if none of them exists yet
      for f in "$p"/results/{ft,zeroshot}_*.json; do
        if $GCLOUD storage ls "gs://$BUCKET/results/$(basename "$f")" >/dev/null 2>&1; then TOP=0; fi
      done
      if [ "$TOP" = "1" ]; then $GCLOUD storage cp -q --no-clobber "$p"/results/{ft,zeroshot}_*.json "gs://$BUCKET/results/"; fi
      $GCLOUD storage cp -q -r --no-clobber "$p/results/*" "$RDEST/$d/" || { echo "results upload failed for $d"; return 20; }
      verify "$p/results" "$RDEST/$d" || return 21
    else
      $GCLOUD storage cp -q -r --no-clobber "$p*" "$RDEST/" || { echo "report upload failed"; return 20; }
    fi
  done
  PUBLISHED="$PUBLISHED $RDEST"
  echo "published:$PUBLISHED"
}

verify() {  # every local file is in the bucket with the same size
  "$W/venv/bin/python" - "$1" "$2" "$GCLOUD" <<'EOF' || { echo "upload verification failed for $2"; return 1; }
import os, subprocess, sys
root, dest, gcloud = sys.argv[1:4]
out = subprocess.run([gcloud, "storage", "ls", "-l", "-r", dest + "/**"], capture_output=True, text=True).stdout
have = {l.split()[-1][len(dest) + 1:]: int(l.split()[0]) for l in out.splitlines() if l.strip() and l.split()[0].isdigit()}
n = 0
for dp, _, fs in os.walk(root):
    for f in fs:
        rel = os.path.relpath(os.path.join(dp, f), root); n += 1
        assert have.get(rel) == os.path.getsize(os.path.join(dp, f)), (dest, rel, have.get(rel))
print("verified", n, "files in", dest)
EOF
}

finish() {
  rc=$?
  trap - EXIT
  [ -n "${PUSHER:-}" ] && kill "$PUSHER" 2>/dev/null
  echo "===== finish rc=$rc $(date -u +%FT%TZ)"
  printf '{"rc": %s, "time": "%s", "instance": "%s", "boot": %s, "published": "%s"}\n' \
    "$rc" "$(date -u +%FT%TZ)" "$NAME" "${BOOT:-0}" "${PUBLISHED:-}" > "$W/status.json"
  push_logs
  $GCLOUD storage cp -q "$W/status.json" "$PREFIX/status.json"
  if [ "$KEEP" = "1" ]; then echo "keep-vm=1: leaving the VM running"; return; fi
  $GCLOUD compute instances delete "$NAME" --zone "$ZONE" --quiet || $SHUTDOWN
}
trap finish EXIT

BOOT=$(( $(cat "$W/boots" 2>/dev/null || echo 0) + 1 )); echo "$BOOT" > "$W/boots"
if [ "$BOOT" -gt 3 ]; then echo "booted $BOOT times: giving up"; exit 9; fi
if [ -f "$W/finished" ]; then echo "already finished earlier"; exit 0; fi

# the pusher must not inherit the EXIT trap: killed, it would run finish() again (status.json rc 0, a second delete).
# Cleared around the fork, not inside the subshell, which can be killed before its first command runs.
trap - EXIT
( while sleep 300; do push_logs; done ) & PUSHER=$!
trap finish EXIT

# ---------------------------------------------------------------- environment (offline: wheels from the bucket)
$NVIDIA_SMI || { echo "no GPU visible"; exit 10; }
mkdir -p "$W/code" "$W/data" "$W/wheels" "$W/models"
$GCLOUD storage cp -q "$PREFIX/code/*" "$W/code/" || { echo "cannot fetch code"; exit 12; }
[ -f "$W/wheels/requirements.txt" ] || $GCLOUD storage cp -q -r "$STAGE/wheels/*" "$W/wheels/" || { echo "cannot fetch wheels"; exit 12; }
if [ ! -x "$W/venv/bin/pip" ]; then
  rm -rf "$W/venv"
  $PYTHON3 -m venv "$W/venv" 2>/dev/null || { rm -rf "$W/venv" && $PYTHON3 -m venv --without-pip "$W/venv" && \
    "$W/venv/bin/python" "$(ls "$W"/wheels/pip-*.whl | head -1)/pip" install -q --no-index --find-links "$W/wheels" pip; } \
    || { echo "cannot create venv"; exit 11; }
fi
"$W/venv/bin/pip" install -q --no-index --find-links "$W/wheels" -r "$W/code/requirements.txt" || { echo "pip install failed"; exit 13; }
"$W/venv/bin/python" -c "import torch; assert torch.cuda.is_available(), 'CUDA not available'; print('torch', torch.__version__, torch.cuda.get_device_name(0))" \
  || { echo "torch cannot see the GPU"; exit 14; }

# ---------------------------------------------------------------- models and data, checked against their manifests
if [ ! -f "$W/models/.verified" ]; then
  $GCLOUD storage cp -q -r "$STAGE/models/*" "$W/models/" || { echo "cannot fetch models"; exit 15; }
  (cd "$W/models" && sha256sum --quiet -c MANIFEST.sha256) || { echo "model checksum mismatch"; exit 16; }
  touch "$W/models/.verified"; echo "models verified"
fi
if [ -n "$IMPORTS" ]; then   # re-scored for the ensemble; runner.py checks they reproduce their recorded dev numbers
  for m in $IMPORTS; do
    b=$(basename "$m")
    [ -f "$W/import/$b/train_config.json" ] || { mkdir -p "$W/import/$b" && $GCLOUD storage cp -q -r "$m/*" "$W/import/$b/"; } || { echo "cannot fetch $m"; exit 15; }
  done
  ARGS="$ARGS --import-dir $W/import"
fi
for f in corpus.parquet queries.parquet manifest.json reference_results/metrics.csv; do
  [ -s "$W/data/$(basename $f)" ] || $GCLOUD storage cp -q "gs://$BUCKET/v2/$f" "$W/data/" || { echo "cannot fetch $f"; exit 15; }
done
"$W/venv/bin/python" - "$W/data" <<'EOF' || { echo "data checksum mismatch"; exit 16; }
import hashlib, json, os, sys
d = sys.argv[1]; man = {f["path"]: f["sha256"] for f in json.load(open(os.path.join(d, "manifest.json")))["files"]}
for rel in ("corpus.parquet", "queries.parquet", "reference_results/metrics.csv"):
    h = hashlib.sha256(open(os.path.join(d, os.path.basename(rel)), "rb").read()).hexdigest()
    assert h == man[rel], (rel, h, man[rel]); print("sha256 ok", rel)
EOF

# ---------------------------------------------------------------- run
cd "$W/code" || exit 17
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=$W/hf PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# shellcheck disable=SC2086
timeout --signal=TERM 23h "$W/venv/bin/python" -W ignore::FutureWarning runner.py --data "$W/data" --ref-metrics "$W/data/metrics.csv" \
  --models-dir "$W/models" --out "$W/out" --require-gpu $ARGS
rc=$?
echo "runner exit $rc (0 = every design tested, 5 = some design failed or was skipped, 3 = data gate failed)"
push_logs
publish || exit $?
touch "$W/finished"
exit "$rc"
