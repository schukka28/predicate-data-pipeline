#!/bin/bash
# GCE startup script for the bge-m3 fine-tuning run (runs as root at every boot; launched by vm/launch.sh).
#
# 1. install the pinned environment, check the GPU, fetch the runner code and the v2 data (sha256 against manifest.json)
# 2. run runner.py (stages resume after a reboot), syncing logs and small outputs to gs://BUCKET/runs/bge-m3-ft/RUN/
# 3. on success, upload the model to gs://BUCKET/models/bge-m3-ft/ and results to gs://BUCKET/results/, never
#    overwriting an existing object (a different prefix is used if the default one is taken)
# 4. on every exit path: upload logs and status.json, then delete this VM (shut down if deletion fails)
#
# Metadata: bucket, run-id, runner-args, keep-vm (1 = do not delete, for debugging)
# For local tests, every external command can be overridden: GCLOUD, CURL_MD, NVIDIA_SMI, PYTHON3, WORKDIR, SHUTDOWN.
set -uo pipefail

GCLOUD=${GCLOUD:-gcloud}
NVIDIA_SMI=${NVIDIA_SMI:-nvidia-smi}
PYTHON3=${PYTHON3:-python3}
SHUTDOWN=${SHUTDOWN:-"shutdown -h now"}
W=${WORKDIR:-/opt/ftrun}
MDURL=http://metadata.google.internal/computeMetadata/v1/instance
md() { if [ -n "${CURL_MD:-}" ]; then $CURL_MD "$1"; else curl -sf -H "Metadata-Flavor: Google" "$MDURL/$1"; fi; }

mkdir -p "$W"
LOG=$W/vm.log
exec >>"$LOG" 2>&1
echo "===== boot $(date -u +%FT%TZ)"
NAME=$(md name); ZONE=$(md zone | awk -F/ '{print $NF}')
BUCKET=$(md attributes/bucket); RUN=$(md attributes/run-id); ARGS=$(md attributes/runner-args || true)
KEEP=$(md attributes/keep-vm || echo 0)
PREFIX=gs://$BUCKET/runs/bge-m3-ft/$RUN
echo "instance $NAME zone $ZONE bucket $BUCKET run $RUN args: $ARGS"
if [ -z "$BUCKET" ] || [ -z "$RUN" ] || [ -z "$NAME" ]; then echo "missing metadata"; exit 2; fi

push_logs() {
  $GCLOUD storage cp -q "$LOG" "$PREFIX/vm.log" >/dev/null 2>&1
  if [ -d "$W/out" ]; then
    # small files only: metrics, states, logs, selection, ranks (not embeddings, checkpoints or the packaged model)
    $GCLOUD storage rsync -q -r -x '^(emb|ckpt|top|package|smoke)/.*' "$W/out" "$PREFIX/out" >/dev/null 2>&1
  fi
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

# the pusher must not inherit the EXIT trap: killed, it would run finish() again (status.json rc 0, a second delete)
trap - EXIT
( while sleep 300; do push_logs; done ) & PUSHER=$!
trap finish EXIT

# ---------------------------------------------------------------- environment
$NVIDIA_SMI || { echo "no GPU visible"; exit 10; }
if [ ! -x "$W/venv/bin/python" ]; then
  $PYTHON3 -m venv "$W/venv" || { apt-get update -q && apt-get install -y -q python3-venv && $PYTHON3 -m venv "$W/venv"; } \
    || { echo "cannot create venv"; exit 11; }
fi
mkdir -p "$W/code" "$W/data"
$GCLOUD storage cp -q "$PREFIX/code/*" "$W/code/" || { echo "cannot fetch code"; exit 12; }
"$W/venv/bin/pip" install -q --upgrade pip
"$W/venv/bin/pip" install -q -r "$W/code/requirements.txt" || { echo "pip install failed"; exit 13; }
"$W/venv/bin/python" -c "import torch; assert torch.cuda.is_available(), 'CUDA not available'; print('torch', torch.__version__, torch.cuda.get_device_name(0))" \
  || { echo "torch cannot see the GPU"; exit 14; }

# ---------------------------------------------------------------- data, checked against the bundle manifest
for f in corpus.parquet queries.parquet manifest.json reference_results/metrics.csv; do
  [ -s "$W/data/$(basename $f)" ] || $GCLOUD storage cp -q "gs://$BUCKET/v2/$f" "$W/data/" || { echo "cannot fetch $f"; exit 15; }
done
"$W/venv/bin/python" - "$W/data" <<'EOF' || { echo "checksum mismatch"; exit 16; }
import hashlib, json, os, sys
d = sys.argv[1]; man = {f["path"]: f["sha256"] for f in json.load(open(os.path.join(d, "manifest.json")))["files"]}
for rel in ("corpus.parquet", "queries.parquet", "reference_results/metrics.csv"):
    h = hashlib.sha256(open(os.path.join(d, os.path.basename(rel)), "rb").read()).hexdigest()
    assert h == man[rel], (rel, h, man[rel]); print("sha256 ok", rel)
EOF

# ---------------------------------------------------------------- run
cd "$W/code" || exit 17
export HF_HOME=$W/hf PYTHONUNBUFFERED=1
# shellcheck disable=SC2086
timeout --signal=TERM 14h "$W/venv/bin/python" -W ignore::FutureWarning runner.py --data "$W/data" --ref-metrics "$W/data/metrics.csv" \
  --out "$W/out" --require-gpu $ARGS
rc=$?
echo "runner exit $rc"
[ "$rc" = "0" ] || exit "$rc"

# ---------------------------------------------------------------- publish, never overwriting
P=$W/out/package
[ -f "$P/model/model.safetensors" ] && [ -f "$P/results/ft_bge_m3_test.json" ] || { echo "package incomplete"; exit 18; }
MDEST=gs://$BUCKET/models/bge-m3-ft
if $GCLOUD storage ls "$MDEST/" >/dev/null 2>&1; then MDEST=gs://$BUCKET/models/bge-m3-ft-$RUN; fi
RDEST=gs://$BUCKET/results
if $GCLOUD storage ls "$RDEST/ft_bge_m3.json" >/dev/null 2>&1 || $GCLOUD storage ls "$RDEST/bge_m3_ft/" >/dev/null 2>&1; then
  RDEST=gs://$BUCKET/results/bge_m3_ft_$RUN
fi
$GCLOUD storage cp -q -r --no-clobber "$P/model/*" "$MDEST/" || { echo "model upload failed"; exit 19; }
$GCLOUD storage cp -q -r --no-clobber "$P/results/*" "$RDEST/" || { echo "results upload failed"; exit 20; }
# verify: every packaged file is in the bucket with the same size
"$W/venv/bin/python" - "$P" "$MDEST" "$RDEST" "$GCLOUD" <<'EOF' || { echo "upload verification failed"; exit 21; }
import os, subprocess, sys
pkg, mdest, rdest, gcloud = sys.argv[1:5]
def listing(prefix):
    out = subprocess.run([gcloud, "storage", "ls", "-l", "-r", prefix + "/**"], capture_output=True, text=True).stdout
    return {l.split()[-1][len(prefix) + 1:]: int(l.split()[0]) for l in out.splitlines() if l.strip() and l.split()[0].isdigit()}
for sub, dest in (("model", mdest), ("results", rdest)):
    have = listing(dest); root = os.path.join(pkg, sub); n = 0
    for dp, _, fs in os.walk(root):
        for f in fs:
            rel = os.path.relpath(os.path.join(dp, f), root); n += 1
            assert have.get(rel) == os.path.getsize(os.path.join(dp, f)), (dest, rel, have.get(rel))
    print("verified", n, "files in", dest)
EOF
PUBLISHED="$MDEST $RDEST"
echo "published model to $MDEST and results to $RDEST"
touch "$W/finished"
exit 0
