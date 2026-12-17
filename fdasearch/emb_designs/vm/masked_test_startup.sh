#!/bin/bash
# GCE startup script for masked_test_eval.py; launched by vm/launch_masked_test.sh. Same offline setup as
# vm/embed_startup.sh: no external IP, wheels from the staging folder, everything else from the bucket.
#
#   gs://BUCKET/runs/emb-designs/staging/wheels/      pinned wheels (shared with the training runs)
#   gs://BUCKET/runs/masked-test/RUN/code/             masked_test_eval.py and its modules (incl. leakage.py, knumbers.py)
#   gs://BUCKET/v2/                                    corpus, queries (sha256 checked), queries_masked.parquet
#   gs://BUCKET/models/<name>/, embeddings/<name>/     the three fine-tuned models and their saved vectors
#   APPLICANTS (metadata `applicants`)                 openFDA device-510k.json.zip, for the different-company subset
#
# Results go to gs://BUCKET/runs/masked-test/RUN/out/ (never overwriting); on every exit path the log and status.json
# are uploaded and the VM deletes itself. Metadata: bucket, run-id, applicants, timeout (default 2h), keep-vm.
set -uo pipefail

GCLOUD=${GCLOUD:-gcloud}
W=${WORKDIR:-/opt/mtjob}
MDURL=http://metadata.google.internal/computeMetadata/v1/instance
md() { curl -sf -H "Metadata-Flavor: Google" "$MDURL/$1"; }

mkdir -p "$W"
LOG=$W/vm.log
exec >>"$LOG" 2>&1
echo "===== boot $(date -u +%FT%TZ)"
NAME=$(md name); ZONE=$(md zone | awk -F/ '{print $NF}')
BUCKET=$(md attributes/bucket); RUN=$(md attributes/run-id); APPL=$(md attributes/applicants || true)
TIMEOUT=$(md attributes/timeout || echo 2h); KEEP=$(md attributes/keep-vm || echo 0)
STAGE=gs://$BUCKET/runs/emb-designs/staging
PREFIX=gs://$BUCKET/runs/masked-test/$RUN
MODELS="f2llm-v2-0.6b-ft splade-v2-distill-ft embeddinggemma-300m-510k-ft"
echo "instance $NAME zone $ZONE bucket $BUCKET run $RUN applicants $APPL timeout $TIMEOUT"
if [ -z "$BUCKET" ] || [ -z "$RUN" ] || [ -z "$NAME" ] || [ -z "$APPL" ]; then echo "missing metadata"; exit 2; fi

push_logs() { $GCLOUD storage cp -q "$LOG" "$PREFIX/vm.log" >/dev/null 2>&1; }

# shellcheck disable=SC2329   # invoked by the EXIT trap
finish() {
  rc=$?
  trap - EXIT
  [ -n "${PUSHER:-}" ] && kill "$PUSHER" 2>/dev/null
  echo "===== finish rc=$rc $(date -u +%FT%TZ)"
  if [ -d "$W/out" ]; then $GCLOUD storage cp -q --no-clobber -r "$W/out/*" "$PREFIX/out/" || echo "result upload failed"; fi
  printf '{"rc": %s, "time": "%s", "instance": "%s", "boot": %s}\n' "$rc" "$(date -u +%FT%TZ)" "$NAME" "${BOOT:-0}" > "$W/status.json"
  $GCLOUD storage cp -q "$W/status.json" "$PREFIX/status.json"
  push_logs
  if [ "$KEEP" = "1" ]; then echo "keep-vm=1: leaving the VM running"; return; fi
  $GCLOUD compute instances delete "$NAME" --zone "$ZONE" --quiet || shutdown -h now
}
trap finish EXIT

BOOT=$(( $(cat "$W/boots" 2>/dev/null || echo 0) + 1 )); echo "$BOOT" > "$W/boots"
if [ "$BOOT" -gt 2 ]; then echo "booted $BOOT times: giving up"; exit 9; fi
trap - EXIT
( while sleep 300; do push_logs; done ) & PUSHER=$!
trap finish EXIT

# ---------------------------------------------------------------- environment (offline: wheels from the bucket)
nvidia-smi || { echo "no GPU visible"; exit 10; }
free -g; nproc
mkdir -p "$W/code" "$W/data" "$W/wheels" "$W/models" "$W/emb" "$W/out"
$GCLOUD storage cp -q -r "$PREFIX/code/*" "$W/code/" || { echo "cannot fetch code"; exit 12; }
$GCLOUD storage cp -q -r "$STAGE/wheels/*" "$W/wheels/" || { echo "cannot fetch wheels"; exit 12; }
python3 -m venv "$W/venv" 2>/dev/null || { rm -rf "$W/venv" && python3 -m venv --without-pip "$W/venv" && \
  "$W/venv/bin/python" "$(ls "$W"/wheels/pip-*.whl | head -1)/pip" install -q --no-index --find-links "$W/wheels" pip; } \
  || { echo "cannot create venv"; exit 11; }
"$W/venv/bin/pip" install -q --no-index --find-links "$W/wheels" -r "$W/code/requirements.txt" || { echo "pip install failed"; exit 13; }
"$W/venv/bin/python" -c "import torch; assert torch.cuda.is_available(); print('torch', torch.__version__, torch.cuda.get_device_name(0))" \
  || { echo "torch cannot see the GPU"; exit 14; }

# ---------------------------------------------------------------- data, models, saved vectors
for f in corpus.parquet queries.parquet manifest.json queries_masked.parquet; do
  $GCLOUD storage cp -q "gs://$BUCKET/v2/$f" "$W/data/" || { echo "cannot fetch $f"; exit 15; }
done
$GCLOUD storage cp -q "$APPL" "$W/data/device-510k.json.zip" || { echo "cannot fetch $APPL"; exit 15; }
"$W/venv/bin/python" - "$W/data" <<'EOF' || { echo "data checksum mismatch"; exit 16; }
import hashlib, json, os, sys
d = sys.argv[1]; man = {f["path"]: f["sha256"] for f in json.load(open(os.path.join(d, "manifest.json")))["files"]}
for rel in ("corpus.parquet", "queries.parquet"):
    h = hashlib.sha256(open(os.path.join(d, rel), "rb").read()).hexdigest()
    assert h == man[rel], (rel, h, man[rel]); print("sha256 ok", rel)
EOF
for m in $MODELS; do
  mkdir -p "$W/models/$m" "$W/emb/$m"
  SRC=gs://$BUCKET/models/$m
  # EmbeddingGemma-ft's model files sit in final/ (its embeddings manifest's `source`)
  if $GCLOUD storage ls "$SRC/final/modules.json" >/dev/null 2>&1; then SRC=$SRC/final; fi
  $GCLOUD storage cp -q -r "$SRC/*" "$W/models/$m/" || { echo "cannot fetch model $m"; exit 15; }
  $GCLOUD storage cp -q -r "gs://$BUCKET/embeddings/$m/*" "$W/emb/$m/" || { echo "cannot fetch embeddings $m"; exit 15; }
  [ -f "$W/emb/$m/DONE" ] || { echo "embeddings $m incomplete (no DONE)"; exit 15; }
done
du -sh "$W"/models/* "$W"/emb/* "$W"/data/*

# ---------------------------------------------------------------- run
cd "$W/code" || exit 17
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=$W/hf PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
timeout --signal=TERM "$TIMEOUT" "$W/venv/bin/python" -W ignore::FutureWarning masked_test_eval.py \
  --data "$W/data" --emb "$W/emb" --models "$W/models" --out "$W/out" --device cuda \
  --tfidf-cache "$W/tfidf.pkl" --split dev && timeout --signal=TERM "$TIMEOUT" "$W/venv/bin/python" -W ignore::FutureWarning masked_test_eval.py \
  --data "$W/data" --emb "$W/emb" --models "$W/models" --out "$W/out" --device cuda --tfidf-cache "$W/tfidf.pkl" --split test
rc=$?
echo "masked_test_eval.py exit $rc"
exit "$rc"
