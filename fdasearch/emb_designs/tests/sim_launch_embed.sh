#!/bin/bash
# vm/launch_embed.sh against a fake bucket and a fake `gcloud` on PATH (tests/fake_gcloud.py): which models it picks,
# the code it uploads, the instance it asks for, zone retries, and its refusals. Usage: tests/sim_launch_embed.sh SCRATCH_DIR
set -uo pipefail
S=$1; HERE=$(cd "$(dirname "$0")/.." && pwd)
SIM=$S/simlaunch; rm -rf "$SIM"; mkdir -p "$SIM/bin"; B=$SIM/gcs/bkt
mkdir -p "$B/runs/emb-designs/staging/wheels" "$B/embeddings/splade-v2-distill-ft" "$B/models/notes"
touch "$B/runs/emb-designs/staging/wheels/requirements.txt" "$B/embeddings/splade-v2-distill-ft/DONE" "$B/models/notes/readme.txt"
for m in bge-base-primary-1ep nomic-li-ft splade-v2-distill-ft; do mkdir -p "$B/models/$m"; echo '[]' > "$B/models/$m/modules.json"; done
cat > "$SIM/bin/gcloud" <<G
#!/bin/bash
FAKE_GCS=$SIM/gcs exec python3 $HERE/tests/fake_gcloud.py "\$@"
G
chmod +x "$SIM/bin/gcloud"; export PATH=$SIM/bin:$PATH PROJECT=p BUCKET=bkt
fail=0; check() { if eval "$2"; then echo "  ok: $1"; else echo "  FAIL: $1"; fail=1; fi; }

echo "=== DRY_RUN"; out=$(DRY_RUN=1 RUN=r0 bash "$HERE/vm/launch_embed.sh" 2>&1); echo "$out"
check "picks bge and nomic only" "grep -q 'embedding \[bge-base-primary-1ep nomic-li-ft\]' <<<\"\$out\""
check "nothing uploaded or created" "[ ! -e $B/runs/embed/r0 ] && [ ! -e $SIM/gcs/_created ]"

echo "=== launch, the first two zones out of capacity"
out=$(FAKE_CREATE_FAIL=2 RUN=r1 bash "$HERE/vm/launch_embed.sh" 2>&1); rc=$?; echo "$out"
check "exit 0 after two stockouts" "[ $rc = 0 ] && [ \"\$(cat $SIM/gcs/_create_attempts)\" = 3 ] && grep -q 'started embed-r1 in us-central1-c' <<<\"\$out\""
C=$SIM/gcs/_created
check "code uploaded" "ls $B/runs/embed/r1/code/ | tr '\n' ' ' | grep -q 'code_sha256.txt designs.py embed.py embed_args.txt evallib.py git_commit.txt requirements.txt'"
check "code hashes match" "(cd $B/runs/embed/r1/code && sha256sum --quiet -c code_sha256.txt)"
check "embed args file" "[ \"\$(cat $B/runs/embed/r1/code/embed_args.txt)\" = '--expect bge-base-primary-1ep=0.7457' ]"
check "metadata" "grep -qx 'bucket=bkt,run-id=r1,models=bge-base-primary-1ep nomic-li-ft,device=gpu,timeout=3h' $C"
check "startup script and args from files" "grep -qx 'startup-script=$HERE/vm/embed_startup.sh,embed-args=.*/embed_args.txt' $C"
check "L4 machine, no address, self-deleting, 4 h cap" "grep -qx g2-standard-8 $C && grep -qx -- --no-address $C && grep -qx 4h $C && grep -qx DELETE $C && grep -qx TERMINATE $C"

echo "=== refusals"
out=$(RUN=r1 bash "$HERE/vm/launch_embed.sh" 2>&1); rc=$?
check "an existing run prefix is refused" "[ $rc = 1 ] && grep -q 'exists; choose another RUN' <<<\"\$out\""
out=$(DEVICE=cpu RUN=r2 bash "$HERE/vm/launch_embed.sh" 2>&1); rc=$?
check "DEVICE=cpu on a G2 machine is refused" "[ $rc = 1 ] && [ ! -e $B/runs/embed/r2 ]"
out=$(MODELS="splade-v2-distill-ft" RUN=r3 bash "$HERE/vm/launch_embed.sh" 2>&1); rc=$?
check "nothing to embed: exit 0, nothing uploaded" "[ $rc = 0 ] && grep -q 'nothing to embed' <<<\"\$out\" && [ ! -e $B/runs/embed/r3 ]"
rm -f "$SIM/gcs/_create_attempts"
out=$(FAKE_CREATE_FAIL=99 RETRY_MINUTES=0 RUN=r4 bash "$HERE/vm/launch_embed.sh" 2>&1); rc=$?
check "no capacity: exit 1 after one round" "[ $rc = 1 ] && [ \"\$(cat $SIM/gcs/_create_attempts)\" = 3 ]"
[ $fail = 0 ] && echo "LAUNCH TESTS PASSED" || echo "LAUNCH TESTS FAILED"
exit $fail
