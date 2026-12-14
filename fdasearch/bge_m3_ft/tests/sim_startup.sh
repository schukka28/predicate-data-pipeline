#!/bin/bash
# Run vm/startup.sh locally against a fake bucket (tests/fake_gcloud.py) and fake metadata.
# Usage: tests/sim_startup.sh SCRATCH_DIR V2_DATA_DIR MODE   (MODE = nogpu | cpu-tiny TINY_MODEL_DIR)
# nogpu    : real GPU checks -> must fail with rc 14, upload logs/status and delete the VM
# cpu-tiny : GPU checks replaced, runner on CPU with the tiny model and subsampled eval -> must publish and verify
set -uo pipefail
S=$1; DATA=$2; MODE=$3; TINY=${4:-}
HERE=$(cd "$(dirname "$0")/.." && pwd)
SIM=$S/sim_$MODE; rm -rf "$SIM"; mkdir -p "$SIM/gcs/bkt/v2/reference_results" "$SIM/bin"
cp "$DATA"/{corpus.parquet,queries.parquet,manifest.json} "$SIM/gcs/bkt/v2/"
cp "$DATA/reference_results/metrics.csv" "$SIM/gcs/bkt/v2/reference_results/"
# an object already at the default model prefix: startup.sh must not overwrite it and must publish elsewhere
mkdir -p "$SIM/gcs/bkt/models/bge-m3-ft" && echo existing > "$SIM/gcs/bkt/models/bge-m3-ft/keep.txt"
cat > "$SIM/bin/gcloud" <<EOF
#!/bin/bash
FAKE_GCS=$SIM/gcs exec python3 $HERE/tests/fake_gcloud.py "\$@"
EOF
ARGS="--max-len 64 --eval-lens 64,128 --epochs 2 --batch 32 --limit-train 256 --limit-eval 300 --encode-batch 256"
[ "$MODE" = "cpu-tiny" ] && ARGS="$ARGS --cpu --base-model $TINY"
cat > "$SIM/bin/md" <<EOF
#!/bin/bash
case "\$1" in
  name) echo bge-m3-ft-sim;; zone) echo projects/1/zones/us-central1-a;;
  attributes/bucket) echo bkt;; attributes/run-id) echo sim1;; attributes/runner-args) echo "$ARGS";;
  attributes/keep-vm) exit 1;; *) exit 1;;
esac
EOF
chmod +x "$SIM/bin/"*
# code as launch.sh uploads it
mkdir -p "$SIM/gcs/bkt/runs/bge-m3-ft/sim1/code"; cp "$HERE"/{runner.py,evallib.py,requirements.txt} "$SIM/gcs/bkt/runs/bge-m3-ft/sim1/code/"
export GCLOUD=$SIM/bin/gcloud CURL_MD=$SIM/bin/md NVIDIA_SMI=true WORKDIR=$SIM/work SHUTDOWN="echo would-shutdown"
if [ "$MODE" = "cpu-tiny" ]; then
  # the only test hooks: pretend the GPU checks pass (torch import check and runner --require-gpu)
  sed -e 's/assert torch.cuda.is_available(), .CUDA not available.; //' -e 's/torch.cuda.get_device_name(0)/0/' -e 's/ --require-gpu / /' \
      "$HERE/vm/startup.sh" > "$SIM/startup_test.sh"
else
  cp "$HERE/vm/startup.sh" "$SIM/startup_test.sh"
fi
# reuse the pip cache: the venv install is the real pinned requirements.txt
bash "$SIM/startup_test.sh"; rc=$?
echo "startup.sh exit $rc"
echo "--- tail of vm.log"; tail -25 "$SIM/work/vm.log"
echo "--- status.json in bucket"; cat "$SIM/gcs/bkt/runs/bge-m3-ft/sim1/status.json"
echo "--- delete called: $(cat "$SIM/gcs/_deleted" 2>/dev/null || echo NO)"
echo "--- bucket tree (models, results)"; (cd "$SIM/gcs/bkt" && find models results -type f 2>/dev/null | sort | head -40)
exit $rc
