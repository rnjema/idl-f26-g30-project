#!/bin/bash
# EC2 user-data for one iWildCam training job on a spot GPU instance.
#
# Rendered by scripts/aws/launch.py: every double-underscore token below is substituted
# before launch. Runs as root on the "Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 24.04)".
#
# Lifecycle: hard wall-clock cap -> tools -> code + data + previous checkpoints from S3 ->
# Python env (same pins as the Modal image) -> run the job command -> periodic and
# on-interruption sync of the run directory to S3 -> marker file -> self-terminate.
#
# Markers written to s3://BUCKET/runs/RUN_ID/ (the launcher reads them):
#   DONE         the command exited 0
#   FAILED       the command exited non-zero (code bug, OOM, ...): do not relaunch
#   INTERRUPTED  a spot interruption notice arrived: relaunch the same RUN_ID to resume
#   TIMEOUT      the --max-minutes cap fired: inspect before relaunching
set -euo pipefail

BUCKET="__BUCKET__"
REGION="__REGION__"
RUN_ID="__RUN_ID__"
CODE_KEY="__CODE_KEY__"
MAX_MINUTES="__MAX_MINUTES__"
TORCH_PINS="__TORCH_PINS__"
TORCH_INDEX="__TORCH_INDEX__"

LOG=/var/log/iwild-bootstrap.log
exec > >(tee -a "$LOG") 2>&1
echo "[iwild] bootstrap start $(date -Is) run=$RUN_ID code=$CODE_KEY"

export HOME=/root
export AWS_REGION="$REGION" AWS_DEFAULT_REGION="$REGION"

# Local NVMe instance store (auto-mounted by the DLAMI); fall back to the root volume.
NVME=/opt/dlami/nvme
if ! mountpoint -q "$NVME"; then
  NVME=/opt/iwild-scratch
fi
RUN_DIR="$NVME/runs/$RUN_ID"
S3_RUN="s3://$BUCKET/runs/$RUN_ID"

export IWILD_DATA_DIR="$NVME/data"
export IWILD_MODELS_DIR="$RUN_DIR/models"
export IWILD_REPORTS_DIR="$RUN_DIR/reports"
export IWILD_S3_BUCKET="$BUCKET"
export IWILD_S3_RUN="$S3_RUN"
export IWILD_RUN_ID="$RUN_ID"
export UV_CACHE_DIR="$NVME/uv-cache"
export TOKENIZERS_PARALLELISM=false
mkdir -p "$IWILD_DATA_DIR" "$IWILD_MODELS_DIR" "$IWILD_REPORTS_DIR" /opt/iwild/code

# ---- hard wall-clock cap (the instance terminates itself on shutdown) ----------------
( sleep $((MAX_MINUTES * 60)); touch "$RUN_DIR/TIMEOUT"; shutdown -h now ) &
shutdown -h +$((MAX_MINUTES + 15)) || true   # belt and braces if the subshell dies

sync_up() {
  cp -f "$LOG" "$RUN_DIR/bootstrap.log" 2>/dev/null || true
  # Shared weights (zeroshot head, open_clip hub cache) are not copied back per run.
  # *.tmp/*.part: the trainer writes checkpoints atomically (last.pt.tmp -> os.replace,
  # runbook Phase H); never upload the in-flight temp half of a checkpoint.
  s5cmd sync --exclude "*/zeroshot/*" --exclude "*/hub/*" \
    --exclude "*.tmp" --exclude "*.part" "$RUN_DIR/" "$S3_RUN/"
}

finish() {
  rc=$?
  set +e
  if [ "$rc" -eq 0 ]; then
    date -Is > "$RUN_DIR/DONE"
  elif [ -f "$RUN_DIR/INTERRUPTED" ] || [ -f "$RUN_DIR/TIMEOUT" ]; then
    :
  else
    echo "exit $rc at $(date -Is)" > "$RUN_DIR/FAILED"
  fi
  if command -v s5cmd >/dev/null; then
    sync_up
  fi
  echo "[iwild] bootstrap end $(date -Is) rc=$rc"
  shutdown -h now
}
trap 'exit 143' TERM INT
trap finish EXIT

# ---- tools ---------------------------------------------------------------------------
curl -LsSf https://astral.sh/uv/install.sh \
  | env UV_INSTALL_DIR=/usr/local/bin UV_NO_MODIFY_PATH=1 sh
curl -fsSL https://github.com/peak/s5cmd/releases/download/v2.3.0/s5cmd_2.3.0_Linux-64bit.tar.gz \
  | tar xz -C /usr/local/bin s5cmd

# ---- record which machine this attempt ran on (feeds the compute ledger) -------------
TOKEN=$(curl -s -X PUT http://169.254.169.254/latest/api/token \
  -H "X-aws-ec2-metadata-token-ttl-seconds: 21600")
md() { curl -s -H "X-aws-ec2-metadata-token: $TOKEN" "http://169.254.169.254/latest/meta-data/$1"; }

# ---- previous attempts of this run (checkpoints, logs); clear stale markers ----------
s5cmd cp "$S3_RUN/*" "$RUN_DIR/" || echo "[iwild] no previous state for $RUN_ID"
rm -f "$RUN_DIR/DONE" "$RUN_DIR/FAILED" "$RUN_DIR/INTERRUPTED" "$RUN_DIR/TIMEOUT"
for m in DONE FAILED INTERRUPTED TIMEOUT; do s5cmd rm "$S3_RUN/$m" >/dev/null 2>&1 || true; done
echo "$(date -Is) $(md instance-id) $(md instance-type) $(md placement/availability-zone)" \
  >> "$RUN_DIR/attempts.txt"

# ---- code ----------------------------------------------------------------------------
s5cmd cp "s3://$BUCKET/$CODE_KEY" /opt/iwild/code.tgz
tar xzf /opt/iwild/code.tgz -C /opt/iwild/code

# ---- data: tar shards -> NVMe (restores the data/ layout under IWILD_DATA_DIR) -------
mkdir -p "$NVME/shards"
s5cmd --numworkers 64 cp "s3://$BUCKET/data/shards/*" "$NVME/shards/" || {
  echo "[iwild] no data shards at s3://$BUCKET/data/shards/; run: python scripts/aws/launch.py ingest"
  exit 1
}
find "$NVME/shards" -name "*.tar" -print0 | xargs -0 -P 8 -I{} tar xf {} -C "$IWILD_DATA_DIR"
rm -rf "$NVME/shards"
s5cmd cp "s3://$BUCKET/models/shared/*" "$IWILD_MODELS_DIR/" || echo "[iwild] no shared models"

# ---- protocol artifacts: slab manifest + preregistrations (committed in the repo) ----
mkdir -p "$IWILD_DATA_DIR/interim/loop" "$IWILD_REPORTS_DIR/ascollab/prereg"
cp -n /opt/iwild/code/data/interim/loop/slabs.json "$IWILD_DATA_DIR/interim/loop/" \
  || echo "[iwild] WARNING: slabs.json missing from code tarball"
cp -n /opt/iwild/code/reports/ascollab/prereg/*.json "$IWILD_REPORTS_DIR/ascollab/prereg/" \
  2>/dev/null || echo "[iwild] no prereg JSONs in code tarball"

# ---- secrets (W&B) from SSM Parameter Store ------------------------------------------
param() {
  aws ssm get-parameter --name "$1" --with-decryption --query Parameter.Value --output text \
    2>/dev/null || true
}
WANDB_API_KEY="$(param /iwild/wandb_api_key)"
WANDB_PROJECT="$(param /iwild/wandb_project)"
WANDB_ENTITY="$(param /iwild/wandb_entity)"
[ -n "$WANDB_API_KEY" ] && export WANDB_API_KEY || echo "[iwild] no W&B key; W&B disabled"
[ -n "$WANDB_PROJECT" ] && export WANDB_PROJECT
[ -n "$WANDB_ENTITY" ] && export WANDB_ENTITY

# ---- Python env: same pins as scripts/modal_autoft.py's image -------------------------
cd /opt/iwild/code
uv venv --python 3.12 .venv
# shellcheck disable=SC1091
. .venv/bin/activate
# shellcheck disable=SC2086
uv pip install $TORCH_PINS --index-url "$TORCH_INDEX"
uv pip install -r requirements-modal.txt
uv pip install -e .
if nvidia-smi -L >/dev/null 2>&1; then
  nvidia-smi
  python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
else
  echo "[iwild] no GPU on this instance; continuing as a CPU job (training cmds will fail by design)"
fi

# ---- background: periodic sync and spot-interruption watcher -------------------------
( while true; do sleep 300; sync_up || true; done ) &
(
  while true; do
    T=$(curl -s -X PUT http://169.254.169.254/latest/api/token \
      -H "X-aws-ec2-metadata-token-ttl-seconds: 300" || true)
    if curl -sf -H "X-aws-ec2-metadata-token: $T" \
      http://169.254.169.254/latest/meta-data/spot/instance-action >/dev/null; then
      echo "[iwild] spot interruption notice $(date -Is)"
      touch "$RUN_DIR/INTERRUPTED"
      sync_up || true
      break
    fi
    sleep 5
  done
) &

# ---- the job -------------------------------------------------------------------------
cat > /opt/iwild/cmd.sh <<'IWILD_CMD_EOF'
__CMD__
IWILD_CMD_EOF
echo "[iwild] running: $(cat /opt/iwild/cmd.sh)"
bash -e -o pipefail /opt/iwild/cmd.sh &
wait $!
