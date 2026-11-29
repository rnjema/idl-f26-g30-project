#!/bin/bash
# X0 A/A noise-floor driver (L1, cell A, seeds 0..5) on the pinned spot type.
#
# Sequential by design: the approved G/VT spot quota is 8 vCPUs = one
# g5.2xlarge at a time. Idempotent: seeds whose DONE marker already exists in
# S3 are skipped, so the driver can be restarted after a local interruption.
#
# Usage: scripts/aws/run_x0_aa.sh <lr_mult> [run_prefix] [epochs] [prereg_id]
#   defaults: run_prefix=x0-l1-A  epochs=12  prereg_id=prereg_X0_L1
#   X0b re-floor: run_x0_aa.sh 1.0 x0b-l1-A 6 prereg_X0b_L1
#
# Prereqs: AWS SSO session for profile `iwild` (boto3 needs the classic
# `aws sso login --profile iwild` cache), HEAD staged via `launch.py
# stage-code`, and the lr freeze recorded in the prereg.
set -u

PY=.venv/bin/python
LR=${1:?usage: run_x0_aa.sh <lr_mult> [run_prefix] [epochs] [prereg_id]}
PREFIX=${2:-x0-l1-A}
EPOCHS=${3:-12}
PREREG=${4:-prereg_X0_L1}
PINNED=g5.2xlarge
BUCKET=iwild-g30-908768512508
export AWS_PROFILE=iwild

for seed in 0 1 2 3 4 5; do
  rid="${PREFIX}-s${seed}"

  if aws s3 ls "s3://$BUCKET/runs/$rid/DONE" >/dev/null 2>&1; then
    echo "[driver] $rid already DONE - skipping"
    continue
  fi

  # one 2xlarge live at a time; status prints one i-* line per live instance
  while [ "$("$PY" scripts/aws/launch.py status 2>/dev/null | grep -c '^i-')" -ge 1 ]; do
    echo "[driver] waiting for live instance to clear before $rid..."
    sleep 120
  done

  echo "[driver] launching $rid (seed $seed, lr-mult $LR, epochs $EPOCHS) at $(date -u)"
  "$PY" scripts/aws/launch.py launch --run-id "$rid" --types "$PINNED" \
    --max-minutes 300 --max-restarts 5 \
    --cmd "python iwild/modeling/cell_train.py --lane L1 --cell A --seed $seed --resolution 448 --workers 8 --epochs $EPOCHS --lr-mult $LR --prereg $PREREG"
  rc=$?
  if [ $rc -ne 0 ]; then
    echo "[driver] FAIL: $rid launcher exited rc=$rc - inspect 'launch.py state $rid'"
    exit $rc
  fi

  mkdir -p "reports/aws/$rid" "reports/ascollab/results/$rid"
  aws s3 sync "s3://$BUCKET/runs/$rid/reports" "reports/aws/$rid" --quiet || true
  aws s3 sync "s3://$BUCKET/runs/$rid/models/loop/L1/A/s${seed}" \
    "reports/ascollab/results/$rid" --exclude 'epoch_ckpt/*' --quiet || true
  echo "[driver] $rid complete at $(date -u)"
done

echo "[driver] all 6 A/A seeds complete"
