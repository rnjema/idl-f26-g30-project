#!/bin/bash
# X2b-crop-L2 driver: ViT-B/16 (L2) crop-as-augmentation vs full-frame, 3 seeds each at the
# 6-epoch proxy, sequential on the pinned spot type (one 2xlarge at a time under the 8-vCPU
# quota). Interleaved per seed (full, crop, full, crop, ...) so a partial fleet still yields
# paired reads. Idempotent: run-ids whose DONE marker exists in S3 are skipped.
#
# Usage: scripts/aws/run_x2b_crop_l2.sh <lr_mult> [epochs] [prereg_id]
#   defaults: epochs=6  prereg_id=prereg_X2b_crop_L2
#
# Prereqs: crop_index.parquet uploaded to s3://$BUCKET/data/interim/loop/, prereg committed +
# staged, HEAD staged via launch.py stage-code, AWS SSO session for profile `iwild`.
set -u

PY=.venv/bin/python
LR=${1:?usage: run_x2b_crop_l2.sh <lr_mult> [epochs] [prereg_id]}
EPOCHS=${2:-6}
PREREG=${3:-prereg_X2b_crop_L2}
PINNED=g6.2xlarge  # L4 (deviation log 2026-11-30: g5/A10G pool dry ~1.5 h; L2 pins g6 from run one)
BUCKET=iwild-g30-908768512508
export AWS_PROFILE=iwild

FETCH_INDEX='aws s3 cp "s3://$IWILD_S3_BUCKET/data/interim/loop/crop_index.parquet" "$IWILD_DATA_DIR/interim/loop/" && '

train_cmd() {  # <seed> <extra>
  echo "python iwild/modeling/cell_train.py --lane L2 --cell A --seed $1 --resolution 224 --workers 8 --epochs $EPOCHS --lr-mult $LR --prereg $PREREG $2"
}

launch_one() {
  local rid=$1 cmd=$2
  if aws s3 ls "s3://$BUCKET/runs/$rid/DONE" >/dev/null 2>&1; then
    echo "[driver] $rid already DONE - skipping"
    return 0
  fi
  while [ "$("$PY" scripts/aws/launch.py status 2>/dev/null | grep -cE '^i-.*g[0-9]+[a-z]*\.')" -ge 1 ]; do
    echo "[driver] waiting for live GPU instance to clear before $rid..."
    sleep 120
  done
  if aws s3 ls "s3://$BUCKET/runs/$rid/DONE" >/dev/null 2>&1; then
    echo "[driver] $rid DONE while waiting - skipping"
    return 0
  fi
  echo "[driver] launching $rid at $(date -u): $cmd"
  local rc=1
  for attempt in 1 2 3 4 5 6; do
    "$PY" scripts/aws/launch.py launch --run-id "$rid" --types "$PINNED" \
      --max-minutes 300 --max-restarts 5 --cmd "$cmd"
    rc=$?
    [ $rc -eq 0 ] && break
    echo "[driver] $rid launch attempt $attempt failed rc=$rc; sleeping 600s (refresh SSO if expired)"
    sleep 600
  done
  if [ $rc -ne 0 ]; then
    echo "[driver] FAIL: $rid launcher exited rc=$rc after 6 attempts - inspect 'launch.py state $rid'"
    exit $rc
  fi
  mkdir -p "reports/aws/$rid"
  aws s3 sync "s3://$BUCKET/runs/$rid/reports" "reports/aws/$rid" --quiet || true
  echo "[driver] $rid complete at $(date -u)"
}

# one-batch L2 production smoke first (readiness: first L2 run on the target machine);
# seed 99 keeps the smoke's checkpoint tree clear of the real seed runs
launch_one "x2b-l2-smoke" "${FETCH_INDEX}$(train_cmd 99 '--limit-steps 2 --crop-aug')"

for seed in 0 1 2; do
  launch_one "x2b-l2-A-s${seed}" "$(train_cmd "$seed" "")"
  launch_one "x2b-l2-Acrop-s${seed}" "${FETCH_INDEX}$(train_cmd "$seed" '--crop-aug')"
done

echo "[driver] X2b-crop-L2 block complete"
