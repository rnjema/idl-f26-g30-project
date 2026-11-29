#!/bin/bash
# X2 factorial driver (L1): ten unconditional cells x 3 seeds at the proxy schedule,
# sequential on the pinned spot type (one 2xlarge at a time under the 8-vCPU quota).
# Idempotent: cells whose DONE marker exists in S3 are skipped.
#
# Usage: scripts/aws/run_x2.sh <lr_mult> [epochs] [prereg_id] [cells...]
#   defaults: epochs=6  prereg_id=prereg_X2_L1  cells="000 A L R L+R A+L A+R A+L+R U+A U+R+A"
#   placebo (conditional, only after the S1 readout): scripts/aws/run_x2.sh <lr> 6 prereg_X2_L1 "A+L+R+PL"
#
# Prereqs: G2 green at the proxy schedule (X0b), prereg_X2_L1 frozen, HEAD staged,
# AWS SSO session for profile `iwild`.
set -u

PY=.venv/bin/python
LR=${1:?usage: run_x2.sh <lr_mult> [epochs] [prereg_id] [cells...]}
EPOCHS=${2:-6}
PREREG=${3:-prereg_X2_L1}
shift $(( $# >= 3 ? 3 : $# ))
CELLS=${@:-"000 A L R L+R A+L A+R A+L+R U+A U+R+A"}
SEEDS="0 1 2"
PINNED=g5.2xlarge
BUCKET=iwild-g30-908768512508
export AWS_PROFILE=iwild

for cell in $CELLS; do
  for seed in $SEEDS; do
    rid="x2-l1-${cell}-s${seed}"

    if aws s3 ls "s3://$BUCKET/runs/$rid/DONE" >/dev/null 2>&1; then
      echo "[driver] $rid already DONE - skipping"
      continue
    fi

    while [ "$("$PY" scripts/aws/launch.py status 2>/dev/null | grep -cE '^i-.*g[0-9]+[a-z]*\.')" -ge 1 ]; do
      echo "[driver] waiting for live GPU instance to clear before $rid..."
      sleep 120
    done

    # the cell/seed may have completed while we waited (e.g. driver restarted mid-run)
    if aws s3 ls "s3://$BUCKET/runs/$rid/DONE" >/dev/null 2>&1; then
      echo "[driver] $rid DONE while waiting - skipping"
      continue
    fi

    echo "[driver] launching $rid (cell $cell, seed $seed, lr-mult $LR, epochs $EPOCHS) at $(date -u)"
    rc=1
    for attempt in 1 2 3 4 5 6; do
      "$PY" scripts/aws/launch.py launch --run-id "$rid" --types "$PINNED" \
        --max-minutes 300 --max-restarts 5 \
        --cmd "python iwild/modeling/cell_train.py --lane L1 --cell '$cell' --seed $seed --resolution 448 --workers 8 --epochs $EPOCHS --lr-mult $LR --prereg $PREREG"
      rc=$?
      [ $rc -eq 0 ] && break
      # credential expiry (SSO ~8 h < fleet) and dry spot pools are worth waiting out;
      # the operator can refresh SSO while the driver sleeps
      echo "[driver] $rid launch attempt $attempt failed rc=$rc; sleeping 600s (refresh SSO if expired)"
      sleep 600
    done
    if [ $rc -ne 0 ]; then
      echo "[driver] FAIL: $rid launcher exited rc=$rc after 6 attempts - inspect 'launch.py state $rid'"
      exit $rc
    fi

    mkdir -p "reports/aws/$rid" "reports/ascollab/results/$rid"
    aws s3 sync "s3://$BUCKET/runs/$rid/reports" "reports/aws/$rid" --quiet || true
    aws s3 sync "s3://$BUCKET/runs/$rid/models/loop/L1/$cell/s${seed}" \
      "reports/ascollab/results/$rid" --exclude 'epoch_ckpt/*' --quiet || true
    echo "[driver] $rid complete at $(date -u)"
  done
done

echo "[driver] all requested cells x seeds complete"
