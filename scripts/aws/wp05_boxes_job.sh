#!/bin/bash
# WP0.5 detector-boxes job (NCS-GAP-1) — runs ON the spot instance (invoked via
# `launch.py launch --cmd "bash scripts/aws/wp05_boxes_job.sh smoke|full"`).
#
# Builds the MegaDetector v5a baseline boxes cache for the winner+crop arm.
# D-1 (deviation log 2026-11-29): megadetector==10.0.24 + pyarrow==17.0.0 are
# installed job-level only (the repo requirements files stay untouched); weights
# are fetched once from the v5.0 release and their sha256 lands in the parquet
# metadata, so a weights swap is a visible deviation.
#
# smoke: --limit 500 to boxes_smoke.parquet (validates the live adapter + rate).
# full:  all train+val images, then the coverage gate, then the parquet is
#        copied to s3://$IWILD_S3_BUCKET/data/interim/loop/boxes.parquet.
set -euo pipefail

MODE="${1:?usage: wp05_boxes_job.sh smoke|full}"

uv pip install 'pyarrow==17.0.0' 'megadetector==10.0.24'
# opencv (pulled by megadetector) needs system GL libraries on minimal AMIs
if ! python -c "import cv2" 2>/dev/null; then
  echo "[wp05] cv2 import failed; installing system GL libraries"
  (dnf install -y mesa-libGL glib2 2>/dev/null || yum install -y mesa-libGL glib2 2>/dev/null || \
    (apt-get update -qq && apt-get install -y -qq libgl1 libglib2.0-0)) || true
  python -c "import cv2"
fi
python -c "import torch; assert torch.__version__.startswith('2.11'), torch.__version__"

WEIGHTS="$IWILD_MODELS_DIR/megadetector/md_v5a.0.0.pt"
mkdir -p "$(dirname "$WEIGHTS")"
if [ ! -s "$WEIGHTS" ]; then
  curl -L --retry 3 -o "$WEIGHTS" \
    "https://github.com/agentmorris/MegaDetector/releases/download/v5.0/md_v5a.0.0.pt"
fi
sha256sum "$WEIGHTS"

if [ "$MODE" = "smoke" ]; then
  OUT="$IWILD_DATA_DIR/interim/loop/boxes_smoke.parquet"
  LIMIT="--limit 500 --flush-every 500"
  WORKERS=1
elif [ "$MODE" = "full" ]; then
  OUT="$IWILD_DATA_DIR/interim/loop/boxes.parquet"
  LIMIT="--flush-every 2000"
  WORKERS="${WP05_WORKERS:-8}"  # one model copy per worker; 8 x 4 threads on 32 vCPU
  # overnight-job hardening: restore the partial from S3 on (re)start, and push it every
  # 15 min so a spot interruption loses at most one flush; --watch relaunches resume from it
  mkdir -p "$(dirname "$OUT")"
  s5cmd cp "s3://$IWILD_S3_BUCKET/data/interim/loop/boxes_partial.parquet" "$OUT" 2>/dev/null || true
  ( while true; do sleep 900; [ -s "$OUT" ] && s5cmd cp "$OUT" "s3://$IWILD_S3_BUCKET/data/interim/loop/boxes_partial.parquet" || true; done ) &
else
  echo "usage: wp05_boxes_job.sh smoke|full" >&2
  exit 2
fi

# shellcheck disable=SC2086
python -m iwild.data.build_boxes \
  --detector megadetector --md-variant mdv5a --weights "$WEIGHTS" \
  --out "$OUT" --splits train,val --batch-size 64 --workers "$WORKERS" $LIMIT

python -c "
import pandas as pd
df = pd.read_parquet('$OUT')
n = len(df)
b = int(df['has_box'].sum())
print(f'[wp05] rows={n} with_box={b} empty={n - b} empty_rate={(n - b) / n:.3f}')
assert n > 0
"

cp "$OUT" "$IWILD_REPORTS_DIR/ascollab/"

if [ "$MODE" = "full" ]; then
  python -m iwild.data.check_boxes --require-coverage 1.0 \
    --report "$IWILD_REPORTS_DIR/ascollab/boxes_coverage.json"
  s5cmd cp "$OUT" "s3://$IWILD_S3_BUCKET/data/interim/loop/boxes.parquet"
fi
