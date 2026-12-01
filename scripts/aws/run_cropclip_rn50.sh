#!/bin/bash
# Crop-CLIP RN50 regime run — executes ON the spot instance via launch.py:
#   run A (whole photos) then run B (crops) of crop-clip/03_train_RN50.ipynb,
#   byte-identical to the team's ViT-B pipeline except the backbone.
# Data comes from the launcher's extracted shards (CROPCLIP_DATA_ROOT); the crop
# index is fetched from the team's W&B artifact by the notebook itself; everything
# the notebook writes lands under CROPCLIP_WORK_ROOT, which the launcher syncs to S3.
set -euo pipefail

export CROPCLIP_DATA_ROOT="$IWILD_DATA_DIR/raw/iwildcam_v2.0"
export CROPCLIP_WORK_ROOT="$IWILD_REPORTS_DIR/cropclip"
export CROPCLIP_SKIP_INSTALL=1  # job env is pre-provisioned via uv; the venv has no pip
cd /opt/iwild/code

uv pip install 'open-clip-torch' 'huggingface_hub' 'nbconvert' 'nbclient' 'ipykernel' 'marimo'

echo "[rn50] run A (whole photos) starting at $(date -u)"
CROPCLIP_MODE=whole python -m jupyter nbconvert --to notebook --execute --inplace \
  crop-clip/03_train_RN50.ipynb
cp crop-clip/03_train_RN50.ipynb "$IWILD_REPORTS_DIR/03_train_RN50_A_executed.ipynb"
echo "[rn50] run A done at $(date -u)"

echo "[rn50] run B (crops; builds the crop cache first) starting at $(date -u)"
CROPCLIP_MODE=crop python -m jupyter nbconvert --to notebook --execute --inplace \
  crop-clip/03_train_RN50.ipynb
cp crop-clip/03_train_RN50.ipynb "$IWILD_REPORTS_DIR/03_train_RN50_B_executed.ipynb"
echo "[rn50] run B done at $(date -u)"

echo "[rn50] both runs complete; artifacts under $CROPCLIP_WORK_ROOT"
