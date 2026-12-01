#!/bin/bash
# MDv6 cache + SpeciesNet baseline job — executes ON the spot instance via launch.py:
#   crop-clip/05_mdv6_boxes.ipynb (1k gate + full GPU cache) then
#   crop-clip/06_speciesnet_baseline.ipynb (zero-shot SpeciesNet on cached val crops).
# GPU throughout (PI directive 2026-12-01); deps pre-provisioned here (uv venv has no pip,
# notebooks honor CROPCLIP_SKIP_INSTALL).
set -euo pipefail

export CROPCLIP_SKIP_INSTALL=1
export CROPCLIP_DATA_ROOT="$IWILD_DATA_DIR/raw/iwildcam_v2.0"
export MDV6_SCOPE="${MDV6_SCOPE:-compare+full}"
cd /opt/iwild/code

uv pip install 'PytorchWildlife>=1.2.0' 'pyarrow==17.0.0' 'speciesnet' \
  'nbconvert' 'nbclient' 'ipykernel' 'huggingface_hub'

echo "[mdv6] 05: comparison gate + full cache starting at $(date -u)"
python -m jupyter nbconvert --to notebook --execute --inplace crop-clip/05_mdv6_boxes.ipynb
cp crop-clip/05_mdv6_boxes.ipynb "$IWILD_REPORTS_DIR/05_mdv6_boxes_executed.ipynb"
echo "[mdv6] 05 done at $(date -u)"

echo "[speciesnet] 06: baseline starting at $(date -u)"
python -m jupyter nbconvert --to notebook --execute --inplace crop-clip/06_speciesnet_baseline.ipynb
cp crop-clip/06_speciesnet_baseline.ipynb "$IWILD_REPORTS_DIR/06_speciesnet_executed.ipynb"
echo "[speciesnet] 06 done at $(date -u)"

echo "[job] complete; artifacts under $IWILD_REPORTS_DIR and s3 data/interim/loop/boxes_md6.parquet"
