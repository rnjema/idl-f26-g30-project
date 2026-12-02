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

# PytorchWildlife must resolve AROUND the repo's numpy<2 pin (an unconstrained install
# upgraded numpy to 2.5 and broke the import chain on attempt 5)
# PW's package __init__ imports bioacoustics unconditionally -> undeclared soundfile+librosa;
# its resolver also pulls a CUDA-13 torchaudio against our cu128 torch (verified 2026-12-02
# by a full local dependency walk; instance ledger: 228 pkgs, exactly these gaps)
uv pip install 'PytorchWildlife==1.3.1' 'numpy<2' 'soundfile' 'librosa' 'pyarrow==17.0.0' \
  'nbconvert' 'nbclient' 'ipykernel' 'huggingface_hub'
uv pip install --force-reinstall --no-deps \
  --index-url https://download.pytorch.org/whl/cu128 'torchaudio==2.11.0'
# SpeciesNet lives in its OWN venv (its dep tree wants numpy>=2; 06 calls it via SN_PYTHON)
python -m venv /opt/sn_venv
/opt/sn_venv/bin/pip install -q speciesnet

echo "[mdv6] 05: comparison gate + full cache starting at $(date -u)"
python -m jupyter nbconvert --to notebook --execute --inplace crop-clip/05_mdv6_boxes.ipynb
cp crop-clip/05_mdv6_boxes.ipynb "$IWILD_REPORTS_DIR/05_mdv6_boxes_executed.ipynb"
echo "[mdv6] 05 done at $(date -u)"

echo "[speciesnet] 06: baseline starting at $(date -u)"
python -m jupyter nbconvert --to notebook --execute --inplace crop-clip/06_speciesnet_baseline.ipynb
cp crop-clip/06_speciesnet_baseline.ipynb "$IWILD_REPORTS_DIR/06_speciesnet_executed.ipynb"
echo "[speciesnet] 06 done at $(date -u)"

echo "[job] complete; artifacts under $IWILD_REPORTS_DIR and s3 data/interim/loop/boxes_md6.parquet"
