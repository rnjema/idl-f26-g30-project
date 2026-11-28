#!/bin/bash
# EC2 user-data that puts iWildCam v2.0 into S3 as tar shards, using the repo's own
# downloader so the layout and assertions match the workstation and Modal exactly.
#
# Rendered by scripts/aws/launch.py (`ingest` command). Runs as root on Amazon Linux 2023
# on a CPU spot instance. Writes to s3://BUCKET/data/:
#   shards/part-NNNN.tar   paths relative to IWILD_DATA_DIR (raw/iwildcam_v2.0/..., interim/...)
#   SHA256SUMS, files.txt, ingest.log
#   INGEST_DONE or INGEST_FAILED
set -euo pipefail

BUCKET="__BUCKET__"
REGION="__REGION__"
CODE_KEY="__CODE_KEY__"
MAX_MINUTES="__MAX_MINUTES__"
TORCH_PINS="__TORCH_PINS__"
FILES_PER_SHARD=2000   # ~100 shards of ~150 MB for 203k images

LOG=/var/log/iwild-ingest.log
exec > >(tee -a "$LOG") 2>&1
echo "[iwild] ingest start $(date -Is) code=$CODE_KEY"

export HOME=/root
export AWS_REGION="$REGION" AWS_DEFAULT_REGION="$REGION"
WORK=/opt/iwild
export IWILD_DATA_DIR="$WORK/data"
export UV_CACHE_DIR="$WORK/uv-cache"
mkdir -p "$WORK/code" "$WORK/shards" "$WORK/lists" "$IWILD_DATA_DIR"

( sleep $((MAX_MINUTES * 60)); shutdown -h now ) &
shutdown -h +$((MAX_MINUTES + 15)) || true

finish() {
  rc=$?
  set +e
  aws s3 cp "$LOG" "s3://$BUCKET/data/ingest.log"
  if [ "$rc" -eq 0 ]; then
    date -Is | aws s3 cp - "s3://$BUCKET/data/INGEST_DONE"
  else
    echo "exit $rc at $(date -Is)" | aws s3 cp - "s3://$BUCKET/data/INGEST_FAILED"
  fi
  shutdown -h now
}
trap 'exit 143' TERM INT
trap finish EXIT

curl -LsSf https://astral.sh/uv/install.sh \
  | env UV_INSTALL_DIR=/usr/local/bin UV_NO_MODIFY_PATH=1 sh
curl -fsSL https://github.com/peak/s5cmd/releases/download/v2.3.0/s5cmd_2.3.0_Linux-64bit.tar.gz \
  | tar xz -C /usr/local/bin s5cmd

s5cmd cp "s3://$BUCKET/$CODE_KEY" "$WORK/code.tgz"
tar xzf "$WORK/code.tgz" -C "$WORK/code"
cd "$WORK/code"
uv venv --python 3.12 .venv
# shellcheck disable=SC1091
. .venv/bin/activate
# CPU wheels: the downloader imports wilds -> torch, but needs no GPU.
# shellcheck disable=SC2086
uv pip install $TORCH_PINS --index-url https://download.pytorch.org/whl/cpu
uv pip install -r requirements-modal.txt
uv pip install -e .

# Same three steps as scripts/modal_autoft.py::download_data, then the assertions.
python iwild/dataset.py download
python iwild/dataset.py make-ft-csv
python iwild/dataset.py location-split --seed 42
python iwild/dataset.py verify

cd "$IWILD_DATA_DIR"
find . -type f ! -name '*.tar.gz' | LC_ALL=C sort > "$WORK/files.txt"
echo "[iwild] $(wc -l < "$WORK/files.txt") files to shard"
split -l "$FILES_PER_SHARD" -d -a 4 "$WORK/files.txt" "$WORK/lists/part-"
find "$WORK/lists" -name "part-*" -print0 \
  | xargs -0 -P 4 -I{} sh -c 'tar cf "$0/shards/$(basename "$1").tar" -T "$1"' "$WORK" {}
(cd "$WORK/shards" && sha256sum ./*.tar > "$WORK/SHA256SUMS")

s5cmd --numworkers 32 cp "$WORK/shards/*" "s3://$BUCKET/data/shards/"
s5cmd cp "$WORK/SHA256SUMS" "s3://$BUCKET/data/SHA256SUMS"
s5cmd cp "$WORK/files.txt" "s3://$BUCKET/data/files.txt"
echo "[iwild] ingest complete $(date -Is)"
