"""One-off fallback: push the verified iWildCam copy from the Modal volume to S3.

Used only if the CodaLab download inside AWS `ingest` fails (WILDS issue #171):
the Modal volume `iwildcam-data` already holds the verified release (raw/ +
interim/, the same layout ingest.sh packs), so this shards it and uploads the
shards to s3://<bucket>/data/ — after which `launch.py ingest` exits immediately
on INGEST_DONE.

Prereqs (aws_setup_runbook.md Step 15 fallback):
  1. Temp IAM user iwild-modal-push with s3:PutObject/AbortMultipartUpload on
     arn:aws:s3:::<bucket>/data/* and an access key.
  2. modal secret create aws-iwild AWS_ACCESS_KEY_ID=... AWS_SECRET_ACCESS_KEY=...
     AWS_REGION=us-east-1   (add --environment <env> if the volume is not in main)
  3. modal run scripts/aws/modal_push.py::push --bucket <bucket>
  4. Delete the access key and the IAM user right after.

Note: container scratch must hold ~15 GB of shards; if /tmp is too small, shard
and upload one batch at a time. No secrets in this file — never add any.
"""

import modal

app = modal.App("iwild-push-s3")
vol = modal.Volume.from_name("iwildcam-data")
img = (
    modal.Image.debian_slim()
    .apt_install("curl")
    .run_commands(
        "curl -fsSL https://github.com/peak/s5cmd/releases/download/v2.3.0/"
        "s5cmd_2.3.0_Linux-64bit.tar.gz | tar xz -C /usr/local/bin s5cmd"
    )
)


@app.function(
    image=img,
    volumes={"/data": vol},
    cpu=8,
    timeout=3 * 3600,
    secrets=[modal.Secret.from_name("aws-iwild")],
)
def push(bucket: str):
    import subprocess

    subprocess.run(
        [
            "bash",
            "-euo",
            "pipefail",
            "-c",
            f"""
cd /data && find . -type f ! -name '*.tar.gz' | LC_ALL=C sort > /tmp/files.txt
mkdir -p /tmp/lists /tmp/shards && split -l 2000 -d -a 4 /tmp/files.txt /tmp/lists/part-
for l in /tmp/lists/part-*; do tar cf /tmp/shards/$(basename $l).tar -T $l; done
(cd /tmp/shards && sha256sum ./*.tar > /tmp/SHA256SUMS)
s5cmd --numworkers 32 cp '/tmp/shards/*' s3://{bucket}/data/shards/
s5cmd cp /tmp/SHA256SUMS s3://{bucket}/data/SHA256SUMS
s5cmd cp /tmp/files.txt s3://{bucket}/data/files.txt
date | s5cmd pipe s3://{bucket}/data/INGEST_DONE""",
        ],
        check=True,
    )
