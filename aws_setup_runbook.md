# AWS setup runbook: spot GPUs + S3 for the iWildCam experiments

Team Support Vector (IDL F26 G30) · 22 November 2026, updated 28 November for `ascollab_experimental_setup_v9.md` · companion to the v9 setup and the compendium

**What this sets up.** One AWS account (in us-east-1) funded by the 11-785 credits. Jobs run on one-time spot GPU instances (default g6.xlarge, L4 24 GB) that pull code and data from one S3 bucket, train, sync checkpoints back to S3, and terminate themselves. Spending is capped by a budget that counts gross spend (before credits), an action that blocks new launches at 100%, and a wall-clock cap on every instance. The launcher is in the repo: `scripts/aws/launch.py`, `bootstrap.sh`, `ingest.sh`.

**Division of labour.** Modal stays the home of the A100 work: the ViT-L/14 frontier lane (L4) and the multi-A100-day AutoFT run, because AWS sells A100s only as 8-GPU p4d nodes. AWS takes the L1, L2 and L3 trainings, the capacity ladder, probes and feature extraction, where cheap 24 GB GPUs and parallel instances are what matter. Each lane runs on **one pinned instance type** (see Phase H).

**How to use this runbook.** Work top to bottom. Every step has an owner: **[you]** for the console or for anything that needs a human (payment, MFA, credit codes, approval waits), **[agent]** for anything an AWS MCP connection or the CLI can do. Each step ends with a **Check**. Do not start the next phase until the Check passes.

---

## 0. Rules for the agent (read before any AWS call)

1. Region is always `us-east-1` unless a step says otherwise. Profile is always `iwild`.
2. Never create: NAT gateways, Elastic IPs, persistent spot requests, on-demand GPU instances, Savings Plans, Reserved Instances, Marketplace AMIs, support plans, FSx, SageMaker notebooks. Each one either burns credit silently or is not covered by it.
3. Every resource gets the tag `project=iwild`. Launch instances only through `scripts/aws/launch.py`, which sets tags, the spot market, IMDSv2, the instance profile, auto-terminate and the wall-clock cap.
4. Never print or log secret values (the W&B key, access keys, `.env`).
5. Before any command that deletes or terminates something, list what it will touch and wait for confirmation, except `launch.py terminate` during an incident.
6. If any step returns AccessDenied, quota or capacity errors, stop and report; do not work around them with broader permissions or other regions.

## 1. Variables

Fill these once and reuse them. `ACCOUNT_ID` comes from step 3.

| Name | Value |
|---|---|
| `REGION` | `us-east-1` |
| `PROFILE` | `iwild` |
| `ACCOUNT_ID` | output of `aws sts get-caller-identity --query Account --output text` |
| `BUCKET` | `iwild-g30-$ACCOUNT_ID` (globally unique, lower case) |
| `CREDIT_USD` | total credit redeemed (the 11-785 amount; unverified for F26, check Piazza/Canvas) |
| `ALERT_EMAILS` | your Andrew address plus teammates' (at most 10) |
| `REPO` | `~/Documents/projects/schoolwork/idl_f26_g30_project` |

In a shell: `export AWS_PROFILE=iwild AWS_REGION=us-east-1`.

---

## Phase A · Account and credits

### Step 1 [you] · Account on the paid plan, root locked

1. Use a personal AWS account (or create one). Accounts created since 15 July 2025 start on a free plan, and the Billing User Guide says free-plan accounts are not eligible for promotional credits: **upgrade to the paid plan first** (Billing and Cost Management → account plan).
2. Root user: enable MFA, create no access keys. Root is only for billing tasks from here on.
3. Billing and Cost Management → **Credits** → *Redeem credit* with the course code. Note the amount and the **expiry date**.
4. Billing preferences → turn on *Receive CloudWatch billing alerts* and *Free tier usage alerts*.

**Check:** the Credits page shows the course credit as active, with its expiry date.

Team note: credits cannot move between unrelated accounts. Pick one account to run the project. If teammates also hold codes, the cleanest route is that each redeems into this same account (codes are usually per account, so ask the TAs whether that is allowed).

### Step 2 [you] · Identity for the CLI and the MCP connection (no long-lived keys)

1. Console → **IAM Identity Center** → Enable (in us-east-1).
2. Create a user for yourself; create a permission set **AdministratorAccess** and assign it to you on this account. For teammates who only launch jobs: permission set **PowerUserAccess** plus an inline policy allowing `iam:PassRole` on `arn:aws:iam::ACCOUNT_ID:role/iwild-ec2-role` and `iam:GetInstanceProfile`.
3. On your laptop:

```bash
aws configure sso --profile iwild      # SSO start URL from the Identity Center page; region us-east-1
aws sso login --profile iwild
```

4. Point the MCP connection at the same profile (environment `AWS_PROFILE=iwild`, `AWS_REGION=us-east-1`). Sessions expire after a few hours; rerun `aws sso login --profile iwild` when calls start failing with expired-token errors.

**Check (agent):** `aws sts get-caller-identity` returns an `AWSReservedSSO_AdministratorAccess_*` role ARN in the right account. Record `ACCOUNT_ID` and the role name; Step 4 needs it.

### Step 3 [agent] · Confirm the region has a default VPC

```bash
aws ec2 describe-vpcs --filters Name=is-default,Values=true --query "Vpcs[].VpcId"
aws ec2 describe-subnets --filters Name=default-for-az,Values=true \
  --query "Subnets[].[AvailabilityZone,SubnetId,MapPublicIpOnLaunch]" --output table
```

If no default VPC: `aws ec2 create-default-vpc`. The launcher uses the default subnets' public IPs for internet access (pip, W&B), which is why no NAT gateway is needed.

**Check:** 5–6 subnets, all with `MapPublicIpOnLaunch = True`.

---

## Phase B · Cost guardrails (before any instance exists)

### Step 4 [agent] · Monthly budget on gross spend, with alerts

Credits make net cost read ≈ $0 while you spend them, so the budget must exclude credits (`IncludeCredit=false`).

```bash
cat > /tmp/budget.json <<EOF
{"BudgetName":"iwild-monthly-gross","BudgetType":"COST","TimeUnit":"MONTHLY",
 "BudgetLimit":{"Amount":"CREDIT_USD","Unit":"USD"},
 "CostTypes":{"IncludeCredit":false,"IncludeRefund":false,"IncludeTax":true,"UseBlended":false}}
EOF
cat > /tmp/notifs.json <<EOF
[
 {"Notification":{"NotificationType":"ACTUAL","ComparisonOperator":"GREATER_THAN","Threshold":50,"ThresholdType":"PERCENTAGE"},
  "Subscribers":[{"SubscriptionType":"EMAIL","Address":"YOU@andrew.cmu.edu"}]},
 {"Notification":{"NotificationType":"ACTUAL","ComparisonOperator":"GREATER_THAN","Threshold":80,"ThresholdType":"PERCENTAGE"},
  "Subscribers":[{"SubscriptionType":"EMAIL","Address":"YOU@andrew.cmu.edu"}]},
 {"Notification":{"NotificationType":"FORECASTED","ComparisonOperator":"GREATER_THAN","Threshold":100,"ThresholdType":"PERCENTAGE"},
  "Subscribers":[{"SubscriptionType":"EMAIL","Address":"YOU@andrew.cmu.edu"}]}
]
EOF
aws budgets create-budget --account-id ACCOUNT_ID \
  --budget file:///tmp/budget.json --notifications-with-subscribers file:///tmp/notifs.json
```

Replace `CREDIT_USD` (for example `150`) and add every address in `ALERT_EMAILS` to each `Subscribers` list. If the credit spans several months, set the monthly limit to the credit divided by the number of months left.

**Check:** `aws budgets describe-budgets --account-id ACCOUNT_ID --query "Budgets[].[BudgetName,CostTypes.IncludeCredit]"` shows `iwild-monthly-gross` with `false`.

### Step 5 [agent creates the policy, you wire the action] · Block new launches at 100%

AWS never stops charging on its own. This is the closest thing to a hard cap: at 100% of the budget, a deny policy is attached to the role you launch from. Running instances still end on their own wall-clock caps.

Agent, create the deny policy:

```bash
cat > /tmp/deny-launch.json <<'EOF'
{"Version":"2012-10-17","Statement":[{"Sid":"IwildBudgetStop","Effect":"Deny",
 "Action":["ec2:RunInstances","ec2:StartInstances","ec2:RequestSpotInstances",
           "ec2:RequestSpotFleet","ec2:CreateFleet"],"Resource":"*"}]}
EOF
aws iam create-policy --policy-name iwild-deny-launch --policy-document file:///tmp/deny-launch.json \
  --tags Key=project,Value=iwild
```

You, in the console: Billing → **Budgets** → `iwild-monthly-gross` → *Actions* → *Add action*: type **IAM policy**, policy `iwild-deny-launch`, target the role(s) from Step 2 (the `AWSReservedSSO_*` roles; add the teammates' PowerUser role too), threshold **100% actual**, approval **automatic**, and let the console create the Budgets execution role. Budget actions on up to two budgets are free.

**Check:** the budget's Actions tab lists one action with status *Standby*.

To lift the block after raising the budget: Budgets → the action → *Reset*.

### Step 6 [agent] · Anomaly detection

```bash
aws ce create-anomaly-monitor --anomaly-monitor \
  '{"MonitorName":"iwild-services","MonitorType":"DIMENSIONAL","MonitorDimension":"SERVICE"}'
# use the returned MonitorArn:
aws ce create-anomaly-subscription --anomaly-subscription '{"SubscriptionName":"iwild-daily",
 "MonitorArnList":["MONITOR_ARN"],"Subscribers":[{"Type":"EMAIL","Address":"YOU@andrew.cmu.edu"}],
 "Frequency":"DAILY","ThresholdExpression":{"Dimensions":{"Key":"ANOMALY_TOTAL_IMPACT_ABSOLUTE",
 "Values":["5"],"MatchOptions":["GREATER_THAN_OR_EQUAL"]}}}'
```

**Check:** `aws ce get-anomaly-monitors --query "AnomalyMonitors[].MonitorName"` lists `iwild-services`.

---

## Phase C · GPU quota (file today: approval takes hours to days)

### Step 7 [agent files, you wait] · Spot G/VT vCPUs

Quotas are per region and counted in vCPUs. On-demand quota does not cover spot.

```bash
# current values (also confirms the quota names)
for q in L-3819A6DF L-DB2E81BA; do
  aws service-quotas get-service-quota --service-code ec2 --quota-code $q \
    --query "Quota.[QuotaName,Value]" --output text; done

aws service-quotas request-service-quota-increase --service-code ec2 \
  --quota-code L-3819A6DF --desired-value 16     # All G and VT Spot Instance Requests
aws service-quotas request-service-quota-increase --service-code ec2 \
  --quota-code L-DB2E81BA --desired-value 8      # Running On-Demand G and VT (debugging only)
```

If AWS opens a support case or asks for a justification, reply with:

> Graduate deep learning course project (CMU 11-785, Fall 2026). Fine-tuning ResNet-50, ConvNeXt and ViT models on a 15 GB image dataset. Single-GPU jobs on g6.2xlarge/g5.2xlarge spot, at most 2 concurrent instances, about 150 GPU-hours per month funded by AWS educational credits. Monthly AWS Budget alerts and an automatic launch-blocking action are configured. Requesting 16 vCPUs for All G and VT Spot Instance Requests in us-east-1.

If the request is denied or cut down, reply on the case asking for 8 vCPUs and cite the guardrails. 16 vCPUs = two 2xlarge (8-vCPU) jobs in parallel, the size L1 needs at 448 px; 8 vCPUs = one. If L4 is to run on AWS instead of Modal, g6e.xlarge (L40S 48 GB, 4 vCPUs) draws on the same quota.

**Check:** `aws service-quotas list-requested-service-quota-change-history --service-code ec2 --query "RequestedQuotas[].[QuotaCode,DesiredValue,Status]"` shows `CASE_CLOSED` or `APPROVED`, and `get-service-quota` for L-3819A6DF returns ≥ 8. Phases D–F can proceed while you wait; Phase G cannot.

---

## Phase D · Foundation: bucket, role, network, secrets

### Step 8 [agent] · S3 bucket

```bash
aws s3api create-bucket --bucket BUCKET      # us-east-1 takes no LocationConstraint
aws s3api put-public-access-block --bucket BUCKET --public-access-block-configuration \
  BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true
aws s3api put-bucket-tagging --bucket BUCKET --tagging 'TagSet=[{Key=project,Value=iwild}]'
aws s3api put-bucket-lifecycle-configuration --bucket BUCKET --lifecycle-configuration '{"Rules":[
 {"ID":"abort-multipart","Status":"Enabled","Filter":{"Prefix":""},
  "AbortIncompleteMultipartUpload":{"DaysAfterInitiation":1}},
 {"ID":"expire-old-code","Status":"Enabled","Filter":{"Prefix":"code/"},
  "Expiration":{"Days":60}}]}'
```

Leave versioning **off**, or every checkpoint overwrite is billed as a new object. Layout the scripts expect:

```
s3://BUCKET/
├── code/<git-sha>.tgz          # stage-code
├── data/shards/part-NNNN.tar   # ingest (paths relative to IWILD_DATA_DIR)
├── data/{SHA256SUMS,files.txt,ingest.log,INGEST_DONE}
├── models/shared/zeroshot/     # shared weights copied into every job
└── runs/<run-id>/              # models/, reports/, attempts.txt, bootstrap.log, marker
```

**Check:** `aws s3api get-public-access-block --bucket BUCKET` shows four `true` values.

### Step 9 [agent] · Instance role and profile

```bash
cat > /tmp/ec2-trust.json <<'EOF'
{"Version":"2012-10-17","Statement":[{"Effect":"Allow",
 "Principal":{"Service":"ec2.amazonaws.com"},"Action":"sts:AssumeRole"}]}
EOF
cat > /tmp/iwild-ec2.json <<EOF
{"Version":"2012-10-17","Statement":[
 {"Effect":"Allow","Action":["s3:ListBucket"],"Resource":"arn:aws:s3:::BUCKET"},
 {"Effect":"Allow","Action":["s3:GetObject","s3:PutObject","s3:DeleteObject",
  "s3:AbortMultipartUpload"],"Resource":"arn:aws:s3:::BUCKET/*"},
 {"Effect":"Allow","Action":["ssm:GetParameter"],
  "Resource":"arn:aws:ssm:us-east-1:ACCOUNT_ID:parameter/iwild/*"}]}
EOF
aws iam create-role --role-name iwild-ec2-role \
  --assume-role-policy-document file:///tmp/ec2-trust.json --tags Key=project,Value=iwild
aws iam put-role-policy --role-name iwild-ec2-role --policy-name iwild-s3-ssm \
  --policy-document file:///tmp/iwild-ec2.json
aws iam attach-role-policy --role-name iwild-ec2-role \
  --policy-arn arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore
aws iam create-instance-profile --instance-profile-name iwild-ec2-role
aws iam add-role-to-instance-profile --instance-profile-name iwild-ec2-role --role-name iwild-ec2-role
```

**Check:** `aws iam get-instance-profile --instance-profile-name iwild-ec2-role --query "InstanceProfile.Roles[].RoleName"` returns `iwild-ec2-role`.

### Step 10 [agent] · Security group with no inbound rules

```bash
VPC=$(aws ec2 describe-vpcs --filters Name=is-default,Values=true --query "Vpcs[0].VpcId" --output text)
aws ec2 create-security-group --group-name iwild-noingress --vpc-id $VPC \
  --description "iwild jobs: egress only, SSM for shell access" \
  --tag-specifications 'ResourceType=security-group,Tags=[{Key=project,Value=iwild}]'
```

No port 22, no key pairs. For a shell on a running job: `aws ssm start-session --target i-...` (needs the Session Manager plugin on your laptop).

**Check:** `aws ec2 describe-security-groups --group-names iwild-noingress --query "SecurityGroups[0].IpPermissions"` returns `[]`.

### Step 11 [agent] · W&B secrets in Parameter Store

Read the values from the existing Modal `wandb` secret or W&B settings; do not echo them.

```bash
aws ssm put-parameter --name /iwild/wandb_api_key --type SecureString --value "$WANDB_API_KEY"
aws ssm put-parameter --name /iwild/wandb_project --type String --value "$WANDB_PROJECT"
aws ssm put-parameter --name /iwild/wandb_entity  --type String --value "$WANDB_ENTITY"
```

Standard-tier parameters are free (Secrets Manager is not). Without the key, jobs still run and only W&B is disabled.

**Check:** `aws ssm describe-parameters --parameter-filters Key=Name,Option=BeginsWith,Values=/iwild/ --query "Parameters[].Name"` lists all three.

### Step 12 [agent] · Verify the GPU AMI path

```bash
aws ssm get-parameters-by-path --path /aws/service/deeplearning/ami/x86_64/ \
  --query "Parameters[].Name" --output text | tr '\t' '\n' | grep base-oss | grep 24.04
```

The launcher reads `/aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-24.04/latest/ami-id` (Deep Learning Base OSS Nvidia Driver GPU AMI, Ubuntu 24.04: driver 595 series, runs the torch 2.11 cu128 wheels). If the listed name differs, update `GPU_AMI_PARAM` in `scripts/aws/launch.py`.

**Check:** `aws ssm get-parameter --name <that path> --query Parameter.Value` returns an `ami-…` ID.

### Step 13 [you] · Launcher config in the repo's `.env`

Append to `REPO/.env` (git-ignored, loaded by the launcher):

```
IWILD_AWS_BUCKET=iwild-g30-ACCOUNT_ID
IWILD_AWS_PROFILE=iwild
IWILD_AWS_REGION=us-east-1
IWILD_AWS_SG=iwild-noingress
IWILD_AWS_INSTANCE_PROFILE=iwild-ec2-role
```

Then, in the project `.venv`: `uv pip install boto3` (or `python -m ensurepip && python -m pip install --no-cache-dir boto3`; the uv-made venv has no pip by default). `boto3` is now listed in `requirements-train.txt`.

**Check:** `python scripts/aws/launch.py prices` prints a spot price for each of the five GPU types.

---

## Phase E · Stage the repo

### Step 14 [you or agent, on the laptop] · Commit, then archive HEAD to S3

The scripts went into the working tree on 22 Nov (`scripts/aws/launch.py`, `bootstrap.sh`, `ingest.sh`, plus `boto3` in `requirements-train.txt`) and are not committed yet.

```bash
cd REPO
make lint                                   # project gate (lints iwild/)
git add scripts/aws requirements-train.txt && git commit -m "Add AWS spot launcher"
python scripts/aws/launch.py stage-code     # uploads `git archive HEAD` to code/<sha>.tgz
```

Only committed, tracked files are shipped: untracked notebooks, `data/` and `models/` never leave the laptop. `--allow-dirty` ships uncommitted tracked edits under a `-dirty-` key, but the run records then point to a commit that exists only on your machine. Prefer committing. **Re-run `stage-code` after every commit you want to run**; `launch` refuses a HEAD that has not been staged.

**Check:** `aws s3 ls s3://BUCKET/code/` shows `<sha>.tgz` matching `git rev-parse HEAD`.

---

## Phase F · Stage the data

### Step 15 [agent] · Ingest iWildCam into S3 from inside AWS

Do not upload 15 GB from Kigali. The `ingest` command starts a CPU spot instance in us-east-1 that runs the repo's own `dataset.py download`, `make-ft-csv`, `location-split --seed 42` and `verify` (the same steps as `modal_autoft.py::download_data`), packs `data/` into ~100 tar shards of ~150 MB, and uploads them.

```bash
python scripts/aws/launch.py ingest          # blocks until the instance terminates (≈ 30–60 min)
```

Expected cost: under $1. Log: `s3://BUCKET/data/ingest.log`.

**Check:** `aws s3 ls s3://BUCKET/data/` shows `INGEST_DONE`, `SHA256SUMS`, `files.txt`, and `shards/` holds ~100 `part-NNNN.tar`. `files.txt` should list ≈ 203,000 images under `./raw/iwildcam_v2.0/` plus the CSVs under `./interim/`.

**If it fails at `download`:** the CodaLab endpoint has been unreliable in 2026 (WILDS issue #171). Your verified copy already sits on the Modal volume `iwildcam-data`, so push that instead (fallback below), then rerun `ingest`. `ingest` exits immediately once `INGEST_DONE` exists.

<details><summary>Fallback: Modal volume → S3 (one-off)</summary>

1. [agent] Create a temporary IAM user `iwild-modal-push` with an inline policy allowing only `s3:PutObject` and `s3:AbortMultipartUpload` on `arn:aws:s3:::BUCKET/data/*`, plus an access key.
2. [you] `modal secret create aws-iwild AWS_ACCESS_KEY_ID=… AWS_SECRET_ACCESS_KEY=… AWS_REGION=us-east-1` (add `--environment <env>` if the volume lives outside `main`).
3. Run this from the repo root (save as `scripts/aws/modal_push.py`, do not commit the secret):

```python
import modal

app = modal.App("iwild-push-s3")
vol = modal.Volume.from_name("iwildcam-data")
img = modal.Image.debian_slim().apt_install("curl").run_commands(
    "curl -fsSL https://github.com/peak/s5cmd/releases/download/v2.3.0/"
    "s5cmd_2.3.0_Linux-64bit.tar.gz | tar xz -C /usr/local/bin s5cmd"
)

@app.function(image=img, volumes={"/data": vol}, cpu=8, timeout=3 * 3600,
              secrets=[modal.Secret.from_name("aws-iwild")])
def push(bucket: str):
    import subprocess
    subprocess.run(["bash", "-euo", "pipefail", "-c", f"""
cd /data && find . -type f ! -name '*.tar.gz' | LC_ALL=C sort > /tmp/files.txt
mkdir -p /tmp/lists /tmp/shards && split -l 2000 -d -a 4 /tmp/files.txt /tmp/lists/part-
for l in /tmp/lists/part-*; do tar cf /tmp/shards/$(basename $l).tar -T $l; done
(cd /tmp/shards && sha256sum ./*.tar > /tmp/SHA256SUMS)
s5cmd --numworkers 32 cp '/tmp/shards/*' s3://{bucket}/data/shards/
s5cmd cp /tmp/SHA256SUMS s3://{bucket}/data/SHA256SUMS
s5cmd cp /tmp/files.txt s3://{bucket}/data/files.txt
date | s5cmd pipe s3://{bucket}/data/INGEST_DONE"""], check=True)
```

`modal run scripts/aws/modal_push.py::push --bucket BUCKET`. The Modal volume's root is the data dir (`raw/`, `interim/`), matching what `ingest.sh` packs. Container scratch must hold ~15 GB of shards; if `/tmp` is too small, shard and upload one batch at a time.

4. [agent] **Delete the access key and the user** right after: `aws iam delete-access-key …`, `aws iam delete-user-policy …`, `aws iam delete-user …`.
</details>

### Step 16 [agent] · Shared zeroshot weights (first GPU job, needs Phase C)

Built on AWS rather than uploading the 599 MB file from the laptop:

```bash
python scripts/aws/launch.py launch --run-id zeroshot-vitb16 --max-minutes 40 --cmd \
 'python iwild/modeling/train.py zeroshot --arch ViT-B-16 --pretrained openai && s5cmd cp "$IWILD_MODELS_DIR/zeroshot/*" "s3://$IWILD_S3_BUCKET/models/shared/zeroshot/"'
```

Commands run from the repo root inside the job's venv and see `IWILD_DATA_DIR`, `IWILD_MODELS_DIR`, `IWILD_REPORTS_DIR`, `IWILD_S3_BUCKET`, `IWILD_S3_RUN` and `IWILD_RUN_ID`. Anything under `models/shared/` is copied into every job's `IWILD_MODELS_DIR` at boot.

**Check:** `aws s3 ls s3://BUCKET/models/shared/zeroshot/` shows `clip_vitb16_iwildcam.pt` and `.json`. This is also the first end-to-end proof that quota, AMI, role, data and code staging all work.

---

## Phase G · Smoke test and the G0 timing

### Step 17 [agent] · AutoFT smoke run

```bash
python scripts/aws/launch.py launch --run-id smoke-autoft-01 --max-minutes 45 --cmd \
 "python iwild/modeling/train.py autoft --smoke --run-name smoke --no-init-hparams --workers 4"
python scripts/aws/launch.py state smoke-autoft-01
```

Use `--workers 4` on xlarge sizes (4 vCPUs; Modal used 12).

**Check:** marker `DONE`; `bootstrap.log` shows `nvidia-smi`, the GPU name and the smoke run finishing; `attempts.txt` records the instance type and AZ; `s3://BUCKET/runs/smoke-autoft-01/models/` holds the checkpoints.

### Step 18 [agent] · Resume drill

1. Launch a short real fine-tune detached: `launch --run-id drill-01 --no-watch --max-minutes 60 --cmd "python iwild/modeling/train.py flyp --run-name drill --ft-epochs 2 --resume --workers 4"`.
2. After one epoch has synced (`aws s3 ls s3://BUCKET/runs/drill-01/models/ --recursive`), `launch.py terminate --run-id drill-01 --yes`.
3. Relaunch the **same** `--run-id drill-01` with the same command.

**Check:** the second attempt's `bootstrap.log` resumes from the synced epoch instead of epoch 0, and `attempts.txt` has two lines. The spot-notice path itself (watcher → `INTERRUPTED` → final sync → relaunch) was tested in a local harness; to test it on AWS, use the Fault Injection Service action `aws:ec2:send-spot-instance-interruptions` (needs an FIS role; optional).

### Step 19 [agent] · Measure c (gate G0)

The guidebook's compute plan is in units of c (GPU-hours per proxy training) and cannot be priced until throughput is measured. Once the X0 trainer exists, run one proxy training per candidate instance type with the same seed and record wall time from W&B and `attempts.txt`:

```bash
for t in g6.2xlarge g5.2xlarge; do
  python scripts/aws/launch.py launch --run-id x0-timing-$t --types $t --no-watch --max-minutes 300 \
    --cmd "python <cell trainer> --lane L1 --cell A --seed 0 --resolution 448 --workers 8"
done
```

L1 runs at 448 px (v9 §2), where JPEG decoding on 4 vCPUs is likely to starve the GPU, so the candidates are the 8-vCPU sizes. Watch GPU utilisation once (`aws ssm start-session --target i-…`, then `nvidia-smi dmon`). Pick the type with the lower cost per training, **pin it for the whole lane**, and record it in the X0 pre-registration (`pinned_gpu_type`). Then apply the v9 §8 rule: full benchmark schedule if Tier 1 fits in 60% of the money available, else the 6-epoch proxy at 448.

---

## Phase H · Running the experiment cards

**Run IDs.** One per training, stable across relaunches: `<card>-<lane>-<cell>-s<seed>`, e.g. `x2-l1-ALR-s0`. A relaunch with the same ID restores `runs/<id>/` from S3 and the trainer resumes. A new attempt at the same configuration after a code change gets a new ID.

**What the trainer must do for this to work** (requirements for the X0 trainer still to be built):

1. Read and write only under `IWILD_MODELS_DIR` / `IWILD_REPORTS_DIR` (paths come from `iwild.config`, as now).
2. On start, resume from the latest checkpoint if one exists.
3. Write checkpoints atomically: save to `last.pt.tmp`, then `os.replace` onto `last.pt`, so the five-minute sync never uploads half a file.
4. Checkpoint at least every ~10 minutes of training (per epoch for proxies; every N steps for long epochs).
5. Exit 0 only on success; write the run record JSON (guidebook §8) into `IWILD_REPORTS_DIR`, filling `train_gpu_hours` from `attempts.txt` timestamps and the instance type.

**Pin one GPU type per lane.** The default `--types` list falls back across L4, A10G and T4 GPUs; mixing them inside a lane folds hardware nondeterminism into the noise floor that every threshold depends on. Every launch of a lane, including relaunches of an interrupted run ID, passes the same single type, e.g. `--types g6.2xlarge`. If that type has no capacity, wait or retry later; do not switch types mid-lane. The trainer asserts that `attempts.txt` shows only the pinned type (v9 assertion A11).

**Concurrency.** With 16 approved vCPUs: two 2xlarge jobs (or four xlarge) at once. Launch each with `--no-watch` (returns immediately), or with `--watch` in its own terminal or tmux pane to get automatic relaunch after interruptions. A `VcpuLimitExceeded` error means the quota is full: wait for a job to finish.

```bash
for s in 0 1; do
  python scripts/aws/launch.py launch --run-id x2-l1-A-s$s --types g6.2xlarge --max-minutes 300 \
    --cmd "python <cell trainer> --lane L1 --cell A --seed $s --resolution 448 --workers 8" &
done; wait
```

**Outcomes the launcher acts on** (markers in `runs/<id>/`):

| Marker | Meaning | Launcher with `--watch` |
|---|---|---|
| `DONE` | command exited 0 | stops, success |
| `FAILED` | command exited non-zero | stops; read `bootstrap.log` |
| `TIMEOUT` | `--max-minutes` fired | stops; raise the cap or fix a hang, then relaunch |
| `INTERRUPTED` / none | spot reclaimed | relaunches the same ID (up to `--max-restarts`, default 3) |

**Pull results, not data.** Egress to the internet costs ~$0.09/GB after 100 GB/month. Download only `reports/` (metrics, logits for the bootstrap) and final weights you need: `aws s3 sync s3://BUCKET/runs/<id>/reports ./reports/aws/<id>`.

---

## Operations

**Daily (agent, 1 minute):**

```bash
python scripts/aws/launch.py status          # nothing should be running that you did not launch
python scripts/aws/launch.py cleanup         # stale idle alarms, orphaned volumes, persistent spot requests
aws ce get-cost-and-usage --time-period Start=$(date -d "-7 days" +%F),End=$(date +%F) \
  --granularity DAILY --metrics UnblendedCost --filter '{"Not":{"Dimensions":{"Key":"RECORD_TYPE","Values":["Credit"]}}}'
```

Weekly [you]: Billing → Credits, compare remaining credit with the remaining compute plan.

**Kill switch:** `python scripts/aws/launch.py terminate --all --yes`. Checkpoints already synced survive; relaunch later with the same run IDs.

**End of project teardown** (agent lists, you confirm): terminate all instances; `cleanup`; download what the report needs; `aws s3 rm s3://BUCKET --recursive` and delete the bucket; delete the SSM parameters, the anomaly monitor, the budget (after the final bill), the role and instance profile. Leave the account closed or idle; S3 is the only thing that bills at rest (~$1/month for 50 GB).

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `VcpuLimitExceeded` / `MaxSpotInstanceCountExceeded` | quota 0 or full | Step 7; wait for running jobs |
| every type × AZ reports `InsufficientInstanceCapacity` | spot pools dry at that hour | `prices`; retry later; add `g6e.xlarge` or try `IWILD_AWS_REGION=us-east-2` (needs its own quota and bucket) |
| `UnauthorizedOperation` on RunInstances | budget action fired, or missing `iam:PassRole` | Budgets → action status; Step 2 permission set |
| `FAILED` within minutes, log ends at `s5cmd cp …code…` | HEAD not staged / wrong `--code` | `stage-code` |
| `FAILED`, log ends at `torch.cuda.is_available()` | driver/wheel mismatch | check Step 12's AMI; the launcher pins `torch==2.11.0` cu128 like Modal |
| `FAILED` at `ssm get-parameter` | key missing (non-fatal) or KMS denied | Step 11; add `kms:Decrypt` on the `aws/ssm` key to the role if needed |
| no `bootstrap.log` in S3 at all | instance died before tools installed, or no internet | `aws ec2 get-console-output --instance-id i-… --latest`; subnet must map public IPs |
| idle alarm terminated a healthy job | CPU under 3% for 30 min (GPU-bound with few workers) | relaunch with `--no-idle-alarm` |
| SSO calls fail with expired token | session ended | `aws sso login --profile iwild` |
| `ingest` FAILED at download | CodaLab outage | Step 15 fallback |

## Expected cost (us-east-1, list and observed spot prices Oct–Nov 2026)

| Item | Assumption | Cost |
|---|---|---|
| Spot GPU | 150 h of g6.xlarge/g5.xlarge at ≈ $0.45–0.60/h | $68–90 |
| Boot and idle overhead | +15% (≈ 4–6 min per attempt for tools, venv, data) | $10–14 |
| EBS root, public IPv4 | 100 GB gp3 and $0.005/h per instance-hour | ≈ $3 |
| S3 | 50 GB Standard plus requests | ≈ $2 |
| Ingest, CPU work | c-family spot | $1–3 |
| **Month total** | | **≈ $85–110** |

For scale: 24 trainings of ~1.5 h ≈ $20; 48 proxies of ~0.5 h ≈ $13. To amortise boot overhead on very short proxies, run several seeds inside one job (`--cmd "for s in 0 1 2; do python … --seed $s; done"`), at the price of one interruption costing more work.

## Open items and decisions recorded

- **Credit amount and expiry for F26 are unverified** (2022 was 3 × $50, gated on progress). Set `CREDIT_USD` from the Credits page, not from this note.
- **SkyPilot** (`sky jobs launch --use-spot`) is the alternative if the relaunch loop starts eating time; it needs the same checkpoint-and-resume trainer and runs a small controller VM while jobs exist. Not adopted now, to keep one repo-native launcher that mirrors `modal_autoft.py`.
- Spot prices and interruption rates are third-party snapshots and move hourly; on-demand list prices are stable. Benchmark one epoch per type (Step 19) before committing a sweep.
- Data stays full resolution and identical to the workstation and Modal layout. A pre-resized derived set is a deviation to log if Step 19 shows the GPU starving.
