"""AWS launcher for iWildCam jobs: one-time spot GPU instances, data and checkpoints on S3.

The AWS counterpart of scripts/modal_autoft.py, for the many short paired runs. Each job
is a fresh spot instance that pulls code + data shards from S3, restores any checkpoints
of the same RUN_ID, runs one shell command, syncs the run directory back to S3 and
terminates itself. See reports/ascollab/aws_setup_runbook.md for the account setup.

Configuration comes from the environment or the git-ignored .env at the repo root:

    IWILD_AWS_BUCKET=iwild-g30-<suffix>     (required)
    IWILD_AWS_PROFILE=iwild                 (AWS CLI profile; default "iwild")
    IWILD_AWS_REGION=us-east-1
    IWILD_AWS_SG=iwild-noingress            (security group name or sg- id)
    IWILD_AWS_INSTANCE_PROFILE=iwild-ec2-role

Typical use (from the repo root, inside the project .venv):

    python scripts/aws/launch.py stage-code
    python scripts/aws/launch.py ingest                      # once: dataset -> S3 shards
    python scripts/aws/launch.py launch --run-id smoke-01 --max-minutes 45 \\
        --cmd "python iwild/modeling/train.py autoft --smoke --run-name smoke \\
            --no-init-hparams --workers 4"
    python scripts/aws/launch.py status
    python scripts/aws/launch.py state smoke-01
    python scripts/aws/launch.py terminate --all
"""

import os
import re
import subprocess
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import boto3
import botocore
import typer
from dotenv import load_dotenv
from loguru import logger

PROJ_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJ_ROOT / ".env")

app = typer.Typer(help=__doc__.split("\n\n")[0], no_args_is_help=True)

PROFILE = os.getenv("IWILD_AWS_PROFILE", "iwild")
REGION = os.getenv("IWILD_AWS_REGION", "us-east-1")
BUCKET = os.getenv("IWILD_AWS_BUCKET", "")
SECURITY_GROUP = os.getenv("IWILD_AWS_SG", "iwild-noingress")
INSTANCE_PROFILE = os.getenv("IWILD_AWS_INSTANCE_PROFILE", "iwild-ec2-role")

# Keep in sync with the Modal image pins in scripts/modal_autoft.py.
TORCH_PINS = "torch==2.11.0 torchvision==0.26.0"
TORCH_INDEX = "https://download.pytorch.org/whl/cu128"

GPU_TYPES = "g6.xlarge,g5.xlarge,g6.2xlarge,g5.2xlarge,g4dn.2xlarge"
CPU_TYPES = "c6i.xlarge,c7i.xlarge,m6i.xlarge,c5.xlarge"
GPU_AMI_PARAM = (
    "/aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-24.04/latest/ami-id"
)
CPU_AMI_PARAM = "/aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-x86_64"

# Capacity / placement errors: try the next instance type or subnet.
RETRYABLE = {
    "InsufficientInstanceCapacity",
    "InsufficientCapacity",
    "SpotMaxPriceTooLow",
    "Unsupported",
    "InvalidParameterValue",  # e.g. instance type not offered in this AZ
}
MARKERS = ("DONE", "FAILED", "TIMEOUT", "INTERRUPTED")

# Capacity wait when a lane pins one --types entry and the pool is dry (runbook Phase H:
# "wait or retry later; do not switch types mid-lane"). 12 x 5 min = 1 h per attempt.
CAPACITY_RETRIES = 12
CAPACITY_WAIT_S = 300


class NoSpotCapacityError(RuntimeError):
    """Every type x subnet combination returned a capacity error; retry later."""


# ---- AWS plumbing --------------------------------------------------------------------


def _session() -> boto3.Session:
    # Explicit profile_name makes botocore prefer the profile's SSO provider over env
    # credentials; when env creds are injected (e.g. the creds bridge while the SSO token
    # is expired), build an unprofiled session so the env provider wins.
    if os.environ.get("AWS_ACCESS_KEY_ID"):
        return boto3.Session(region_name=REGION)
    return boto3.Session(profile_name=PROFILE, region_name=REGION)


def _require_bucket() -> str:
    if not BUCKET:
        raise typer.BadParameter("set IWILD_AWS_BUCKET in .env or the environment")
    return BUCKET


def _ami(ssm, param: str) -> str:
    return ssm.get_parameter(Name=param)["Parameter"]["Value"]


def _default_subnets(ec2) -> list[str]:
    vpcs = ec2.describe_vpcs(Filters=[{"Name": "is-default", "Values": ["true"]}])["Vpcs"]
    if not vpcs:
        raise RuntimeError(f"no default VPC in {REGION}; create one: aws ec2 create-default-vpc")
    subnets = ec2.describe_subnets(Filters=[{"Name": "vpc-id", "Values": [vpcs[0]["VpcId"]]}])[
        "Subnets"
    ]
    public = [s["SubnetId"] for s in subnets if s.get("MapPublicIpOnLaunch")]
    if not public:
        raise RuntimeError(
            f"no default-VPC subnet in {REGION} maps public IPs (runbook step 3); jobs "
            "would have no internet for pip/W&B"
        )
    return public


def _security_group_id(ec2) -> str:
    if SECURITY_GROUP.startswith("sg-"):
        return SECURITY_GROUP
    filters = [{"Name": "group-name", "Values": [SECURITY_GROUP]}]
    vpcs = ec2.describe_vpcs(Filters=[{"Name": "is-default", "Values": ["true"]}])["Vpcs"]
    if vpcs:  # same name can exist in several VPCs; only the default VPC is usable here
        filters.append({"Name": "vpc-id", "Values": [vpcs[0]["VpcId"]]})
    groups = ec2.describe_security_groups(Filters=filters)["SecurityGroups"]
    if not groups:
        raise RuntimeError(f"security group {SECURITY_GROUP!r} not found (runbook step 10)")
    return groups[0]["GroupId"]


def _root_device(ec2, ami: str, min_gb: int) -> tuple[str, int]:
    image = ec2.describe_images(ImageIds=[ami])["Images"][0]
    snap_gb = next(
        (
            m["Ebs"]["VolumeSize"]
            for m in image["BlockDeviceMappings"]
            if m["DeviceName"] == image["RootDeviceName"] and "Ebs" in m
        ),
        0,
    )
    return image["RootDeviceName"], max(min_gb, snap_gb)


def _render(template: str, **values: str) -> str:
    text = (Path(__file__).parent / template).read_text()
    cmd = values.pop("CMD", None)
    for key, value in values.items():
        text = text.replace(f"__{key}__", value)
    # Check before substituting CMD so a user command containing __X__ is not flagged.
    body = text.replace("__CMD__", "") if cmd is not None else text
    leftover = sorted(set(re.findall(r"__[A-Z][A-Z0-9_]*__", body)))
    if leftover:
        raise RuntimeError(f"unrendered tokens in {template}: {leftover}")
    if cmd is not None:
        text = text.replace("__CMD__", cmd)
    if len(text.encode()) > 16_000:
        raise RuntimeError("user-data exceeds EC2's 16 KB limit; shorten --cmd")
    return text


def _launch_spot(
    sess: boto3.Session,
    *,
    run_id: str,
    user_data: str,
    ami_param: str,
    types: list[str],
    root_gb: int,
    role_tag: str,
) -> tuple[str, str]:
    """Launch one one-time spot instance, trying each type x subnet. Returns (id, type)."""
    ec2 = sess.client("ec2")
    ami = _ami(sess.client("ssm"), ami_param)
    root_name, root_size = _root_device(ec2, ami, root_gb)
    subnets, sg = _default_subnets(ec2), _security_group_id(ec2)
    tags = [
        {"Key": "project", "Value": "iwild"},
        {"Key": "run_id", "Value": run_id},
        {"Key": "role", "Value": role_tag},
        {"Key": "Name", "Value": f"iwild-{run_id}"},
    ]
    for itype in types:
        for subnet in subnets:
            try:
                resp = ec2.run_instances(
                    ImageId=ami,
                    InstanceType=itype,
                    MinCount=1,
                    MaxCount=1,
                    SubnetId=subnet,
                    SecurityGroupIds=[sg],
                    IamInstanceProfile={"Name": INSTANCE_PROFILE},
                    UserData=user_data,
                    InstanceInitiatedShutdownBehavior="terminate",
                    InstanceMarketOptions={
                        "MarketType": "spot",
                        "SpotOptions": {
                            "SpotInstanceType": "one-time",
                            "InstanceInterruptionBehavior": "terminate",
                        },
                    },
                    MetadataOptions={
                        "HttpTokens": "required",
                        "HttpEndpoint": "enabled",
                        "HttpPutResponseHopLimit": 2,
                    },
                    BlockDeviceMappings=[
                        {
                            "DeviceName": root_name,
                            "Ebs": {
                                "VolumeSize": root_size,
                                "VolumeType": "gp3",
                                "DeleteOnTermination": True,
                            },
                        }
                    ],
                    TagSpecifications=[
                        {"ResourceType": rt, "Tags": tags}
                        for rt in ("instance", "volume", "spot-instances-request")
                    ],
                )
            except botocore.exceptions.ClientError as exc:
                code = exc.response["Error"]["Code"]
                if code in RETRYABLE:
                    logger.warning(f"{itype} in {subnet}: {code}; trying next")
                    continue
                if code in ("VcpuLimitExceeded", "MaxSpotInstanceCountExceeded"):
                    raise RuntimeError(
                        f"{code}: spot vCPU quota exhausted (runbook step 4: L-3819A6DF for G "
                        "types). Wait for running jobs or request more."
                    ) from exc
                raise
            iid = resp["Instances"][0]["InstanceId"]
            logger.success(f"launched {iid} ({itype}) in {subnet} for {run_id}")
            return iid, itype
    raise NoSpotCapacityError("no spot capacity for any type/AZ; retry later or widen --types")


def _live_instance_for_run(sess: boto3.Session, run_id: str) -> str | None:
    """Instance ID of a pending/running instance already tagged with this run_id, if any."""
    resp = sess.client("ec2").describe_instances(
        Filters=[
            {"Name": "tag:project", "Values": ["iwild"]},
            {"Name": "tag:run_id", "Values": [run_id]},
            {"Name": "instance-state-name", "Values": ["pending", "running"]},
        ]
    )
    for res in resp.get("Reservations", []):
        for inst in res.get("Instances", []):
            return inst["InstanceId"]
    return None


def _launch_with_capacity_retry(sess: boto3.Session, *, watch: bool, **kwargs) -> str:
    """Launch, waiting out dry spot pools when watching (a pinned lane must not switch types)."""
    for wait in range(CAPACITY_RETRIES + 1):
        try:
            iid, _ = _launch_spot(sess, **kwargs)
            return iid
        except NoSpotCapacityError:
            if not watch or wait == CAPACITY_RETRIES:
                raise
            logger.warning(
                f"no spot capacity; waiting {CAPACITY_WAIT_S}s "
                f"(retry {wait + 1}/{CAPACITY_RETRIES})"
            )
            time.sleep(CAPACITY_WAIT_S)
    raise AssertionError("unreachable")


def _account_id(sess: boto3.Session) -> str:
    return sess.client("sts").get_caller_identity()["Account"]


def _idle_alarm(sess: boto3.Session, iid: str) -> None:
    """Terminate the instance if CPU stays under 3% for 30 min (hung-job backstop)."""
    name = f"iwild-idle-{iid}"
    sess.client("cloudwatch").put_metric_alarm(
        AlarmName=name,
        Namespace="AWS/EC2",
        MetricName="CPUUtilization",
        Dimensions=[{"Name": "InstanceId", "Value": iid}],
        Statistic="Average",
        Period=300,
        EvaluationPeriods=6,
        Threshold=3.0,
        ComparisonOperator="LessThanThreshold",
        TreatMissingData="notBreaching",
        AlarmActions=[f"arn:aws:automate:{REGION}:ec2:terminate"],
    )
    try:  # runbook rule 3: every resource carries project=iwild
        sess.client("cloudwatch").tag_resource(
            ResourceARN=f"arn:aws:cloudwatch:{REGION}:{_account_id(sess)}:alarm:{name}",
            Tags=[{"Key": "project", "Value": "iwild"}],
        )
    except botocore.exceptions.ClientError as exc:
        logger.warning(f"could not tag alarm {name}: {exc}")


def _delete_idle_alarm(sess: boto3.Session, iid: str) -> None:
    sess.client("cloudwatch").delete_alarms(AlarmNames=[f"iwild-idle-{iid}"])


def _markers(sess: boto3.Session, prefix: str, names) -> set[str]:
    s3 = sess.client("s3")
    found = set()
    for name in names:
        try:
            s3.head_object(Bucket=_require_bucket(), Key=f"{prefix}/{name}")
            found.add(name)
        except botocore.exceptions.ClientError:
            pass
    return found


def _wait_terminated(sess: boto3.Session, iid: str, max_minutes: int) -> None:
    # botocore's instance_terminated waiter treats `pending` as a terminal failure,
    # and every fresh spot instance is pending at launch — poll describe-instances
    # directly instead (empty Reservations covers the post-RunInstances NotFound race).
    ec2 = sess.client("ec2")
    for _ in range(max_minutes + 30):
        state = (
            ec2.describe_instances(InstanceIds=[iid])
            .get("Reservations", [{}])[0]
            .get("Instances", [{}])[0]
            .get("State", {})
            .get("Name", "")
        )
        if state == "terminated":
            return
        time.sleep(60)
    raise botocore.exceptions.WaiterError(
        "InstanceTerminated", f"{iid} not terminated within the cap", {}
    )


def _git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=PROJ_ROOT, text=True).strip()


def _head_code_key() -> str:
    return f"code/{_git('rev-parse', 'HEAD')}.tgz"


def _check_code(sess: boto3.Session, code_key: str) -> None:
    try:
        sess.client("s3").head_object(Bucket=_require_bucket(), Key=code_key)
    except botocore.exceptions.ClientError:
        raise typer.BadParameter(f"s3://{BUCKET}/{code_key} missing; run stage-code first")


# ---- commands ------------------------------------------------------------------------


@app.command("stage-code")
def stage_code(
    allow_dirty: bool = typer.Option(
        False, help="Archive uncommitted tracked changes too (key gets a -dirty suffix)."
    ),
) -> None:
    """Upload `git archive` of HEAD to s3://BUCKET/code/<sha>.tgz (untracked files excluded)."""
    sess = _session()
    head = _git("rev-parse", "HEAD")
    dirty = subprocess.run(["git", "diff", "--quiet", "HEAD"], cwd=PROJ_ROOT).returncode != 0
    ref, key = head, f"code/{head}.tgz"
    if dirty:
        if not allow_dirty:
            raise typer.BadParameter("working tree has uncommitted changes: commit them first")
        ref = _git("stash", "create")  # a commit object holding the tracked changes
        key = f"code/{head}-dirty-{ref[:8]}.tgz"
        logger.warning(f"archiving uncommitted changes as {key}; record this in run records")
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "code.tgz"
        subprocess.run(
            ["git", "archive", "--format=tar.gz", "-o", str(archive), ref],
            cwd=PROJ_ROOT,
            check=True,
        )
        sess.client("s3").upload_file(
            str(archive), _require_bucket(), key, ExtraArgs={"Tagging": "project=iwild"}
        )
    logger.success(f"staged s3://{BUCKET}/{key}")
    typer.echo(key)


@app.command()
def launch(
    run_id: str = typer.Option(..., help="Unique per job; relaunches of it resume from S3."),
    cmd: str = typer.Option(..., help="Shell command run from the repo root on the instance."),
    code: str = typer.Option("", help="S3 code key (default: code/<HEAD sha>.tgz)."),
    max_minutes: int = typer.Option(240, help="Hard wall-clock cap per attempt."),
    types: str = typer.Option(GPU_TYPES, help="Comma-separated fallback order."),
    root_gb: int = typer.Option(100, help="Root EBS gp3 size (data lives on NVMe)."),
    watch: bool = typer.Option(True, help="Block, and relaunch after spot interruptions."),
    max_restarts: int = typer.Option(3, help="Relaunches after interruptions (--watch only)."),
    idle_alarm: bool = typer.Option(True, help="CloudWatch alarm terminating idle instances."),
) -> None:
    """Run one job on a spot GPU instance; with --watch, resume it after interruptions."""
    sess = _session()
    code_key = code or _head_code_key()
    _check_code(sess, code_key)
    dirty = subprocess.run(["git", "diff", "--quiet", "HEAD"], cwd=PROJ_ROOT).returncode != 0
    if not code and dirty:
        logger.warning(
            f"working tree has uncommitted changes; the job runs committed HEAD ({code_key}), "
            "not your edits — commit and re-run stage-code to ship them"
        )
    user_data = _render(
        "bootstrap.sh",
        BUCKET=_require_bucket(),
        REGION=REGION,
        RUN_ID=run_id,
        CODE_KEY=code_key,
        MAX_MINUTES=str(max_minutes),
        TORCH_PINS=TORCH_PINS,
        TORCH_INDEX=TORCH_INDEX,
        CMD=cmd,
    )
    prefix = f"runs/{run_id}"
    for attempt in range(max_restarts + 1):
        existing = _live_instance_for_run(sess, run_id)
        if existing:
            # e.g. this launcher died on lapsed credentials mid-run and the driver retried
            # after a refresh — adopt the still-running attempt instead of double-launching
            logger.warning(f"{run_id}: live instance {existing} already running; adopting it")
            iid = existing
        else:
            try:
                iid = _launch_with_capacity_retry(
                    sess,
                    watch=watch,
                    run_id=run_id,
                    user_data=user_data,
                    ami_param=GPU_AMI_PARAM,
                    types=types.split(","),
                    root_gb=root_gb,
                    role_tag="train",
                )
            except RuntimeError as exc:
                logger.error(str(exc))
                raise typer.Exit(1) from exc
        if idle_alarm:
            _idle_alarm(sess, iid)
        if not watch:
            typer.echo(f"{iid}  (detached; check with: state {run_id})")
            return
        logger.info(f"attempt {attempt}: waiting for {iid} to finish (Ctrl-C leaves it running)")
        try:
            _wait_terminated(sess, iid, max_minutes)
        except botocore.exceptions.WaiterError:
            logger.error(
                f"{iid} not terminated after {max_minutes + 30} min; leaving it and its idle "
                f"alarm in place. Check `status` / `state {run_id}`, or stop it with "
                f"`terminate --run-id {run_id}`."
            )
            raise typer.Exit(2)
        if idle_alarm:
            _delete_idle_alarm(sess, iid)
        found = _markers(sess, prefix, MARKERS)
        if "DONE" in found:
            logger.success(f"{run_id} done: s3://{BUCKET}/{prefix}/")
            return
        if "FAILED" in found or "TIMEOUT" in found:
            logger.error(f"{run_id}: {sorted(found)}; see s3://{BUCKET}/{prefix}/bootstrap.log")
            raise typer.Exit(1)
        logger.warning(f"{run_id} ended without DONE ({sorted(found) or 'no marker'}); relaunch")
    logger.error(f"{run_id}: gave up after {max_restarts} relaunches")
    raise typer.Exit(1)


@app.command()
def ingest(
    code: str = typer.Option("", help="S3 code key (default: code/<HEAD sha>.tgz)."),
    max_minutes: int = typer.Option(180),
    types: str = typer.Option(CPU_TYPES),
    root_gb: int = typer.Option(150, help="Tarball + extraction + shards need ~70 GB."),
) -> None:
    """Download iWildCam v2.0 on an in-region CPU spot instance and upload tar shards to S3."""
    sess = _session()
    code_key = code or _head_code_key()
    _check_code(sess, code_key)
    if _markers(sess, "data", ["INGEST_DONE"]):
        logger.info(f"s3://{BUCKET}/data/INGEST_DONE exists; delete it to re-ingest")
        return
    user_data = _render(
        "ingest.sh",
        BUCKET=_require_bucket(),
        REGION=REGION,
        CODE_KEY=code_key,
        MAX_MINUTES=str(max_minutes),
        TORCH_PINS=TORCH_PINS,
    )
    try:
        iid, _ = _launch_spot(
            sess,
            run_id="ingest",
            user_data=user_data,
            ami_param=CPU_AMI_PARAM,
            types=types.split(","),
            root_gb=root_gb,
            role_tag="ingest",
        )
    except RuntimeError as exc:
        logger.error(str(exc))
        raise typer.Exit(1) from exc
    logger.info(f"waiting for {iid}; log lands at s3://{BUCKET}/data/ingest.log")
    try:
        _wait_terminated(sess, iid, max_minutes)
    except botocore.exceptions.WaiterError as exc:
        logger.error(
            f"wait for {iid} failed: {exc}; check `status` and "
            f"s3://{BUCKET}/data/ingest.log, or stop it with `terminate --run-id ingest`."
        )
        raise typer.Exit(2)
    found = _markers(sess, "data", ["INGEST_DONE", "INGEST_FAILED"])
    if "INGEST_DONE" in found:
        logger.success("dataset shards are in S3")
    else:
        logger.error(f"ingest did not finish ({sorted(found)}); read data/ingest.log")
        raise typer.Exit(1)


@app.command()
def status() -> None:
    """List iwild instances that are not terminated (pending, running, stopping, stopped)."""
    ec2 = _session().client("ec2")
    live = ["pending", "running", "stopping", "stopped", "shutting-down"]
    res = ec2.describe_instances(
        Filters=[
            {"Name": "tag:project", "Values": ["iwild"]},
            {"Name": "instance-state-name", "Values": live},
        ]
    )["Reservations"]
    rows = [i for r in res for i in r["Instances"]]
    if not rows:
        typer.echo("no live iwild instances")
    for inst in rows:
        tags = {t["Key"]: t["Value"] for t in inst.get("Tags", [])}
        typer.echo(
            f"{inst['InstanceId']}  {tags.get('run_id', '?'):<24} {inst['InstanceType']:<13} "
            f"{inst['Placement']['AvailabilityZone']:<11} {inst['State']['Name']:<13} "
            f"since {inst['LaunchTime']:%Y-%m-%d %H:%M}Z"
        )


@app.command()
def state(run_id: str) -> None:
    """Show a run's markers, attempts and the tail of its bootstrap log from S3."""
    sess = _session()
    prefix = f"runs/{run_id}"
    typer.echo(f"markers: {sorted(_markers(sess, prefix, MARKERS)) or 'none'}")
    s3 = sess.client("s3")
    for name, tail in (("attempts.txt", 20), ("bootstrap.log", 25)):
        try:
            body = s3.get_object(Bucket=_require_bucket(), Key=f"{prefix}/{name}")["Body"]
            lines = body.read().decode(errors="replace").splitlines()
            typer.echo(f"--- {name} (last {tail} lines)")
            typer.echo("\n".join(lines[-tail:]))
        except botocore.exceptions.ClientError:
            typer.echo(f"--- {name}: not synced yet")


@app.command()
def terminate(
    run_id: str = typer.Option("", help="Terminate the instances of this run."),
    all_: bool = typer.Option(False, "--all", help="Terminate every iwild instance."),
    yes: bool = typer.Option(False, "--yes", help="Skip the confirmation prompt."),
) -> None:
    """Kill switch: terminate iwild instances (checkpoints already on S3 survive)."""
    if not run_id and not all_:
        raise typer.BadParameter("pass --run-id or --all")
    ec2 = _session().client("ec2")
    filters = [
        {"Name": "tag:project", "Values": ["iwild"]},
        {"Name": "instance-state-name", "Values": ["pending", "running", "stopping", "stopped"]},
    ]
    if run_id:
        filters.append({"Name": "tag:run_id", "Values": [run_id]})
    res = ec2.describe_instances(Filters=filters)["Reservations"]
    ids = [i["InstanceId"] for r in res for i in r["Instances"]]
    if not ids:
        typer.echo("nothing to terminate")
        return
    if not yes:
        typer.confirm(f"terminate {ids}?", abort=True)
    ec2.terminate_instances(InstanceIds=ids)
    logger.success(f"terminating {ids}")


@app.command()
def prices(types: str = typer.Option(GPU_TYPES)) -> None:
    """Latest spot price per instance type (cheapest AZ) in the configured region."""
    ec2 = _session().client("ec2")
    since = datetime.now(timezone.utc) - timedelta(hours=3)
    for itype in types.split(","):
        hist = ec2.describe_spot_price_history(
            InstanceTypes=[itype], ProductDescriptions=["Linux/UNIX"], StartTime=since
        )["SpotPriceHistory"]
        latest: dict[str, float] = {}
        for h in sorted(hist, key=lambda h: h["Timestamp"]):
            latest[h["AvailabilityZone"]] = float(h["SpotPrice"])
        if latest:
            az, price = min(latest.items(), key=lambda kv: kv[1])
            typer.echo(f"{itype:<13} ${price:.3f}/h  ({az}; {len(latest)} AZs)")
        else:
            typer.echo(f"{itype:<13} no recent price")


@app.command()
def cleanup() -> None:
    """Remove stale idle alarms; report orphaned volumes and open spot requests."""
    sess = _session()
    ec2, cw = sess.client("ec2"), sess.client("cloudwatch")
    alarms = cw.describe_alarms(AlarmNamePrefix="iwild-idle-")["MetricAlarms"]
    stale = []
    for alarm in alarms:
        iid = alarm["AlarmName"].removeprefix("iwild-idle-")
        try:
            inst = ec2.describe_instances(InstanceIds=[iid])["Reservations"][0]["Instances"][0]
            if inst["State"]["Name"] == "terminated":
                stale.append(alarm["AlarmName"])
        except (botocore.exceptions.ClientError, IndexError):
            stale.append(alarm["AlarmName"])
    if stale:
        cw.delete_alarms(AlarmNames=stale)
    typer.echo(f"deleted {len(stale)} stale idle alarms")
    vols = ec2.describe_volumes(Filters=[{"Name": "status", "Values": ["available"]}])["Volumes"]
    typer.echo(f"unattached EBS volumes (billed until deleted): {[v['VolumeId'] for v in vols]}")
    reqs = ec2.describe_spot_instance_requests(
        Filters=[{"Name": "state", "Values": ["open", "active"]}]
    )["SpotInstanceRequests"]
    persistent = [r["SpotInstanceRequestId"] for r in reqs if r.get("Type") == "persistent"]
    typer.echo(f"persistent spot requests (cancel these): {persistent}")


if __name__ == "__main__":
    app()
