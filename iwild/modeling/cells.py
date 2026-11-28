"""Cell registry and module composition for the NCS loop recipe (build ticket NCS-GAP-2).

A training cell is written by the modules it contains (compendium Section 4): ``000`` (plain
CE), ``A`` (module-A augmentation on the CE view), ``L`` (weight-tied residual refinement
loop, T=4, zero-initialised), ``U`` (untied x4 FLOP/Param-matched control), ``R`` (clean-view
latent restoration with a stop-gradient target), and ``PL`` (identity-degradation placebo for
R). The canonical cells are 000, A, L, R, L+R, A+L, A+R, A+L+R, U+A, U+R+A and the placebo
A+L+R+PL; this registry composes them from `iwild.modeling.loopkit` and rejects the
later-stage arms (P, K, D, crop, bs, uatt) loudly so they can be added behind the same parser
by their own tickets.

Constants that are never tuned for any arm (compendium Section 4, team runbook Section 10):
T = 4, lambda_R = 1.0, rho = 0.8. The benchmark-default optimiser (Section 11.4, read from
the pinned WILDS commit 4726775: examples/configs/datasets.py key 'iwildcam') is Adam,
lr 3e-5, weight_decay 0.0, batch 16, 12 epochs, no scheduler, transform 'image_base' at
(448, 448). The pinned ``image_base`` body (examples/transforms.py at the same commit) is
Resize(target_resolution) -> ToTensor -> ImageNet-normalize; iWildCam has no
``original_resolution`` attribute in WILDS 2.0.0, so the conditional CenterCrop never fires
and there is NO train-time flip or random crop in the benchmark default.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import nn

from iwild.modeling import loopkit

# ----------------------------------------------------------------------------- constants
N_CLASSES = 182  # WILDS iWildCam v2.0 classes (y < 99999)
T_LOOP = 4  # loop iterates; never tuned (compendium Section 4)
LAMBDA_R = 1.0  # restoration-loss weight; never tuned
RHO = 0.8  # contraction target (stage-2 module K; not trained by this ticket)
LR_DEFAULT = 3e-5  # pinned WILDS iwildcam default (Adam)
WEIGHT_DECAY = 0.0  # pinned WILDS iwildcam default
BATCH_SIZE = 16  # pinned WILDS iwildcam default
EPOCHS_FULL = 12  # pinned WILDS iwildcam full schedule
P_IR = 0.3  # module A: infrared-sim probability on the CE view
P_LOWLIGHT = 0.3  # module A: low-light-sim probability (none with p=0.4)
PROBE_SPLIT_SEED = 30  # seeded sequence-disjoint slab-A probe split (fixed for all runs)

# ImageNet normalization, the second half of the pinned 'image_base' transform.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class LaneSpec:
    """One backbone lane of the compendium's 'Recipe on Three Backbones' table (Section 6)."""

    backbone: str  # loopkit TIMM_NAMES key
    resolution: int  # lane default input resolution
    track_tag: str  # team runbook Section 4 track tags
    base_params_m: float  # compendium Section 6 table, 182-class head
    base_gmacs: dict  # resolution -> GMACs (FlopCounterMode, attention explicit)
    loop_block_params_m: float  # tied loop block params (Section 6 table)


LANES = {
    "L1": LaneSpec(
        backbone="resnet50",
        resolution=448,
        track_tag="nonstandard:arch",
        base_params_m=23.88,
        base_gmacs={448: 16.35, 224: 4.09},
        loop_block_params_m=4.46,
    ),
    "L2": LaneSpec(
        backbone="vit_b16",
        resolution=224,
        track_tag="nonstandard:clip",
        base_params_m=85.94,
        base_gmacs={224: 17.56},
        loop_block_params_m=7.09,
    ),
    "L3": LaneSpec(
        backbone="convnext_t",
        resolution=224,
        track_tag="nonstandard:arch",
        base_params_m=27.96,
        base_gmacs={224: 4.46, 448: 17.82},
        loop_block_params_m=4.76,
    ),
}

# The canonical cell strings of the X2 factorial (compendium Section 9, card X2) plus the
# conditional placebo. The parser accepts any composition of known modules; this list is
# what the current cards pre-register.
CANONICAL_CELLS = (
    "000",
    "A",
    "L",
    "R",
    "L+R",
    "A+L",
    "A+R",
    "A+L+R",
    "U+A",
    "U+R+A",
    "A+L+R+PL",
)

# Later-stage arms (compendium Sections 4.6/4.7 and 5): out of scope for NCS-GAP-2. The
# parser rejects them loudly so a later ticket adds them here, behind the same grammar.
RESERVED_TOKENS = ("P", "K", "D", "crop", "bs", "uatt")


@dataclass(frozen=True)
class CellSpec:
    """A parsed cell: which modules compose it and the resulting loop shape."""

    name: str  # canonical string, e.g. "A+L+R"
    augment: bool  # module A on the cross-entropy view
    loop: str  # "none" | "tied" | "untied" (loopkit adapter mode)
    T: int  # loop iterates (1 for R without L; meaningless when loop == "none")
    restore: bool  # module R: clean-view latent restoration
    placebo: bool  # PL: identity degradation in place of ir/low-light-sim
    extras: tuple = field(default_factory=tuple)  # reserved for later-stage arms

    @property
    def mean_iterates(self) -> float:
        """Loop iterates actually applied per training image (run-record field)."""
        return float(self.T) if self.loop != "none" else 1.0

    @property
    def slug(self) -> str:
        """Filesystem/W&B-safe form, matching falsify_eval's run-id sanitisation."""
        return self.name.replace("+", "")


def parse_cell(name: str) -> CellSpec:
    """Parse a cell string into a CellSpec.

    Grammar: an optional base token ("000" plain CE or "A" augmentation; absent means plain
    CE), an optional loop token ("L" tied T=4 or "U" untied x4), an optional restoration
    token "R" (without a loop token, R means a single tied block at T=1, compendium 4.2),
    and the placebo "PL" (only meaningful with R). Reserved later-stage tokens raise
    NotImplementedError; anything else raises ValueError.
    """
    tokens = name.split("+")
    if any(t == "" for t in tokens):
        raise ValueError(f"cell {name!r}: empty module token")
    reserved = [t for t in tokens if t in RESERVED_TOKENS]
    if reserved:
        raise NotImplementedError(
            f"cell {name!r}: {reserved} are later-stage arms (compendium Sections 4.6/4.7, 5), "
            "out of scope for NCS-GAP-2; add them behind this parser in their own ticket"
        )
    unknown = [t for t in tokens if t not in {"000", "A", "L", "U", "R", "PL"}]
    if unknown:
        raise ValueError(f"cell {name!r}: unknown module token(s) {unknown}")

    augment = "A" in tokens
    if "000" in tokens and (augment or len(tokens) > 1):
        raise ValueError(f"cell {name!r}: '000' is plain training and composes with nothing")
    loop_tokens = [t for t in tokens if t in ("L", "U")]
    if len(loop_tokens) > 1:
        raise ValueError(f"cell {name!r}: L and U are mutually exclusive loop controls")
    restore = "R" in tokens
    placebo = "PL" in tokens
    if placebo and not restore:
        raise ValueError(f"cell {name!r}: placebo PL modifies the restoration loss; needs R")

    if loop_tokens:
        loop = "tied" if loop_tokens[0] == "L" else "untied"
        T = T_LOOP
    elif restore:
        loop, T = "tied", 1  # R without L: a single tied block (compendium 4.2)
    else:
        loop, T = "none", 1
    return CellSpec(name=name, augment=augment, loop=loop, T=T, restore=restore, placebo=placebo)


# ----------------------------------------------------------------------------- model build
def build_cell(lane: str, spec: CellSpec, pretrained: bool = True):
    """Build (timm model, loop adapter) for a lane/cell via loopkit's build API."""
    if lane not in LANES:
        raise ValueError(f"unknown lane {lane!r} (have {sorted(LANES)})")
    return loopkit.build(
        LANES[lane].backbone,
        mode=spec.loop,
        T=spec.T,
        num_classes=N_CLASSES,
        pretrained=pretrained,
    )


def normalize(x: torch.Tensor) -> torch.Tensor:
    """The ImageNet-normalization half of the pinned 'image_base' transform (on [0,1] x)."""
    mean = torch.as_tensor(IMAGENET_MEAN, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    std = torch.as_tensor(IMAGENET_STD, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    return (x - mean) / std


def module_a_view(x: torch.Tensor) -> torch.Tensor:
    """Module A on the CE view: ir-sim p=0.3, low-light-sim p=0.3, none p=0.4 (compendium 4.3).

    x is (B,3,H,W) in [0,1]; the operators draw their per-sample parameters internally
    (loopkit.ir_sim / lowlight_sim), so each selected sample gets an independent draw.
    """
    r = torch.rand(x.shape[0], device=x.device)
    ir_mask, ll_mask = r < P_IR, (r >= P_IR) & (r < P_IR + P_LOWLIGHT)
    out = x.clone()
    if ir_mask.any():
        out[ir_mask] = loopkit.ir_sim(x[ir_mask])
    if ll_mask.any():
        out[ll_mask] = loopkit.lowlight_sim(x[ll_mask])
    return out


def degraded_view(x: torch.Tensor, placebo: bool = False) -> torch.Tensor:
    """The module-R degraded view: ir-sim or low-light-sim chosen uniformly (compendium 4.2).

    The placebo PL replaces the degradation with the clean view: same compute, trivial
    objective (compendium 4.5).
    """
    if placebo:
        return x
    ir_mask = torch.rand(x.shape[0], device=x.device) < 0.5
    out = x.clone()
    if ir_mask.any():
        out[ir_mask] = loopkit.ir_sim(x[ir_mask])
    if (~ir_mask).any():
        out[~ir_mask] = loopkit.lowlight_sim(x[~ir_mask])
    return out


# ----------------------------------------------------------------------------- forward paths
def iterate_features(adapter: loopkit.LoopAdapter, x: torch.Tensor, T: int):
    """Features of every iterate z_0..z_T (loopkit exposes tap/schedule but no such helper).

    z_0 is the trunk tap; z_t is the feature after block application t. Gradients flow.
    """
    z = adapter.tap(x)
    feats = [z]
    for blk in adapter.schedule(T):
        z = blk(z)
        feats.append(z)
    return feats


def iterate_logits(adapter: loopkit.LoopAdapter, feats, spec: CellSpec):
    """Per-iterate logits for deep supervision: CE over t=1..T, weight 1/T (compendium 4.1).

    For a loopless cell (mode "none") this is the plain single-output cross-entropy view.
    """
    if spec.loop == "none":
        return [adapter.finish(feats[0])]
    return [adapter.finish(z) for z in feats[1:]]


def pooled_prelogit(adapter: loopkit.LoopAdapter, z: torch.Tensor) -> torch.Tensor:
    """Pooled pre-logit feature of one iterate (the probe/RankMe array of the eval contract).

    Uses the trunk's own forward_head(pre_logits=True) so the feature is exactly the head's
    input; the ViT adapter applies the final norm first, mirroring its finish().
    """
    model = adapter.model
    if isinstance(adapter, loopkit.ViTAdapter):
        return model.forward_head(model.norm(z), pre_logits=True)
    return model.forward_head(z, pre_logits=True)


def last_iterate(adapter: loopkit.LoopAdapter, x: torch.Tensor, T: int):
    """Inference path: logits and pooled pre-logit feature of the LAST iterate."""
    z = adapter.tap(x)
    for blk in adapter.schedule(T):
        z = blk(z)
    return adapter.finish(z), pooled_prelogit(adapter, z)


# ----------------------------------------------------------------------------- A5/A6/A8 checks
def structural_checks(
    model: nn.Module,
    adapter: loopkit.LoopAdapter,
    spec: CellSpec,
    device: torch.device,
    resolution: int,
) -> dict:
    """Re-assert A5 (zero-init equality), A6 (non-vacuity), A8 (live gradient) on the built
    model with its actual weights, so a silent adapter regression kills the run, not the
    result (compendium Section 9 X0 card; WP2 owns the canonical checks in r0_checks.py).

    Runs in fp32 without autocast; restores every perturbed weight before returning. A8 runs
    in eval mode (gradients flow identically) so the random probe batch cannot pollute the
    trunk's BatchNorm running statistics before training starts.
    """
    model.eval()
    adapter.eval()
    x = torch.randn(1, 3, resolution, resolution, device=device)
    out = {}
    with torch.no_grad():
        ref = model(x)
        d0 = (adapter(x, T=spec.T) - ref).abs().max().item()
        assert d0 < 1e-5, f"A5 zero-init equality failed: max logit diff {d0:.3e} >= 1e-5"
        out["a5_max_logit_diff"] = d0

        scale_params = loopkit.out_scale_params(adapter)
        if scale_params:
            snapshot = [p.detach().clone() for p in scale_params]
            for p in scale_params:
                p.add_(0.05 * torch.randn_like(p))  # random, not constant (LN removes those)
            d1 = (adapter(x, T=spec.T) - ref).abs().max().item()
            for p, s in zip(scale_params, snapshot):
                p.copy_(s)
            assert d1 > 1e-3, f"A6 non-vacuity failed: perturbed diff {d1:.3e} <= 1e-3"
            out["a6_perturbed_diff"] = d1
        else:
            out["a6_perturbed_diff"] = None  # loopless cell: no output scale to perturb

    if scale_params:
        logits = adapter(x, T=spec.T)
        loss = F.cross_entropy(logits, torch.randint(0, N_CLASSES, (1,), device=device))
        loss.backward()
        g = max(p.grad.abs().max().item() for p in scale_params)
        adapter.zero_grad(set_to_none=True)
        assert g > 0, "A8 live-gradient failed: zero gradient on the zeroed output scale"
        out["a8_out_scale_grad"] = g
    else:
        out["a8_out_scale_grad"] = None
    return out
