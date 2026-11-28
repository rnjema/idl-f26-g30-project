"""loopkit: reference adapters for the looped-refinement recipe (NCS program, WP2).

Moved from reports/ascollab/scaffold/loopkit.py into the package so the cell trainer and
the structural checks share one implementation. Provides the weight-tied residual
refinement loop (module L) for the three lanes of the compendium's "Recipe on Three
Backbones" table: ResNet-50 (L1), ConvNeXt-T (L3), ViT-B/16 (L2), plus the augmentation
operators (ir_sim, lowlight_sim) and the stage-2 losses (restore_loss, contractive_loss).

The zero-init contract (assertions A5/A6/A8) is that every adapter is exactly the identity
at step 0: the tied/untied loop blocks end in a zeroed output scale, so the looped model's
logits equal the base model's until training moves that scale. ``build(...,
pretrained=True)`` loads the lane's pretrained init (Section 6: ImageNet for ResNet-50 and
ConvNeXt-T; the CLIP tower for ViT is handled separately and is NOT what timm's default
pretrained config loads — see reports/ascollab/readiness/env_wp2.md).
"""

from __future__ import annotations

import copy

import timm
import torch
import torch.nn.functional as F
from torch import nn

timm.layers.set_fused_attn(False)  # explicit attention so FLOP counters see it


# ----------------------------------------------------------------------------- blocks
class GNBottleneck(nn.Module):
    """ResNet-style bottleneck with GroupNorm so tying across iterates shares no BN stats.

    forward(z) = z + f(z); f ends in a GroupNorm whose affine is zero at init, so the
    block is exactly the identity at step 0.
    """

    def __init__(self, c: int, mid: int, groups: int = 32):
        super().__init__()
        self.conv1 = nn.Conv2d(c, mid, 1, bias=False)
        self.gn1 = nn.GroupNorm(groups, mid)
        self.conv2 = nn.Conv2d(mid, mid, 3, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(groups, mid)
        self.conv3 = nn.Conv2d(mid, c, 1, bias=False)
        self.gn3 = nn.GroupNorm(groups, c)
        nn.init.zeros_(self.gn3.weight)
        nn.init.zeros_(self.gn3.bias)

    def forward(self, z):
        h = F.relu(self.gn1(self.conv1(z)))
        h = F.relu(self.gn2(self.conv2(h)))
        return z + self.gn3(self.conv3(h))

    def out_scale_params(self):
        return [self.gn3.weight]


def _zero_vit_block(blk: nn.Module) -> nn.Module:
    for m in (blk.attn.proj, blk.mlp.fc2):
        nn.init.zeros_(m.weight)
        nn.init.zeros_(m.bias)
    return blk


# ----------------------------------------------------------------------------- adapters
class LoopAdapter(nn.Module):
    """tap(x) -> z0 ; blocks refine z ; finish(z) -> logits. mode in {none, tied, untied}."""

    def __init__(self, model: nn.Module, mode: str = "tied", T: int = 4):
        super().__init__()
        assert mode in {"none", "tied", "untied"}
        self.model, self.mode, self.T = model, mode, T
        n = 0 if mode == "none" else (1 if mode == "tied" else T)
        self.blocks = nn.ModuleList([self.make_block() for _ in range(n)])

    # subclass hooks
    def tap(self, x):
        raise NotImplementedError

    def finish(self, z):
        raise NotImplementedError

    def make_block(self):
        raise NotImplementedError

    def schedule(self, T):
        if self.mode == "none":
            return []
        if self.mode == "tied":
            return [self.blocks[0]] * T
        assert T <= len(self.blocks), "untied control cannot extrapolate in T"
        return list(self.blocks)[:T]

    def forward(self, x, T=None, all_iterates=False):
        T = self.T if T is None else T
        z = self.tap(x)
        outs = [self.finish(z)]
        for blk in self.schedule(T):
            z = blk(z)
            if all_iterates:
                outs.append(self.finish(z))
        if not all_iterates:
            outs = [self.finish(z)]
        return outs if all_iterates else outs[-1]

    def features(self, x, T=None):
        """Pooled pre-logit feature of each iterate (for P, K, R)."""
        raise NotImplementedError

    def loop_param_count(self):
        return sum(p.numel() for p in self.blocks.parameters())


class ResNet50Adapter(LoopAdapter):
    def tap(self, x):
        return self.model.forward_features(x)  # (B,2048,h,w) after layer4

    def finish(self, z):
        return self.model.forward_head(z)

    def make_block(self):
        src = self.model.layer4[-1]
        b = GNBottleneck(2048, 512)
        for n in ("conv1", "conv2", "conv3"):
            getattr(b, n).weight.data.copy_(getattr(src, n).weight.data)
        return b


class ConvNeXtAdapter(LoopAdapter):
    def tap(self, x):
        return self.model.forward_features(x)  # (B,768,h,w) after stage 4

    def finish(self, z):
        return self.model.forward_head(z)

    def make_block(self):
        blk = copy.deepcopy(self.model.stages[-1].blocks[-1])
        assert blk.gamma is not None, "ConvNeXt layer-scale gamma required"
        nn.init.zeros_(blk.gamma)
        return blk


class ViTAdapter(LoopAdapter):
    def tap(self, x):
        m = self.model
        z = m.patch_embed(x)
        z = m._pos_embed(z)
        z = m.patch_drop(z)
        z = m.norm_pre(z)
        return m.blocks(z)  # (B,N,768) before the final norm

    def finish(self, z):
        return self.model.forward_head(self.model.norm(z))

    def make_block(self):
        return _zero_vit_block(copy.deepcopy(self.model.blocks[-1]))


ADAPTERS = {
    "resnet50": ResNet50Adapter,
    "convnext_t": ConvNeXtAdapter,
    "vit_b16": ViTAdapter,
}

TIMM_NAMES = {
    "resnet50": "resnet50",
    "convnext_t": "convnext_tiny",
    "vit_b16": "vit_base_patch16_224",
}


def build(backbone: str, mode: str, T: int = 4, num_classes: int = 182, pretrained=False):
    model = timm.create_model(
        TIMM_NAMES[backbone], pretrained=pretrained, num_classes=num_classes
    ).eval()
    return model, ADAPTERS[backbone](model, mode=mode, T=T)


def out_scale_params(adapter: LoopAdapter):
    ps = []
    for b in adapter.blocks:
        if isinstance(b, GNBottleneck):
            ps += b.out_scale_params()
        elif hasattr(b, "gamma"):
            ps.append(b.gamma)
        else:
            ps += [b.attn.proj.weight, b.mlp.fc2.weight]
    return ps


# ----------------------------------------------------------------------------- operators A
def ir_sim(x, gain=(0.8, 1.2), gamma=(0.7, 1.4), sigma=(0.0, 0.03)):
    """x in [0,1], (B,3,H,W). Luminance replicated to 3 channels, random gain/gamma/noise."""
    B = x.shape[0]
    lum = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).unsqueeze(1)
    u = lambda lo_hi: torch.empty(B, 1, 1, 1, device=x.device).uniform_(*lo_hi)  # noqa: E731
    y = (lum.clamp(1e-4, 1) ** u(gamma)) * u(gain)
    y = y + torch.randn_like(y) * u(sigma)
    return y.clamp(0, 1).expand(-1, 3, -1, -1).contiguous()


def lowlight_sim(x, gain=(0.15, 0.6), gamma=(1.5, 2.5), sigma=(0.01, 0.06)):
    B = x.shape[0]
    u = lambda lo_hi: torch.empty(B, 1, 1, 1, device=x.device).uniform_(*lo_hi)  # noqa: E731
    y = (x.clamp(1e-4, 1) ** u(gamma)) * u(gain)
    y = y + torch.randn_like(y) * u(sigma)
    return y.clamp(0, 1)


# ----------------------------------------------------------------------------- losses
def _flat(z):
    return z.flatten(2) if z.dim() == 4 else z.transpose(1, 2)  # (B,C,N)


def restore_loss(iterates, target):
    """R: mean over iterates of (1 - cosine) per location to a stop-gradient clean target."""
    tgt = _flat(target.detach())
    loss = 0.0
    for z in iterates:
        loss = loss + (1 - F.cosine_similarity(_flat(z), tgt, dim=1)).mean()
    return loss / len(iterates)


def contractive_loss(pooled, rho=0.8, eps=1e-6):
    """K: penalise angular step growth d_{t+1} > rho * d_t between consecutive iterates."""
    u = [F.normalize(p, dim=-1) for p in pooled]
    d = [torch.acos((u[t] * u[t + 1]).sum(-1).clamp(-1 + eps, 1 - eps)) for t in range(len(u) - 1)]
    if len(d) < 2:
        return pooled[0].new_zeros(())
    return sum(F.relu(d[t + 1] - rho * d[t]).pow(2).mean() for t in range(len(d) - 1))
