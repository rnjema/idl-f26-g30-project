"""R0 structural checks: zero-init equality, non-vacuity, live gradients, params and MACs.

Repo home of reports/ascollab/scaffold/r0_checks.py (compendium WP2). loopkit is imported
from its package home (iwild/modeling/loopkit.py) and the protocol rules are asserted in
code, per the compendium's assertion list:

- A5 zero-init equality: max logit difference < 1e-5, tied T in {1,2,4,8}, untied T <= 4
- A6 non-vacuity: a random output-scale perturbation raises the difference above 1e-3
- A8 gradient on the zeroed output scale is non-zero (the loop can leave identity)
- A9 parameters and GMACs within 2% of the Section 6 table ("The Recipe on Three
  Backbones"), 182-class head, attention explicit (timm fused attention is disabled in
  loopkit so the FLOP counter sees it)

Exits non-zero if any assertion fails. Run with --pretrained to repeat the checks with
the lane inits loaded (WP2 "done when": A5, A6, A8, A9 pass with pretrained ResNet-50
weights). Weights download to $TORCH_HOME, which iwild.config points at models/hub/.
"""

import sys

import torch
import typer
from torch.utils.flop_counter import FlopCounterMode

from iwild.modeling import loopkit as lk

# Section 6 reference ("The Recipe on Three Backbones"): base params, loop-block params
# (tied / untied x4) in millions, and base GMACs per resolution, 182-class head.
REF = {
    "resnet50": {
        "params_m": 23.88,
        "tied_m": 4.46,
        "untied_m": 17.85,
        "gmacs": {448: 16.35, 224: 4.09},
    },
    "convnext_t": {
        "params_m": 27.96,
        "tied_m": 4.76,
        "untied_m": 19.05,
        "gmacs": {224: 4.46, 448: 17.82},
    },
    "vit_b16": {
        "params_m": 85.94,
        "tied_m": 7.09,
        "untied_m": 28.35,
        "gmacs": {224: 17.56},
    },
}
A9_TOL = 0.02
A5_MAX = 1e-5
A6_MIN = 1e-3
LANES = {"resnet50": [448, 224], "convnext_t": [224, 448], "vit_b16": [224]}

FAILURES = []


def check(name, ok, detail):
    print(f"    [{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    if not ok:
        FAILURES.append(name)


def macs(m, x, **kw):
    with FlopCounterMode(display=False) as fc, torch.no_grad():
        m(x, **kw)
    return fc.get_total_flops() / 2


def count(m):
    return sum(p.numel() for p in m.parameters())


def within_ref(value, ref):
    return abs(value - ref) <= A9_TOL * ref


def structure_and_cost(pretrained):
    tag = "pretrained" if pretrained else "random init"
    print(f"== structure and cost ({tag}; MACs by FlopCounterMode, attention explicit) ==")
    for bb, ress in LANES.items():
        for res in ress:
            x = torch.randn(1, 3, res, res)
            model, base = lk.build(bb, "none", pretrained=pretrained)
            p0, m0 = count(base), macs(base, x)
            _, tied = lk.build(bb, "tied", T=4, pretrained=pretrained)
            _, unt = lk.build(bb, "untied", T=4, pretrained=pretrained)
            # share weights so the comparison is the same backbone
            tied.model = unt.model = model
            pl_t, pl_u = tied.loop_param_count(), unt.loop_param_count()
            row = [f"{bb}@{res}", f"base params {p0 / 1e6:.2f}M", f"GMACs {m0 / 1e9:.2f}"]
            row.append(f"loop block {pl_t / 1e6:.2f}M (tied) / {pl_u / 1e6:.2f}M (untied x4)")
            for T in (1, 2, 4, 8):
                mt = macs(tied, x, T=T)
                row.append(f"T={T}: +{100 * (mt - m0) / m0:.1f}% MACs")
            print(" | ".join(row))
            pct_t, pct_u = 100 * pl_t / p0, 100 * pl_u / p0
            print(f"    params: tied +{pct_t:.1f}%  untied4 +{pct_u:.1f}% of base")
            r = REF[bb]
            check(
                f"A9 {bb} base params",
                within_ref(p0 / 1e6, r["params_m"]),
                f"{p0 / 1e6:.2f}M vs ref {r['params_m']:.2f}M",
            )
            check(
                f"A9 {bb} tied loop params",
                within_ref(pl_t / 1e6, r["tied_m"]),
                f"{pl_t / 1e6:.2f}M vs ref {r['tied_m']:.2f}M",
            )
            check(
                f"A9 {bb} untied x4 params",
                within_ref(pl_u / 1e6, r["untied_m"]),
                f"{pl_u / 1e6:.2f}M vs ref {r['untied_m']:.2f}M",
            )
            check(
                f"A9 {bb}@{res} GMACs",
                within_ref(m0 / 1e9, r["gmacs"][res]),
                f"{m0 / 1e9:.2f} vs ref {r['gmacs'][res]:.2f}",
            )


def zero_init_equality(pretrained):
    tag = "pretrained" if pretrained else "eval, fp32"
    print(f"\n== zero-init equality ({tag}): max |logits_loop - logits_base| ==")
    for bb in LANES:
        x = torch.randn(2, 3, 224, 224)
        model, base = lk.build(bb, "none", pretrained=pretrained)
        with torch.no_grad():
            ref = model(x)
            d_base = (base(x) - ref).abs().max().item()
            check(f"A5 {bb} adapter-vs-timm", d_base < A5_MAX, f"{d_base:.1e}")
            out = [f"{bb}: adapter vs timm {d_base:.1e}"]
            for mode in ("tied", "untied"):
                ad = lk.ADAPTERS[bb](model, mode=mode, T=4)
                for T in (1, 2, 4):
                    d = (ad(x, T=T) - ref).abs().max().item()
                    check(f"A5 {bb} {mode} T={T}", d < A5_MAX, f"{d:.1e}")
                    out.append(f"{mode} T={T}: {d:.1e}")
                if mode == "tied":
                    d8 = (ad(x, T=8) - ref).abs().max().item()
                    check(f"A5 {bb} tied T=8", d8 < A5_MAX, f"{d8:.1e}")
                    out.append(f"tied T=8: {d8:.1e}")
        print(" | ".join(out))


def non_vacuity(pretrained):
    print("\n== non-vacuity: perturb the output scale; the assertion must now fail ==")
    for bb in LANES:
        x = torch.randn(2, 3, 224, 224)
        model, _ = lk.build(bb, "none", pretrained=pretrained)
        ad = lk.ADAPTERS[bb](model, "tied", 4)
        with torch.no_grad():
            ref = model(x)
            # random, not constant: a per-token constant is removed by the next LayerNorm
            for p in lk.out_scale_params(ad):
                p.add_(0.05 * torch.randn_like(p))
            d = (ad(x) - ref).abs().max().item()
            scale = ref.abs().max().item()
            print(
                f"{bb}: logit scale {scale:.2e} | max diff after N(0,0.05) "
                f"on output scale = {d:.2e}"
            )
            check(f"A6 {bb} non-vacuity", d > A6_MIN, f"diff {d:.2e} > {A6_MIN:.0e}")


def live_gradient(pretrained):
    print("\n== live gradient on the zeroed output scale (loop can leave identity) ==")
    for bb in LANES:
        x = torch.randn(2, 3, 224, 224)
        model, _ = lk.build(bb, "none", pretrained=pretrained)
        ad = lk.ADAPTERS[bb](model, "tied", 4)
        ad.train()
        loss = torch.nn.functional.cross_entropy(ad(x), torch.tensor([3, 7]))
        loss.backward()
        g = max(p.grad.abs().max().item() for p in lk.out_scale_params(ad))
        print(f"{bb}: max |grad| on output scale = {g:.2e} ({'live' if g > 0 else 'DEAD'})")
        check(f"A8 {bb} live gradient", g > 0, f"max |grad| {g:.2e}")


def operators_and_losses():
    print("\n== operators and losses ==")
    x = torch.rand(4, 3, 64, 64)
    ir = lk.ir_sim(x)
    same = bool((ir[:, 0] == ir[:, 1]).all() and (ir[:, 1] == ir[:, 2]).all())
    print("ir_sim channels identical:", same, "| range", float(ir.min()), float(ir.max()))
    ll = lk.lowlight_sim(x)
    print(f"lowlight mean {ll.mean():.3f} vs clean {x.mean():.3f}")
    tgt = torch.randn(2, 8, 4, 4, requires_grad=True)
    its = [tgt.detach().clone().requires_grad_(True) for _ in range(3)]
    with torch.no_grad():
        print("restore_loss at target:", float(lk.restore_loss(its, tgt.detach())))
    loss = lk.restore_loss([torch.randn(2, 8, 4, 4, requires_grad=True)], tgt)
    loss.backward()
    print("target receives gradient:", tgt.grad is not None)
    u0, dirn = torch.randn(3, 64), torch.randn(3, 64)

    def walk(steps):
        out, cur = [u0], u0
        for k in steps:
            cur = cur + k * dirn
            out.append(cur)
        return out

    shrink = float(lk.contractive_loss(walk([1.0, 0.4, 0.15, 0.05])))
    grow = float(lk.contractive_loss(walk([0.05, 0.15, 0.4, 1.0])))
    print(
        f"contractive_loss, shrinking steps (1.0,0.4,0.15,0.05): {shrink:.5f}"
        f" | growing steps (0.05,0.15,0.4,1.0): {grow:.5f}"
    )


def main(
    pretrained: bool = typer.Option(
        False, "--pretrained", help="Load the lane's pretrained init instead of random weights."
    )
):
    torch.manual_seed(0)
    structure_and_cost(pretrained)
    zero_init_equality(pretrained)
    non_vacuity(pretrained)
    live_gradient(pretrained)
    operators_and_losses()
    print("\n== assertion summary ==")
    if FAILURES:
        print(f"FAILED: {len(FAILURES)} assertion(s): {', '.join(FAILURES)}")
        sys.exit(1)
    tag = "pretrained" if pretrained else "random init"
    print(f"A5, A6, A8, A9 all green ({tag})")


if __name__ == "__main__":
    typer.run(main)
