import marimo
import marimo as mo                 # user convention: before app = ...

__generated_with = "0.23.16"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    return (mo,)


@app.cell
def _():
    import os
    from pathlib import Path
    return Path, os


@app.cell
def _(mo):
    mo.md(
        r"""
        # 01 · ILLUM1 training: arms A–E smoke runner

        | | |
        |---|---|
        | **Card** | ILLUM1 (`prereg_ILLUM1_AB1`) |
        | **Scope** | Smoke-scale validation of every ILLUM1 mechanism: CLAHE input contract (B/E), cross-camera FDA augmentation (C/E), illumination-equivariance loss with a stop-grad teacher (D/E). **Not the card runs** — those use the repo AutoFT trainer (`iwild.modeling`, 9-term `LearnedLoss`) on the AWS lane at 20 epochs |
        | **Baseline here** | CE on the backbone features (same init across arms at a fixed seed). The illum term is the ILLUM1 addition being validated |
        | **Outputs** | `<WORK_ROOT>/runs/illum1-ab1-<arm>-s<seed>/run_record_ood_val.json` + `logits_ood_val.npz` (labels, locations, luminance, features, images, is_night) — the `iwild.eval` contract |
        | **Defaults** | toy_cnn backbone on the synthetic fallback (~minutes on CPU). For the CLIP tower set `BACKBONE="open_clip:ViT-B-16"` (needs GPU for comfort, ~350 MB download) |
        | **Compute** | D/E arms run 2 forwards + 1 backward per step (~2x step time, same as the card) |
        | **Resume** | A run whose `run_record_ood_val.json` exists is skipped unless `FORCE` |
        | **Protocol** | `prereg_id`, track tag `nonstandard:clip`, frozen component params from `ic.FROZEN` are echoed into every run record; slab T is never touched (this notebook only reads train/val) |
        """
    )
    return


@app.cell
def _(os, Path):
    WORK_ROOT = Path(os.environ.get("ILLUM1_WORK_ROOT", str(Path.home() / "illum1"))).expanduser()
    os.environ["ILLUM1_WORK_ROOT"] = str(WORK_ROOT)
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    DATA_SOURCE = "auto"           # "auto" | "hf" | "local" | "toy"
    LOCAL_WILDS_DIR = None
    BACKBONE = "toy_cnn"           # "toy_cnn" or "open_clip:ViT-B-16"
    IMG_SIZE = 224 if BACKBONE.startswith("open_clip") else 96
    ARMS_TO_RUN = ("A", "D")       # prereg ladder is A,B,C,D,E; the Molab smoke default runs the
                                   # reference vs the illum-loss arm (the C2 contrast) — B/C/E are
                                   # one-line enables, and E is the card's claim on the AWS lane
    SEEDS = (0,)
    EPOCHS, BATCH, LR = 8, 32, 1e-3 if BACKBONE == "toy_cnn" else 1e-5
    ILLUM_WEIGHT = 0.1            # lossw_illum smoke default; the card tunes it (log-uniform 1e-3..1e1)
                                  # — weight 1.0 destabilizes the tiny toy CNN (best epoch collapses to 0)
    TRAIN_N, VAL_N = 600, 200      # real-data subset sizes (smoke); toy ignores TRAIN_N
    TOY_CAMS, TOY_PER_CAM = 12, 120
    FORCE = False
    return (ARMS_TO_RUN, BACKBONE, DATA_SOURCE, EPOCHS, FORCE, ILLUM_WEIGHT, IMG_SIZE, LR,
            LOCAL_WILDS_DIR, SEEDS, TOY_CAMS, TOY_PER_CAM, TRAIN_N, VAL_N, WORK_ROOT)


@app.cell
def _(os):
    HF_TOKEN = "hf_YOUR_TOKEN_HERE"
    if "YOUR_TOKEN" in HF_TOKEN:
        HF_TOKEN = os.environ.get("HF_TOKEN", "")
    os.environ["HF_TOKEN"] = HF_TOKEN
    return (HF_TOKEN,)


@app.cell
def _(WORK_ROOT):
    # >>> EMBEDDED illum1_common (written by make_standalone.py; do not edit) >>>
    import base64 as _b64
    import hashlib as _hl
    import importlib.util as _ilu
    from pathlib import Path as _P

    _MODULE_VERSION = "0.1.0"
    _MODULE_MD5 = "f66d0d54a9bc9b4204076528195f3f01"
    _MODULE_B64 = (
        "IiIiU2hhcmVkIG1vZHVsZSBmb3IgdGhlIElMTFVNMSBNb2xhYiBub3RlYm9va3M6IENMQUhFICsgRkRBIGF1Z21lbnRhdGlv"
        "biArIGlsbHVtaW5hdGlvbi1lcXVpdmFyaWFuY2UgbG9zcy4KCkNhbm9uaWNhbCBzb3VyY2UgZm9yIHRoZSBzdGFuZGFsb25l"
        "IG5vdGVib29rcyBpbiB0aGlzIGRpcmVjdG9yeTsgZW1iZWRkZWQgKGJhc2U2NCkgaW50bwowMC8wMS8wMiBieSBtYWtlX3N0"
        "YW5kYWxvbmUucHkuIE5ldmVyIGhhbmQtZWRpdCB0aGUgZW1iZWRkZWQgY29waWVzLgoKU2NvcGUgbm90ZTogdGhpcyBtb2R1"
        "bGUgdmFsaWRhdGVzIHRoZSBJTExVTTEgY29tcG9uZW50cyBhbmQgcGlwZWxpbmUgZW5kLXRvLWVuZCAoc21va2Ugc2NhbGUp"
        "LgpUaGUgY2FyZCBydW5zIG9mIHByZXJlZ19JTExVTTFfQUIxIHVzZSB0aGUgcmVwbyBBdXRvRlQgdHJhaW5lciAoaXdpbGQu"
        "bW9kZWxpbmcpIHdpdGggdGhlIGZ1bGwKOS10ZXJtIExlYXJuZWRMb3NzOyBoZXJlIHRoZSBiYXNlbGluZSBhcm0gaXMgQ0Ug"
        "KCsgb3B0aW9uYWwgRkxZUCkgKyB0aGUgaWxsdW0gdGVybSwgd2hpY2ggaXMKc3VmZmljaWVudCB0byBleGVyY2lzZSBldmVy"
        "eSBJTExVTTEtc3BlY2lmaWMgbWVjaGFuaXNtLgoiIiIKCmltcG9ydCBoYXNobGliCmltcG9ydCBqc29uCmltcG9ydCBtYXRo"
        "CmltcG9ydCBvcwppbXBvcnQgdGltZQpmcm9tIHBhdGhsaWIgaW1wb3J0IFBhdGgKCmltcG9ydCBudW1weSBhcyBucAoKVkVS"
        "U0lPTiA9ICIwLjEuMCIKCiMg4pSA4pSAIEZyb3plbiBjYXJkIHBhcmFtZXRlcnMgKHByZXJlZ19JTExVTTFfQUIxLnRlbXBs"
        "YXRlLmpzb24pIOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgApGUk9aRU4gPSB7"
        "CiAgICAiY2xhaGUiOiB7InNwYWNlIjogIkxBQiIsICJjaGFubmVsIjogIkwiLCAiY2xpcF9saW1pdCI6IDIuMCwgInRpbGVf"
        "Z3JpZCI6ICg4LCA4KX0sCiAgICAiZmRhIjogeyJiZXRhIjogMC4wMSwgImFwcGx5X3Byb2IiOiAwLjV9LAogICAgImlsbHVt"
        "X2xvc3MiOiB7CiAgICAgICAgIndlaWdodF9pbml0IjogMS4wLAogICAgICAgICJzZWFyY2hfbG9nX3VuaWZvcm0iOiAoMWUt"
        "MywgMWUxKSwKICAgICAgICAidGVhY2hlcl90cmFuc2Zvcm1zIjogKCJtc3IiLCAiZ3JheV93b3JsZCIsICJob21vbW9ycGhp"
        "YyIpLAogICAgfSwKICAgICJhcm1zIjogKCJBIiwgIkIiLCAiQyIsICJEIiwgIkUiKSwKICAgICJzZWVkcyI6ICgwLCAxLCAy"
        "KSwKfQoKQVJNX0NPTVBPTkVOVFMgPSB7CiAgICAiQSI6IHsiY2xhaGUiOiBGYWxzZSwgImZkYSI6IEZhbHNlLCAiaWxsdW0i"
        "OiBGYWxzZX0sCiAgICAiQiI6IHsiY2xhaGUiOiBUcnVlLCAiZmRhIjogRmFsc2UsICJpbGx1bSI6IEZhbHNlfSwKICAgICJD"
        "IjogeyJjbGFoZSI6IEZhbHNlLCAiZmRhIjogVHJ1ZSwgImlsbHVtIjogRmFsc2V9LAogICAgIkQiOiB7ImNsYWhlIjogRmFs"
        "c2UsICJmZGEiOiBGYWxzZSwgImlsbHVtIjogVHJ1ZX0sCiAgICAiRSI6IHsiY2xhaGUiOiBUcnVlLCAiZmRhIjogVHJ1ZSwg"
        "ImlsbHVtIjogVHJ1ZX0sCn0KCldPUktfUk9PVCA9IFBhdGgob3MuZW52aXJvbi5nZXQoIklMTFVNMV9XT1JLX1JPT1QiLCBz"
        "dHIoUGF0aC5ob21lKCkgLyAiaWxsdW0xIikpKS5leHBhbmR1c2VyKCkKUlVOU19ESVIgPSBXT1JLX1JPT1QgLyAicnVucyIK"
        "Q0FDSEVfRElSID0gV09SS19ST09UIC8gImNhY2hlIgoKCiMg4pSA4pSAIFNlZWRpbmcgLyBpbyDilIDilIDilIDilIDilIDi"
        "lIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDi"
        "lIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDi"
        "lIDilIDilIDilIDilIDilIDilIDilIAKZGVmIHNldF9zZWVkKHNlZWQ6IGludCk6CiAgICBpbXBvcnQgcmFuZG9tCgogICAg"
        "aW1wb3J0IHRvcmNoCgogICAgcmFuZG9tLnNlZWQoc2VlZCkKICAgIG5wLnJhbmRvbS5zZWVkKHNlZWQpCiAgICB0b3JjaC5t"
        "YW51YWxfc2VlZChzZWVkKQogICAgdG9yY2guY3VkYS5tYW51YWxfc2VlZF9hbGwoc2VlZCkKCgpkZWYgd3JpdGVfanNvbihw"
        "YXRoOiBQYXRoLCBvYmo6IGRpY3QpOgogICAgcGF0aC5wYXJlbnQubWtkaXIocGFyZW50cz1UcnVlLCBleGlzdF9vaz1UcnVl"
        "KQogICAgcGF0aC53cml0ZV90ZXh0KGpzb24uZHVtcHMob2JqLCBpbmRlbnQ9MiwgZGVmYXVsdD1zdHIpKQoKCiMg4pSA4pSA"
        "IElsbHVtaW5hdGlvbiBzdGF0aXN0aWNzIChuaWdodCBzbGljZSwgcHJvYmUgYmFuZCkg4pSA4pSA4pSA4pSA4pSA4pSA4pSA"
        "4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSACmRlZiBsdW1pbmFuY2UocmdiOiBu"
        "cC5uZGFycmF5KSAtPiBmbG9hdDoKICAgICIiIlBlci1pbWFnZSBtZWFuIEhTViBWIGluIFswLCAxXSAodGhlIE0xL25pZ2h0"
        "LXNsaWNlIHN0YXRpc3RpYykuIiIiCiAgICBmcm9tIG1hdHBsb3RsaWIuY29sb3JzIGltcG9ydCByZ2JfdG9faHN2CgogICAg"
        "eCA9IHJnYi5hc3R5cGUobnAuZmxvYXQzMikgLyAyNTUuMCBpZiByZ2IuZHR5cGUgIT0gbnAuZmxvYXQzMiBlbHNlIHJnYgog"
        "ICAgcmV0dXJuIGZsb2F0KHJnYl90b19oc3YobnAuY2xpcCh4LCAwLCAxKSkucmVzaGFwZSgtMSwgMylbOiwgMl0ubWVhbigp"
        "KQoKCmRlZiBpbGx1bV9zdGF0cyhyZ2I6IG5wLm5kYXJyYXkpIC0+IG5wLm5kYXJyYXk6CiAgICAiIiJJbGx1bWluYXRpb24g"
        "YmFuZCBzdGF0aXN0aWNzIGFwcGVuZGVkIHRvIGZlYXR1cmVzIGZvciB0aGUgcHJvYmUgYmFuZDoKICAgIG1lYW4gUkdCLCBz"
        "dGQgUkdCLCBsdW1pbmFuY2UsIGdsb2JhbCBjb250cmFzdCAoc3RkIG9mIGdyYXkpLiIiIgogICAgeCA9IHJnYi5hc3R5cGUo"
        "bnAuZmxvYXQzMikgLyAyNTUuMAogICAgZ3JheSA9IHgubWVhbihheGlzPTIpCiAgICByZXR1cm4gbnAuY29uY2F0ZW5hdGUo"
        "W3gucmVzaGFwZSgtMSwgMykubWVhbigwKSwgeC5yZXNoYXBlKC0xLCAzKS5zdGQoMCksCiAgICAgICAgICAgICAgICAgICAg"
        "ICAgICAgIFtsdW1pbmFuY2UocmdiKV0sIFtncmF5LnN0ZCgpXV0pCgoKIyDilIDilIAgQ0xBSEUgKGZyb3plbjogTEFCIGx1"
        "bWluYW5jZSwgY2xpcCAyLjAsIDh4OCkg4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA"
        "4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSACmRlZiBjbGFoZV9sYWIocmdiOiBucC5uZGFycmF5LCBj"
        "bGlwX2xpbWl0OiBmbG9hdCA9IDIuMCwgdGlsZV9ncmlkPSg4LCA4KSkgLT4gbnAubmRhcnJheToKICAgICIiIkNMQUhFIG9u"
        "IHRoZSBMQUItTCBjaGFubmVsIG9ubHk7IHJnYiBpcyBIeFd4MyB1aW50OCBSR0IuIiIiCiAgICBpbXBvcnQgY3YyCgogICAg"
        "bGFiID0gY3YyLmN2dENvbG9yKHJnYiwgY3YyLkNPTE9SX1JHQjJMQUIpCiAgICBsX2NoYW5uZWwsIGFfY2hhbm5lbCwgYl9j"
        "aGFubmVsID0gY3YyLnNwbGl0KGxhYikKICAgIGNsYWhlID0gY3YyLmNyZWF0ZUNMQUhFKGNsaXBMaW1pdD1jbGlwX2xpbWl0"
        "LCB0aWxlR3JpZFNpemU9dGlsZV9ncmlkKQogICAgbF9jaGFubmVsID0gY2xhaGUuYXBwbHkobF9jaGFubmVsKQogICAgcmV0"
        "dXJuIGN2Mi5jdnRDb2xvcihjdjIubWVyZ2UoKGxfY2hhbm5lbCwgYV9jaGFubmVsLCBiX2NoYW5uZWwpKSwgY3YyLkNPTE9S"
        "X0xBQjJSR0IpCgoKIyDilIDilIAgVGVhY2hlciB0cmFuc2Zvcm1zIGZvciB0aGUgaWxsdW1pbmF0aW9uLWVxdWl2YXJpYW5j"
        "ZSBsb3NzIOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgApkZWYgZ3JheV93b3JsZCh4"
        "OiBucC5uZGFycmF5KSAtPiBucC5uZGFycmF5OgogICAgIiIiQ2hhbm5lbCBnYWlucyBzbyBlYWNoIGNoYW5uZWwgbWVhbiBl"
        "cXVhbHMgdGhlIG92ZXJhbGwgbWVhbi4iIiIKICAgIHhmID0geC5hc3R5cGUobnAuZmxvYXQzMikgKyAxZS02CiAgICBnYWlu"
        "cyA9IHhmLnJlc2hhcGUoLTEsIDMpLm1lYW4oMCwga2VlcGRpbXM9VHJ1ZSkKICAgIGdhaW5zID0gZ2FpbnMgLyBnYWlucy5t"
        "ZWFuKCkKICAgIHJldHVybiBucC5jbGlwKHhmIC8gZ2FpbnMucmVzaGFwZSgxLCAxLCAzKSwgMCwgMjU1KS5hc3R5cGUoeC5k"
        "dHlwZSkKCgpkZWYgbXNyKHg6IG5wLm5kYXJyYXksIHNpZ21hcz0oMTUsIDgwLCAyNTApKSAtPiBucC5uZGFycmF5OgogICAg"
        "IiIiTXVsdGktc2NhbGUgUmV0aW5leCAobG9nLWRvbWFpbiBkaXZpc2lvbiBieSBHYXVzc2lhbi1ibHVycmVkIGx1bWluYW5j"
        "ZSkuIiIiCiAgICBpbXBvcnQgY3YyCgogICAgb3V0ID0gbnAuemVyb3NfbGlrZSh4LCBkdHlwZT1ucC5mbG9hdDMyKQogICAg"
        "Zm9yIGMgaW4gcmFuZ2UoMyk6CiAgICAgICAgeGMgPSB4Wy4uLiwgY10uYXN0eXBlKG5wLmZsb2F0MzIpICsgMS4wCiAgICAg"
        "ICAgYWNjID0gbnAuemVyb3NfbGlrZSh4YykKICAgICAgICBmb3IgcyBpbiBzaWdtYXM6CiAgICAgICAgICAgIGJsdXIgPSBj"
        "djIuR2F1c3NpYW5CbHVyKHhjLCAoMCwgMCksIHMpCiAgICAgICAgICAgIGFjYyArPSBucC5sb2coeGMpIC0gbnAubG9nKGJs"
        "dXIgKyAxLjApCiAgICAgICAgb3V0Wy4uLiwgY10gPSBhY2MgLyBsZW4oc2lnbWFzKQogICAgb3V0ID0gKG91dCAtIG91dC5t"
        "aW4oKSkgLyAob3V0Lm1heCgpIC0gb3V0Lm1pbigpICsgMWUtNikKICAgIHJldHVybiAob3V0ICogMjU1KS5hc3R5cGUoeC5k"
        "dHlwZSkKCgpkZWYgaG9tb21vcnBoaWMoeDogbnAubmRhcnJheSwgY3V0b2ZmOiBmbG9hdCA9IDMwLjApIC0+IG5wLm5kYXJy"
        "YXk6CiAgICAiIiJMb2ctZG9tYWluIEZGVCBoaWdoLXBhc3M6IHJlbW92ZXMgdGhlIHNtb290aCBhZGRpdGl2ZSBpbGx1bWlu"
        "YXRpb24gdGVybS4iIiIKICAgIGZyb20gc2NpcHkuZmZ0IGltcG9ydCBmZnQyLCBmZnRzaGlmdCwgaWZmdDIsIGlmZnRzaGlm"
        "dAoKICAgIG91dCA9IG5wLnplcm9zX2xpa2UoeCwgZHR5cGU9bnAuZmxvYXQzMikKICAgIHJvd3MsIGNvbHMgPSB4LnNoYXBl"
        "WzoyXQogICAgbWFzayA9IG5wLm9uZXMoKHJvd3MsIGNvbHMpLCBucC5mbG9hdDMyKQogICAgY2VudGVyID0gKHJvd3MgLy8g"
        "MiwgY29scyAvLyAyKQogICAgeXksIHh4ID0gbnAubWdyaWRbMDpyb3dzLCAwOmNvbHNdCiAgICBtYXNrWyh5eSAtIGNlbnRl"
        "clswXSkgKiogMiArICh4eCAtIGNlbnRlclsxXSkgKiogMiA8IGN1dG9mZioqMl0gPSAwLjAKICAgIGZvciBjIGluIHJhbmdl"
        "KDMpOgogICAgICAgIGxvZ19pID0gbnAubG9nKHhbLi4uLCBjXS5hc3R5cGUobnAuZmxvYXQzMikgKyAxLjApCiAgICAgICAg"
        "aHAgPSBucC5yZWFsKGlmZnQyKGlmZnRzaGlmdChmZnRzaGlmdChmZnQyKGxvZ19pKSkgKiBtYXNrKSkpCiAgICAgICAgaHAg"
        "PSBocCAtIGhwLm1pbigpCiAgICAgICAgb3V0Wy4uLiwgY10gPSBocCAvIChocC5tYXgoKSArIDFlLTYpICogMjU1CiAgICBy"
        "ZXR1cm4gb3V0LmFzdHlwZSh4LmR0eXBlKQoKClRFQUNIRVJfVFJBTlNGT1JNUyA9IHsibXNyIjogbXNyLCAiZ3JheV93b3Js"
        "ZCI6IGdyYXlfd29ybGQsICJob21vbW9ycGhpYyI6IGhvbW9tb3JwaGljfQoKCiMg4pSA4pSAIEZEQTogbG93LWZyZXF1ZW5j"
        "eSBhbXBsaXR1ZGUgc3dhcCBiZXR3ZWVuIHR3byBpbWFnZXMg4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA"
        "4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSACmRlZiBmZGFfc3dhcF9ucChzcmM6IG5wLm5kYXJyYXksIHBhcnRuZXI6IG5wLm5k"
        "YXJyYXksIGJldGE6IGZsb2F0ID0gMC4wMSkgLT4gbnAubmRhcnJheToKICAgICIiIlJlcGxhY2UgdGhlIGxvd2VzdC1mcmVx"
        "dWVuY3kgYmV0YS1mcmFjdGlvbiBhbXBsaXR1ZGUgY29udGVudCBvZiBzcmMgd2l0aCBwYXJ0bmVyJ3MuCgogICAgT3BlcmF0"
        "ZXMgcGVyIGNoYW5uZWwgb24gY2VudGVyZWQtRkZUIGFtcGxpdHVkZS4gRGV0ZXJtaW5pc3RpYyBnaXZlbiB0aGUgcGFpci4K"
        "ICAgICIiIgogICAgZnJvbSBzY2lweS5mZnQgaW1wb3J0IGZmdDIsIGZmdHNoaWZ0LCBpZmZ0MiwgaWZmdHNoaWZ0CgogICAg"
        "b3V0ID0gbnAuZW1wdHlfbGlrZShzcmMpCiAgICBmb3IgYyBpbiByYW5nZSgzKToKICAgICAgICBmcyA9IGZmdHNoaWZ0KGZm"
        "dDIoc3JjWy4uLiwgY10uYXN0eXBlKG5wLmZsb2F0MzIpKSkKICAgICAgICBmcCA9IGZmdHNoaWZ0KGZmdDIocGFydG5lclsu"
        "Li4sIGNdLmFzdHlwZShucC5mbG9hdDMyKSkpCiAgICAgICAgaCwgdyA9IHNyYy5zaGFwZVs6Ml0KICAgICAgICByaCwgcncg"
        "PSBtYXgoMSwgaW50KGggKiBiZXRhKSksIG1heCgxLCBpbnQodyAqIGJldGEpKQogICAgICAgIGN5LCBjeCA9IGggLy8gMiwg"
        "dyAvLyAyCiAgICAgICAgc2wgPSAoc2xpY2UoY3kgLSByaCwgY3kgKyByaCArIDEpLCBzbGljZShjeCAtIHJ3LCBjeCArIHJ3"
        "ICsgMSkpCiAgICAgICAgZnNbc2xdID0gZnBbc2xdCiAgICAgICAgb3V0Wy4uLiwgY10gPSBucC5jbGlwKG5wLmFicyhpZmZ0"
        "MihpZmZ0c2hpZnQoZnMpKSksIDAsIDI1NSkKICAgIHJldHVybiBvdXQuYXN0eXBlKHNyYy5kdHlwZSkKCgpkZWYgbWFrZV9m"
        "ZGFfcGFydG5lcl9pbmRleChsb2NhdGlvbnM6IG5wLm5kYXJyYXksIHNhbWVfc3BsaXRfbWFzazogbnAubmRhcnJheSA9IE5v"
        "bmUpOgogICAgIiIicGFydG5lcihpKSA9IHVuaWZvcm0gcmFuZG9tIGluZGV4IHdpdGggYSBESUZGRVJFTlQgbG9jYXRpb24g"
        "KHNhbWUgc3BsaXQpLiIiIgogICAgcm5nID0gbnAucmFuZG9tLmRlZmF1bHRfcm5nKDApCiAgICBwYXJ0bmVycyA9IG5wLmFy"
        "YW5nZShsZW4obG9jYXRpb25zKSkKICAgIGZvciBfIGluIHJhbmdlKDgpOiAgIyBmZXcgcmVqZWN0aW9uIHBhc3NlcyBzdWZm"
        "aWNlOyBmYWxsIGJhY2sgdG8gcm9sbCBvbiBmYWlsdXJlCiAgICAgICAgY2FuZCA9IHJuZy5wZXJtdXRhdGlvbihsZW4obG9j"
        "YXRpb25zKSkKICAgICAgICBvayA9IChsb2NhdGlvbnNbY2FuZF0gIT0gbG9jYXRpb25zKSBpZiBzYW1lX3NwbGl0X21hc2sg"
        "aXMgTm9uZSBlbHNlICgKICAgICAgICAgICAgKGxvY2F0aW9uc1tjYW5kXSAhPSBsb2NhdGlvbnMpICYgc2FtZV9zcGxpdF9t"
        "YXNrW2NhbmRdCiAgICAgICAgKQogICAgICAgIHBhcnRuZXJzW29rXSA9IGNhbmRbb2tdCiAgICBsZWZ0b3ZlciA9IHBhcnRu"
        "ZXJzID09IG5wLmFyYW5nZShsZW4obG9jYXRpb25zKSkKICAgIGlmIGxlZnRvdmVyLmFueSgpOgogICAgICAgIHBhcnRuZXJz"
        "W2xlZnRvdmVyXSA9IChucC5ub256ZXJvKGxlZnRvdmVyKVswXSArIDEpICUgbGVuKGxvY2F0aW9ucykKICAgIHJldHVybiBw"
        "YXJ0bmVycwoKCiMg4pSA4pSAIElsbHVtaW5hdGlvbi1lcXVpdmFyaWFuY2UgbG9zcyDilIDilIDilIDilIDilIDilIDilIDi"
        "lIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDi"
        "lIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIAKZGVmIHN5bV9rbChzdHVkZW50X2xvZ2l0cywgdGVhY2hlcl9s"
        "b2dpdHMpOgogICAgaW1wb3J0IHRvcmNoCgogICAgcyA9IHRvcmNoLmxvZ19zb2Z0bWF4KHN0dWRlbnRfbG9naXRzLCBkaW09"
        "MSkKICAgIHQgPSB0b3JjaC5sb2dfc29mdG1heCh0ZWFjaGVyX2xvZ2l0cywgZGltPTEpCiAgICBwcywgcHQgPSBzLmV4cCgp"
        "LCB0LmV4cCgpCiAgICByZXR1cm4gKChwcyAqIChzIC0gdCkpLnN1bSgxKS5tZWFuKCkgKyAocHQgKiAodCAtIHMpKS5zdW0o"
        "MSkubWVhbigpKSAvIDIKCgojIOKUgOKUgCBNZXRyaWNzOiBtYWNybyBGMSwgQVVSQywgc2VsZWN0aXZlIHJpc2ssIHByb2Jl"
        "cyDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDi"
        "lIDilIAKZGVmIG1hY3JvX2YxKGxvZ2l0czogbnAubmRhcnJheSwgbGFiZWxzOiBucC5uZGFycmF5LCBlbXB0eV9sYWJlbDog"
        "aW50ID0gMCk6CiAgICBmcm9tIHNrbGVhcm4ubWV0cmljcyBpbXBvcnQgZjFfc2NvcmUKCiAgICBwcmVkID0gbG9naXRzLmFy"
        "Z21heCgxKQogICAgbWYxID0gZmxvYXQoZjFfc2NvcmUobGFiZWxzLCBwcmVkLCBhdmVyYWdlPSJtYWNybyIpKQogICAgZWYx"
        "ID0gZmxvYXQoZjFfc2NvcmUobGFiZWxzID09IGVtcHR5X2xhYmVsLCBwcmVkID09IGVtcHR5X2xhYmVsKSkKICAgIHJldHVy"
        "biBtZjEsIGVmMQoKCmRlZiBzZWxlY3RpdmVfY3VydmUobG9naXRzOiBucC5uZGFycmF5LCBsYWJlbHM6IG5wLm5kYXJyYXkp"
        "OgogICAgIiIiUmV0dXJucyAoY292ZXJhZ2VzLCByaXNrcywgbXNwKTogcmlzayA9IDEgLSBhY2N1cmFjeSBhbW9uZyB0aGUg"
        "dG9wLWNvbmZpZGVuY2UgcG9pbnRzLiIiIgogICAgbXNwID0gbG9naXRzLm1heCgxKQogICAgY29ycmVjdCA9IChsb2dpdHMu"
        "YXJnbWF4KDEpID09IGxhYmVscykuYXN0eXBlKG5wLmZsb2F0NjQpCiAgICBvcmRlciA9IG5wLmFyZ3NvcnQoLW1zcCkKICAg"
        "IGNvdiA9IG5wLmN1bXN1bShucC5vbmVzX2xpa2UoY29ycmVjdCkpIC8gbGVuKGNvcnJlY3QpCiAgICByaXNrID0gMS4wIC0g"
        "bnAuY3Vtc3VtKGNvcnJlY3Rbb3JkZXJdKSAvIG5wLmN1bXN1bShucC5vbmVzX2xpa2UoY29ycmVjdCkpCiAgICByZXR1cm4g"
        "Y292LCByaXNrLCBtc3AKCgpkZWYgYXVyYyhsb2dpdHM6IG5wLm5kYXJyYXksIGxhYmVsczogbnAubmRhcnJheSkgLT4gZmxv"
        "YXQ6CiAgICBjb3YsIHJpc2ssIF8gPSBzZWxlY3RpdmVfY3VydmUobG9naXRzLCBsYWJlbHMpCiAgICB0cmFweiA9IGdldGF0"
        "dHIobnAsICJ0cmFwZXpvaWQiLCBOb25lKSBvciBucC50cmFweiAgIyBudW1weT49Mi4wIHJlbmFtZWQgdHJhcHoKICAgIHJl"
        "dHVybiBmbG9hdCh0cmFweihyaXNrLCBjb3YpKQoKCmRlZiBzZWxlY3RpdmVfcmlzayhsb2dpdHM6IG5wLm5kYXJyYXksIGxh"
        "YmVsczogbnAubmRhcnJheSwgY292ZXJhZ2U6IGZsb2F0KSAtPiBmbG9hdDoKICAgIGNvdiwgcmlzaywgXyA9IHNlbGVjdGl2"
        "ZV9jdXJ2ZShsb2dpdHMsIGxhYmVscykKICAgIGlkeCA9IG5wLnNlYXJjaHNvcnRlZChjb3YsIGNvdmVyYWdlKQogICAgaWR4"
        "ID0gbWluKGlkeCwgbGVuKHJpc2spIC0gMSkKICAgIHJldHVybiBmbG9hdChyaXNrW2lkeF0pCgoKZGVmIGxpbmVhcl9wcm9i"
        "ZShmZWF0dXJlczogbnAubmRhcnJheSwgdGFyZ2V0czogbnAubmRhcnJheSwgc2VlZDogaW50ID0gMCwgbWF4X3RyYWluOiBp"
        "bnQgPSAyMDAwMCk6CiAgICAiIiJIYWxmL2hhbGYgc3BsaXQgbG9naXN0aWMgcmVncmVzc2lvbjsgcmV0dXJucyB0ZXN0IGFj"
        "Y3VyYWN5LiIiIgogICAgZnJvbSBza2xlYXJuLmxpbmVhcl9tb2RlbCBpbXBvcnQgTG9naXN0aWNSZWdyZXNzaW9uCiAgICBm"
        "cm9tIHNrbGVhcm4ubW9kZWxfc2VsZWN0aW9uIGltcG9ydCB0cmFpbl90ZXN0X3NwbGl0CgogICAgbiA9IGxlbihmZWF0dXJl"
        "cykKICAgIGlmIG4gPiBtYXhfdHJhaW46CiAgICAgICAgcm5nID0gbnAucmFuZG9tLmRlZmF1bHRfcm5nKHNlZWQpCiAgICAg"
        "ICAgaWR4ID0gcm5nLmNob2ljZShuLCBtYXhfdHJhaW4sIHJlcGxhY2U9RmFsc2UpCiAgICAgICAgZmVhdHVyZXMsIHRhcmdl"
        "dHMgPSBmZWF0dXJlc1tpZHhdLCB0YXJnZXRzW2lkeF0KICAgIHh0ciwgeHRlLCB5dHIsIHl0ZSA9IHRyYWluX3Rlc3Rfc3Bs"
        "aXQoCiAgICAgICAgZmVhdHVyZXMsIHRhcmdldHMsIHRlc3Rfc2l6ZT0wLjUsIHJhbmRvbV9zdGF0ZT1zZWVkLCBzdHJhdGlm"
        "eT10YXJnZXRzCiAgICApCiAgICBjbGYgPSBMb2dpc3RpY1JlZ3Jlc3Npb24obWF4X2l0ZXI9MjAwMCwgQz0wLjEpCiAgICBj"
        "bGYuZml0KHh0ciwgeXRyKQogICAgcmV0dXJuIGZsb2F0KGNsZi5zY29yZSh4dGUsIHl0ZSkpCgoKZGVmIGNhbWVyYV9wcm9i"
        "ZShmZWF0dXJlcywgaW1hZ2VzLCBsb2NhdGlvbnMsIGJhbmQ6IHN0ciA9ICJmdWxsIiwgc2VlZDogaW50ID0gMCk6CiAgICAi"
        "IiIxOTQtd2F5LXN0eWxlIGNhbWVyYS1JRCBwcm9iZS4gYmFuZD0nZnVsbCc6IGZlYXR1cmVzIG9ubHk7IGJhbmQ9J2lsbHVt"
        "X3N0YXRzJzoKICAgIGZlYXR1cmVzICsgdGhlIGlsbHVtaW5hdGlvbi1zdGF0aXN0aWNzIGJsb2NrICh0aGUgTW9sYWIgb3Bl"
        "cmF0aW9uYWxpemF0aW9uIG9mIHRoZQogICAgbG93LXBhc3MvaWxsdW1pbmF0aW9uIGJhbmQgaW4gcHJlcmVnX0lMTFVNMV9B"
        "QjEpLiIiIgogICAgaWYgYmFuZCA9PSAiaWxsdW1fc3RhdHMiOgogICAgICAgIHN0YXRzID0gbnAuc3RhY2soW2lsbHVtX3N0"
        "YXRzKGltKSBmb3IgaW0gaW4gaW1hZ2VzXSkKICAgICAgICBmZWF0dXJlcyA9IG5wLmNvbmNhdGVuYXRlKFtmZWF0dXJlcywg"
        "c3RhdHNdLCBheGlzPTEpCiAgICByZXR1cm4gbGluZWFyX3Byb2JlKG5wLmFzYXJyYXkoZmVhdHVyZXMpLCBucC5hc2FycmF5"
        "KGxvY2F0aW9ucyksIHNlZWQ9c2VlZCkKCgojIOKUgOKUgCBSdW4gcmVjb3JkIChjb250cmFjdDogSlNPTiArIHBlci1zYW1w"
        "bGUgbnB6KSDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDi"
        "lIDilIDilIDilIDilIDilIDilIDilIAKZGVmIHNhdmVfcnVuKHJ1bl9kaXI6IFBhdGgsIHJlY29yZDogZGljdCwgbG9naXRz"
        "PU5vbmUsIGxhYmVscz1Ob25lLCBsb2NhdGlvbnM9Tm9uZSwKICAgICAgICAgICAgIGx1bWluYW5jZXM9Tm9uZSwgZmVhdHVy"
        "ZXM9Tm9uZSwgaW1hZ2VzPU5vbmUsIGlzX25pZ2h0PU5vbmUsIHNwbGl0PSJvb2RfdmFsIik6CiAgICBydW5fZGlyLm1rZGly"
        "KHBhcmVudHM9VHJ1ZSwgZXhpc3Rfb2s9VHJ1ZSkKICAgIHdyaXRlX2pzb24ocnVuX2RpciAvIGYicnVuX3JlY29yZF97c3Bs"
        "aXR9Lmpzb24iLCByZWNvcmQpCiAgICBpZiBsb2dpdHMgaXMgbm90IE5vbmU6CiAgICAgICAgbnAuc2F2ZXpfY29tcHJlc3Nl"
        "ZCgKICAgICAgICAgICAgcnVuX2RpciAvIGYibG9naXRzX3tzcGxpdH0ubnB6IiwKICAgICAgICAgICAgbG9naXRzPWxvZ2l0"
        "cywgbGFiZWxzPWxhYmVscywgbG9jYXRpb25zPWxvY2F0aW9ucywKICAgICAgICAgICAgbHVtaW5hbmNlPWx1bWluYW5jZXMs"
        "IGZlYXR1cmVzPWZlYXR1cmVzLCBpbWFnZXM9aW1hZ2VzLCBpc19uaWdodD1pc19uaWdodCwKICAgICAgICApCgoKZGVmIGNh"
        "bWVyYV9ib290c3RyYXBfZGVsdGEodmFsdWVzX2EsIHZhbHVlc19iLCBsb2NhdGlvbnMsIGI9MTAwMCwgc2VlZD0wKToKICAg"
        "ICIiIkNhbWVyYS1jbHVzdGVyIGJvb3RzdHJhcCBvZiBkZWx0YSA9IG1lYW4oQikgLSBtZWFuKEEpIHdpdGggc2hhcmVkIHJl"
        "c2FtcGxlcy4KCiAgICB2YWx1ZXNfKiBhcmUgcGVyLXNhbXBsZSBtZXRyaWMgaW5wdXRzIChlLmcuIGNvcnJlY3QgZmxhZ3Mp"
        "OyB0aGUgbWV0cmljIGlzIHRoZSBtZWFuLgogICAgUmV0dXJucyAoZGVsdGEsIG9uZV9zaWRlZF85NV9sb3dlcl9ib3VuZCku"
        "CiAgICAiIiIKICAgIHJuZyA9IG5wLnJhbmRvbS5kZWZhdWx0X3JuZyhzZWVkKQogICAgY2FtcyA9IG5wLnVuaXF1ZShsb2Nh"
        "dGlvbnMpCiAgICBjYW1faW5kZXggPSB7YzogaSBmb3IgaSwgYyBpbiBlbnVtZXJhdGUoY2Ftcyl9CiAgICBsb2NfaWR4ID0g"
        "bnAuYXJyYXkoW2NhbV9pbmRleFtjXSBmb3IgYyBpbiBsb2NhdGlvbnNdKQogICAgYSA9IG5wLmFzYXJyYXkodmFsdWVzX2Es"
        "IGR0eXBlPW5wLmZsb2F0NjQpCiAgICBiYiA9IG5wLmFzYXJyYXkodmFsdWVzX2IsIGR0eXBlPW5wLmZsb2F0NjQpCiAgICBk"
        "ZWx0YXMgPSBucC5lbXB0eShiKQogICAgZm9yIGkgaW4gcmFuZ2UoYik6CiAgICAgICAgc2FtcCA9IHJuZy5jaG9pY2UobGVu"
        "KGNhbXMpLCBsZW4oY2FtcyksIHJlcGxhY2U9VHJ1ZSkKICAgICAgICBtYXNrID0gbnAuaXNpbihsb2NfaWR4LCBzYW1wKQog"
        "ICAgICAgIGRlbHRhc1tpXSA9IGJiW21hc2tdLm1lYW4oKSAtIGFbbWFza10ubWVhbigpCiAgICByZXR1cm4gZmxvYXQoYmIu"
        "bWVhbigpIC0gYS5tZWFuKCkpLCBmbG9hdChucC5wZXJjZW50aWxlKGRlbHRhcywgNSkpCgoKZGVmIHRyYWNraW5nX3Jvdyhy"
        "ZWNvcmQ6IGRpY3QpIC0+IGRpY3Q6CiAgICAiIiJUaGUgZmllbGRzIHRoZSB0cmFja2luZyBzaGVldCB3YW50cyAodGVhbSBy"
        "dW5ib29rIHRyYWNraW5nLXJvdyBzY2hlbWEsIEF1dG9GVCBsYW5lKS4iIiIKICAgIHJldHVybiB7CiAgICAgICAgInJ1bl9p"
        "ZCI6IHJlY29yZFsicnVuX2lkIl0sCiAgICAgICAgImFybSI6IHJlY29yZFsiYXJtIl0sCiAgICAgICAgInNlZWQiOiByZWNv"
        "cmRbInNlZWQiXSwKICAgICAgICAidHJhY2tfdGFnIjogcmVjb3JkWyJ0cmFja190YWciXSwKICAgICAgICAicHJlcmVnX2lk"
        "IjogcmVjb3JkWyJwcmVyZWdfaWQiXSwKICAgICAgICAidl9kZXZfbWFjcm9fZjEiOiByZWNvcmQuZ2V0KCJvb2RfdmFsX21h"
        "Y3JvX2YxIiksCiAgICAgICAgImVtcHR5X2NsYXNzX2YxIjogcmVjb3JkLmdldCgiZW1wdHlfY2xhc3NfZjEiKSwKICAgICAg"
        "ICAiYXVyYyI6IHJlY29yZC5nZXQoImF1cmMiKSwKICAgICAgICAic2VsX3Jpc2tfODAiOiByZWNvcmQuZ2V0KCJzZWxfcmlz"
        "a184MCIpLAogICAgICAgICJzZWxfcmlza185MCI6IHJlY29yZC5nZXQoInNlbF9yaXNrXzkwIiksCiAgICAgICAgImdwdV9o"
        "b3VycyI6IHJlY29yZC5nZXQoImdwdV9ob3VycyIsIHJlY29yZC5nZXQoIndhbGxfaG91cnMiKSksCiAgICAgICAgImxvZ2l0"
        "c19wYXRoIjogcmVjb3JkLmdldCgibG9naXRzX3BhdGgiKSwKICAgICAgICAiZGV2aWF0aW9uIjogIiIsCiAgICB9CgoKIyDi"
        "lIDilIAgVG95IGNhbWVyYS10cmFwIGZhbGxiYWNrIChubyBjcmVkZW50aWFscyAvIG5vIGRhdGFzZXQgb24gTW9sYWIpIOKU"
        "gOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgApjbGFzcyBUb3lDYW1lcmFUcmFwczoKICAgICIiIlN5bnRoZXRpYyBjYW1l"
        "cmEtdHJhcC1saWtlIGltYWdlcyB3aXRoIHBlci1jYW1lcmEgaWxsdW1pbmF0aW9uIG51aXNhbmNlLgoKICAgIEVhY2ggY2Ft"
        "ZXJhIGhhcyBhIGZyb3plbiBjb2xvciB0ZW1wZXJhdHVyZSwgZXhwb3N1cmUgYmlhcywgYW5kIElSLW5pZ2h0IG1vZGU7IGlt"
        "YWdlcwogICAgY2FycnkgZGF0ZXRpbWUgKGRheS9uaWdodCksIGxvY2F0aW9uIGlkLCBhbmQgYSBsYWJlbCBpbiB7MD1lbXB0"
        "eSwgMS4uayBzcGVjaWVzfS4KICAgIFRoZSBudWlzYW5jZSBpcyBzdHJvbmcgZW5vdWdoIHRoYXQgYSBtb2RlbCBDQU4ga2V5"
        "IG9uIGlsbHVtaW5hdGlvbiBzdGF0aXN0aWNzLAogICAgd2hpY2ggaXMgYWxsIHRoZSBJTExVTTEgbWFjaGluZXJ5IG5lZWRz"
        "IHRvIGJlIGV4ZXJjaXNlZC4KICAgICIiIgoKICAgIE5fU1BFQ0lFUyA9IDUKICAgIEVNUFRZID0gMAoKICAgIGRlZiBfX2lu"
        "aXRfXyhzZWxmLCBuX2NhbWVyYXM6IGludCA9IDEyLCBpbWFnZXNfcGVyX2NhbWVyYTogaW50ID0gMTIwLCBpbWdfc2l6ZTog"
        "aW50ID0gOTYsCiAgICAgICAgICAgICAgICAgc2VlZDogaW50ID0gMCk6CiAgICAgICAgc2VsZi5uX2NhbWVyYXMgPSBuX2Nh"
        "bWVyYXMKICAgICAgICBzZWxmLmltYWdlc19wZXJfY2FtZXJhID0gaW1hZ2VzX3Blcl9jYW1lcmEKICAgICAgICBzZWxmLmlt"
        "Z19zaXplID0gaW1nX3NpemUKICAgICAgICBzZWxmLnNlZWQgPSBzZWVkCiAgICAgICAgc2VsZi5fYnVpbGQoKQoKICAgIGRl"
        "ZiBfYnVpbGQoc2VsZik6CiAgICAgICAgcm5nID0gbnAucmFuZG9tLmRlZmF1bHRfcm5nKHNlbGYuc2VlZCkKICAgICAgICBu"
        "LCBzID0gc2VsZi5uX2NhbWVyYXMgKiBzZWxmLmltYWdlc19wZXJfY2FtZXJhLCBzZWxmLmltZ19zaXplCiAgICAgICAgc2Vs"
        "Zi5pbWFnZXMgPSBucC56ZXJvcygobiwgcywgcywgMyksIG5wLnVpbnQ4KQogICAgICAgICMgfjM1JSBlbXB0eSwgbWlycm9y"
        "aW5nIGlXaWxkQ2FtIChrZWVwcyB0aGUgZW1wdHktY2xhc3MgZ3VhcmQgbWVhbmluZ2Z1bCkKICAgICAgICBzZWxmLmxhYmVs"
        "cyA9IChybmcucmFuZG9tKG4pIDwgMC4zNSkuYXN0eXBlKGludCkKICAgICAgICBhbmltYWwgPSBzZWxmLmxhYmVscyA9PSAw"
        "CiAgICAgICAgc2VsZi5sYWJlbHNbYW5pbWFsXSA9IHJuZy5pbnRlZ2VycygxLCBzZWxmLk5fU1BFQ0lFUyArIDEsIGFuaW1h"
        "bC5zdW0oKSkKICAgICAgICBzZWxmLmxvY2F0aW9ucyA9IG5wLnJlcGVhdChucC5hcmFuZ2Uoc2VsZi5uX2NhbWVyYXMpLCBz"
        "ZWxmLmltYWdlc19wZXJfY2FtZXJhKQogICAgICAgIGhvdXJzID0gcm5nLmludGVnZXJzKDAsIDI0LCBuKQogICAgICAgIHNl"
        "bGYuaG91cnMgPSBob3VycwogICAgICAgIHNlbGYuaXNfbmlnaHQgPSAoaG91cnMgPCA2KSB8IChob3VycyA+PSAxOSkKICAg"
        "ICAgICAjIHBlci1jYW1lcmEgZnJvemVuIG51aXNhbmNlCiAgICAgICAgY29sb3JfdGVtcHMgPSBybmcudW5pZm9ybSgwLjcs"
        "IDEuMywgKHNlbGYubl9jYW1lcmFzLCAzKSkKICAgICAgICBleHBvc3VyZXMgPSBybmcudW5pZm9ybSgwLjU1LCAxLjI1LCBz"
        "ZWxmLm5fY2FtZXJhcykKICAgICAgICAjIHBlci1zcGVjaWVzIGZyb3plbiBzaWduYXR1cmU6IHJhZGl1cyBhbmQgc2hhZGUg"
        "cmFuZ2UgKHRoaXMgaXMgd2hhdCBtYWtlcyB0aGUgdG95CiAgICAgICAgIyBsZWFybmFibGU7IHRoZSBwZXItY2FtZXJhIGdh"
        "aW4vZXhwb3N1cmUvSVIgbnVpc2FuY2Ugc3RheXMgaW5kZXBlbmRlbnQgb2YgaXQpCiAgICAgICAgc3BfcmFkaXVzID0gcm5n"
        "LnVuaWZvcm0oMC4wOCwgMC4yOCwgc2VsZi5OX1NQRUNJRVMgKyAxKSAqIHMgICMgaW5kZXggMCB1bnVzZWQgKGVtcHR5KQog"
        "ICAgICAgIHNwX3NoYWRlID0gcm5nLnVuaWZvcm0oMC4yNSwgMC43NSwgc2VsZi5OX1NQRUNJRVMgKyAxKQogICAgICAgIHNw"
        "X25pZ2h0X2JpYXMgPSBybmcudW5pZm9ybSgwLjAsIDEuMCwgc2VsZi5OX1NQRUNJRVMgKyAxKSAgIyBzb21lIHNwZWNpZXMg"
        "YXJlIG5pZ2h0LWFjdGl2ZQogICAgICAgIGZvciBjYW0gaW4gcmFuZ2Uoc2VsZi5uX2NhbWVyYXMpOgogICAgICAgICAgICBp"
        "ZHggPSBucC5ub256ZXJvKHNlbGYubG9jYXRpb25zID09IGNhbSlbMF0KICAgICAgICAgICAgZ2FpbiA9IGNvbG9yX3RlbXBz"
        "W2NhbV0gKiBleHBvc3VyZXNbY2FtXQogICAgICAgICAgICBmb3IgaiBpbiBpZHg6CiAgICAgICAgICAgICAgICBuaWdodCA9"
        "IHNlbGYuaXNfbmlnaHRbal0KICAgICAgICAgICAgICAgIHl5ID0gbnAubGluc3BhY2UoMCwgMSwgcylbOiwgTm9uZV0KICAg"
        "ICAgICAgICAgICAgIHh4ID0gbnAubGluc3BhY2UoMCwgMSwgcylbTm9uZSwgOl0KICAgICAgICAgICAgICAgIGJhc2UgPSA0"
        "MCArIDE0MCAqICgwLjM1ICogeXkgKyAwLjY1ICogbnAuZXhwKC0oKHh4IC0gMC41KSAqKiAyKSAvIDAuMjUpKQogICAgICAg"
        "ICAgICAgICAgaW1nID0gbnAub25lcygocywgcywgMykpICogYmFzZVsuLi4sIE5vbmVdICogZ2FpbgogICAgICAgICAgICAg"
        "ICAgaWYgbmlnaHQ6ICAjIElSIG1vZGU6IGdyYXlzY2FsZSwgbm9pc2llciwgbG93IGNvbnRyYXN0CiAgICAgICAgICAgICAg"
        "ICAgICAgaW1nID0gaW1nLm1lYW4oYXhpcz0yLCBrZWVwZGltcz1UcnVlKSAqIG5wLm9uZXMoKDEsIDEsIDMpKQogICAgICAg"
        "ICAgICAgICAgICAgIGltZyArPSBybmcubm9ybWFsKDAsIDE0LCBpbWcuc2hhcGUpCiAgICAgICAgICAgICAgICBsYWIgPSBz"
        "ZWxmLmxhYmVsc1tqXQogICAgICAgICAgICAgICAgaWYgbGFiICE9IHNlbGYuRU1QVFk6CiAgICAgICAgICAgICAgICAgICAg"
        "IyBzcGVjaWVzLWNvbmRpdGlvbmFsIGFwcGVhcmFuY2U7IG5pZ2h0LWJpYXNlZCBzcGVjaWVzIGdldCBhIGNvbnRyYXN0IGJv"
        "b3N0CiAgICAgICAgICAgICAgICAgICAgIyBpbiBJUiBzbyB0aGUgaWxsdW1pbmF0aW9uIGNoYW5uZWwgaXMgZ2VudWluZWx5"
        "IGNvbmZvdW5kZWQgd2l0aCBjbGFzcwogICAgICAgICAgICAgICAgICAgIGJvb3N0ID0gMS4wICsgKDAuMyAqIHNwX25pZ2h0"
        "X2JpYXNbbGFiXSBpZiBuaWdodCBlbHNlIDAuMCkKICAgICAgICAgICAgICAgICAgICBjeSwgY3ggPSBybmcuaW50ZWdlcnMo"
        "cyAvLyA0LCAzICogcyAvLyA0LCAyKQogICAgICAgICAgICAgICAgICAgIHIgPSBtYXgoNCwgaW50KHNwX3JhZGl1c1tsYWJd"
        "ICogcm5nLnVuaWZvcm0oMC44NSwgMS4xNSkpKQogICAgICAgICAgICAgICAgICAgIHl5MiwgeHgyID0gbnAubWdyaWRbMDpz"
        "LCAwOnNdCiAgICAgICAgICAgICAgICAgICAgYmxvYiA9ICh5eTIgLSBjeSkgKiogMiArICh4eDIgLSBjeCkgKiogMiA8IHIq"
        "KjIKICAgICAgICAgICAgICAgICAgICBzaGFkZSA9IGZsb2F0KG5wLmNsaXAoc3Bfc2hhZGVbbGFiXSAqIGJvb3N0ICogcm5n"
        "LnVuaWZvcm0oMC45LCAxLjEpLCAwLjEsIDAuOSkpCiAgICAgICAgICAgICAgICAgICAgaW1nW2Jsb2JdID0gaW1nW2Jsb2Jd"
        "ICogc2hhZGUgKyBybmcubm9ybWFsKDAsIDYsIChibG9iLnN1bSgpLCAzKSkKICAgICAgICAgICAgICAgIHNlbGYuaW1hZ2Vz"
        "W2pdID0gbnAuY2xpcChpbWcsIDAsIDI1NSkuYXN0eXBlKG5wLnVpbnQ4KQogICAgICAgICMgZml4ZWQgcGVyLWxvY2F0aW9u"
        "IHNwbGl0IChtaXJyb3JzIHRoZSBsZWFrYWdlIHJ1bGU6IGxvY2F0aW9uIG5ldmVyIGNyb3NzZXMgc3BsaXRzKQogICAgICAg"
        "IGNhbV9wZXJtID0gcm5nLnBlcm11dGF0aW9uKHNlbGYubl9jYW1lcmFzKQogICAgICAgIG5fdHIgPSBpbnQoMC42ICogc2Vs"
        "Zi5uX2NhbWVyYXMpCiAgICAgICAgbl92ZCA9IGludCgwLjIgKiBzZWxmLm5fY2FtZXJhcykKICAgICAgICB0cl9jYW1zID0g"
        "c2V0KGNhbV9wZXJtWzpuX3RyXSkKICAgICAgICB2ZF9jYW1zID0gc2V0KGNhbV9wZXJtW25fdHI6IG5fdHIgKyBuX3ZkXSkK"
        "ICAgICAgICBzZWxmLnNwbGl0ID0gbnAuYXJyYXkoWwogICAgICAgICAgICAidHJhaW4iIGlmIGMgaW4gdHJfY2FtcyBlbHNl"
        "ICJvb2RfdmFsIiBpZiBjIGluIHZkX2NhbXMgZWxzZSAib29kX3Rlc3QiCiAgICAgICAgICAgIGZvciBjIGluIHNlbGYubG9j"
        "YXRpb25zCiAgICAgICAgXSkKICAgICAgICBhc3NlcnQgbm90ICh0cl9jYW1zICYgdmRfY2FtcyksICJ0b3kgbGVha2FnZSIK"
        "CiAgICBkZWYgZnJhbWUoc2VsZik6CiAgICAgICAgcmV0dXJuIHsKICAgICAgICAgICAgImltYWdlcyI6IHNlbGYuaW1hZ2Vz"
        "LAogICAgICAgICAgICAibGFiZWxzIjogc2VsZi5sYWJlbHMsCiAgICAgICAgICAgICJsb2NhdGlvbnMiOiBzZWxmLmxvY2F0"
        "aW9ucywKICAgICAgICAgICAgImhvdXJzIjogc2VsZi5ob3VycywKICAgICAgICAgICAgImlzX25pZ2h0Ijogc2VsZi5pc19u"
        "aWdodCwKICAgICAgICAgICAgInNwbGl0Ijogc2VsZi5zcGxpdCwKICAgICAgICAgICAgIm5fY2xhc3NlcyI6IHNlbGYuTl9T"
        "UEVDSUVTICsgMSwKICAgICAgICAgICAgImVtcHR5X2xhYmVsIjogc2VsZi5FTVBUWSwKICAgICAgICAgICAgInByb3ZlbmFu"
        "Y2UiOiBmInRveTp7c2VsZi5uX2NhbWVyYXN9Y2Ftc3h7c2VsZi5pbWFnZXNfcGVyX2NhbWVyYX1pbWdzX3N7c2VsZi5pbWdf"
        "c2l6ZX0iLAogICAgICAgIH0KCgojIOKUgOKUgCBCYWNrYm9uZXMg4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA"
        "4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA"
        "4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA"
        "4pSA4pSA4pSA4pSA4pSACmRlZiBsb2FkX2JhY2tib25lKG5hbWU6IHN0ciwgZGV2aWNlOiBzdHIpOgogICAgIiIibmFtZTog"
        "J29wZW5fY2xpcDpWaVQtQi0xNicgKENMSVAgaW1hZ2UgdG93ZXIsIG1hdGNoZXMgdGhlIEF1dG9GVCBsYW5lKSBvcgogICAg"
        "J3RveV9jbm4nIChzbWFsbCBDTk4sIG9mZmxpbmUpLiBSZXR1cm5zICh2aXN1YWwsIHByZXByb2Nlc3MsIGZlYXRfZGltLCBr"
        "aW5kKS4iIiIKICAgIGltcG9ydCB0b3JjaC5ubiBhcyBubgoKICAgIGlmIG5hbWUuc3RhcnRzd2l0aCgib3Blbl9jbGlwOiIp"
        "OgogICAgICAgIGltcG9ydCBvcGVuX2NsaXAKCiAgICAgICAgdGFnID0gbmFtZS5zcGxpdCgiOiIsIDEpWzFdCiAgICAgICAg"
        "bW9kZWwsIF8sIHByZXByb2Nlc3MgPSBvcGVuX2NsaXAuY3JlYXRlX21vZGVsX2FuZF90cmFuc2Zvcm1zKAogICAgICAgICAg"
        "ICB0YWcsIHByZXRyYWluZWQ9ImxhaW9uMmJfczM0Yl9iNzlrIgogICAgICAgICkKICAgICAgICBtb2RlbCA9IG1vZGVsLnZp"
        "c3VhbC5ldmFsKCkgICMgaW1hZ2UgdG93ZXIgb25seQogICAgICAgIGZlYXRfZGltID0gaW50KG1vZGVsLnByb2ouc2hhcGVb"
        "MV0pIGlmIGdldGF0dHIobW9kZWwsICJwcm9qIiwgTm9uZSkgaXMgbm90IE5vbmUgZWxzZSA1MTIKICAgICAgICByZXR1cm4g"
        "bW9kZWwudG8oZGV2aWNlKSwgcHJlcHJvY2VzcywgZmVhdF9kaW0sICJjbGlwIgoKICAgIGlmIG5hbWUgPT0gInRveV9jbm4i"
        "OgogICAgICAgIG1vZGVsID0gbm4uU2VxdWVudGlhbCgKICAgICAgICAgICAgbm4uQ29udjJkKDMsIDMyLCAzLCAyLCAxKSwg"
        "bm4uUmVMVSgpLCBubi5Db252MmQoMzIsIDY0LCAzLCAyLCAxKSwgbm4uUmVMVSgpLAogICAgICAgICAgICBubi5Db252MmQo"
        "NjQsIDEyOCwgMywgMiwgMSksIG5uLlJlTFUoKSwgbm4uQWRhcHRpdmVBdmdQb29sMmQoMSksIG5uLkZsYXR0ZW4oKSwKICAg"
        "ICAgICApCiAgICAgICAgcmV0dXJuIG1vZGVsLnRvKGRldmljZSksIE5vbmUsIDEyOCwgImNubiIKCiAgICByYWlzZSBWYWx1"
        "ZUVycm9yKGYidW5rbm93biBiYWNrYm9uZSB7bmFtZX0iKQoKCiMg4pSA4pSAIERhdGEgYWNxdWlzaXRpb246IEhGIG1pcnJv"
        "ciAtPiBsb2NhbCBXSUxEUyBkaXIgLT4gdG95IGZhbGxiYWNrIOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgApkZWYg"
        "YWNxdWlyZV9kYXRhKHNvdXJjZT0iYXV0byIsIGhmX3Rva2VuPSIiLCBsb2NhbF9kaXI9Tm9uZSwgdHJhaW5fbj0yMDAwLCB2"
        "YWxfbj01MDAsCiAgICAgICAgICAgICAgICAgaW1nX3NpemU9MjI0LCBzZWVkPTAsIG5fY2FtZXJhcz0xMiwgaW1hZ2VzX3Bl"
        "cl9jYW1lcmE9MTIwKToKICAgICIiIlJldHVybnMgYSBmcmFtZSBkaWN0ICh1bmlmb3JtIGtleXMpIGZyb20gdGhlIGJlc3Qg"
        "YXZhaWxhYmxlIHNvdXJjZS4KCiAgICBSZWFsLWRhdGEgZnJhbWVzIGNhcnJ5IGEgKnN1YnNldCogb2YgZGVjb2RlZCB0cmFp"
        "bi9pZF92YWwvb29kX3ZhbCBpbWFnZXMgKHNtb2tlIHNjYWxlKTsKICAgIHRoZSBmdWxsIGRlY29kZSBmb3IgY2FyZCBydW5z"
        "IGhhcHBlbnMgb24gdGhlIEFXUyBsYW5lLiBUb3kgZnJhbWVzIGNhcnJ5IGV2ZXJ5dGhpbmcuCiAgICAiIiIKICAgIGltcG9y"
        "dCBwYW5kYXMgYXMgcGQKICAgIGZyb20gUElMIGltcG9ydCBJbWFnZQoKICAgIHJuZyA9IG5wLnJhbmRvbS5kZWZhdWx0X3Ju"
        "ZyhzZWVkKQoKICAgIGRlZiBfbG9hZF9zdWJzZXQoZGYsIHJvb3QsIG4pOgogICAgICAgIGRmID0gZGYucmVzZXRfaW5kZXgo"
        "ZHJvcD1UcnVlKQogICAgICAgIHRha2UgPSBtaW4obiwgbGVuKGRmKSkKICAgICAgICBpZHggPSBybmcuY2hvaWNlKGxlbihk"
        "ZiksIHRha2UsIHJlcGxhY2U9RmFsc2UpIGlmIHRha2UgPCBsZW4oZGYpIGVsc2UgbnAuYXJhbmdlKGxlbihkZikpCiAgICAg"
        "ICAgaW1ncyA9IFtdCiAgICAgICAgZm9yIGkgaW4gc29ydGVkKGlkeCk6CiAgICAgICAgICAgIHAgPSByb290IC8gZGYubG9j"
        "W2ksICJmaWxlcGF0aCJdCiAgICAgICAgICAgIGltZ3MuYXBwZW5kKG5wLmFzYXJyYXkoSW1hZ2Uub3BlbihwKS5jb252ZXJ0"
        "KCJSR0IiKS5yZXNpemUoKGltZ19zaXplLCBpbWdfc2l6ZSkpKSkKICAgICAgICBzdWIgPSBkZi5sb2Nbc29ydGVkKGlkeCld"
        "LnJlc2V0X2luZGV4KGRyb3A9VHJ1ZSkKICAgICAgICBob3VycyA9IHBkLnRvX2RhdGV0aW1lKHN1YlsiZGF0ZXRpbWUiXSwg"
        "ZXJyb3JzPSJjb2VyY2UiKS5kdC5ob3VyLnRvX251bXB5KCkKICAgICAgICByZXR1cm4gKAogICAgICAgICAgICBucC5zdGFj"
        "ayhpbWdzKSwgc3ViWyJ5Il0udG9fbnVtcHkoKSwgc3ViWyJsb2NhdGlvbl9yZW1hcHBlZCJdLnRvX251bXB5KCksCiAgICAg"
        "ICAgICAgIGhvdXJzLCAoKGhvdXJzIDwgNikgfCAoaG91cnMgPj0gMTkpKSwKICAgICAgICApCgogICAgaWYgc291cmNlIGlu"
        "ICgiYXV0byIsICJoZiIsICJsb2NhbCIpOgogICAgICAgIHJvb3QgPSBOb25lCiAgICAgICAgaWYgc291cmNlIGluICgiYXV0"
        "byIsICJsb2NhbCIpIGFuZCBsb2NhbF9kaXI6CiAgICAgICAgICAgIGNhbmQgPSBQYXRoKGxvY2FsX2RpcikgLyAiaXdpbGRj"
        "YW1fdjIuMCIKICAgICAgICAgICAgaWYgKGNhbmQgLyAibWV0YWRhdGEuY3N2IikuZXhpc3RzKCk6CiAgICAgICAgICAgICAg"
        "ICByb290ID0gY2FuZAogICAgICAgICAgICAgICAgcHJvdmVuYW5jZSA9IGYibG9jYWw6e2NhbmR9IgogICAgICAgIGlmIHJv"
        "b3QgaXMgTm9uZSBhbmQgc291cmNlIGluICgiYXV0byIsICJoZiIpOgogICAgICAgICAgICB0cnk6CiAgICAgICAgICAgICAg"
        "ICBmcm9tIGh1Z2dpbmdmYWNlX2h1YiBpbXBvcnQgaGZfaHViX2Rvd25sb2FkCgogICAgICAgICAgICAgICAgdGd6ID0gaGZf"
        "aHViX2Rvd25sb2FkKAogICAgICAgICAgICAgICAgICAgIHJlcG9faWQ9ImVtbWlsbHkvaXdpbGRjYW0td2lsZHMtdjIiLCBm"
        "aWxlbmFtZT0iaXdpbGRjYW1fdjIuMC50YXIuZ3oiLAogICAgICAgICAgICAgICAgICAgIHJlcG9fdHlwZT0iZGF0YXNldCIs"
        "IHRva2VuPWhmX3Rva2VuIG9yIE5vbmUsCiAgICAgICAgICAgICAgICApCiAgICAgICAgICAgICAgICByb290ID0gV09SS19S"
        "T09UIC8gImRhdGEiIC8gIml3aWxkY2FtX3YyLjAiCiAgICAgICAgICAgICAgICBpZiBub3QgKHJvb3QgLyAibWV0YWRhdGEu"
        "Y3N2IikuZXhpc3RzKCk6CiAgICAgICAgICAgICAgICAgICAgaW1wb3J0IHRhcmZpbGUKCiAgICAgICAgICAgICAgICAgICAg"
        "d2l0aCB0YXJmaWxlLm9wZW4odGd6KSBhcyB0ZjoKICAgICAgICAgICAgICAgICAgICAgICAgdGYuZXh0cmFjdGFsbChXT1JL"
        "X1JPT1QgLyAiZGF0YSIsIGZpbHRlcj0iZGF0YSIpCiAgICAgICAgICAgICAgICBwcm92ZW5hbmNlID0gImhmOmVtbWlsbHkv"
        "aXdpbGRjYW0td2lsZHMtdjIiCiAgICAgICAgICAgIGV4Y2VwdCBFeGNlcHRpb24gYXMgZTogICMgbm9xYTogQkxFMDAxIC0g"
        "YW55IGZhaWx1cmUgZmFsbHMgdGhyb3VnaCB0byB0b3kKICAgICAgICAgICAgICAgIHByaW50KGYiW2FjcXVpcmVdIEhGL2xv"
        "Y2FsIHVuYXZhaWxhYmxlICh7dHlwZShlKS5fX25hbWVfX306IHtlfSk7IHVzaW5nIHRveSBkYXRhIikKICAgICAgICBpZiBy"
        "b290IGlzIG5vdCBOb25lOgogICAgICAgICAgICBkZiA9IHBkLnJlYWRfY3N2KHJvb3QgLyAibWV0YWRhdGEuY3N2IikKICAg"
        "ICAgICAgICAgZGZbImZpbGVwYXRoIl0gPSBkZlsiZmlsZW5hbWUiXS5tYXAobGFtYmRhIGY6IGYidHJhaW4ve2Z9IikKICAg"
        "ICAgICAgICAgZnJhbWVzID0ge30KICAgICAgICAgICAgZm9yIHNwbGl0LCBuIGluICgoInRyYWluIiwgdHJhaW5fbiksICgi"
        "aWRfdmFsIiwgdmFsX24gLy8gMiksCiAgICAgICAgICAgICAgICAgICAgICAgICAgICAgKCJvb2RfdmFsIiwgdmFsX24pLCAo"
        "Im9vZF90ZXN0IiwgMCkpOgogICAgICAgICAgICAgICAgc3ViID0gZGZbZGZbInNwbGl0Il0gPT0gc3BsaXRdCiAgICAgICAg"
        "ICAgICAgICBpZiBsZW4oc3ViKSA9PSAwOgogICAgICAgICAgICAgICAgICAgIGNvbnRpbnVlCiAgICAgICAgICAgICAgICBm"
        "cmFtZXNbc3BsaXRdID0gX2xvYWRfc3Vic2V0KHN1Yiwgcm9vdCwgbikKICAgICAgICAgICAgc3BsaXRfYXJyID0gbnAuY29u"
        "Y2F0ZW5hdGUoW25wLmZ1bGwobGVuKHZbMF0pLCBrKSBmb3IgaywgdiBpbiBmcmFtZXMuaXRlbXMoKV0pCiAgICAgICAgICAg"
        "IHJldHVybiB7CiAgICAgICAgICAgICAgICAiaW1hZ2VzIjogbnAuY29uY2F0ZW5hdGUoW3ZbMF0gZm9yIHYgaW4gZnJhbWVz"
        "LnZhbHVlcygpXSksCiAgICAgICAgICAgICAgICAibGFiZWxzIjogbnAuY29uY2F0ZW5hdGUoW3ZbMV0gZm9yIHYgaW4gZnJh"
        "bWVzLnZhbHVlcygpXSksCiAgICAgICAgICAgICAgICAibG9jYXRpb25zIjogbnAuY29uY2F0ZW5hdGUoW3ZbMl0gZm9yIHYg"
        "aW4gZnJhbWVzLnZhbHVlcygpXSksCiAgICAgICAgICAgICAgICAiaG91cnMiOiBucC5jb25jYXRlbmF0ZShbdlszXSBmb3Ig"
        "diBpbiBmcmFtZXMudmFsdWVzKCldKSwKICAgICAgICAgICAgICAgICJpc19uaWdodCI6IG5wLmNvbmNhdGVuYXRlKFt2WzRd"
        "IGZvciB2IGluIGZyYW1lcy52YWx1ZXMoKV0pLAogICAgICAgICAgICAgICAgInNwbGl0Ijogc3BsaXRfYXJyLAogICAgICAg"
        "ICAgICAgICAgIm5fY2xhc3NlcyI6IDE4MiwKICAgICAgICAgICAgICAgICJlbXB0eV9sYWJlbCI6IDAsCiAgICAgICAgICAg"
        "ICAgICAibWV0YWRhdGEiOiBkZiwKICAgICAgICAgICAgICAgICJwcm92ZW5hbmNlIjogcHJvdmVuYW5jZSwKICAgICAgICAg"
        "ICAgfQoKICAgIHRveSA9IFRveUNhbWVyYVRyYXBzKG5fY2FtZXJhcz1uX2NhbWVyYXMsIGltYWdlc19wZXJfY2FtZXJhPWlt"
        "YWdlc19wZXJfY2FtZXJhLAogICAgICAgICAgICAgICAgICAgICAgICAgaW1nX3NpemU9aW1nX3NpemUsIHNlZWQ9c2VlZCkK"
        "ICAgIHJldHVybiB0b3kuZnJhbWUoKQoKCmRlZiB2ZXJpZnlfZnJhbWUoZnJhbWUpOgogICAgIiIiUHJvdG9jb2wgY2hlY2tz"
        "OiByZXF1aXJlZCBjb2x1bW5zLCBjbGFzcyBjb3VudCwgYW5kIG5vIGxvY2F0aW9uIGNyb3NzaW5nIHNwbGl0cy4iIiIKICAg"
        "IGRmID0gZnJhbWUuZ2V0KCJtZXRhZGF0YSIpCiAgICBpZiBkZiBpcyBub3QgTm9uZToKICAgICAgICBmb3IgY29sIGluICgi"
        "c3BsaXQiLCAieSIsICJsb2NhdGlvbl9yZW1hcHBlZCIsICJkYXRldGltZSIsICJsb2NhdGlvbiIpOgogICAgICAgICAgICBh"
        "c3NlcnQgY29sIGluIGRmLmNvbHVtbnMsIGYibWV0YWRhdGEuY3N2IG1pc3NpbmcgY29sdW1uIHtjb2x9IgogICAgICAgIHRy"
        "ID0gc2V0KGRmLmxvY1tkZlsic3BsaXQiXSA9PSAidHJhaW4iLCAibG9jYXRpb25fcmVtYXBwZWQiXSkKICAgICAgICBmb3Ig"
        "c3AgaW4gKCJpZF92YWwiLCAidmFsIiwgIm9vZF92YWwiLCAidGVzdCIpOgogICAgICAgICAgICBpZiAoZGZbInNwbGl0Il0g"
        "PT0gc3ApLmFueSgpOgogICAgICAgICAgICAgICAgb3ZlcmxhcCA9IHRyICYgc2V0KGRmLmxvY1tkZlsic3BsaXQiXSA9PSBz"
        "cCwgImxvY2F0aW9uX3JlbWFwcGVkIl0pCiAgICAgICAgICAgICAgICBhc3NlcnQgbm90IG92ZXJsYXAsIGYibG9jYXRpb24g"
        "bGVha2FnZToge2xlbihvdmVybGFwKX0gdHJhcHMgaW4gdHJhaW4gYW5kIHtzcH0iCiAgICAgICAgYXNzZXJ0IGludChkZlsi"
        "eSJdLm1heCgpKSArIDEgPT0gZnJhbWVbIm5fY2xhc3NlcyJdLCAiY2xhc3MgY291bnQgbWlzbWF0Y2giCiAgICBlbHNlOgog"
        "ICAgICAgIGZvciBhLCBiIGluICgoInRyYWluIiwgIm9vZF92YWwiKSwgKCJ0cmFpbiIsICJvb2RfdGVzdCIpLCAoIm9vZF92"
        "YWwiLCAib29kX3Rlc3QiKSk6CiAgICAgICAgICAgIHNhLCBzYiA9IGZyYW1lWyJzcGxpdCJdID09IGEsIGZyYW1lWyJzcGxp"
        "dCJdID09IGIKICAgICAgICAgICAgYXNzZXJ0IG5vdCAoc2V0KGZyYW1lWyJsb2NhdGlvbnMiXVtzYV0pICYgc2V0KGZyYW1l"
        "WyJsb2NhdGlvbnMiXVtzYl0pKSwgXAogICAgICAgICAgICAgICAgZiJ0b3kgbGVha2FnZSBiZXR3ZWVuIHthfSBhbmQge2J9"
        "IgogICAgcmV0dXJuIFRydWUKCgpkZWYgbW9kdWxlX21kNV9zb3VyY2UoKSAtPiBzdHI6CiAgICByZXR1cm4gUGF0aChfX2Zp"
        "bGVfXykucmVhZF90ZXh0KCkK"
    )
    _src = _b64.b64decode(_MODULE_B64)
    assert _hl.md5(_src).hexdigest() == _MODULE_MD5, "embedded shared module is corrupt"
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    _dir = WORK_ROOT / 'common'
    _dir.mkdir(parents=True, exist_ok=True)
    (_dir / 'illum1_common.py').write_bytes(_src)
    _spec = _ilu.spec_from_file_location('illum1_common', _dir / 'illum1_common.py')
    ic = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(ic)
    assert ic.VERSION == _MODULE_VERSION
    print(f"[illum1] common {ic.VERSION} (embedded {_MODULE_VERSION}) at {_dir}")
# <<< END EMBEDDED illum1_common <<<
    return (ic,)


@app.cell
def _(WORK_ROOT):
    import subprocess as sp
    import sys

    sp.run(
        [sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir",
         "numpy", "pandas", "matplotlib", "scikit-learn", "scipy", "torch",
         "opencv-python-headless", "huggingface_hub", "tqdm"],
        check=True,
    )
    print("pip ok")
    return (sp, sys)


@app.cell
def _(sp):
    _pip_marker = sp  # ordering edge: heavy imports below wait for the pip cell
    return (_pip_marker,)


@app.cell
def _(_pip_marker):
    import json
    import time

    import numpy as np
    import pandas as pd
    import torch
    from tqdm.auto import tqdm
    return json, np, pd, time, torch, tqdm


@app.cell
def _(DATA_SOURCE, HF_TOKEN, IMG_SIZE, LOCAL_WILDS_DIR, TOY_CAMS, TOY_PER_CAM, TRAIN_N, VAL_N, ic, np):
    frame = ic.acquire_data(
        source=DATA_SOURCE, hf_token=HF_TOKEN, local_dir=LOCAL_WILDS_DIR,
        train_n=TRAIN_N, val_n=VAL_N, img_size=IMG_SIZE,
        n_cameras=TOY_CAMS, images_per_camera=TOY_PER_CAM,
    )
    ic.verify_frame(frame)
    print(f"provenance: {frame['provenance']} | images={len(frame['images'])}")
    (frame,)


@app.cell
def _(frame, np):
    splits = set(frame["split"].tolist())
    SEL_SPLIT = "id_val" if "id_val" in splits else "ood_val"
    train_idx = np.nonzero(frame["split"] == "train")[0]
    sel_idx = np.nonzero(frame["split"] == SEL_SPLIT)[0]
    ood_idx = np.nonzero(frame["split"] == "ood_val")[0]
    print(f"splits={sorted(splits)} | train={len(train_idx)} sel({SEL_SPLIT})={len(sel_idx)} ood_val={len(ood_idx)}")
    (train_idx, sel_idx, ood_idx, SEL_SPLIT)


@app.cell
def _(BACKBONE, torch):
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {DEVICE}")
    (DEVICE,)


@app.cell
def _(BACKBONE, DEVICE, frame, ic, torch):
    ic.set_seed(0)
    visual, preprocess, feat_dim, kind = ic.load_backbone(BACKBONE, DEVICE)
    head = torch.nn.Linear(feat_dim, frame["n_classes"]).to(DEVICE)
    n_params = sum(p.numel() for p in visual.parameters()) + sum(p.numel() for p in head.parameters())
    print(f"backbone={BACKBONE} kind={kind} feat_dim={feat_dim} params={n_params/1e6:.1f}M")
    (feat_dim, head, kind, preprocess, visual)


@app.cell
def _(DEVICE, IMG_SIZE, kind, np, torch):
    import torch.nn.functional as F

    def make_batch(imgs):
        t = torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).float() / 255.0
        if t.shape[-1] != IMG_SIZE:
            t = F.interpolate(t, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
        if kind == "clip":
            t = (t - 0.5) / 0.5  # CLIP normalize; fixed-size resize replaces preprocess's resize/crop
        return t.to(DEVICE)

    (F, make_batch)


@app.cell
def _(ic, np, train_idx, frame):
    # Deterministic precomputation: CLAHE is frozen, and the FDA partner swap is fixed by the
    # partner index, so both are computed once per data load (not per step).
    x_raw = frame["images"][train_idx]
    x_clahe = np.stack([ic.clahe_lab(im) for im in x_raw])
    partners = ic.make_fda_partner_index(frame["locations"][train_idx])
    x_fda = np.stack([ic.fda_swap_np(x_raw[i], x_raw[partners[i]]) for i in range(len(x_raw))])
    print(f"precomputed CLAHE + FDA variants for {len(x_raw)} train images")
    (partners, x_clahe, x_fda, x_raw)


@app.cell
def _(frame, ic, np):
    # Night-slice threshold: train-split luminance tertiles (cache from 00 if present).
    import json as _json

    cache = ic.CACHE_DIR / "luminance.json"
    night_t1 = None
    if cache.exists():
        night_t1 = float(_json.loads(cache.read_text())["train_tertiles"][0])
    if night_t1 is None:
        train_mask = frame["split"] == "train"
        lums = np.array([ic.luminance(im) for im in frame["images"][train_mask]])
        night_t1 = float(np.quantile(lums, 1 / 3))
    print(f"night-slice threshold (train luminance tertile 1): {night_t1:.3f}")
    (night_t1,)


@app.cell
def _(BATCH, BACKBONE, DEVICE, EPOCHS, FORCE, ILLUM_WEIGHT, LR, SEL_SPLIT, ic, json, make_batch,
      np, ood_idx, pd, sel_idx, time, torch, tqdm, train_idx, x_clahe, x_fda, x_raw, night_t1, frame):
    def run_dir_of(arm, seed):
        return ic.RUNS_DIR / f"illum1-ab1-{arm}-s{seed}"

    def evaluate(v, h, idx, bs=64):
        v.eval()
        logits, feats = [], []
        with torch.no_grad():
            for s in range(0, len(idx), bs):
                xb = make_batch([frame["images"][i] for i in idx[s:s + bs]])
                f = v(xb)
                logits.append(h(f).cpu().numpy())
                feats.append(f.cpu().numpy())
        v.train()
        return np.concatenate(logits), np.concatenate(feats)

    def train_arm(arm, seed):
        rd = run_dir_of(arm, seed)
        rec_path = rd / "run_record_ood_val.json"
        if rec_path.exists() and not FORCE:
            print(f"skip {rd.name}: run record exists (FORCE to redo)")
            return json.loads(rec_path.read_text())
        cfg = ic.ARM_COMPONENTS[arm]
        ic.set_seed(seed)
        visual_s, _, feat_dim_s, kind_s = ic.load_backbone(BACKBONE, DEVICE)
        head_s = torch.nn.Linear(feat_dim_s, frame["n_classes"]).to(DEVICE)
        opt = torch.optim.Adam(list(visual_s.parameters()) + list(head_s.parameters()), lr=LR)
        base = x_clahe if cfg["clahe"] else x_raw
        y_all = frame["labels"]
        labels_t = torch.from_numpy(y_all[train_idx]).to(DEVICE)
        ckpt = rd / "best.pt"
        rd.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        best_mf1, best_epoch = -1.0, -1
        history = []
        for epoch in range(EPOCHS):
            order = np.random.permutation(len(base))
            for s in tqdm(range(0, len(order), BATCH), desc=f"{arm}/s{seed} ep{epoch}", leave=False):
                sel = order[s:s + BATCH]
                imgs = [(x_fda[j] if (cfg["fda"] and np.random.rand() < ic.FROZEN["fda"]["apply_prob"])
                         else base[j]) for j in sel]
                logits = head_s(visual_s(make_batch(imgs)))
                loss = torch.nn.functional.cross_entropy(logits, labels_t[sel])
                if cfg["illum"]:
                    tname = np.random.choice(ic.FROZEN["illum_loss"]["teacher_transforms"])
                    timgs = [ic.TEACHER_TRANSFORMS[tname](base[j]) for j in sel]
                    with torch.no_grad():
                        t_logits = head_s(visual_s(make_batch(timgs)))
                    loss = loss + ILLUM_WEIGHT * ic.sym_kl(logits, t_logits)
                opt.zero_grad()
                loss.backward()
                opt.step()
            sel_logits, _ = evaluate(visual_s, head_s, sel_idx)
            mf1, _ = ic.macro_f1(sel_logits, y_all[sel_idx], frame["empty_label"])
            history.append({"epoch": epoch, f"sel_{SEL_SPLIT}_mf1": round(mf1, 4)})
            print(f"  {arm}/s{seed} ep{epoch}: sel({SEL_SPLIT}) mf1={mf1:.3f}")
            if mf1 > best_mf1:
                best_mf1, best_epoch = mf1, epoch
                torch.save({"visual": visual_s.state_dict(), "head": head_s.state_dict()}, ckpt)
        wall_hours = (time.time() - t0) / 3600
        ck = torch.load(ckpt, map_location=DEVICE)
        visual_s.load_state_dict(ck["visual"])
        head_s.load_state_dict(ck["head"])
        # Final readout on the full OOD-val split, at the best epoch.
        logits, feats = evaluate(visual_s, head_s, ood_idx)
        labels, locs = y_all[ood_idx], frame["locations"][ood_idx]
        lums = np.array([ic.luminance(im) for im in frame["images"][ood_idx]])
        night = frame["is_night"][ood_idx]
        mf1, ef1 = ic.macro_f1(logits, labels, frame["empty_label"])
        night_mf1 = ic.macro_f1(logits[lums <= night_t1], labels[lums <= night_t1],
                                frame["empty_label"])[0] if (lums <= night_t1).sum() > 5 else float("nan")
        record = {
            "run_id": f"illum1-ab1-{arm}-s{seed}",
            "arm": arm,
            "seed": seed,
            "track_tag": "nonstandard:clip",
            "prereg_id": "prereg_ILLUM1_AB1",
            "components": cfg,
            "backbone": BACKBONE,
            "provenance": frame["provenance"],
            "selection_split": SEL_SPLIT,
            "best_epoch": best_epoch,
            "ood_val_macro_f1": mf1,
            "empty_class_f1": ef1,
            "night_slice_mf1": night_mf1,
            "aurc": ic.aurc(logits, labels),
            "sel_risk_80": ic.selective_risk(logits, labels, 0.80),
            "sel_risk_90": ic.selective_risk(logits, labels, 0.90),
            "lossw_illum": ILLUM_WEIGHT if cfg["illum"] else 0.0,
            "wall_hours": wall_hours,
            "logits_path": str(rd / "logits_ood_val.npz"),
            "config": {"epochs": EPOCHS, "batch": BATCH, "lr": LR, "train_n": int(len(train_idx)),
                       "img_size": int(frame["images"].shape[1])},
            "history": history,
        }
        ic.save_run(rd, record, logits=logits, labels=labels, locations=locs, luminances=lums,
                    features=feats, images=frame["images"][ood_idx][:512], is_night=night)
        print(f"  {arm}/s{seed} done: ood_val mf1={mf1:.3f} (best ep {best_epoch}) -> {rd}")
        return record

    (evaluate, run_dir_of, train_arm)


@app.cell
def _(ARMS_TO_RUN, SEEDS, ic, pd, train_arm):
    records = []
    for arm in ARMS_TO_RUN:
        for seed in SEEDS:
            records.append(train_arm(arm, seed))
    rows = [ic.tracking_row(r) for r in records]
    df = pd.DataFrame(rows)
    ic.write_json(ic.RUNS_DIR / "smoke_records.json", {"records": records})
    df


@app.cell
def _(mo):
    mo.md(
        r"""
        **Next:** open `02_results_illum1.py` in this directory — it loads every run record +
        logits npz from `<WORK_ROOT>/runs/`, builds the readout/guard tables, runs the C2
        probes (camera-ID, illumination band), and evaluates C1/C2 against the prereg rules
        (`theta_eff` stays pending until the freeze owner fills it).
        """
    )
    return


if __name__ == "__main__":
    app.run()
