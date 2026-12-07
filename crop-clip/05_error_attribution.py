"""05_error_attribution.py — join sealed crop-arm predictions to MegaDetector box geometry.

Answers the peer-review question: how much of the remaining classification error comes from
inaccurate crops (cut-off / misaligned / background-heavy boxes, multi-animal photos)?

Fully artifact-only: reads the sealed test logits (`data/raw/cropclip/readout/testlogits/`),
the frozen per-arm configs (`crop-clip/readout/readout_config_*.json`) and the crop index —
no test photos are viewed, no model is rerun, nothing is retuned. The eval chain
(`photo_probs`, `burst_blend`) is ported verbatim from `04_eval.ipynb` and verified against
the sealed numbers in `readout/ood_test_results.csv` before any attribution is computed.

Run:  .venv/bin/python crop-clip/05_error_attribution.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

import common as cc

ROOT = Path(__file__).resolve().parent
PROJ = ROOT.parent
READOUT = ROOT / "readout"
CROPCLIP_DATA = PROJ / "data" / "raw" / "cropclip" / "readout"
TESTLOGITS = CROPCLIP_DATA / "testlogits"
VALLOGITS = CROPCLIP_DATA / "vallogits"
META_CSV = PROJ / "data" / "raw" / "iwildcam_v2.0" / "metadata.csv"

ARMS = ["B-crop-rn50-s0", "B-crop-vitb16-s0", "B-crop-vitl14-s0", "B-crop-vith14-s0"]
EDGE_EPS = 1e-9  # boxes are clipped to the frame, so edge contact is exact 0 / 1


# ── eval chain, ported verbatim from 04_eval.ipynb (cells 5 and 9) ──────────────
def photo_probs(logits, items, photos, tau, rule, tau_la, log_prior):
    """Photo-level class probabilities from item logits. Returns (probs [n_photos, 182], has_box)."""
    n = len(photos)
    pos = pd.Series(np.arange(n), index=photos["filename"].to_numpy())
    lg = logits.astype(np.float64)
    if tau_la:
        lg = lg - tau_la * log_prior[None, :]
    probs = np.zeros((n, cc.N_CLASSES))
    keep = items["conf"].to_numpy() >= tau
    has = np.zeros(n, dtype=bool)
    if keep.any():
        _lg = lg[keep]
        _photo = pos.loc[items["filename"].to_numpy()[keep]].to_numpy()
        p = np.exp(_lg - _lg.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        if rule == "top":
            _conf = items["conf"].to_numpy()[keep]
            _order = np.lexsort((-_conf, _photo))
            _first = _order[np.r_[True, _photo[_order][1:] != _photo[_order][:-1]]]
            probs[_photo[_first]] = p[_first]
        else:
            np.add.at(probs, _photo, p)
            _cnt = np.bincount(_photo, minlength=n)
            has = _cnt > 0
            probs[has] /= _cnt[has][:, None]
        has = np.bincount(_photo, minlength=n) > 0
    probs[~has] = 0.0
    probs[~has, cc.EMPTY_Y] = 1.0
    return probs, has


def burst_blend(probs, bursts, beta):
    """p <- (1 - beta) * p + beta * mean over the photo's burst (plan row F)."""
    if beta <= 0:
        return probs
    _codes, _ = pd.factorize(bursts)
    _sums = np.zeros((int(_codes.max()) + 1, probs.shape[1]))
    np.add.at(_sums, _codes, probs)
    _mean = _sums / np.bincount(_codes, minlength=len(_sums))[:, None]
    return (1 - beta) * probs + beta * _mean[_codes]


# ── geometry features per photo ─────────────────────────────────────────────────
def edge_touch(df, m=EDGE_EPS):
    return (df["x"] <= m) | (df["y"] <= m) | (df["x"] + df["w"] >= 1 - m) | (df["y"] + df["h"] >= 1 - m)


def photo_geometry(items, photos, tau):
    """Per-photo box-geometry aggregates over qualifying boxes (conf >= tau)."""
    n = len(photos)
    pos = pd.Series(np.arange(n), index=photos["filename"].to_numpy())
    it = items[items["conf"] >= tau].copy()
    it["photo"] = pos.loc[it["filename"]].to_numpy()
    it["area"] = it["w"] * it["h"]
    it["edge"] = edge_touch(it)
    it["edge_m1"] = edge_touch(it, 0.01)  # within 1% of the frame edge (~4-8 px)
    g = it.groupby("photo")
    feat = pd.DataFrame(index=np.arange(n))
    feat["n_qual"] = g.size().reindex(np.arange(n), fill_value=0)
    feat["any_edge"] = g["edge"].max().reindex(np.arange(n), fill_value=False).astype(bool)
    feat["any_edge_m1"] = g["edge_m1"].max().reindex(np.arange(n), fill_value=False).astype(bool)
    feat["max_conf"] = g["conf"].max().reindex(np.arange(n))
    feat["mean_area"] = g["area"].mean().reindex(np.arange(n))
    # top box = highest-confidence qualifying box (same order as the eval's "top" rule)
    order = np.lexsort((-it["conf"].to_numpy(), it["photo"].to_numpy()))
    first = order[np.r_[True, it["photo"].to_numpy()[order][1:] != it["photo"].to_numpy()[order][:-1]]]
    top = it.iloc[first].set_index("photo")
    feat["top_area"] = top["area"].reindex(np.arange(n))
    feat["top_edge"] = top["edge"].reindex(np.arange(n)).astype("boolean")
    return feat


def strata_table(df, err, label):
    """Error rate and share of errors per stratum. df carries the geometry columns."""
    rows = []

    def add(name, mask):
        mask = mask.fillna(False).to_numpy() if hasattr(mask, "fillna") else mask
        sub = df[mask]
        e = int(err[mask].sum())
        rows.append(
            {
                "table": label,
                "stratum": name,
                "n_photos": len(sub),
                "n_errors": e,
                "err_rate_%": round(100 * e / max(len(sub), 1), 2),
                "share_of_errors_%": round(100 * e / max(int(err.sum()), 1), 2),
            }
        )

    add("all photos", pd.Series(True, index=df.index))
    add("no qualifying box (pred. empty pre-burst)", df["n_qual"] == 0)
    add("exactly 1 qualifying box", df["n_qual"] == 1)
    add(">=2 qualifying boxes (averaged)", df["n_qual"] >= 2)
    add("any qualifying box touches frame edge", df["any_edge"])
    add("any qualifying box within 1% of edge", df["any_edge_m1"])
    add("top box touches frame edge", df["top_edge"] == True)  # noqa: E712
    add("top box area <1% of image (tiny/blurry)", df["top_area"] < 0.01)
    add("top box area 1-5%", (df["top_area"] >= 0.01) & (df["top_area"] < 0.05))
    add("top box area 5-50%", (df["top_area"] >= 0.05) & (df["top_area"] <= 0.5))
    add("top box area >50% (background/text leak)", df["top_area"] > 0.5)
    add("max box conf < 0.5 (weak box)", df["max_conf"] < 0.5)
    add("day", df["light"] == "day")
    add("infrared", df["light"] == "infrared")
    add("animal photo", ~df["is_empty"])
    add("empty photo", df["is_empty"])
    boxed = df["n_qual"] >= 1
    add("boxed: any edge / tiny / weak / multi (union)",
        boxed & (df["any_edge"] | (df["top_area"] < 0.01) | (df["max_conf"] < 0.5) | (df["n_qual"] >= 2)))
    add("boxed: none of those flags (clean crop)",
        boxed & ~(df["any_edge"] | (df["top_area"] < 0.01) | (df["max_conf"] < 0.5) | (df["n_qual"] >= 2)))
    return rows


def decomp_2x2(y, pred, is_empty):
    """True/pred empty-vs-animal decomposition; shares are of all errors."""
    err = pred != y
    cells = {
        "animal -> empty (miss)": (~is_empty) & (pred == cc.EMPTY_Y),
        "animal -> wrong animal": (~is_empty) & (pred != cc.EMPTY_Y) & err,
        "empty -> animal (false box)": is_empty & (pred != cc.EMPTY_Y),
        "empty -> empty (correct)": is_empty & (pred == cc.EMPTY_Y),
    }
    return [
        {"cell": k, "n": int(v.sum()),
         "share_of_errors_%": (round(100 * v.sum() / max(err.sum(), 1), 2) if "correct" not in k else None)}
        for k, v in cells.items()
    ]


def main():
    photos = pd.read_csv(CROPCLIP_DATA / "crop_index" / "photos_index.csv.gz")
    crops = pd.read_csv(CROPCLIP_DATA / "crop_index" / "crops_index.csv.gz",
                        usecols=["crop_id", "x", "y", "w", "h"])
    meta = pd.read_csv(META_CSV, usecols=["split", "y"])
    counts = np.bincount(meta.loc[meta["split"] == "train", "y"], minlength=cc.N_CLASSES).astype(np.float64)
    log_prior = np.log(counts / counts.sum())

    test_photos = photos[photos["split"].isin(["id_test", "test"])].reset_index(drop=True)
    val_photos = photos[photos["split"] == "val"].reset_index(drop=True)
    sealed = pd.read_csv(READOUT / "ood_test_results.csv").set_index("arm")

    verify_rows, geom_rows, test_rows, val_rows, decomp_rows = [], [], [], [], []
    for tag in ARMS:
        cfg = json.loads((READOUT / f"readout_config_{tag}.json").read_text())["knobs"]
        tau, rule, tau_la, beta = cfg["tau_det"], cfg["rule"], cfg["tau_la"], cfg["beta"]

        items = pd.read_csv(TESTLOGITS / tag / "test_items.csv.gz")
        logits = np.load(TESTLOGITS / tag / "test_logits_best.npz")["logits"]
        assert len(items) == len(logits)
        assert set(items["filename"]) <= set(test_photos["filename"])

        probs, _ = photo_probs(logits, items, test_photos, tau, rule, 0.0, log_prior)
        pred_raw = probs.argmax(1)
        probs_la, _ = photo_probs(logits, items, test_photos, tau, rule, tau_la, log_prior)
        pred_la = probs_la.argmax(1)
        pred_lab = burst_blend(probs_la, test_photos["burst"].to_numpy(), beta).argmax(1)

        m_test = (test_photos["split"] == "test").to_numpy()
        y_test = test_photos.loc[m_test, "y"].to_numpy()
        got = {
            "raw": 100 * cc.macro_f1(y_test, pred_raw[m_test]),
            "+la": 100 * cc.macro_f1(y_test, pred_la[m_test]),
            "+la+burst": 100 * cc.macro_f1(y_test, pred_lab[m_test]),
        }
        want = {"raw": sealed.loc[tag, "test_raw"], "+la": sealed.loc[tag, "test_la"],
                "+la+burst": sealed.loc[tag, "test_la_burst"]}
        for k in got:
            verify_rows.append({"arm": tag, "row": k, "recomputed": round(got[k], 3),
                                "sealed": want[k], "diff": round(got[k] - want[k], 3)})
        assert all(abs(got[k] - want[k]) < 0.05 for k in got), f"{tag}: chain mismatch vs sealed"
        logger.success(f"{tag}: chain verified vs sealed ({got['+la+burst']:.2f} = sealed)")

        # geometry: OOD-test photos (where the sealed errors live) and the id_test+test
        # universe the eval notebook loads; qualifying = conf >= the arm's frozen tau_det
        tp = test_photos[m_test].reset_index(drop=True)
        for uname, um in (("test", m_test), ("id_test+test", np.ones(len(test_photos), bool))):
            up = test_photos[um].reset_index(drop=True)
            for tq, name in ((tau, f"tau_det={tau}"), (0.1, "item floor 0.1")):
                feat = photo_geometry(items, test_photos, tq).loc[um].reset_index(drop=True)
                for light, mlight in (("all", np.ones(len(up), bool)),
                                      ("day", (up["light"] == "day").to_numpy()),
                                      ("infrared", (up["light"] == "infrared").to_numpy())):
                    f = feat[mlight]
                    fb = f[f["n_qual"] > 0]
                    geom_rows.append({
                        "arm": tag, "universe": uname, "qualifying": name, "subset": light,
                        "n_photos": int(mlight.sum()),
                        "pct_no_box": round(100 * (f["n_qual"] == 0).mean(), 2),
                        "pct_multibox": round(100 * (f["n_qual"] >= 2).mean(), 2),
                        "pct_multibox_boxed": round(100 * (fb["n_qual"] >= 2).mean(), 2),
                        "pct_any_edge": round(100 * f["any_edge"].mean(), 2),
                        "pct_any_edge_boxed": round(100 * fb["any_edge"].mean(), 2),
                        "pct_any_edge_m1": round(100 * f["any_edge_m1"].mean(), 2),
                        "pct_any_edge_m1_boxed": round(100 * fb["any_edge_m1"].mean(), 2),
                        "pct_top_edge": round(100 * f["top_edge"].mean(), 2),
                        "mean_boxes": round(float(f["n_qual"].mean()), 3),
                        "mean_boxes_boxed_only": round(float(fb["n_qual"].mean()), 3),
                    })

        # error attribution on the final (+LA+burst) predictions
        feat = photo_geometry(items, test_photos, tau).loc[m_test].reset_index(drop=True)
        df = pd.concat([tp[["is_empty", "light"]].reset_index(drop=True), feat], axis=1)
        err = (pred_lab[m_test] != y_test)
        test_rows += strata_table(df, pd.Series(err), tag)
        for r in decomp_2x2(y_test, pred_lab[m_test], tp["is_empty"].to_numpy()):
            decomp_rows.append({"arm": tag, **r})

        # val side (same frozen knobs, val photos only — mirrors 04_eval tuning universe)
        vitems = pd.read_csv(VALLOGITS / tag / "eval_items.csv.gz")
        vnpz = list((VALLOGITS / tag).glob("epoch*.npz"))
        assert len(vnpz) == 1, f"{tag}: expected one val npz, found {vnpz}"
        vlogits = np.load(vnpz[0])["logits"]
        _vm = vitems["filename"].isin(set(val_photos["filename"])).to_numpy()  # artifact also holds id_test
        vitems = vitems[_vm].reset_index(drop=True)
        vlogits = vlogits[_vm]
        vitems = vitems.merge(crops, on="crop_id", how="left", validate="one_to_one")
        vprobs, _ = photo_probs(vlogits, vitems, val_photos, tau, rule, tau_la, log_prior)
        vpred = burst_blend(vprobs, val_photos["burst"].to_numpy(), beta).argmax(1)
        vy = val_photos["y"].to_numpy()
        logger.info(f"{tag}: val check {100 * cc.macro_f1(vy, vpred):.2f} "
                    f"(frozen val F1 {json.loads((READOUT / f'readout_config_{tag}.json').read_text())['val']['macro_f1']})")
        vfeat = photo_geometry(vitems, val_photos, tau)
        vdf = pd.concat([val_photos[["is_empty", "light"]].reset_index(drop=True), vfeat], axis=1)
        val_rows += strata_table(vdf, pd.Series(vpred != vy), tag)

    pd.DataFrame(verify_rows).to_csv(READOUT / "error_attribution_verify.csv", index=False)
    pd.DataFrame(geom_rows).to_csv(READOUT / "error_attribution_geometry.csv", index=False)
    pd.DataFrame(test_rows).to_csv(READOUT / "error_attribution_test.csv", index=False)
    pd.DataFrame(val_rows).to_csv(READOUT / "error_attribution_val.csv", index=False)
    pd.DataFrame(decomp_rows).to_csv(READOUT / "error_attribution_decomp.csv", index=False)
    logger.success(f"wrote 5 tables to {READOUT}")

    geo = pd.DataFrame(geom_rows)
    print("\n== geometry (headline arm B-crop-vith14-s0) ==")
    print(geo[geo["arm"] == "B-crop-vith14-s0"].to_string(index=False))
    print("\n== error decomposition (+LA+burst, OOD test) ==")
    print(pd.DataFrame(decomp_rows).to_string(index=False))
    print("\n== strata (B-crop-vith14-s0, OOD test) ==")
    st = pd.DataFrame(test_rows)
    print(st[st["table"] == "B-crop-vith14-s0"].to_string(index=False))


if __name__ == "__main__":
    main()
