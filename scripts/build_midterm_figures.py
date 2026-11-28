"""Build traceable midterm tables and figures from the read-only W&B export."""

import hashlib
import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import typer
from loguru import logger

from iwild.config import REPORTS_DIR

matplotlib.use("Agg")

app = typer.Typer()
SPLITS = ["IDVal", "IDTest", "OODVal", "OODTest"]


@app.command()
def main(
    source: Path = REPORTS_DIR / "wandb_dump.json",
    output_dir: Path = REPORTS_DIR / "midterm",
) -> None:
    """Regenerate report inputs without training or evaluating any model."""
    runs = json.loads(source.read_text(encoding="utf-8"))
    by_id = {r["url"].rstrip("/").rsplit("/", 1)[-1]: r for r in runs}
    figures = output_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    def get(run_id):
        run = by_id[run_id]
        assert run["state"] == "finished", f"Incomplete result: {run_id}"
        return run

    rows = []

    def add(label, run_id, keys, scale=100.0, rule="Logged final summary"):
        run = get(run_id)
        values = [None if key is None else run["summary"][key] * scale for key in keys]
        assert all(v is None or 0 <= v <= 100 for v in values)
        rows.append(
            dict(
                model=label,
                run_id=run_id,
                url=run["url"],
                keys=keys,
                values=values,
                scale=scale,
                checkpoint_rule=rule,
            )
        )

    add(
        "Zero-shot CLIP ViT-B/16",
        "4307bppw",
        [f"eval/{s}/F1-macro_all" for s in SPLITS],
        rule="Latest completed zero-shot sanity run",
    )
    for variant, label in [("faithful", "faithful"), ("fixednorm", "fixed-norm")]:
        add(
            f"ResNet-50 + ABSGD ({label})",
            "resnet50-results-E5",
            [
                None,
                f"absgd/{variant}/official/id_test_f1_mean",
                None,
                f"absgd/{variant}/official/ood_test_f1_mean",
            ],
            scale=1,
            rule="Three-seed aggregate labelled official; validation summaries omitted",
        )
    add(
        "FLYP ViT-B/16",
        "r1pvlmht",
        [f"final/{s}_macro_f1" for s in ["id_val", "id_test", "val", "test"]],
        rule="Final summary, independent teammate implementation",
    )
    add(
        "AutoFT ViT-B/16",
        "kxv2f6tm",
        [f"{s}/F1-macro_all" for s in SPLITS],
        rule="Best ID-val epoch, transferred paper hyperparameters",
    )
    add(
        "AutoFT + WiSE-FT ViT-B/16",
        "79y316jo",
        [f"{s}/F1-macro_all" for s in SPLITS],
        rule="Alpha 0.8; repository sweep selects on ID-val",
    )
    add(
        "DFN CLIP ViT-H/14 (selected)",
        "dfn-vith14-ft-lr1e-05-s0",
        [f"{s}_macro_f1" for s in ["id_val", "id_test", "ood_val", "ood_test"]],
        scale=1,
        rule="Selected epoch 7, zero-based; summary selected-checkpoint keys",
    )

    table = [
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Model & IDVal & IDTest & OODVal & OODTest \\",
        r"\midrule",
    ]
    for row in rows:
        cells = ["--" if v is None else f"{v:.1f}" for v in row["values"]]
        table.append(row["model"].replace(" (selected)", "") + " & " + " & ".join(cells) + r" \\")
    table.extend([r"\bottomrule", r"\end{tabular}"])
    (output_dir / "baseline_table.tex").write_text("\n".join(table) + "\n", encoding="utf-8")

    fig, ax = plt.subplots(figsize=(8.0, 3.1))
    positions = list(range(len(rows)))
    for i, (split, colour) in enumerate(zip(SPLITS, ["#a6cee3", "#1f78b4", "#fdbf6f", "#e66101"])):
        ax.bar(
            [p + i * 0.19 for p in positions],
            [float("nan") if r["values"][i] is None else r["values"][i] for r in rows],
            width=0.19,
            label=split,
            color=colour,
        )
    labels = [
        "Zero-shot\nViT-B/16",
        "ABSGD\nfaithful",
        "ABSGD\nfixed-norm",
        "FLYP\nViT-B/16",
        "AutoFT\nViT-B/16",
        "AutoFT +\nWiSE-FT",
        "DFN ViT-H/14\nselected",
    ]
    ax.set_xticks([p + 0.285 for p in positions], labels, fontsize=8)
    ax.set_ylabel("Logged macro F1 (%)")
    ax.set_ylim(0, 70)
    ax.legend(ncol=4, frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(figures / "baselines_macrof1.pdf")
    plt.close(fig)

    def epoch_series(run_id, metric, epoch_key):
        hist = by_id[run_id]["history"]
        epochs = dict(hist[epoch_key])
        return [(epochs[step], value) for step, value in hist[metric] if step in epochs]

    fig, axes = plt.subplots(1, 2, figsize=(8.0, 2.6))
    points = []
    for run_id in ["pua9h1pu", "cf575o90"]:
        points.extend(epoch_series(run_id, "ft/id_val_F1-macro_all", "ft/epoch"))
    points.sort()
    assert len(points) == 20 and [p[0] for p in points] == list(range(20))
    best = get("cf575o90")["summary"]["IDVal_best/F1-macro_all"]
    axes[0].plot([p[0] for p in points], [100 * p[1] for p in points], "o-", ms=3, color="#1f78b4")
    axes[0].axhline(100 * best, ls="--", color="#666666", lw=0.8, label="Selected ID-val best")
    axes[0].axvline(15.5, ls=":", color="#666666", lw=0.8, label="Run boundary / resume")
    axes[0].set_title("AutoFT: joined interrupted and resumed runs", fontsize=9)
    axes[0].set_ylabel("ID-val macro F1 (%)")
    axes[0].legend(frameon=False, fontsize=7)
    for metric, label, colour in [
        ("id_val/f1_macro", "ID val", "#1f78b4"),
        ("val/f1_macro", "OOD val", "#e66101"),
    ]:
        points = epoch_series("dfn-vith14-ft-lr1e-05-s0", metric, "epoch")
        axes[1].plot(
            [p[0] for p in points],
            [100 * p[1] for p in points],
            "o-",
            ms=3,
            label=label,
            color=colour,
        )
    axes[1].set_title("DFN ViT-H/14: available validation history", fontsize=9)
    axes[1].set_ylabel("Logged macro F1 (%)")
    axes[1].legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.set_xlabel("Epoch (zero-based)")
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(figures / "training_curves.pdf")
    plt.close(fig)

    dfn = get("dfn-vith14-ft-lr1e-05-s0")
    selectors = [
        "msp",
        "rlog",
        "knn",
        "delta-knn",
        "delta-knn-rlog",
        "delta-knn-rlog-tuned",
        "delta-mds",
        "delta-mds-rlog",
        "delta-mds-rlog-tuned",
    ]
    selective = []
    lines = [r"\begin{tabular}{lrr}", r"\toprule", r"Selector & AURC & nAURC \\", r"\midrule"]
    for method in selectors:
        prefix = f"sc/finetuned/mixed/{method}"
        aurc, naurc = [dfn["summary"][f"{prefix}/{k}"] for k in ["aurc", "naurc"]]
        selective.append(dict(method=method, aurc=aurc, naurc=naurc, prefix=prefix))
        label = (
            method.replace("delta-", r"$\Delta$-")
            .replace("knn", "KNN")
            .replace("mds", "MDS")
            .replace("rlog", "RLog")
            .replace("msp", "MSP")
        )
        lines.append(label + f" & {aurc:.3f} & {naurc:.3f}" + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (output_dir / "selective_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    provenance = dict(
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        run_count=len(runs),
        baseline_rows=rows,
        preliminary_selectors=selective,
        selective_run_url=dfn["url"],
        metric_note="Macro-F1 definitions across teammate harnesses need audit; "
        "mixed AURC scale, composition and tuning split are not established.",
    )
    (output_dir / "results_provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
    )
    logger.success(f"Built tables, figures and provenance in {output_dir}")


if __name__ == "__main__":
    app()
