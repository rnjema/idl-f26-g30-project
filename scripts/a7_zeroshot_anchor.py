"""A7 fallback: anchor the program's scorer to the team's logged zero-shot number.

The compendium's A7 pins the evaluator to the team's AutoFT+WiSE-FT checkpoint (OOD-val
40.21 +/- 0.1); that checkpoint is not local (Modal volume), so this runs the §12
counter-position fallback: reproduce the zero-shot CLIP ViT-B/16 OOD-val macro-F1 with
the same evaluator. Reference: three concordant `zeroshot_sanity` W&B runs
(y7zx7jw0, t7y4t6ad, 4307bppw): OOD-val macro-F1 = 0.1219-0.1226.

Scores the local zero-shot checkpoint on the official val split twice: the legacy WILDS
post_loop_metrics path (comparability with the logged number) and
iwild.eval.falsify_eval.macro_f1 (the scorer every program number uses). Writes a JSON
record for the deviation log / G0 evidence.
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import torch
import typer
from loguru import logger
from tqdm import tqdm

from iwild.config import MODELS_DIR, REPORTS_DIR
from iwild.eval.falsify_eval import macro_f1
from iwild.modeling.autoft_data import IWildCamSplit
from iwild.modeling.autoft_model import load_classifier

app = typer.Typer()

REFERENCE = {"ood_val_macro_f1": 0.1222, "runs": ["y7zx7jw0", "t7y4t6ad", "4307bppw"]}


@app.command()
def main(
    ckpt: Path = typer.Option(
        MODELS_DIR / "zeroshot" / "clip_vitb16_iwildcam.pt", "--ckpt", exists=True
    ),
    batch_size: int = typer.Option(64, "--batch-size"),
    num_workers: int = typer.Option(8, "--workers"),
    tolerance: float = typer.Option(
        0.005, "--tolerance", help="absolute macro-F1 tolerance vs the reference (0.5 pt)"
    ),
    out: Path = typer.Option(
        REPORTS_DIR / "ascollab" / "results" / "a7_zeroshot_anchor.json", "--out"
    ),
):
    """Run the zero-shot OOD-val anchor; assert both scorers match the reference."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"device: {device}; checkpoint: {ckpt}")
    model = load_classifier(ckpt, device=device)

    split = IWildCamSplit("val", model.val_preprocess)
    loader = torch.utils.data.DataLoader(
        split.dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    n = len(split.dataset)
    logger.info(f"official val split: {n} images")

    all_labels, all_preds, all_meta = [], [], []
    with torch.no_grad():
        for images, labels, meta in tqdm(loader, desc="zero-shot OOD-val"):
            outputs, _, _, _ = model(images.to(device))
            all_labels.append(labels)
            all_preds.append(outputs.cpu())
            all_meta.extend(meta)
    y = torch.cat(all_labels).numpy()
    logits_t = torch.cat(all_preds)
    logits = logits_t.numpy()
    pred = logits.argmax(axis=1)

    # legacy path: the official WILDS eval on the same predictions (what evaluate_split logs)
    legacy_metrics = split.post_loop_metrics(torch.cat(all_labels), logits_t, all_meta)
    legacy_f1 = float(legacy_metrics["F1-macro_all"])
    program_f1 = macro_f1(y, pred, n_classes=int(logits.shape[1]))
    acc = float((pred == y).mean())

    record = {
        "assertion": "A7 (fallback per Compendium Section 12 counter-position)",
        "checkpoint": str(ckpt),
        "split": "official val (OOD-val), 14,961 images",
        "reference": REFERENCE,
        "legacy_wilds_macro_f1": legacy_f1,
        "program_macro_f1": program_f1,
        "accuracy": acc,
        "tolerance": tolerance,
        "legacy_delta": legacy_f1 - REFERENCE["ood_val_macro_f1"],
        "program_delta": program_f1 - REFERENCE["ood_val_macro_f1"],
        "scorers_agree": abs(legacy_f1 - program_f1) < 1e-6,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2))
    logger.info(
        f"legacy WILDS macro-F1 {legacy_f1:.4f} (delta {record['legacy_delta']:+.4f}); "
        f"program macro-F1 {program_f1:.4f} (delta {record['program_delta']:+.4f}); "
        f"acc {acc:.4f}; record at {out}"
    )
    assert record["scorers_agree"], "legacy and program scorers disagree on identical preds"
    assert abs(record["legacy_delta"]) <= tolerance, (
        f"legacy macro-F1 {legacy_f1:.4f} outside {tolerance} of reference "
        f"{REFERENCE['ood_val_macro_f1']}"
    )
    logger.success("A7 fallback PASS: evaluator anchored to the zero-shot reference")


if __name__ == "__main__":
    app()
