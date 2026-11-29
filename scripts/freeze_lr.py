"""Freeze the WP7 learning-rate decision across the program's records (single-freezer act).

Applies the stats lead's lr choice atomically:
1. prereg_X0_L1.json: lr.chosen = <mult> (the X0 freeze gains its last field),
2. prereg_X0b_L1.json / prereg_X2_L1.json: inherit the frozen lr in their lr notes,
3. deviation_log.md: one row recording the freeze and the WP7 table,
4. tracking_sheet.csv: fills lr_mult on the A/A seed rows if the choice differs from 1.0
   (per the execution pack's sheet discipline).

Printing (not running) the follow-ups keeps the human in the loop: commit + stage-code +
`run_x0_aa.sh <mult>`. Idempotent: re-running with the same value is a no-op.
"""

import csv
import json
from datetime import date
from pathlib import Path

import typer
from loguru import logger

app = typer.Typer()

PREREG_DIR = Path("reports/ascollab/prereg")
DEVLOG = Path("reports/ascollab/deviation_log.md")
SHEET = Path("reports/ascollab/tracking_sheet.csv")


@app.command()
def main(
    mult: float = typer.Option(..., "--mult", help="frozen lr multiplier (0.5, 1.0 or 2.0)"),
    table: str = typer.Option(
        "", "--table", help="one-line WP7 summary for the deviation log (optional)"
    ),
):
    """Freeze the lr multiplier across prereg_X0/X0b/X2, the deviation log and the sheet."""
    if mult not in (0.5, 1.0, 2.0):
        logger.error(f"--mult {mult} is not one of the WP7 trial multipliers (0.5, 1.0, 2.0)")
        raise typer.Exit(code=1)
    mult_str = f"{mult:.1f}"

    x0_path = PREREG_DIR / "prereg_X0_L1.json"
    x0 = json.loads(x0_path.read_text())
    if x0["lr"].get("chosen") == mult:
        logger.info(f"prereg_X0_L1 already frozen at {mult_str}; nothing to do")
        return
    if x0["lr"].get("chosen") is not None:
        logger.error(
            f"prereg_X0_L1 already frozen at {x0['lr']['chosen']} — a threshold is never "
            "changed after freezing; record a deviation instead"
        )
        raise typer.Exit(code=1)
    x0["lr"]["chosen"] = mult
    x0_path.write_text(json.dumps(x0, indent=2) + "\n")
    logger.success(f"prereg_X0_L1: lr.chosen = {mult_str}")

    for name in ("prereg_X0b_L1.json", "prereg_X2_L1.json"):
        p = PREREG_DIR / name
        if not p.exists():
            logger.warning(f"{name} not found; skipping")
            continue
        d = json.loads(p.read_text())
        note_key = "lr" if "lr" in d else "schedule"
        d.setdefault("lr", {})["chosen"] = mult
        d["lr"]["inherited_from"] = "prereg_X0_L1 (WP7 freeze)"
        p.write_text(json.dumps(d, indent=2) + "\n")
        logger.success(f"{name}: inherited lr.chosen = {mult_str} (was under '{note_key}')")

    row = (
        f"| {date.today().isoformat()} | X0/X0b/X2 | lr multiplier frozen at {mult_str} "
        f"(WP7 selection rule: max V-dev macro-F1 after cross-fit C){'; ' + table if table else ''} "
        "| stats lead sign-off | yes (the three WP7 trial scores) |\n"
    )
    with DEVLOG.open("a") as f:
        f.write(row)
    logger.success("deviation log: freeze row appended")

    if SHEET.exists() and mult_str != "1.0":
        rows = list(csv.reader(SHEET.open()))
        hdr, data = rows[0], rows[1:]
        n = 0
        for r in data:
            if r[0] == "L1" and r[1] == "A" and not r[7]:
                r[7] = mult_str
                n += 1
        with SHEET.open("w", newline="") as f:
            csv.writer(f).writerows([hdr] + data)
        logger.success(f"tracking sheet: lr_mult={mult_str} filled on {n} A/A seed rows")
    else:
        logger.info("tracking sheet: default 1.0 applies to blank seed rows; no edit needed")

    logger.info("follow-ups (human-in-the-loop):")
    logger.info(
        "  git add -f reports/ascollab/prereg && git commit -m 'Freeze lr at " + mult_str + "'"
    )
    logger.info("  .venv/bin/python scripts/aws/launch.py stage-code")
    logger.info(f"  scripts/aws/run_x0_aa.sh {mult_str}")


if __name__ == "__main__":
    app()
