# ncs-cells — one transparent, self-contained notebook per NCS matrix cell

Every cell of the X2 factorial as its own runnable notebook: what the cell is, what its
modules *do* (demonstrated live on CPU in seconds), then smoke → train → readout via the same
production CLI (`iwild.modeling.cell_train`) the AWS fleet uses. Run them on Molab / Colab /
Kaggle / local — the first cell fetches the repo and the public dataset by itself.

## The matrix

| Notebook | Modules | Its question in the factorial |
|---|---|---|
| `cell_000.ipynb` | — (plain backbone) | The floor every increment is measured against |
| `cell_A.ipynb` | A | How much is just lighting-invariance? |
| `cell_L.ipynb` | L (tied loop, T=4) | Do refined features help on their own? |
| `cell_R.ipynb` | R (restoration, T=1) | Does the clean-view anchor help without the loop? |
| `cell_LR.ipynb` | L+R | Is the loop the vehicle for restoration? |
| `cell_AL.ipynb` | A+L | Do A and L stack without R? |
| `cell_AR.ipynb` | A+R | Is the loop needed, or is A+R enough? |
| `cell_ALR.ipynb` | **A+L+R (the recipe)** | S1: beat A by the pre-declared margin |
| `cell_UA.ipynb` | U+A (untied control) | Is weight sharing itself the point of L? |
| `cell_URA.ipynb` | U+R+A (untied control) | S2: does tied match untied at ~4× fewer loop params? |
| `cell_ALRPL.ipynb` | A+L+R+PL (placebo) | If placebo matches the recipe, the content was irrelevant |

## What "transparent" means here

Each notebook *shows* its modules before running anything:

- **A cells** render a real photo next to its IR-sim and low-light-sim degradations.
- **L/U cells** print the parameter cost of weight sharing (ResNet-50: 23.9M base → 28.3M tied
  vs 41.7M untied) and run one forward through the iterates.
- **R cells** compute the restoration loss on a degraded/clean pair and explain the stop-grad anchor.
- **The placebo cell** proves the placebo degradation is the identity (same compute, no content).
- **Every cell** resolves its spec via `cells.parse_cell` and prints it, so the notebook *is*
  the documentation of what ran.

## Conventions (same as ncs-crop)

- Bootstrap cell walks up to find the repo (or clones it on a fresh platform), ensures the
  public iWildCam download; slabs + prereg pack ship with the repo.
- Settings via env vars: `NCS_LANE` (L1/L2/L3), `NCS_SEED`, `NCS_EPOCHS` (6 = proxy, 12 = full),
  `NCS_LR_MULT` (frozen 2.0), `NCS_PREREG`, `NCS_SMOKE`.
- Smoke cell runs `--limit-steps 2` on seed 99 (keeps its checkpoints clear of real runs);
  training is resumable per run directory.
- Readout cell prints the run record (V-dev/V-cal macro-F1, GPU hours) and writes a JSON summary.
- **Protocol:** X2 runs count only after `prereg_X2_L1` is frozen (check the deviation log);
  evaluation stays on V-dev/V-cal; the test split is never touched.

**Timing guide (6-epoch proxy, one seed):** L2 ViT-B @224 ≈ 1.5 h on L4/A10G (3–4 h T4/P100);
L1 ResNet @448 ≈ 2× that; L3 ≈ L2. Loop cells add ~20–40% step time; untied cells add parameters
but similar step time.

**Note for bare-notebook use:** running a lone `.ipynb` uploaded to Colab clones the team repo
from GitHub `main` — the `ncs-crop/` and `ncs-cells/` directories must be pushed there for that
path to work (running inside any clone of the repo works today).
