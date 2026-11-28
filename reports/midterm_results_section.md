# Consolidated midterm results

Updated 22 October 2026 from 35 W&B runs. The complete report is
[PDF](midterm/main.pdf) / [LaTeX](midterm/main.tex);
[evidence notes](midterm/evidence_notes.md) document corrections and open protocol issues.

Section 2 explains robust fine-tuning and summarizes how FLYP retains CLIP's
contrastive objective while AutoFT uses shifted validation feedback to select a
weighted objective and training settings. The completed AutoFT result uses transferred
published settings. WiSE-FT is identified as a complementary weight-interpolation step.

The revised report follows the supplied proposal layout and uses a more explanatory
reporting style. It retains the original selective-classification aims and develops
second-stage expert routing, YOLO–CLIP crops and CLIP/DINOv3 agreement as proposed
extensions. BIRCH compression remains an optional efficiency experiment after the
uncompressed selector comparison is stable. These ideas are not reported as completed
experiments or established improvements.

The report now embeds a research-style ViT-B/16 schematic, including the patch-to-token
path, transformer blocks with residual connections, and implemented classification head.
The findings are brought together as: (1) AutoFT/WiSE-FT improve the logged classifier
results; (2) substantial familiar/unseen-camera gaps remain; and (3) preliminary
feature-distance selector gains depend on tuning and need a controlled OOD comparison.
The report retains the validation plots and original proposal structure.

Section 4.1 explains the role and background of each experiment and acknowledges
backbone, input resolution, pretraining, loss, seed/batch and normalization differences.
The expanded main content ends on page 5, with references continuing on page 6.
[Experiment register](midterm/experiment_register.md) provides full run settings,
checkpoint rules and limitations. An executed notebook confirms the earlier
100-trial/10-step search; this is a development experiment whose returned settings and
historical implementation need reconciliation, not another completed classifier result.

## Classifier results

Logged macro F1 (%). ResNet uses three-seed selected-checkpoint aggregates;
other trained CLIP rows each represent one training run. Cross-harness metric definitions
remain under audit. Missing cells are not checkpoint-matched in the export.

| Model | IDVal | IDTest | OODVal | OODTest | Source |
|---|---:|---:|---:|---:|---|
| Zero-shot CLIP ViT-B/16 | 8.8 | 8.7 | 12.3 | 11.0 | [run](https://forge.coreweave.com/wandb/team-support-vectors-idlf26/iwilds/runs/4307bppw) |
| ResNet-50 + ABSGD (faithful) | -- | 41.2 | -- | 27.1 | [run](https://forge.coreweave.com/wandb/team-support-vectors-idlf26/iwilds/runs/resnet50-results-E5) |
| ResNet-50 + ABSGD (fixed-norm) | -- | 49.4 | -- | 33.9 | [run](https://forge.coreweave.com/wandb/team-support-vectors-idlf26/iwilds/runs/resnet50-results-E5) |
| FLYP ViT-B/16 | 43.2 | 49.3 | 32.9 | 30.8 | [run](https://forge.coreweave.com/wandb/team-support-vectors-idlf26/iwilds/runs/r1pvlmht) |
| AutoFT ViT-B/16 | 49.4 | 43.4 | 39.1 | 34.8 | [run](https://forge.coreweave.com/wandb/team-support-vectors-idlf26/iwilds/runs/kxv2f6tm) |
| AutoFT + WiSE-FT ViT-B/16 | 49.8 | 47.1 | 40.2 | 37.1 | [run](https://forge.coreweave.com/wandb/team-support-vectors-idlf26/iwilds/runs/79y316jo) |
| DFN CLIP ViT-H/14 (selected) | 56.4 | 59.7 | 50.3 | 45.7 | [run](https://forge.coreweave.com/wandb/team-support-vectors-idlf26/iwilds/runs/dfn-vith14-ft-lr1e-05-s0) |

AutoFT improves over FLYP by 4.0 OOD-test percentage points; WiSE-FT adds
2.2 points over AutoFT (6.2 over FLYP). These are descriptive single-run differences,
with distinct seeds and recipes. AutoFT transfers the published objective/hyperparameters;
the records do not establish a completed fresh hyperparameter search.

DFN uses selected epoch 7 (zero-based): 45.7 OOD-test. Its last-epoch result is 46.1.
ResNet fixed-norm (33.9) exceeds FLYP (30.8), so universal CLIP dominance is unsupported.

## Preliminary selector findings

DFN fine-tuned mixed evaluation; native logged units, lower is better.

| Selector | AURC | nAURC |
|---|---:|---:|
| msp | 4.314 | 0.169 |
| rlog | 4.655 | 0.191 |
| knn | 3.450 | 0.115 |
| delta-knn | 3.633 | 0.126 |
| delta-knn-rlog | 4.324 | 0.170 |
| delta-knn-rlog-tuned | 3.273 | 0.104 |
| delta-mds | 5.814 | 0.264 |
| delta-mds-rlog | 4.479 | 0.180 |
| delta-mds-rlog-tuned | 4.509 | 0.182 |

[Selector source run](https://forge.coreweave.com/wandb/team-support-vectors-idlf26/iwilds/runs/dfn-vith14-ft-lr1e-05-s0). Tuned delta-KNN + RLog reduces
logged AURC by 24.1% versus MSP; the untuned combination does not beat MSP.
The mixed-set composition, fitting/tuning split, checkpoint, AURC scale and nAURC
definition are unresolved. Risk at 80%/90% coverage is unavailable. These are exploratory
findings, not final OOD-only results.

## Protocol and next milestone

- FLYP, ResNet and DFN histories repeatedly evaluate OOD test. A once-only test claim
  is unsupported; exclude oracle results and document prior exposure.
- ID validation and ID test share training cameras. Training/ID, OOD-val and OOD-test
  location groups are disjoint.
- Full-training classifier results do not establish the A/B selector protocol. Persist
  the 194/49-camera partition, train on A, fit selector evidence on B and tune on OOD val.
- CF-Delta compression, learned combinations and augmentation consistency remain planned.
- Obtain evaluator code and per-example scores to reconcile metrics and reproduce
  selector comparisons before final evaluation.

Exact keys, unit conversions and checkpoint rules:
[results_provenance.json](midterm/results_provenance.json).
Regenerate tables and figures with:

~~~powershell
.venv/Scripts/python.exe scripts/build_midterm_figures.py
~~~
