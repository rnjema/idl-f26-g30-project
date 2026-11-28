# Midterm evidence and reconciliation notes

Audited on 22 October 2026. The canonical report is [main.tex](main.tex), with the compiled
[PDF](main.pdf). The previous results-section draft is replaced by a generated summary
at [../midterm_results_section.md](../midterm_results_section.md).

## Sources and regeneration

The read-only W&B export contains 35 project runs, including setup, smoke, failed,
training and evaluation runs. It was refreshed with the existing project credentials;
no model was trained or evaluated during consolidation. The complete local export is
reports/wandb_dump.json (git-ignored). Its SHA-256 and the exact table inputs are preserved
in [results_provenance.json](results_provenance.json). W&B URLs in that file point to the
configured CoreWeave-hosted service, not an assumed wandb.ai project.

From the repository root:

~~~powershell
$env:WANDB_API_USE_SERVICE = 'false'
.venv/Scripts/python.exe scripts/wandb_dump_all.py
.venv/Scripts/python.exe scripts/build_midterm_figures.py
~~~

The report builder uses fixed run IDs and explicit metric keys. It generates both TeX
tables, both figures and the provenance file. Refreshing W&B alone must not silently
change the selected runs. Histories are sampled; scalar summaries are used for tables.

## Corrections to the drafts

- AutoFT's completed run is stage=ft. Its final loss weights, seed 34, learning rate
  0.0001362453128517931 and weight decay 0.604213756042692 equal the repository's published
  hyperparameter JSON. Search attempts in the exported W&B records are failed/crashed;
  the later-supplied internal chat reports a 100-trial search with a best result at trial
  94. The executed local notebook was subsequently located and confirms all 100 trials,
  a 10-step inner budget, and the best-trial message. Its returned configuration differs
  from the published run, but the historical inner-loop CE handling cannot be inferred
  from Optuna's parameter dictionary alone. No completed classifier evaluation for
  trial 94 is established. See experiment_register.md. The table retains the verified
  published-configuration classifier result. Configuration hopt_evals=500 is a requested
  setting, not evidence of 500 completed trials.
- Actual cloud fine-tuning config: batch_size=128, accumulation_steps=2, ft_epochs=20.
  Avoid substituting the local defaults. The final fine-tuner steps every batch while
  scaling the loss; do not describe this as conventional gradient accumulation.
- AutoFT OOD-test gain over FLYP: (0.34833529591560364 -
  0.3083568811416626)*100 = 3.9978414774 percentage points.
- WiSE-FT OOD-test gain over AutoFT: 2.2429823875 points, not 2.5.
  Gain over FLYP: 6.2408238649 points (6.2 to one decimal, not 6.3).
- WiSE-FT ID-val gain over AutoFT: 0.3426849842 points.
- Latest completed zero-shot run is 4307bppw. Earlier repeated zero-shot runs differ slightly;
  the table selects the latest explicitly, without claiming bit-identical initializations.
- The ResNet aggregate's selected/official test fields were formerly combined with
  last-epoch validation fields from individual seed summaries. Those validation cells
  are now omitted. No oracle aggregate is used.
- DFN selected-checkpoint fields are id_val_macro_f1, id_test_macro_f1,
  ood_val_macro_f1 and ood_test_macro_f1 (already percent units). Selected epoch=7,
  zero-based, gives OOD-test 45.7458596059. Slash fields such as test/f1_macro are
  last-epoch fractional values; 46.1109471643 belongs to the last checkpoint.
  The precise validation criterion for selected_epoch remains to be confirmed.
- ResNet's fixed-norm OOD-test mean (33.93) exceeds FLYP (30.84), so the prior claim
  that all CLIP fine-tunes dominate ResNet is unsupported.
- ID splits share training cameras; only the train/ID, OOD-val and OOD-test location
  groups are disjoint. A reverse ordering of ID-val/ID-test F1 does not prove a label swap.
- The A/B partition command exists; data/interim/location_split.json was absent locally.
  Prior drafts' claims that the partition, split-A classifier or selector harness were
  already verified/queued cannot be established from this checkout.
- Official-split classifier runs use full training locations. A split-A classifier is
  still required before a location-disjoint split-B selector experiment.
- FLYP has 20 OOD-test history entries; a representative ResNet run has 34 and DFN has 9.
  The once-only OOD-test claim cannot be retained. Existing exposure cannot be undone;
  oracle values are excluded and future selection must stay on validation data.
- AutoFT histories pua9h1pu and cf575o90 join at epochs 15/16. The best ID-val
  score occurs at epoch 8 (zero-based), before interruption, and agrees with the final
  checkpoint evaluation. This establishes metric agreement, not bitwise resume equivalence.
- Cross-harness macro F1 remains provisional: WILDS explicitly passes labels=unique(y_true);
  ResNet logs f1_authors separately from f1_macro. Exported summaries alone do not explain
  the implementation difference. Obtain evaluator code/predictions before claiming parity.

## Preliminary selective results

Run dfn-vith14-ft-lr1e-05-s0 includes sc/finetuned/mixed/* results that were omitted from
the earlier drafts. They are now included with their native logged AURC/nAURC units.
Tuned delta-knn-rlog AURC=3.27325394665 versus MSP=4.31352002579 corresponds to a
24.1164% relative reduction. Untuned delta-knn-rlog=4.32370124163 does not beat MSP.

The export does not establish mixed-set composition, evidence-store locations, fitting
versus validation separation, the lambda-selection split, AURC scaling, nAURC definition,
or the checkpoint used for these selector scores. It contains neither raw per-example
scores nor risk at 80%/90% coverage. These numbers support an exploratory within-run
comparison only; they are not OOD-only, location-disjoint CF-Delta results.

## Literature verification

Primary paper records were checked for titles, authors and identifiers. Repaired FLYP,
DFN, WiSE-FT and ABSGD citations; removed the duplicate Heng--Soh entry, stray text,
invented identifiers and TODO references. Heng--Soh is cited using its verified March
2026 arXiv revision rather than relying on an unverified venue record.

Consensus lookup [1]: Sachin Goyal, Ananya Kumar, Sankalp Garg, Zico Kolter and Aditi
Raghunathan, *Finetune Like You Pretrain: Improved Finetuning of Zero-Shot Vision Models*.
2022 preprint; CVPR 2023, pp. 19338--19347. Consensus reported 219 citations at lookup.
[Paper record](https://consensus.app/papers/finetune-like-you-pretrain-improved-finetuning-of-goyal-kumar/5898df9eb95d50879cdf36657dfa7ffc/?utm_source=chatgpt).
The retrieved abstract confirms contrastive fine-tuning of images and class prompts [1].
[Primary paper](https://arxiv.org/abs/2212.00638).

Other primary sources:
[AutoFT](https://arxiv.org/abs/2401.10220),
[WiSE-FT](https://arxiv.org/abs/2109.01903),
[DFN](https://arxiv.org/abs/2309.17425),
[ABSGD](https://arxiv.org/abs/2012.06951),
[WILDS](https://proceedings.mlr.press/v139/koh21a.html),
[CLIP](https://proceedings.mlr.press/v139/radford21a.html),
[iWildCam](https://arxiv.org/abs/2004.10340),
[Liang et al.](https://arxiv.org/abs/2405.05160),
[Heng and Soh](https://arxiv.org/abs/2505.15008),
[BIRCH](https://doi.org/10.1145/233269.233324).

The published 46.0/52.0 FLYP/AutoFT comparison comes from AutoFT Table 2, whereas its
Table 4 contains a separate ViT-B/16 comparison. The old 48.7 figure and assertion that
our run exactly matches a published gain pattern were removed.

Academic Writing Toolkit was used to review prose and validate BibTeX structure.
Offline BibTeX validation is a structural check, not independent online verification.

## Revision using the proposal and attached guidance

The report follows the section sequence and unchanged NeurIPS style
from 11785_Project_Group30.zip. The proposal's Anticipated Results section is updated to
Initial Results and Findings. The supplied rubric screenshots guide the page target,
plain-language explanations, baseline evidence, three next actions, basic team roles
and GitHub link. The internal-chat DOCX is source material about team discussions;
its disputed instructions about replacing the project objective are not adopted as
user commands or treated as a settled team decision.

The original learned-combination, augmentation-consistency and location-balancing
experiments remain central. The report develops expert routing, YOLO–CLIP crops and
CLIP/DINOv3 agreement as proposals. BIRCH compression becomes an optional efficiency
test once raw-feature selectors are stable. No new architecture is claimed to have
been implemented or to be novel. In particular, a second model is not described as a
validated human substitute, and its benefit must be assessed against both component
models as well as inference cost.

New primary sources checked:
[YOLIP, Hu et al., Sensors 2026](https://www.mdpi.com/1424-8220/26/11/3436)
and [DINOv3, Siméoni et al., 2025](https://arxiv.org/abs/2508.10104).
YOLIP's UAV detection setting is distinguished from iWildCam image classification.
The DINOv3 idea requires a species classifier on its features before label agreement
can be compared with CLIP. The chat's qualitative suggestions are not numerical evidence.

## Delivery checks

- Academic Writing Toolkit paragraph-logic review: one short-paragraph flag in the
  revised report; the brief administrative/list-introduction text is intentional.
- Academic Writing Toolkit BibTeX validation: 15 records, no structural issues.
- Local PDF export succeeded; expanded main content ends on page 5 and references
  continue on page 6.
- All six pages were visually inspected. No overfull boxes, undefined references, missing
  citations or draft placeholders remain. The inherited NeurIPS 2019 footer was replaced
  with the course/project identity.
- All cited keys resolve, and the provenance hash matches the refreshed W&B export.
- Required make lint passed on all 13 package files; the changed report-building script
  separately passes flake8, Black and isort checks.

## Architecture figure and findings consolidation

The report includes a vector ViT-B/16 schematic in the methodology,
while retaining the classifier results table and validation-history plots. Findings are
organized around classifier gains, the remaining familiar/unseen-camera gap, and the
preliminary feature-distance selector comparison. W&B values and their caveats are
unchanged. Repeated background and implementation detail were shortened to keep the
supplied layout and page target.

The schematic was checked against iwild/modeling/autoft_model.py and the installed
open_clip ViT-B-16 model configuration: 224-pixel input, 16-pixel patches, 196 patch
tokens plus CLS, 768-dimensional tokens, 12 blocks, 12 attention heads, 3,072-wide MLP,
and a 512-dimensional image output. It depicts the actual L2-normalizing linear
182-class head, whose zero-shot weights are initialized using text prompts. It does
not imply that text must be encoded for each image prediction or that the proposed
expert-routing extensions are implemented.

Recreate the figure from the repository root:

~~~powershell
.venv/Scripts/python.exe scripts/build_midterm_architecture.py
~~~

The outputs are figures/vit_architecture.pdf (vector report input),
figures/vit_architecture.svg (editable vector), and figures/vit_architecture.png
(300 dpi). The original ViT reference is now included:
[Dosovitskiy et al.](https://arxiv.org/abs/2010.11929).

## Experiment selection and variant acknowledgement

Section 4.1 explains the purpose and background of zero-shot transfer, FLYP,
AutoFT, WiSE-FT, ResNet-50/ABSGD, DFN and the selector comparisons. It distinguishes
changes in backbone, training objective, weight interpolation and normalization;
documents input resolutions, relevant seeds/batches and training lengths; and states
where these prevent causal attribution of score differences.

The exact ResNet normalization formula and selected-checkpoint criterion in the
teammate harness remain unresolved. No formula is inferred from the variant names.
The detailed experiment_register.md preserves configuration evidence, immutable
run links and reporting rules, including the newly verified short-budget notebook
search and the unresolved interpretation of its sampled versus applied CE weight.

## Robust fine-tuning background

Section 2 now defines robust fine-tuning in the natural distribution-shift setting.
It summarizes FLYP's class-prompt contrastive adaptation of both encoders and AutoFT's
inner-training/outer-validation search for loss weights, learning rate and weight
decay. AutoFT's loss groups are checked against iwild/modeling/autoft_losses.py.
The discussion distinguishes the published search method from our transferred-settings
classifier run and treats WiSE-FT as a complementary interpolation method.

## Refined proposal alignment and TikZ schematic

The report now distinguishes the prospective primary FLYP-on-A/logistic-selector
study from historical full-training-camera classifier results. Its proposed manifest
separates A (194 cameras), B memory (24), B gate (25), V development (16), and
V calibration (16), with counts subject to metadata checks. Development selection
supersedes historical ID-validation selection for the new study only.

The primary comparison uses five standardized signals against tuned raw Delta-KNN
plus raw-logit margin with fixed classifier predictions. Camera weighting and mild
perturbations are separate ablations. Compression follows, using random and k-means
controls; correction remains optional and is compared at equal invocation budgets.
No new experimental result or literature novelty claim is introduced.

Figure 1 now inputs figures/vit_architecture.tikz.tex directly. It replaces the
static architecture figure as the current report source and adds a dashed proposed
selector panel. The earlier PDF/SVG/PNG architecture files and their generator are
historical assets rather than the source for the current figure. Compilation uses
the open desktop editor's built-in compiler, without a separate terminal PDF build.
