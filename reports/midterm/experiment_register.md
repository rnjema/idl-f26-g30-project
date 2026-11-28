# Experiment rationale and variant register

This companion records the basis for the report's comparisons. Run configuration is
evidence of settings, not proof that an intended protocol was followed. Roles below
explain what the available experiments can establish; they do not imply a preregistered
study or a factorial design that isolates each change.

## Classifier experiments

Robust fine-tuning aims to adapt pretrained features to the task while retaining
performance when the input distribution shifts. FLYP keeps CLIP's contrastive
image--text objective, using class-name prompts and updating both encoders. AutoFT
instead uses short inner-loop fine-tunes and outer-loop OOD-validation feedback to
select loss weights and optimization settings. Its objective balances predictive,
contrastive, confidence-related and parameter-regularization terms. Our completed
AutoFT classifier transfers published settings; it does not establish that the
full objective was relearned for ViT-B/16. WiSE-FT complements these training choices
through interpolation with pretrained weights.

| Experiment and purpose | Architecture and pretraining | Logged training setup |
|---|---|---|
| Zero-shot CLIP: measure transfer before wildlife adaptation | CLIP ViT-B/16, 224-pixel image input; two class prompts initialize the linear head | No wildlife fine-tuning; latest completed zero-shot sanity evaluation |
| FLYP: preserve the proposal's contrastive fine-tuning reference | CLIP ViT-B/16 at 224 pixels, independently implemented by the teammate | 20 epochs; batch 64; seed 0; learning rate 1e-5; weight decay 0.2; mixed precision |
| AutoFT with published settings: test a feasible transferred objective | CLIP ViT-B/16 at 224 pixels; same backbone family, nine-term weighted loss | 20 epochs; batch 128; final seed 34; final learning rate 0.0001362453; final weight decay 0.6042138 |
| AutoFT + WiSE-FT: assess retention of pretrained weights | Same ViT-B/16 architecture; interpolated parameters, not two-model inference | Alpha 0.8, selected by ID-validation macro F1; derived from the completed AutoFT model |
| ResNet-50 + ABSGD: compare with a convolutional, robust-training reference | Residual CNN; pretrained checkpoint resnet50_a1_0-14fe96d1.pth; 448-pixel crop | 36 epochs; batch 16; seeds 0, 1, 2; learning rate 4e-5; weight decay 0; lambda 1.1 |
| ResNet faithful/fixed-norm: inspect normalization sensitivity | Logged evaluation variants of the same backbone family | Three-seed selected/official aggregate for each; exact normalization operations remain to be confirmed from the teammate's evaluator |
| DFN CLIP ViT-H/14: explore stronger features and a possible second-stage model | ViT-H-14-378-quickgelu; DFN-5B pretraining; 378-pixel input | 10 epochs; batch 64; seed 0; learning rate 1e-5; weight decay 0.1; bf16; accumulation 1 |

ViT-B/16 has 12 visual transformer blocks, width 768, patch size 16 and a 512-feature
output. The installed DFN ViT-H/14 configuration has 32 visual blocks, width 1280,
patch size 14 and a 1024-feature output. The architecture schematic in the report
depicts the ViT-B/16 lane and a separately labelled proposed reliability pipeline.
DFN describes how pretraining data were filtered; it
does not denote a new selector or an attention-block design.

FLYP and AutoFT therefore share a backbone family but are not a fully matched loss
ablation. Their seeds, batches, settings and implementations differ. ResNet versus
CLIP changes architecture and training. DFN changes architecture scale, patch size,
input resolution, pretraining corpus and recipe at once. Its higher score cannot be
attributed solely to capacity or data filtering.

The published AutoFT leaderboard reference uses ViT-L/14 at 336 pixels. The
ViT-B/16 runs are a compute-feasible adaptation, not an exact reproduction of that
large-backbone result.

## Runs and checkpoint interpretation

| Report entry | Immutable W&B source | Reporting rule and limitation |
|---|---|---|
| Zero-shot | [4307bppw](https://forge.coreweave.com/wandb/team-support-vectors-idlf26/iwilds/runs/4307bppw) | Latest completed sanity run; earlier zero-shot evaluations differ slightly |
| FLYP | [r1pvlmht](https://forge.coreweave.com/wandb/team-support-vectors-idlf26/iwilds/runs/r1pvlmht) | final/* summary keys; the checkpoint selection procedure is not established by those fields alone |
| AutoFT training | [cf575o90](https://forge.coreweave.com/wandb/team-support-vectors-idlf26/iwilds/runs/cf575o90) | Completed continuation of pua9h1pu; stage=ft, published hyperparameters |
| AutoFT evaluation | [kxv2f6tm](https://forge.coreweave.com/wandb/team-support-vectors-idlf26/iwilds/runs/kxv2f6tm) | final_model.pt contains the best ID-validation checkpoint, not necessarily the final epoch |
| WiSE-FT evaluation | [79y316jo](https://forge.coreweave.com/wandb/team-support-vectors-idlf26/iwilds/runs/79y316jo) | Alpha 0.8 checkpoint; repository sweep uses ID validation |
| ResNet variants | [resnet50-results-E5](https://forge.coreweave.com/wandb/team-support-vectors-idlf26/iwilds/runs/resnet50-results-E5) | official aggregates over three seeds; no test-oracle aggregate used; corresponding selected-checkpoint validation values are not established |
| DFN | [dfn-vith14-ft-lr1e-05-s0](https://forge.coreweave.com/wandb/team-support-vectors-idlf26/iwilds/runs/dfn-vith14-ft-lr1e-05-s0) | selected_epoch=7, zero-based; selected OOD-test F1=45.7459%, versus last-epoch 46.1109%; validation selection criterion still needs confirmation |

AutoFT config fields such as base seed/lr/wd and hopt_evals do not supersede final/*
hyperparameters or establish a completed search. The logged accumulation setting is
2, but the preserved fine-tuning loop steps each batch while scaling loss. It should
not be interpreted as ordinary two-batch gradient accumulation.

## Exploratory objective search

The local, git-ignored executed notebook rnjema_g30_autoft_colab.ipynb, code cell 14
(zero-based), records trials 0 through 99 and the final best-hyperparameter message.
Its command uses hopt-evals=100 and inner-steps=10. Trial 94 is the logged best, with
outer objective 0.1845704113. This is an inner-loop validation objective, not a
full-training or OOD-test classifier result.

The returned best-parameter dictionary includes lossw_ce=0.0002302271, seed=1,
lr=0.0000125463 and wd=0.3886339. These differ from the published configuration.
However, logged trial parameters do not by themselves establish the CE weight applied
inside training: the current search code samples a CE value before overwriting the
inner-loop value with 1.0, while Optuna retains the sampled parameter. The historical
source version and final handling of the returned dictionary require reconciliation.
We therefore make no claim that the earlier inner loop used a different CE
parameterization. The short-budget search is distinct from the completed
paper-configuration classifier run and a full-budget search. No completed classifier
evaluation for trial 94 is established. The notebook supplements, but does not change,
the 35-run W&B snapshot or classifier table.

## Selector experiments

- MSP and logit margin are inexpensive prediction-score references.
- KNN/MDS use feature proximity. The delta variants compare evidence from correctly
  and incorrectly classified examples, following Heng and Soh.
- Tuned/untuned delta-plus-margin combinations examine sensitivity to score weighting.
- All preliminary numerical comparisons in the report come from the DFN run's
  sc/finetuned/mixed/* fields. Their fitting locations, mixed-set composition,
  tuning split, checkpoint and AURC scale remain unverified.
- Proposed learned combinations, augmentation consistency, location balancing,
  expert routing, crop-based classification, inter-model agreement and BIRCH
  compression have no completed result in this snapshot. They are not additional
  successful runs.

## Source basis

Training settings and run links come from reports/wandb_dump.json; exact result keys
and unit conversions are preserved in results_provenance.json. Backbone dimensions
are checked against installed open_clip model configs. The architecture schematic is
also checked against iwild/modeling/autoft_model.py.

Background:
[CLIP](https://proceedings.mlr.press/v139/radford21a.html),
[FLYP](https://arxiv.org/abs/2212.00638),
[AutoFT](https://arxiv.org/abs/2401.10220),
[WiSE-FT](https://arxiv.org/abs/2109.01903),
[ResNet](https://arxiv.org/abs/1512.03385),
[ABSGD](https://arxiv.org/abs/2012.06951),
[DFN](https://arxiv.org/abs/2309.17425),
[Heng--Soh selectors](https://arxiv.org/abs/2505.15008).
