# Beyond Confidence Learning to Abstain and Allocate Additional Computation Under Camera Shift

**Team Support Vector | Proposed revision | 22 October 2026**

This proposal retains the project's central question: can a learned combination of
reliability signals recognize wildlife-classification errors at unseen cameras better
than strong individual scores? It adds two controlled investigations: whether compressed
feature evidence preserves that ability, and whether a reliability score is also useful
for deciding which images merit an additional prediction pass. The minimum deliverable
is the selective-classification study. Compression and correction have separate success
criteria and can produce useful negative results.

This is a prospective research design, not a description of an implemented system.
The attached Word document supplies ideas; its implementation requests, rubric claims,
team assignments, and numerical specifications are not treated as verified requirements.
The existing midterm report and historical research plans remain historical records.

## Plain-language explanation

Imagine a wildlife assistant that labels camera-trap photographs. Sometimes it recognizes
an animal; sometimes it recognizes a familiar background and makes a confident mistake.
We give a checker several clues: the assistant's confidence, the gap between its leading
guesses, and whether the photograph resembles past successes or past mistakes. We test
the checker on cameras that neither it nor the classifier used for fitting.

We then ask two further questions. Can a small collection of representative memories
replace the full photo-feature library? And, when a case is difficult, does asking for
a second look actually help? A second look can also spoil a correct answer. We therefore
count both rescued mistakes and newly introduced mistakes, and charge for the extra
computation. An image can still be deferred for review; human correctness is not assumed.

## Research questions and contribution boundaries

**RQ1 — reliability.** Do complementary output and feature-evidence signals improve
the ranking of classifier correctness under camera-location shift?

**RQ2 — efficiency.** How much evidence-store memory can be removed before selective
performance deteriorates, and does BIRCH outperform simpler compression controls?

**RQ3 — intervention.** At a fixed additional-compute budget, does routing by predicted
correction benefit outperform routing by uncertainty alone?

Selective classification under shift, correct/wrong feature evidence, and benefit-aware
deferral already have substantial prior art [1–4]. In particular, Jitkrittum et al.
explicitly analyze limitations of confidence-based cascades, including under shift [3].
Neither a two-stage cascade nor the distinction between uncertainty and expert benefit
is claimed as new. Recent work also considers what advice an expert should receive [5].

The intended contribution is an empirical characterization of these mechanisms on
iWildCam: location-disjoint fitting, controlled signal ablations, a memory–risk frontier,
and an optional error-detection-versus-correction-benefit comparison. Any stronger method
novelty claim requires a further targeted literature audit and supporting results.
The present searches do not establish that BIRCH-based wildlife abstention is novel.

## What is established and what remains proposed

The local evidence audit records completed full-training-location classifier runs and
preliminary DFN selector scores. It also records repeated historical OOD-test evaluation,
unresolved selector fitting/tuning provenance, and no verified split-A classifier or
location-disjoint selector result. These findings are documented in
[evidence_notes.md](midterm/evidence_notes.md),
[experiment_register.md](midterm/experiment_register.md), and
[results_provenance.json](midterm/results_provenance.json).

Consequently, historical scores motivate the study but are not evidence for the
hypotheses below. The official OOD-test set is already exposed; future locked evaluation
cannot restore an untouched holdout or justify calling this a retrospective preregistration.
The proposed experiments below have not yet been run.

## Falsifiable hypotheses

| Hypothesis | Planned comparison | Evidence against the hypothesis |
| --- | --- | --- |
| H1 primary | A regularized logistic selector combining output and raw-feature evidence has lower OOD AURC than tuned raw Δ-KNN plus raw-logit margin, using one fixed classifier. | The paired difference does not favor the learned selector, or its interval includes zero. An inconclusive result is distinguished from evidence of equivalence. |
| H2 secondary | At 90% overall coverage, β=1 versus β=0 reduces equal-camera accepted risk while increasing image-weighted risk by at most 0.005, with the other selector settings fixed. | The camera-risk difference does not favor β=1, or the one-sided upper interval for image-risk degradation exceeds 0.005. β=0.5 is a descriptive sensitivity analysis. |
| H3 secondary | One development-selected BIRCH configuration uses at most one tenth of raw-bank deployment bytes while increasing the complete learned selector's AURC by no more than 0.005. | No development configuration meets the memory condition, or the paired one-sided 95% upper confidence bound on test AURC degradation exceeds 0.005. BIRCH-specific advantage additionally requires outperforming matched-memory random and k-means controls. |
| H4 optional | Predicted-benefit routing improves full-coverage cascade performance over uncertainty routing at equal correction-invocation fraction. | No improvement in accuracy, or macro F1 declines; if the claimed application benefit is macro F1, accuracy-only gains are insufficient. |

The H2 risk margin and H3 AURC margin are proposed practical tolerances on quantities
in [0,1], selected before the new experiment, not literature constants. Their
appropriateness must be stated in the final report. The primary inferential comparison is H1; other comparisons are
secondary or exploratory. Report all planned outcomes, including null findings.

## Data protocol and separation of fitting roles

Use the official iWildCam-WILDS dataset and label mapping, including the empty class [6].
Use actual class IDs from the dataset rather than assuming one-based labels. All
partition sizes below are planned camera counts, to be checked against dataset metadata.

| Slab | Planned cameras | Permitted use |
| --- | ---: | --- |
| A | 194 official training cameras | Classifier fitting; optional DINO species-probe fitting. |
| B memory | 24 remaining training cameras | Correct/wrong raw banks and their compressed versions. |
| B gate | 25 remaining training cameras | Reliability-model fitting and optional correction-outcome supervision. |
| V development | 16 official OOD-validation cameras | Checkpoint and hyperparameter selection. |
| V calibration | 16 other OOD-validation cameras | Final threshold selection and calibration diagnostics after the configuration is fixed. |
| T | 48 official OOD-test cameras | One future locked batch of analyses, with historical exposure disclosed. |

Generate the manifest deterministically with seed 30, sorting camera identifiers before
permutation. Save image IDs, camera IDs, official splits, class support, and a manifest
hash. Check image counts rather than inferring them from camera fractions. Assert
pairwise camera disjointness among these slabs and that no sequence crosses them.
Report absent or rare species and the numbers of correct/wrong bank examples.

This extra division inside B prevents the gate from training on a feature score whose
memory includes its own correctness label. B gate examples never enter a bank. Global
banks are the default; missing per-class evidence is not silently replaced by a test-derived
estimate. Per-class banks are a later ablation with a global-bank fallback recorded explicitly.

The classifier must be trained on A. A model already trained on all 243 training cameras
does not satisfy this protocol. The same restriction applies to the optional second
classifier and DINO probe. ID-validation images from B cameras must not influence
classifier selection; the main protocol selects checkpoints on V development instead.
Any AutoFT search must use V development only. Existing transferred hyperparameters may
be fixed as prior settings and disclosed, without claiming they were learned on A.

The 16/16 OOD-validation division reduces reuse during this experiment; those images may
have influenced historical research decisions, so it provides no fresh finite-sample
guarantee. If validation support is too sparse, report that limitation rather than merge
the slabs after seeing test results. Camera cross-fitting inside B is a possible later
sensitivity analysis, not a hidden change to the primary protocol.

## Fixed classifier and tensor contract

The minimum study uses one newly trained FLYP CLIP ViT-B/16 classifier on A. AutoFT plus
WiSE-FT is a secondary replication once the primary selector comparison is complete.
Classifier training is contextual; H1 is evaluated with identical classifier predictions
for every selector. Changing classifier families is not a selector ablation.

| Component | Input | Output | Fitting rule |
| --- | --- | --- | --- |
| CLIP ViT-B/16 | B×3×224×224 images | B×512 normalized image features and B×182 logits | Fit on A; freeze before selector work. |
| Raw or compressed bank | B×512 features | Distances, a correct/wrong contrast score, and optional cluster statistics | Build on B memory only. |
| Logistic gate | B×D standardized signals | B correctness scores | D+1 parameters; fit on B gate. |
| Optional MLP | B×D signals | B correctness scores | D→32→1 with GELU, totaling 32D+65 parameters; no undocumented residual block. |
| Optional DINOv3 ViT-B/16 probe | B×3×224×224 images | B×768 global features and B×182 probe logits | Frozen backbone; 139,958-parameter linear probe fit on A. |

Measure and report actual total/trainable parameter counts from instantiated checkpoints.
The DINO base model uses patch size 16: at 224 pixels, patch features form a 14×14 grid
with 196 spatial tokens, separately from special tokens [7]. Dense features are not
automatically an animal detector. The primary design uses no undefined saliency map.
Use each backbone's own preprocessing; a stronger DFN model at a different resolution is
a separate, explicitly specified configuration.

## Reliability estimation

Let f₀ be the fixed classifier, a₀(x)=argmax f₀(x), and
e₀(x)=1[a₀(x)=y]. Normalize image features z(x) to unit L2 norm before bank operations.
For unit vectors, squared Euclidean distance equals 2−2 times their inner product;
this pairwise identity does not make all centroid construction rules interchangeable.

The primary feature vector has five entries: maximum softmax probability, raw-logit
margin, the Δ-KNN score, nearest-correct distance, and nearest-wrong distance. The
paper-reproduction Δ-KNN uses the difference of **average log distances**, with the
sign chosen so larger values favor acceptance [2]:

$$
s_\Delta(x)=\frac1k\sum_{j=1}^k\log(\max(v_j(x),\epsilon))
             -\frac1k\sum_{j=1}^k\log(\max(u_j(x),\epsilon)),
$$

where u and v are distances to correct and wrong bank neighbors. Fix ε=10⁻⁶ for
normalized Euclidean distances and report sensitivity if duplicate features activate it.
Audit the upstream implementation and preprocessing before calling a baseline faithful;
record a version or commit. Do not substitute the mean raw-distance difference.

Add two signal families separately, giving D=6 or D=7:

- **Perturbation consistency:** mean KL divergence between the original class distribution
  and predictions under fixed mild transformations. Start with identity versus horizontal
  reflection; add photometric changes only after reviewing a development sample for
  label preservation. Cropping is not assumed label preserving for tiny animals.
- **Cross-backbone disagreement:** Jensen–Shannon divergence between CLIP and the
  A-trained DINO species probe over the identical 182 labels. Temperature choices are
  development hyperparameters. Agreement is a feature, not proof of correctness or
  a direct measurement of epistemic uncertainty.

Fit feature standardization on B gate and reuse it unchanged. Constant columns receive
unit scale. Begin with regularized logistic regression and ordinary binary cross-entropy.
H1 uses the five primary signals and β=0; choose inverse regularization strength from
{0.01,0.1,1,10} by V development AURC. Break ties in favor of stronger regularization.
Tune the Δ-KNN-plus-margin baseline on that same development slab with a recorded grid.
The optional MLP tests nonlinearity only after the logistic baseline. Focal loss is an
optional ranking ablation; sigmoid outputs are called scores unless calibration is
measured for the relevant population.

For location tempering β∈{0,0.5,1}, use the normalized loss

$$
L_\beta=\frac{\sum_c n_c^{-\beta}\sum_{i\in c}
\mathrm{BCE}(g(\phi_i),e_{0i})}{\sum_c n_c^{1-\beta}}
+\lambda\|\theta\|_2^2.
$$

Use either uniform batches with these weights or the equivalent weighted sampler, not
both. β=0 is image weighting; β=1 averages camera-wise losses. A balanced-fit score
targets a reweighted population and is not automatically calibrated for image-weighted
deployment. Report Brier score and reliability diagnostics separately from ranking.

## Compression experiment

Build separate BIRCH trees for correct and wrong B memory features. Retain counts N,
linear sums LS, and the scalar squared-norm sum needed for Euclidean CF radii; per-coordinate
SS is unnecessary unless a variance-based extension is actually evaluated. Construct
statistics in FP32 or higher. Project nonzero LS to unit mean directions for the
directional scoring variant; explicitly handle zero-resultant clusters. Compute
R̄=||LS||/N in [0,1] as a concentration summary, not a calibrated confidence.

Use ordinary Euclidean BIRCH on normalized inputs as the initial implementation. Its
radius threshold controls microcluster creation, while a requested final cluster count
is a separate operation [8]. Report actual leaf counts and tree memory. BIRCH does not
provide a strict hard leaf budget merely by setting a radius. Fix branching factor 50;
screen thresholds {0.05,0.1,0.2,0.4,0.8} on development data. Report failure to attain
a useful memory budget rather than inventing a target K.

Compare raw Δ-KNN with random subsampling, mini-batch k-means, and BIRCH. For a BIRCH
bank with Kc and Kw representatives, give flat controls the same per-group counts;
also show actual deployed byte counts including metadata. Run three insertion orders
or compression seeds. Keep preprocessing, query precision, and search hardware matched.

The initial compressed score applies the average-log-distance contrast to representatives.
It is named **CF contrast**, not a density estimate or a guaranteed approximation to
the likelihood ratio. Test counts and R̄ only as additional features. If BIRCH loses
to flat k-means, retain the compression result but drop the BIRCH-specific claim.
Hierarchy, online adaptation, and variable-concentration density models are outside
the minimum study.

H3 compares the complete five-signal logistic selector with raw versus BIRCH evidence.
For each bank configuration, recompute the contrast and nearest-group distances, refit
standardization and all logistic coefficients on B gate, and select regularization
from the same grid. Keep the classifier, labels, fitting examples, and β=0 fixed.
Choose exactly one BIRCH configuration with at most one tenth of raw-bank deployment
bytes by lowest V development AURC, breaking ties by fewer bytes and then larger radius.
Freeze that choice before T; its seed-averaged paired AURC difference is the sole H3
noninferiority comparison. If no candidate meets the byte constraint, H3 fails without
searching test results. Other bank sizes and standalone score frontiers are descriptive.
Random and k-means controls receive equivalent development selection and gate refitting;
their comparisons are secondary, not additional unadjusted confirmatory discoveries.

Report deployment bytes and peak construction memory separately. Flattened exact queries
cost O(Kd), versus O(Nd) for raw brute-force search; indexed raw search is also a practical
reference. Tree insertion costs depend on branching, depth, and dimension. Do not claim
constant-time insertion, constant memory, or speedup without timing.

```mermaid
flowchart LR
    X[Camera-trap image] --> F[Fixed classifier]
    F --> S[Output scores and feature evidence]
    S --> G[Learned reliability score]
    G --> A[Accept base prediction]
    G --> H[Defer for review]
    G -. Optional budgeted routing .-> C[One fixed correction pass]
    C --> P[Second-pass reliability score]
    P --> A1[Accept corrected prediction]
    P --> H
```

The correction branch is an extension. Its routing policy and acceptance rule are
evaluated separately; a low reliability score does not itself establish correction benefit.

## Bounded correction extension

The default optional corrector is one fixed second classifier or one fixed crop-and-reclassify
operation. Both must be specified before fitting a router. The preferred low-complexity
comparison uses an available second classifier retrained on A; its full-training-location
checkpoint is only an exploratory reference. First measure complementarity on development
data. A stronger aggregate classifier need not fix the base model's particular mistakes.

For fixed actions a₀ and a₁, define losses ℓj(x,y)=1[aj(x)≠y] and observed improvement
t(x,y)=ℓ₀−ℓ₁∈{−1,0,1}. Train a regularized predictor b(φ) of t on B gate, using only
features available **before** invoking action 1. Counterfactual action-1 predictions are
collected for all B gate examples, or for a predeclared camera-balanced random sample
independent of the routing score. Record sampling probabilities and training query cost.
Do not train solely on uncertainty-selected rejects and claim a router valid everywhere.

Under an additive 0–1-loss objective with a cost penalty, the population decision is to
route where

$$
b^*(\phi)=E[\ell_0-\ell_1\mid\phi] > \lambda c(\phi).
$$

This is a decision-theoretic motivation consistent with existing deferral work [3,4],
not a new theorem. For constant correction cost, compare route fractions
q∈{0.05,0.10,0.20}; thresholds are chosen on V calibration. Ranking by benefit is not
in general optimal for macro F1 or variable-cost knapsack constraints. Record actual
cost and macro F1 rather than transferring an accuracy guarantee.

Compare random routing, MSP routing, learned-error routing, and predicted-benefit routing
with the same corrector and invocation fraction. Include base-only, corrector-only, and
a fixed simple ensemble, with their costs. For batch diagnostic frontiers, match actual
route counts using label-free score ranking. For deployment transfer, keep validation
thresholds fixed and report achieved test invocation rates; do not imply both are identical.

The full-coverage diagnostic system outputs a₁ on routed cases and a₀ otherwise. Thus
its accuracy change is (corrected errors−induced errors)/N. This identity does not
establish macro-F1 improvement. Always retain each example's two predictions for analysis.

A selective cascade is a separate experiment. It needs a second gate trained on the
correctness of the actual second-pass prediction. Fit its scoring model on B gate and
select thresholds on V calibration examples under a fixed router. First set the routing
cutoff from the label-free routing-score quantile for the target invocation fraction.
Then set the second gate's cutoff from the label-free score quantile within that routed
subset for a predeclared second-pass acceptance fraction (0.5 in the first pilot).
Set the first gate's cutoff to target 90% acceptance within the unrouted branch.
These nested, score-only quantiles define operational targets, not controlled-risk bounds;
the resulting overall coverage is reported rather than assumed to equal 80% or 90%.
Use V calibration labels only for reporting diagnostics, not for selecting a more favorable
acceptance fraction or an error-minimizing threshold.
Use all training examples rather than only final routed examples where feasible. Report
thin routed calibration support and omit a calibrated-risk claim if support is inadequate.
The original gate cannot certify a changed prediction.

For a combined selective system, let d(x) indicate routing, h₀ indicate initial
acceptance, and h₁ indicate second-pass acceptance. Initial acceptance applies only to
unrouted images. The final acceptance indicator is
A(x)=(1−d(x))h₀(x)+d(x)h₁(x), and the output on accepted images is the corresponding
action's label. Compute coverage E[A] and accepted error E[Aℓ]/E[A] across both branches.
Unaccepted cases are deferred, not silently counted as correct human decisions.

**VLM exploration is last.** Qwen2.5-VL supports visual grounding [9], but that alone
does not validate wildlife correction. If resources permit, freeze one checkpoint,
quantization, prompt, decoding configuration, coordinate convention, and one-call limit.
Compare direct VLM classification, VLM crop plus the original classifier, and crop plus
text steering. Validate JSON and coordinates; invalid outputs or missing animals fall
back to the original action, with failures counted and timed. Keep all 182 classes
eligible in the main reclassification. A top-K-only ablation must report true-label
recall of the candidate set and its resulting ceiling. Dynamic prototypes and crops
require their own second-pass gate supervision. No recursive retries or self-agreement
certificate is part of the primary claim.

## Evaluation and statistical reporting

For fixed classifier predictions and acceptance scores s, sort examples by descending
s with deterministic image-ID tie breaking. Let rₘ be the error fraction among the first
m examples. Report unscaled AURC=(1/N)Σₘrₘ, risk at exactly floor(0.8N) and floor(0.9N)
accepted examples, and the full-coverage classifier error. Exact-coverage curves are
ranking diagnostics using no test-label-based threshold fitting. Separately report risk
and achieved coverage under thresholds fixed on V calibration. No arbitrary-shift risk
or coverage guarantee is asserted.

Report official full-coverage macro F1 using the pinned WILDS evaluator, alongside
accuracy. For accepted-set macro F1, keep the full test split's evaluated class set
fixed, give zero contribution to a class with zero true positives and undefined F1,
and report every class's coverage and accepted support. Label this as a selective
diagnostic; it is not the official full-coverage metric. The gate's correctness loss
targets 0–1 error, not macro F1.

Also report equal-camera averages of camera-wise accepted risk, the number of cameras
with no accepted examples, and class-conditional coverage/risk. Empty-versus-animal,
rare-species, and per-camera breakdowns test whether aggregate gains hide rejection
concentration. Cameras with zero acceptance have undefined risk and must not silently
vanish from the coverage report.

Use paired camera-cluster bootstrap intervals with 2,000 resamples, recomputing each
reported statistic and pairing methods within each resample. Keep model/threshold choices
fixed; exact-coverage diagnostics reselect the stated fraction within each resample.
Intervals describe variation across the observed camera sample, not all future ecosystems
or uncertainty from historical test-driven choices. Report results over three gate or
compression seeds; do not treat seeds or correlated frames as independent cameras.
Report the paired mean effect, interval, and all seeds rather than only a p-value.

Measure evidence-store MiB, peak memory, construction time, query time, and end-to-end
latency including feature extraction, augmentations, DINO, routing, and correction.
Show hardware, batch size, warmup, timing synchronization, and median/p95 latency.
Caching features is useful experimentally but does not make their deployment cost zero.

## Experiment order and stopping rules

| Step | Required output | Decision |
| --- | --- | --- |
| 1 Protocol | Frozen manifest, class-support audit, metric audit, A-trained classifier | Do not claim location-disjoint results using historical full-training classifiers. |
| 2 Reproduction | MSP, raw margin, Δ-KNN/Δ-MDS and their prescribed margin combinations | Resolve score signs, feature normalization, covariance regularization and units before learned extensions. |
| 3 Core study | Logistic combination; β ablation; perturbation ablation | Finish H1/H2 even if gains are null. Test DINO and the small MLP only afterward. |
| 4 Compression | Raw/random/k-means/BIRCH memory–AURC frontier | Evaluate H3; drop BIRCH-specific claims if simple controls match or beat it. |
| 5 Optional correction | Complementarity table; equal-budget routing curves | Skip VLM orchestration if the fixed corrector offers no useful development gain. |
| 6 Locked analysis | Configuration hashes, score files and all planned figures | Run one future official-test batch and disclose prior exposure. Changes afterward are explicitly exploratory. |

Minimum deliverables are a complete location-disjoint score comparison, species/camera
coverage analysis, and reproducible fitting/evaluation manifests. Compression is the next
priority; DINO and VLM experiments are resource-dependent. A compute budget must be
estimated from a timed development pilot before launching these optional experiments.
No claim is made that all models fit concurrently on the local 8 GB GPU.

Suggested ownership is by module: classifier/protocol, selector/metrics, compression,
and correction/cost. Team members should choose assignments; no person's participation
or additional GPU allocation is presumed here. A null result remains a valid final
report if the controlled comparison and limitations are complete.

## Literature basis and search record

Consensus and SciSpace were used for discovery on 22 October 2026. Consensus records
were fetched before use. Primary sources were checked for the key claims; source
metadata was corrected against those records, including Jitkrittum et al.'s author list.
Exa's skill was available but its search tools were not exposed, so no Exa search or
source count is claimed. Search coverage was targeted, not a systematic review.

[1] Liang, Peng, and Sun. *Selective Classification Under Distribution Shifts*.
[Primary paper](https://arxiv.org/abs/2405.05160). Motivation for evaluating selection
under shift and including raw-margin baselines.

[2] Heng and Soh. *Know When to Abstain Optimal Selective Classification with Likelihood
Ratios*. March 2026 revision.
[Primary paper](https://arxiv.org/html/2505.15008v3). Correct/wrong feature evidence and
the average-log-distance implementation; not a guarantee for compressed centroids.

[3] Jitkrittum et al. *When Does Confidence-Based Cascade Deferral Suffice?*
NeurIPS 2023.
[Primary proceedings](https://proceedings.neurips.cc/paper_files/paper/2023/hash/1f09e1ee5035a4c3fe38a5681cae5815-Abstract-Conference.html).
[Fetched Consensus record](https://consensus.app/papers/when-does-confidencebased-cascade-deferral-suffice-jitkrittum-gupta/c542266591285f67ad70f450e3b7107f/).
Direct prior art for comparing confidence routing with rules accounting for downstream errors.

[4] Mozannar and Sontag. *Consistent Estimators for Learning to Defer to an Expert*.
ICML 2020.
[Primary proceedings](https://proceedings.mlr.press/v119/mozannar20b.html).
[Fetched Consensus record](https://consensus.app/papers/consistent-estimators-for-learning-to-defer-to-an-expert-mozannar-sontag/e74bbf297fe25ec3a701e6d04d3a64ba/).
Learning deferral from observed expert decisions is established prior art.

[5] Montreuil et al. *Consistent Learning-to-Defer with Expert-Conditional Advice*.
2026 preprint, revision 6.
[Primary record](https://arxiv.org/abs/2603.14324). Relevant to the optional routing-plus-advice
claim; its guarantees are not transferred to this proposal's VLM mechanism.

[6] Koh et al. *WILDS A Benchmark of in-the-Wild Distribution Shifts*. ICML 2021.
[Primary proceedings](https://proceedings.mlr.press/v139/koh21a.html).
[Dataset implementation](https://github.com/p-lambda/wilds/blob/main/wilds/datasets/iwildcam_dataset.py).

[7] Siméoni et al. *DINOv3*. 2025.
[Primary paper](https://arxiv.org/abs/2508.10104).
[Official backbone implementation](https://github.com/facebookresearch/dinov3/blob/main/dinov3/hub/backbones.py).

[8] Zhang, Ramakrishnan, and Livny. *BIRCH An Efficient Data Clustering Method for Very
Large Databases*. SIGMOD 1996.
[Primary record](https://doi.org/10.1145/233269.233324).
[Implementation documentation](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.Birch.html).

[9] Bai et al. *Qwen2.5-VL Technical Report*. 2025.
[Primary report](https://arxiv.org/abs/2502.13923). Grounding capability motivates an
experiment; it supplies no iWildCam-specific correctness assurance.
