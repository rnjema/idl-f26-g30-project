# Project 30: peer review (Piazza follow-ups)

Source: https://piazza.com/class/mo4ko44arnc3sg/post/867 (follow-ups @867_f1 to @867_f17), last read on 7 Dec 2026 at 18:50. Piazza counts 35 follow-up discussions: 17 follow-ups and 18 replies, all below, every follow-up marked Resolved on Piazza. Times are Kigali time (UTC+2), from the page's exact timestamps. Text copied as posted.


## Follow-ups for the final paper

Our own notes, added after the Piazza thread. Each thread below ends with a **For the final paper**
block; this table collects them.

| # | Action | Threads | Cost | Status |
|---|---|---|---|---|
| 1 | Camera-ID probe on crop-model features, vs 95.8% on whole photos | @867_f7, f10, f12 | Features + linear probe; no retraining | To do (promised) |
| 2 | Per-species detector recall, split day/IR; vs per-species F1 change | @867_f1, f2 | Crop index + labels only | To do (promised) |
| 3 | Background masking at original size vs crop (background vs zoom) | @867_f13, f15, f17 | New training run(s) | To do (promised) or limitation |
| 4 | MegaDetector training locations vs our 48 OOD-test cameras | @867_f16 | Look-up | To do (promised) |
| 5 | Error breakdown by crop quality (Ramsey's numbers) | @867_f5 | Get Ramsey's source | To do (promised) |
| 6 | Related-work section, inline citations, YOLO-CLIP baseline in table | @867_f8 | Writing | To do (promised) |
| 7 | Per-step contribution table (crops, cutoff, blend, LA, bursts) | @867_f6 | Already in 04 rows | Write up |
| 8 | Blanking switch for camera text in large crops | @867_f11 | Training run | Limitation unless time |
| 9 | Explanations to reuse: crop-as-augmentation failure, night gain, no-box → empty, position invariance | @867_f3, f4, f9, f14 | Writing | Write up |

**Fix on Piazza:** Stephen's reply in @867_f7 is a copy of his @867_f6 answer.

## Runyu Liu

**Status:** Resolved · **Posted:** Sat 05 Dec 2026, 06:48 (Kigali, UTC+2) · @867_f1

> You mentioned that MegaDetector misses about 22% of animal images and that the crop pipeline overpredicts the empty class. Did you measure detector recall by species and by day versus infrared night images? I’m curious whether the overall night-time F1 gain hides any species that the detector systematically misses.

### Responses

* John Uzodinma · Sat 05 Dec 2026, 16:55

    > Hi Runyu, thank you for the insightful question.
    >
    > We measured detector recall for day vs infrared, but not by species, so you're right that the overall night-time gain could be hiding species the detector misses.
    >
    > For day vs infrared, the detector misses infrared animal photos 7 to 9 percentage points more often than daytime ones, at every confidence cutoff we tried. Even at a very permissive cutoff (0.005), 8–11% of daytime animal photos still have no box, against about 17% of infrared ones. Despite this, infrared macro F1 still rose by 12.9 points overall (40.5 to 53.4 on OOD test).
    >
    > Note that the 22% of animal images the crop pipeline predicts as empty isn't all detector failure. When we looked at the no-box animal photos, most were burst frames (photos taken in rapid succession) where the animal had already left. They still carry the species label because the whole burst gets one label.
    >
    > We will compute per-species recall, including the day/infrared split for each species, and add it to our final report.
    >
    > Thank you once again.

### For the final paper

- **Promised:** per-species detector recall (share of labelled animal photos with no box ≥ τ_det),
  overall and split day/IR, on OOD val and OOD test (detector output only; no model scoring). Add a
  plot of no-box rate against each species' F1 change (crop − whole), and check whether misses
  cluster by camera rather than species. Needs only the crop index plus labels; no retraining.
- **Evidence we already have:**
  - day vs IR miss rates: `crop-clip/01_boxes-findings.md` section 5
    (`outputs/01_c11_tau_tradeoff_day_vs_ir.png`, `outputs/01_c12_tau_tradeoff_table.csv`);
  - why no-box photos happen (burst frames where the animal left): `01_boxes-findings.md` section 3,
    `outputs/01_c16_grid_misses.png`;
  - 21–22% of OOD-val animal photos predicted empty by crop rows: `04_eval-findings.md` section 6;
  - day/IR OOD test, ViT-H: whole 54.13 / 40.51, crop 64.77 / 53.44 (`04_eval-findings.md` section 8);
  - likely species-level victim: *Genetta tigrina* (nocturnal genet, 42 OOD-val photos) F1
    57.1 → 8.9 (`outputs/04_c10_empty_camera_class.txt`), probably detector misses at one camera,
    not yet confirmed. *Motorcycle* 14.1 → 0 is a design gap (animal boxes only), not recall.

## Runyu Liu

**Status:** Resolved · **Posted:** Sat 05 Dec 2026, 21:21 (Kigali, UTC+2) · @867_f2

> Thanks, John! The burst-label explanation clears up the 22% figure for me. If some frames are empty even though the burst has a species label, a missing box can be the right outcome for those frames. I’m looking forward to seeing the per-species day versus infrared breakdown in your final report.

### Responses

None.

### For the final paper

- Runyu accepted the burst-label explanation; the per-species day/IR breakdown (@867_f1) is still
  expected in the final report.

## Harry Chen

**Status:** Resolved · **Posted:** Sat 05 Dec 2026, 22:45 (Kigali, UTC+2) · @867_f3

> Training on crops helps to improve the performance, but adding crops as augmentation to the whole-photo model make it worse. Why do you think that happens?

### Responses

* Emmilly Immacul Namuganga · Sun 06 Dec 2026, 04:27

    > Hi, Harry, thank you for the insightful question.
    >
    > The model learns whatever the picture looks like during training, and it only works if the test pictures look the same.
    >
    > When we train and test on crops, both are a close-up of the animal, so it learns the animal and is tested on the animal. When we add crops only as extra training photos, the animal examples become close-ups, but the empty examples stay wide shots of the clearing. At test time every photo is that wide shot again, animal included. Those look like the empty examples it trained on, so it says "empty" and misses the species. Macro F1 fell by 9.0 points (3 seeds, all worse).
    >
    > Thanks once again!

### For the final paper

- No promise. The paper should give this explanation where the crop-as-augmentation result is
  reported (−9.0 macro F1, 3 seeds; the figure shows −8.8: settle on one number).

## Hyunbeen Kim

**Status:** Resolved · **Posted:** Sat 05 Dec 2026, 22:46 (Kigali, UTC+2) · @867_f4

> Why does cropping benefit nighttime images more than daytime images?

### Responses

* Emmilly Immacul Namuganga · Sun 06 Dec 2026, 04:32

    > Hi Kim, thank you for you question!
    >
    > At night the animal is small and dark. In the full photo it is only a small spot, so most of what the model sees is the background like the ground, the trees, and the infrared glow of that site. A crop zooms the animal in so it fills the frame. In the daytime the animal is already easier to see, so the crop adds less.
    >
    > On the OOD test, infrared macro F1 rose by 11 to 18 points, more than daytime on every model. For our best model it went from 40.5 to 53.4 at night (+12.9), against +10.6 in the day.
    >
    > thank you!

### For the final paper

- No promise. Numbers check out against `04_eval-findings.md`: IR gains +11.4 to +18.1 across the
  three backbones, larger than the day gain on every one. Use the same explanation in the analysis
  section.

## Yitian Pan

**Status:** Resolved · **Posted:** Sun 06 Dec 2026, 06:23 (Kigali, UTC+2) · @867_f5

> Did you analyze how much of the remaining classification error comes from inaccurate crops, e.g. boxes that cut off part of the animal, are misaligned, include too much background, or miss other animals in the same image? Roughly what share of the errors falls into this category?

### Responses

* Ramsey Njema · Sun 06 Dec 2026, 09:17

    > Hi Yitian, thanks for the question so rightly posed given our cascaded pipeline, where exactly this kind of error can hide.
    >
    > We looked at it in two parts: (1) what the boxes look like (geometry), and (2) how much of the remaining error they actually explain.
    >
    > First, on the sealed OOD-test images, most boxed photos get exactly one qualifying box. The two imperfections worth flagging are cut-off and multi-box crowding. 41.6% of boxed images have a box at or near the frame edge (18 points of that strictly clipped), and this is roughly flat across lighting conditions,i.e., day and night manifest the same way. Separately, 37.9% of boxed images have more than one qualifying box, which we combine per photo (most-confident box or an average of the per-box predictions and the choice moves macro F1 by under 0.3 points). Multi-box is day-skewed a we see that 3.8 boxes/image by day vs. 1.4 at night, which could be due to the fact that mostly because daytime scenes are often herds.
    >
    > Second, joining that geometry to the sealed test predictions, inaccurate crops turn out not to be the main problem. About two-thirds of remaining errors (67%) are photos where the detector found no qualifying box at all, that is, no crop ever existed. As highlighted in @867_f2, most of those frames simply do not show the animal (iWildCam labels per burst), and a detector upgrade rescues only +1.2% of these misses, so we read this as a coverage/label-noise issue rather than detector error. On photos that do get a crop, the imperfect ones (cut-off, tiny, weak, or multi-box) account for ~23% of errors, but they fail at 10.4% vs. 6.7% for clean crops, so the share genuinely attributable to crop quality is ~8–12% of remaining errors.
    >
    > Admittedly, cut-off boxes are common but mostly harmless; excess background is a non-issue (~1% of errors); and multi-box photos are the largest single geometry factor (~16–19% of errors), we must mention that multi-animal scenes are intrinsically harder to call regardless of crop quality, and with 94% of bursts single-label a second species in the frame is rare, so only part of that is really the crop’s fault. False “animal” predictions on truly empty photos are 0.8% of errors.
    >
    > In a nutsheell, the crops themselves are admissibly good. What’s left is mostly photos with no detected animal at all, and genuinely hard night images (27.6% IR error rate vs. 9.3% day) which is essentially the same gap we flag elsewhere in the cascade.
    >
    > Happy to include the full error breakdown in the analysis section of final report.
    >
    > Once again, thank you for the thoughtful contribution, hope this addresses your concern

### For the final paper

- **Promised (Ramsey):** the full error breakdown in the analysis section.
- The numbers in this reply (41.6% edge boxes, 37.9% multi-box, 67% of errors with no box, ~8–12%
  attributable to crop quality, 27.6% vs 9.3% IR/day error rate, detector upgrade +1.2%) are **not
  in our notebooks or findings files**. Get Ramsey's script/notebook and outputs before using them.
- The reply says "3.8 boxes/image by day vs 1.4 at night"; check, since `04_eval-findings.md` gives
  1.84 boxes per photo overall on OOD test.

## Rhoda Ojetola

**Status:** Resolved · **Posted:** Sun 06 Dec 2026, 13:17 (Kigali, UTC+2) · @867_f6

> Hi Team, good work
>
> most of the improvement were attributed to cropping, but the crop pipeline also uses detector thresholds, multi-box handling, and blending. How much does each of these steps contribute compared with cropping alone?

### Responses

* N'nouka A Issah Stephen · Sun 06 Dec 2026, 18:22

    > Thanks for pointing this out Rhoda.
    >
    > Our controlled comparison shows that cropping is the main source of improvement.
    > The detector threshold, multi-box handling, blending, and logit adjustment together add only about 1 to 2 more macro F1 points.
    >
    > We haven’t tested each of those steps separately, so we can’t yet say how much each one contributes on its own.

### For the final paper

- No promise, but we **can answer this better than the posted reply**: the 04 ablation rows are
  cumulative, so each step's contribution is measured. ViT-H, OOD test (`04_eval-findings.md`
  section 3): whole A + LA 46.62 → crops alone (B) 57.01 (+10.4) → detector cutoff + multi-box
  rule (C) +0.35 → whole-photo blend (D) +0.49 → logit adjustment (E) +1.42 = 59.27 → bursts (F)
  +2.27 = 61.54. Crops alone carry most of the gain on every backbone. Present it as a table in the
  paper; the steps are single-seed and within noise except crops (and bursts).

## Odunayo Akinlade

**Status:** Resolved · **Posted:** Sun 06 Dec 2026, 14:52 (Kigali, UTC+2) · @867_f7

> Interesting project!
>
> Your linear probe recovers camera identity at about 95% from whole-photo features. Did you run the same probe on features from the crop-trained model? If camera ID accuracy drops sharply, that would directly show the model has stopped relying on the background, instead of inferring it from the F1 gains.

### Responses

* N'nouka A Issah Stephen · Sun 06 Dec 2026, 18:17

    > Thanks for pointing this out Akinlade.
    >
    > Our controlled comparison shows that cropping is the main source of improvement.
    > The detector threshold, multi-box handling, blending, and logit adjustment together add only about 1 to 2 more macro F1 points.
    >
    > We haven’t tested each of those steps separately, so we can’t yet say how much each one contributes on its own.

* John Uzodinma · Sun 06 Dec 2026, 18:32

    > Hi Odunayo, thank you for pointing this out,
    >
    > No, we did not run the probe on the crop-trained model, we believe that the increase in F1 score justified the claim but we will do that and add the result to our final report (at least for a direct comparison)
    >
    > Thanks again!

### For the final paper

- **Promised (John):** run the camera-ID probe on crop-model features and compare with 95.8%.
  Same request as @867_f10 and @867_f12.
- Stephen's reply here is a copy of his @867_f6 answer (thresholds/blending), posted to the wrong
  thread. Consider editing or deleting it on Piazza.
- Open item: we still don't know which model and split the 95.8% probe used (asked the colleague).
  The crop-feature probe must use the same setup to be comparable.

## Uwimana Lowami

**Status:** Resolved · **Posted:** Sun 06 Dec 2026, 16:26 (Kigali, UTC+2) · @867_f8

> Hi guys, I have two questions:
>
> 1. What were your baselines?
> 2. Why is there no literature review in your report? There is a long list of references in the report that are not cited anywhere above. Why is that so?

### Responses

* Ramsey Njema · Sun 06 Dec 2026, 17:05

    > Hi Uwimana, thanks for these questions which we feel are worth addressing honestly.
    >
    > First of all, on the case of baselines, given that our work was motivated by the iWilds WildCam benchmark, we did not invent a baseline matrix from scratch. Instead we deliberately anchored on the methods that actually sit near the top of the WILDS iWildCam leaderboard, and reproduced them ourselves rather than just citing published numbers, so the comparison to our own results is apples-to-apples. On CLIP ViT-B/16 we reproduce FLYP at 30.8, AutoFT at 34.8, and AutoFT + WiSE-FT at 37.1 (all OOD-test macro-F1). In addition, we have a whole-image DFN ViT-H/14 baseline at 45.75 (49.21 with logit adjustment + burst averaging), and our own earlier YOLO-CLIP midterm attempt at 10.7. The external anchor throughout is the leaderboard’s own #1 entry, AutoFT on ViT-L/14@336 at 52.0. The baselines are all essentially whole image regimes which we also highlight in the video presentation.
    >
    > Secondly, on the issue of literature review and references , we must admit that this is quite a catch and we will not dress it up. The reference list though not hyperlinked in the initial report is real and alludes to MegaDetector, CLIP, DFN, FLYP, AutoFT, WiSE-FT, Gao et al., and the WILDS paper itself, all of which are discussed in the body text by name. However as you may observe only one of the nine (Gao et al., on augmentation) actually has a formal inline citation marker tying it to the list. As you have rightly pointed out there’s no dedicated related-work section either.
    >
    > The honest reason is that the initial report was assembled quickly to hit the review checkpoint, in the middle of a real pivot in the project’s direction, and related-work framing got deprioritized in favor of just getting the current method and numbers down. We must mention that the material itself is not missing , it just did not make the cut into this draft which we prepared for the reviewers’ immediate purview.
    >
    > For the final report which we are working on will surely include inline citations at first mention for every reference, in addition to a well thought related-work section that groups prior work by theme (OOD benchmarks, camera-trap detection pipelines, CLIP-based robust fine-tuning, augmentation-based robustness), and we also fold in the YOLO-CLIP baseline number that is currently missing from the results table too.
    >
    > Once again, thanks for the kind check, our final report will certainly be well advised.

### For the final paper

- **Promised (Ramsey):**
  - a related-work section grouped by theme (OOD benchmarks, camera-trap detection pipelines,
    CLIP robust fine-tuning, augmentation-based robustness);
  - inline citations at first mention for every reference;
  - the YOLO-CLIP midterm baseline (10.7) in the results table.
- Baselines as stated: FLYP 30.8, AutoFT 34.8, AutoFT + WiSE-FT 37.1 (ViT-B/16), DFN ViT-H whole
  45.75 / 49.21, YOLO-CLIP 10.7, leaderboard #1 52.0. Our own 04 whole-photo rows (A: H 46.62,
  L 48.68, B 35.72) are the controlled baselines; make the distinction clear in the paper.

## Bradley Warren

**Status:** Resolved · **Posted:** Sun 06 Dec 2026, 17:30 (Kigali, UTC+2) · @867_f9

> This is very interesting work. With what we learned in class about position invariant models what do you think would explain the improvement when in essence you are taking the same image you would want to find in the convolution, and removing the data that you don't want to learn on?

### Responses

* N'nouka A Issah Stephen · Mon 07 Dec 2026, 10:07

    > Thanks a lot Bradley!
    >
    > Position invariance helps a model recognize an object in different places, but it doesn’t make the model immune to background cues or small objects.
    >
    > When the full image is resized, an animal may occupy only a few pixels, while the camera background still takes up most of the image.
    >
    > Cropping both reduces those distracting cues and gives the animal more pixels, which likely explains the improvement.

### For the final paper

- No promise. Worth one sentence in the discussion: our backbones are ViTs, not CNNs, and
  translation invariance does not remove background shortcuts or give a small animal more pixels;
  cropping does both.

## Jerry Li

**Status:** Resolved · **Posted:** Sun 06 Dec 2026, 18:19 (Kigali, UTC+2) · @867_f10

> Hi team!
>
> Your linear probe recovers camera ID from whole-photo features with about 95.8% accuracy. Did you run the same probe on the crop-trained model's features? If camera ID accuracy drops sharply, that would directly confirm cropping removes the background shortcut, not just that it improves F1.

### Responses

* John Uzodinma · Sun 06 Dec 2026, 18:37

    > Hi Jerry, you are right and like I mentioned to Odunayo here we did not do that but will definitely do and add the results to our final report.
    >
    > Thank you

### For the final paper

- Same as @867_f7 (camera-ID probe on crop features); John promised it in both threads.

## kanghyun lee

**Status:** Resolved · **Posted:** Sun 06 Dec 2026, 20:34 (Kigali, UTC+2) · @867_f11

> Hi Team 30! You mention that timestamp and logo text can still leak into crops of large boxes. Did you try the blanking switch, and did it change the score for big animals?

### Responses

* N'nouka A Issah Stephen · Sun 06 Dec 2026, 21:16

    > Thanks for raising this Lee.
    >
    > The blanking option was available, but we left it off in our final runs. The tradeoff is that some camera text remains in large-box crops.
    >
    > So we did not measure whether it changes scores for large-animal crops; we can’t claim it helps or hurts. We will need to run tests against the unblanked version before making any claims.

### For the final paper

- Not tested. Either run crops with the blanking switch on (a retraining run) or state it as a
  limitation: camera text can leak into large-box crops.

## Sihui Lin

**Status:** Resolved · **Posted:** Sun 06 Dec 2026, 22:36 (Kigali, UTC+2) · @867_f12

> Hi, I really enjoyed your presentation and learning about how image classification is used in wildlife conservation! Did you repeat the camera-ID prediction experiment using the crop-based model’s features? It'll be helpful to measure the reduction in retained camera information by seeing how much the prediction accuracy dropped compared with the whole-image result (95.8%).

### Responses

* N'nouka A Issah Stephen · Mon 07 Dec 2026, 10:00

    > Thanks for the suggestion Sihui.
    >
    > We did not repeat the camera-ID probe on the crop model’s features, so we can’t say how much camera information was reduced.
    >
    > It would be a useful follow-up. We could run the same probe on crop features and compare its accuracy with 95.8%.
    >
    > We’d also want to check whether camera cues remain in crops that include timestamps or logos.

### For the final paper

- Same as @867_f7 / @867_f10 (camera-ID probe on crop features). Stephen also suggests checking
  whether camera cues remain in crops that include timestamps or logos (links to @867_f11).

## Shanmukh Rachakunta

**Status:** Resolved · **Posted:** Mon 07 Dec 2026, 00:39 (Kigali, UTC+2) · @867_f13

> Great results guys, beating the leaderboard by 7 points is really impressive. One question, though, cropping removes the background, but it also makes the animal much bigger in the image. Did you try keeping the full photo and just blanking or blurring everything outside the detector box? Curious how much of the gain is the background going away and how much is the animal being zoomed in.

### Responses

* N'nouka A Issah Stephen · Mon 07 Dec 2026, 10:01

    > Great question Rachakunta.
    >
    > We didn’t test blanking or blurring the area outside the detector box.
    >
    > Our comparison changes both the background and the animal’s size, so we can’t tell how much each contributes.
    >
    > Comparing crops with full-size images where the background is masked would help separate those effects. We could test that.

### For the final paper

- Same question as @867_f15 and @867_f17: background removal vs zoom. See @867_f15.

## Yuyang Zhang

**Status:** Resolved · **Posted:** Mon 07 Dec 2026, 01:18 (Kigali, UTC+2) · @867_f14

> Great work on improving model generalization! How does Crop-CLIP handle cases where MegaDetector fails to detect an animal?

### Responses

* Emmilly Immacul Namuganga · Mon 07 Dec 2026, 10:03

    > Hi, thank you for the question.
    >
    > If MegaDetector finds no animal, Crop-CLIP predicts empty. We tried using the whole-photo model on those photos instead, and it did worse by 1.5 to 2.5 points. Those guesses were usually the wrong species, and each wrong species costs as much as a common one under macro F1. Calling the photo empty only costs the empty class.
    >
    > About 22% of animal photos have no box. Most of those are burst frames where the animal has already left, but the whole burst still carries the species label. The rest are animals the detector truly misses, more often at night.
    >
    > Thank you once again.

* N'nouka A Issah Stephen · Mon 07 Dec 2026, 10:03

    > Thanks Zhang!
    >
    > If MegaDetector finds no box above our confidence threshold, Crop-CLIP predicts “empty.”
    > We didn’t use the whole-image model as a fallback because it lowered validation performance.
    >
    > This is a known weakness: about 22% of animal photos had no detected box, contributing to “empty” being over-predicted on the test set.

### For the final paper

- No promise; already covered by the whole-photo fallback result (`04_eval-findings.md`
  section 5). Two team members answered; their answers agree.

## Mengchun Zhang

**Status:** Resolved · **Posted:** Mon 07 Dec 2026, 01:59 (Kigali, UTC+2) · @867_f15

> Hi team, great work! 🌟
>
> I have two questions:
>
> 1. How do you distinguish the improvement from removing background shortcuts from the improvement due to increasing the animal's effective resolution in the cropped image?
>
> 2. Have you compared cropping with background masking while preserving the original animal resolution to isolate the effect of background removal?
>
> Thanks!

### Responses

* Emmilly Immacul Namuganga · Mon 07 Dec 2026, 10:02

    > Hi, Zhang, thank you for the insightful questions.
    >
    > A crop does both things at once: it cuts away the background, and after the image is resized to the model's input, a small animal fills the frame. We have not separated the two. The pattern fits both. The smallest model, which shrinks each photo the most, gains the most (+16.5 macro F1), and night photos, where the animal is smallest, gain the most (11 to 18 points). That points to the extra resolution. Whole-photo models also read the site: a probe recovers the camera from their features 95–96% of the time, so removing that background is the other part.
    >
    > We have not compared cropping with a mask that blacks out the background and leaves the animal at its original size. That comparison would isolate background removal, and we will add it to the final report.
    >
    > Thank you once again.

### For the final paper

- **Promised (Emmilly):** compare crops with a background mask that keeps the animal at its
  original size, to separate background removal from extra resolution. Asked three times
  (@867_f13, @867_f15, @867_f17).
- This needs a new training run (masked whole photos) on at least one backbone: plan compute early
  (ViT-B is cheapest), or state it as a limitation and future work if there is no time.

## Chaewon Moon

**Status:** Resolved · **Posted:** Mon 07 Dec 2026, 05:14 (Kigali, UTC+2) · @867_f16

> Really clean comparison between crops and whole photos! Do you know if MegaDetector's training data included images from the iWildCam OOD-test cameras? If it did, detection at those sites could be easier than at truly new locations.

### Responses

* Emmilly Immacul Namuganga · Mon 07 Dec 2026, 10:05

    > Hi, thank you for the question.
    >
    > We don't know for these specific cameras. MegaDetector's full training list is not public. What is public is that version 5a includes the WCS Camera Traps data that iWildCam comes from, and the authors held some locations out of each region for their own tests. We have not checked whether our 48 OOD-test cameras are among those held-out locations.
    >
    > If those cameras were in the detector's training data, finding the animal there could be easier than at a truly new site. That would not give away the species: MegaDetector only marks animal, person, or vehicle, and our classifier never trained on those cameras. We will check the public WCS split against our OOD-test location IDs and add the result to the final report.
    >
    > Thank you once again.

### For the final paper

- **Promised (Emmilly):** check the public WCS Camera Traps train/test location split used for
  MegaDetector v5a against our 48 OOD-test location IDs, and report the overlap.
- Also add to limitations: the detector may have seen the test cameras; it only marks
  animal/person/vehicle, so it cannot leak species labels.

## Aisha Alansari

**Status:** Resolved · **Posted:** Mon 07 Dec 2026, 18:43 (Kigali, UTC+2) · @867_f17

> Hello! Thats a nice project.
>
> Your results show that cropping improves classification performance, but cropping simultaneously removes background information and increases the effective resolution of the animal. How do you distinguish between these two effects?

### Responses

* N'nouka A Issah Stephen · Mon 07 Dec 2026, 18:47

    > Thanks for the thoughtful question Aisha.
    >
    > We haven’t separated these effects yet.
    > Our crop comparison both removes background and makes the animal larger.
    >
    > To measure them independently, we’d compare crops with full-size images where the background is masked, keeping the animal at the same size.
    >
    > That would help show whether the gain comes mainly from removing background cues, increasing animal detail, or both.

### For the final paper

- Same as @867_f15 (background masking vs zoom).
