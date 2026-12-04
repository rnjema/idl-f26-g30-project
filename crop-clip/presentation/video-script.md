# Crop-CLIP: video script (5-minute limit)

For `main_new.tex`. About **660 spoken words**. That is ≈ 4:25 at a steady pace (150 words per
minute), plus slide changes. **Target: 4:40–4:50.** Reviewers ignore anything after 5:00, and a
video over 5:10 is rejected.

Times are a budget per slide. *Italics* in brackets are stage directions, not spoken.

---

## 1. Title (0:05)

Hi, we're Team Support Vector: John, Ramsey, Emmilly and Stephen. Our project is Crop-CLIP.

## 2. Camera traps monitor wildlife, but models fail at new sites (0:35)

Camera traps take millions of photos to monitor biodiversity, and the machine-learning task is to
identify the species in each one. The hard part is that every new trap is a new location. The
iWildCam benchmark from WILDS tests exactly this: it scores models on cameras never seen in
training.

Robust fine-tuning methods such as FLYP and AutoFT improve slowly, and leaderboard number one is
AutoFT at 52 macro F1. Kaggle competition winners classified detector crops, but no WILDS entry
does. So we re-implemented the baselines and brought detect-then-classify to the WILDS protocol.

## 3. Whole-photo models read the camera, not the animal (0:25)

Why do whole-photo models fail at new sites? Because they learn the camera. A linear probe
recovers the camera ID from the model's features 96% of the time, against 3% chance.

It shows in the errors. At one camera, up to 68% of a species is labelled as that site's dominant
species. And night infrared images are 37% of test photos but 62% of the errors.

## 4. Task and data (0:30)

The dataset has 203,000 photos, 182 classes and 323 camera traps. The splits are camera-disjoint,
so validation and test cameras never appear in training.

The metric is macro F1, which means a rare species counts as much as a common one. We tune only
on the out-of-distribution validation split and score the test split once. Validation is a poor
proxy for test: it has far more infrared images and half the empty rate.

## 5. Approach: crop first, then classify (0:45)

Our approach is to crop first, then classify. *[point along the diagram]* A frozen MegaDetector,
a detector trained on camera-trap images, finds animal boxes. Every box above a confidence cutoff
becomes a square crop with 20% padding. A fully fine-tuned CLIP classifies each crop, and the
boxes are combined into one label per photo. If no box passes the cutoff, we predict "empty".

The classifier's head starts from CLIP's own zero-shot classifier. Our baseline is the identical
fine-tune on whole photos, so the only thing that changes is the input. We repeat this on three
backbones: ViT-B/16, ViT-L/14 (AutoFT's backbone), and DFN ViT-H/14.

## 6. Results: cropping wins on every backbone (0:40)

These are test-set results, scored once. Cropping wins on every backbone, by 9 to 17 points of
macro F1.

*[point to the right-hand bars]* Our best system, DFN ViT-H with crops, reaches 59.3, against
52.0 for leaderboard number one. On AutoFT's own backbone, cropping takes us from 48.7 to 57.9.
Even the smallest model, ViT-B/16 with crops, passes the leaderboard. For reference, our
re-implemented FLYP and AutoFT baselines on ViT-B reach 31 to 37.

## 7. Analysis: what worked, and why (0:30)

What worked, and why. *[point to the dark bars]* Night images gain the most, up to 18 points,
because small, dark animals get lost in a full frame. The smallest model also gains the most,
because a photo squeezed to 224 pixels leaves an animal only a few pixels wide. And the gain comes
from the crop itself: all our tuned post-processing adds only one to two points.

## 8. Analysis: what didn't work, and why (0:30)

What didn't work. Using crops as extra training data for a whole-photo model cost about 9 points:
the model learned that zoomed-in texture means "empty". Falling back to the whole-photo model when
no box is found also hurt. Those are hard frames, and wrong species guesses cost rare-class
precision.

The remaining failure is detection: about 22% of animal photos get no box, so we over-predict
"empty".

## 9. Limitations and future work (0:25)

Our limitations: we add an external detector, so this isn't a standard-track WILDS entry. Our
clean claim is the gain on the same backbone. Detector recall is the bottleneck, and each result
comes from a single seed.

Next, we want better recall for missed animals, ways to make the model ignore the background
without a detector, and selective classification that abstains when it is unsure.

## 10. Conclusions (0:20)

To conclude: where the model looks matters more than how it's fine-tuned. Classifying the animal
instead of the whole photo adds 9 to 17 points and takes us to 59.3, above the leaderboard. Crop
first, then classify. Thank you.

## 11. References (0:03)

*[Show the slide for about 3 seconds; no narration needed.]*

---

## Recording checklist

- **One speaker** is safest for timing. If several of you speak, split at slide boundaries (for
  example 1–4 / 5–6 / 7–8 / 9–10) and record each part in one take.
- **Rehearse with a timer** before recording. If a full read-through runs over 4:50, cut first from
  slide 6 (the baselines sentence) and slide 9 (the future-work sentence).
- **Numbers to say exactly:** 52.0, 59.3, 48.7 → 57.9, "9 to 17 points", "96%", "68%", "62%",
  "22%".
- Present the slides full screen, and use the cursor where the script says *point*.
- Check the exported file: under 5:00, audio clear throughout, slides readable.
- After submitting, watch your Piazza post during Peer Review Weekend and answer questions.
