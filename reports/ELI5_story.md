# The camera-trap story so far — explained simply

*Team Support Vector · iWildCam · 2 December 2026 · companion to `RESULTS_LEDGER.md`*

## The setup

Deep in forests, motion-triggered cameras photograph animals. We want a model that names the
species in each photo — **even at cameras it has never seen**, because that's how real
conservation deployments work: you move the cameras, and a model that only knows the old
clearings is useless.

## The problem we caught our model committing

Our models were cheating. Instead of learning "what a peccary looks like," they learned
"what camera 12's clearing looks like" — the trees, the light, the sensor's fingerprint —
and guessed the species from the *place*. We proved it with a lie detector: a small probe
that tries to guess **which camera** took a photo from the model's insides. It guessed right
96% of the time (chance: 3%). The model knows the camera far better than the animal.

## The idea: hide the background

If the background is the cheat sheet, take it away: run a free, public animal-finder
(MegaDetector) over every photo, cut out just the animal, and let the model see only that.
We scanned all 144,770 training and validation photos overnight for about $8 — every photo
now has a box around the animal or an honest "nothing found" flag.

## The twist (the part nobody expected)

We tried the cut-out animal two different ways, and they gave **opposite** answers:

1. **Sprinkled in as a training ingredient** — half the training photos cropped, half whole,
   everything else unchanged — it made the model *worse* by 9 points, every single time.
   The model got confused about what a photo even looks like: great at saying "empty,"
   terrible at naming animals.
2. **Served as a whole new regime** — train *only* on clean crops, and at test time let the
   detector help decide ("no confident animal here? then it's empty") — it made the model
   *better* by 9 to 14 points, on **three different model families** (ResNet-50, ViT-B, ViT-L).

Same crops. Opposite outcomes. The lesson: **the crop isn't a seasoning you sprinkle into
training — it's a different way of serving the whole meal.** Where you crop matters less
than *that the test-time view matches the training view, and that the detector's "I see
nothing" is treated as information.*

## The "are we kidding ourselves?" checks

- **Is it the detector's fault that some animals are missed?** We swapped in the newer
  MegaDetector v6: it rescued only 1.2% of the missed animals. The missed ones are truly
  invisible (pitch-dark infrared, specks in the distance) — not a tool problem.
- **How does this compare to the industrial giant?** Google's SpeciesNet — trained on 65
  million images, used in real conservation platforms — scored **46.7** on our validation
  photos when graded honestly. Our trained crop regime: **46.9 (small ResNet) and 55.8
  (ViT-B)**. A student project's pipeline matches or beats the production system, because
  the *regime* is the technology, not the training budget.

## The fine print we say out loud

Regime runs are single-seed so far; some numbers are validation-side only (the test set
stays sealed until one final, logged read per arm); and the project's second research line —
a recipe meant to make the model *internally* ignore the camera — is still being tested
(the noise floor is measured; the big grid runs next).

## What happens next

1. The main experiment grid (does the anti-shortcut recipe add anything on top?).
2. Free post-processing wins on saved predictions (combining burst photos, blending
   whole+crop views) — expected +2–7 points, costs nothing.
3. One sealed test-set read per final system, publicly logged.

*Every number behind this page is in `RESULTS_LEDGER.md`, and every decision that shaped
them is in the deviation log — including the failures, which we keep.*
