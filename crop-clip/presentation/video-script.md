# Crop-CLIP: video script (5-minute limit)

Read it as written. It's about **650 words**, which comes to roughly **4:40** when you speak calmly
and pause between slides. Reviewers ignore anything after 5:00, and a video over 5:10 is rejected.

**[▶ Slide N]** = move to that slide. **[point]** = use the cursor. **/** = a short pause.

---

**[▶ Slide 1 · Title]**

Hi everyone! We're Team Support Vector: I'm John, and I'm here with Ramsey, Emmilly and Stephen. /
Our project is called Crop-CLIP.

**[▶ Slide 2 · The problem]**

So, picture this. Scientists put cameras out in forests and savannas, and every time something
moves, the camera snaps a photo. / That adds up to millions of photos, way too many for people to
go through by hand. So we'd like a computer to tell us which animal is in each picture.

Here's the catch. / When you put a camera somewhere new, these models get a lot worse. And that's
exactly what the iWildCam benchmark tests: it only scores models on cameras they've never seen.

Right now, the best published score is 52 out of 100. / People have tried cutting out the animal
before identifying it, but nobody had tried it on this benchmark. So that's what we set out to do.

**[▶ Slide 3 · Why models fail]**

So why do models struggle with new cameras? / Because they memorise the camera instead of
looking at the animal.

In fact, just from what the model has learned, we can tell which camera took a photo 96% of the
time. / And you can see it in the mistakes. At one camera, up to 68% of one species gets labelled
as whatever animal that camera sees most. And night photos make up about a third of the test set,
but they cause 62% of the mistakes.

**[▶ Slide 4 · The data]**

Let's look at the data. / It's about 200,000 photos, 182 kinds of animals, and 323 cameras. And
the test cameras never show up in training.

We measure with macro F1. In simple terms, every animal counts equally, so getting a rare animal
right matters just as much as a common one.

And to keep things honest, we made every choice using a separate validation set, and looked at
the test set only once, right at the end.

**[▶ Slide 5 · Our approach]**

Our idea is pretty simple: crop first, then classify. / **[point along the diagram, left to right]**

First, a ready-made animal detector called MegaDetector draws a box around each animal. We cut out
that box. Then we train an image model called CLIP to name the animal in the cut-out. And if the
detector doesn't find anything, we just say "empty".

To make it a fair comparison, we trained the exact same model on the full photos too. / So the only
thing that changes is what the model gets to see: the whole photo, or just the animal. And we did
this with three model sizes: small, large and huge.

**[▶ Slide 6 · Results]**

So, how did it do? / **[point to the dark-green bars]** Cutting out the animal wins with every
single model size, by 9 to 17 points.

Our best model scores 59.3, compared to the previous best of 52. / Even our smallest model beats
that record once it sees just the animal. And using the same model as the previous best, cut-outs
take us from 48.7 all the way to 57.9.

**[▶ Slide 7 · What worked]**

So what worked? / **[point to the dark bars]** Night photos improved the most, by up to 18 points.
At night, animals are small and dark, and they're easy to miss in a full photo. The cut-out
basically zooms in on them.

The smallest model gained the most too. It shrinks every photo down, so an animal far away ends up
just a few pixels wide. Again, the cut-out fixes that.

**[▶ Slide 8 · What didn't work]**

Now, not everything worked. / We tried adding the cut-outs as extra training photos for the
full-photo model, and it actually got worse, by about 9 points. The model learned that zoomed-in
pictures mean "empty".

We also tried going back to the full photo whenever the detector found nothing. That hurt too,
because those photos are usually so hard that the guess ends up wrong.

And the biggest problem left? / The detector misses about one in five animals.

**[▶ Slide 9 · Limitations and future work]**

A few limitations. We rely on an extra detector, which standard entries don't use, and we only
trained each model once.

Next, we'd like to catch the animals the detector misses, teach the model to ignore the background
without needing a detector at all, and let it say "I'm not sure" instead of guessing.

**[▶ Slide 10 · Conclusion]**

So, to wrap up. / What the model looks at matters more than how it's trained. Just showing it the
animal added 9 to 17 points and took us to 59.3, above the previous best of 52.

Crop first, then classify. / Thanks for watching!

**[▶ Slide 11 · References]** *(leave it on screen for about 3 seconds, then stop recording)*

---

## Cheat sheet: words on the slides, in plain English

You don't need to say these aloud. They're here so nothing on screen catches you off guard.

| On the slide | What it means |
|---|---|
| OOD-test / OOD-val | Test / validation photos from cameras never seen in training ("OOD" = out-of-distribution, i.e. new places) |
| Macro F1 | The score; every animal class counts equally |
| Whole photo vs crop | The full picture vs the cut-out of the animal |
| MegaDetector | A free, ready-made model that draws boxes around animals in camera-trap photos |
| CLIP | An image model that already knows many objects; we teach it our 182 animals |
| ViT-B/16, ViT-L/14, DFN ViT-H/14 | Small, large and huge versions of the image model |
| τ_det (detector cutoff) | How confident the detector must be before we trust a box |
| IR (infrared) | Black-and-white night photos taken with infrared light |
| FLYP, AutoFT, WiSE-FT | Earlier training methods published by other researchers; AutoFT holds the record (52) |
| Leaderboard #1 (52.0) | The best published score on this benchmark |
| Logit adjustment, burst averaging | Small clean-up steps after prediction; they add only 1–2 points |
| Camera-ID probe (96%) | A test showing the model's features reveal which camera took the photo |
| Single seed | Each model was trained once, not repeated several times |

## Recording checklist

- **Rehearse once with a timer.** If you run past 4:50, drop the last sentence on slide 6 and the
  "Next, we'd like to…" paragraph on slide 9.
- **If several of you speak,** split at slide boundaries (for example 1–4 / 5–6 / 7–8 / 9–10) and
  change the first line of slide 1 so each person introduces themselves.
- **Numbers to say exactly:** 52, 59.3, 48.7 → 57.9, "9 to 17 points", 96%, 68%, 62%, "one in
  five".
- Present the slides full screen, and use the cursor where the script says **[point]**.
- Check the exported file: under 5:00, audio clear throughout, slides readable.
- After submitting, watch your Piazza post during Peer Review Weekend and answer questions.
