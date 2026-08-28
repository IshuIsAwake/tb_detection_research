# Ideas / future directions

Parked ideas — noted, not built. Most are for a later custom-architecture or
multi-model stage, not the current YOLO detection baseline. Rough by design;
each needs a real design pass before it becomes an experiment.

## Pipeline topology (how to stage detectors and classifiers)

The long-term plan is two-stage (image classifier → TB detector). But the staging
is itself a design space worth measuring, not a fixed decision. Each stage can be
a detector or a classifier, and order matters. Things to test:

- **Classifier → detector.** Stage 1 classifies the whole image (healthy / sick /
  TB) and only forwards likely-TB images. Stage 2 detector localises the lesions
  and labels them (active vs obsolete, or active vs obsolete vs no-TB). This is
  the current intended pipeline — the classifier owns specificity so the detector
  can stay positives-only and sensitive.
- **Detector → classifier.** Stage 1 detector finds candidate lesions; stage 2
  classifier judges each crop (real lesion? active vs obsolete?). Lets a strong
  crop classifier clean up the detector's false positives.
- **Classifier → detector → classifier (3-stage).** Stage 1 classifier drops
  healthy + non-TB sick. Stage 2 detector finds lesions on the survivors. Stage 3
  classifier does active vs obsolete on each lesion crop. Splits the easy
  image-level call, the localisation, and the fine-grained lesion call into three
  specialised models.
- **Baselines / ablations to compare against:** detector-only (today's setup),
  detector → detector (a second detector re-scoring crops), classifier → classifier
  (no localisation at all — image-level only).

Open question for all of these: shared CXR-pretrained backbone across stages vs
separate models, and where the error compounds vs cancels.

**Metric interaction (2026-07-25 — this decides what staging can even buy).** Our locked
Active mAP50 is scored on the **120 TB positives only** (`metrics.detection_ap`); the detector's
false alarms on the 240 negatives are a *separate* FP-rate guardrail, not part of the mAP. So:
- **Classifier → detector** (image gate) **cannot raise Active mAP50** — it filters negatives,
  which aren't scored, and can only *cost* recall by dropping a TB image. Its win is **system
  specificity**, a different scoreboard (the deployable-screener goal: WHO TPP sensitivity +
  specificity). The classifier's ~7,900 images buy image-level discrimination, **not** lesion
  recall — they don't touch the detector's recall ceiling.
- **Detector → classifier** (crop re-scoring) **can raise Active mAP50** via precision — mAP50 is
  a P–R AUC, so removing false-positive boxes on the positive images lifts it. Bounded by the crop
  classifier's accuracy, and precision isn't our bottleneck, but this is the one topology that
  helps the existing metric without changing scoreboards.
- **Neither adds recall.** Recall (the actual wall — ~22% of lesions missed) only moves with
  detector-side lesion *data* (the generative line below, pseudo-labeling, external boxes).

So "which staging" is downstream of "which scoreboard": Active mAP50 on positives (a recall/data
problem) vs a deployable screener's sensitivity+specificity (where the classifier earns its keep).

## Augmentation

- **Anatomy-preserving mosaic.** A quadrant-constrained CutMix that only places a
  region where it anatomically belongs (a top-left lung stays top-left), so the
  composite is still a plausible chest. Plain YOLO mosaic just juxtaposes four
  partial chests with no anatomy constraint.
- ~~**Custom lesion copy-paste.**~~ **BUILT → `cp_exp/` (2026-07-19 … 07-24). CLOSED,
  NEGATIVE (both v1 and v2).** Crop a labelled lesion box, paste into a plausible lung
  field to multiply rare positives (custom, because Ultralytics' `copy_paste` needs seg
  masks and is a no-op on bbox-only labels). v1 (broken blend that erased the lesion)
  *hurt* the champion 0.745 → 0.691; a probe found the composites were out-of-distribution
  (champion read them at 0.136 vs 0.7625 real). v2 fixed the blend (poisson-normal + tight
  otsu matte + signed delta; realism 0.136 → 0.579) and recovered +0.013 → **0.704, still
  −0.041 below the champion.** Root cause: **relocation is redundant with the champion's
  `mosaic_mixup` on the recall axis** — the "overlaps with anatomy-preserving mosaic" note
  below turned out to be the crux. The only non-redundant version left is **new lesion
  appearance** (geo/photo/elastic on the crops = `cp_exp/README.md` Backlog D). **Now
  BUILT** (`copypaste.augment_lesion`, `exp3_gen_synth.py --lesion-aug`); a single-seed
  851 probe vs the champion is queued. Full write-up: RESULTS.md § cp_exp + `cp_exp/README.md`.
- **Generative lesion synthesis (GAN / diffusion) — PLANNED, definitely exploring.**
  The escalation beyond copy-paste. Copy-paste only ever *relocates or perturbs the
  same 799 real lesions* — it cannot invent lesion morphology that isn't in the training
  set, and that relocation turned out redundant with `mosaic_mixup`. A learned generative
  model (GAN, or a diffusion model — likely conditional: class / lung-zone / size, or
  inpainting a lesion into a healthy lung field) can synthesize genuinely *new* lesion
  appearance, which is the one axis every augmentation lever so far has failed to add.
  Open questions: train on what (the 799 TBX lesions is tiny for a generator → likely
  pretrain on the Shenzhen/NIAID lesion-segmentation masks, or a CXR-pretrained diffusion
  backbone), how to condition, and how to gate realism (the training-free champion-mAP50
  realism score from cp_exp transfers directly). Sits downstream of the current YOLO work
  and probably wants real GPU. Read: the diffusion/GAN line is a *separate* build, not a
  copy-paste rung.
- **Lesion-size-conditional blur.** Blur only images whose lesions are large
  enough to survive it — acquisition-sharpness robustness without erasing the
  small lesions we're trying to find.

## Preprocessing / enhancement

- **Lung segmentation masks.** Segment the lung field and ignore everything outside
  it — bones, spine, mediastinum, image borders. Stops the detector wasting capacity on
  non-lung structure and should cut spurious boxes. **The segmenter now EXISTS**
  (`source_code/common/lungseg.py`, pretrained torchxrayvision ChestX-Det PSPNet, validated at
  IoU 0.78 vs 31 Montgomery GT — loose and over-symmetric, but usable); cp_exp used it
  for paste placement, never as a detector preprocessing step. So the masking idea
  itself is still **unbuilt** but no longer blocked on mask data. Tempering evidence:
  exp9 found ~81% of predicted box area already falls inside the lung field, which caps
  how much a mask can remove. Own-U-Net upgrade path (~950 pooled JSRT+Montgomery+
  Shenzhen masks) is in `cp_exp/README.md` Backlog A.
- **Texture-based lesion enhancement.** TB lesions show up as heterogeneous
  patches — bright opacities mixed into darker lung fields. Compute a local texture
  map over the masked lung (rolling std-dev, local Shannon entropy,
  difference-of-Gaussians) and amplify the high-texture regions before detection.
  CLAHE is the standard, cruder cousin of this. Rough idea, unstructured — would
  need a real design pass, and could be made learnable (e.g. kornia) so the
  enhancement trains end-to-end with the detector rather than being fixed.
