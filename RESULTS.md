# Results

Lesion detection on TBX11K chest X-rays. Every number below is on the same
**sealed test set** — 361 images (121 TB, 120 sick non-TB, 120 healthy) held out
of training entirely. The 119-image validation set only ever selects `best.pt`;
it is never used to compare models. **Differences under ±0.025 mAP50 are noise**,
measured from split and seed variance.

The full run-by-run log, including the reads that turned out wrong and why, is in
[`docs/results_log.md`](docs/results_log.md).

## The headline

**On the same external images, in the same task, the detector works and the
image-level classifier collapses.** On Shenzhen TB-vs-normal:

| | score | baseline |
|---|---|---|
| image-level classifier | 0.523 | 0.511 (chance) |
| detector used as a gate | **0.9553** AUROC | — |

The mechanism is which task can exploit the shortcut. The detector trains
positives-only, so it never saw a negative carrying a label and there was no
cross-folder contrast available to it. The classifier had that contrast and used
it — it was reading which folder an image came from, not the disease.

The load-bearing evidence is **laterality**, not the AUROC. The detector's top box
lands on the side the radiologist named in **90.2%** of cases (92/102) against a
68.6% majority baseline (p = 2.3e-07). That matters because the obvious objection
to 0.95 is an intensity shortcut — and a 32-bin intensity histogram alone does
reach 0.822 on Shenzhen. But an intensity shortcut cannot know *which lung*.

Honest limits: this is TB-vs-**normal**, the easy contrast; TB-vs-other-pathology
is untested and not testable on any free dataset we found. The pooled figure
covers 472 of the 576 labelled external images — the loader globs `*.png`, so a
104-image `.jpg` subset is unscored. Shenzhen (n=327) and Montgomery are
unaffected.

## Detection

| arm | result | status |
|---|---|---|
| YOLOv8 (2-class) | Active mAP50 **0.745 ± 0.028** | locked, closed |
| RetinaNet (single-class lesion finder) | lesion mAP50 **0.871** | best of 8 cells |
| Full pipeline — detector + crop classifier | Active **0.786** · Obsolete **0.387** | current |

For the full pipeline, all-Active inheritance gives 0.770 / 0.000 and a perfect
classifier would give 0.864 / 0.704 — so the crop classifier recovers part of the
Obsolete gap but not most of it.

⚠ The 0.871 is the top of 8 single-seed cells spanning 0.796–0.871 and was chosen
*because* it was highest, so it is optimistically biased. Quote the range.

⚠ **Two AP conventions are in play.** The YOLO 0.745 is Ultralytics' AP; the same
model scores 0.734 under the COCO convention the literature uses. They are not
interchangeable — never put a cell from one next to a cell from the other.

## What did not work

- **Synthetic copy-paste** — closed negative on all three axes. A faithful paste
  is redundant with `mosaic_mixup`; a novel one is unrealistic and the detector
  follows realism down. See [`cp_exp/`](cp_exp/).
- **A learnable photometric front-end (kornia)** — a measured null, +0.013,
  inside the noise bar. It found one extra lesion out of 179.
- **The image-level classifier** — dropped from the pipeline. It scored 1.000
  in-domain by reading the folder, and chance on external data.
- **The initialisation axis** — four pretraining chains all land at 0.754 ± 0.013.
  Closed by rotating-fold cross-validation, which also retired an earlier +0.058
  that had looked real on a single split.

## The wall

Both recipe axes, detector and classifier, are now closed on the same finding:
**this is a data problem.** 799 labelled TB positives, and the binding constraint
is recall, not box quality — localisation IoU sat around 0.74 throughout.
