# Chapter 3 — Proposed Methodology

> **Drafted 2026-08-07.** Sources: `CLAUDE.md` (the invariants), `yolo_common/` (the shared
> code), `docs/data_research_report.md` (the dataset survey), `yolo_datasets/splits.json`
> (the frozen partition) and `RESULTS.md` (where most protocol decisions were forced).

**A principle governs what this chapter spends space on.** Focal loss, smooth-L1 regression,
intersection-over-union, anchor assignment and non-maximum suppression are established work.
Each is stated in a line or two and cited; none is re-derived. Reproducing a page of standard
detector algebra would add length without adding contribution, and would misrepresent whose
work it is.

The space saved goes to the parts that are genuinely this project's: the partition protocol
and the invariant that protects it, the significance threshold and how it was derived, the
ablation discipline, the cross-validation design, and the two confidence-free statistics.
Those are the methodological contribution, and Chapter 4 depends on every one of them.

---

## 3.1 Research Methodology

The work proceeded in four phases, and the ordering was itself a decision.

1. **Build the measurement apparatus first.** One partition, one metric, one scoring
   implementation, before any model worth comparing existed.
2. **Measure the apparatus's own noise**, and derive a significance threshold from it.
3. **Ablate one axis at a time** against that threshold, with everything else matched.
4. **Check the result outside the training distribution** — rotating folds, then external
   sources, then an audit of the benchmark's own labels.

Two rules governed every decision and are stated here because Chapter 4 applies them
constantly.

**The significance threshold is fixed before an experiment runs**, and it applies to this
project's own earlier claims as well as to new ones. Section 3.6.3 derives it.

**A retracted finding is struck through, not deleted.** Several results in Chapter 4 were
recorded, then retired by a later measurement. Preserving the retraction alongside the
correction is more useful than a clean-looking table, because in three cases the *reason* a
reading was wrong generalised beyond the experiment that produced it — most importantly, that
sign agreement on a calibration-dependent metric is not evidence.

---

## 3.2 System Architecture and Framework

### 3.2.1 The two-stage pipeline

The system is an image-level classifier followed by a single-class lesion detector.

> **[FIGURE 3.1]** — `fig_3_1_pipeline`.

**Stage 1** is a ResNet-50 classifier over four categories — healthy, sick-but-not-TB,
active TB and obsolete TB. It performs two jobs: gating, by rejecting images with no
tuberculosis, and labelling, by assigning active versus obsolete at the image level.

**Stage 2** is a RetinaNet detector run in single-class mode, with the two lesion types
merged into one "lesion" class. Its objective is **recall**: find every lesion.

**What each stage can and cannot move** is a consequence of how the metric is defined, and
getting it wrong wastes compute. Detection average precision is scored on the tuberculosis
positives only, because the evaluation tree is built from the test-positive identifiers.
Therefore:

- **The stage-1 gate cannot raise detector average precision.** It filters negatives, which
  are not scored, and can only *cost* recall by discarding a tuberculosis image. Its prize is
  system specificity — a different scoreboard.
- **A crop-level rescorer can raise it**, through precision, since average precision is the
  area under a precision–recall curve. The effect is real but bounded, and precision was never
  the bottleneck.
- **Neither classifier stage adds recall.** A classifier can only reject or re-rank what the
  detector has already produced. **Only the detector moves recall**, which is why the detector
  received the overwhelming majority of the compute.

### 3.2.2 Why the detector runs single-class, and what happened to stage three

A third stage was originally planned: a per-lesion classifier assigning active versus obsolete
to each detected box. It was eliminated on a measurement rather than an assumption. Only 30 of
799 annotated images contain both lesion types, and only 11 of 179 sealed test boxes lie in
mixed images, so assigning one label per image and letting every box inherit it loses **zero**
active boxes. The full counts are in Section 4.13.

⚠ **The stage had two jobs and only one is genuinely dead.** *Labelling* is unnecessary.
*Rescoring* is not — Section 4.9 shows the remaining error is ranking rather than detection.
Any statement that stage three was dropped must say which job was dropped. It returned as a
crop-level rescorer, described in Section 3.5.3.

Merging the classes is safe for a second, independent reason established in Section 4.14: across
all eleven two-class runs the detector **localises obsolete lesions adequately (28–33 of 37) and
merely mislabels them**. Merging therefore discards nothing the detector was doing well.

---

## 3.3 Algorithms and Models Used

Each architecture is described in the same shape: what it is, the one design property that
matters for this task, the citation, and the configuration actually used.

### 3.3.1 RetinaNet with a ResNet-50 FPN backbone — the primary detector

A one-stage, anchor-based detector [10]. Its relevant property is **focal loss**, which
down-weights the loss contribution of easy background anchors so that a small number of
foreground examples are not drowned out. That is this task's imbalance in an extreme form: a
512 × 512 chest radiograph produces tens of thousands of anchors against a mean of 1.5 lesions
per positive image (median 1, maximum 4).

The backbone is a ResNet-50 [13] with a Feature Pyramid Network [11]. The pyramid is the component that
matters most for small-lesion recall, and it is easy to under-credit relative to the backbone.

Configuration: the torchvision `retinanet_resnet50_fpn_v2` model, initialised from COCO
detection weights, at 512 × 512, batch size 8 with accumulation 2, frozen backbone batch
normalisation with recalibration over 50 batches, and a 500-step learning-rate warm-up.

⚠ **The v2 model contains 53 real `BatchNorm2d` layers**, unlike v1, which uses frozen batch
normalisation throughout. This is not a trivia point: it is the root of two voided result sets
and one silent divergence, all described in Section 4.16.

### 3.3.2 YOLOv8 — the one-stage baseline

An anchor-free one-stage detector, used through the Ultralytics implementation. It provided the
project's first baseline and its locked champion configuration.

⚠ **YOLOv8 has no peer-reviewed paper.** It is a software release. The implementation is cited
to the repository and the methodology to the v1–v4 papers; there is no "YOLOv8 paper" to cite.

⚠ Its evaluation implementation uses a different average-precision convention, and the
difference is model-specific. Section 4.2.2 quantifies it. Every YOLO number reported in this
work was rescored through the common implementation.

### 3.3.3 Faster R-CNN — the two-stage baseline

A two-stage detector: a region proposal network generates candidates and a second head
classifies and refines them. Included so that the architecture comparison spans both detector
families.

Dropped after the benchmark in Section 4.4. It was weakest on every axis measured, and at 43
million parameters it overfits 559 training images.

### 3.3.4 ResNet-50 classifier — stage one

A four-way classifier over healthy, sick-non-TB, active and obsolete.

**The architecture was forced rather than chosen.** The self-supervised artifact is a
ResNet-50 trunk, so adopting a ConvNeXt or Mamba backbone would mean discarding the entire
pretraining chain that stage two depends on. This is stated because "we selected ResNet-50"
would misrepresent a constraint as a design decision.

The model is selected on AUROC for tuberculosis against sick-non-TB — the genuinely hard
contrast. Discriminating tuberculosis from *healthy* is easy and selecting on it would hide
failure. Chapter 4 shows that even the hard contrast was compromised, for reasons that had
nothing to do with the architecture.

---

## 3.4 Data Collection and Pre-processing

### 3.4.1 Dataset survey and selection

Eight public chest radiograph datasets were surveyed before any training. The full survey is in
Appendix A; the table below is the decision-relevant summary.

| Dataset | TB images | Annotation | Boxes | Access | Used here for |
|---|---|---|---|---|---|
| **TBX11K** | ~800 (1,211 boxes) | Image class + bounding boxes, active/obsolete | ✅ | Free | **Primary — training and evaluation** |
| **NIH ChestX-ray14** | none | 14 thoracic findings, image-level | ~880 only | Free | **Self-supervised pretraining** (112,120 images) |
| **VinDr-CXR** | none | 14 findings, boxes on all images | ✅ | Free (PNG) | **Supervised detection pretraining** |
| **Shenzhen** | 336 | Image class; masks added later | ❌ | Free | **External test set** |
| **Montgomery** | 58 | Image class + lung masks | ❌ | Free | **External test set** |
| NIAID TB Portals | 5,000+ | Image class, ~22% finding-level | partial | DUA required | Not used — access |
| NIAID lesion segmentation | ~6,328 | Pixel masks | ❌ | DUA required | Not used — access, single annotator |
| Rahman / Kaggle TB | 700 free | Image class only | ❌ | Free | Not used — compiled from the above |

**TBX11K is the only public dataset with both bounding boxes and tuberculosis subtype labels.**
That is the entire reason this project studies detection rather than classification: without
box-level annotation the task cannot be trained or measured.

**Three datasets were rejected for reasons worth recording.** NIAID TB Portals and its
segmentation repository are the richest sources available but require a data use agreement that
was not obtainable within the project timeline. The Rahman collection is compiled from the other
sources rather than original, so it adds no independent evidence.

⚠ **NIH ChestX-ray14's labels are NLP-extracted from radiology reports rather than read from
the images**, with an estimated 5–10% label noise, and the corpus has documented patient-level
overlap between partitions. It is used here **only for self-supervised pretraining**, where the
labels are never consulted — which sidesteps both problems entirely. That is the justification
for using it despite the known defects, and it should not be read as an endorsement of its
labels.

### 3.4.2 TBX11K in detail

11,200 chest radiographs at 512 × 512, distributed as 6,600 training, 1,800 validation and
3,302 test images. **The test labels are withheld for an online competition server**, so all
work here uses the 8,400 images whose labels are public.

Of those, **800 images carry a tuberculosis diagnosis and 799 carry lesion boxes.** One
tuberculosis image has no annotation and is therefore not a detection positive. The expected
count is 799, and this matches the source paper's description; it is not a defect.

Two lesion classes: `0 = ActiveTuberculosis` and `1 = ObsoletePulmonaryTuberculosis`. The
annotation file also declares a third category, `PulmonaryTuberculosis`, which is never used.

| | boxes | images |
|---|---|---|
| ActiveTuberculosis | 972 | 660 |
| ObsoletePulmonaryTuberculosis | 239 | 169 |
| **total** | **1,211** | **799** |

⚠⚠ **The bounding-box coordinates come from the COCO JSON, not the VOC XML.** The JSON is in
512 × 512 coordinates matching the distributed images; the XML carries the *original clinical
resolution*, approximately 2,840 pixels. Feeding XML coordinates to a 512-pixel image silently
produces boxes that are entirely wrong without raising any error. This is recorded because it
is a reproducibility trap for anyone else using this dataset.

**Lesion size distribution** is what makes the small-lesion result in Section 4.8.2 legible.
Size bands follow the convention used throughout this work — fractions of image area, not the
COCO absolute thresholds:

| band | definition | boxes |
|---|---|---|
| small | < 1% of image area | **49** |
| medium | 1–5% | 498 |
| large | > 5% | 664 |

> **[FIGURE 3.4]** — `fig_3_4_lesion_sizes`.

Only 49 of 1,211 boxes are small, and recall on that band is approximately 0.29 for every
configuration tested. A band that small cannot be fixed by rebalancing a loss; it is a
resolution and data problem.

### 3.4.3 Supporting datasets

**NIH ChestX-ray14** — 112,120 frontal radiographs, used for self-supervised pretraining only.

**VinDr-CXR** — 18,000 radiographs with radiologist bounding boxes for 14 abnormality classes,
the highest annotation quality of any public chest radiograph dataset (three radiologists per
training image). The 3,000 unlabelled test images are **dropped rather than converted into
negatives**, leaving 15,000 images of which 4,394 carry boxes and 10,606 are negatives.

⚠ VinDr supervises **generic thoracic abnormality**, not tuberculosis. Pretraining on it teaches
"localise any lung abnormality", which is a good prior for finding a lesion and potentially the
wrong one for deciding that a lesion is tuberculosis rather than something else. Section 4.12
reports this as a hypothesis rather than a finding, because it is underpowered.

**External test sets** — 472 images bundled with TBX11K and verified disjoint from the frozen
partition:

| source | n | TB | normal |
|---|---|---|---|
| Shenzhen | 327 | 167 | 160 |
| Montgomery | 73 | 31 | 42 |
| DA + DB | 72 | 22 | 50 |

⚠ These are TBX11K's own 512 × 512 bundle of Shenzhen and Montgomery, so they share TBX11K's
downsampling. They test transfer to a new **population and scanner**, not to a new
**preprocessing**. Section 4.11.3 states the consequence.

⚠ **No public source carries both tuberculosis and sick-but-not-tuberculosis images from one
acquisition pipeline.** This was checked against the full survey, and it is why the external
evaluation can only test tuberculosis against *normal* — the less demanding contrast.

### 3.4.4 The frozen partition — protocol and invariant

The 799 positives are partitioned once, 70 / 15 / 15, stratified by lesion composition
(active only, obsolete only, both):

| | images |
|---|---|
| train | 559 |
| validation | 119 |
| **sealed test** | **121** |

Plus 240 sealed negatives — 120 sick-non-TB and 120 healthy — drawn from the roughly 3,800
available of each and reserved so that screening specificity can be measured. The sealed test
set is therefore **361 images**.

> **[FIGURE 3.2]** — `fig_3_2_split`.

**The negatives never enter detector training.** An early experiment established that adding
negatives to detector training caps sensitivity at approximately 60 per cent, so the detector
trains positives-only. That decision was made for detection quality, and Section 4.11 shows it
had a consequence nobody anticipated: it is precisely why the detector never had access to the
provenance shortcut.

**A leakage rule is recorded inside the partition file itself:** the 240 sealed negative
identifiers are reserved, and any future experiment adding negatives to training must draw from
the remainder. Reusing them leaks the sealed test set.

⚠⚠ **The partition file must never be regenerated, and this is not a convention — it is
non-determinism.** The stratified shuffle seeds from `hash(sig)`, and Python randomises string
hashing per process unless the seed is set before interpreter start. Measured across three
consecutive runs on the same machine, one key hashed to **186, 201 and 516**. A rebuild
therefore deals a *different* sealed test set, so images sealed on the development machine
become training data on a remote one. The on-disk file is the authority; a missing file raises a
halt rather than triggering a rebuild.

### 3.4.5 Pre-processing and augmentation

Images are used at their distributed 512 × 512 resolution with the model's own ImageNet mean
and standard deviation normalisation. No contrast enhancement is applied by default — Section
4.10.1 measures CLAHE and histogram equalisation and finds both actively harmful for the
purpose they would have been applied for.

Three augmentation policies were used, and each is a named configuration so that a run's policy
is recoverable from its result file:

- **`geo`** — geometric only: horizontal flip, small-angle rotation, scale and translate.
- **`mosaic`** — four images composited into one training sample.
- **`mosaic_mixup`** — mosaic plus a weighted blend of two composites.

Section 4.5.3 ablates all three. ⚠ Horizontal flip is retained despite chest radiographs having
a definite laterality, because the detector is a lesion finder rather than a side classifier.
Anything that *reads* laterality — the external localisation analysis in Section 4.11.2 — is run
on unflipped images and asserts the convention in code.

---

## 3.5 Components Specific to This Work

Three components are not off the shelf. All three are reported as null or partial results in
Chapter 4; this section describes them as implemented methods and lets Chapter 4 deliver the
outcome.

### 3.5.1 The self-supervised pretraining chain

COCO → BYOL (NIH, 112,120 images) → VinDr → TBX11K, on a ResNet-50 trunk, evaluated in all four
combinations.

> **[FIGURE 3.3]** — `fig_3_3_pretrain_chain`.

**Why BYOL and not a contrastive method.** BYOL is non-contrastive: it needs no negative pairs.
That matters here. A contrastive objective treats other images in the batch as negatives, but
NIH ChestX-ray14 is approximately 54 per cent "No Finding", so a batch of 64 contains roughly 34
near-identical normal chest radiographs that the objective would explicitly push apart. Its
other load-bearing augmentation is colour jitter, which is meaningless on grayscale. Both
objections are made first by MoCo-CXR and both are decisive for this corpus.

**Why ResNet-50.** It is BYOL's reference configuration — 23.5 million parameters and a
2,048-dimensional embedding, with projection heads at 0.49× the encoder against the reference
0.45×. An earlier attempt used a 1.27-million-parameter backbone with a 256-dimensional
embedding and heads 1.65× the encoder, far outside the validated envelope, and cost two failed
runs.

**Verifying the artifact before trusting it.** The pretraining output loads as 318 tensors with
none missing and none unexpected. Convergence was established rather than assumed: the embedding
standard deviation held at 116.5, 117.3 and 117.1 per cent of the reference across epochs 10 to
18, which is convergence with preserved spread.

🔑 **The collapse-detection rule, because the obvious check is wrong.** Representation collapse
in BYOL is *directional*: the encoder learns a scaled version of a single direction, so the raw
encoder output spread **rises** — measured from 0.069 to 1.98 — while every L2-normalised
embedding converges to one point. Judging on the raw output therefore reports a collapsing run
as healthy, which happened once on this project. **The projection standard deviation is the
statistic to judge on.**

🔑 **Batch-normalisation recalibration is load-bearing, not cosmetic.** The self-supervised stage
was trained on raw [0, 1] pixel inputs, justified at the time by the framework then in use.
**That rationale did not survive the move to torchvision, which normalises with ImageNet
statistics.** A genuine distribution shift therefore sits at the transfer boundary. The first
convolution has no bias, so the shift is affine and a correct batch-norm re-estimate absorbs it.
Measured across pretraining, batch-norm statistics drift **36 times more than the weights**.
Recalibration must also run through the model's own preprocessing transform; calling the
backbone directly skips normalisation and estimates statistics in the wrong input regime, which
voided one early result pair.

### 3.5.2 The learnable photometric front-end

Three scalar parameters — gamma, contrast about the per-image mean, and unsharp-mask strength —
applied through Kornia [19] before the detector, bounded by a hyperbolic tangent to [0.667, 1.5],
[0.667, 1.5] and [−1, 1], **initialised to the identity**, in their own optimiser group at one
tenth of the learning rate with **weight decay set to zero**.

Three design decisions need their reasoning stated, because each is the kind of thing a reviewer
asks about.

**Weight decay is zero deliberately.** Decaying these parameters toward zero *is* decaying them
toward the identity transform, which would build in a prior that the method does nothing and
would make a null result unfalsifiable.

**Trained on the training loss only, with no validation search.** The standard formulation for
learnable augmentation — AutoAugment and its differentiable successors — searches a policy
against a validation signal. The 119-image validation set here already has exactly one job:
selecting the best checkpoint. Searching against it spends that signal twice, after which
checkpoint selection is no longer honest and no clean signal remains to detect the problem. At
σ ≈ 0.010 on 119 images such a search would also largely fit noise. **That, not compute, was the
blocker.**

**Photometric only, never geometric, and never on the self-supervised stage.** Photometric
transforms do not move bounding boxes, so there is no box-geometry mathematics to get wrong — a
real saving. And a self-supervised objective *rewards invariance to augmentation*, so minimising
it with respect to the augmentation has a trivial degenerate optimum: the identity. Applying
this to the BYOL stage would require an adversarial formulation.

⚠ One implementation hazard worth recording as a method note: the derivative of *x*<sup>γ</sup>
with respect to γ involves ln *x*, which is undefined at zero, and chest radiographs are full of
exact-zero background. The loss stays finite while the gradient does not, so the run fails an
epoch later looking like an ordinary divergence. Inputs are clamped before the power.

### 3.5.3 The crop-level rescorer

A ResNet-50 classifier over padded lesion crops, assigning active versus obsolete per box —
stage three, returned in its rescoring role.

851 training crops (684 active, 167 obsolete), each padded by max(12 px, 0.15 × longest side) so
the classifier sees context rather than a bare lesion, with boxes jittered to imitate detector
output rather than ground truth.

🔑 **Why this can work where the image-level classifier could not.** Active and obsolete lesions
both originate from the same source directory, so the provenance signature that Chapter 4 shows
dominates every other image-level contrast is **constant across this task and carries zero
information**. It is the one uncontaminated image-level contrast in TBX11K.

🔑 **Balanced sampling with an identical augmentation policy on both classes.** Augmenting only
the minority class makes the augmentation itself the class cue — a self-inflicted shortcut of
exactly the kind Section 4.10 is about.

🔑 **Fusion is soft and the training prior is undone.** Each box emits both hypotheses weighted
by the classifier's probabilities, because average precision integrates over confidence and a
hard label discards exactly the signal the metric rewards. Balanced sampling leaves the output
prior at 50/50 when the truth is 80/20, so the log-ratio of the true class priors is added back
to the temperature-scaled log-odds. The temperature is selected on **validation**; choosing it
from the test sweep would be test-set tuning.

---

## 3.6 Experimental Design

This section and Section 3.4.4 are the chapter's methodological contribution.

### 3.6.1 One partition, one metric, one scoring implementation

Every model — every architecture, every configuration — is trained on the same frozen partition
and scored by the same code. This is what makes a difference between two rows of a results table
a difference between two models rather than between two evaluation procedures.

**The judge is the sealed 361-image test set**, untouched by training.

⛔ **Validation selects the best checkpoint only and is never used to compare models.** A
119-image validation set is too small to rank configurations, and using it for both purposes
spends one signal twice.

### 3.6.2 The metric, stated exactly

**Single-class runs report `lesion` mAP50 over 179 merged ground-truth boxes.** The earlier
two-class board reports **active mAP50 over 142 boxes**.

⚠⚠ **The two are not comparable and a cell from one must never appear on the other.** Three
scoreboards are live in this report — sealed-361 single-class (179 boxes), cross-validation
folds (799 positives) and the two-class active board (142 boxes) — and every table in Chapter 4
names which one it is on.

mAP50 rather than mAP50-95, because localisation intersection-over-union sits at 0.72–0.75
throughout and box quality was never the bottleneck. Guardrails watched but not optimised:
medium-lesion recall and localisation IoU.

⚠ Numbers quoted externally or compared against the literature must come from the common scoring
path in the COCO 101-point convention. Section 4.2.2 shows the offset from the alternative
convention is model-specific and cannot be corrected by subtraction.

### 3.6.3 The significance threshold

Derived from three replicate pairs of an identical configuration, giving a mean absolute
difference of 0.0112 and therefore **σ ≈ 0.010**. The adopted threshold is **±0.025**,
approximately 2.5σ. Section 4.3 reports the derivation.

**Discipline that follows from it.** Explore single-seed to find a direction; confirm with three
or more seeds before making a claim. A single-seed sweep of six configurations produces about
0.046 of range from noise alone, so **the maximum of a single-seed ladder carries no
information** and ladders are read by shape.

### 3.6.4 Ablation protocol

One axis varied at a time, everything else matched, with the control run named explicitly in the
results table. Three axes were ablated — pretraining chain, backbone freeze depth and
augmentation policy — and pooled in Section 4.5.4.

Configuration provenance is written into every result file: batch-norm recalibration requested
and applied, gradient-clipping norm and the number of steps it bound, optimiser steps, warm-up
length, mixed-precision dtype and the count of non-finite batches skipped. This exists because
**every remote failure on this project had the same shape — a treatment and control that
silently disagreed on one knob that nobody had recorded.**

### 3.6.5 Cross-validation as an evaluation protocol

Five rotating disjoint test folds over all 799 positives, stratified identically to the frozen
partition, verified disjoint with zero training–test intersection. Across the five runs **every
positive is tested exactly once**, so the effective test set is 799 images rather than 121.

⚠ This is cross-validation used as an *evaluation protocol*, not as a noise estimate. The noise
estimate comes from replicate pairs (Section 3.6.3); these are different things.

**Results are reported as paired per-fold differences with sign agreement**, because every
configuration runs the same folds and pairing cancels the fold-difficulty term, which dominates
the unpaired spread. A real effect points the same way on every fold.

⚠ **But sign agreement counts only on a metric the confound cannot move.** Section 4.8.1 records
a case where five-of-five agreement was produced by a systematic precision–recall trade-off
rather than by any real difference. This qualification was learned the hard way and belongs with
the protocol, not in a footnote.

⚠ Fold test sets are positives-only, so screening and false-alarm rows are zero by construction
there; those exist only on the sealed 361.

### 3.6.6 Two confidence-free statistics

Both were designed because confidence-thresholded counts repeatedly produced wrong readings.

**The recall ceiling** — the fraction of ground-truth boxes covered by any prediction at
IoU ≥ 0.5, **with confidence disregarded entirely**, against a per-image box budget. Because it
never consults a score, no change in calibration can move it. This is what separates "the
detector cannot find the lesion" from "the detector finds it and ranks it poorly", and the two
call for entirely different work.

**Matched-sensitivity specificity** — fix the output sensitivity, read off specificity.
Confidence is not a shared unit across architectures: to flag the same 109 of 121 tuberculosis
images, one model requires a confidence of 0.7355 where another requires 0.2385. A fixed
threshold therefore compares models at different operating points, and cannot compare
architectures at all.

### 3.6.7 Measurement discipline

Stated as rules, each with the incident that produced it.

- ⚠ **Fixed-confidence counts are noise.** Confusion-matrix cells, false alarms at a fixed
  threshold, recall by lesion size — all track a run's confidence calibration rather than its
  quality. An identical configuration produced healthy false-alarm rates of 0.117, 0.000 and
  0.025 across three runs. **This produced four wrong readings on this project.** Read the
  confidence-integrated metric.
- ⚠ **Fixed thresholds cannot compare architectures.** See Section 3.6.6.
- ⚠ **Explore single-seed, confirm multi-seed.** The threshold applies to the final claim.
- ⚠ **When comparing two detectors' outputs, match by intersection-over-union, never by rank.**
  Comparing the first *n* boxes index-wise reported a maximum displacement of 462 pixels for what
  was a 10⁻⁴ difference in average precision, because predictions near the confidence floor
  reshuffle and different objects get compared.
- ✅ **The learning curve is persisted per epoch**, not printed. The shape of a training curve
  turned out to be a finding on this project, and an early pair printed its curve only to
  standard output, where a reboot erased it.
- ⚠ **Batching is a deliberate split.** Per-epoch validation runs batched for speed; the sealed
  evaluation runs at batch size 1, because that reproduces the recorded headline figures exactly.
  The difference is cuDNN kernel selection, around 1.3 × 10⁻³ on a score — irrelevant against
  ±0.025, but enough to move a borderline box across a fixed threshold, so the screening rows are
  the fragile part.

---

## 3.7 Tools and Technologies

**Software.** PyTorch [20] and torchvision for the detector and classifier; Ultralytics for YOLOv8 [14];
`lightly` for the BYOL implementation [15]; Kornia [19] for the differentiable front-end; NumPy;
the pycocotools average-precision convention, reimplemented in the project's own scoring path so
that one implementation serves every architecture.

**Hardware.** An NVIDIA RTX 3050 laptop GPU with 6 GB of video memory for local training and all
evaluation; free Kaggle sessions with a single NVIDIA T4, a twelve-hour limit and no persistent
storage, for remote training.

⚠ **The workload is compute-bound, not memory-bound.** Free video memory is not free throughput:
raising the batch size from 2 to 8 bought 15–30 per cent, not fourfold. And a T4 measured only
about 7 per cent faster than the local card, so remote capacity provided parallelism rather than
speed. Section 1.4.4 states what this cost.

**Repository organisation**, which follows from one invariant: the original dataset directory is
read-only and is never written to. Everything generated is rebuildable and safe to delete.

```
data/TBX11K/        read-only original data (COCO JSON + VOC XML)
yolo_common/        shared code — settings, conversion, splits, metrics, training, augmentation
yolo_datasets/      generated and rebuildable: converted labels, splits.json, materialised trees
yolo_experiments/   thin per-experiment scripts and per-run results
conclusion/         CPU-only analysis scripts and their outputs
report/             this document and its figures
```

Shared logic lives in `yolo_common/` and is imported rather than copied into experiment scripts.
Every experiment writes a complete configuration record beside its metrics, so the question "was
this run comparable to that one?" is answerable from the results directory rather than from
memory.

⚠ **One limitation belongs here rather than buried in Chapter 4: the torchvision training path
does not seed.** Seeding is wired into the YOLO path only. **No result on the torchvision arm is
exactly reproducible**, replicate runs are genuine replicates rather than seed variants, and this
is why an intermittent divergence could never be reproduced on demand nor a fix confirmed from a
single run. It is the least expensive unspent reliability improvement in the project and is
listed as such in Section 5.4.
