# Results log (archive)

The full run-by-run record. [`../RESULTS.md`](../RESULTS.md) is the summary; read
that first and come here for the detail behind a specific number.

What each experiment **added** to the research. Wrong reads are corrected in place (struck
through, not deleted — knowing *why* a read was wrong is the asset). Per-run numbers live in
`results/<run>/metrics.json`.

> Written while the work was in progress, so some links point at working files
> that are kept locally but not published (`conclusion/`, the dated handoff
> notes). Paths to code were updated for the `source_code/` layout.

- **Metric we optimize:** since the 2026-08-06 pipeline change, **`lesion` mAP50 on 179 merged
  GT boxes** (`--single-class` runs, named `retinanet_sc_*`). The older 2-class board is
  **Active mAP50 on 142 boxes**. ⚠⚠ **The two are NOT comparable — never put a cell from one on
  the other.** Guardrails: medium-lesion recall, localisation IoU.
- **Judge:** the frozen split's sealed 360 blackbox (121 TB + 120 sick + 120 healthy),
  untouched by training. **val (119) selects `best.pt` only — never compare models on it.**
  ⚠ A third scoreboard is now live: the rotating CV folds (799 positives, positives-only).
- **Significance bar: ±0.025 mAP50.** Anything smaller is noise (exp5 k-fold: split variance
  ±0.023 ≤ seed variance ±0.029; the RetinaNet arm independently measures σ ≈ 0.010).

---

## ▶ STATE — 2026-08-07

The **YOLO detector is LOCKED and closed** at Active mAP50 **0.745 ± 0.028** and survived every
lever (resolution, capacity, TTA, batch, all three axes of synthetic copy-paste). The wall is
**799 positives → recall**; box quality was never the issue (loc IoU ~0.74 throughout). That
whole arm now lives in [docs/archive_yolo_arm.md](archive_yolo_arm.md) — don't read it
unless a task names it.

**The pipeline is classifier → detector.** Stage 3 was dropped 2026-08-06 on measured
co-occurrence (below). The detector is a **single-class lesion finder** whose objective is
recall; Active-vs-Obsolete is the classifier's job. Backbone chain is COCO → BYOL(NIH 112k) →
{VinDr →} RetinaNet → TBX11K on ResNet-50.

The 15 rotating-fold CV runs are **done**, and so are all three Kaggle detector runs. ⚠ K1's
`byolvindr` classifier arm **never ran** (bad weights path, bailed at 40 s), so only its
ImageNet control exists.
Queued work and exact commands: [docs/handoff_2026-08-06.md](handoff_2026-08-06.md).

### 🔑🔑🔑 The result the study rests on (2026-08-07)

**On the same external images, in the same task, the detector works and the classifier does
not.** Shenzhen TB-vs-normal: the image-level classifier scores **0.523 against a 0.511
baseline (chance)**; the detector used as a gate scores **AUROC 0.9553**. It holds across all
three external sources (0.949–0.959 pooled) and all three checkpoints, and the top-1 box lands
on the radiologist's stated side **90–94% of the time** against a 68.6% baseline (p ≤ 2.3e-07).

🔑 **The mechanism is which task exposes the confound.** The detector trains positives-only, so
it never saw a negative carrying a label and there was no cross-folder contrast to exploit. The
classifier could exploit it and did. Full section below.

⚠ **TB-vs-NORMAL only** — the easy contrast. TB-vs-other-pathology remains untested and is not
testable with any free dataset.

**Best single-class cell: `sc_byolvindr_mm_w500_kornia`, lesion mAP50 0.871** on the sealed 360.
⚠ It is the top of 8 single-seed cells spanning 0.796–0.871 and was picked *by* that number, so
it is an optimistically biased estimate — quote all eight. Kornia itself is a measured **null**
(+0.013, under the ±0.025 bar; +1 lesion found out of 179 at unlimited budget).

**Full pipeline (detector + crop classifier), sealed 360, the literature-comparable board:**
**Active mAP50 0.786 · Obsolete 0.387 · mean 0.587** (`cs_do0.5`, val-selected 2026-08-07),
against all-Active inheritance 0.770/0.000 and a perfect-classifier oracle of 0.864/0.704.
⚠ The 22-cell classifier sweep behind that number is a **measured null** — its argmax did not
reach what noise alone predicts from 19 draws. Both recipe axes, detector and classifier, are
now closed on the same finding: it is a DATA problem.

## 🔑 Rotating-fold CV closed the init axis — and retired the sealed +0.058

15/15 folds, k=5 rotating disjoint test folds over all 799 positives, each tested exactly once,
stratified by {active, obsolete, both}. `python conclusion/collect_cv.py` →
[conclusion/cv_results.md](../conclusion/cv_results.md).

| config | folds | mean lesion mAP50 | vs cocoinit, paired | folds favouring |
|---|---|---|---|---|
| `cocoinit` | 5 | 0.7976 ± 0.0129 | — | — |
| `byolvindr` | 5 | 0.7877 ± 0.0320 | −0.0100 ± 0.0278 | 2/5 |
| `cocovindr` | 5 | 0.7873 ± 0.0157 | **−0.0104 ± 0.0099** | **1/5** |

Every mAP50 contrast sits under the ±0.025 bar. The sealed split had cocovindr beating cocoinit
by **+0.058**, and across five disjoint folds it is *slightly negative with 4/5 folds pointing
the other way*. ~~The +0.058~~ — **retracted: it was split luck.** Read the sign-agreement
column, not the mean: a real effect points the same way every fold.

### ⚠ But mAP50 is not the objective — and on RECALL the ordering inverts

The detector is a lesion finder and its objective is **recall**; mAP50 is a P–R AUC, so a config
can move it by ranking better without finding one extra lesion. Reading the same 15 runs on
recall reverses the picture:

| config | mAP50 | recall | precision |
|---|---|---|---|
| `cocoinit` | **0.7976** ± 0.0129 | 0.7144 ± 0.0189 | 0.8427 |
| `cocovindr` | 0.7873 ± 0.0157 | 0.7420 ± 0.0234 | 0.8029 |
| `byolvindr` | 0.7877 ± 0.0320 | **0.7695** ± 0.0280 | 0.7629 |

| contrast | mean Δ recall | folds favouring |
|---|---|---|
| `byolvindr` − `cocoinit` | **+0.0551 ± 0.0284** | **5/5** |
| `cocovindr` − `cocoinit` | +0.0276 ± 0.0223 | **5/5** |
| `cocovindr` − `byolvindr` | −0.0275 ± 0.0187 | 0/5 |

### ✅ RESOLVED — the recall gap was CALIBRATION. It found nothing extra.

`cv_recall_ceiling.py`, pooled over the 5 folds: **all 799 positives, 1,211 boxes**, coverage by
ANY prediction at IoU≥0.5 with **confidence ignored**, so calibration cannot touch it.

| config | top-1 | top-2 | top-3 | top-5 | top-10 | top-20 | all |
|---|---|---|---|---|---|---|---|
| `cocoinit` | 0.541 | 0.776 | 0.837 | 0.896 | 0.937 | 0.957 | 0.983 |
| `cocovindr` | 0.545 | 0.783 | 0.841 | 0.885 | 0.926 | 0.953 | 0.982 |
| `byolvindr` | 0.539 | 0.783 | 0.835 | 0.892 | 0.937 | 0.960 | 0.983 |

Every config is within **±0.011 at every budget** and the signs flip column to column.
byolvindr's +0.055 recall advantage was its max-F1 point sitting lower on the confidence axis —
**it does not find one extra lesion.** The init axis is closed on the *objective*, not just on
the AUC.

🔑🔑 **Methodological lesson, and it nearly cost us a false positive: 5/5 sign agreement on a
calibration-dependent metric is not evidence.** The signs agreed *because* the precision/recall
trade-off is systematic — byolvindr is uniformly less confident — not because anything was
being found. Sign agreement only means something on a metric the confound cannot move.

**Pooled small-lesion recall across all 5 folds** — the recall wall, and it is flat across the
whole init axis:

| config | small | medium | large |
|---|---|---|---|
| `cocoinit` | 15/49 = **0.306** | 362/498 = 0.727 | 612/664 = 0.922 |
| `cocovindr` | 14/49 = **0.286** | 362/498 = 0.727 | 599/664 = 0.902 |
| `byolvindr` | 14/49 = **0.286** | 382/498 = 0.767 | 623/664 = 0.938 |

⚠ Fold test sets are positives-only, so screening/false-alarm rows are zero by construction —
those exist only on the sealed 360. Three scoreboards are live and none are comparable:
sealed-360 `lesion` (179 boxes) · CV folds `lesion` (799 positives) · the old Active board (142).

## 🔑🔑 The stage-1 classifier scored 1.000 — and it was reading provenance

`cls_imagenet_control` (2026-08-06) returned AUROC **1.000** tb-vs-sick on the sealed test
set, **1.000** tb-vs-healthy, and a gate rejecting **100% of healthy and 100% of sick at 100%
sensitivity**. TB-vs-other-pathology is the hard contrast; nothing separates it perfectly. We
audited it instead of banking it.

`conclusion/shortcut_probe.py` fits a logistic regression to deliberately **anatomy-free**
features — the mean/std of four 40×40 **background corner patches**, and the global intensity
histogram, which has no spatial information and so cannot represent a lesion:

| contrast | kind | n | corners | histogram | thorax |
|---|---|---|---|---|---|
| TBX11K `tb/` vs `sick/` | cross-folder | 800 | **0.815** | 0.896 | 0.856 |
| TBX11K `tb/` vs `health/` | cross-folder | 800 | **0.806** | 0.940 | 0.891 |
| Shenzhen TB vs normal | within-source | 327 | 0.706 | 0.822 | 0.754 |
| Montgomery TB vs normal | within-source | 73 | 0.704 | 0.616 | 0.497 |
| da+db TB vs normal | within-source | 72 | 0.746 | 0.537 | 0.593 |

**Eight numbers from the black background outside the patient give AUROC 0.82 on tb-vs-sick.**
In TBX11K the label *is* the folder (`tb/` / `sick/` / `health/`), so any folder-level
acquisition difference is perfectly confounded with it. Two corroborating tells sit in the
training log itself: `active_vs_obsolete` is only **0.843** — the one contrast where both
classes live inside the *same* folder, so the shortcut is unavailable — and healthy-vs-sick,
a genuinely hard clinical task, comes nearly free at 98% 4-way accuracy.

🔑 **Lung masking is not the fix.** The `thorax` column is the same histogram restricted to
pixels *inside* the patient — exactly what a lung mask keeps — and on TBX11K the cue barely
weakens (0.896 → 0.856). The signature is a global intensity/normalisation difference
pervading the image, not a border artifact that can be cropped. (The external sets behave the
opposite way: their whole-image cue mostly lives outside the thorax, and Montgomery falls to
**chance, 0.497**, once you look inside.)

### ✅ CONFIRMED — the same checkpoint collapses to chance on external sources

`cls_external_eval.py`, same weights, on `imgs/extra/` where TB and normal share a source:

| set | n | accuracy | majority baseline | sens(TB) | spec |
|---|---|---|---|---|---|
| TBX11K sealed (TB vs not) | 361 | **100.0%** | 66.5% | 100.0% | 100.0% |
| Shenzhen | 327 | **52.3%** | 51.1% | 100.0% | **2.5%** |
| Montgomery | 73 | 68.5% | 57.5% | 54.8% | 78.6% |
| da+db | 72 | 87.5% | 69.4% | 59.1% | 100.0% |
| **external pooled** | 472 | **60.2%** | 53.4% | 89.5% | 34.5% |

**On Shenzhen — the largest external source — it is at chance** (52.3% vs a 51.1% baseline).

The per-source prediction breakdown is the smoking gun. It does not degrade gracefully; it
**shifts wholesale per source**:

- **Shenzhen:** 323 of 327 images called `active` — *including 156 of 160 normals.*
- **da+db:** all 50 normals called `sick_non_tb`, zero called `active`.
- **`healthy` was predicted ZERO times across all 472 external images**, and `obsolete` zero
  times — while in-domain it got healthy **120/120**.

That is a decision driven by a source-level offset, not by pathology: each dataset lands at a
different point on the model's axis and the whole source moves with it.

⚠ **Correcting the in-domain read too.** Obsolete recall is **9.5% (2/21)** — 19 of 21 obsolete
images are called `active`. So the `active_vs_obsolete` 84.3% is barely above the
**82.6% you get by answering "active" every time** (+2 images). On the one contrast where
provenance cannot help, the model learned **nothing**. That is the in-domain result and the
external result agreeing.

### ⛔ No preprocessing fixes it — lung masking and CLAHE both measured

| preprocessing (TBX11K tb/ vs sick/) | corners | histogram | thorax |
|---|---|---|---|
| raw | 0.811 | 0.899 | 0.882 |
| CLAHE | 0.803 | **0.946** | 0.856 |
| global histeq | 0.776 | 0.828 | 0.790 |
| per-image z-score | 0.819 | 0.774 | 0.782 |

**CLAHE makes the histogram cue worse (0.899 → 0.946)** and barely touches corners — because
the corner signal is **geometry, not brightness**: 18.3% of healthy images have all-black
corners versus 0.1% of sick ones, and no intensity transform changes that.

Stacking the mitigations does not rescue it either. Discarding corners entirely, restricting to
inside the thorax, *and* removing mean and variance:

| inside thorax only | AUROC |
|---|---|
| raw | 0.882 |
| z-scored (mean+variance removed) | 0.811 |
| CLAHE + z-scored | **0.794** |
| quantile shape only | 0.814 |

The best combination takes 0.899 → **0.79**. The distributional *shape* inside the lungs still
carries the folder. **The shortcut is baked into the image statistics and preprocessing cannot
remove it.**

⚠ **Scope: the detector arm is NOT invalidated.** It trains positives-only and its mAP50 is
scored on TB positives only, so the folder artifact cannot inflate it. The **screening /
false-alarm rows are exposed**, since they involve the negatives — including the "BN fix moved
specificity by 8.3 points" result.

## 🔑🔑🔑 THE HEADLINE — the detector transfers where the classifier collapses (2026-08-07)

The section above says image-level TB classification on TBX11K is confounded. This one is the
other half, and it is the result the project actually rests on: **on the same external images,
in the same task, the detector works and the classifier does not — and there is a mechanism,
not just a correlation.**

`source_code/torchvision/external_localize.py`, one inference pass over `imgs/extra/` (472 images,
verified disjoint from the frozen split). Image-level score = **max box confidence**. TB and
normal share an acquisition pipeline inside each source, so provenance cannot carry the label.

| | Shenzhen TB vs normal (n=327) |
|---|---|
| image-level classifier (`cls_external_eval`) | **0.523** accuracy vs 0.511 baseline — **chance** |
| detector-as-gate (`sc_byolvindr_mm_w500_kornia`) | **0.9553** AUROC — **works** |

🔑🔑 **THE MECHANISM: the detector never had access to the shortcut.** It trains
positives-only, so it never saw a negative *carrying a label*. There was no cross-folder
contrast in its objective for gradient descent to exploit. The classifier trained across
`tb/`, `sick/` and `health/`, could exploit it, and did. This is not "detectors are more
robust" — it is a statement about which task exposes the confound.

**It holds across every source and every checkpoint** (AUROC, TB vs that source's own normals):

| model | shenzhen (327) | montgomery (73) | da+db (72) | pooled (472) |
|---|---|---|---|---|
| `sc_byolvindr_mm_w500_kornia` | 0.9553 | 0.9485 | 0.9591 | 0.9507 |
| `sc_byolvindr_mm_w500` | 0.9554 | 0.9501 | 0.9718 | 0.9518 |
| `sc_cocovindr_mm_w500` | 0.9631 | 0.9063 | 0.9836 | 0.9477 |

### The cost of crossing domains — 3.6 points, not everything

| model | TBX11K tb-vs-healthy (confounded) | Shenzhen (clean) | gap |
|---|---|---|---|
| `..._kornia` | 0.9915 | 0.9553 | **+0.036** |
| `..._mm_w500` | 0.9920 | 0.9554 | +0.037 |
| `sc_cocovindr_mm_w500` | 0.9936 | 0.9631 | +0.031 |

⚠ TBX11K-healthy and Shenzhen-normal are different populations, so this **bounds** the
provenance inflation rather than measuring it. But the contrast with the classifier — which
went 1.000 → chance on the same move — is the point.

### It localises, not just fires (Shenzhen, weak supervision from the notes)

Shenzhen's clinical readings name a side ("PTB in the right upper field"). 102 of 167 notes
give an unambiguous one (53 bilateral and 12 self-contradictory excluded). Does the **top-1**
box land there?

| model | accuracy | majority baseline | detector side-bias | binomial p |
|---|---|---|---|---|
| `..._kornia` | **0.9020** (92/102) | 0.6863 | 0.582 | 2.3e-07 |
| `..._mm_w500` | **0.9020** (92/102) | 0.6863 | 0.605 | 2.3e-07 |
| `sc_cocovindr_mm_w500` | **0.9412** (96/102) | 0.6863 | 0.573 | 3.0e-10 |

⚠⚠ **The baseline is 0.686, not 0.5** — 70 of the 102 cases expect image-left, so a detector
that always fires left scores 68.6% having learned nothing. The p-values are against the
majority rate. The **side-bias column is the check that this did not happen**: at 0.57–0.61 the
models track the case; a degenerate one would read 1.000. Validated against synthetic
detectors before the real run — an oracle scores 1.000 (p=2e-17), an always-left one scores
exactly 0.6863 (p=0.55, correctly not significant).

⚠⚠ **Patient RIGHT == image LEFT.** A CXR is displayed as if facing the patient. Getting this
backwards turns a working detector into an apparently anti-correlated one; it is asserted in
code (`clinical_text.assert_laterality_convention`), not commented.

cocovindr's 0.9412 vs 0.9020 is **4 images out of 102, about one standard error** — not a
difference, and consistent with the closed init axis everywhere else in this file.

### ⚠ Scope — state this plainly in any write-up

- **TB vs NORMAL only.** This is the easy contrast. **TB vs other pathology is untested**, it
  is the clinically hard one, and no free dataset can test it (no source carries TB *and*
  sick-non-TB — verified against `docs/data_research_report.md`).
- These are **TBX11K's own 512² bundle** of Shenzhen/Montgomery, so they share TBX11K's
  downsampling. Within a source that does not break the gate result (TB and normal got
  identical treatment), but it means this tests transfer to a new **population and scanner**,
  not to a new **preprocessing**. The full-resolution NLM originals would close that.
- Laterality is **coarse** — it confirms the correct lung half, not precise localisation. And
  the notes name the *most prominent* finding, so a top-1 box on a different real lesion is
  scored as an error. The number is therefore a floor.

## The single-class arm — `retinanet_sc_*` (2026-08-05 → 06)

⚠⚠ **A SEPARATE SCOREBOARD.** `--single-class` merges Active + Obsolete into one "Lesion"
class. These runs report under the key **`lesion`** and are scored on **179 merged GT boxes**,
not the 142-box Active number. **Never put an `sc_` cell on the Active board.**

Sealed 360, COCO convention, batch 8 / accum 2 (eff 16), `--freeze-bn --bn-recalib 50`:

| run | init chain | aug | warmup | lesion mAP50 | mAP50-95 | loc IoU | best/ran |
|---|---|---|---|---|---|---|---|
| `sc_cocovindr_s0` | COCO→VinDr | geo | 35 | **0.8543** | 0.3617 | 0.725 | 72/102 |
| `sc_byolvindr_s0` | COCO→BYOL→VinDr | geo | 35 | 0.8454 | 0.3895 | 0.741 | 30/60 |
| `sc_byol_s0` | COCO→BYOL | geo | 35 | 0.8375 | 0.3586 | 0.722 | 90/120 |
| `sc_cocoinit_mosaicmix_w500_s0` | COCO | mosaic_mixup | **500** | 0.8264 | 0.3969 | 0.750 | 105/120 |
| `sc_cocoinit_mosaic_s0` | COCO | mosaic | 35 | 0.8255 | 0.3820 | 0.747 | 113/120 |
| `sc_cocoinit_s0` | COCO | geo | 35 | 0.7965 | 0.3689 | 0.739 | 58/88 |

Range 0.058 across six single-seed cells, against ~0.046 expected from noise alone at N=6 —
i.e. **the same flat band the 2-class arm produced.** ~~The three CXR-pretrained chains sitting
above both COCO-only geo cells looked like a real ordering (1-in-20 by chance)~~ — **retracted
2026-08-06 by the CV below, which reverses the sign.** Localisation is flat throughout
(0.72–0.75), as it has been on every arm: box quality was never the bottleneck.

### 🔑🔑 Stage 3 was dropped — the co-occurrence measurement

Counted from the COCO JSON, not assumed:

| | Active only | Obsolete only | **both** |
|---|---|---|---|
| dataset-wide (799) | 630 | 139 | **30** (3.8%) |
| sealed test (121) | 95 | 21 | **5** (4.1%) |

Only **11 of 179 test boxes (6%)** live in mixed images — 6 Active, 5 Obsolete. So if an
image-level classifier assigns one label per image and every box inherits it, calling all 5
mixed images "Active" loses **0 Active boxes** and mislabels 5 Obsolete ones. **On the Active
board, label inheritance costs nothing**, which is what retires the third stage.

⚠ **Stage 3 had two jobs and only one is dead.** *Labelling* (Active vs Obsolete) is genuinely
unnecessary. *Rescoring* is not — see the recall ceiling immediately below. The write-up must
say which job was dropped.

### 🔑🔑 Stage 3 came back as a CROP classifier — and Obsolete stopped being 0.000 (2026-08-07)

Dropping stage 3 assumed a *perfect* classifier, under which per-image inheritance costs
nothing. With a real one the calculus changes: per-image inheritance emits **one hard label per
image**, so Obsolete AP is **0.000 by construction** whenever the argmax is never Obsolete.

**Why a crop classifier can work where the image-level one could not:** Active and Obsolete
lesions both live inside `tb/`, so the provenance signature is *constant* across this task and
carries zero information. It is the one image-level contrast in TBX11K that is not confounded
(and it is why `active_vs_obsolete` was only 0.843 while everything else came free).

`crop_classifier.py` — ResNet-50 off the BYOL→VinDr trunk, 851 train crops (684 Active / 167
Obsolete), crops padded by `max(12px, 0.15 × longest side)` for context, boxes jittered to
imitate detector output, **balanced sampling with an identical augmentation policy on both
classes**. Best val AUROC **0.7932 @ ep19**.

🔑🔑 **Fusion must be SOFT, and the training prior must be UNDONE.** Each box emits *both*
`(Active, s·P(A))` and `(Obsolete, s·P(O))` — AP integrates over confidence, so a hard label
throws away exactly the signal it rewards. And balanced sampling leaves the classifier's output
prior at 50/50 when the truth is 80/20, inflating `P(Obsolete)` ~4× on every box:

    z' = z / T + log(pi_O / pi_A)        # z = log-odds of Obsolete

⚠ **The first fusion skipped that correction and read as "the classifier trades Obsolete for
Active"** — Active fell 0.770 → 0.738. That was a calibration bug, not a real trade-off.

`(prior, T)` selected on **VAL** (`fuse_sweep.py --val-fused`); test read once at the chosen
setting. Val picked `corrected, T=8.0`.

| | Active (142) | Obsolete (37) | mean |
|---|---|---|---|
| all-Active inheritance | 0.770 | **0.000** | 0.385 |
| raw fusion, no prior correction ⚠ the bug | 0.738 | 0.224 | 0.481 |
| **crop classifier, val-selected** | **0.794** | **0.363** | **0.578** |
| ORACLE — perfect classifier | 0.864 | 0.704 | 0.784 |

**Active goes UP as well as Obsolete**, which is not obvious: under all-Active every box over an
Obsolete lesion is an Active false positive, and down-weighting those removes them. So it is not
a trade — it captures ~52% of the oracle's Obsolete and ~26% of its Active headroom.

⚠ The val surface is nearly flat (0.503–0.507 across T=5–15 and both prior settings), so **T is
weakly determined** — but test is correspondingly insensitive (mean 0.569–0.578), so the result
is robust to the choice rather than balanced on it.
⚠ The classifier overfits hard: train loss reaches 0.065, and Obsolete recall *decays* over
training (0.800 at ep1 → 0.343 at the selected ep19) while Active recall climbs to 0.959.
Balanced sampling fixes the gradient balance, not the fact that there are only 167 unique
Obsolete crops. ~~Fewer epochs / more frozen trunk is the obvious unspent retry.~~ — **spent
2026-08-07, and it is a null. See the sweep immediately below.**

### 🔑🔑 The 22-cell crop-classifier sweep — a NULL, measured against its own noise floor

`source_code/torchvision/crop_sweep.py`, 22 cells, 137 min on the 3050. Every cell is trained, fused
and scored on **VAL only**; the sealed set was read once, for the val-selected winner. The
script has no `--test` flag, by construction.

**The noise floor was measured first, and it is large.** Three seeds of the *identical*
baseline config:

| | seed 0 | seed 1 | seed 2 | mean | σ | range |
|---|---|---|---|---|---|---|
| val mean mAP50 | 0.5308 | 0.4963 | 0.4944 | 0.5071 | **0.0205** | **0.0364** |

Against that bar the other 19 cells — freeze depth (`--trainable-layers` 4/3/2/1), schedule
(15/25 ep), weight decay (1e-2/5e-2), dropout (0.3/0.5), label smoothing 0.1, photometric
jitter (0.1/0.2), no-rot90, init (cocovindr / bare BYOL / random) and two a-priori
regularisation stacks — produced **nothing**:

| | val mean mAP50 |
|---|---|
| **Expected max of 19 draws under PURE NOISE** (Blom, σ=0.0205) | **0.5449** |
| **Actual argmax of the ladder** (`do0.5`) | **0.5388** |

🔑🔑 **The best cell in the sweep did not even reach what noise alone would produce from 19
draws.** That is stronger than "no cell cleared the bar" — it says there is no gradient in this
space to climb. `do0.5` sits at z=+1.55; the baseline's own seed 0 sits at z=+1.15.

**One cell escapes the noise, and it is the useful one:** `random` init at **0.4503, z=−2.78**,
while `cocovindr` (0.5170), `byolvindr` (0.5071) and bare `byol` (0.5075) are mutually
indistinguishable. 🔑 **Pretraining matters; *which* pretraining does not** — the same shape as
the detector arm's closed init axis, but this is the first place on the project where
pretrained-vs-random is measurably worth something (+0.057 val mean).

⚠ **`rot90` is load-bearing as a regulariser yet does not move the metric.** Without it train
loss collapses to **0.0023** (vs 0.0597) and val AUROC peaks at epoch 2 — a dramatic
overfitting change from removing 90° turns, which are anatomically meaningless on a CXR. But
`norot90` lands at z=−0.95, a tie. An observation, not a result.

**Test read — the val-selected winner, read once.** `cs_do0.5`, val picked `none (as-run),
T=5.0`:

| | Active (142) | Obsolete (37) | mean |
|---|---|---|---|
| previous `crop_cls_byolvindr_s0` | 0.794 | 0.363 | 0.578 |
| **`cs_do0.5` — the deliverable** | **0.786** | **0.387** | **0.587** |

Mean +0.008, Active **−0.007**, Obsolete +0.024, against σ=0.021. **A tie**, and Active moved
the wrong way. ⚠ Two test reads of the same system now exist. Each was val-selected once, which
is legitimate, but **picking the better of the two would be selection across the pair.** The
protocol answer is the sweep winner.

⚠ A refinement of the "undo the prior" finding above, not a retraction: the val (prior, T)
surface is nearly flat (0.487–0.539 across all 14 settings) and `none, T=5.0` ties
`corrected, T=8.0` at 0.539 exactly. **The prior shift and the temperature are largely
redundant — both just soften an over-confident classifier.** The original bug was fusing
*hard*, at T=1.

🔑🔑 **What this closes.** Every anti-overfitting lever was pulled — down to 15.0M trainable
parameters, dropout 0.5, wd 5e-2, 15 epochs, photometric aug — and none moved it. **You cannot
regularise your way out of 167 unique Obsolete crops.** The recipe axis on the classifier is now
closed exactly as init/freeze/aug closed on the detector, and for the same reason: it is a DATA
problem. The 0.587 → 0.784 oracle gap is labelling capacity, not hyperparameters.

### 🔑🔑 The recall ceiling — the AP gap is RANKING, not FINDING

Fraction of the 179 GT boxes covered by ANY predicted box at IoU≥0.5, **confidence ignored**,
against the per-image box budget. Free: computed on CPU from the cached
`ap_compare_sc/preds/*.json`.

| run | top-1 | top-2 | top-3 | top-5 | top-10 | top-20 |
|---|---|---|---|---|---|---|
| sc_cocovindr | 0.599 | 0.859 | 0.901 | 0.951 | 0.958 | 0.965 |
| sc_byolvindr | 0.585 | 0.852 | 0.887 | 0.965 | 0.965 | 0.979 |
| sc_byol | 0.592 | 0.831 | 0.894 | 0.944 | 0.958 | 0.979 |
| sc_cocoinit_mosaic | 0.585 | 0.824 | 0.866 | 0.915 | 0.951 | 0.965 |
| sc_cocoinit | 0.578 | 0.810 | 0.859 | 0.915 | 0.951 | 0.979 |

1. **Coverage does not discriminate the configs.** All five within ~0.05 at every budget, and
   the ordering shuffles column to column. Whatever separates them on mAP50 is *ranking*, not
   *finding* — an independent confirmation that the init axis is closed, from a statistic that
   does not depend on confidence calibration at all.
2. 🔑 **At 5 boxes/image the detector already covers ~94% of lesions while headline mAP50 is
   ~0.83.** The entire remaining gap is ranking and confidence. The lesions are being found and
   then buried. **That is the case for a rescorer, and the case against more init ablations.**

⚠ The mAP50 *inside* that cache (0.35–0.38) is the full 361-image blackbox **uncapped at 100
preds/img** — negatives flood precision. It is NOT the headline. Only `recall_ceiling` is
scope-free, because it only ever looks at GT boxes.

### The rotating-fold CV — the sealed-split ordering does not reproduce

`retinanet.py --fold i --k 5` (wired 2026-08-06) runs one outer fold of the stratified k-way
partition of all 799 positives from `source_code/common/kfold.py`. Across the k runs **every positive
is tested exactly once**, so the test set is 799 images rather than the sealed 121. The seam was
free: `kfold.fold_eval_inputs()` already returned a split-shaped dict.

`python conclusion/collect_cv.py` → `conclusion/cv_results.{md,json}`. It reports **paired
per-fold deltas and sign agreement**, because every config runs the same folds and pairing
cancels "this fold is hard", which is the dominant term in the unpaired spread.

⚠⚠ **Early read, folds 0–1 only — and it contradicts the sealed split:**

| contrast | mean Δ | folds favouring | per fold |
|---|---|---|---|
| cocovindr − cocoinit | **−0.0123 ± 0.0042** | **0/2** | −0.015, −0.009 |

Sealed said cocovindr beat cocoinit by **+0.058**. The CV reverses the sign, consistently on
both folds so far. n=2 and |Δ| is under the ±0.025 bar, so nothing is settled — but **the
+0.058 is not reproducing, and it should never be quoted without this caveat.** It looks like a
lucky split, which is exactly what rotating test folds exist to expose.

⚠ Fold test sets are **positives-only**, so screening / false-alarm rows are zero by
construction, not by merit — those exist only on the sealed 360. **Three non-comparable
scoreboards are now live:** sealed-360 `lesion` (179 boxes) · CV folds `lesion` (799 positives)
· the old Active board (142 boxes).

### 🔑 HEADLINE — the initialization axis is CLOSED

Sealed-360 Active mAP50, COCO convention, rung 3 (torchvision default), aug=geo:

| chain | Active mAP50 |
|---|---|
| COCO→TBX `retinanet_cocoinit_recal_s0` | 0.7580 |
| BYOL→TBX `retinanet_byol_s0_fixed` | 0.7475 |
| COCO→VinDr→TBX `retinanet_cocovindr_matched_s0` | 0.7611 |
| BYOL→VinDr→TBX `retinanet_byolvindr_matched_s0` / `_s1` | 0.7726 / 0.7471 → **mean 0.7598** |

**0.754 ± 0.013.** Four pretraining chains — natural-image supervised, in-domain SSL, in-domain
supervised detection, and both stacked — are indistinguishable. Δ(BYOL − COCO) = **−0.0013** at
the VinDr rung and **−0.0105** at rung 3. Both zero.

🔑 **Initialization is not the bottleneck on this arm.** Whatever caps us at ~0.755 is not what
the trunk was pretrained on. Remaining levers: **data, augmentation, architecture.** Don't spend
more compute on pretraining chains.

⚠ **Do not quote 0.7726 as a result** — it is seed 0 of a pair whose seed 1 is 0.7471.

### 🔑🔑 THE FREEZE LADDER CLOSES THE SECOND AXIS (2026-08-04)

BYOL→TBX, all six rungs, fresh names, everything else matched (`--freeze-bn --bn-recalib 50`,
rung-3 recipe). **The question it was asked: at which depth is the BYOL signal worth carrying
forward? The answer is NONE.**

| rung | body trainable | Active mAP50 | vs plateau |
|---|---|---|---|
| 0 (trunk FROZEN) | 0 | 0.6857 | **−0.0721** |
| 1 (layer4 only) | 14,942,208 | 0.7218 | **−0.0360** |
| 2 | 22,020,096 | 0.7370 | −0.0208 |
| 3 (default) | 23,232,512 | 0.7557 | −0.0021 |
| 4 | 23,445,504 | 0.7710 | +0.0132 |
| 5 (freeze=none) | 23,454,912 | 0.7466 | −0.0112 |

**Read the shape, and the shape is monotone 0→4** (four consecutive rises, range 0.0853 against
the ~0.046 a six-rung sweep produces from noise alone). **AP increases with how much of the BYOL
trunk the fine-tune is allowed to OVERWRITE. There is no interior optimum.** If BYOL's features
were worth keeping, freezing some of them would win somewhere. It never does.

⚠ **The top is a PLATEAU, not a winner.** Rungs 3/4/5 = 0.7557 / 0.7710 / 0.7466, mean **0.7578**,
spread 0.0244 ≈ exactly the noise bar. **Do not crown rung 4.** It is one seed, +0.0132 over the
plateau mean — precisely the argmax trap this sweep was designed not to fall into. Only rungs 0
and 1 are genuinely below the band; rung 2 sits on the bar and is unreadable.

🔑 **And the ladder found no new ceiling.** Pooling every rung-3-or-above cell on the board —
four pretraining chains × three freeze depths, **n=8** — gives **mean 0.7574, sd 0.0104, range
[0.7466, 0.7726]**. Eight configurations spanning the entire initialization-and-freezing space sit
inside one ±0.01 band. **Both axes are now closed by measurement.** What caps this arm at ~0.757
is neither what the trunk saw in pretraining nor how much of it we protect.

✅ **The rung-0 research finding is now REPLICATED.** A second, independent BYOL rung-0 run
(`retinanet_byol_ladder_tl0_s0`, 90 epochs, best ep 60) landed on **0.6857** — the same headline as
`retinanet_byol_tl0_s0` (102 epochs, best ep 72). vs the matched COCO control 0.5882 that is
**+0.0975, twice.** ⚠ The two runs are genuinely independent (different epochs, best epoch, best
val, AP50-95, precision *and* recall); only the AP50 collides, because AP50 on 177 GT boxes is a
lumpy statistic. It is a coincidence, **not** determinism — the torchvision arm never calls
`seed_everything` (that is the YOLO path only), so nothing here is seeded.

~~"BYOL→VinDr beats COCO→VinDr by +0.0115 and 0.7726 is the new best model"~~ — **retracted
2026-08-03 by seed 1.** The difference was inside the bar when measured, and the second seed
erased it. Third time on this project a sub-bar single-seed difference failed to survive a seed.

### 🔑🔑 MOSAIC/MIXUP CLOSES THE THIRD AXIS (2026-08-04)

The one untested lever on this arm, and the first augmentation ablation ever run here. Both runs
match `retinanet_cocoinit_recal_s0` on **every** knob except `--aug` (COCO init, rung 3,
`--freeze-bn --bn-recalib 50`, batch 2, accum 8, lr 0.01, 120/patience 30).

| aug | Active mAP50 | vs control | mAP50-95 | P | R | best val | best ep | epochs |
|---|---|---|---|---|---|---|---|---|
| `geo` (control) | **0.7580** | — | 0.3517 | 0.706 | 0.810 | 0.7794 | 75 | 105 |
| `mosaic` | 0.7527 | **−0.0053** | 0.3580 | 0.778 | 0.739 | 0.7743 | 72 | 102 |
| `mosaic_mixup` | 0.7487 | **−0.0093** | 0.3429 | 0.742 | 0.789 | 0.7768 | 89 | 119 |

**Clean negative.** Both deltas are negative and inside σ≈0.010, an order below the ±0.025 bar.
⚠ **The YOLO prior did NOT replicate:** there mosaic_mixup beat geo by **+0.052** in COCO units
(0.734 vs 0.682) — ~2× the bar, so a real effect would have been visible at one seed. It isn't.
That prior was earned on a different architecture with Ultralytics' fused warp and `close_mosaic`;
it does not carry to RetinaNet here.

**What DID move is the operating point, not the ranking.** `mosaic` trades recall for precision
(P 0.706→0.778, R 0.810→0.739); `mosaic_mixup` sits between. Localisation is untouched (active
IoU 0.739 / 0.736 / 0.733). Both fire more boxes (avg preds/img on TB at conf 0.25: 2.99 → 3.74).
⚠ Recall-by-lesion-size and the screening rows both look *better* under mosaic (medium 0.667 →
0.764/0.778, large 0.857 → 0.886/0.943) — **those are fixed-conf counts, i.e. the noise trap.**
Conf-integrated AP, the metric that is not fooled by a threshold shift, did not move.

✅ **The accumulation fix is confirmed in production, and it was the whole crash story.** Both runs
recorded `nan_batches_skipped: 0`, `empty_accum_groups: 0`, `grad_clipped_steps: 0`,
`bn_recalib_images: 200`. No escalation to `GRAD_CLIP_NORM` or `--lr 0.005` was needed.
✅ **The "barely learning" symptom is GONE** — val 0.7743 / 0.7768 against the control's 0.7794,
over 102 and 119 epochs. It was a downstream symptom of the doubled step, not of mosaic.
🔑 Which also retires the **`close_mosaic`** worry: training on p=1.0 mosaic while val/test are
plain full CXRs did **not** prevent convergence. It may still cost a few thousandths, but at this
effect size it is not worth an epoch-aware `Dataset`.

🔑🔑 **THREE AXES, ONE BAND.** Pooling every rung-3-or-above cell — 4 pretraining chains × 3 freeze
depths × 3 augmentations, **n=10** — gives **mean 0.7561, sd 0.0096, range [0.7466, 0.7726]**.
Adding the two mosaic cells barely moved the n=8 figure (0.7574 / 0.0104). **Initialization,
freeze depth and augmentation are all closed by measurement.** Nothing in the recipe moves this
arm off ~0.756. The remaining hypothesis is the one the YOLO arm died on too: **559 training
images is the wall** — it is a data problem, not a recipe problem.

### 🔑🔑 THE SCREENING AXIS — RetinaNet wins BOTH, and AP was hiding the BN damage (2026-08-04)

`ap_compare_screen_v2`, 361 sealed images, every model at ITS OWN threshold (confidence is not a
shared unit across architectures, so a fixed conf compares models at different sensitivities).

| model | AP50 | spec @0.90 sens | sick FA | AUROC vs sick |
|---|---|---|---|---|
| **`rn_cocoinit`** (`retinanet_cocoinit_recal_s0`) | 0.758 | **0.950** | **0.083** | **0.9599** |
| `rn_mosaicmix` | 0.749 | 0.946 | 0.092 | 0.9432 |
| `rn_byol` | 0.748 | 0.921 | 0.133 | 0.9458 |
| `rn_byolvindr` | **0.773** | 0.917 | 0.150 | 0.9252 |
| `rn_cocovindr` | 0.761 | 0.892 | 0.208 | 0.9285 |
| YOLO geo VinDr | 0.620 | 0.892 | 0.183 | 0.9408 |
| YOLO champion | 0.734 | 0.875 | 0.200 | 0.9338 |
| Faster R-CNN | 0.726 | 0.800 | 0.292 | 0.8959 |

🔑 **`retinanet_cocoinit_recal_s0` is the deliverable model — it beats the YOLO champion on
detection AND on screening, and it is the SIMPLEST config on the board** (COCO init, rung 3,
aug=geo, BN fixed — no BYOL, no VinDr, no mosaic). At 90% sensitivity it holds **95.0%**
specificity, far clear of the WHO TPP 0.70 bar, still 0.904 at 95% sensitivity, and it produces
**less than half** the champion's false alarms on sick-non-TB patients (0.083 vs 0.200) — the
population that actually matters for triage.

~~"RetinaNet detects better but YOLO discriminates better"~~ — **RETRACTED the same day it was
written.** It rested entirely on the BN-defective checkpoint. Same COCO init, same `aug=geo`, the
only difference `--freeze-bn --bn-recalib 50`:

| | BN-defective (0.739) | BN-fixed `rn_cocoinit` | Δ |
|---|---|---|---|
| Active mAP50 | 0.7393 | 0.7580 | +0.019 |
| AUROC vs sick non-TB | 0.9029 | 0.9599 | **+0.057** |
| specificity @0.90 sens | 0.867 | 0.950 | **+0.083** |
| sick FA @0.90 sens | 0.242 | 0.083 | **2.9× fewer** |

🔑🔑 **THE BN FIX MOVED AP BY LESS THAN THE NOISE BAR AND MOVED SCREENING SPECIFICITY BY 8.3
POINTS.** AP was hiding almost all of the damage. Generalise it: **on this arm AP is a weak proxy
for deployability — a defect can be invisible in AP and severe in the screening metric.** This
retroactively justifies the whole BN investigation, which on AP alone looked like +0.019 for a lot
of work.

⚠ **HYPOTHESIS, NOT A FINDING — AP and screening rank in OPPOSITE directions.** Spearman
**ρ = −0.7** (n=5) between Active mAP50 and TB-vs-sick AUROC across the current RetinaNet cells;
**both VinDr chains are bottom-2 on screening while being top-2 on AP.** Plausible mechanism: VinDr
is 14-class *general thoracic abnormality* detection, so pretraining on it teaches "fire on any
lung abnormality" — a good prior for localising a lesion, exactly the wrong one for deciding the
lesion is TB rather than something else. ⛔ **n=1 per cell and there is NO noise estimate for AUROC
at all.** The decisive cheap test is two replicate pairs from checkpoints that already exist
(`byolvindr_matched_s0/s1`, and `byol_s0_fixed` vs `byol_ladder_tl3_s0`): score both pairs
through `ap_compare.py --full-blackbox` and read the within-pair |Δ AUROC|. **Decide how to read
it BEFORE looking** — |Δ| ≳ 0.03 ⇒ the anti-correlation is noise, drop it; |Δ| ≲ 0.01 ⇒ it is
real and AP was the wrong thing to optimise; in between ⇒ state it as a hypothesis.
⚠ **UNSPENT and now deprioritised** — it belongs to the 2-class screening question, not to the
locked single-class lesion-finder arm. Cheap (~3 min of inference) if it ever matters again.

⚠ **`results/retinanet_s0/best.pt` IS THE 2-EPOCH SMOKE CHECKPOINT** — `config`
reads `epochs_cap: 2, epochs_ran: 2, accum: 1`, file dated 2026-08-01. **The real 0.7393 weights
are permanently GONE**; scoring that file gives AP 0.142 / AUROC 0.635, which is correct for what
is in it. ✅ The model survives ONLY as cached predictions in
`results/ap_compare_screen/preds/retinanet.json` (dated 2026-07-27, before the clobbering) — that
is where the 0.739 / 0.9029 row above comes from, and it is re-analysable with `--from-cache`.

### ⚠ OBSOLETE IS A DEAD CLASS — and it is a CLASSIFICATION failure (2026-08-04)

⚠ **SUPERSEDED as a problem, 2026-08-05/06 — the finding stands, its consequence does not.**
The detector went `--single-class`, so labelling obsolete lesions is no longer its remit; and
the row below is precisely *why* that is safe. It localises obsolete lesions fine (28–33 of 37)
and only mislabels them, so merging the classes loses nothing the detector was doing well.
Active-vs-Obsolete now belongs to the image-level classifier, where the co-occurrence
measurement shows one label per image is enough.

Uniform across **all 11 torchvision runs** — every init, every chain, every freeze depth. Of the
**37** obsolete GT boxes in the sealed test set:

| | range across 11 runs |
|---|---|
| localised at IoU ≥ 0.5 | **28–33 of 37** |
| ...but labelled **Active** | 17–29 of 37 |
| ...correctly labelled **Obsolete** | **0–13 of 37** |
| obsolete mAP50 | **0.160 – 0.271**, never higher |

**The boxes are right. The class head is wrong.** This is not a detection problem and no amount of
localisation work will touch it. The cause is in the split: **167 obsolete training boxes** (19.6%
of 851) to learn a genuinely hard semantic distinction — active vs healed TB.

⚠ **Quote the conf-integrated obsolete mAP50, NOT the confusion-matrix cell.** The "0/37 correct"
at conf ≥ 0.25 swings **0 → 13 across runs whose overall AP is identical** — a textbook instance of
the fixed-conf-counts-are-noise rule. The conclusion is solid; that cell is the unstable way to
state it.

🔑 **This does not undercut the headline.** Our locked metric maps onto the TBX11K paper's
`Only TB` × **Active TB** × `AP^bb_50` cell, which is Active-only. Report obsolete as a documented
sub-result and be explicit that it is under-powered at 167 training boxes. If it is ever worth
attacking, the lever is a **class-balanced focal α** in the RetinaNet classification head (~5
lines) — but that moves Active too, so it needs its own matched control run.

### 🔑 The rung-0 finding — the one thing BYOL bought, and it is a diagnostic

|  | rung 3 (98.8% of trunk trains) | rung 0 (trunk FROZEN) |
|---|---|---|
| COCO init (recalibrated) | 0.7580 | 0.5882 |
| BYOL init | 0.7475 | **0.6857** |
| Δ (BYOL − COCO) | −0.011 — a tie | **+0.0975 — ≈4× the bar** |

Both cells retrained under matched BN recalibration (logs verified). Convergence vs the
**matched** control `cocoinit_tl0_recal_s0`: first val mAP50 ≥0.5 → **BYOL ep 4 vs COCO ep 45**;
≥0.6 and ≥0.7 → **BYOL ep 8 / ep 25 vs NEVER**. best_val **0.7401 vs 0.5626**. BYOL is ahead on
**102/102 epochs**, the late-plateau separation is **17× the within-run sd**, and BYOL's *worst*
late epoch (0.6803) beats COCO's *best ever* (0.6188, across both COCO rung-0 runs).

⚠ Earlier text quoting COCO "ep 28 / 73 / never, best_val 0.6188" cited `cocoinit_tl0_s0`, the
**non-recalibrated superseded** run. Direction unchanged (the matched control is worse); the
figures were wrong.
⚠ **Diagnostic, not prescriptive — never recommend freezing.** Rung 0 absolute (0.6857/0.5882)
is far BELOW rung 3. Freezing does not improve the product, it *reveals* what the initialization
contains. Single seed. Both facts belong in any write-up.

### 🔑 The mechanism — BYOL's trunk is fine, it arrives without a NECK

`build_model` loads the whole detector from `COCO_V1`, then `load_backbone_weights` overwrites
**only `backbone.body`**. So COCO init = trunk + FPN **trained together**; BYOL init = a good
trunk bolted to an FPN that has never seen it. Rung 3 must repair that interface on 559 images.
Two independent experiments agree:

- Freeze the trunk and let the FPN adapt over 100 epochs → BYOL **+0.0975**.
- Hand BYOL a pre-adapted FPN (the VinDr rung ships 334 tensors, body+FPN) → **+0.0251**;
  hand COCO one → **+0.0031**, because it already had one.

The interface fix does **not** reach a deployable win (0.7598 vs 0.7611). Correct framing:
*"BYOL was never a bad representation, it was an incomplete transfer."* Never "SSL didn't
transfer" (rung 0 refutes that flatly), never a recommendation to freeze.

### ⚠ Measured noise on this arm — use these, not YOLO's

- **THREE independent replicate pairs now, 2026-08-04** — same config, separate runs, and the
  torchvision arm is UNSEEDED (`seed_everything` is the YOLO path only), so a "seed" difference
  and a plain re-run are the same experiment here:

  | pair | run A | run B | \|Δ\| |
  |---|---|---|---|
  | rung 0, BYOL→TBX | 0.6857 | 0.6857 | **0.0000** |
  | rung 3, BYOL→TBX | 0.7475 | 0.7557 | 0.0082 |
  | rung 3, BYOL→VinDr→TBX | 0.7726 | 0.7471 | **0.0255** |

  Mean |Δ| = 0.0112 ⇒ **σ ≈ 0.010**, so the ±0.025 house bar is ≈2.5σ — conservative and right.
  ⚠⚠ **The spread of |Δ| itself is the lesson: 0.0000 to 0.0255 from the SAME noise process.**
  One pair reproducing exactly does NOT mean the arm is reproducible, and one pair differing by
  0.025 does not mean a config changed. Never conclude from a single pair.
  ⚠ **A single-seed sweep of 6 rungs shows ~0.046 best-minus-worst from noise alone. Never pick
  the argmax rung from a single-seed ladder — read the shape.**
- **Re-running an upstream stage moved the same cell 0.7378 → 0.7726 = 0.035**, larger than the
  bar. Upstream stages carry their own variance.
- ⚠ **val→test ranking inverted 3/3** on the VinDr runs (val 0.8057→test 0.7611, val
  0.7651→0.7726, val 0.7965→0.7471), and the run whose best-val came earliest (ep 26) tested
  best. n=3, so a curiosity — but hard `best.pt` selection on a 119-image val may be *adding*
  noise. Cheap unspent check: score `last.pt` beside `best.pt` on runs we already have.

### 🔑 The verdict on BYOL — final

**As a product: nothing, at any deployable configuration.** Demonstrated across four chains and,
on the best candidate, two seeds. The VinDr rung does not rescue it.

**As a research finding: one result, at rung 0 only** — real, controlled, ~4× the bar, single
seed. It is a claim about what a frozen initialization *contains*, not about what to deploy.

Corroboration for the wash-out: with 13,800 labelled in-domain images the two inits produce
near-identical VinDr trajectories (ep1 train loss **0.4527 vs 0.4529**). The initialization stops
mattering once there is enough supervised in-domain data to rewrite it.

### ⛔ The recalib-gate confound — found, then killed by measurement

`tv_detect.py` had `if bn_recalib and backbone_weights:`, so a COCO-init run **silently
discarded `--bn-recalib`** — the flag was accepted and thrown away. That left every
COCO-vs-BYOL pair unmatched on BN adaptation, and it looked fatal at rung 0: the trunk is
frozen there, so BN re-estimation is its *only* route to the target domain, and the asymmetry
favoured the winner. Proven from the logs — `byol_tl0_s0` printed `[bn] recalibrated 53 ...`,
`cocoinit_tl0_s0` did not.

**Both controls were re-run and it changed no AP:** rung 3 `0.7563 → 0.7580`, rung 0
`0.5911 → 0.5882`, both inside noise. The gate is now `if bn_recalib:`.

What it *did* change was **calibration**. Rung-0 COCO at conf 0.50:

| | old (no recalib) | recalibrated |
|---|---|---|
| TB detected | **9/121 (0.074)** | **81/121 (0.669)** |
| healthy FA | 0/120 | 6/120 |
| active `n_matched` | 92 | 113 |
| medium recall | 0.361 | 0.583 |

🔑 **The lesson, and it vindicates the house rule:** a genuine upstream defect moved every
fixed-confidence number a lot while leaving conf-integrated mAP50 untouched. *"Fixed-conf
counts are noise; read conf-integrated mAP50"* is why the headline survived it. The earlier
note calling the rung-0 COCO model "degenerate" is **resolved** — it was the missing
recalibration, and it was never an AP effect.

### The VinDr column — 2×2 COMPLETE and seeded, 2026-08-03

⛔ **Both ORIGINAL VinDr checkpoints are void as a pair.** `vindr_retinanet_best.pt` (BYOL) was
BN-recalibrated (`num_batches_tracked = 50`); `vindr_retinanet_cocoinit_best.pt` (COCO) never
was (`864384` — byte-identical to the shipped torchvision value). Their train/val splits
differed too. Rename them `VOID_unmatched_*` so they cannot be quoted. Their TBX runs:
`retinanet_byolvindr_s0` **0.7378** (valid but old upstream) and `retinanet_cocovindr_s0`
**VOID** (NaN — see § Divergence guards), so **there was never a valid COCO→VinDr→TBX number**
until the relaunch.

✅ **The matched pair landed 2026-08-03** (`weights/new_kaggle_vindr_retinaNet/*.zip` →
`weights/pretrain/vindr_byolinit_matched_s0.pt`, `vindr_cocoinit_matched_s0.pt`). Audit:
`backbone.body.bn1.num_batches_tracked` = **50 / 50** on both ⇒ both recalibrated then frozen,
genuinely matched. Both TBX runs recorded `nan_batches_skipped = 0`, `bn_recalib_images = 200`,
`334 tensors body+FPN`.

Result: **COCO→VinDr→TBX 0.7611** vs **BYOL→VinDr→TBX 0.7598** (2-seed mean of 0.7726/0.7471).
**The VinDr rung buys BYOL +0.0251 and buys COCO +0.0031** — consistent with the missing-neck
mechanism — but it does not produce a deployable win for either.

⚠ **Neither landed checkpoint carries `RUN_CONFIG`** — the 2026-08-02 relaunch predates that
fix. The `num_batches_tracked` audit above is what settled matching; use it on any future
checkpoint.
⚠ **Kaggle `.pt` downloads arrive EXTRACTED** into a directory (`data.pkl`, `byteorder`,
`version`, `data/0..N`) because a torch checkpoint *is* a zip. ✅ **The sibling `.zip` is the
original archive — `torch.load` reads it directly, no repack needed.**

⚠ **Read both axes, never mAP50 alone.** VinDr supervises 14 **generic** abnormality classes,
and RetinaNet's known weakness is firing on sick-but-not-TB lungs (29 of 32 false alarms at
0.90 sensitivity; AUROC-vs-sick 0.9029, second worst on the board). The VinDr rung may sharpen
box regression while making TB-vs-sick discrimination *worse*.

---

## The board — and which units each number is in

⚠ **Two AP conventions are in play. Know which one a number is in before comparing.**
`ap_compare.py` output is **COCO 101-point** (pycocotools — what the literature means).
Everything in the archive is **Ultralytics-val AP** and is INFLATED.

| model | Ultralytics-val | COCO 101-pt | note |
|---|---|---|---|
| YOLO champion (VinDr + mosaic_mixup @512) | **0.745 ± 0.028** | **0.734** (s0 only) | the locked baseline |
| RetinaNet `retinanet_s0` | — | **0.739** | ⚠ BN-defective, a floor |
| Faster R-CNN `fasterrcnn_s0` | — | **0.726** | ⚠ BN-defective; arch DROPPED |
| yolo_geo_coco | 0.708 | 0.682 | |
| yolo_geo_vindr | 0.685 | 0.620 | worst detector, **best screener** |
| `retinanet_byolvindr_matched_s0` | — | **0.7726** | ⚠ **s0 only — s1 is 0.7471. Do not quote alone.** |
| `retinanet_cocovindr_matched_s0` | — | **0.7611** | COCO→VinDr→TBX; fills the cell the NaN run voided |
| `retinanet_byolvindr_matched_s1` | — | **0.7471** | seed 1 of the above ⇒ **2-seed mean 0.7598, spread 0.0256** |
| **`retinanet_cocoinit_recal_s0`** | — | **0.7580** | rung 3, COCO init, matched BN |
| **`retinanet_byol_s0_fixed`** | — | **0.7475** | rung 3, BYOL init |
| `retinanet_cocoinit_mosaic_s0` | — | **0.7527** | `--aug mosaic`; −0.0053 vs its geo control |
| `retinanet_cocoinit_mosaicmix_s0` | — | **0.7487** | `--aug mosaic_mixup`; −0.0093 vs its geo control |
| `retinanet_byolvindr_s0` | — | **0.7378** | BYOL→VinDr→TBX on the OLD upstream ckpt; vs 0.7726 ⇒ upstream re-run moves 0.035 |
| `retinanet_byol_tl0_s0` | — | 0.6857 | rung 0 (frozen trunk), BYOL — **+0.0975 vs COCO** |
| `retinanet_cocoinit_tl0_recal_s0` | — | 0.5882 | rung 0 (frozen trunk), COCO, matched BN |
| `retinanet_cocoinit_fzbn_s0_fixed` | — | 0.7563 | superseded — valid, but un-adapted BN |
| `retinanet_cocoinit_tl0_s0` | — | 0.5911 | superseded — valid, but un-adapted BN |
| ~~`retinanet_cocovindr_s0`~~ | — | ~~0.005~~ | **VOID** — NaN, learned nothing after ep 1 |
| ~~`retinanet_cocoinit_fzbn_s0`~~ | — | ~~0.7578~~ | **VOID** — do not quote |
| ~~`retinanet_byol_s0`~~ | — | ~~0.6887~~ | **VOID** — do not quote |

⚠⚠ `retinanet_s0`'s run directory was **clobbered by a later 2-epoch smoke run**
(`epochs_ran: 2`), so its `metrics.json` reads 0.046 **and its `best.pt` is the smoke checkpoint —
the real 0.7393 WEIGHTS ARE GONE.** Scoring that file yields AP 0.142 / AUROC 0.635 (confirmed
2026-08-04); that is not a harness fault. The model survives only as cached predictions in
`results/ap_compare/preds/retinanet.json` and `results/ap_compare_screen/preds/retinanet.json`
(both 2026-07-27, before the clobbering) — re-analyse with `--from-cache`, never re-score the
weights. Don't read either folder's metrics.json as the result.

**The gap is model-specific — you cannot subtract a constant.** Champion 0.7625→0.734,
geo_coco 0.708→0.682, geo_vindr 0.685→0.620, while RetinaNet moves 0.0003. Three measured
mechanisms: (1) Ultralytics integrates a linearly-interpolated precision envelope with
sentinels out to recall 1.0, paying a free triangle that **systematically flatters low-recall
models** — geo_coco +0.023, RetinaNet +0.0003; (2) `val()` runs NMS with `multi_label=True`,
`predict()` with `False`; (3) a val-vs-predict residual of ~±0.016 that flips sign by model.
**Retracted, don't re-derive:** ~~torchvision is inflated by spraying 100 boxes/img~~ (capping
to a matched top-k costs RetinaNet 0.002) and ~~Ultralytics gains from IoU-first matching~~.

**Practical rule: anything quoted externally or compared to the paper must come from
`ap_compare.py`.** Champion s1/s2 have never been rescored, so the 3-seed 0.745 ± 0.028 has no
COCO-convention equivalent — that's an open 2-inference-pass task.

**vs the literature.** Our Active mAP50 == the TBX11K paper's `Only TB` × `Active TB` ×
`AP^bb_50` cell. Theirs: SSD 63.7 · RetinaNet 61.5 · Faster R-CNN 58.7 · SymFormer+RetinaNet-R50
67.1 · SymFormer+P2T-S **68.9 (SOTA)**. Ours: RetinaNet 73.9 · champion 73.4 · FRCNN 72.6.
**This is NOT a claim we beat SymFormer** — different test set (theirs = withheld official, 294
imgs; ours = a 121-image blackbox carved from trainval). Only *definitionally* comparable; what
is meaningful is that the ordering matches. ⚠ Their `ALL` column is a **classifier-gated**
two-stage system (§6.2 discards boxes in images the classification head calls non-TB), so an
ungated ALL number from our cache does **not** bridge to it. ⚠ They use **ImageNet** pretraining
where our torchvision runs use **COCO detection** weights — a real head start on 559 images.

---

## The live arm

### The BYOL artifact — VERIFIED, do not redo

`weights/pretrain/byol_resnet50_coco_n112120_ep18.pt` (94 MB). Loads as
`318 tensors, 0 missing, 0 unexpected, L2-vs-COCO(weights) 216.201 ✓`, and 216.201 matches the
Kaggle log's final `[save]` line exactly.

**It converged, it was not truncated.** `emb_std` held 116.5% → 117.3% → **117.1%** of the
0.05192 reference across ep10–18 (above the local 3.3k proxy's 110% and probe arm A1's 113%;
halt floor 0.01298). Loss −0.9822 is lightly's `-cos`, so alignment 0.982 — high alignment
*with* preserved spread is convergence, not collapse. **No case for more epochs:** `tau` hit
1.0000, lr annealed to 7e-12, weight drift moved +6.4 over ep12→15 but only **+0.4 over
ep15→18**. Deeper: not NaN (0 non-finite of 318) · not COCO (true conv drift 216.2 against a
COCO conv norm of ~497 = ~44% relative) · is the final artifact (L2 ep18−ep15 = 350,
ep18−ep03 = 7038) · no blow-up (per-stage norm ratios 1.02–1.19×).

⚠ **bn-stats drift is 7752 — 36× the weight drift.** That single number is why `--bn-recalib`
is not optional.

**Free ablation, already paid for:** `weights/byol_retina_net_epoch18/_output_/` keeps the
ep03/06/09/12/15 backbones, so "does more SSL help?" costs only the fine-tune.

**Why ResNet-50** (pivot 2026-07-28): yolov8n sat far outside BYOL's validated envelope (1.27M
params / 256-d, heads 1.65× the encoder) and cost two failed runs; ResNet-50 **is** the
reference configuration (23.5M / 2048-d, heads 0.49× vs reference 0.45×). Prior art
*BarlowTwins-CXR* published this exact scaffolding (NIH SSL → supervised VinDr, ResNet-50), so
what is unclaimed is the **transfer rung to TB lesion detection**. Faster R-CNN is DROPPED
(worst on every axis, 43M params, overfits 559 images).

**BYOL mechanics come from `lightly`,** not this repo (`pip install --no-deps lightly` — a full
install may upgrade Kaggle's torch). ⛔ **SimCLR is OUT for this data, user decision, do not
revisit:** its "negatives" are other images in the batch, but NIH is ~54% "No Finding" so a
batch of 64 holds ~34 near-identical normal CXRs that it explicitly pushes apart; and its
load-bearing aug is colour jitter, meaningless on grayscale (the MoCo-CXR lesson).

⚠ **The collapse rule — judge on `p_std`, never the raw encoder spread.** The collapse is
DIRECTIONAL: the encoder learns c(x)·v, so raw `z_enc_std` **explodes** (0.069 → 1.98) while
every L2-normalised embedding converges to one point. Judging on the raw output reports a
collapsing run as "HELD" — we made exactly that mistake once. `TARGET_BN_MODE=train` is now the
default (the probe convicted `.eval()` on the target as the entire cause of the yolov8n
collapse; VICReg held at 122% and is a proven fallback). ⚠ Loss scale differs by
`BYOL_IMPL` — never compare loss across implementations.

### The freeze ladder — `--trainable-layers 0..5`

⚠ **torchvision counts TRAINABLE stages, so the numbers run BACKWARDS from YOLO's `freeze=`.**

| rung | YOLO equiv | fully frozen | body trainable |
|---|---|---|---|
| **5** | `freeze=none` (exact) | — | 23,454,912 (99.8%) |
| 4 | ~ | conv1 | 23,498,496 |
| **3** | ~ | conv1, layer1 | 23,232,512 (98.8%) |
| 2 | ~ | +layer2 | 22,063,104 |
| 1 | ~ | +layer3 | 14,964,736 |
| **0** | freeze whole trunk (exact) | all | 0 |

- **Rung 3 IS the torchvision default** (verified byte-identical to `None`) and is what
  0.739 / 0.726 were measured at. Omitting the flag = rung 3.
- Middle-rung YOLO analogies are **approximate — do not quote "rung 3 == freeze 4"**. Only 5
  and 0 map exactly.
- ⚠ It gates the **ResNet body only — the FPN always trains** (7,997,440 params). Rung 0 is a
  **frozen-TRUNK** arm, *not a linear probe*. Fine as an experiment, wrong as a label.
- Independent of `--freeze-bn` (which freezes BN *statistics* at every depth); they compose.
- Both land in `metrics.json` (`trainable_layers`, `body_trainable_params`), so a ladder row
  can't later be mistaken for the default.

✅ **RUNG 0 RAN 2026-08-02 AND THE BISECT PAID OFF** — it produced the headline interaction
effect at the top of this file. exp6's strong negative prior ("freezing lost 10/10 cells" on
YOLO) did **not** generalise, for exactly the predicted reason: exp6's init was *supervised
in-domain* VinDr, ours is SSL. The wash-out hypothesis was correct — frozen-trunk BYOL beats
frozen-trunk COCO by **+0.0975** (re-measured under matched BN, 2026-08-03), so rung 3 was
erasing a representation that was really there.

**Exact rung-0 accounting (measured on CPU, don't re-derive):** frozen = conv1 9,408 + bn1 128
+ layer1 215,808 + layer2 1,219,584 + layer3 7,098,368 + layer4 14,964,736 = **23,508,032, the
whole body**. Still training = **FPN 7,997,440 + heads 4,867,903 = 12,865,343** (rung 3:
36,097,855). ⚠ 12.9M params still learn on frozen features — **frozen-trunk, NOT a linear
probe.**

💡 Rung 0 is markedly cheaper than rung 3 (~20 s/epoch vs 36.5 s): with the whole body frozen
and inputs not requiring grad, **no autograd graph is built through the trunk**, so its
activations are never stored. Rungs 1/2/5 and multi-seed are **paused**, not cancelled.

### VinDr rung pre-flight — verified 2026-08-01, do not redo

The standing warning that `vindr_retinanet.py` was "only smoke-tested on synthetic VinDr" is
**retired**: `git diff kaggle/vindr_pretrain.py` touches only `train()`/`_verify_init`, so
`_find_boxes_csv` / `_index_images` / `build_labels` are byte-identical to the version that
already produced `vindr_supervised_best.pt` from the real `awsaf49/vinbigdata-512-image-dataset`.

Confirmed on the real data (smoke, 2026-08-01): CSV found at `.../vinbigdata/train.csv`, 18,000
images indexed, `normalising by CSV width/height columns`, **3,000 test images dropped rather
than turned into negatives**, `15000 images | 4394 with boxes | 10606 negatives` — matching the
10,606 written into the script's own `NEGATIVES` comment. **`build_labels` runs over the whole
CSV before `SMOKE` truncates**, so the coordinate-space halt gate was exercised on every box in
the real dataset and never fired.

Verified on a faithful mock (original-space coords + `width`/`height`, non-square originals,
multi-radiologist duplicate rows, `class_id 14` NaN negatives, unlabeled `test/`, a decoy
`sample_submission.csv`):

- **coordinate chain, end to end:** max |CSV-analytic − dataset| = **0.0004 px at 512**.
  Labels 1..14 with `NUM_CLASSES=15`; negatives → `(0,4)` boxes.
- **the `torchvision_detector` handoff, exercised with a real file for the first time:**
  `tv_detect.load_backbone_weights` → **334 tensors, body+FPN, 0 missing, 0 unexpected**, heads
  rebuilt (27 = 9 anchors × 3), and `vindr_meta.backbone_init.l2_vs_coco = 216.201` carries the
  BYOL lineage into the TBX run's `metrics.json`. Provenance survives both rungs.

**Two checkpoint formats, transferring different amounts** — the log line says which:
`torchvision_resnet_trunk` (byol_pretrain) → `backbone.body`, **318 tensors, trunk only** (FPN
L2-vs-COCO = 0.000); `torchvision_detector` (vindr_retinanet) → `backbone`, **334 tensors,
body+FPN**, heads not taken (VinDr 14 classes vs our 2).

**Model selection on the VinDr rung is validation LOSS, not AP** — this is a pretraining rung
and the locked lesson is "don't judge the backbone by VinDr mAP; the downstream run is the
judge". Both `best` and `last` are saved.

⚠ Open, non-blocking, in `vindr_retinanet.py`: no `overlay_gate` call (the numeric halt gate in
`build_labels` does run); the train/val split is **not reproducible** — `labels` is keyed off a
`set` and `seed_everything`'s `PYTHONHASHSEED` write is a no-op after interpreter start (sort
before shuffle to fix); `m.momentum = None` is never restored (only bites at `FREEZE_BN=0`).
⚠ Its train loop is a lean **twin** of `tv_detect.train` and cannot be shared (tv_detect imports
`source_code/common`, absent on Kaggle) — keep them in sync by hand.

---

## Landmines — each one already cost a session

### 🔑🔑 Zero boxes, silently — the most expensive shape of bug on this project

**2026-08-06, cost a Kaggle session.** `splits.build_or_load()` returned early when
`splits.json` existed and so **never reached `convert.build_or_load()`**, the call that writes
the 799 YOLO label files. On any machine handed a pre-built `splits.json` — Kaggle, a fresh
clone — every image then loaded with **zero boxes**.

It does not crash and does not trip the NaN guard: focal loss with no positives is simply tiny.
It reads as `loss=0.0336 → 0.0036 → 0.0014`, `val_active_mAP50=0.0000`, and it would have run
the full 120 epochs and written a complete, entirely worthless `metrics.json`.

🔑 **A healthy run starts near `loss=1.1–1.5`. Anything under ~0.1 at epoch 1 has no targets.**
That one number is the fastest check that a run is real.

Fixed at source (`splits.py` now calls `convert.build_or_load()` on the load path too — it is
idempotent, so ~free) **plus** a tripwire, `tv_detect._assert_labels_present()`, because "no
boxes" has several causes (wrong `TB_GEN_ROOT`, half-copied dataset) and exactly one symptom.
Both verified against the failing condition rather than reasoned about.

### 🔑 The frozen split cannot be rebuilt — `hash()` is randomised per process

`_stratified_split` seeds its shuffle with `hash(sig)`, and Python randomises string hashing
per process unless `PYTHONHASHSEED` is set **before** interpreter start. Measured:
`hash('active') % 997` → **186 / 201 / 516** on three consecutive runs of the same machine.

So a rebuild deals a **different sealed TB test set**, and TB images sealed on the dev box
become training data on the remote one. This is what "splits.json is frozen, the on-disk file
is the authority" (CLAUDE.md) is really protecting — it is not a convention, it is
non-determinism. `TB_REQUIRE_SPLITS=1` turns a missing file into a halt; set it on every remote
run. (The negatives are safe: `list_images` sorts and the rng is fixed. Only the TB
train/val/test deal is affected.) Same root cause as the VinDr `seed_everything` bug below.

### ⚠ The warmup fix is required on EVERY torchvision run, not just mosaic

The 35-step legacy warmup crashed `cv_cocoinit_fold0` at epoch 2 on **`aug=geo`** — the
augmentation that had survived **8/8** on the frozen split. ~~"geo tolerates the short warmup"~~
was **survivorship**, the same error already made once about mosaic and the accumulation fix.
Move to a 542-image fold and it diverges.

It is **init-dependent**: `cocovindr` survived the identical schedule on the identical fold.
So a 15-run CV batch at legacy warmup would have finished with 10 good runs and 5 holes —
all of them in the *baseline* arm, destroying the contrast the CV exists to measure.
**Use `--warmup-steps 500` everywhere.** Positive evidence, not inference:
`sc_cocoinit_mosaicmix_w500_s0` is COCO-init at 500 and ran 120 epochs with
`nan_batches_skipped: 0`.

### BatchNorm, twice

**(1) Batch-2 statistics.** `retinanet_resnet50_fpn_v2` has **53 REAL BatchNorm2d** (the *v1*
model is the FrozenBatchNorm one; `tv_detect`'s docstring described v1 while the code built
v2). So `retinanet_s0` (0.739) and `fasterrcnn_s0` (0.726) normalised on 2-sample batch
statistics, and `accum=8` does **not** fix it (accumulation fixes gradients; BN is
per-forward). Fixed via `freeze_backbone_bn()`, default OFF so recorded numbers reproduce.
`model.train()` re-enables BN each epoch, so the freeze is re-applied inside the loop.
**Those two numbers are a floor, not a clean read of either architecture.**

**(2) ⛔ The input-regime defect — found 2026-08-01, VOIDS the first local pair.**
`recalibrate_backbone_bn` called `model.backbone(x)` **directly**. ImageNet mean/std
normalisation lives in `GeneralizedRCNNTransform`, inside `RetinaNet.forward` — so the raw
backbone call skipped it, and BN was estimated on `[0,1]` pixels while training feeds
**normalised** ones. Measured on 16 real TBX images:

| | raw-calib (as shipped) | through `model.transform` |
|---|---|---|
| `bn1.running_var` (mean) | 0.4237 | **8.03** — 19×, exactly 1/0.225² |
| FPN level-0 activation std | 7095.9 | **6.3** |
| FPN level-0 absmax | **70784** | **83** |

70784 is past fp16's 65504 and AMP is on for every CUDA run. **Why it voids rather than
degrades:** the call was gated on `backbone_weights`, so **only the BYOL arm recalibrated** —
the pair was never matched on this axis and the defect is stacked against the arm under test.

**The deeper finding.** `kaggle/byol_pretrain.py` pins *"INPUT REGIME = raw [0,1], NO ImageNet
mean/std"*, justified by *"Ultralytics feeds the backbone [0,1] tensors."* **That rationale did
not survive the ResNet-50/torchvision pivot** — torchvision normalises. So a genuine
`[0,1]`→ImageNet shift sits at the transfer boundary. conv1 is bias-free, so the shift is
affine and a *correct* BN re-estimate absorbs it: **`--bn-recalib` is load-bearing for this
arm, not a nicety.** The shipped code calibrated in BYOL's regime and ran in the detector's.

Fixed in both `source_code/torchvision/tv_detect.py` and `kaggle/vindr_retinanet.py` by forwarding through
`model.transform(...)`, which reuses the model's own mean/std so the constants cannot drift.
`vindr_retinanet.py`'s recalibration is **no longer gated on `BACKBONE_WEIGHTS`** — if the
statistics are about to be frozen for a whole run they must be estimated on the data about to
be trained on, whatever the init, or the control is handicapped instead.

✅ **CLOSED 2026-08-03.** The gate is gone (`if bn_recalib:`) and its effect was measured
rather than argued — see § "The recalib-gate confound" above. It moved calibration, not AP.
**Do not re-open this.**

### Divergence guards — added 2026-08-03, know why before touching them

**The failure they exist for.** `retinanet_cocovindr_s0`'s loss went non-finite in epoch 2,
then the run trained **31 more epochs**, saved `best.pt`, ran the sealed eval and wrote a
`metrics.json` reading `Active mAP50 = 0.005` — shaped exactly like a real cell of the 2×2 it
belonged to. Nothing flagged it. Proof it learned nothing: weight L2 of `best.pt` (ep 2) and
`last.pt` (ep 32) differ in the **sixth significant digit** (490.247 vs 490.248) while every
parameter stayed finite.

That is the **GradScaler death spiral**: non-finite grads → `scaler.step()` skipped → scale
halved → repeat until the scale is subnormal, after which every gradient underflows to zero
and the model is frozen while the loop still reports "training". `scaler.update()` only grows
the scale back after 2000 *consecutive* clean steps, which never arrive.
`load_backbone_weights` already halted on a non-finite backbone; there was no matching guard
on a non-finite **loss**, so the cheapest failure mode was also the quietest.

- **NaN guard (unconditional):** skip the non-finite batch without backward, and `SystemExit`
  if ≥25% of an epoch is non-finite. Safe to make unconditional because it only ever acts on
  values that are already non-finite — a healthy run is bit-identical with or without it.
  Negative-tested with a poisoned forward: halts at epoch 1 instead of burning 32.
- ⛔ **Gradient clipping is OFF by default and must stay off** (`GRAD_CLIP_NORM=0`). Measured
  at norm 10 it bound on **7 of 16** optimizer steps — it is *not* a no-op, it changes the
  optimisation path, and every recorded number in this arm was produced without it. Enabling
  it by default would fix one asymmetry by introducing another. Clipping *prevents* divergence
  (a modelling choice); the guard *detects* it (a safety property). Only the second belongs in
  a default.
- `bn_recalib_requested` / `bn_recalib_images` / `grad_clip_norm` / `grad_clipped_steps` /
  `optimizer_steps` / `nan_batches_skipped` now land in every `metrics.json`, so "was this run
  comparable to that one?" is answerable from the results folder instead of assumed.

### 🔑🔑 The mosaic NaN — ROOT CAUSE, 2026-08-05. It was the LR WARMUP LENGTH.

⚠ First a correction: **"the accumulation fix closed the mosaic NaN" was survivorship.** Final
tally across the arm: **6 of 8 mosaic/mosaic_mixup runs crashed, 8 of 8 `geo` runs survived.**
The two runs behind the aug-axis table above had themselves crashed on their own first attempt.
The accumulation fix was correct — it was just never the cause.

🔑🔑 **`warm_iters = min(500, steps)` was compared against `gstep`, which ticks per MICRO-batch,
while `steps` is micro-batches per epoch. So the `min` never selected 500 and the warmup was
always exactly one epoch = `steps/accum` = 35 OPTIMIZER STEPS — at every batch/accum this arm
has used** (2/8, 8/2, 4/4, 16/1 all give 35, which is why moving to batch 2 did not help).
That is torchvision's reference formula, but it is a **COCO-sized-epoch heuristic**: one epoch
is thousands of steps on 118k images and **35** on our 559. detectron2's RetinaNet R50-FPN, at
the **same lr 0.01 and the same effective batch 16**, warms up over **1000**. ~28× short — and
the logs match: lr reaches 0.01 at the end of ep 1, the NaN storm is ep 2/3.

The chain, measured on the crashed run's ep-2 checkpoint:

1. **The NaN is an fp16 OVERFLOW, not bad data.** The fp32 forward gives a healthy loss of
   **1.37**, but peak activation is **107,062 = 163% of fp16's 65,504 ceiling**. Under
   `autocast(float16)` that is `inf`; focal loss then does `inf * 0` → `NaN`.
2. **The blow-up is network-wide,** ep1 → ep2 on a fixed batch: layer2 ×1.3, **layer3 ×8.2,
   layer4 ×120.6**, FPN ×100, cls head ×299. It overflows on plain **`geo`** batches too
   (162%), so the mosaic pipeline is not feeding it anything bad.
3. ⚠ **`--freeze-bn` is the enabling condition** — all 53 body BatchNorms are eval-mode with
   **0 trainable affine**, so nothing renormalises the trunk and conv growth in layer3/layer4
   compounds straight into the FPN and heads.
4. **What diverges is the classification head:** `cls_logits.weight` **+107.7% in one epoch**.
5. ⚠⚠ **This is why the earlier audit cleared these checkpoints as "healthy": weight L2 moves
   509.20 → 509.13 and absmax is IDENTICAL.** Generalise — **on a frozen-BN trunk a state_dict
   audit cannot detect divergence; you must hook ACTIVATIONS.**

⛔ **Ruled out with evidence — do not re-audit:** the mosaic/mixup data path (3,600 samples: 0
degenerate boxes, 0 non-finite, min w/h 2.98 px, images strictly in [0,1]) · empty targets and
torchvision's `/max(1, num_foreground)` (**cheap**: cls loss 0.032 vs 1.076, |grad| 0.64 vs
5.34) · "mosaic makes gradients heavier" (false — **`geo`'s tail is bigger**: median 6.24 /
max 16.21 vs mosaic 6.00 / 10.68, which also confirms clipping at norm 10 sits *inside* the
healthy distribution and was never the right lever).

**The fix, both defaulting to legacy so every recorded run reproduces:** `--warmup-steps N`
(in OPTIMIZER steps; `0` = the legacy 35) and `--amp-dtype fp16|bf16|off` (bf16 has fp32's
exponent range so the cliff disappears, and needs no GradScaler). Both land in `metrics.json`
as `warmup_opt_steps` / `amp_dtype`, and a `[sched]` line prints the warmup.
⚠ **A `metrics.json` lacking those two keys is fp16 + a 35-step warmup.**
⚠ **Use warmup alone first, keep fp16.** bf16 would also stop the halt — but by removing the
tripwire, letting a diverging run finish silently, which is exactly the `retinanet_cocovindr_s0`
0.005 failure above.
💡 Crashes land at ep 2–3 (~1–2 min), so this is a cheap test, not a 1 h gamble.
💡 **The torchvision path never seeds**, so which runs crash is luck — a crash cannot be
reproduced nor a fix confirmed on a single run. Wiring `seed_everything` in is unspent.

### The Kaggle failure mode — hand-typed env vars with no record

**Every Kaggle breakage in this arm has one shape: a treatment/control pair that silently
disagreed on one knob.** Config arrives as environment variables typed into a notebook cell,
once per run, and `/kaggle/working` does not persist — so the launch is unrecoverable
afterwards. `vindr_meta` recorded batch/lr/epochs/freeze_bn/seed/n_train but **not
`BN_RECALIB`**, the one knob that differed. The mismatch survived a download, a repack and a
day of analysis, and was only caught by counting `num_batches_tracked`.

🔑 **`num_batches_tracked == 864384` and `running_var` min `−1.4132684822767971e-12` are the
values shipped in torchvision's COCO_V1 weights.** Seeing them in a checkpoint means BN was
never recalibrated. It is the fastest audit available on any detector checkpoint.

Fixes now in `kaggle/vindr_retinanet.py`: `RUN_CONFIG` writes the **whole resolved namespace**
into every checkpoint (never trim it back to a hand-picked subset — the knob nobody records is
the one that differs); skipping recalibration prints a loud warning; **the train/val split
sorts before the seeded shuffle** — it was not reproducible before, because `build_labels` is
keyed off a set and `seed_everything`'s `PYTHONHASHSEED` write is a no-op after interpreter
start, so the two rungs were not even trained on the same 13,800 images. `m.momentum = None`
is now restored in both scripts. `tv_detect.load_backbone_weights` echoes the upstream config
at load time and warns explicitly on checkpoints that predate the fix.

### The state_dict stats trap — three times, same shape

1. `save_resnet50_init` cast `.float()`, promoting int64 `num_batches_tracked` **step counters**
   into the drift sum where they dominated (`L2 74985` = `sqrt(53)·2·5150 steps`). A frozen
   encoder still ticks the counter — **the guard would have passed the exact bug it exists to
   catch.**
2. A global stat over a raw state_dict reported `std=1359, max=906396` — the same 53 counters.
3. A per-stage "relative change" table reported layer4 at **+1538%** — BN `running_var` in both
   numerator and denominator.

**Any aggregate over a ResNet state_dict must split weights / bn-stats / counters into three
buckets before reporting.** And the generalised form, which the input-regime defect also fits:
**any measurement that touches `model.backbone` on a torchvision detector must go through
`model.transform` first** — a measurement path that skips the model's own preprocessing.

Related guard bug, also fixed and not to be reintroduced: a `feat_dim` probe running a
**train-mode** forward, so a zeros tensor updated every BN running statistic before step 0.
`load_backbone_weights` / `save_resnet50_init` halt on: non-finite, 0 matched tensors, and a
trunk byte-identical to its init. All negative-tested.

### Measurement discipline

- ⚠ **Fixed-confidence counts are noise — this caught us three times** (exp5, exp6's mosaic-fz8
  artifact, cp_exp's retracted "synthetics erode the healthy-lung prior"). An *identical* config
  gives healthy-FA `[0.117, 0.000, 0.025]` across three seeds. Read conf-integrated mAP50.
- **Fixed thresholds cannot compare architectures at all:** to flag the same 109/121 TB images
  fasterrcnn needs conf 0.7355 where geo_vindr needs 0.2385. Fix the OUTPUT (sensitivity) and
  read specificity — `metrics.matched_sensitivity`.
- **Active mAP50 is scored on the 120 TB positives ONLY.** False alarms on the 240 negatives
  never enter it. So the screening ordering is nearly the **inverse** of mAP50 (geo_vindr is our
  worst detector at 0.620 and our best screener at spec 0.892 @0.90 sens). **Active mAP50 cannot
  tell you what to deploy.** A classifier→detector image gate therefore **cannot raise it**; a
  detector→classifier crop-rescorer can, via precision; **neither adds recall.**
- **Single-seed noise ≥ effect size on this data.** Explore single-seed to find a direction,
  multi-seed (3+) to confirm the winner. The ±0.025 bar applies to the final call.
- ✅ **The learning CURVE is now persisted** (added 2026-08-02). `train()` appends one JSON row
  per epoch to `results/<run>/history.jsonl` and `metrics.json` carries a `training` block with
  `best_val_active_map50` + the full history. **Why it exists:** the rung-3 pair printed its
  curve to stdout and nowhere else, so a reboot erased the only record — and the shape of that
  curve turned out to be the finding, not its argmax. The jsonl is appended per epoch so a
  killed run keeps what it measured. ⚠ **The rung-3 pair predates this and has no curve on
  disk;** everything from rung 0 onward does.
- ⚠ **`infer_per_image` batching is a deliberate SPLIT — don't "simplify" it.** Per-epoch
  validation runs at `batch=8`; the sealed eval and `ap_compare` stay at **`batch=1`**, because
  batch=1 reproduces the recorded headline *exactly* (0.7563/0.7475) while batch=8 gives
  0.7562/0.7474. The 1e-4 is **not** padding — that was tested directly and is dead (all images
  512×512, `min_size==max_size==512`, 512 % 32 == 0 ⇒ per-image input tensors are bit-identical
  batched vs singleton). It is cuDNN kernel choice, ~1.3e-3 on a sigmoid score. Irrelevant vs
  ±0.025, but exact reproducibility of a *reported* number is worth 3 s — and a 1.3e-3 shift can
  flip a borderline box across a fixed conf threshold, so the screening rows are the fragile part.
- ⚠ **Diffing detector outputs: match by IoU, never by rank.** Comparing `boxes[:n]` index-wise
  reported max |Δbox| = 462 px and "103 class mismatches" for what was a 1e-4 AP difference —
  100 preds/img sit near the 0.001 conf floor, so a tiny score shift reshuffles ranks and you
  compare different objects. Cost one wrong "STRUCTURAL — revert it" verdict.

### Kaggle / compute mechanics

- **Local: RTX 3050 Laptop, 6 GB.** RetinaNet @512 fits at batch 2 (`--accum 8` → eff 16).
- **Kaggle: 2×T4 (~15 GB each), 12 h/session, ~2 concurrent GPU sessions per account.**
- ⚠ **A T4 is only ~7% faster than the local 3050** (59.9 vs 56 img/s) — time a run locally
  before booking a session. ResNet-50 SSL at 512 is off the table (~31 h for 30 epochs).
- ⚠ Use **Save & Run All (Commit)**, never interactive — Commit replays from a FRESH container,
  so anything that puts a script on disk must be a saved cell (`%%writefile` works; write both
  `vindr_*.py` into `/kaggle/working` so they stay siblings). A Commit that hits the 12 h wall
  **saves nothing** — and `vindr_retinanet.py` has no resume.
- ⚠ Notebook cells are PYTHON: `os.environ.update(...)` with **string** values, then
  `!python -u <script>`. The shell `VAR=val cmd` form is a SyntaxError — it cost one launch.
- ⚠ `/kaggle/working` does NOT persist across sessions — download the `.pt`.
- ⚠ `MULTI_GPU=0`: DataParallel leaks ~1 MB/step (OOMs ~ep16) for ~zero speedup. To use both
  T4s, launch two independent single-GPU jobs.
- ⚠ The ETA guard **under-reports by ~7%** (measures the first 30 steps). Seen twice.
- **Architecture: train remote, EVAL LOCAL** — Kaggle emits weights only; the sealed eval runs
  locally through the real `metrics.py` so numbers stay byte-comparable.
- `_index_images()` rglobs every image under `/kaggle/input` — attach only VinDr + the weights.
- Full operational detail is in `kaggle/byol_pretrain.py`'s docstring.

---

## Next — open tracks

**Against the 2026-08-08 deadline.** Exact commands and the K4 brief live in
[docs/handoff_2026-08-06.md](handoff_2026-08-06.md) — this is the summary only.

✅ **Closed since the last edit:** the mosaic NaN (root cause = warmup length, fix shipped and
confirmed by a full 120-epoch run) · the recipe-axis question on the single-class arm (same flat
band) · stage 3 of the pipeline (dropped on the co-occurrence measurement) · k-fold wired into
the torchvision path.

✅ **Also closed 2026-08-07:** all three Kaggle detector runs · the recall-ceiling GT-merge bug
(five stale caches scored 0.05–0.12 low, silently — see Landmines) · oracle label-inheritance ·
kornia (a measured null) · **the external detector evaluation, which became the headline.**

**Running now:** the Active/Obsolete crop classifier (`crop_classifier.py`) and its fusion.

1. **Finish the crop classifier and pick the fusion temperature ON VAL.** The classifier lifts
   Obsolete off 0.000, but the raw fusion was mis-calibrated: balanced sampling leaves the
   output prior at 50/50 when the truth is 80/20, so P(Obsolete) is inflated ~4× and steals
   score from Active. `conclusion/fuse_sweep.py --val-fused ...` undoes the prior, sweeps the
   temperature on val, and reports ONE test row. ⛔ Choosing T off the test sweep is test-set
   tuning and voids the headline.
2. **Write the report.** The spine is now: the benchmark's image-level labels are confounded →
   a classifier trained on them collapses externally → a detector trained where the shortcut is
   unavailable transfers at 0.95 AUROC and 90% localisation across three unseen sources.
3. **Seed the torchvision path.** `seed_everything` is the YOLO path only; `S.SEED` is read here
   just for the run name. No result on this arm is exactly reproducible, and it is why the
   mosaic crashes could never be reproduced on demand. Cheapest reliability win left.
5. **Score `last.pt` beside `best.pt`** — CPU-cheap; the val→test ranking inverted 3/3 on the
   VinDr runs, so hard selection on a 119-image val may be adding noise.
6. **TTA** — inference only, ~free, and it was a real lever cross-domain on the YOLO arm
   (+0.10 sensitivity) while a tie in-domain.
7. Cosmetic: `byol_meta.base_model` reads `"yolov8n.pt"` in every `metrics.json` — a stale field
   from before the ResNet-50 pivot. Fix the field, not the run.

⛔ **Still cut:** 5-fold CV *as a noise estimate* (it is now an evaluation protocol — a different
thing, and the reason the old objection no longer applies) · Kaggle frozen-trunk BYOL→VinDr
(its motivation was preserving BYOL, which the freeze ladder valued at nothing) · site / CI ·
Mamba (no CXR-pretrained weights exist; parked past the MVP).

⚠ **Kornia is no longer cut** (user decision, 2026-08-06) but its *formulation* is constrained:
a differentiable photometric front-end trained on the **training loss only**, never searched
against the 119-image val, which is fully spent selecting `best.pt`. Rationale in the handoff.

## Where the closed work lives

- **[docs/archive_yolo_arm.md](archive_yolo_arm.md)** — exp1–exp10 (the full YOLO baseline
  story), cp_exp copy-paste in full, exp9 cross-domain, the 2026-07-25 scoreboard discussion,
  CodaLab, the yolov8n SSL post-mortem, and the detailed localisation / screening / equal-footing
  tables. ⚠ Ultralytics-val units throughout.
- **`cp_exp/README.md`** — copy-paste backlog and fallbacks.
- **`docs/data_research_report.md`** — the authoritative dataset survey. Read before touching data.
- **`kaggle/byol_pretrain.py`** docstring — all Kaggle operational detail.
- **CodaLab #7916 is DEAD** (retired end-2025, no CodaBench mirror, mmcheng.net/tb carries a
  July-2026 "submissions disabled"). There is **no path to a literature-comparable test number
  right now**; the tooling is ready if a channel reopens.
