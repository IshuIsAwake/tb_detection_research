# Chapter 2 — Literature Review

> **Drafted 2026-08-07.** Sources: `docs/new_notes/` (three research syntheses),
> `docs/literature.md` (the reading list), `docs/data_research_report.md` (the dataset
> survey), and the primary papers themselves where a number is quoted.

**Two placement decisions, settled here so they stop being open.** The seventy-year history
of tuberculosis computer-aided detection belongs in **this** chapter, as Section 2.1.1: it
*is* prior work, which is what a literature review is for, and it is too long to sit inside
Chapter 1's background without unbalancing it. The dataset survey belongs in **Chapter 3**,
as Section 3.4.1: this chapter reviews methods and results, whereas the survey is a design
input explaining what was trained on. Datasets appear here only where a dataset's own
properties constitute a research gap.

⚠ **A note on how the numbers in this chapter were obtained.** Every published figure quoted
below was read from the primary paper, not from a secondary summary. This is not pedantry.
A research synthesis consulted during this project transcribed the TBX11K benchmark's
results without recording which of the paper's two evaluation settings they came from; the
two settings differ by 5 to 15 points, and using the wrong one would have placed a false
baseline in Chapter 4. Section 2.2.1 sets out the distinction.

---

## 2.1 Overview of Existing Research

### 2.1.1 Seventy years of tuberculosis computer-aided detection

The field is roughly seventy years old, and it is worth telling in four phases because each
ended for a reason that still applies.

> **[FIGURE 2.1]** — `fig_2_1_timeline`.

**The genesis (1960s–70s): total automation, then retreat.** The original ambition was a
machine that read the film and returned the answer. It failed, and the field retreated to
the "second reader" framing that still governs clinical deployment today.

**Heuristics (1980s–90s): subtracting the ribcage.** Explicitly programmed anatomy — locate
the ribs, remove them, and examine what remains. Knowledge was encoded by hand.

**Classical machine learning (1990s–2010s): hand-designed features.** Texture descriptors,
lung-field segmentation and a classifier on top. This is the period in which CAD4TB [21], still
the most widely deployed tuberculosis screening system in the world, began.

**The watershed (2014–17): learned features.** Lakhani and Sundaram's 2017 *Radiology* study [18]
is the usual endpoint of the argument, and after it the hand-designed-feature era closed.

Three lessons carry forward, and Chapter 4 encounters all three.

1. **The pendulum returned.** Automation was attempted, abandoned for assistance, and is now
   being attempted again. A claim of autonomous screening should be read with that history
   in mind.
2. **Algorithms are downstream of data.** Every phase transition in this field followed a
   change in what was available to train on, not a change in what was mathematically
   possible. Section 2.1.2 shows the most recent instance.
3. **Knowledge moved from explicit to implicit.** Rib subtraction encoded anatomy by hand;
   a modern detector infers whatever the training distribution rewards. That shift is what
   makes a shortcut of the kind reported in Section 4.10 possible at all — a hand-coded
   system cannot learn to read the acquisition folder, because nobody would code it.

### 2.1.2 Datasets: the shift from image labels to boxes

Progress in tuberculosis localisation was limited for years by a structural absence of
box-level annotation rather than by architecture.

The legacy public sets are small and carry image-level labels only. **Shenzhen** contains
662 frontal radiographs (336 tuberculosis, 326 normal) and **Montgomery** contains 138 [7].
Researchers seeking spatial information from models trained on these were forced into weakly
supervised localisation — class activation mapping, and later multiple-instance learning —
which yields diffuse heatmaps rather than the crisp boundaries a detector produces.

**TBX11K (2020) changed the task** [5]. At 11,200 radiographs it is roughly seventeen times
larger than Shenzhen, and it is the first large-scale public set to provide explicit
bounding boxes delineating tuberculosis areas. It also declines the binary framing, dividing
images into healthy, active tuberculosis, latent (obsolete) tuberculosis, and sick-but-not
tuberculosis — a structure that forces a model to separate active tissue destruction from
healed granulomas.

> **[FIGURE 2.2]** — `fig_2_2_dataset_scale`.

The figure makes the point that matters: **annotation level, not corpus size, is what
gates the task.** NIH ChestX-ray14 [8] is roughly ten times larger than TBX11K and cannot train
a lesion detector, because its labels are image-level — and, as Section 2.3 notes, NLP-derived
at that. VinDr-CXR [9] carries boxes on all 18,000 of its images but has no tuberculosis label.
TBX11K is the intersection, and it is the only public dataset in it.

Two further resources are worth naming. **TBX-Att** [22] adds seven radiological attributes to
2,000 images, enabling attribute-assisted weak supervision as a cheaper substitute for
boxes. **ImageCLEF 2022** [23] moved the task into three dimensions with CT volumes annotated
for cavern detection.

### 2.1.3 Object detection architectures

Two lineages, read in dependency order rather than by date.

**Two-stage detectors** — R-CNN [24], Fast R-CNN [25], Faster R-CNN [12] — generate region proposals and
then classify and refine them. In chest radiograph studies they often show higher
sensitivity than single-stage alternatives, at a cost in speed.

**One-stage detectors** — YOLO [26], SSD [27], RetinaNet [10] — predict location and class in a single
pass. **RetinaNet is the recurring baseline in this literature**, and the reason is
**focal loss**: a tuberculosis lesion occupies a small fraction of the lung field, so
standard cross-entropy is dominated by easy background anchors. Focal loss down-weights
them directly. That is why this project adopted RetinaNet as its primary detector
(Section 3.3.1).

**The Feature Pyramid Network** [11] sits under both lineages and is routinely under-credited.
It is the main lever for small-lesion recall, and Section 4.8.2 shows small lesions are
where this task's remaining error lives.

⚠ **YOLOv8, the version used in this work, has no peer-reviewed publication.** It is a
software release; the methodology is cited to versions 1 through 4 [26] and the implementation
to the repository [14].

**Task-specific architectural work** has taken three directions. *PtbNet* [28] attacks small
objects with a bidirectional feature pyramid and specialised pooling, reporting a 5.0-point
gain in small-object average precision, and expands rare classes with diffusion-generated
synthetic images. *Anatomy-aware priors* — concatenating organ segmentation masks as extra
input channels — help CNN encoders substantially while barely helping transformer
backbones, which suggests self-attention already encodes spatial layout differently.
*Lightweight and edge deployment* is an active line, motivated by the fact that the disease
burden sits where GPU infrastructure does not: compressed YOLOv8 models running on
smartphone optics at 22.5 MB, and LightTBNet [29], are representative.

A separate body of work applies detection to **sputum smear microscopy** rather than
radiography, localising individual bacilli in Ziehl–Neelsen-stained slides. It is adjacent
to this project rather than comparable, and is noted only so the boundary is explicit.

### 2.1.4 Transformers and state-space models

The backbone lineage after CNNs runs ViT [30] → Swin [31] for classification and DETR [32] →
Deformable DETR [33] for detection, followed by the state-space line S4 [34] → Mamba [35] →
Vision Mamba [36] and VMamba [37].
The motivation for state-space models here is concrete: attention is quadratic in image
resolution, whereas a selective state-space model is linear while still modelling long-range
dependencies. *TB-YOLO-Mamba* [38] reports a 20 per cent parameter reduction and 13 per cent
fewer floating-point operations against its baseline on bacillus detection in sputum smears,
at 87.2 per cent average accuracy.

⚠ **What the evidence does and does not support.** The published comparisons at this data
scale generally favour CNN detectors, and Section 2.2.1 gives a concrete instance:
Deformable DETR is the *weakest* of the five reformed baselines on the TBX11K benchmark,
behind SSD, RetinaNet and Faster R-CNN. But those comparisons almost never hold the rest of
the pipeline fixed, which is itself gap 1 in Section 2.3. The honest statement is that
transformer and state-space detectors are not established as superior on a few hundred
annotated images, not that they have been shown inferior.

These backbones were surveyed and not trained here, for the reasons in Section 1.4.3.

### 2.1.5 Self-supervised pretraining on chest radiographs

Self-supervised learning removes the annotation bottleneck for representation learning by
training on unlabelled images. Two families matter here.

**Contrastive methods** (SimCLR [39], MoCo [40]) treat other images in the batch as negatives.
**MoCo-CXR** first documented why this is awkward on chest radiographs: the load-bearing
augmentation in the natural-image recipe is colour jitter, which is meaningless on
grayscale. A second objection applies to this corpus specifically and is developed in
Section 3.5.1 — NIH ChestX-ray14 is roughly 54 per cent no-finding, so a batch contains
many near-identical normal radiographs that a contrastive objective explicitly pushes apart.

**Non-contrastive methods** (BYOL [15], Barlow Twins [41]) need no negatives and therefore sidestep
both problems. That is why this project uses BYOL.

---

## 2.2 Comparative Analysis of Related Work

Two works are close enough to this one to require prose rather than a table row.

### 2.2.1 TBX11K and SymFormer — the benchmark this work is measured against

⚠ **These are two papers, not one, and they are cited separately.** Liu et al., *Rethinking
Computer-Aided Tuberculosis Diagnosis* (CVPR 2020) introduces the TBX11K dataset. Liu et
al., *Revisiting Computer-Aided Tuberculosis Diagnosis* (IEEE TPAMI 2024) [6] is the extended
journal version and introduces SymFormer. Every SymFormer figure quoted in this report comes
from the second.

**SymFormer** exploits the bilateral symmetry of the thorax, which is a heuristic human
radiologists use: pulmonary tuberculosis frequently presents unilaterally, so a lesion
disrupts left–right balance. It adds Symmetric Search Attention and a Symmetric Positional
Encoding to an existing detector, and can be attached to RetinaNet or Deformable DETR. The
mechanism suppresses false positives from structures that *are* symmetric — ribs, vascular
markings, the cardiac silhouette.

⚠⚠ **The benchmark reports two evaluation settings, and the distinction is load-bearing.**
`ALL` scores over the whole test set; `Only TB` scores over tuberculosis images alone. They
differ by 5 to 15 points on the same weights.

**Our metric maps onto `Only TB` × `Active TB` × AP<sup>bb</sup><sub>50</sub>.**

| method (backbone) | ALL | **Only TB** |
|---|---|---|
| SSD (VGG-16) | 50.5 | **63.7** |
| RetinaNet (R50-FPN) | 45.4 | **61.5** |
| Faster R-CNN (R50-FPN) | 53.3 | **58.7** |
| FCOS (R50-FPN) | 40.3 | **47.9** |
| Deformable DETR (R50-FPN) | 48.9 | **54.5** |
| SymFormer + Deformable DETR | 52.1 | **55.2** |
| SymFormer + RetinaNet (R50-FPN) | 62.0 | **67.1** |
| **SymFormer + RetinaNet (P2T-Small)** | 63.6 | **68.9** |

> **[FIGURE 2.3]** — `fig_2_3_published_tbx11k`. Both settings plotted, so the distinction
> cannot be lost again.

⚠ **A further caveat on the `ALL` column, recorded because this project got it wrong once.**
The `ALL` setting discards predicted boxes in images the model's own classification head
calls non-tuberculosis. It is therefore a **classifier-gated two-stage system**, not a raw
detector. Our detectors have no classification head, so an ungated number from our harness
is strictly harsher and does not bridge to that column.

**Two results in this paper corroborate findings this project reached independently, and
both are reported here rather than in Chapter 4 so that the credit is clear.**

**First, latent (obsolete) tuberculosis is a near-dead class for everyone.** On `Only TB`,
latent-TB AP<sup>bb</sup><sub>50</sub> ranges from 7.4 to 14.7 across all eight methods,
against 47.9 to 68.9 for active. Section 4.14 reports our obsolete-class average precision
at 0.160 to 0.271 across eleven runs and attributes it to 167 obsolete training boxes. The
published board says the same thing at larger scale: **this is a property of the task and
the annotation distribution, not of any one model.**

**Second — and this matters for how Chapter 1's contributions should be read — the
published baselines also collapse on external data.** Evaluated on Montgomery and Shenzhen
without retraining, the reformed baseline detectors' classification heads report:

| method | accuracy | AUC | sensitivity | **specificity** |
|---|---|---|---|---|
| SSD | 50.8 | 50.4 | 100.0 | **3.4** |
| RetinaNet | 49.3 | 49.7 | 100.0 | **0.5** |
| Faster R-CNN | 49.0 | 49.5 | 100.0 | **0.0** |
| FCOS | 48.8 | 49.0 | 99.5 | **0.0** |
| Deformable DETR | 81.3 | 83.5 | 92.9 | 70.1 |
| SymFormer + RetinaNet (P2T-S) | 85.8 | 87.4 | 93.4 | 78.4 |

Our own image-level classifier reaches 52.3 per cent accuracy at 100 per cent sensitivity
and **2.5 per cent specificity** on Shenzhen (Section 4.10.2). That is the same degenerate
"call everything tuberculosis" collapse, at almost the same numbers.

🔑 **The consequence for this report's claims, stated plainly.** The *observation* that
image-level chest-radiograph models collapse on external sources is **not new** — the
benchmark's own authors measured it and published it. What this project contributes is the
**mechanism**: that a logistic regression on eight numbers from the black background outside
the patient separates TBX11K's tuberculosis folder from its sick folder at AUROC 0.815, so
the image-level label is confounded with the acquisition folder (Section 4.10). To our
knowledge that diagnosis has not been published, and it is what Section 1.5's fifth
contribution should be read as claiming.

⚠ Note also that SymFormer's own classification head does **not** fully collapse, holding
74 to 78 per cent specificity externally. The confound is therefore not insurmountable, and
this report does not claim otherwise.

### 2.2.2 BarlowTwins-CXR — the same scaffolding, already published

This is the single most important related work for the pretraining arm, and it must be
positioned honestly rather than cited in passing.

| | BarlowTwins-CXR (2024) | this work |
|---|---|---|
| self-supervised method | Barlow Twins | BYOL (same family: non-contrastive) |
| backbone | ResNet-50 | ResNet-50 |
| self-supervised corpus | **NIH ChestX-ray14, 112,120** | **NIH ChestX-ray14, 112,120** |
| supervised stage | **VinDr-CXR** | **VinDr-CXR** |
| detector | Faster R-CNN + FPN | RetinaNet + FPN |
| final target | *stops at VinDr* | **→ TBX11K tuberculosis lesion detection** |

Their reported VinDr abnormality-localisation results (mAP50): no pretraining 0.1342,
ImageNet 0.2210, BarlowTwins-CXR **0.2502**.

**The scaffolding is identical and it is already published.** Two consequences follow, and
both shaped this project.

**The novelty claim has to move.** "In-domain self-supervision → VinDr → chest radiograph
detection" is done, and it is positive. What remains unclaimed is the **final transfer stage
onto tuberculosis lesion detection**, which they never attempt, and specifically whether a
self-supervised gain measured on 18,000 images survives transfer to a 559-image,
single-disease, lesion-level task. That is a legitimate open question, and Chapter 4 answers
it: the gain does not survive.

**Their effect size set the expectation before we ran anything.** A gain of 0.029 mAP50 on
18,000 images sits almost exactly on this project's ±0.025 significance threshold
(Section 3.6.3). Any claim in that region needs multiple seeds, and a gain measured on
18,000 images was at least as likely to shrink on 559 as to grow. Recording that expectation
in advance is what makes the null result in Section 4.6 a measurement rather than a
disappointment.

### 2.2.3 Comparative table

| work | dataset | annotation | task | architecture | pretraining | reported metric | test set | third-party reproducible |
|---|---|---|---|---|---|---|---|---|
| Liu et al., CVPR 2020 | TBX11K | boxes | detection + classification | SSD / RetinaNet / Faster R-CNN | ImageNet | AP<sup>bb</sup><sub>50</sub> | official withheld (294 TB) | server retired |
| Liu et al., TPAMI 2024 [6] | TBX11K | boxes | detection + classification | SymFormer (+RetinaNet / D-DETR) | ImageNet | AP<sup>bb</sup><sub>50</sub> **68.9** | official withheld | server retired |
| BarlowTwins-CXR, 2024 [17] | NIH → VinDr | boxes (VinDr) | abnormality localisation | Faster R-CNN + FPN | Barlow Twins on NIH | mAP50 **0.2502** | VinDr split | yes |
| PtbNet [28] | private DR | boxes | detection, few-shot | RetinaNet + BiFPN+ | — | AP 28.2 | private | no |
| PaliGemma-CXR, 2025 [42] | Uganda cohort (1,149) | boxes, masks, text | multi-task multimodal | vision-language model | — | mAP 19.4 / 16.0 | private | no |
| TB-YOLO-Mamba [38] | sputum smear | boxes | bacillus detection | YOLO + state-space | — | 87.2% accuracy | — | no |
| **this work** | **TBX11K** | **boxes** | **detection + audit** | **RetinaNet / YOLOv8 / Faster R-CNN** | **COCO, BYOL(NIH), VinDr** | **AP<sup>bb</sup><sub>50</sub> 73.9** | **sealed 121, carved from trainval** | **yes — code and split published** |

⚠ **The final row is not comparable to the first two on the metric**, for the reason
Section 4.4 states in full: their test set is the withheld official 294 images and ours is a
121-image partition carved from the public trainval portion. It is included so the
methodological differences are visible in one place, not to assert a ranking.

---

## 2.3 Research Gap

Five gaps. The first four motivated the work; the fifth is what the work found.

**1. Architectures are not compared on a common footing.** Different partitions,
resolutions, augmentations and average-precision conventions, varied together. Section 4.2.2
measures the last of these and shows the convention gap alone is *model-specific*, ranging
from 0.0003 to 0.065 on our own models, so no constant correction exists. Two figures from
two papers are not comparable unless both came from the same scoring code.

**2. Many of the strongest results are on closed data.** Commercial tuberculosis screening
systems report on private cohorts. Of the works in Section 2.2.3, four of six cannot be
re-run by a third party, and the two that could be — the TBX11K benchmark entries — are now
unreachable because the evaluation server was retired at the end of 2025.

**3. Several public corpora carry defects that propagate into results built on them.**
NIH ChestX-ray14's labels are extracted from radiology reports by natural-language
processing rather than read from the images, with estimated 5 to 10 per cent noise, and the
corpus has documented patient-level overlap between partitions. A result obtained on it is
evidence about that corpus.

**4. Learnable, differentiable preprocessing is essentially unused in this domain.** A
literature search found no work applying a differentiable photometric front-end, trained on
the detection loss, to tuberculosis radiographs. The nearest published work [43] fixes an
adaptive preprocessing pipeline in advance rather than learning it.
⚠ **Keep this claim narrow.** Differentiable augmentation *search* — AutoAugment [44],
DADA [45], Faster AutoAugment [46] — is a mature field in general vision. What is unclaimed is the
application to this task, and specifically the formulation in Section 3.5.2, which trains on
the training loss alone because the 119-image validation set is already fully spent.

**5. The benchmark's own image-level labels have not been audited.** The *collapse* on
external data is documented, as Section 2.2.1 shows. The *cause* is not. No published work
we found tests whether a TBX11K image-level result can be produced without using any
anatomy. Section 4.10 does, and the answer reframed this project.

---

## 2.4 Motivation for the Proposed Work

The gaps above determine the shape of Chapter 3 directly.

Gaps 1 to 3 mean the first thing worth building is not a model but a **measurement
apparatus**: one partition, one metric, one scoring implementation, and a noise floor
measured before any result is interpreted. Without it, no comparison drawn here would be
worth more than the incomparable comparisons already in the literature.

Gap 4 identifies a technique worth implementing and measuring honestly, given that the
expected outcome — set by BarlowTwins-CXR's effect size sitting on our significance
threshold — was a tie.

Gap 5 is the one that could not have been planned for. It arrived as an anomaly, a perfect
image-level score on a task where radiologists reach 68.7 per cent, and auditing it rather
than recording it is what produced the result the report now rests on.
