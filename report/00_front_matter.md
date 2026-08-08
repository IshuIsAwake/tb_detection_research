# Preliminary Pages

These follow the institute's shared template. Everything here that is a form rather
than prose is left as a fill-in.

---

## Cover Page

> **[TO FILL]** — use the institute's supplied cover template. Fields:
>
> - Title: **Tuberculosis Lesion Detection on Chest X-rays: An Equal-Footing Benchmark
>   of CNN Detectors, and What the Benchmark's Labels Are Actually Measuring**
>   *(working title — alternatives at the end of this file)*
> - Degree / programme / department
> - Student name: Ishan Batra
> - Supervisor name and designation
> - Institute name and logo
> - Month and year of submission: August 2026

---

## Certificate from Supervisor

> **[TO FILL]** — institute's standard certificate text, signed. Nothing to draft here.

---

## Student Declaration

> **[TO FILL]** — institute's standard declaration text. If it asks for a statement of
> originality, the honest version is: all code, experiments and measurements in this
> report were produced by the author; the datasets (TBX11K, NIH ChestX-ray14, VinDr-CXR,
> Shenzhen, Montgomery) are public and are cited; pretrained weights used as
> initialisation (torchvision COCO detection weights) are cited; third-party libraries
> are listed in Chapter 3.

---

## Acknowledgement

> **[TO FILL]**

---

## Abstract

> **Target: 250–400 words.** Draft below is 340 words. It deliberately leads with the
> measurement rather than with a headline accuracy, because the strongest result in this
> work is a negative one about the benchmark. Rewrite freely, but keep the two numbers
> in the third paragraph — they are the spine of the whole report.

Tuberculosis remains the world's deadliest single infectious disease, with 10.7 million
new cases and 1.23 million deaths in 2024. Chest radiography is the practical screening
tool in high-burden settings, and computer-aided detection is attractive there because
the burden falls where trained radiologists are least available. This work studies TB
lesion **detection** — drawing a box around the diseased tissue — rather than image-level
classification, using the TBX11K benchmark.

The first contribution is a common measurement harness. Three CNN detector families
(YOLOv8, RetinaNet, Faster R-CNN) were trained and scored on one frozen split, one metric
and one scoring implementation, so that architecture comparisons are not confounded by
evaluation differences. The harness's own noise was measured from replicate runs
(σ ≈ 0.010 mAP50), which fixed a significance bar of ±0.025 that every later claim is
judged against. Against that bar, four pretraining chains, six backbone freeze depths and
three augmentation policies — ten configurations in total — fall inside a single ±0.01
band. Initialisation, freeze depth and augmentation do not move this task at this data
scale; 559 training images do.

The second contribution is an audit of the benchmark itself. A logistic regression on
eight numbers taken from the black background outside the patient, with no anatomy
present, separates TBX11K's TB folder from its sick folder at AUROC 0.815. The
image-level label in TBX11K is confounded with the folder an image came from. A
classifier that scores AUROC 1.000 in-domain drops to 52.3% against a 51.1% baseline on
Shenzhen chest X-rays — chance. The detector, evaluated on the same images, reaches
AUROC 0.955 and places its top box on the side of the lung the radiologist named in
90–94% of cases. The mechanism is that the detector trains on positive images only, so it
never saw a negative image carrying a label and the shortcut was never available to it.

Two under-used techniques were implemented and measured: self-supervised BYOL
pretraining on 112,120 unlabelled chest X-rays, and a differentiable photometric
preprocessing front-end trained end-to-end on the detection loss. Both are reported as
honest nulls, with the mechanism for each.

**Keywords:** tuberculosis, chest X-ray, object detection, RetinaNet, self-supervised
learning, dataset shortcut, external validation, TBX11K

---

## Table of Contents

> **[TO FILL]** — generate in Word after the chapters are pasted in
> (References → Table of Contents). Do not hand-type it.

---

## List of Figures

> **[TO FILL]** — generate in Word. Figure numbering used in the drafts is
> `<chapter>.<n>` (Figure 1.1, Figure 4.7, …) and matches the cell names in
> `report/figures/make_figures.ipynb`.

---

## List of Tables

> **[TO FILL]** — generate in Word. Same numbering scheme.

---

## List of Abbreviations

| Abbreviation | Expansion |
|---|---|
| AI | Artificial intelligence |
| AMP | Automatic mixed precision |
| AP | Average precision |
| AUROC | Area under the receiver operating characteristic curve |
| BN | Batch normalisation |
| BYOL | Bootstrap Your Own Latent (a self-supervised learning method) |
| CAD | Computer-aided detection / diagnosis |
| CLAHE | Contrast-limited adaptive histogram equalisation |
| CNN | Convolutional neural network |
| COCO | Common Objects in Context (dataset and its AP convention) |
| CV | Cross-validation |
| CXR | Chest X-ray (chest radiograph) |
| DETR | Detection Transformer |
| FN / FP | False negative / false positive |
| FPN | Feature Pyramid Network |
| GT | Ground truth |
| HIV | Human immunodeficiency virus |
| IoU | Intersection over union |
| LMIC | Low- and middle-income country |
| mAP | Mean average precision |
| mAP50 | Mean average precision at IoU threshold 0.5 |
| MDR-TB | Multidrug-resistant tuberculosis |
| NAAT | Nucleic acid amplification test |
| NIH | National Institutes of Health (here, the ChestX-ray14 dataset) |
| NMS | Non-maximum suppression |
| RPN | Region Proposal Network |
| SSD | Single Shot MultiBox Detector |
| SSL | Self-supervised learning |
| SSM | State space model |
| TB | Tuberculosis |
| TPP | Target Product Profile (WHO) |
| TTA | Test-time augmentation |
| ViT | Vision Transformer |
| VOC | Visual Object Classes (annotation format) |
| WHO | World Health Organization |
| YOLO | You Only Look Once |

---

## Title alternatives

Kept here so the choice is deliberate. All are honest about what the work found.

1. *Tuberculosis Lesion Detection on Chest X-rays: An Equal-Footing Benchmark of CNN
   Detectors, and What the Benchmark's Labels Are Actually Measuring*
2. *An Honest Benchmark for TB Lesion Detection: Why the Detector Transfers and the
   Classifier Does Not*
3. *Detecting Tuberculosis Lesions in Chest Radiographs: Equal-Footing Evaluation of CNN
   Detectors, Self-Supervised Pretraining, and Learnable Preprocessing*
