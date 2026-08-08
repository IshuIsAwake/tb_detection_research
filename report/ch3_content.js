/**
 * Chapter 3 — Proposed Methodology.
 *
 * Receives the block helpers from build_docx.js rather than importing docx itself,
 * so there is one definition of each helper and one place to change formatting.
 *
 * The prose here is the authority for the .docx; report/03_methodology.md is the
 * drafting copy. There is no generator between them — an edit must be made in both.
 *
 * Numbered-list instances: Chapter 1 uses 0–2, Chapter 4 uses none, this chapter
 * uses 20+.
 */

module.exports = function chapter3({ CHAPTER, H2, H3, P, BULLET, NUMBERED, TOFILL, FIGURE, TABLE, MONO }) {
  return [
    ...CHAPTER(3, "Proposed Methodology"),

    P("A principle governs what this chapter spends space on. Focal loss, smooth-L1 regression, intersection-over-union, anchor assignment and non-maximum suppression are established work. Each is stated in a line or two and cited; none is re-derived. Reproducing a page of standard detector algebra would add length without adding contribution, and would misrepresent whose work it is.", { lead: true }),
    P("The space saved goes to the parts that are genuinely this project's: the partition protocol and the invariant that protects it, the significance threshold and how it was derived, the ablation discipline, the cross-validation design, and the two confidence-free statistics. Those constitute the methodological contribution, and Chapter 4 depends on every one of them."),

    // ── 3.1 ──────────────────────────────────────────────────────────────────
    H2("3.1  Research Methodology"),
    P("The work proceeded in four phases, and the ordering was itself a decision.", { lead: true }),
    NUMBERED("**Build the measurement apparatus first** — one partition, one metric, one scoring implementation — before any model worth comparing existed.", 20),
    NUMBERED("**Measure the apparatus's own variability**, and derive a significance threshold from it.", 20),
    NUMBERED("**Ablate one axis at a time** against that threshold, with every other factor matched.", 20),
    NUMBERED("**Verify the result outside the training distribution** — rotating folds, then external sources, then an audit of the benchmark's own labels.", 20),
    P("Two rules governed every decision and are stated here because Chapter 4 applies them constantly.", { lead: true }),
    P("**The significance threshold is fixed before an experiment runs**, and it applies to this project's own earlier claims as well as to new ones. Section 3.6.3 derives it."),
    P("**A retracted finding is struck through, not deleted.** Several results in Chapter 4 were recorded and then retired by a later measurement. Preserving the retraction alongside the correction is more useful than a clean-looking table, because in three cases the reason a reading was wrong generalised beyond the experiment that produced it — most importantly, that sign agreement on a calibration-dependent metric is not evidence."),

    // ── 3.2 ──────────────────────────────────────────────────────────────────
    H2("3.2  System Architecture and Framework"),
    H3("3.2.1  The Two-Stage Pipeline"),
    P("The system is an image-level classifier followed by a single-class lesion detector.", { lead: true }),
    ...FIGURE("fig_3_1_pipeline", "3.1", "The two-stage pipeline. The note beneath each stage records what that stage can and cannot affect, which is a consequence of how the evaluation metric is defined rather than a design preference."),
    P("**Stage 1** is a ResNet-50 classifier over four categories — healthy, sick-but-not-tuberculosis, active tuberculosis and obsolete tuberculosis. It performs two jobs: gating, by rejecting images with no tuberculosis, and labelling, by assigning active against obsolete at the image level.", { lead: true }),
    P("**Stage 2** is a RetinaNet detector run in single-class mode, with the two lesion types merged into one lesion class. Its objective is **recall**: to find every lesion."),
    P("**What each stage can and cannot affect** follows from how the metric is defined, and getting it wrong wastes computation. Detection average precision is scored on the tuberculosis positives only, because the evaluation set is built from the test-positive identifiers. Therefore:"),
    BULLET("**The stage-1 gate cannot raise detector average precision.** It filters negatives, which are not scored, and can only cost recall by discarding a tuberculosis image. Its prize is system specificity, which is a different scoreboard."),
    BULLET("**A crop-level rescorer can raise it**, through precision, since average precision is the area under a precision-recall curve. The effect is real but bounded, and precision was never the bottleneck."),
    BULLET("**Neither classifier stage adds recall.** A classifier can only reject or re-rank what the detector has already produced. Only the detector moves recall, which is why the detector received the overwhelming majority of the computation."),

    H3("3.2.2  The Single-Class Detector, and What Happened to Stage Three"),
    P("A third stage was originally planned: a per-lesion classifier assigning active against obsolete to each detected box. It was eliminated on a measurement rather than an assumption. Only 30 of 799 annotated images contain both lesion types, and only 11 of 179 sealed test boxes lie in mixed images, so assigning one label per image and letting every box inherit it loses zero active boxes. The full counts appear in Section 4.13.", { lead: true }),
    P("**The stage had two jobs and only one is genuinely unnecessary.** Labelling is unnecessary. Rescoring is not — Section 4.9 shows the remaining error is ranking rather than detection. Any statement that stage three was dropped must say which job was dropped. It returned as a crop-level rescorer, described in Section 3.5.3."),
    P("Merging the classes is safe for a second and independent reason established in Section 4.14: across all eleven two-class runs the detector **localises obsolete lesions adequately, at 28 to 33 of 37, and merely mislabels them.** Merging therefore discards nothing the detector was doing well."),

    // ── 3.3 ──────────────────────────────────────────────────────────────────
    H2("3.3  Algorithms and Models Used"),
    P("Each architecture is described in the same shape: what it is, the one design property that matters for this task, the citation, and the configuration actually used.", { lead: true }),

    H3("3.3.1  RetinaNet with a ResNet-50 FPN Backbone — the Primary Detector"),
    P("A one-stage, anchor-based detector [10]. Its relevant property is **focal loss**, which down-weights the loss contribution of easy background anchors so that a small number of foreground examples are not drowned out. That is this task's imbalance in an extreme form: a 512 × 512 chest radiograph produces tens of thousands of anchors against a mean of 1.5 lesions per positive image, with a median of 1 and a maximum of 4.", { lead: true }),
    P("The backbone is a ResNet-50 [13] with a Feature Pyramid Network [11]. The pyramid is the component that matters most for small-lesion recall, and it is easily under-credited relative to the backbone."),
    P("Configuration: the torchvision retinanet_resnet50_fpn_v2 model, initialised from COCO detection weights, at 512 × 512, batch size 8 with gradient accumulation of 2, frozen backbone batch normalisation with recalibration over 50 batches, and a 500-step learning-rate warm-up."),
    P("**The v2 model contains 53 genuine batch-normalisation layers**, unlike v1, which uses frozen batch normalisation throughout. This is not an incidental detail: it is the root of two voided result sets and one silent divergence, all described in Section 4.16."),

    H3("3.3.2  YOLOv8 — the One-Stage Baseline"),
    P("An anchor-free one-stage detector, used through the Ultralytics implementation. It provided the project's first baseline and its locked champion configuration.", { lead: true }),
    P("**YOLOv8 has no peer-reviewed publication.** It is a software release. The implementation is cited to the repository and the methodology to the version 1 to 4 papers; there is no YOLOv8 paper to cite."),
    P("Its evaluation implementation uses a different average-precision convention, and the difference is model-specific. Section 4.2.2 quantifies it. Every YOLO figure reported in this work was rescored through the common implementation."),

    H3("3.3.3  Faster R-CNN — the Two-Stage Baseline"),
    P("A two-stage detector: a region proposal network generates candidates and a second head classifies and refines them. It was included so that the architecture comparison spans both detector families. It was dropped after the benchmark in Section 4.4, having been weakest on every axis measured; at 43 million parameters it overfits 559 training images.", { lead: true }),

    H3("3.3.4  ResNet-50 Classifier — Stage One"),
    P("A four-way classifier over healthy, sick-non-tuberculosis, active and obsolete.", { lead: true }),
    P("**The architecture was forced rather than chosen.** The self-supervised artifact is a ResNet-50 trunk, so adopting a ConvNeXt or Mamba backbone would mean discarding the entire pretraining chain on which stage two depends. This is stated because describing it as a selection would misrepresent a constraint as a design decision."),
    P("The model is selected on AUROC for tuberculosis against sick-non-tuberculosis, which is the genuinely difficult contrast. Discriminating tuberculosis from healthy images is easy, and selecting on it would conceal failure. Chapter 4 shows that even the difficult contrast was compromised, for reasons unrelated to the architecture."),

    // ── 3.4 ──────────────────────────────────────────────────────────────────
    H2("3.4  Data Collection and Pre-processing"),
    H3("3.4.1  Dataset Survey and Selection"),
    P("Eight public chest radiograph datasets were surveyed before any training was undertaken. The full survey appears in Appendix A; the table below is the decision-relevant summary.", { lead: true }),
    ...TABLE("3.1", "Public chest radiograph datasets surveyed, and the role each was given in this work.",
      ["Dataset", "TB images", "Annotation", "Boxes", "Access", "Role here"],
      [
        ["**TBX11K**", "~800 (1,211 boxes)", "Class + boxes, active/obsolete", "Yes", "Free", "**Primary — training and evaluation**"],
        ["**NIH ChestX-ray14**", "none", "14 findings, image-level", "~880 only", "Free", "**Self-supervised pretraining**"],
        ["**VinDr-CXR**", "none", "14 findings, boxes throughout", "Yes", "Free", "**Supervised detection pretraining**"],
        ["**Shenzhen**", "336", "Image class; masks added later", "No", "Free", "**External test set**"],
        ["**Montgomery**", "58", "Image class + lung masks", "No", "Free", "**External test set**"],
        ["NIAID TB Portals", "5,000+", "Class, ~22% finding-level", "Partial", "DUA", "Not used — access"],
        ["NIAID lesion segmentation", "~6,328", "Pixel masks", "No", "DUA", "Not used — access, one annotator"],
        ["Rahman / Kaggle TB", "700 free", "Image class only", "No", "Free", "Not used — compiled from the above"],
      ], [2.6, 1.5, 2.6, 1.0, 1.4, 2.6]),
    P("**TBX11K is the only public dataset carrying both bounding boxes and tuberculosis subtype labels.** That is the entire reason this project studies detection rather than classification: without box-level annotation the task cannot be trained or measured.", { lead: true }),
    P("Three datasets were rejected for reasons worth recording. NIAID TB Portals and its segmentation repository are the richest sources available but require a data use agreement that could not be obtained within the project timeline. The Rahman collection is compiled from the other sources rather than original, so it contributes no independent evidence."),
    P("**NIH ChestX-ray14's labels are extracted from radiology reports by natural-language processing rather than read from the images**, with an estimated 5 to 10 per cent label noise, and the corpus has documented patient-level overlap between partitions. It is used here **only for self-supervised pretraining, where the labels are never consulted**, which sidesteps both problems entirely. That is the justification for using it despite the known defects, and it should not be read as an endorsement of its labels."),

    H3("3.4.2  TBX11K in Detail"),
    P("11,200 chest radiographs at 512 × 512, distributed as 6,600 training, 1,800 validation and 3,302 test images. **The test labels are withheld for an online competition server**, so all work here uses the 8,400 images whose labels are public.", { lead: true }),
    P("Of those, **800 images carry a tuberculosis diagnosis and 799 carry lesion boxes.** One tuberculosis image has no annotation and is therefore not a detection positive. The expected count is 799; this matches the source paper's description and is not a defect."),
    P("Two lesion classes are used: ActiveTuberculosis and ObsoletePulmonaryTuberculosis. The annotation file declares a third category, PulmonaryTuberculosis, which is never populated."),
    ...TABLE("3.2", "Lesion annotations in the public portion of TBX11K, counted from the COCO annotation file.",
      ["Class", "Boxes", "Images carrying at least one"],
      [
        ["ActiveTuberculosis", "972", "660"],
        ["ObsoletePulmonaryTuberculosis", "239", "169"],
        ["**Total**", "**1,211**", "**799**"],
      ], [4, 2, 3]),
    P("**The bounding-box coordinates come from the COCO annotation file, not the VOC XML.** The JSON is in 512 × 512 coordinates matching the distributed images; the XML carries the original clinical resolution, approximately 2,840 pixels. Feeding XML coordinates to a 512-pixel image silently produces boxes that are entirely wrong without raising any error. This is recorded because it is a reproducibility trap for anyone else using this dataset.", { lead: true }),
    P("The lesion size distribution is what makes the small-lesion result in Section 4.8.2 legible. Size bands follow the convention used throughout this work — fractions of image area, rather than the COCO absolute thresholds."),
    ...TABLE("3.3", "Ground-truth boxes by size band. Bands are defined as fractions of image area.",
      ["Band", "Definition", "Boxes"],
      [
        ["Small", "< 1% of image area", "**49**"],
        ["Medium", "1–5%", "498"],
        ["Large", "> 5%", "664"],
      ], [2, 4, 2]),
    ...FIGURE("fig_3_4_lesion_sizes", "3.2", "Distribution of ground-truth lesion size as a fraction of image area, and the resulting size bands. Only 49 of 1,211 boxes fall in the small band, and recall on that band is approximately 0.29 for every configuration tested."),
    P("Only 49 of 1,211 boxes are small, and recall on that band is approximately 0.29 for every configuration tested. A band that small cannot be repaired by rebalancing a loss function; it is a resolution and data problem.", { lead: true }),

    H3("3.4.3  Supporting Datasets"),
    P("**NIH ChestX-ray14** — 112,120 frontal radiographs, used for self-supervised pretraining only.", { lead: true }),
    P("**VinDr-CXR** — 18,000 radiographs with radiologist bounding boxes for 14 abnormality classes, the highest annotation quality of any public chest radiograph dataset, with three radiologists per training image. The 3,000 unlabelled test images are **dropped rather than converted into negatives**, leaving 15,000 images of which 4,394 carry boxes and 10,606 are negatives."),
    P("VinDr supervises generic thoracic abnormality rather than tuberculosis. Pretraining on it teaches the model to localise any lung abnormality, which is a good prior for finding a lesion and potentially the wrong one for deciding that a lesion is tuberculosis rather than something else. Section 4.12 reports this as a hypothesis rather than a finding, because it is underpowered."),
    ...TABLE("3.4", "External test sets. All 472 images were verified disjoint from the frozen partition and were never trained on.",
      ["Source", "n", "TB", "Normal"],
      [
        ["Shenzhen", "327", "167", "160"],
        ["Montgomery", "73", "31", "42"],
        ["DA + DB", "72", "22", "50"],
      ], [3, 1.4, 1.4, 1.6]),
    P("These are TBX11K's own 512 × 512 bundle of Shenzhen and Montgomery, so they share TBX11K's downsampling. They test transfer to a new population and scanner, not to a new preprocessing. Section 4.11.3 states the consequence.", { lead: true }),
    P("**No public source carries both tuberculosis and sick-but-not-tuberculosis images from a single acquisition pipeline.** This was checked against the full survey, and it is why the external evaluation can only test tuberculosis against normal — the less demanding contrast."),

    H3("3.4.4  The Frozen Partition — Protocol and Invariant"),
    P("The 799 positives are partitioned once, 70 / 15 / 15, stratified by lesion composition, giving 559 training, 119 validation and 121 sealed test images. To these are added 240 sealed negatives — 120 sick-non-tuberculosis and 120 healthy — drawn from the roughly 3,800 available of each and reserved so that screening specificity can be measured. The sealed test set is therefore 361 images.", { lead: true }),
    ...FIGURE("fig_3_2_split", "3.3", "The frozen partition. The detector trains on the 799 annotated positives only; the 240 sealed negatives never enter detector training and exist so that screening specificity can be measured on the sealed set."),
    P("**The negatives never enter detector training.** An early experiment established that adding negatives to detector training caps sensitivity at approximately 60 per cent, so the detector trains on positives only. That decision was made for detection quality, and Section 4.11 shows it had a consequence nobody anticipated: it is precisely why the detector never had access to the provenance shortcut.", { lead: true }),
    P("**A leakage rule is recorded inside the partition file itself:** the 240 sealed negative identifiers are reserved, and any future experiment adding negatives to training must draw from the remainder. Reusing them would leak the sealed test set."),
    P("**The partition file must never be regenerated, and this is not a convention but a consequence of non-determinism.** The stratified shuffle seeds from a string hash, and Python randomises string hashing per process unless the seed is set before interpreter start. Measured across three consecutive runs on the same machine, one key hashed to **186, 201 and 516**. A rebuild therefore deals a different sealed test set, so images sealed on the development machine become training data on a remote one. The stored file is the authority, and a missing file raises a halt rather than triggering a rebuild."),

    H3("3.4.5  Pre-processing and Augmentation"),
    P("Images are used at their distributed 512 × 512 resolution with the model's own ImageNet mean and standard deviation normalisation. No contrast enhancement is applied by default; Section 4.10.1 measures contrast-limited adaptive histogram equalisation and global histogram equalisation and finds both actively harmful for the purpose that would have motivated them.", { lead: true }),
    P("Three augmentation policies were used, each a named configuration so that a run's policy is recoverable from its result file: **geo**, comprising horizontal flip, small-angle rotation, scale and translation; **mosaic**, compositing four images into one training sample; and **mosaic with mixup**, adding a weighted blend of two composites. Section 4.5.3 ablates all three."),
    P("Horizontal flip is retained despite chest radiographs having a definite laterality, because the detector is a lesion finder rather than a side classifier. Any analysis that reads laterality — the external localisation study in Section 4.11.2 — is run on unflipped images and asserts the display convention in code rather than in a comment."),

    // ── 3.5 ──────────────────────────────────────────────────────────────────
    H2("3.5  Components Specific to This Work"),
    P("Three components are not off the shelf. All three are reported as null or partial results in Chapter 4; this section describes them as implemented methods and leaves Chapter 4 to deliver the outcome.", { lead: true }),

    H3("3.5.1  The Self-Supervised Pretraining Chain"),
    P("COCO to BYOL on NIH ChestX-ray14 to VinDr-CXR to TBX11K, on a ResNet-50 trunk, evaluated in all four combinations.", { lead: true }),
    ...FIGURE("fig_3_3_pretrain_chain", "3.4", "The four pretraining chains ablated in Section 4.5.1. Every chain terminates at the same TBX11K fine-tune, so the chains differ only in what the trunk saw first. The transfer sizes differ: the self-supervised stage hands over the trunk alone, whereas the VinDr stage hands over the trunk and the feature pyramid."),
    P("**Why BYOL rather than a contrastive method.** BYOL is non-contrastive and requires no negative pairs, which matters here. A contrastive objective treats other images in the batch as negatives, but NIH ChestX-ray14 is approximately 54 per cent no-finding, so a batch of 64 contains roughly 34 near-identical normal radiographs that the objective would explicitly push apart. Its other load-bearing augmentation is colour jitter, which is meaningless on grayscale. Both objections are raised first by MoCo-CXR and both are decisive for this corpus.", { lead: true }),
    P("**Why ResNet-50.** It is BYOL's reference configuration, at 23.5 million parameters with a 2,048-dimensional embedding and projection heads at 0.49 times the encoder against the reference 0.45. An earlier attempt used a 1.27-million-parameter backbone with a 256-dimensional embedding and heads 1.65 times the encoder, far outside the validated envelope, and cost two failed runs."),
    P("**Verifying the artifact before trusting it.** The pretraining output loads as 318 tensors with none missing and none unexpected. Convergence was established rather than assumed: the embedding standard deviation held at 116.5, 117.3 and 117.1 per cent of the reference value across epochs 10 to 18, which is convergence with preserved spread."),
    P("**The collapse-detection rule, because the obvious check is wrong.** Representation collapse in BYOL is directional: the encoder learns a scaled version of a single direction, so the raw encoder output spread **rises**, measured from 0.069 to 1.98, while every normalised embedding converges to a single point. Judging on the raw output therefore reports a collapsing run as healthy, which happened once on this project. The projection standard deviation is the statistic to judge on."),
    P("**Batch-normalisation recalibration is load-bearing rather than cosmetic.** The self-supervised stage was trained on raw pixel inputs in the unit interval, justified at the time by the framework then in use. That rationale did not survive the move to torchvision, which normalises with ImageNet statistics, so a genuine distribution shift sits at the transfer boundary. The first convolution has no bias, so the shift is affine and a correct batch-norm re-estimate absorbs it. Measured across pretraining, batch-normalisation statistics drift **36 times more than the weights**. Recalibration must also run through the model's own preprocessing transform; calling the backbone directly skips normalisation and estimates the statistics in the wrong input regime, which voided one early result pair."),

    H3("3.5.2  The Learnable Photometric Front-End"),
    P("Three scalar parameters — gamma, contrast about the per-image mean, and unsharp-mask strength — applied through Kornia [19] before the detector, bounded by a hyperbolic tangent, **initialised to the identity**, in their own optimiser group at one tenth of the learning rate with **weight decay set to zero**.", { lead: true }),
    P("Three design decisions require their reasoning stated, because each is the kind of thing a reviewer asks about."),
    P("**Weight decay is zero deliberately.** Decaying these parameters toward zero is decaying them toward the identity transform, which would build in a prior that the method does nothing and would render a null result unfalsifiable."),
    P("**Trained on the training loss only, with no validation search.** The standard formulation for learnable augmentation — AutoAugment and its differentiable successors — searches a policy against a validation signal. The 119-image validation set here already has exactly one job, namely selecting the best checkpoint. Searching against it spends that signal twice, after which checkpoint selection is no longer honest and no clean signal remains with which to detect the problem. At a standard deviation of approximately 0.010 on 119 images such a search would also largely fit noise. **That, rather than computation, was the blocker.**"),
    P("**Photometric only, never geometric, and never on the self-supervised stage.** Photometric transforms do not move bounding boxes, so there is no box-geometry mathematics to get wrong, which is a real saving. And a self-supervised objective rewards invariance to augmentation, so minimising it with respect to the augmentation has a trivial degenerate optimum, namely the identity. Applying this to the BYOL stage would require an adversarial formulation."),
    P("One implementation hazard is worth recording as a method note: the derivative of x raised to the power gamma, with respect to gamma, involves the natural logarithm of x, which is undefined at zero, and chest radiographs are full of exact-zero background. The loss remains finite while the gradient does not, so the run fails an epoch later resembling an ordinary divergence. Inputs are clamped before the power."),

    H3("3.5.3  The Crop-Level Rescorer"),
    P("A ResNet-50 classifier over padded lesion crops, assigning active against obsolete per box — stage three, returned in its rescoring role. It uses 851 training crops, of which 684 are active and 167 obsolete, each padded by the greater of 12 pixels and 0.15 times the longest side so that the classifier sees context rather than a bare lesion, with boxes jittered to imitate detector output rather than ground truth.", { lead: true }),
    P("**Why this can work where the image-level classifier could not.** Active and obsolete lesions both originate from the same source directory, so the provenance signature that Chapter 4 shows dominates every other image-level contrast is **constant across this task and carries zero information**. It is the one uncontaminated image-level contrast in TBX11K."),
    P("**Balanced sampling with an identical augmentation policy on both classes.** Augmenting only the minority class would make the augmentation itself the class cue — a self-inflicted shortcut of exactly the kind Section 4.10 concerns."),
    P("**Fusion is soft and the training prior is undone.** Each box emits both hypotheses weighted by the classifier's probabilities, because average precision integrates over confidence and a hard label discards exactly the signal the metric rewards. Balanced sampling leaves the output prior at even odds when the truth is four to one, so the logarithm of the ratio of true class priors is added back to the temperature-scaled log-odds. The temperature is selected on validation; choosing it from the test sweep would constitute test-set tuning."),

    // ── 3.6 ──────────────────────────────────────────────────────────────────
    H2("3.6  Experimental Design"),
    P("This section, together with Section 3.4.4, constitutes the chapter's methodological contribution.", { lead: true }),

    H3("3.6.1  One Partition, One Metric, One Scoring Implementation"),
    P("Every model — every architecture and every configuration — is trained on the same frozen partition and scored by the same code. This is what makes a difference between two rows of a results table a difference between two models rather than between two evaluation procedures.", { lead: true }),
    P("**The judge is the sealed 361-image test set**, untouched by training. **Validation selects the best checkpoint only and is never used to compare models.** A 119-image validation set is too small to rank configurations, and using it for both purposes spends one signal twice."),

    H3("3.6.2  The Metric, Stated Exactly"),
    P("Single-class runs report lesion mAP50 over 179 merged ground-truth boxes. The earlier two-class board reports active mAP50 over 142 boxes.", { lead: true }),
    P("**The two are not comparable and a cell from one must never appear on the other.** Three scoreboards are live in this report — the sealed 361-image single-class board over 179 boxes, the cross-validation folds over 799 positives, and the two-class active board over 142 boxes — and every table in Chapter 4 names which one it is on."),
    P("mAP50 is used rather than mAP50-95, because localisation intersection-over-union sits between 0.72 and 0.75 throughout and box quality was never the bottleneck. Two guardrails are watched but not optimised: medium-lesion recall and localisation intersection-over-union."),
    P("Figures quoted externally or compared against the literature must come from the common scoring path in the COCO 101-point convention. Section 4.2.2 shows the offset from the alternative convention is model-specific and cannot be corrected by subtraction."),

    H3("3.6.3  The Significance Threshold"),
    P("Derived from three replicate pairs of an identical configuration, giving a mean absolute difference of 0.0112 and therefore a standard deviation of approximately 0.010. The adopted threshold is **±0.025**, approximately 2.5 standard deviations. Section 4.3 reports the derivation in full.", { lead: true }),
    P("**The discipline that follows from it.** Explore at a single seed to find a direction; confirm with three or more seeds before making a claim. A single-seed sweep of six configurations produces about 0.046 of range from noise alone, so **the maximum of a single-seed ladder carries no information**, and ladders are read by their shape."),

    H3("3.6.4  Ablation Protocol"),
    P("One axis varied at a time, every other factor matched, with the control run named explicitly in the results table. Three axes were ablated — pretraining chain, backbone freeze depth and augmentation policy — and pooled in Section 4.5.4.", { lead: true }),
    P("Configuration provenance is written into every result file: whether batch-normalisation recalibration was requested and applied, the gradient-clipping norm and the number of steps on which it bound, the optimiser step count, the warm-up length, the mixed-precision data type, and the count of non-finite batches skipped. This exists because **every remote failure on this project had the same shape: a treatment and a control that silently disagreed on one setting that nobody had recorded.**"),

    H3("3.6.5  Cross-Validation as an Evaluation Protocol"),
    P("Five rotating disjoint test folds over all 799 positives, stratified identically to the frozen partition and verified disjoint with zero training-test intersection. Across the five runs **every positive is tested exactly once**, so the effective test set is 799 images rather than 121.", { lead: true }),
    P("This is cross-validation used as an evaluation protocol, not as a variance estimate. The variance estimate comes from replicate pairs, as described in Section 3.6.3; these are different things."),
    P("**Results are reported as paired per-fold differences with sign agreement**, because every configuration runs the same folds and pairing cancels the fold-difficulty term, which dominates the unpaired spread. A real effect points the same way on every fold."),
    P("**But sign agreement counts only on a metric the confound cannot move.** Section 4.8.1 records a case in which five-of-five agreement was produced by a systematic precision-recall trade-off rather than by any real difference. This qualification was learned at cost and belongs with the protocol rather than in a footnote."),
    P("Fold test sets are positives-only, so screening and false-alarm rows are zero there by construction; those exist only on the sealed 361."),

    H3("3.6.6  Two Confidence-Free Statistics"),
    P("Both were designed because confidence-thresholded counts repeatedly produced incorrect readings.", { lead: true }),
    P("**The recall ceiling** is the fraction of ground-truth boxes covered by any prediction at an intersection-over-union of at least 0.5, **with confidence disregarded entirely**, evaluated against a per-image box budget. Because it never consults a score, no change in calibration can move it. This is what separates the claim that the detector cannot find a lesion from the claim that it finds the lesion and ranks it poorly, and the two call for entirely different work."),
    P("**Matched-sensitivity specificity** fixes the output sensitivity and reads off specificity. Confidence is not a shared unit across architectures: to flag the same 109 of 121 tuberculosis images, one model requires a confidence of 0.7355 where another requires 0.2385. A fixed threshold therefore compares models at different operating points, and cannot compare architectures at all."),

    H3("3.6.7  Measurement Discipline"),
    P("Stated as rules, each with the incident that produced it.", { lead: true }),
    BULLET("**Fixed-confidence counts are noise.** Confusion-matrix cells, false alarms at a fixed threshold and recall by lesion size all track a run's confidence calibration rather than its quality. An identical configuration produced healthy false-alarm rates of 0.117, 0.000 and 0.025 across three runs. This produced four incorrect readings on this project. Read the confidence-integrated metric."),
    BULLET("**Fixed thresholds cannot compare architectures**, for the reason given in Section 3.6.6."),
    BULLET("**Explore at a single seed, confirm at multiple seeds.** The significance threshold applies to the final claim, not to the exploratory points."),
    BULLET("**When comparing two detectors' outputs, match by intersection-over-union and never by rank.** Comparing the first n boxes index-wise reported a maximum displacement of 462 pixels for what was a difference of one ten-thousandth in average precision, because predictions near the confidence floor reshuffle and different objects are then compared."),
    BULLET("**The learning curve is persisted per epoch rather than printed.** The shape of a training curve turned out to be a finding on this project, and an early pair of runs printed its curve only to standard output, where a restart erased it."),
    BULLET("**Batching is a deliberate split.** Per-epoch validation runs batched for speed; the sealed evaluation runs at batch size 1, because that reproduces the recorded headline figures exactly. The difference is kernel selection, around one part in a thousand on a score — irrelevant against the significance threshold, but sufficient to move a borderline box across a fixed threshold, which makes the screening rows the fragile part."),

    // ── 3.7 ──────────────────────────────────────────────────────────────────
    H2("3.7  Tools and Technologies"),
    P("**Software.** PyTorch [20] and torchvision for the detector and classifier; Ultralytics for YOLOv8 [14]; the lightly library for the BYOL implementation [15]; Kornia [19] for the differentiable front-end; NumPy; and the COCO 101-point average-precision convention, reimplemented in the project's own scoring path so that one implementation serves every architecture.", { lead: true }),
    P("**Hardware.** An NVIDIA RTX 3050 laptop GPU with 6 GB of video memory for local training and all evaluation; free Kaggle sessions with a single NVIDIA T4, a twelve-hour limit and no persistent storage, for remote training."),
    P("**The workload is compute-bound rather than memory-bound.** Free video memory is not free throughput: raising the batch size from 2 to 8 bought 15 to 30 per cent, not a fourfold increase. And a T4 measured only about 7 per cent faster than the local card, so remote capacity provided parallelism rather than speed. Section 1.4.4 states what this cost."),
    P("**Repository organisation** follows from one invariant: the original dataset directory is read-only and is never written to, and everything generated is rebuildable and safe to delete."),
    // Keep every line under ~72 characters: at 9.5pt Consolas inside the indented
    // block, anything longer wraps and the two-column listing stops lining up.
    ...MONO([
      "data/TBX11K/        read-only original data (COCO JSON + VOC XML)",
      "yolo_common/        shared code: splits, conversion, metrics, training",
      "yolo_datasets/      generated and rebuildable: labels, splits.json",
      "yolo_experiments/   per-experiment scripts and per-run results",
      "conclusion/         CPU-only analysis scripts and their outputs",
      "report/             this document and its figures",
    ]),
    P("Shared logic lives in the common package and is imported rather than copied into experiment scripts. Every experiment writes a complete configuration record beside its metrics, so the question of whether one run was comparable to another is answerable from the results directory rather than from memory.", { lead: true }),
    P("**One limitation belongs here rather than buried in Chapter 4: the torchvision training path does not seed.** Seeding is wired into the YOLO path only. **No result on the torchvision arm is exactly reproducible**, replicate runs are genuine replicates rather than seed variants, and this is why an intermittent divergence could never be reproduced on demand nor a fix confirmed from a single run. It is the least expensive unspent reliability improvement in the project, and it is listed as such in Section 5.4."),
  ];
};
