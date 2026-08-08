/**
 * Chapter 2 — Literature Review.
 *
 * Receives the block helpers from build_docx.js. The prose here is the authority
 * for the .docx; report/02_literature_review.md is the drafting copy, and an edit
 * must be made in both.
 *
 * Numbered-list instances: Ch1 uses 0–2, Ch3 uses 20, this chapter uses 30.
 *
 * ⚠ Every published figure in this chapter was read from the primary paper. The
 * TBX11K benchmark reports two evaluation settings that differ by 5–15 points, and
 * a secondary summary consulted during the project quoted the wrong one without
 * naming it. Do not "simplify" Table 2.2 down to one column.
 */

module.exports = function chapter2({ CHAPTER, H2, H3, P, BULLET, NUMBERED, TOFILL, FIGURE, TABLE }) {
  return [
    ...CHAPTER(2, "Literature Review"),

    P("Two placement decisions are settled here so that they stop being open. The seventy-year history of tuberculosis computer-aided detection belongs in this chapter, as Section 2.1.1: it is prior work, which is what a literature review is for, and it is too long to sit inside Chapter 1's background without unbalancing it. The dataset survey belongs in Chapter 3, as Section 3.4.1: this chapter reviews methods and results, whereas the survey is a design input explaining what was trained on. Datasets appear here only where a dataset's own properties constitute a research gap.", { lead: true }),
    P("**A note on how the numbers in this chapter were obtained.** Every published figure quoted below was read from the primary paper rather than from a secondary summary. This is not pedantry. A research synthesis consulted during this project transcribed the TBX11K benchmark's results without recording which of the paper's two evaluation settings they came from; the two settings differ by 5 to 15 points, and using the wrong one would have placed a false baseline in Chapter 4. Section 2.2.1 sets out the distinction."),

    // ── 2.1 ──────────────────────────────────────────────────────────────────
    H2("2.1  Overview of Existing Research"),

    H3("2.1.1  Seventy Years of Tuberculosis Computer-Aided Detection"),
    P("The field is roughly seventy years old, and it is worth recounting in four phases, because each ended for a reason that still applies.", { lead: true }),
    ...FIGURE("fig_2_1_timeline", "2.1", "Seventy years of tuberculosis computer-aided detection. The two annotations below the axis mark the turning points discussed in the text: the retreat from full automation to assistance, and the shift from architecture to annotation as the binding constraint."),
    P("**The genesis (1960s–70s): total automation, then retreat.** The original ambition was a machine that read the film and returned the answer. It failed, and the field retreated to the second-reader framing that still governs clinical deployment.", { lead: true }),
    P("**Heuristics (1980s–90s): subtracting the ribcage.** Explicitly programmed anatomy — locate the ribs, remove them, examine what remains. Knowledge was encoded by hand."),
    P("**Classical machine learning (1990s–2010s): hand-designed features.** Texture descriptors, lung-field segmentation and a classifier on top. This is the period in which CAD4TB [21], still the most widely deployed tuberculosis screening system in the world, began."),
    P("**The watershed (2014–17): learned features.** Lakhani and Sundaram's 2017 study in *Radiology* [18] is the usual endpoint of the argument, after which the hand-designed-feature era closed."),
    P("Three lessons carry forward, and Chapter 4 encounters all three."),
    NUMBERED("**The pendulum returned.** Automation was attempted, abandoned in favour of assistance, and is now being attempted again. A claim of autonomous screening should be read with that history in mind.", 30),
    NUMBERED("**Algorithms are downstream of data.** Every phase transition in this field followed a change in what was available to train on, rather than a change in what was mathematically possible. Section 2.1.2 gives the most recent instance.", 30),
    NUMBERED("**Knowledge moved from explicit to implicit.** Rib subtraction encoded anatomy by hand; a modern detector infers whatever the training distribution rewards. That shift is what makes a shortcut of the kind reported in Section 4.10 possible at all — a hand-coded system cannot learn to read the acquisition folder, because nobody would code it.", 30),

    H3("2.1.2  Datasets: the Shift from Image Labels to Boxes"),
    P("Progress in tuberculosis localisation was limited for years by a structural absence of box-level annotation rather than by architecture.", { lead: true }),
    P("The legacy public sets are small and carry image-level labels only. Shenzhen contains 662 frontal radiographs, of which 336 are tuberculosis and 326 normal, and Montgomery contains 138 [7]. Researchers seeking spatial information from models trained on these were forced into weakly supervised localisation — class activation mapping, and later multiple-instance learning — which yields diffuse heatmaps rather than the crisp boundaries a detector produces."),
    P("**TBX11K (2020) changed the task** [5]. At 11,200 radiographs it is roughly seventeen times larger than Shenzhen, and it is the first large-scale public set to provide explicit bounding boxes delineating tuberculosis areas. It also declines the binary framing, dividing images into healthy, active tuberculosis, latent tuberculosis and sick-but-not-tuberculosis — a structure that forces a model to separate active tissue destruction from healed granulomas."),
    ...FIGURE("fig_2_2_dataset_scale", "2.2", "Public chest radiograph datasets by size and annotation level. Annotation level, not corpus size, is what gates lesion detection: NIH ChestX-ray14 is an order of magnitude larger than TBX11K and cannot train a detector, because its labels are image-level."),
    P("The figure makes the point that matters: **annotation level, not corpus size, gates the task.** NIH ChestX-ray14 [8] is roughly ten times larger than TBX11K and cannot train a lesion detector, because its labels are image-level and, as Section 2.3 notes, derived by natural-language processing. VinDr-CXR [9] carries boxes on all 18,000 of its images but has no tuberculosis label. TBX11K is the intersection, and it is the only public dataset in it.", { lead: true }),
    P("Two further resources are worth naming. TBX-Att [22] adds seven radiological attributes to 2,000 images, enabling attribute-assisted weak supervision as a cheaper substitute for boxes. ImageCLEF 2022 [23] moved the task into three dimensions with computed-tomography volumes annotated for cavern detection."),

    H3("2.1.3  Object Detection Architectures"),
    P("Two lineages, read in dependency order rather than by date.", { lead: true }),
    P("**Two-stage detectors** — R-CNN [24], Fast R-CNN [25] and Faster R-CNN [12] — generate region proposals and then classify and refine them. In chest radiograph studies they often show higher sensitivity than single-stage alternatives, at a cost in speed."),
    P("**One-stage detectors** — YOLO [26], SSD [27] and RetinaNet [10] — predict location and class in a single pass. **RetinaNet is the recurring baseline in this literature**, and the reason is **focal loss** [10]: a tuberculosis lesion occupies a small fraction of the lung field, so standard cross-entropy is dominated by easy background anchors, which focal loss down-weights directly. That is why this project adopted RetinaNet as its primary detector, as described in Section 3.3.1."),
    P("**The Feature Pyramid Network** [11] sits beneath both lineages and is routinely under-credited. It is the principal lever for small-lesion recall, and Section 4.8.2 shows that small lesions are where this task's remaining error lives."),
    P("**YOLOv8, the version used in this work, has no peer-reviewed publication.** It is a software release; the methodology is cited to versions 1 through 4 [26] and the implementation to the repository [14]."),
    P("Task-specific architectural work has taken three directions. **PtbNet** [28] attacks small objects with a bidirectional feature pyramid and specialised pooling, reporting a 5.0-point gain in small-object average precision, and expands rare classes with diffusion-generated synthetic images. **Anatomy-aware priors** — concatenating organ segmentation masks as additional input channels — help convolutional encoders substantially while barely helping transformer backbones, which suggests self-attention already encodes spatial layout differently. **Lightweight and edge deployment** is an active line, motivated by the fact that the disease burden sits where computing infrastructure does not; compressed YOLOv8 models running on smartphone optics at 22.5 MB, and LightTBNet [29], are representative."),
    P("A separate body of work applies detection to **sputum smear microscopy** rather than radiography, localising individual bacilli in stained slides. It is adjacent to this project rather than comparable, and is noted only so that the boundary is explicit."),

    H3("2.1.4  Transformers and State-Space Models"),
    P("The backbone lineage after convolutional networks runs from the Vision Transformer [30] to Swin [31] for classification, and from DETR [32] to Deformable DETR [33] for detection, followed by the state-space line of S4 [34], Mamba [35], Vision Mamba [36] and VMamba [37]. The motivation for state-space models here is concrete: attention is quadratic in image resolution, whereas a selective state-space model is linear while still modelling long-range dependencies. TB-YOLO-Mamba [38] reports a 20 per cent parameter reduction and 13 per cent fewer floating-point operations against its baseline on bacillus detection in sputum smears, at 87.2 per cent average accuracy.", { lead: true }),
    P("**What the evidence does and does not support.** The published comparisons at this data scale generally favour convolutional detectors, and Section 2.2.1 provides a concrete instance: Deformable DETR is the weakest of the five reformed baselines on the TBX11K benchmark, behind SSD, RetinaNet and Faster R-CNN. But those comparisons almost never hold the rest of the pipeline fixed, which is itself the first gap identified in Section 2.3. The honest statement is that transformer and state-space detectors are **not established as superior** on a few hundred annotated images, rather than that they have been shown inferior."),
    P("These backbones were surveyed and not trained here, for the reasons given in Section 1.4.3."),

    H3("2.1.5  Self-Supervised Pretraining on Chest Radiographs"),
    P("Self-supervised learning removes the annotation bottleneck for representation learning by training on unlabelled images. Two families matter here.", { lead: true }),
    P("**Contrastive methods** such as SimCLR [39] and MoCo [40] treat other images in the batch as negatives. **MoCo-CXR** [16] first documented why this is awkward on chest radiographs: the load-bearing augmentation in the natural-image recipe is colour jitter, which is meaningless on grayscale. A second objection applies to this corpus specifically and is developed in Section 3.5.1 — NIH ChestX-ray14 is roughly 54 per cent no-finding, so a batch contains many near-identical normal radiographs that a contrastive objective explicitly pushes apart."),
    P("**Non-contrastive methods** such as BYOL [15] and Barlow Twins [41] require no negatives and therefore sidestep both problems. That is why this project uses BYOL."),

    // ── 2.2 ──────────────────────────────────────────────────────────────────
    H2("2.2  Comparative Analysis of Related Work"),
    P("Two works are close enough to this one to require prose rather than a table row.", { lead: true }),

    H3("2.2.1  TBX11K and SymFormer — the Benchmark This Work Is Measured Against"),
    P("**These are two papers, not one, and they are cited separately.** Liu et al., *Rethinking Computer-Aided Tuberculosis Diagnosis* (CVPR 2020) [5] introduces the TBX11K dataset. Liu et al., *Revisiting Computer-Aided Tuberculosis Diagnosis* (IEEE TPAMI 2024) [6] is the extended journal version and introduces SymFormer. Every SymFormer figure quoted in this report comes from the second.", { lead: true }),
    P("**SymFormer** exploits the bilateral symmetry of the thorax, which is a heuristic human radiologists use: pulmonary tuberculosis frequently presents unilaterally, so a lesion disrupts left-right balance. It adds Symmetric Search Attention and a Symmetric Positional Encoding to an existing detector, and can be attached to RetinaNet or to Deformable DETR. The mechanism suppresses false positives arising from structures that are genuinely symmetric — ribs, vascular markings and the cardiac silhouette."),
    P("**The benchmark reports two evaluation settings, and the distinction is load-bearing.** The ALL setting scores over the whole test set; the Only TB setting scores over tuberculosis images alone. They differ by 5 to 15 points on the same weights. **Our metric maps onto Only TB, Active TB, at an intersection-over-union threshold of 0.5.**"),
    ...TABLE("2.1", "Published TB detection results on the TBX11K official test set, Active TB at IoU 0.5, transcribed from Table 7 of Liu et al. (TPAMI 2024) [6]. Both evaluation settings are given because they differ substantially and are easily confused.",
      ["Method (backbone)", "ALL", "Only TB"],
      [
        ["SSD (VGG-16)", "50.5", "**63.7**"],
        ["RetinaNet (R50-FPN)", "45.4", "**61.5**"],
        ["Faster R-CNN (R50-FPN)", "53.3", "**58.7**"],
        ["FCOS (R50-FPN)", "40.3", "**47.9**"],
        ["Deformable DETR (R50-FPN)", "48.9", "**54.5**"],
        ["SymFormer + Deformable DETR", "52.1", "**55.2**"],
        ["SymFormer + RetinaNet (R50-FPN)", "62.0", "**67.1**"],
        ["**SymFormer + RetinaNet (P2T-Small)**", "63.6", "**68.9**"],
      ], [4.6, 1.8, 2.0]),
    ...FIGURE("fig_2_3_published_tbx11k", "2.3", "The published TBX11K detection board under both evaluation settings. Our metric maps onto the Only TB setting; quoting the ALL rows would understate every published baseline by 5 to 15 points."),
    P("**A further caveat on the ALL column, recorded because this project got it wrong once.** The ALL setting discards predicted boxes in images that the model's own classification head calls non-tuberculosis. It is therefore a classifier-gated two-stage system rather than a raw detector. Our detectors have no classification head, so an ungated figure from our harness is strictly harsher and does not bridge to that column.", { lead: true }),
    P("**Two results in this paper corroborate findings this project reached independently**, and both are reported here rather than in Chapter 4 so that the credit is clear."),
    P("**First, latent tuberculosis is a near-dead class for everyone.** Under the Only TB setting, latent-TB average precision ranges from 7.4 to 14.7 across all eight methods, against 47.9 to 68.9 for active tuberculosis. Section 4.14 reports our own obsolete-class average precision at 0.160 to 0.271 across eleven runs and attributes it to there being only 167 obsolete training boxes. The published board says the same thing at larger scale: **this is a property of the task and the annotation distribution, not of any one model.**"),
    P("**Second — and this matters for how Chapter 1's contributions should be read — the published baselines also collapse on external data.** Evaluated on Montgomery and Shenzhen without retraining, the reformed baselines' classification heads report the following."),
    ...TABLE("2.2", "Published image-level classification results on Montgomery and Shenzhen without retraining, from Table 6 of Liu et al. (TPAMI 2024) [6]. The baseline detectors' classification heads degenerate to calling every image tuberculous.",
      ["Method", "Accuracy", "AUC", "Sensitivity", "Specificity"],
      [
        ["SSD", "50.8", "50.4", "100.0", "**3.4**"],
        ["RetinaNet", "49.3", "49.7", "100.0", "**0.5**"],
        ["Faster R-CNN", "49.0", "49.5", "100.0", "**0.0**"],
        ["FCOS", "48.8", "49.0", "99.5", "**0.0**"],
        ["Deformable DETR", "81.3", "83.5", "92.9", "70.1"],
        ["SymFormer + RetinaNet (P2T-S)", "85.8", "87.4", "93.4", "78.4"],
      ], [3.6, 1.7, 1.4, 1.9, 1.9]),
    P("Our own image-level classifier reaches 52.3 per cent accuracy at 100 per cent sensitivity and **2.5 per cent specificity** on Shenzhen, as reported in Section 4.10.2. That is the same degenerate behaviour, at almost the same numbers.", { lead: true }),
    P("**The consequence for this report's claims, stated plainly.** The observation that image-level chest-radiograph models collapse on external sources is **not new** — the benchmark's own authors measured it and published it. What this project contributes is the **mechanism**: a logistic regression on eight numbers taken from the black background outside the patient separates TBX11K's tuberculosis folder from its sick folder at an AUROC of 0.815, so the image-level label is confounded with the acquisition folder. To our knowledge that diagnosis has not been published, and it is what the fifth contribution in Section 1.5 should be read as claiming."),
    P("Note also that SymFormer's own classification head does **not** fully collapse, holding 74 to 78 per cent specificity externally. The confound is therefore not insurmountable, and this report does not claim otherwise."),

    H3("2.2.2  BarlowTwins-CXR — the Same Scaffolding, Already Published"),
    P("BarlowTwins-CXR [17] is the single most important related work for the pretraining arm, and it must be positioned honestly rather than cited in passing.", { lead: true }),
    ...TABLE("2.3", "BarlowTwins-CXR compared with the pretraining chain used in this work. The scaffolding is identical up to the final transfer stage.",
      ["", "BarlowTwins-CXR (2024)", "This work"],
      [
        ["Self-supervised method", "Barlow Twins", "BYOL (same family)"],
        ["Backbone", "ResNet-50", "ResNet-50"],
        ["Self-supervised corpus", "**NIH ChestX-ray14, 112,120**", "**NIH ChestX-ray14, 112,120**"],
        ["Supervised stage", "**VinDr-CXR**", "**VinDr-CXR**"],
        ["Detector", "Faster R-CNN + FPN", "RetinaNet + FPN"],
        ["Final target", "*stops at VinDr*", "**TBX11K lesion detection**"],
      ], [3, 3.4, 3.4]),
    P("Their reported VinDr abnormality-localisation results, in mAP50, are 0.1342 without pretraining, 0.2210 with ImageNet initialisation, and **0.2502** with BarlowTwins-CXR.", { lead: true }),
    P("**The scaffolding is identical and it is already published.** Two consequences follow, and both shaped this project."),
    P("**The novelty claim has to move.** In-domain self-supervision followed by VinDr and then chest radiograph detection is done, and the result is positive. What remains unclaimed is the **final transfer stage onto tuberculosis lesion detection**, which they never attempt, and specifically whether a self-supervised gain measured on 18,000 images survives transfer to a 559-image, single-disease, lesion-level task. That is a legitimate open question, and Chapter 4 answers it: the gain does not survive."),
    P("**Their effect size set the expectation before anything was run here.** A gain of 0.029 mAP50 on 18,000 images sits almost exactly on this project's significance threshold of ±0.025, derived in Section 3.6.3. Any claim in that region requires multiple seeds, and a gain measured on 18,000 images was at least as likely to shrink on 559 as to grow. Recording that expectation in advance is what makes the null result in Section 4.6 a measurement rather than a disappointment."),

    H3("2.2.3  Comparative Table"),
    ...TABLE("2.4", "Works most closely related to this one. The final row is included so that the methodological differences are visible in one place, and is not comparable to the first two on the metric — see Section 4.4.",
      ["Work", "Dataset", "Task", "Architecture", "Reported metric", "Test set", "Re-run?"],
      [
        ["Liu et al., CVPR 2020 [5]", "TBX11K", "detection + classification", "SSD / RetinaNet / Faster R-CNN", "AP50 63.7 (best)", "official withheld", "server retired"],
        ["Liu et al., TPAMI 2024 [6]", "TBX11K", "detection + classification", "SymFormer", "AP50 **68.9**", "official withheld", "server retired"],
        ["BarlowTwins-CXR, 2024 [17]", "NIH → VinDr", "abnormality localisation", "Faster R-CNN + FPN", "mAP50 **0.2502**", "VinDr split", "yes"],
        ["PtbNet [28]", "private DR", "detection, few-shot", "RetinaNet + BiFPN+", "AP 28.2", "private", "no"],
        ["PaliGemma-CXR, 2025 [42]", "Uganda, 1,149", "multi-task multimodal", "vision-language model", "mAP 19.4 / 16.0", "private", "no"],
        ["TB-YOLO-Mamba [38]", "sputum smear", "bacillus detection", "YOLO + state-space", "87.2% accuracy", "—", "no"],
        ["**This work**", "**TBX11K**", "**detection + label audit**", "**RetinaNet / YOLOv8 / Faster R-CNN**", "**AP50 73.9**", "**sealed 121, from trainval**", "**yes**"],
      ], [2.5, 1.8, 2.5, 2.9, 2.1, 2.3, 1.7]),

    // ── 2.3 ──────────────────────────────────────────────────────────────────
    H2("2.3  Research Gap"),
    P("Five gaps. The first four motivated the work; the fifth is what the work found.", { lead: true }),
    NUMBERED("**Architectures are not compared on a common footing.** Different partitions, resolutions, augmentations and average-precision conventions are varied together. Section 4.2.2 measures the last of these and shows that the convention gap alone is model-specific, ranging from 0.0003 to 0.065 on our own models, so no constant correction exists. Two figures drawn from two papers are not comparable unless both were produced by the same scoring code.", 31),
    NUMBERED("**Many of the strongest results are obtained on closed data.** Commercial tuberculosis screening systems report on private cohorts. Of the works listed in Section 2.2.3, four of six cannot be re-run by a third party, and the two that could be — the TBX11K benchmark entries — are now unreachable because the evaluation server was retired at the end of 2025.", 31),
    NUMBERED("**Several public corpora carry defects that propagate into results built on them.** NIH ChestX-ray14's labels [8] are extracted from radiology reports by natural-language processing rather than read from the images, with an estimated 5 to 10 per cent noise, and the corpus has documented patient-level overlap between partitions. A result obtained on it is evidence about that corpus.", 31),
    NUMBERED("**Learnable, differentiable preprocessing is essentially unused in this domain.** A literature search found no work applying a differentiable photometric front-end, trained on the detection loss, to tuberculosis radiographs; the nearest published work [43] fixes an adaptive preprocessing pipeline in advance rather than learning it. ⚠ This claim must stay narrow: differentiable augmentation *search* — AutoAugment [44], DADA [45], Faster AutoAugment [46] — is a mature field in general vision. What is unclaimed is the application to this task, and specifically the formulation in Section 3.5.2, which trains on the training loss alone because the 119-image validation set is already fully spent.", 31),
    NUMBERED("**The benchmark's own image-level labels have not been audited.** The collapse on external data is documented, as Section 2.2.1 shows. The cause is not. No published work we found tests whether a TBX11K image-level result can be produced without using any anatomy. Section 4.10 does, and the answer reframed this project.", 31),

    // ── 2.4 ──────────────────────────────────────────────────────────────────
    H2("2.4  Motivation for the Proposed Work"),
    P("The gaps above determine the shape of Chapter 3 directly.", { lead: true }),
    P("Gaps 1 to 3 mean that the first thing worth building is not a model but a **measurement apparatus**: one partition, one metric, one scoring implementation, and a noise floor measured before any result is interpreted. Without it, no comparison drawn here would be worth more than the incomparable comparisons already present in the literature."),
    P("Gap 4 identifies a technique worth implementing and measuring honestly, given that the expected outcome — set by BarlowTwins-CXR's effect size sitting on our significance threshold — was a tie."),
    P("Gap 5 is the one that could not have been planned for. It arrived as an anomaly: a perfect image-level score on a task where radiologists reach 68.7 per cent. Auditing it rather than recording it is what produced the result on which the report now rests."),
  ];
};
