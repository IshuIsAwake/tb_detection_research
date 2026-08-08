/**
 * Chapter 4 — Results and Discussion.
 *
 * Long enough to warrant its own module. It receives the block helpers from
 * build_docx.js rather than importing docx itself, so there is exactly one
 * definition of each helper and one place to change the formatting.
 *
 * The prose here is the authority for the .docx; report/04_results.md is the
 * drafting copy. When they disagree, fix both — there is no generator between them.
 *
 * ⚠ Every numbered list needs its own `instance`. Instances 0–2 are used by
 * Chapter 1; this chapter starts at 10 to leave room.
 */

module.exports = function chapter4({ CHAPTER, H2, H3, P, BULLET, NUMBERED, TOFILL, FIGURE, TABLE, SPACER }) {
  return [
    ...CHAPTER(4, "Results and Discussion"),

    P("Each experiment is presented in a common structure: the expectation held going in, the configuration used, the measurement obtained, and the conclusion drawn — including, where it applies, the finding that had to be withdrawn.", { lead: true }),
    P("Three conventions apply to every table in this chapter. First, the scoreboard is named, because three are in use and none are comparable to one another: the sealed 361-image test set scored on 179 merged lesion boxes; the cross-validation folds scored on all 799 positives; and the earlier two-class board scored on 142 active-tuberculosis boxes. Second, the number of random seeds is stated, and single-seed cells are identified as such. Third, where a sweep is reported, every cell is quoted rather than only the maximum."),

    // ── 4.1 ──────────────────────────────────────────────────────────────────
    H2("4.1  Experimental Setup"),
    P("All detector training used the frozen partition described in Section 3.4: 559 training, 119 validation and 121 sealed test images drawn from the 799 annotated tuberculosis positives, together with 240 sealed negatives (120 sick-but-not-tuberculosis and 120 healthy), giving a sealed test set of 361 images. Validation was used exclusively to select the best checkpoint and never to compare models.", { lead: true }),
    P("Local training ran on an NVIDIA RTX 3050 with 6 GB of video memory, at 512 × 512 pixels, batch size 8 with gradient accumulation of 2 for an effective batch of 16, taking approximately 30 seconds per epoch and about one hour for a full run at the 120-epoch cap. Remote training used Kaggle sessions with a single NVIDIA T4; a T4 was measured at 59.9 images per second against the local card's 56, a difference of approximately 7 per cent, so the remote capacity provided parallelism rather than throughput."),
    P("Two configuration details recur and are recorded once here. Automatic mixed precision was used in float16 throughout. The learning-rate warm-up was set to 500 optimiser steps on every torchvision run; Section 4.16 explains why the shorter default is unsafe."),

    // ── 4.2 ──────────────────────────────────────────────────────────────────
    H2("4.2  Performance Metrics"),
    H3("4.2.1  Definitions"),
    P("**mAP50** is mean average precision at an intersection-over-union threshold of 0.5. A predicted box counts as a true positive when it overlaps a ground-truth box of the same class by at least half their combined area. Average precision integrates precision over recall, so it summarises the whole precision–recall curve rather than performance at a single confidence threshold. **mAP50-95** averages the same quantity over thresholds from 0.5 to 0.95 and therefore rewards tighter boxes; it is reported alongside but is not the objective, because box quality was never the limiting factor on this task.", { lead: true }),
    P("**Precision** and **recall** are reported at each run's maximum-F1 operating point. **Sensitivity** and **specificity** are image-level quantities used for the screening analysis: the proportion of tuberculosis images flagged, and the proportion of non-disease images correctly passed. **AUROC** is the area under the receiver operating characteristic curve and is threshold-independent. **Localisation IoU** is the mean overlap of matched box pairs and indicates whether detections are well placed rather than merely present."),
    P("Two statistics were designed specifically for this work, because confidence-thresholded counts repeatedly produced incorrect readings. The **recall ceiling** is the fraction of ground-truth boxes covered by any prediction at IoU ≥ 0.5 with confidence disregarded entirely, evaluated against a per-image box budget; because it never consults a score, no change in calibration can move it. **Matched-sensitivity specificity** fixes the output sensitivity and reads off specificity, which permits architectures to be compared even though their confidence scales differ."),

    H3("4.2.2  Two Average-Precision Conventions"),
    P("This subsection is load-bearing for every comparison in the chapter.", { lead: true }),
    P("Two conventions are in use. The Ultralytics validation implementation was used for the YOLO experiments and is internally consistent, so comparisons within that arm remain valid. The **COCO 101-point** convention, which the pycocotools implementation computes and which the published tuberculosis literature reports, is what every number quoted in this chapter uses; all torchvision runs are natively in these units, and the YOLO models were rescored through the same implementation to place them on the same footing."),
    P("The discrepancy between the conventions is large and, critically, model-specific."),
    ...TABLE("4.1", "Average precision for the same model weights under the two conventions. The shift is not constant, so no correction can be applied after the fact.",
      ["Model", "Ultralytics validation", "COCO 101-point", "Shift"],
      [
        ["YOLO champion (VinDr, mosaic-mixup, 512 px)", "0.7625", "0.734", "−0.029"],
        ["yolo_geo_coco", "0.708", "0.682", "−0.026"],
        ["yolo_geo_vindr", "0.685", "0.620", "**−0.065**"],
        ["RetinaNet", "—", "—", "−0.0003"],
      ], [4, 2, 2, 1.4]),
    P("Three mechanisms were measured. The dominant one is that the Ultralytics implementation integrates a linearly interpolated precision envelope with sentinel values extending to recall 1.0, paying a triangle of area that the COCO convention does not. This **systematically flatters low-recall models**, which is why it inflates the YOLO cells substantially and RetinaNet almost not at all. Secondarily, the validation path performs non-maximum suppression with multi-label matching enabled while the prediction path does not, and a residual difference of roughly ±0.016 between the two changes sign by model.", { lead: true }),
    P("Two earlier explanations were tested and withdrawn: that the torchvision models were inflated by emitting 100 boxes per image (capping to a matched top-k costs RetinaNet 0.002), and that the Ultralytics implementation gains from matching by intersection-over-union first."),
    P("**The practical consequence is a rule.** A shift ranging from 0.0003 to 0.065 cannot be corrected by subtracting a constant, so any figure compared against the literature must be produced by the same scoring code. This is why the architecture comparison in Section 4.4 rescored every model rather than quoting each arm's reported value."),

    // ── 4.3 ──────────────────────────────────────────────────────────────────
    H2("4.3  Measurement Variability and the Significance Threshold"),
    P("**Going in.** The intention was to run configurations once and read the differences between them.", { lead: true }),
    P("**Configuration.** Three pairs of runs, each pair sharing an identical configuration and differing only in being executed twice. The torchvision training path does not seed, so a repeat run and a nominal seed change are the same experiment on this arm."),
    ...TABLE("4.2", "Replicate pairs of an identical configuration. Active mAP50, sealed test set.",
      ["Replicate pair", "Run A", "Run B", "|Δ|"],
      [
        ["Rung 0, BYOL → TBX11K", "0.6857", "0.6857", "**0.0000**"],
        ["Rung 3, BYOL → TBX11K", "0.7475", "0.7557", "0.0082"],
        ["Rung 3, BYOL → VinDr → TBX11K", "0.7726", "0.7471", "**0.0255**"],
      ], [4, 1.6, 1.6, 1.6]),
    P("The mean absolute difference is 0.0112. For two independent draws from a normal distribution the expected absolute difference is 2σ/√π, giving **σ ≈ 0.010**, so the ±0.025 threshold adopted throughout is approximately 2.5σ. The threshold was independently corroborated by an earlier k-fold study on the YOLO arm, in which the variance attributable to the choice of partition (±0.023) was no larger than the variance attributable to the seed (±0.029).", { lead: true }),
    ...FIGURE("fig_4_1_noise_floor", "4.1", "Absolute difference between two runs of an identical configuration, against the ±0.025 significance threshold. The spread of these three values, from 0.0000 to 0.0255, is itself the result."),
    P("**Concluded.** The threshold is a floor beneath which differences on this task are not interpretable, and it is applied to every claim in this report including those advanced earlier in the project.", { lead: true }),
    P("The more instructive observation is **the spread of the absolute differences themselves, which run from 0.0000 to 0.0255 from the same noise process.** One pair reproducing exactly does not establish that the arm is reproducible, and one pair differing by 0.025 does not establish that a configuration changed. No conclusion in this chapter rests on a single pair."),
    P("A corollary constrains how sweeps are read. A single-seed sweep of six configurations produces approximately 0.046 of best-minus-worst range from noise alone. **The maximum of a single-seed ladder therefore carries no information**, and the ladders in Sections 4.5 and 4.6 are interpreted by their shape rather than by their argument-maximum."),

    // ── 4.4 ──────────────────────────────────────────────────────────────────
    H2("4.4  Equal-Footing Architecture Benchmark"),
    P("**Going in.** The expectation, drawn from the literature and from the published TBX11K results, was that RetinaNet would outperform Faster R-CNN and that a well-tuned YOLO would be competitive with both.", { lead: true }),
    P("**Configuration.** All three architectures trained on the identical partition at 512 × 512 pixels and scored through the single COCO-convention implementation described in Section 4.2.2. Reported on the two-class board: active-tuberculosis mAP50 over 142 ground-truth boxes."),
    ...TABLE("4.3", "Detector architectures on one partition, one metric and one scoring implementation.",
      ["Model", "Active mAP50", "Note"],
      [
        ["RetinaNet (retinanet_cocoinit_recal_s0)", "**0.7580**", "ResNet-50 FPN v2, COCO detection init, batch-norm corrected"],
        ["YOLOv8 champion", "0.734", "VinDr stage and mosaic-mixup; seed 0 only"],
        ["RetinaNet (retinanet_s0)", "0.739", "Batch-norm defective, therefore a floor"],
        ["Faster R-CNN (fasterrcnn_s0)", "0.726", "Batch-norm defective, therefore a floor"],
      ], [3.4, 1.6, 4.2]),
    ...FIGURE("fig_4_2_architecture_board", "4.2", "Detector results in COCO 101-point units. The two panels are **not** a head-to-head comparison: the published cells are measured on the withheld official 294-image test set, the present results on a 121-image partition carved from the public training and validation portion. They are comparable by definition of the metric and not by experimental design."),
    P("**Concluded, with the caveats stated in the same breath rather than deferred.**", { lead: true }),
    P("**This work makes no claim of exceeding SymFormer or any other published result.** The test sets differ: the published figures are measured on the withheld official set of 294 images, whereas the figures here are measured on a 121-image partition carved from the public training and validation portion and therefore drawn from the same distribution as the training data. The official evaluation server was retired at the end of 2025, so no route to a directly comparable figure currently exists."),
    P("A second confound runs in the same direction: the published methods use ImageNet pretraining whereas the torchvision runs here start from COCO detection weights, which is a substantial advantage on 559 training images."),
    P("What is meaningful is the **ordering**, which is measured on one partition with one scoring implementation and reproduces the published ordering: RetinaNet exceeds Faster R-CNN in both. Faster R-CNN was dropped after this experiment — it was weakest on every axis measured, and at 43 million parameters it overfits 559 images."),

    // ── 4.5 ──────────────────────────────────────────────────────────────────
    H2("4.5  Ablation of the Recipe Axes"),
    P("This is the chapter's principal negative result, and the measurement that redirected the project.", { lead: true }),
    P("**Going in.** Three levers were expected to matter, in this order: the pretraining chain, because in-domain data ought to beat natural images; the augmentation policy, because mosaic and mixup had produced a +0.052 improvement on the YOLO arm, roughly twice the significance threshold; and the freeze depth, because a good pretrained representation ought to be worth protecting."),
    P("**Configuration.** Each axis varied with every other factor held constant, on the two-class board."),

    H3("4.5.1  Initialisation"),
    ...TABLE("4.4", "Four pretraining chains at the default freeze depth, everything else matched.",
      ["Chain", "Active mAP50"],
      [
        ["COCO → TBX11K", "0.7580"],
        ["BYOL → TBX11K", "0.7475"],
        ["COCO → VinDr → TBX11K", "0.7611"],
        ["BYOL → VinDr → TBX11K (seeds 0 and 1)", "0.7726 / 0.7471 → mean **0.7598**"],
      ], [4, 3]),
    P("Mean 0.754 ± 0.013. Four chains spanning natural-image supervision, in-domain self-supervision, in-domain supervised detection, and both stacked, are indistinguishable. The BYOL-minus-COCO difference is −0.0013 at the VinDr stage and −0.0105 at rung 3, both zero against the threshold.", { lead: true }),
    P("**A withdrawn claim.** The earlier statement that BYOL → VinDr beat COCO → VinDr by +0.0115, and that 0.7726 was the best model, is retracted: seed 1 of the same configuration returned 0.7471. The difference was inside the threshold when measured, and the second seed erased it. This was the third occasion on this project on which a sub-threshold single-seed difference failed to survive a second run. **The figure 0.7726 must never be quoted alone.**"),

    H3("4.5.2  Freeze Depth"),
    P("torchvision counts trainable backbone stages, so the numbering runs opposite to YOLO's: rung 0 freezes the entire trunk and rung 5 freezes nothing. Rung 3 is the library default.", { lead: true }),
    ...TABLE("4.5", "The freeze ladder on the BYOL → TBX11K chain, all six rungs, everything else matched.",
      ["Rung", "Trainable body parameters", "Active mAP50", "vs plateau"],
      [
        ["0 (trunk frozen)", "0", "0.6857", "−0.0721"],
        ["1", "14,942,208", "0.7218", "−0.0360"],
        ["2", "22,020,096", "0.7370", "−0.0208"],
        ["3 (default)", "23,232,512", "0.7557", "−0.0021"],
        ["4", "23,445,504", "0.7710", "+0.0132"],
        ["5", "23,454,912", "0.7466", "−0.0112"],
      ], [2.4, 2.6, 1.8, 1.6]),
    ...FIGURE("fig_4_4_freeze_ladder", "4.3", "Average precision against the number of trainable backbone stages. The curve is monotone from rung 0 to rung 4 and there is no interior optimum. The shaded band marks the plateau across rungs 3 to 5, whose width is approximately the significance threshold."),
    P("**Read the shape, and the shape is monotone from rung 0 to rung 4** — four consecutive increases, a total range of 0.0853 against the approximately 0.046 that a six-rung single-seed sweep produces from noise alone. Average precision increases with how much of the pretrained trunk the fine-tuning stage is permitted to overwrite. Were the self-supervised features worth preserving, freezing some of them would win somewhere; it never does.", { lead: true }),
    P("**The top of the ladder is a plateau, not a winner.** Rungs 3, 4 and 5 give 0.7557, 0.7710 and 0.7466, a mean of 0.7578 with a spread of 0.0244, which is the significance threshold almost exactly. **Rung 4 must not be crowned**: it is one seed sitting 0.0132 above the plateau mean, which is precisely the trap this sweep was designed to avoid. Only rungs 0 and 1 lie genuinely below the band; rung 2 sits on the threshold and cannot be read."),

    H3("4.5.3  Augmentation"),
    ...TABLE("4.6", "Three augmentation policies, matched on every other setting to the control run.",
      ["Policy", "Active mAP50", "vs control", "Precision", "Recall"],
      [
        ["geo (control)", "**0.7580**", "—", "0.706", "0.810"],
        ["mosaic", "0.7527", "−0.0053", "0.778", "0.739"],
        ["mosaic + mixup", "0.7487", "−0.0093", "0.742", "0.789"],
      ], [2.6, 1.8, 1.6, 1.4, 1.4]),
    P("A clean negative. Both differences are negative and inside σ ≈ 0.010, an order of magnitude below the threshold.", { lead: true }),
    P("**The prior from the YOLO arm did not replicate.** There, mosaic-mixup exceeded the geometric policy by 0.052 in COCO units, approximately twice the threshold, so a real effect of that magnitude would have been visible at a single seed here. It was not. That prior was earned on a different architecture using a fused warp implementation and a mosaic-disabling schedule, and it does not carry across."),
    P("What did move is the operating point rather than the ranking: mosaic trades recall for precision. Localisation intersection-over-union is untouched at 0.739, 0.736 and 0.733. Recall-by-lesion-size and the screening rows both appear better under mosaic, but **those are fixed-confidence counts and are therefore subject to the trap described in Section 4.3.** The confidence-integrated metric, which a threshold shift cannot fool, did not move."),

    H3("4.5.4  The Three Axes Pooled"),
    P("Every cell at rung 3 or above — four pretraining chains, three freeze depths and three augmentation policies, **ten configurations** — gives a mean of **0.7561**, a standard deviation of **0.0096**, and a range of **[0.7466, 0.7726]**.", { lead: true }),
    ...FIGURE("fig_4_3_three_axes_one_band", "4.4", "Ten configurations spanning the entire initialisation, freezing and augmentation space, plotted against the significance threshold. Every cell falls inside one band narrower than the threshold. This is the single most consequential measurement in the study."),
    P("**Initialisation, freeze depth and augmentation are all closed by measurement.** Nothing in the recipe moves this arm off approximately 0.756.", { lead: true }),
    P("**Concluded.** The remaining hypothesis is the one on which the YOLO arm also terminated: **559 training images is the limiting factor.** This is a data problem, not a recipe problem, and it is the finding that redirected the remaining computation away from further recipe ablations and toward evaluation and auditing."),

    // ── 4.6 ──────────────────────────────────────────────────────────────────
    H2("4.6  Self-Supervised Pretraining"),
    P("**Going in.** BarlowTwins-CXR reports an improvement of 0.029 mAP50 from in-domain self-supervision on 18,000 VinDr images, so a comparable gain was expected — while noting in advance that 0.029 sits almost exactly on the significance threshold, and that a gain measured on 18,000 images could as easily shrink as grow on 559.", { lead: true }),
    P("**Configuration.** BYOL on 112,120 unlabelled NIH ChestX-ray14 images with a ResNet-50 trunk, then optionally a supervised VinDr-CXR detection stage, then TBX11K. The pretraining artifact was verified before use: it loads as 318 tensors with none missing and none unexpected, and its embedding standard deviation held at 116.5, 117.3 and 117.1 per cent of the reference value across epochs 10 to 18, which is convergence with preserved spread rather than collapse."),
    P("**Measured — as a product, nothing.** Section 4.5.1 shows the four chains indistinguishable, and Section 4.8 confirms this across rotating folds. The VinDr stage does not rescue it."),
    P("**Measured — as a diagnostic, one clear result.** With the trunk frozen at rung 0, against a matched COCO-initialised control under identical batch-normalisation recalibration:"),
    ...TABLE("4.7", "The interaction between initialisation and freeze depth. The difference exists only where the trunk is protected.",
      ["", "Rung 3 (98.8% of the trunk trains)", "Rung 0 (trunk frozen)"],
      [
        ["COCO initialisation", "0.7580", "0.5882"],
        ["BYOL initialisation", "0.7475", "**0.6857**"],
        ["Difference (BYOL − COCO)", "−0.011, a tie", "**+0.0975, ≈ 4× the threshold**"],
      ], [2.6, 3, 3.4]),
    P("The convergence evidence is equally clear. BYOL reaches a validation mAP50 of 0.5 at epoch 4 against COCO's epoch 45, and reaches 0.6 and 0.7 at epochs 8 and 25 where COCO never arrives at all. BYOL leads on 102 of 102 epochs, the late-plateau separation is 17 times the within-run standard deviation, and BYOL's worst late epoch (0.6803) exceeds COCO's best ever (0.6188). The result was independently replicated by a second rung-0 run.", { lead: true }),
    P("**The mechanism, established by two independent experiments.** The model builder loads the complete detector from COCO weights and then overwrites only the backbone body. A COCO initialisation is therefore a trunk and a feature pyramid that were trained together, whereas a BYOL initialisation is a strong trunk attached to a pyramid that has never seen it. Rung 3 has to repair that interface using 559 images. Freezing the trunk and allowing the pyramid to adapt over 100 epochs yields BYOL a gain of 0.0975; supplying BYOL with a pre-adapted pyramid through the VinDr stage yields 0.0251, while supplying COCO with one yields 0.0031, because it already had one."),
    P("**Concluded.** The correct framing is that **BYOL was never a poor representation; it was an incomplete transfer.**"),
    P("Two statements must not be made. This is **not** evidence that self-supervision fails to transfer — rung 0 refutes that directly. And it is **not** a recommendation to freeze: rung 0 in absolute terms, at 0.6857, is far below rung 3. Freezing does not improve the product, it reveals what the initialisation contains. The rung-0 result is a claim about representation content, measured at a single configuration."),
    P("Corroboration for the wash-out: given 13,800 labelled in-domain images at the VinDr stage, the two initialisations produce near-identical training trajectories, with epoch-1 losses of 0.4527 and 0.4529. **Initialisation ceases to matter once there is enough supervised in-domain data to overwrite it.**"),

    // ── 4.7 ──────────────────────────────────────────────────────────────────
    H2("4.7  Learnable Photometric Preprocessing"),
    P("**Going in.** A tie was the explicit expectation, recorded before the run: one treatment and one control at a single seed, against σ ≈ 0.010 and a ±0.025 threshold, cannot establish an effect. The stated deliverable was an implemented method measured honestly.", { lead: true }),
    P("**Configuration.** Three scalar parameters — gamma, contrast about the per-image mean, and unsharp-mask strength — applied through Kornia before the detector, tanh-bounded, initialised to the identity, in a separate optimiser group at one tenth of the learning rate with weight decay set to zero. Weight decay is zero deliberately: decaying these parameters toward zero is decaying them toward the identity, which would build in a prior that the method does nothing. Trained end-to-end on the detection training loss with no validation search, for the reasons given in Section 3.5.2. The control differs in exactly one flag."),
    P("**Measured.** The final learned transform, read from the selected checkpoint at epoch 64, is γ = 0.9986, c = 1.0069 and s = −0.0073 — within approximately one per cent of the identity, and nowhere near the tanh bounds."),
    P("Interpreting this requires distinguishing three trajectory shapes, and the distinction is the whole reading. A parameter **oscillating** around a value is at an optimum, and the null result then concerns the objective, which is reportable. A parameter **drifting** slowly and monotonically is limited by the step budget, and the null must instead be reported as a failure to converge. A parameter **pinned at a bound** early indicates the learning-rate scale was too high, making the learned transform a scheduling artefact."),
    P("Here the contrast parameter climbs monotonically by roughly 0.001 per ten epochs to 1.008 at epoch 68 and then does not move for 26 epochs, while the learning rate falls by only a factor of 2.8 over the same span. The parameter movement rate drops by **at least a factor of 20**, far more than the decay accounts for. This is a stationary point."),
    ...TABLE("4.8", "Lesion coverage at IoU ≥ 0.5 with confidence disregarded, over the 179 sealed ground-truth boxes. This is the metric that calibration cannot move.",
      ["Box budget", "Control", "With front-end", "Difference in boxes"],
      [
        ["Uncapped", "0.983", "0.989", "**+1**"],
        ["Top 10", "0.950", "0.967", "+3"],
        ["Top 5", "0.927", "0.950", "+4"],
      ], [2.4, 1.8, 2, 2.4]),
    P("**At unlimited budget the learnable front-end found one additional lesion out of 179.** The gap opens only at tight budgets, which makes it a ranking effect rather than a detection effect, consistent with a gain of 0.013 mAP50 and 0.015 mAP50-95, both below the threshold. That ranking advantage is also not separable from noise: top-5 coverage across the eight single-class runs spans 0.899 to 0.950, and the plain BYOL → VinDr run with neither mosaic nor the front-end sits at 0.944 against the treatment's 0.950.", { lead: true }),
    P("**A confound that must be stated.** The treatment run stopped early at epoch 94 with its best checkpoint at epoch 64, while the control ran the full 120 with its best at epoch 106; and the control suffered near-collapses at epochs 4 to 8 that the treatment did not. Because the training path does not seed, the pair differs in one configuration flag but in a great deal of realised trajectory. Whether the front-end damps early instability is the one question a replicate would answer, and a single pair cannot."),
    P("The per-epoch parameter values were written inside a Kaggle session whose working directory does not persist. Only the weights were retrieved, so the trajectory is described here from the run log rather than plotted. Preserving that file is a one-line change for any future run."),
    P("**Concluded, and this is the reportable claim in full:** a differentiable photometric front-end, trained end-to-end on the detection training loss, converged to within one per cent of the identity transform at a stationary point and changed lesion coverage by one box in 179. The detector's training objective does not want a photometric transform. This is an implemented method with a mechanistically explained null result."),
    P("Three implementation hazards were found and are recorded because each cost measurable time. The derivative of x raised to γ with respect to γ involves the natural logarithm of x, which is undefined at zero, and chest radiographs are full of exact-zero background; the loss remains finite while the gradient does not, so the run fails an epoch later resembling an ordinary divergence. A module method must never be named to collide with the framework's own recursion helper. And the front-end wraps the model's forward pass so that no call site can bypass it, which means the batch-normalisation recalibration path, which deliberately bypasses that method, has to apply the transform explicitly."),

    // ── 4.8 ──────────────────────────────────────────────────────────────────
    H2("4.8  Rotating-Fold Cross-Validation"),
    P("**Going in.** The sealed partition had reported COCO → VinDr beating COCO alone by 0.058, comfortably above the threshold. Cross-validation was run to confirm it on data the single partition could not speak for.", { lead: true }),
    P("**Configuration.** Five rotating disjoint test folds over all 799 annotated positives, stratified by lesion composition and verified disjoint with zero training-test intersection. Across the five runs **every positive is tested exactly once**, giving a test set of 799 images rather than 121. Results are reported as paired per-fold differences with sign agreement, because every configuration runs the same folds and pairing cancels the fold-difficulty term, which dominates the unpaired spread."),
    ...TABLE("4.9", "Five-fold rotating cross-validation over all 799 positives. Lesion mAP50, positives-only.",
      ["Configuration", "Mean lesion mAP50", "Range", "vs cocoinit, paired", "Folds favouring"],
      [
        ["cocoinit", "**0.7976 ± 0.0129**", "0.783–0.814", "—", "—"],
        ["byolvindr", "0.7877 ± 0.0320", "0.735–0.820", "−0.0100 ± 0.0278", "2/5"],
        ["cocovindr", "0.7873 ± 0.0157", "0.771–0.805", "**−0.0104 ± 0.0099**", "**1/5**"],
      ], [2, 2.6, 1.8, 2.6, 1.8]),
    ...FIGURE("fig_4_5_cv_paired", "4.5", "Paired per-fold differences (circles) and their means (diamonds), against the ±0.025 threshold. The sign-agreement column matters more than the mean: a real effect points the same way on every fold."),
    P("**Concluded — and a finding is withdrawn.** Every mAP50 contrast sits below the threshold. The sealed partition had cocovindr ahead of cocoinit by 0.058; across five disjoint folds the difference is slightly negative, with four of five folds pointing the other way. **That result is retracted: it was an artefact of a fortunate partition**, which is exactly what rotating test folds exist to expose. The figure is not quoted again in this report.", { lead: true }),

    H3("4.8.1  Recall Told the Opposite Story, and It Was a Mirage"),
    ...TABLE("4.10", "The same fifteen runs read on recall rather than average precision.",
      ["Configuration", "mAP50", "Recall", "Precision"],
      [
        ["cocoinit", "**0.7976**", "0.7144 ± 0.0189", "0.8427"],
        ["cocovindr", "0.7873", "0.7420 ± 0.0234", "0.8029"],
        ["byolvindr", "0.7877", "**0.7695 ± 0.0280**", "0.7629"],
      ], [2.4, 1.8, 2.4, 1.8]),
    P("The paired contrast for byolvindr against cocoinit is +0.0551 ± 0.0284 with **five of five folds agreeing** — a difference exceeding the threshold with perfect sign agreement, which is normally decisive.", { lead: true }),
    P("It was resolved against, by the confidence-free recall ceiling described in the next section: pooled over all 799 positives and 1,211 boxes, every configuration lies within ±0.011 at every box budget, with the signs flipping from column to column. The recall advantage was byolvindr's maximum-F1 operating point sitting lower on the confidence axis, at precision 0.763 against 0.843. **It does not find a single additional lesion.**"),
    P("**The methodological lesson, which very nearly produced a false positive in this report: five-of-five sign agreement on a calibration-dependent metric is not evidence.** The signs agreed because the precision-recall trade-off is systematic — byolvindr is uniformly less confident — and not because anything was being found. **Sign agreement carries weight only on a metric the confound cannot move.** The initialisation axis is therefore closed on the objective, not merely on the summary statistic."),

    H3("4.8.2  The Small-Lesion Wall"),
    ...TABLE("4.11", "Pooled recall by lesion size across all five folds.",
      ["Configuration", "Small (49 boxes)", "Medium (498)", "Large (664)"],
      [
        ["cocoinit", "15/49 = **0.306**", "0.727", "0.922"],
        ["cocovindr", "14/49 = **0.286**", "0.727", "0.902"],
        ["byolvindr", "14/49 = **0.286**", "0.767", "0.938"],
      ], [2.4, 2.4, 1.8, 1.8]),
    P("Small-lesion recall is approximately 0.29 for every initialisation. It is flat across the entire axis, and it is the clearest single statement of where the remaining error lives. Fold test sets are positives-only, so screening and false-alarm rows are zero by construction rather than by merit; those exist only on the sealed 361.", { lead: true }),

    // ── 4.9 ──────────────────────────────────────────────────────────────────
    H2("4.9  The Recall Ceiling"),
    P("**Going in.** With mAP50 stuck at approximately 0.85 on the single-class board, the open question was whether the detector fails to find lesions or finds them and ranks them poorly. The two call for entirely different work.", { lead: true }),
    P("**Configuration.** The fraction of ground-truth boxes covered by any predicted box at IoU ≥ 0.5, **with confidence disregarded entirely**, evaluated against a per-image box budget. Computed on CPU from cached predictions at no additional training cost."),
    ...TABLE("4.12", "Recall ceiling pooled over the five cross-validation folds: 799 positives, 1,211 ground-truth boxes.",
      ["Configuration", "Top 1", "Top 2", "Top 3", "Top 5", "Top 10", "Top 20", "Uncapped"],
      [
        ["cocoinit", "0.541", "0.776", "0.837", "0.896", "0.937", "0.957", "0.983"],
        ["cocovindr", "0.545", "0.783", "0.841", "0.885", "0.926", "0.953", "0.982"],
        ["byolvindr", "0.539", "0.783", "0.835", "0.892", "0.937", "0.960", "0.983"],
      ], [2.2, 1, 1, 1, 1, 1.1, 1.1, 1.4]),
    ...TABLE("4.13", "Recall ceiling on the sealed test set, over the 179 merged lesion boxes, for the eight single-class runs. All eight cells are quoted, because the best of them was selected by this measurement.",
      ["Run", "Top 1", "Top 2", "Top 3", "Top 5", "Top 10", "Top 20"],
      [
        ["sc_cocovindr", "0.592", "0.838", "0.888", "0.933", "0.950", "0.961"],
        ["sc_byolvindr", "0.581", "0.827", "0.872", "0.944", "0.950", "0.967"],
        ["sc_byol", "0.587", "0.810", "0.877", "0.933", "0.955", "0.978"],
        ["sc_cocoinit_mosaic", "0.564", "0.799", "0.849", "0.905", "0.939", "0.961"],
        ["sc_cocoinit", "0.547", "0.776", "0.821", "0.899", "0.950", "0.978"],
        ["sc_cocovindr_mm_w500", "0.587", "0.849", "0.883", "0.927", "0.955", "0.967"],
        ["sc_byolvindr_mm_w500", "0.575", "0.827", "0.877", "0.927", "0.950", "0.967"],
        ["sc_byolvindr_mm_w500_kornia", "0.587", "0.849", "0.888", "**0.950**", "**0.967**", "0.967"],
      ], [3.4, 1, 1, 1, 1, 1.1, 1.1]),
    ...FIGURE("fig_4_6_recall_ceiling", "4.6", "Lesion coverage against the per-image box budget, with confidence disregarded. At five boxes per image the detector already covers 90 to 95 per cent of lesions while its headline average precision stands at approximately 0.85."),
    P("**Concluded — two readings.** First, **coverage does not discriminate between configurations.** All lie within approximately 0.05 at every budget and the ordering shuffles from column to column. Whatever separates them on mAP50 is ranking, not finding — an independent confirmation that the initialisation axis is closed, arriving from a statistic that does not depend on confidence calibration at all.", { lead: true }),
    P("Second, **at five boxes per image the detector already covers 90 to 95 per cent of lesions while its headline mAP50 stands at approximately 0.85.** The remaining gap is entirely ranking and confidence. The lesions are being found and then buried. This is the argument for a rescoring stage and the argument against further initialisation ablations, and it is why the remaining computation went where it did."),
    P("**A correction, stated in place.** The first version of the sealed table was scored against 142 active boxes rather than 179 merged boxes. Five prediction caches had been written before the evaluation ground truth was merged, so they stored two-class ground truth beside predictions from a one-class head, and the 37 correct obsolete detections were counted as false positives. Every number moved. The conclusions survived because the error was a shared denominator and this is a within-table comparison."),
    P("The failure is worth recording as a general lesson: the affected caches read 0.713 to 0.768 where the runs' own summaries read 0.796 to 0.854, and the harness's own reproduction check — which asserts that rescoring cached predictions must reproduce the run's headline exactly — **had been failing in plain sight for weeks** because its output was not read. The signature is unambiguous: a genuine two-class model emits thousands of class-1 boxes at the confidence floor, whereas a one-class head emits exactly zero. That condition now halts."),

    // ── 4.10 ─────────────────────────────────────────────────────────────────
    H2("4.10  Audit of the Benchmark's Image-Level Labels"),
    P("This section precedes the external evaluation because it is what motivated it.", { lead: true }),
    P("**Going in.** The stage-1 classifier returned an AUROC of **1.000** for tuberculosis against sick-but-not-tuberculosis, **1.000** against healthy, and a gate rejecting 100 per cent of healthy and 100 per cent of sick images at 100 per cent sensitivity. This is perfect discrimination on a task where radiologists reach 68.7 per cent, and on the harder of the two contrasts. It was audited rather than recorded."),
    P("**Configuration.** A cross-validated logistic regression was fitted to features chosen to be **incapable of representing a lesion**: the mean and standard deviation of four 40 × 40 background corner patches, which contain no lung and no mediastinum; and the 32-bin global intensity histogram, which has no spatial information whatsoever. A third feature set restricts the histogram to pixels inside the patient, which is what a lung mask would keep."),
    ...TABLE("4.14", "Cross-validated AUROC of a logistic regression on deliberately anatomy-free features. Cross-folder contrasts are those where the label corresponds to the source directory; within-source contrasts share an acquisition pipeline.",
      ["Contrast", "Kind", "n", "Corners", "Histogram", "Thorax"],
      [
        ["TBX11K tb/ vs sick/", "cross-folder", "800", "**0.815**", "0.896", "0.856"],
        ["TBX11K tb/ vs health/", "cross-folder", "800", "**0.806**", "0.940", "0.891"],
        ["Shenzhen TB vs normal", "within-source", "327", "0.706", "0.822", "0.754"],
        ["Montgomery TB vs normal", "within-source", "73", "0.704", "0.616", "**0.497**"],
        ["DA+DB TB vs normal", "within-source", "72", "0.746", "0.537", "0.593"],
      ], [3, 2, 0.9, 1.4, 1.6, 1.3]),
    ...FIGURE("fig_4_7_shortcut_probe", "4.7", "Discrimination achievable from features that contain no anatomy. Eight numbers taken from the black background outside the patient separate the TBX11K tuberculosis directory from its sick directory at an AUROC of 0.815."),
    P("**Eight numbers taken from the black background outside the patient give an AUROC of 0.815 for tuberculosis against other pathology.** In TBX11K the image-level label is the directory, so any folder-level difference in acquisition or normalisation is perfectly confounded with the label.", { lead: true }),
    P("Two corroborating signals sit in the training log itself. The active-versus-obsolete contrast, the one case where both classes live inside the same directory and the shortcut is therefore unavailable, scores only 0.843. And healthy-versus-sick, a genuinely difficult clinical discrimination, comes almost free at 98 per cent four-way accuracy."),
    P("**Lung masking is not the remedy.** The thorax column is the same histogram restricted to pixels inside the patient, and on TBX11K the cue barely weakens, from 0.896 to 0.856. The signature is a global intensity and normalisation difference pervading the image, not a border or collimation artefact that can be cropped away. The external sets behave in the opposite manner — their whole-image cue lives largely outside the thorax, and Montgomery falls to chance once one looks inside — which is itself evidence that the TBX11K effect is of a different kind."),

    H3("4.10.1  No Preprocessing Removes It"),
    ...TABLE("4.15", "The shortcut under four preprocessing schemes, TBX11K tuberculosis against sick.",
      ["Preprocessing", "Corners", "Histogram", "Thorax"],
      [
        ["Raw", "0.811", "0.899", "0.882"],
        ["CLAHE", "0.803", "**0.946**", "0.856"],
        ["Global histogram equalisation", "0.776", "0.828", "0.790"],
        ["Per-image z-score", "0.819", "0.774", "0.782"],
      ], [4, 1.6, 1.8, 1.6]),
    P("**Contrast-limited adaptive histogram equalisation makes the histogram cue worse**, from 0.899 to 0.946, and barely touches the corners — because the corner signal is **geometry, not brightness**: 18.3 per cent of healthy images have entirely black corners against 0.1 per cent of sick images, and no intensity transform changes that.", { lead: true }),
    P("Stacking the mitigations does not rescue it either. Discarding the corners, restricting to pixels inside the thorax and removing the mean and variance together take the histogram cue from 0.899 to 0.794. The distributional shape inside the lungs still carries the directory. **The shortcut is baked into the image statistics and preprocessing cannot remove it.**"),

    H3("4.10.2  The Classifier Collapses on External Sources"),
    P("The decisive test is a source where tuberculosis and normal images share an acquisition pipeline, so that provenance cannot carry the label. The same checkpoint, unchanged:", { lead: true }),
    ...TABLE("4.16", "The image-level classifier in-domain and on three external sources. Accuracy must be read against each source's own majority baseline.",
      ["Set", "n", "Accuracy", "Majority baseline", "Sensitivity", "Specificity"],
      [
        ["TBX11K sealed (TB vs not)", "361", "**100.0%**", "66.5%", "100.0%", "100.0%"],
        ["Shenzhen", "327", "**52.3%**", "51.1%", "100.0%", "**2.5%**"],
        ["Montgomery", "73", "68.5%", "57.5%", "54.8%", "78.6%"],
        ["DA+DB", "72", "87.5%", "69.4%", "59.1%", "100.0%"],
        ["**External pooled**", "472", "**60.2%**", "53.4%", "89.5%", "34.5%"],
      ], [3, 0.9, 1.6, 2.2, 1.6, 1.5]),
    P("**On Shenzhen, the largest external source, the classifier is at chance.**", { lead: true }),
    P("The per-source prediction breakdown is the decisive evidence, because the model does not degrade gracefully — it **shifts wholesale per source**. On Shenzhen, 323 of 327 images are called active, including 156 of 160 normals. On DA+DB, all 50 normals are called sick-but-not-tuberculosis and none are called active. And healthy is predicted **zero times across all 472 external images**, while in-domain it scores 120 out of 120. That is a decision driven by a source-level offset: each dataset lands at a different point on the model's axis and the entire source moves with it."),
    P("**The in-domain reading must be corrected too.** Obsolete recall is 9.5 per cent, two images of 21 — nineteen of 21 obsolete images are called active. The active-versus-obsolete figure of 84.3 per cent is therefore barely above the 82.6 per cent obtainable by answering active every time, a margin of two images. On the one contrast where provenance cannot help, the model learned essentially nothing. The in-domain and external results agree."),
    P("**Concluded.** Any image-level result reported on TBX11K is confounded with provenance."),
    P("⚠ **Credit where it is due, and the claim narrowed accordingly.** The *collapse* itself is not a new observation: the benchmark's own authors evaluated their reformed baselines on Montgomery and Shenzhen without retraining and reported specificities of 0.0 to 3.4 per cent at sensitivities of 99.5 to 100 per cent — the same degenerate behaviour measured here, at almost the same numbers. Section 2.2.1 reproduces their table. What this section contributes is the **cause**, namely that the discrimination is obtainable from features containing no anatomy, so the image-level label is confounded with the acquisition folder rather than merely failing to generalise. To the author's knowledge that diagnosis has not previously been published. Note also that SymFormer's own classification head holds 74 to 78 per cent specificity externally, so the confound is not insurmountable and this report does not claim otherwise."),
    P("**Scope of the finding — the detector arm is not invalidated.** The detector trains on positives only and its mAP50 is scored on positives only, so the folder artefact cannot inflate it. The screening and false-alarm rows are exposed, however, because they involve the negatives; this includes the specificity result in Section 4.12, and it is stated there."),

    // ── 4.11 ─────────────────────────────────────────────────────────────────
    H2("4.11  External Evaluation and Transfer"),
    P("This is the result on which the study rests.", { lead: true }),
    P("**Going in.** Section 4.10 establishes that image-level tuberculosis classification on TBX11K is confounded. The open question was whether the confound reaches the detector."),
    P("**Configuration.** One inference pass over 472 images from three external sources — Shenzhen (327), Montgomery (73) and DA+DB (72) — verified disjoint from the frozen partition. The image-level score is the maximum box confidence. Within each source, tuberculosis and normal images share an acquisition pipeline, so provenance cannot carry the label."),
    ...TABLE("4.17", "The same external images, the same task, two model families.",
      ["Shenzhen TB vs normal (n = 327, within-source)", "Result"],
      [
        ["Image-level classifier", "**0.523** accuracy against a 0.511 baseline — **chance**"],
        ["Detector used as a gate (maximum box confidence)", "**0.9553** AUROC"],
      ], [4, 4.4]),
    ...FIGURE("fig_4_8_external_transfer", "4.8", "The principal result. Left: the image-level classifier against each source's own majority baseline (vertical rule); it is at chance on Shenzhen. Right: the same images scored by the detector's maximum box confidence, against chance (vertical rule)."),
    P("**The mechanism, which is a mechanism and not a correlation: the detector never had access to the shortcut.** It trains on positives only, so it never observed a negative image carrying a label, and no cross-folder contrast existed within its objective for gradient descent to exploit. The classifier trained across all three directories, could exploit the contrast, and did.", { lead: true }),
    P("**This is not a claim that detectors are inherently more robust.** It is a claim about which task formulation exposes a dataset confound, and it is testable: the positives-only training regime is the independent variable."),
    ...TABLE("4.18", "Detector-as-gate AUROC, tuberculosis against each source's own normal images, for three checkpoints.",
      ["Model", "Shenzhen (327)", "Montgomery (73)", "DA+DB (72)", "Pooled (472)"],
      [
        ["sc_byolvindr_mm_w500_kornia", "0.9553", "0.9485", "0.9591", "0.9507"],
        ["sc_byolvindr_mm_w500", "0.9554", "0.9501", "0.9718", "0.9518"],
        ["sc_cocovindr_mm_w500", "0.9631", "0.9063", "0.9836", "0.9477"],
      ], [3.4, 1.7, 1.9, 1.5, 1.5]),

    H3("4.11.1  The Cost of Crossing Domains"),
    ...TABLE("4.19", "In-domain against external discrimination for the same checkpoints. The in-domain column is confounded, so this bounds the provenance inflation rather than measuring it.",
      ["Model", "TBX11K TB vs healthy", "Shenzhen (clean)", "Gap"],
      [
        ["sc_byolvindr_mm_w500_kornia", "0.9915", "0.9553", "**+0.036**"],
        ["sc_byolvindr_mm_w500", "0.9920", "0.9554", "+0.037"],
        ["sc_cocovindr_mm_w500", "0.9936", "0.9631", "+0.031"],
      ], [3.4, 2.4, 2, 1.2]),
    P("TBX11K-healthy and Shenzhen-normal are different populations, so this bounds the inflation rather than measuring it. The contrast that matters is with the classifier, which went from 1.000 to chance on the same move.", { lead: true }),

    H3("4.11.2  It Localises, and Does Not Merely Fire"),
    P("Firing correctly on an image could still be a global-texture effect. Shenzhen's clinical readings name a side, and 102 of 167 notes give an unambiguous one after excluding 53 bilateral and 12 self-contradictory cases. The test is whether the highest-confidence box lands there.", { lead: true }),
    ...TABLE("4.20", "Top-1 box laterality against the side named in the radiologist's report. The side-bias column is the check against a degenerate detector that always fires on one side.",
      ["Model", "Accuracy", "Majority baseline", "Side-bias", "Binomial p"],
      [
        ["sc_byolvindr_mm_w500_kornia", "**0.9020** (92/102)", "0.6863", "0.582", "2.3 × 10⁻⁷"],
        ["sc_byolvindr_mm_w500", "**0.9020** (92/102)", "0.6863", "0.605", "2.3 × 10⁻⁷"],
        ["sc_cocovindr_mm_w500", "**0.9412** (96/102)", "0.6863", "0.573", "3.0 × 10⁻¹⁰"],
      ], [3.2, 2.2, 2.2, 1.4, 1.8]),
    P("**The baseline is 0.686, not 0.5.** Seventy of the 102 cases expect image-left, so a detector that always fired left would score 68.6 per cent having learned nothing. The p-values are computed against the majority rate. The **side-bias column is the check that this did not happen**: at 0.57 to 0.61 the models track the individual case, whereas a degenerate detector would read 1.000. The measurement was validated against synthetic detectors before the real run — an oracle scores 1.000, and an always-left detector scores exactly 0.6863 and is correctly reported as not significant.", { lead: true }),
    P("**Patient right is image left.** A chest radiograph is displayed as though facing the patient. Inverting this turns a working detector into an apparently anti-correlated one; it is asserted in code rather than left as a comment."),
    P("The difference between 0.9412 and 0.9020 is four images out of 102, approximately one standard error, and is consistent with the closed initialisation axis found everywhere else."),

    H3("4.11.3  Scope of the Claim"),
    P("Stated here rather than deferred to Section 4.17, because these limits change how the result should be read.", { lead: true }),
    BULLET("**Tuberculosis versus normal only.** This is the less demanding contrast. Tuberculosis against other pathology is untested, it is the clinically difficult case, and no freely available dataset can test it, because no public source carries both tuberculosis and sick-but-not-tuberculosis images from a shared acquisition pipeline. PadChest or TB Portals under a data use agreement would close this."),
    BULLET("**The external images are TBX11K's own 512 × 512 bundle** of Shenzhen and Montgomery, so they share TBX11K's downsampling. Within a source this does not undermine the gate result, since tuberculosis and normal images received identical treatment, but it means this tests transfer to a new population and scanner, not to a new preprocessing."),
    BULLET("**Laterality is coarse.** It confirms the correct lung half rather than precise localisation, and the notes name the most prominent finding, so a top-1 box on a different genuine lesion is scored as an error. The figure is therefore a floor."),

    // ── 4.12 ─────────────────────────────────────────────────────────────────
    H2("4.12  Screening Performance and Deployability"),
    P("**Going in.** Detection average precision was assumed to be the quantity to optimise.", { lead: true }),
    P("**Configuration.** Every model evaluated at its own threshold, because confidence is not a shared unit across architectures: to flag the same 109 of 121 tuberculosis images, Faster R-CNN requires a confidence of 0.7355 where one YOLO variant requires 0.2385. Sensitivity is held fixed and specificity is read off."),
    ...TABLE("4.21", "Specificity at a fixed sensitivity of 0.90 on the sealed 361-image test set. Every configuration clears the WHO triage bar of 0.70 specificity by more than 20 percentage points.",
      ["Model", "Specificity", "Healthy false alarms", "Sick false alarms", "WHO TPP"],
      [
        ["sc_byolvindr_mm_w500_kornia", "**0.967**", "0.000", "0.067", "PASS"],
        ["sc_byolvindr_mm_w500", "0.958", "0.000", "0.083", "PASS"],
        ["sc_cocovindr", "0.954", "0.000", "0.092", "PASS"],
        ["sc_cocovindr_mm_w500", "0.950", "0.008", "0.092", "PASS"],
        ["sc_byol", "0.950", "0.025", "0.075", "PASS"],
        ["sc_cocoinit", "0.942", "0.008", "0.108", "PASS"],
        ["sc_byolvindr", "0.938", "0.017", "0.108", "PASS"],
        ["sc_cocoinit_mosaic", "0.933", "0.017", "0.117", "PASS"],
      ], [3.4, 1.6, 2.2, 1.9, 1.3]),
    ...FIGURE("fig_4_9_screening_tpp", "4.9", "Specificity at a fixed sensitivity of 0.90, with the WHO Target Product Profile triage threshold marked. Each model is evaluated at its own confidence threshold, because confidence is not a shared unit across architectures."),

    H3("4.12.1  Average Precision Is a Weak Proxy for Deployability"),
    P("A batch-normalisation defect was found and corrected. Identical initialisation, identical augmentation, the only difference being frozen batch normalisation with recalibration:", { lead: true }),
    ...TABLE("4.22", "The effect of correcting a batch-normalisation defect, measured on two different scoreboards.",
      ["Measurement", "Defective", "Corrected", "Δ"],
      [
        ["Active mAP50", "0.7393", "0.7580", "+0.019"],
        ["AUROC against sick-non-TB", "0.9029", "0.9599", "**+0.057**"],
        ["Specificity at 0.90 sensitivity", "0.867", "0.950", "**+0.083**"],
        ["Sick false alarms", "0.242", "0.083", "**2.9× fewer**"],
      ], [3.6, 1.6, 1.6, 2]),
    P("**The correction moved average precision by less than the noise threshold and moved screening specificity by 8.3 points.** Average precision was concealing almost all of the damage. The general form: **on this task, average precision is a weak proxy for deployability, and a defect can be invisible in it while being severe in the metric that determines clinical usefulness.** This retrospectively justifies the entire batch-normalisation investigation, which on average precision alone appeared to be a gain of 0.019 for a great deal of work.", { lead: true }),
    P("Consistently with this, the screening ordering across the two-class board is close to the inverse of the detection ordering — the weakest detector measured was the strongest screener. **Average precision cannot tell you what to deploy.**"),
    P("These rows involve the negatives and are therefore exposed to the confound in Section 4.10. They are reported because the ranking among detectors remains informative, but the absolute specificity figures are measured on TBX11K's own negatives and should not be read as an estimate of external screening performance. The external evidence in Section 4.11 is what supports the transfer claim."),
    P("**Concluded.** The deliverable two-class model is the corrected COCO-initialised RetinaNet, which is also the **simplest configuration on the board**: COCO initialisation, the default freeze depth, geometric augmentation and corrected batch normalisation, with no self-supervision, no VinDr stage and no mosaic. It exceeds the YOLO champion on detection and on screening, and produces less than half the champion's false alarms on sick-but-not-tuberculosis patients, which is the population that matters for triage."),

    // ── 4.13 ─────────────────────────────────────────────────────────────────
    H2("4.13  Crop-Level Rescoring"),
    P("**Going in.** The third pipeline stage had been eliminated on a co-occurrence measurement, counted from the annotation file rather than assumed.", { lead: true }),
    ...TABLE("4.23", "Co-occurrence of the two lesion types within a single image.",
      ["", "Active only", "Obsolete only", "Both"],
      [
        ["Dataset-wide (799 images)", "630", "139", "**30** (3.8%)"],
        ["Sealed test set (121 images)", "95", "21", "**5** (4.1%)"],
      ], [4, 1.8, 1.8, 1.8]),
    P("Only 11 of 179 test boxes, six per cent, lie in mixed images. If an image-level classifier assigns one label per image and every box inherits it, calling all five mixed images active loses **zero active boxes**. On the active board, label inheritance costs nothing.", { lead: true }),
    P("**But the stage had two jobs and only one is genuinely dead.** Labelling is unnecessary. Rescoring is not — Section 4.9 shows the remaining gap is ranking. Any statement that the stage was dropped must say which job was dropped."),
    P("**The elimination also assumed a perfect classifier.** With a real one the arithmetic changes: per-image inheritance emits one hard label per image, so obsolete average precision is **0.000 by construction** whenever the argument-maximum is never obsolete."),
    P("**Configuration.** A crop-level classifier: ResNet-50 from the BYOL → VinDr trunk, 851 training crops of which 684 are active and 167 obsolete, crops padded for context, boxes jittered to imitate detector output, and balanced sampling with an **identical augmentation policy applied to both classes**. That last detail matters: augmenting only the minority class makes the augmentation itself the class cue, which is a self-inflicted shortcut of exactly the kind Section 4.10 concerns."),
    P("**Why a crop classifier can work where the image-level one could not:** active and obsolete lesions both live inside the same directory, so the provenance signature is constant across this task and carries zero information. It is the one image-level contrast in TBX11K that is not confounded, and it is why the active-versus-obsolete figure was only 0.843 while everything else came free."),
    P("**Fusion must be soft, and the training prior must be undone.** Each box emits both an active and an obsolete hypothesis weighted by the classifier's probabilities; average precision integrates over confidence, so a hard label discards exactly the signal the metric rewards. And balanced sampling leaves the output prior at 50/50 when the truth is 80/20, inflating the obsolete probability roughly fourfold on every box. The correction adds the log-ratio of the true class priors to the temperature-scaled log-odds. The first fusion omitted that correction and read as the classifier trading obsolete for active, with active falling from 0.770 to 0.738. **That was a calibration defect, not a real trade-off.**"),
    P("The prior setting and temperature were selected on validation and the test set was read once at the chosen setting."),
    ...TABLE("4.24", "Per-box class assignment on the two-class board. All rows use the same detector; only the class assignment differs.",
      ["Method", "Active (142)", "Obsolete (37)", "Mean"],
      [
        ["All-active inheritance", "0.770", "**0.000**", "0.385"],
        ["Raw fusion without prior correction (the defect)", "0.738", "0.224", "0.481"],
        ["**Crop classifier, validation-selected**", "**0.794**", "**0.363**", "**0.578**"],
        ["Oracle — a perfect classifier", "0.864", "0.704", "0.784"],
      ], [4.4, 1.6, 1.6, 1.3]),
    ...FIGURE("fig_4_10_crop_fusion", "4.10", "Average precision for the two lesion classes under three assignment schemes. Active rises as well as obsolete, so the crop classifier is not trading one against the other."),
    P("**Concluded.** Active rises as well as obsolete, which is not obvious: under all-active inheritance every box over an obsolete lesion is an active false positive, and down-weighting those removes them. It is therefore not a trade. The classifier captures approximately 52 per cent of the oracle's obsolete headroom and 26 per cent of its active headroom.", { lead: true }),
    P("The validation surface is nearly flat across the temperature range, so the temperature is weakly determined — but the test figures are correspondingly insensitive, so the result is robust to the choice rather than balanced on it. The classifier also overfits considerably: training loss reaches 0.065, and obsolete recall decays over training, from 0.800 at epoch 1 to 0.343 at the selected epoch, while active recall climbs to 0.959. Balanced sampling corrects the gradient balance, not the fact that there are only 167 unique obsolete crops."),
    P("Selecting the temperature from the test sweep would be test-set tuning and would void this result."),

    // ── 4.14 ─────────────────────────────────────────────────────────────────
    H2("4.14  Obsolete Tuberculosis as a Class"),
    P("The following holds uniformly across all eleven two-class torchvision runs, every initialisation and every freeze depth. Of the 37 obsolete ground-truth boxes in the sealed test set:", { lead: true }),
    ...TABLE("4.25", "Detection and labelling of obsolete lesions across all eleven two-class runs.",
      ["Outcome", "Range across 11 runs"],
      [
        ["Localised at IoU ≥ 0.5", "**28–33 of 37**"],
        ["But labelled active", "17–29 of 37"],
        ["Correctly labelled obsolete", "**0–13 of 37**"],
        ["Obsolete mAP50", "**0.160–0.271**, never higher"],
      ], [4, 4]),
    P("**The boxes are correct and the class head is wrong.** This is a classification failure, not a detection failure, and no amount of localisation work addresses it. The cause is in the data: 167 obsolete training boxes, 19.6 per cent of 851, to learn a genuinely difficult semantic distinction between active and healed disease.", { lead: true }),
    P("Quote the confidence-integrated obsolete average precision and not the confusion-matrix cell. The count of correctly labelled boxes at a confidence of 0.25 swings from 0 to 13 across runs whose overall average precision is identical — a textbook instance of the trap in Section 4.3."),
    P("This finding is what makes the single-class detector safe: it localises obsolete lesions adequately and merely mislabels them, so merging the classes discards nothing the detector was doing well. Active-versus-obsolete moved to the classifier stages, where Section 4.13 shows it can be partly recovered."),

    // ── 4.15 ─────────────────────────────────────────────────────────────────
    H2("4.15  Discussion of Findings"),
    P("Four threads, drawn together.", { lead: true }),
    P("**It is a data problem, not a recipe problem.** Ten configurations spanning initialisation, freeze depth and augmentation lie inside one band narrower than the measurement's own noise, and cross-validation over all 799 positives independently confirms it. The two levers that remain are more annotated data and a rescoring stage, and the recall ceiling identifies which of the two addresses the larger share of the remaining error."),
    P("**Average precision is a weak proxy for deployability.** A defect invisible in average precision cost 8.3 points of screening specificity, and the screening ordering across detectors is close to the inverse of the detection ordering. A project that optimises average precision alone can improve its headline figure while degrading the property that determines whether the system is usable."),
    P("**A benchmark's labels must be audited before results built on them mean anything.** The perfect image-level score on TBX11K was reading the directory an image came from. Nothing in the training log flagged it, and no preprocessing tested removes it. The audit cost a single CPU-only afternoon and changed the direction of the project."),
    P("**Task formulation, not architecture, determined whether the shortcut was available.** The detector escaped the confound because it trains on positives only and therefore never observed a negative carrying a label. This is a design property that can be reasoned about in advance, and it suggests a general practice: where a dataset's negatives and positives originate from different sources, a formulation that never contrasts them is structurally protected."),

    // ── 4.16 ─────────────────────────────────────────────────────────────────
    H2("4.16  Threats to Validity and Defects Found"),
    P("These are recorded because several took a measurable share of the project, and because a report that omits them overstates the reliability of everything above.", { lead: true }),
    P("**Silent training on zero boxes.** A partition file present on disk caused the split loader to return early and never invoke label generation, so every image loaded with **zero boxes**. This does not crash and does not trip the non-finite guard, because focal loss with no positives is simply small. It reads as a loss falling from 0.0336 to 0.0014 with a validation mAP50 of 0.0000, and it would run the full 120 epochs to a complete and worthless result file. **A healthy run starts near a loss of 1.1 to 1.5; anything below roughly 0.1 at epoch 1 has no targets.** Fixed at source and backed by an assertion that halts."),
    P("**The partition cannot be regenerated.** The stratified shuffle seeds from a string hash, and Python randomises string hashing per process unless the seed is set before interpreter start. Measured across three consecutive runs of the same machine, one key hashed to 186, 201 and 516. A rebuild therefore deals a different sealed test set, and images sealed on one machine become training data on another. The stored file is the authority and a missing file is a halt."),
    P("**An intermittent divergence, root-caused to the warm-up length.** Six of eight mosaic-family runs failed against zero of eight geometric-augmentation runs, which had been attributed to the augmentation. The actual cause was that the warm-up length was compared against a per-micro-batch counter, so it always resolved to one epoch — 35 optimiser steps at every batch and accumulation setting tried. That is the reference formula, but it is a COCO-sized heuristic: one epoch is thousands of steps on 118,000 images and 35 on 559. A reference implementation at the same learning rate and effective batch size warms up over 1,000 steps. The failure itself is a float16 overflow: the float32 forward pass gives a healthy loss of 1.37 while peak activation reaches 163 per cent of the float16 ceiling, and frozen batch normalisation is the enabling condition, because nothing renormalises the trunk as activations compound. A warm-up of 500 optimiser steps is required on every run, and the requirement is initialisation-dependent, so a batch of runs at the shorter warm-up would have completed with holes in one arm only, destroying the contrast being measured."),
    P("**On a frozen-batch-normalisation trunk, a weight audit cannot detect divergence.** Weight magnitude moved from 509.20 to 509.13 and the absolute maximum was identical, while the classification head's weights grew 107.7 per cent in a single epoch. An earlier audit cleared these checkpoints as healthy on exactly that evidence. Activations must be instrumented."),
    P("**The training path does not seed.** Seeding is wired into the YOLO path only. No result on the torchvision arm is exactly reproducible, replicate runs are genuine replicates rather than seed variants, and this is why the intermittent divergence could never be reproduced on demand nor a fix confirmed from a single run. This is the least expensive unspent reliability improvement and is listed in Section 5.4."),
    P("**A superseded checkpoint.** The run directory for one early RetinaNet run was overwritten by a later two-epoch smoke run, so its stored weights are the smoke checkpoint and the weights behind its reported figure no longer exist. That model survives only as cached predictions dated before the overwrite, which is where its row in Section 4.4 comes from. It is recorded here so that no attempt is made to rescore that file."),
    P("**Comparing detector outputs by rank is invalid.** Comparing the first n boxes index-wise reported a maximum box displacement of 462 pixels and 103 class mismatches for what was in fact a difference of one ten-thousandth in average precision: 100 predictions per image sit near the confidence floor, so a small score shift reshuffles ranks and different objects are compared. Detections must be matched by intersection-over-union."),

    // ── 4.17 ─────────────────────────────────────────────────────────────────
    H2("4.17  Limitations of the Study"),
    BULLET("**Single-seed cells.** Most exploratory configurations were run once. With σ ≈ 0.010 and a budget of roughly one hour per run, three-seed confirmation was affordable only for the claims that depend on it."),
    BULLET("**The best single-class figure is optimistically biased.** The leading run at 0.871 is the maximum of eight single-seed cells spanning 0.796 to 0.871 and was selected by that number. All eight are quoted in Section 4.9."),
    BULLET("**The training path is not reproducible**, as described in Section 4.16."),
    BULLET("**559 training images**, which every ablation in Section 4.5 identifies as the binding constraint."),
    BULLET("**512 × 512 resolution**, imposed by a 6 GB memory budget. Small-lesion recall is approximately 0.29 and higher input resolution is the obvious untried remedy."),
    BULLET("**Tuberculosis versus normal only, externally.** The clinically difficult contrast is untested and is not testable with freely available data."),
    BULLET("**The external sets share TBX11K's preprocessing**, so the transfer demonstrated is across population and scanner, not across preprocessing."),
    BULLET("**No access to the official benchmark's evaluation server**, so no directly literature-comparable figure exists."),
    BULLET("**The screening rows are exposed to the provenance confound**, since they involve the negatives."),
    BULLET("**No clinical or prospective validation.** Nothing in this work has been applied to a patient."),
  ];
};
