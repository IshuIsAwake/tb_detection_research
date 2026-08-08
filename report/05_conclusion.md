# Chapter 5 — Conclusion and Future Work

> **Drafted 2026-08-07.** This chapter introduces no number and no figure that has not
> already appeared in Chapter 4. Where a figure is quoted it is to close a claim, not to
> present new evidence.

---

## 5.1 Summary of the Work

This project started from a narrow question: on TB lesion detection, which of the standard
interventions actually moves the number. The plan was to put several CNN detector families
on equal footing, then test two techniques that are under-used on this task — in-domain
self-supervised pretraining, and a photometric preprocessing front-end whose parameters
are learned rather than fixed — against that baseline.

The first thing that had to be built was the measurement, not the model. Published TB
detection results are not on a common footing: they differ in dataset, split, resolution
and average-precision convention, and Section 4.2.2 shows the convention alone moves one
model by 0.0003 and another by 0.065, so no constant correction exists. A frozen split, one
metric and one scoring implementation had to exist before any comparison meant anything.
That apparatus is Chapter 3 and it took a large share of the project. The first thing it
produced was its own noise floor: three replicate pairs of an unchanged configuration
differed by 0.0000, 0.0082 and 0.0255, which fixes σ ≈ 0.010 and a significance bar of
±0.025. Several differences that had already been written down as findings did not survive
that bar.

With the bar in place, the ablations came back null. Ten configurations spanning four
pretraining chains, three freeze depths and three augmentation policies gave a mean of
0.7561 with a standard deviation of 0.0096 — one band narrower than the bar itself.
Five-fold rotating cross-validation over all 799 annotated positives confirmed it
independently and, in doing so, retired a +0.058 initialisation effect that the single
sealed split had reported as real. Both of the under-used techniques came back null too,
each with a mechanism rather than a shrug. The remaining explanation is the one the earlier
YOLO arm also terminated on: 559 training images is the wall, and this is a data problem
rather than a recipe problem.

The measurement that changed what the project was about came from the other stage. The
image-level classifier reached AUROC 1.000 on the sealed test set — perfect discrimination
on a task where radiologists reach 68.7 per cent. Rather than record it, it was audited.
A logistic regression fitted to eight numbers taken from the black background *outside the
patient* separates TBX11K's TB folder from its sick-but-not-TB folder at AUROC 0.815; no
preprocessing tested removes the cue, and lung masking barely weakens it. In TBX11K the
image-level label is the folder. The same checkpoint scores 52.3 per cent against a 51.1
per cent baseline on external Shenzhen radiographs, which is chance.

The detector did not follow it down. On the same external images the detector used as a
gate reaches AUROC 0.9553 on Shenzhen and puts its highest-confidence box on the lung the
reporting radiologist named in 90 to 94 per cent of cases, against a 68.6 per cent majority
baseline. The reason is structural: the detector trains on positives only, so it never saw
a negative image *carrying a label*, and no cross-folder contrast existed inside its
training objective for gradient descent to exploit. That is the result the report rests on,
and finding it turned the project from "which technique wins" into "which task formulation
is safe from the benchmark's own defect".

The honest shape of the work, then, is that it contains more measurements that closed a
question than measurements that improved a number, and that its one positive result arrived
from auditing rather than from modelling.

---

## 5.2 Major Contributions

Reported against the six contributions stated in Section 1.5, with the limit of each claim
given alongside it.

**C1 — The harness and its noise floor.** A stratified split built once and frozen, with a
documented failure mode that makes regenerating it unsafe (Section 4.16); one
COCO-convention scoring path used by every architecture; and a measured run-to-run standard
deviation of σ ≈ 0.010 mAP50. The ±0.025 bar derived from it is applied to every claim in
this report, including several of our own earlier ones, which are struck through in Chapter
4 rather than deleted. ⚠ **The limit:** σ is estimated from three replicate pairs on one
arm, which is a small sample, and the torchvision training path does not seed, so those
pairs are genuine replicates rather than seed variants. The bar should be read as the right
order of magnitude, not as a precise quantity.

**C2 — The two-stage pipeline and the measurement that reshaped it.** An image-level
classifier followed by a single-class lesion detector. The third stage originally planned —
a per-lesion active-versus-obsolete classifier — was dropped on a co-occurrence count (only
30 of 799 annotated images carry both lesion types), and then partly reinstated as a
crop-level rescorer once Section 4.9 showed the remaining error was ranking. That rescorer
lifts obsolete average precision from 0.000 to 0.363 and lifts active precision at the same
time, so it is not a trade. ⚠ **The limit:** the oracle ceiling for the same fusion is
0.704, so roughly half the available headroom is still unrecovered; the crop classifier
overfits 167 unique obsolete crops; and the fusion temperature is only weakly determined by
validation (Section 4.13).

**C3 — A negative result on the standard recipe axes.** Initialisation, backbone freeze
depth and augmentation policy, each varied with everything else held fixed, produce ten
configurations inside one band narrower than the significance bar. Cross-validation over
all 799 positives agrees, and the confidence-free recall ceiling agrees from a third
direction that cannot be moved by calibration at all. ⚠ **The limit:** this is a statement
about *this data scale and this architecture family*, not a claim that initialisation never
matters. Section 4.6 shows the opposite at rung 0, and the VinDr trajectories show
initialisation stops mattering precisely once there is enough supervised in-domain data to
overwrite it.

**C4 — Two under-used techniques, implemented and measured as nulls, each with a
mechanism.** Self-supervised BYOL pretraining on 112,120 unlabelled chest X-rays buys
nothing at any configuration one would deploy, but beats a matched COCO control by +0.0975
mAP50 when the trunk is frozen — about four times the bar. The representation is real and
gets overwritten during fine-tuning, so the correct framing is an incomplete transfer rather
than a poor representation. The learnable photometric front-end converged to γ = 0.9986,
c = 1.0069, s = −0.0073 — within about one per cent of the identity — at a stationary point,
and changed lesion coverage by one box in 179. ⚠ **The limits:** the rung-0 diagnostic is a
single configuration and is explicitly not a recommendation to freeze; the self-supervised
stage ran at a lower resolution than the detector it feeds, which Section 5.4 names as a
plausible reason it underperformed; and the front-end result is one treatment–control pair
whose realised training trajectories differed in more than the flag under test.

**C5 — An audit showing the benchmark's image-level labels are confounded with
provenance.** Eight anatomy-free background numbers give AUROC 0.815 for TB versus
sick-non-TB. CLAHE makes the histogram cue *worse*, the best mitigation stack still leaves
0.794, and the classifier collapses to chance externally. ⚠ **The limit, and it is a real
narrowing:** that image-level TB models collapse on external sources is **already
published** — the benchmark's own authors report specificities of 0.0 to 3.4 per cent on
Montgomery and Shenzhen (Section 2.2.1). What is contributed here is the **cause**: the
discrimination is obtainable from features containing no anatomy, so the label is
confounded with the acquisition folder rather than merely failing to generalise. Note also
that SymFormer's own classification head holds 74 to 78 per cent specificity externally, so
the confound is not insurmountable and this report does not claim it is.

**C6 — The detector transfers where the classifier does not, for a structural reason.** On
472 external images from three unseen sources the classifier is at chance while the detector
used as a gate holds a pooled AUROC between 0.948 and 0.952 across three checkpoints, and
its top-1 box lands on the radiologist's named lung in 90 to 94 per cent of cases
(p ≤ 2.3 × 10⁻⁷ against the 68.6 per cent majority rate). ⚠ **The limits, all three stated
in Section 4.11.3:** the contrast is TB versus **normal** only, which is the easier one, and
TB versus other pathology is untested because no free dataset supports it; the external
images are TBX11K's own 512 × 512 bundle, so this tests transfer to a new population and
scanner rather than to a new preprocessing; and laterality confirms the correct lung half
rather than precise localisation, which makes that figure a floor. The claim is about which
*task formulation* exposes a dataset confound, and it is not a claim that detectors are
inherently more robust.

One supporting result is worth naming separately because it decided where the remaining
compute went: **the remaining average-precision gap is ranking rather than finding.** At
five boxes per image, with confidence disregarded entirely, the detector already covers 90
to 95 per cent of ground-truth lesions while its headline mAP50 stands at about 0.85. The
lesions are being found and then buried.

---

## 5.3 Conclusions

Reported against each objective from Section 1.3 in turn, with a plain verdict.

**O1 — Build one measurement harness and freeze it. Met.** One split, built once and never
regenerated, one metric, and one scoring implementation used by every architecture. The
freeze is enforced rather than merely intended: the split file on disk is the authority and
a missing file halts the run, because Section 4.16 shows a rebuild deals a different sealed
test set.

**O2 — Establish the harness's own noise before trusting a result from it. Met.** σ ≈ 0.010
from three replicate pairs, a ±0.025 bar, and an independent corroboration from the earlier
*k*-fold study in which split variance was no larger than seed variance. The bar was applied
retrospectively as well as prospectively, which is why this report retracts several of its
own earlier findings.

**O3 — Benchmark CNN detector families on equal footing. Met, with one limit that cannot be
closed from here.** YOLOv8, RetinaNet and Faster R-CNN were trained on the same split at the
same resolution and rescored through the same implementation, and RetinaNet leads the
board. ⚠ The limit is that the official TBX11K evaluation server was retired at the end
of 2025, so no number in this report is measured on the withheld official test set. What is
meaningful is the **ordering**, which reproduces the published one; the absolute figures are
comparable to the literature only by definition of the metric, and this report claims no
result over SymFormer or any other published entry.

**O4 — Ablate the recipe axes to find which matter at this data scale. Met, and the answer
is negative.** All three axes are closed by measurement. This is reported as a finding
rather than as a failure, because knowing that the recipe is not the lever is what
redirected the remaining compute to evaluation and auditing, and it is the conclusion the
whole ablation was designed to be able to reach.

**O5 — Implement and honestly measure two under-used techniques. Met as an implementation,
not met as an improvement — and the distinction is worth stating plainly.** Both techniques
were built, exercised and measured against a pre-stated bar, and both came back null on the
product metric. Neither is offered as a contribution to accuracy. What they contribute is a
mechanism apiece: BYOL is a real representation transferred incompletely, and the learnable
front-end is a stationary point at the identity, which says something about the detection
objective rather than about the front-end. An implemented method with an explained null is
the honest deliverable here, and no reading of this report should take either as a
recommendation.

**O6 — Evaluate beyond the single held-out split. Met.** Five-fold rotating
cross-validation over all 799 positives, so every annotated positive is tested exactly once;
a confidence-free recall ceiling that no calibration shift can move; and 472 external images
from three sources that were never trained on. The cross-validation earned its cost
immediately by retiring the +0.058 effect, and the recall ceiling resolved a five-of-five
sign agreement that would otherwise have entered this report as a false positive.

**O7 — Audit the benchmark's own labels before reporting numbers on them. Met, and it
changed the report.** The audit was explicit — features chosen to be incapable of
representing a lesion — and it answered in the affirmative. Its consequence is recorded
honestly in both directions: the detector's average precision is unaffected because it is
scored on positives only, while the screening and false-alarm rows *are* exposed, and
Section 4.12 says so at the table rather than in a footnote.

**O8 — Identify the configuration that should be deployed, and say what it would take.
Partly met.** The first half is met: `retinanet_cocoinit_recal_s0` was selected on
specificity at fixed sensitivity rather than on average precision, and it is also the
simplest configuration on the board — COCO initialisation, default freeze depth, geometric
augmentation, corrected batch normalisation, and none of the additions this project built.
The second half is not met and was never attempted. Deployment remains future work, exactly
as Section 1.4.3 states, and Section 5.4.3 lists what it would involve.

Three conclusions are worth stating in their own right.

1. **At this data scale, the recipe is not the lever.** Ten configurations spanning
   initialisation, freeze depth and augmentation sit inside one band narrower than the
   measurement's own noise, confirmed by rotating cross-validation and, from a third and
   calibration-independent direction, by the recall ceiling. More annotated lesion data is
   the remaining direction, and small-lesion recall — flat at about 0.29 across every
   configuration tested — is where the shortfall concentrates.

2. **Average precision is a weak proxy for deployability.** A batch-normalisation defect
   that moved average precision by less than the noise bar moved screening specificity by
   8.3 points and cut false alarms on sick-but-not-TB patients by a factor of 2.9. Across
   the two-class board the screening ordering is close to the inverse of the detection
   ordering, and the weakest detector measured was the strongest screener. A project that
   optimises average precision alone can improve its headline figure while degrading the
   property that decides whether the system is usable.

3. **A benchmark's labels have to be audited before results on them mean anything.** The
   perfect image-level score on TBX11K was reading the folder an image came from. Nothing in
   the training log flagged it, no preprocessing tested removes it, and the audit that found
   it cost one CPU-only afternoon. The detector escaped the same confound because of how its
   training objective is constructed and not because it is a detector — which is a property
   that can be reasoned about in advance, and suggests a general practice: where a dataset's
   positives and negatives come from different sources, a formulation that never contrasts
   them is structurally protected.

⚠ **What this report does not conclude.** None of this is a claim of clinical readiness.
Every number here is retrospective and measured on public datasets; nothing has been applied
to a patient; the external evaluation covers TB versus normal only, which is the easier
contrast; and the clinically hard contrast — TB versus other pathology on an unseen source —
is untested and could not be tested with freely available data. The detector clears the WHO
triage bar on TBX11K's own sealed negatives with room to spare, and that is a statement
about this benchmark rather than about a clinic.

---

## 5.4 Future Scope

Split into three tiers rather than one list, because they differ by roughly two orders of
magnitude in cost and it would be misleading to present them together.

### 5.4.1 Cheap and unspent — days of work

- **Seed the torchvision training path.** No result on that arm is exactly reproducible,
  and Section 4.16 shows this is why the intermittent divergence could never be reproduced
  on demand nor a fix confirmed from a single run. This is the cheapest reliability
  improvement left, and it should be done before any further run on that arm.
- **Score the final-epoch weights beside the selected ones.** CPU-only, from checkpoints
  that already exist. Checkpoint selection uses a 119-image validation set, which is small
  enough that hard selection may be contributing noise rather than removing it.
- **Multi-seed the eight single-class cells.** Section 4.17 records that the best of them
  was selected *by* the number that makes it best, out of eight single-seed cells spanning
  0.796 to 0.871. Three seeds per cell would turn an argmax into a measurement.
- **Test-time augmentation.** Inference only, no retraining, and it was never measured on
  the final detector.
- **Score the crop rescorer on Montgomery's clinical readings**, which name whether disease
  is active or healed and would therefore give an external, within-source
  active-versus-obsolete test set — the one image-level contrast that provenance cannot
  carry. ⚠ Three caveats: the usable case count is very small, the readings reflect
  treatment history rather than image evidence alone, and Section 3.4 records only the
  image-level class for that set, so every case would need to be checked by hand first.

### 5.4.2 The direction the evidence points

- **More annotated lesion data.** Every recipe axis is closed by measurement and 559
  training images is the binding constraint. This is the finding, so it is the first item.
  It is also the most expensive of the four, because lesion boxes require a radiologist.
- **A rescorer rather than a better detector.** At five boxes per image the detector already
  covers 90 to 95 per cent of lesions while headline mAP50 is about 0.85, so the remaining
  gap is ranking. Section 4.13 shows one such stage working on the obsolete class; the same
  argument applies to the single-class board.
- **Small-lesion recall specifically.** It is flat at about 0.29 across every configuration
  tested, which makes it the clearest single statement of where the remaining error lives.
  Higher input resolution is the obvious untried lever, and it is exactly what the 6 GB
  memory budget prevented.
- **A dataset that supports TB versus other pathology externally.** This is the largest gap
  in the headline result. No free source carries both TB and sick-but-not-TB images from one
  acquisition pipeline; PadChest or NIAID TB Portals under a data use agreement would close
  it, and the data use agreement is the whole cost.

### 5.4.3 Larger work, with the cost stated

- **Transformer and state-space backbones**, once chest-X-ray-pretrained weights exist for
  them. The blocker recorded in Section 1.4.3 is concrete rather than a preference: training
  such a backbone from scratch on 799 annotated images is not a defensible use of compute,
  and the pretrained weights that would make it defensible do not exist publicly.
- **Self-supervised pretraining at the detector's resolution.** Pretraining a ResNet-50 at
  512 pixels was estimated at roughly 31 hours for 30 epochs and was not affordable here, so
  the self-supervised stage ran below the resolution of the detector it feeds. That
  mismatch is a plausible reason the arm underperformed and it is testable directly.
- **Repeating the label audit on other benchmarks.** The audit is cheap, generic and
  CPU-only — background statistics against the image-level label — and there is no reason to
  believe TBX11K is the only public medical benchmark whose folders differ by acquisition.
- **Deployment.** An inference service, an offline package for a portable X-ray unit in a
  district clinic, and prospective evaluation against a confirmatory test. ⛔ **None of this
  was attempted and none of it is claimed.** The gap between a sealed retrospective test set
  and a clinic is not one this report is in a position to estimate.

What this project leaves behind is smaller than what it set out to build, and more useful
than it expected: a frozen split and a single scoring path that make the next comparison on
this benchmark mean something, a noise floor that says which differences are worth
reporting, and a cheap audit that says which of this benchmark's labels can be trusted.

---

> **[TO FILL]** Confirm before submission that no deployment artefact is expected as part of
> the deliverable. This chapter, objective O8 and Section 1.4.3 all state that deployment is
> future work; if that changes, all three need editing together.
