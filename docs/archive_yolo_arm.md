# Archive — the closed YOLO arm (exp1–exp10, cp_exp, CodaLab, the yolov8n SSL attempt)

**Everything in this file is CLOSED.** It was split out of `RESULTS.md` on 2026-08-02 so the
live document stays readable in one sitting. Nothing was edited on the way out — this is the
original text, corrections and strikethroughs intact.

**Do not read this file to "get up to speed."** `RESULTS.md` carries the state, the board of
numbers, and every landmine that is still live. Come here only when a task names one of these
arms and you need the derivation behind a one-line summary.

⚠ **Units:** every Active mAP50 below is **Ultralytics-val AP**, which is INFLATED relative to
the COCO convention the literature uses (champion s0 0.7625 → 0.734). The offset is
model-specific and cannot be subtracted as a constant. See `RESULTS.md` § "Two AP conventions".

---

## exp1 — YOLOv8n floor (positives-only, aug off)

- Bottleneck is **recall, not box quality** (matched IoU ~0.74 — lesions are
  missed, not mislocated).
- **Overfits by ~epoch 12** — more epochs hurt.
- **Active ≫ Obsolete** (class imbalance; Obsolete barely learnable).
- Fires on **sick (non-TB) lungs ~2–3× the healthy rate** — confuses other
  pathology with TB.
- Resolution: at equal batch 1024 > 512, but 512@16 > 1024@8 (batch is a lever).

## exp2 — negatives in detector training

- Background negatives **collapse false alarms** (even 0.25:1, saturates at once)
  but **cap TB sensitivity at ~60%**.
- **Decision: specificity belongs in the classifier; keep the detector
  positives-only / sensitive.** Negatives lever closed for the detector.
- Ratio (0.25/0.5/1.0) unresolvable — single-seed noise ≥ effect.

## exp3 — augmentation screen (512 @ batch 16, positives-only)

- **Augmentation is the biggest lever yet.** Active mAP50 0.53 (off) → 0.74
  (mosaic).
- **Fixes the overfitting**: val-mAP peak moves from epoch ~7 to ~110–145.
- Domain pruning held: brightness (`geo_photo`) and the kitchen sink (`default`)
  **underperform plain geometry** — ruled out.
- Finalists carried forward: **geo** and **mosaic**.

## exp4 — multi-seed validation (3 seeds)

- **mosaic is the augmentation finalist.** Active mAP50 across seeds at 1024:
  mosaic [0.683–0.699] vs geo [0.667–0.671] — bands don't overlap.
- **mixup adds nothing** (mosaic 0.707 vs mosaic_mixup 0.726 at 512, bands fully
  overlap) — ruled out.
- ~~geo has better Obsolete~~ — **retracted**: geo's 512 Obsolete edge
  (0.320 vs 0.272) was single-seed luck; multi-seed both ~0.20 (tied). Obsolete
  is noise — some seeds predict zero Obsolete at all.
- ~~512@16 clearly beats 1024@8~~ — **corrected**: that anchored on one lucky
  512 seed. Multi-seed, **1024@8 ≈ 512@16** (mild 512 edge on mAP; 1024 slightly
  better medium recall; 512 is noisier, ±0.029 vs ±0.008).
- **Final detector config: mosaic @ 512, batch 16.**

## exp5 — k-fold CV (k=5, stratified, positives-only)

- **The mosaic@512 number is robust — not split luck.** Active mAP50 across 5
  rotating test folds (every positive tested once): **0.697 ± 0.023** (range
  0.672–0.723). The frozen-split value (~0.71) sits inside one std.
- **Split variance < seed variance.** CV std (±0.023) is no larger than the
  seed-only std at 512 (±0.029, exp4) — which images land in test barely moves
  the result; the training seed is the bigger wobble.
- **±~0.025 Active mAP50 is the significance bar** for exp6+: a later
  "improvement" smaller than this isn't distinguishable from noise.
- **Obsolete reconfirmed as noise** (0.177 ± 0.047, fold range 0.097–0.211) —
  headline stays Active-only.
- Guardrails stable: loc IoU 0.739 ± 0.008 (box quality is consistently fine —
  recall is the bottleneck), medium recall 0.467 ± 0.033. Recall-at-threshold is
  the noisy metric (0.675 ± 0.077; fold 0 dips to 0.54 but its mAP50/IoU are
  normal) — read mAP50, not single-fold recall.

## exp6 — init × freeze (VinDr-init vs COCO, + freeze depth), 512 @ batch 16

Two single-seed freeze ladders (mosaic, mosaic_mixup) over freeze ∈ {none, 4, 8,
10, 13} from the VinDr backbone, then the finalist confirmed at 3 seeds.

- **NEW CHAMPION CONFIG: VinDr-init + mosaic_mixup + full fine-tune (freeze=none)
  → Active mAP50 = 0.745 ± 0.028** (3 seeds: 0.762 / 0.706 / 0.767). Beats the
  exp4 locked baseline (COCO+mosaic, 0.707) by +0.038 — clears the ±0.025 bar.
- **But the win is mostly mixup, not VinDr** (honest decomposition, all 512@16
  full-FT, 3 seeds each):
    - COCO + mosaic   0.707 ± 0.024   (exp4 baseline)
    - COCO + mixup    0.726 ± 0.025   (+0.019 — the mixup step)
    - VinDr + mixup   0.745 ± 0.028   (+0.019 — the VinDr step)
  Each step alone (~0.019) is **inside** the noise bar; they STACK to clear it.
  So mixup is the proven lever; VinDr-init is a marginal (within-noise) bonus on
  top — kept because it doesn't hurt and the 1024 backbone may exploit it more.
  ~~mixup adds nothing~~ — exp4's "mixup is a tie" was on COCO; on the VinDr
  backbone mixup beat mosaic at **all 5 freeze levels** (5/5 sweep), a real
  direction even if each single gap is small.
- **Freezing the VinDr backbone is dead.** Full fine-tune won both ladders; no
  freeze depth ever beat `none` (mixup especially: 0.762 vs next-best 0.724).
  Aug already cured overfit (exp3), so freezing just caps a small-data detector.
  Do NOT carry freeze to 1024.
- The mosaic-fz8 cell (0.701) was an artifact — 32 Active→Obsolete mislabels
  inflated its AP; its confusion matrix exposed it. The 0.745 champion's three
  seeds are all clean (A→A 107–111, ~25–31 missed).
- Reading note: the fixed-conf confusion matrix wobbles with each seed's
  confidence calibration (seed 1: low precision 0.49 / high recall 0.81 → fewer
  A→A at the 0.25 gate despite recovering more lesions at lower conf). Read
  mAP50 (conf-integrated), not fixed-threshold counts — same lesson as exp5.

## exp7 — resolution at 1024@16 (yolov8n, init × aug)

Full init×aug grid at 1024, 3 seeds each. Trained remote (COCO on Kaggle, VinDr
on Colab), **evaluated locally** on the sealed test — same `metrics.py` as
exp1-6, so directly comparable. Active mAP50:

| 1024@16 | mosaic        | mixup         |
|---------|---------------|---------------|
| COCO    | 0.721 ± 0.013 | 0.703 ± 0.030 |
| VinDr   | 0.748 ± 0.025 | 0.716 ± 0.017 |

- **1024 ≈ 512 at yolov8n — no resolution payoff.** Best 1024 cell (VinDr mosaic
  0.748) only ties the 512 champion (0.745, +0.003). Doubling the training cost
  buys nothing on Active mAP50. Confirms exp4's "1024@8 ≈ 512@16" at batch 16.
- **mixup reverses at 1024.** At 512 mixup was the lever; at 1024 mosaic wins on
  both inits (VinDr 0.748 > 0.716, COCO 0.721 > 0.703). ~~mixup is the real
  lever~~ — narrowed: it's the lever *at 512*; mixup is resolution-specific.
- **VinDr-init helps a bit more at 1024** than at 512: VinDr mosaic 0.748 vs COCO
  mosaic 0.721 = +0.027 (just clears the ±0.025 bar).
- **Curves show overfitting, not saturation** (val loss rises, val mAP peaks
  ~ep20–35 then drifts). The 799-image data ceiling — best.pt selection still
  grabs the early peak, so the final number holds. This motivates exp8.
- Confusion matrices clean (max Active→Obsolete = 11; no fz8-style artifact).

## exp8 — model capacity (yolov8s) + inference tricks

exp7 closed 1024 *at yolov8n*; this asks whether the wall is **capacity** (a
bigger model exploits resolution) or the **799-image data ceiling** (a bigger
model just overfits). Plus the free inference tricks (TTA, seed-ensemble).

- **yolov8s @ 512 mosaic_mixup** (COCO-init, 3 seeds): 0.691 / 0.691 / 0.704 →
  **0.695 ± 0.008**. *Below* COCO-n mixup@512 (0.726). Capacity hurts at 512.
- **yolov8s @ 1024 mosaic** (COCO-init, 3 seeds, Kaggle 2×T4): 0.714 / 0.739 /
  0.648 → **0.700 ± 0.047**. *Below* COCO-n mosaic@1024 (0.721) and far noisier.
  Bigger model + bigger images is no better — slightly worse, higher variance.
  (s@1024@16 OOMs a single T4; needs 2×T4 — even fitting it is a fight.)
- **TTA** on the champion (3 seeds, inference-only, no retrain): 0.733 / 0.724 /
  0.768 → **0.742 ± 0.023** vs no-TTA 0.745. Dead tie — TTA trades precision for
  recall, conf-integrated mAP50 nets flat.
- **Seed-ensemble: not run.** The 3 champion seeds share the frozen split, so
  their errors are correlated → WBF gains little (and TTA, the same idea, already
  netted zero). A *decorrelated* CV-fold ensemble has no clean test left — exp5
  trained every image in some fold. Not worth it.

## Verdict — YOLO detection baseline LOCKED

Four independent levers all closed within/under the ±0.025 bar: resolution
(exp7), capacity at 512 and 1024 (exp8), TTA. **The bottleneck is data (799
images), not the model, the resolution, or inference.** Box quality was never the
problem (loc IoU ~0.74 throughout) — recall is, and recall is data-limited.

**Final YOLO detector: VinDr-init + mosaic_mixup + full fine-tune @ 512 @ batch
16 = Active mAP50 0.745 ± 0.028** on the sealed test. This is the detection
baseline the rest of the project builds on.

## exp9 — cross-domain generalisation (Montgomery + Shenzhen)

First test on X-rays from OTHER hospitals. TBX11K bundles a train/val slice of
Montgomery + Shenzhen under `imgs/extra/mc+shenzhen/`, already 512² by the TBX11K
pipeline (so preprocessing matches training) and — verified — **none of these ids
are in our frozen split, so no training leakage.** 400 images: 198 TB-positive
(31 Montgomery + 167 Shenzhen) + 202 normal. Image-level labels only (no external
lesion boxes) → this is a **sensitivity** test (does it fire on a TB lung?) + a
box-quality **eyeball**, not a mAP. A model "fires" if it emits ≥1 box ≥ conf.
Four configs, 3 seeds each (`exp9_cross_domain.py`, inference-only, eval local).

**TB sensitivity (TB-only denominator), Combined, mean ± std:**

| config            | conf≥0.10   | conf≥0.25   | conf≥0.50   | normal FA@0.25 |
|-------------------|-------------|-------------|-------------|----------------|
| best_512          | 0.901±.015  | 0.793±.023  | 0.545±.025  | 0.031          |
| **best_512 +TTA** | **0.963**   | **0.894**   | 0.690       | 0.101          |
| best_1024         | 0.860±.028  | 0.719±.050  | 0.463±.153  | 0.046          |
| best_1024 +TTA    | 0.897       | 0.817±.017  | 0.613       | 0.069          |

- **The 512 detector generalises — ~79% TB sensitivity out-of-the-box, ~89% with
  TTA — on hospitals it never saw**, with single-digit-to-~10% false-alarm on
  normal films. For a positives-only sensitive detector that is a strong result.
- **Box quality holds cross-domain**, backed two ways without external boxes
  (`exp9_overlays.py`, best_512_tta): (a) **quadrant agreement** — the detector's
  box centre lands in the lung zone named by the clinical reading in **79%
  (Montgomery, n=19 localised) / 88% (Shenzhen, n=115)** of cases; (b) **in-lung
  fraction** — via Montgomery's manual lung masks, **81%** of each detector box's
  area sits inside the lung field (not spraying into mediastinum/borders). Boxes
  cluster in the upper zones = TB's apical predilection. Readings parsed to coarse
  quadrants with the patient→image laterality flip (patient-right = image-left).
- **512 > 1024 cross-domain**, at every conf, with and without TTA — the reverse
  of the "maybe 1024 wins on a new dataset" hypothesis. 1024 is also much noisier
  (conf≥0.50 std 0.15 vs 0.03). So 512 wasn't only the cheaper pick, it's the
  better one here. (Caveat: best_1024 also swaps mixup→mosaic, so this bundles
  resolution + aug; `1024_mosaic_mixup` weights exist on disk to isolate it later.)
- **TTA — a dead tie IN-domain (exp8) — is a real lever CROSS-domain** (+0.10
  sensitivity at conf≥0.25). Coherent: domain shift makes the model
  under-confident, so TTA's recall recovery (which netted flat vs precision
  in-domain on conf-integrated mAP50) now dominates at a fixed conf gate. Costs
  FA (3%→10% on normals) — the right trade for a sensitive screener. ~~TTA is a
  tie~~ — narrowed: a tie in-domain, a gain cross-domain.
- **Best cross-domain screener = best_512 + TTA.**

## exp10 — batch size at 512 (does a bigger batch help the champion?)

Champion recipe held fixed (VinDr-init + mosaic_mixup + full FT @ 512), only the
batch moves. `source_code/yolo/exp10_batch_512.py`, 3 seeds, sealed-test eval.

| batch          | Active mAP50  | Active recall | loc IoU |
|----------------|---------------|---------------|---------|
| 16 (champion)  | 0.745 ± 0.028 | 0.785         | 0.731   |
| 32             | 0.733 ± 0.011 | 0.712 ± 0.111 | 0.728   |

- **Batch 32 is a wash — −0.012, well inside the ±0.025 bar, if anything slightly
  worse** (lower mean, one seed's recall cratered → the ±0.111 band, localization a
  hair lower). **Batch lever closed.**
- Expected null: Ultralytics accumulates to `nbs=64`, so batch 16 and 32 apply the
  *same effective update* (accumulate 4 vs 2 over 64 images); only BatchNorm stats,
  shuffle trajectory and wall-clock differ.
- ~~512@16 > 1024@8, "batch is a lever" (exp1)~~ — narrowed: that compared
  resolutions at *different* accumulate; batch at a fixed effective update is not a
  lever here.

## cp_exp — synthetic lesion copy-paste (attacking the 799-image data ceiling)

A separate arm (`cp_exp/`, its own `results/`) on the SAME frozen split and
`metrics.py` sealed-test eval, so numbers stay comparable to 0.745. Cut real lesions
from the 559 train positives, paste into non-reserved healthy lungs (pretrained
lung-seg gate → residual/opacity blend), adding synthetic POSITIVES to training only
(val/test frozen; leakage-safe by construction).

- **Gates passed.** Lung-seg IoU 0.78 vs Montgomery GT (loose/over-symmetric → mask
  erosion + upper-/right-lung placement). Residual blend beat seam-cloning (no donor
  rib ghosting). Probe: the locked champion already fires on 4/12 pastes (correct
  localization, **0 false boxes on the 12 clean source canvases**) → the composites
  carry real TB signal, not paste artifacts.
- **Degree sweep — VinDr-init + geo @512** (geo, NOT mosaic, to isolate copy-paste
  from mosaic's own compositing). Single-seed found the direction; the degrees
  confirmed at 3 seeds. Active mAP50 on the sealed test:

| n_synth (× lesion bank)   | Active mAP50  | Active recall |
|---------------------------|---------------|---------------|
| 0 (VinDr+geo control, s0) | 0.685         | 0.717         |
| 425 (½×, s0)              | 0.691         | 0.696         |
| 851 (1×, 3 seeds)         | **0.714 ± 0.018** | 0.725 ± 0.039 |
| 1702 (2×, 3 seeds)        | 0.703 ± 0.022 | 0.761 ± 0.033 |

- **851 (every train lesion pasted once) is the degree; 1702 adds nothing** (0.703,
  within noise, lower mean). vs the geo control the 3-seed 851 mean is +0.029 — real
  but modest (seed-0 alone had read +0.041). Box quality holds (Active IoU/IoP/IoG
  all > 0.7); boxes drift slightly looser as synth rises (IoG↑, IoP↓).
- **Recall climbs with degree (0.717 → 0.725 → 0.761) but Active mAP50 does not** —
  copy-paste buys recall at the cost of precision. That's the SAME axis mosaic_mixup
  already pulls (the champion is recall-heavy, R≈0.79 > P≈0.59; geo→mosaic_mixup
  trades precision for recall on both inits). So copy-paste and the champion aug are
  two recall *mechanisms*, not a precision+recall complement — the open question is
  whether they STACK.
- **Under geo, VinDr-init < COCO-init** (control 0.685 vs COCO+geo 0.708): the VinDr
  edge is aug-specific (it appeared with mixup, exp6), not a universal init win.

### The stack test — champion aug + synth (the deployment question)

Same synth pool, but the champion's `mosaic_mixup` instead of `geo`, read against
**0.745** (the champion IS the k=0 mosaic_mixup control). 3 seeds each.

| mosaic_mixup @512  | Active mAP50      | per-seed              | Act P | Act R |
|--------------------|-------------------|-----------------------|-------|-------|
| 0 synth = champion | **0.745 ± 0.028** | 0.762 / 0.706 / 0.767 | 0.593 | 0.784 |
| + 851              | 0.691 ± 0.010     | 0.703 / 0.686 / 0.685 | 0.550 | 0.752 |
| + 1702             | 0.680 ± 0.013     | 0.669 / 0.694 / 0.676 | 0.496 | 0.762 |

- **Copy-paste does NOT stack on mosaic_mixup — it costs 0.054.** The seed bands do not
  overlap: the champion's *worst* seed (0.7061) beats the 851 arm's *best* (0.7031).
  Val agrees with test (peak val mAP50 0.47–0.51 vs the champion's 0.52–0.53), so this
  is not sealed-test noise. **This is the robust finding of the arm.**
- **Harness confirmed clean.** The k=0 mosaic_mixup control run inside `cp_exp/`
  (`exp3cp_mosaic_mixup_vindr_synth0_s0`) reproduces exp6 seed-0 **exactly** — Active
  mAP50 0.7625, P 0.645, R 0.755, loc IoU 0.734, identical to the digit on every
  metric. So `exp3_copypaste_train.py` and `exp6_init_freeze.py` are the same pipeline,
  the run is bit-deterministic given the seed, and the −0.054 is caused by the
  synthetic data, not by the harness.
- **Recall did not rise** (0.784 → 0.752 at 851, 0.762 at 1702) — we had predicted
  "recall up, precision down, mAP50 flat", and not even the recall half happened. Mean
  precision does decline with degree (0.593 → 0.550 → 0.496), but the seed bands
  overlap heavily at 851 (champion 0.491–0.645 vs 851 0.472–0.654); only at 1702 is the
  drop reasonably consistent. Read this as "no recall gain", not as a clean P/R trade.
- ~~The healthy-lung prior is the casualty, and it's structural~~ — **RETRACTED.**
  That read compared 3-seed *means* of healthy false-alarm at conf 0.25 (champion 0.047
  → synth 0.117). Per seed the metric swings wildly for an *identical* config: the
  champion is [0.117, 0.000, 0.025] and 851 is [0.025, 0.300, 0.025] — two of three
  synth seeds sit *below* the champion's seed 0, and the "jump" is one outlier seed.
  This is exactly the trap exp5/exp6 already documented (fixed-conf counts track a
  seed's confidence calibration; read conf-integrated mAP50 instead) — it caught us
  again. On the geo arm every synth seed does exceed the control's healthy FA
  (0.025 → [0.325, 0.092, 0.242] / [0.408, 0.142, 0.200]), which is suggestive, but
  that control is a single seed and so cannot anchor a metric this noisy.
  **Net: the arm's outcome is solid; its mechanism is unexplained.**
- **Degree closed on both arms** (1702 < 851 everywhere). Box quality untouched
  (Active IoU 0.73–0.75) — as since exp1, boxes were never the problem.
- **Verdict: copy-paste v1 does not beat 0.745 in any configuration.** The arm's best
  number anywhere is geo+851 at 0.714. **The champion stands.**

### Shortcut probe — the mechanism, found (`cp_exp/probe_shortcut.py`)

The audit of the design conversations found one piece of the original compositor spec
never built: a **tight lesion matte**. v1 ships a fixed ellipse at 0.9× the box, and
rib cancellation in the residual blend *depends* on the matte being tight. That made
"the composites are distinguishable from real lesions" a testable hypothesis.

The pool is nested, so `items[851:]` are composites the `synth851` runs never saw.
Score two existing checkpoints (seed 0) on real vs held-out synthetic, inference-only.
The synthetic set is intrinsically easier, so the champion — which never saw a
composite — is the control that absorbs that; only the **excess** gap counts.

| seed-0 checkpoint     | real (sealed) | held-out synthetic | gap    |
|-----------------------|---------------|--------------------|--------|
| champion, no synth    | 0.7625        | **0.1360**         | −0.627 |
| mm + 851              | 0.7031        | 0.7969             | +0.094 |

**Excess gap = +0.720** against a pre-registered 0.15 bar. Not close.

- **The champion's 0.136 is the finding.** A detector that reads real TB at 0.7625
  reads our composites at 0.136 — it essentially cannot see the pasted lesions. The
  composites are **out of distribution relative to real TB**, not merely imperfect.
- **The synth-trained model is better at the fake task than the real one** (0.797 on
  composites vs 0.703 on real images). It learned a second, separate skill; the −0.059
  it gives up on real images vs the same seed's champion (0.7625) is what that cost.
- ~~The probe gate was passed~~ — **the exp3 GREEN LIGHT was too weak.** It read
  "champion fires on 4/12 pastes @conf.25" as "the composites carry real TB signal".
  4/12 is a 33% hit rate; the mAP50 behind it is 0.136. The right gate was always
  "does a real-TB detector read composites *comparably to real lesions*" — it never
  did, and we shipped 851 of them into training anyway.
- **Consequence: the compositor must be far more precise to be worth anything.** Three
  measured candidate tells remain to fix — one-sided additivity (250/250 pastes add
  brightness), donor rib texture inside the loose ellipse, and resampling blur (39% of
  lesions downscaled). Whether fixing them closes a 0.63 realism deficit is unknown.
- **This gives the arm a free iteration metric:** the champion's mAP50 on a candidate
  pool is a training-free realism score. A compositor change can be judged in ~1 min
  instead of ~2 h of GPU. Necessary-not-sufficient — a pool the champion can't read is
  certainly unrealistic; one it can read may still carry artifacts — so use it as a
  floor to clear before spending GPU, not as an objective to maximise.

### Root cause — the blend erases the lesion (2026-07-24)

Prompted by "are the annotations actually right after copy-paste?". **The labels are
fine** — 150 sampled composites: 0 label/manifest mismatches, the changed pixels are
100% contained in the recorded box, centre offset ~1 px. But the same check showed
**only 19% of the label box contains any changed pixel at all**, which led to the
actual defect. Measurements (150 composites / 120 bank lesions, CPU only):

| quantity | value |
|---|---|
| donor lesion crop, mean inside matte | 113.94 |
| TELEA-inpainted "background" | **131.56** — *brighter than the lesion* |
| DC offset destroyed by `crop − bg` | **−17.62 grey** |
| delta surviving the additive-only clip | **+5.94 grey**, on 28.9% of matte pixels |
| real lesion local contrast (core vs its own immediate surround) | **20.0 grey magnitude** |
| real lesions **darker** than their surround | **80.8%** |
| image polarity (verified: lung 122.1 vs mediastinum 191.9) | standard, dense = bright |

Three compounding failures in `_residual_paste`:

1. **The background estimate is wrong.** TELEA inpainting across a 0.9× ellipse (~64%
   of the box, a ~100 px span) reconstructs nothing — it returns a smooth fill that is
   *brighter* than the lesion, because the ring it interpolates from sits on the bright
   anatomy lesion boxes tend to abut. So `crop − bg` is mostly **negative**.
2. **The additive-only clip then throws that away.** It was added to stop dark blotches
   on big lesions; what it actually does is delete the lesion.
3. **"A lesion is an added opacity" is false for this dataset.** 80.8% of real TB boxes
   are *darker* at the core than at their rim — consistent with cavitation, a hallmark
   of active TB. An additive-only blend is structurally incapable of reproducing a
   dark-cored, bright-rimmed lesion; it can only ever paste the rim.

Net: we transfer **+5.94 grey on 29% of pixels** where a real lesion carries **~20 grey
of structured, mostly-negative contrast**. The composites do not contain a faithful
lesion — they contain a faint bright smudge. This **explains the probe** rather than
competing with it: the champion's 0.136 is correct behaviour (there is little to see),
and the synth model's 0.797 is it learning the smudge, a cue with no real counterpart.

- ~~"the eyeball gate passed — composites look clean, 1/12 minor artifact"~~ —
  **the eyeball gate rewarded invisibility.** A paste that transfers almost nothing
  looks artifact-free. "Looks clean" and "contains a lesion" are different tests and we
  only ran the first.
- **Consequence for v2:** the *signed delta* is not an optional knob, it is essential,
  and it is insufficient alone because `bg` is also wrong. The **tight matte** is what
  makes the inpaint ring adjacent lung and therefore makes `bg` a real background
  estimate. Poisson (`MIXED_CLONE`) with a tight matte is now also back in contention —
  it solves DC from the target boundary and preserves the dark-core/bright-rim gradient
  structure, which is exactly what the residual path destroys.
- **New free gate, cheaper than the champion score:** *transfer fidelity* — does the
  composite reproduce the donor's local contrast (~20 grey magnitude, correct sign)?
  Pure numpy, instant, no GPU. v1 scores +5.94 bright-only against a −15 target.

### Compositor v2 — the fix + Gate 0 (`cp_exp/exp4_blend_v2.py`)

Built the three fixes behind flags in `source_code/common/copypaste.py` (defaults reproduce
v1): `lesion_matte()` (Otsu/DoG tight matte, holes filled so a dark core stays inside,
central-component only), a `additive_only=False` signed-delta path, and
`fit_placement(allow_downscale=False)`. NORMAL_CLONE/MIXED_CLONE are now usable because
the matte is tight. Gate 0 renders 6 recipes on identical placements and measures
transfer fidelity — CPU only, no model. (Also found + fixed a real bug:
`cv2.seamlessClone` **mutates its mask in place**, halving it — the first Poisson
numbers were measured against a corrupted matte. Hand it `matte.copy()`.)

| recipe (blend / matte / delta) | pasted contrast | donor | |Δ| | coverage | corr | struct |
|---|---|---|---|---|---|---|
| v1  residual / ellipse / add-only | −5.3 | −16 | 3.5 | 19% | 0.63 | 0.32 |
| v2b residual / otsu / **signed**  | −19  | −18 | 18  | 61% | **0.99** | 0.64 |
| v2d **poisson-normal** / otsu     | −15  | −18 | 15  | 68% | 0.59 | **0.87** |
| v2e poisson-mixed / otsu          | −15  | −18 | 12  | 65% | 0.67 | 0.73 |

- **All v2 recipes get the sign right** (−15 to −19 vs the +5.3 of v1) and lift box
  coverage from 19% → 60–68%. The lesion is actually *in* the composite now.
- **`corr` and `struct` disagree, and the eyeball breaks the tie for `struct`.** `corr`
  (vs the residual family's own `crop−inpaint` target) crowns v2b at 0.99; the
  blend-agnostic `struct` (high-pass correlation, fair across families) crowns v2d at
  0.87. The montage (`COMPARE_v1_v2b_v2d.png`) shows why: **v2b is a stark dark cutout
  with a hard step at the matte edge** — a seam a CNN can shortcut on — while **v2d
  dissolves into surrounding lung with no boundary**, because Poisson reconciles the
  edge. `corr` rewarded the faithful-copy artifact; the same shape of trap as the
  fixed-conf read and the eyeball gate. **Winner = v2d (poisson-normal / otsu /
  no-downscale)**, on `struct` + eyeball, not `corr`.
- **This is a training-free gate, not a result.** Gate 0 says v2d *contains* a
  faithful, seamless lesion; whether that closes the 0.63 realism deficit is Gate 1
  (champion score, ~1 min GPU) and only then the 3-seed run. Guarding against
  Goodhart: `struct` is a floor to clear, the champion score is the arbiter, and the
  arm's appearance-novelty ceiling (Backlog D — v1/v2 only relocate the same 851
  crops) is untouched regardless.

### Gate 1 — champion realism, PASSED (2026-07-24)

Generated 200 v2 composites (poisson-normal / otsu / no-downscale, real segmenter) and
scored the champion (which never saw a composite) on them:

| pool | champion Active mAP50 |
|---|---|
| v1 (ellipse / add-only) | 0.136 |
| **v2d (poisson-normal / otsu / no-downscale)** | **0.579** |
| real-image ceiling (champion on the sealed test) | 0.7625 |

- **The blend fix moved realism +0.443** — from "the lesion is erased" (0.136) to a
  real-TB detector reading the pastes at 0.579, i.e. ~76% of the way to the real-image
  ceiling. The composites now contain a lesion a TB detector recognises. Gate 1 clears
  its 0.40 floor decisively → the 3-seed run vs 0.745 is justified.
- **What Gate 1 does NOT settle.** It confirms the composites are *readable*; it does
  not predict that *training* on them beats 0.745. The arm's original failure had two
  candidate causes — (a) the erased-lesion artifact (now fixed) and (b) copy-paste
  being redundant with mosaic_mixup on the recall axis (unresolved, and independent of
  blend quality). Under geo, even the broken v1 composites lifted 0.685→0.714, so the
  *diversity* signal was always present; the champion's strong aug may already own it.
  Gate 2 (mosaic_mixup + v2-synth × 851 × 3 seeds) tests (a)-fixed against (b) directly.

### Gate 2 — v2 trained, ARM CLOSED (2026-07-24)

mosaic_mixup + v2-synth (poisson-normal / otsu / no-downscale), read vs the 0.745
champion. 2 seeds run — s0 0.698, s1 0.709 — enough to conclude; s2 not run.

| mosaic_mixup @512 | Active mAP50 | vs champion |
|---|---|---|
| champion (no synth) | 0.745 ± 0.028 | — |
| **v2-synth 851** (s0,s1) | **0.704 ± 0.008** | **−0.041** |
| v1-synth 851 (3 seeds) | 0.691 ± 0.010 | −0.054 |

**The v2 result decomposes the original −0.054 into its two causes, and settles the
arm:**

- **+0.013 recovered** (v1 0.691 → v2 0.704) = fixing the erased-lesion artifact
  (cause a). Real, and it matches the realism jump (0.136 → 0.579) — but small.
- **−0.041 still below the champion** = copy-paste being **redundant with mosaic_mixup
  on the recall axis** (cause b). Outside the ±0.025 bar, unfixed by realism, and it is
  the **dominant** term. mosaic_mixup already owns the recall axis, so relocating
  lesions — however faithfully — adds nothing it doesn't already have. The geo arm said
  the same from the other side: weak aug benefits (0.685 → 0.714), the champion does not.
- **1702 not run** — predicted ≤0.704 and it can't change the call: v1 already showed
  1702 < 851 (more reuse of the same crops *hurt*), cause (b) is degree-independent, and
  one seed can't clear the noise bar anyway.
- **VERDICT: copy-paste is CLOSED.** It failed the champion twice (v1 −0.054, v2 −0.041)
  and we understand why — **relocation is redundant with mosaic_mixup.** The one
  copy-paste lever left that is *not* redundant is new lesion **appearance** (Backlog D:
  geometric/photometric/elastic on the crops), because relocation only moves the same
  799 lesions around. That is the only version worth reopening, and only if the
  strategic call below lands there.

### Backlog D — lesion appearance aug, tried, WORSE (2026-07-25) — copy-paste FULLY closed

Reopened the last lever as a single-seed "no-harm" probe: perturb each crop's *appearance*
(flip / rotate / rescale / contrast / gamma) on the v2 blend, mosaic_mixup + D-synth 851, vs 0.745.

| mosaic_mixup @512 + synth 851 | pool realism (champion) | Active mAP50 | Act P | Act R |
|---|---|---|---|---|
| champion (no synth) | ceiling 0.7625 | 0.745 | 0.593 | 0.784 |
| v1 (broken blend)   | 0.136 | 0.691 | 0.550 | 0.752 |
| v2 (fixed blend)    | 0.579 | 0.704 | — | — |
| **D (appearance aug)** | **0.455** | **0.643 (s0)** | **0.671** | **0.606** |

- **D is the WORST copy-paste-on-champion result: −0.102** (>4× the ±0.025 bar → single-seed
  conclusive). Fixing the blend helped (v1→v2 +0.013); adding appearance variety hurt *more
  than the broken blend did* (v2→D −0.061).
- **The precision/recall direction FLIPPED.** v1/v2 traded precision down for recall; D did
  the opposite — precision UP (0.671, the highest of any run) and recall CRATERED (0.784 →
  0.606; medium-lesion recall 0.467 → 0.417). Appearance-perturbed positives made the detector
  *conservative* — a tighter boundary that misses more real lesions.
- **The realism gate explains it.** Appearance aug DROPPED realism 0.579 → 0.455 and training
  dropped in step, 0.704 → 0.643. Inside the readable regime realism tracks the trained number
  (v2 0.579→0.704, D 0.455→0.643): less-real positives ⇒ worse detector.
- **The two failure modes now BRACKET copy-paste.** A faithful paste (v2) is *redundant* with
  mosaic_mixup (−0.041); a novel-appearance paste (D) is *unrealistic* and corrupts the lesion
  representation (−0.102). To help, a synthetic lesion must be BOTH realistic AND non-redundant
  — and copy-paste can't be both at once (faithful ⇒ redundant, novel ⇒ unrealistic). **This
  closes the arm for good.**
- ~~the 0.40 realism floor is a sufficient gate~~ — **too permissive.** D cleared it (0.455) and
  still trained to 0.643; even v2's 0.579 only reached 0.704. Realism is
  necessary-not-sufficient (as always warned) — the floor belongs near the 0.7625 ceiling, not
  0.40. The gate's "worth a 3-seed run" was a false green light (same shape as the exp3 4/12 one).
- Confound (owned): `--no-downscale` skips any lesion the rescale rung jittered *up* past the fit
  region → the D pool skews small. Sharpens the recall drop; does not rescue a −0.102.

**VERDICT: copy-paste is FULLY CLOSED — all three axes tried.** Blend quality (v2 fixed it, still
lost), relocation/diversity (redundant with mosaic_mixup), appearance novelty (actively hurt). No
copy-paste configuration beats 0.745. The successor for *genuinely new* lesion appearance is the
GAN/diffusion line (`ideas.md`) — and D is the datum that says it must clear a near-ceiling realism
bar, because unrealistic synthetic lesions cost recall.

---

## Next — a strategy discussion, not a build (HANDOFF 2026-07-25)

**State:** YOLO detector LOCKED at **0.745** and it has survived every lever — resolution
(exp7), capacity (exp8), TTA (exp8), batch (exp10), and all three axes of synthetic copy-paste
(cp_exp: v1 blend −0.054, v2 blend −0.041, Backlog-D appearance −0.102). The wall is **799
positives → RECALL**: the detector misses ~22% of real lesions, and `mosaic_mixup` already
saturates the recall axis, so any lever that also targets recall is redundant. Box quality was
never the issue (loc IoU ~0.74 throughout).

**Framing correction (2026-07-25) — read this before the options; it reshapes them.** Active
mAP50 is scored on the **120 TB positives ONLY** (`metrics.detection_ap` builds the eval
val-tree from `test_positive_ids`); the detector's false alarms on the 240 healthy/sick
negatives never enter it — they are the *separate* FP-rate guardrail. Consequences that were
mis-stated in the earlier "the classifier attacks the data ceiling" framing:
- **A classifier→detector image-gate CANNOT raise Active mAP50.** It filters negatives, which
  aren't scored, so it does nothing to the number — and it can only COST recall (a wrongly
  rejected TB image removes its lesions from the denominator). Its prize is **system
  specificity**, a *different scoreboard*.
- **A detector→classifier crop-rescorer CAN raise Active mAP50**, via precision — mAP50 is a
  P–R AUC, and removing false-positive boxes on the positive images (Active precision is only
  ~0.59) lifts the curve. Real but bounded by the crop classifier, and precision is not the
  bottleneck.
- **Neither adds recall.** A classifier can only reject/re-rank what the detector already
  produced; it can never make the detector FIND a missed lesion. The classifier's ~7,900
  training images buy image-level discrimination (specificity), NOT lesion recall — the data
  advantage does not touch the bottleneck.
- ~~the two-stage classifier is the one lever aimed straight at the data ceiling~~ —
  **retracted.** It is orthogonal to the recall ceiling *because it doesn't touch it*.

**So the real decision is which SCOREBOARD we play — this is the discussion to have:**

1. **Keep chasing 0.745 Active mAP50** — a *recall/data* problem. The only untried levers are
   detector-side lesion DATA: **GAN/diffusion** for genuinely new lesion appearance (the
   committed successor to copy-paste — must clear a near-ceiling realism bar; the Backlog-D
   datum shows unrealistic synthetics cost recall), **pseudo-labeling** the 3,302 unlabeled TBX
   `imgs/test/`, or **external lesion boxes** (Shenzhen/NIAID segmentation masks). Here the
   classifier is a sideshow.
2. **Build a deployable screener** — the clinical north star (WHO TPP = sensitivity AND
   specificity). A positives-only detector has terrible specificity by construction (fires on
   ~43/120 sick lungs at conf 0.25); the **two-stage classifier→detector** system is exactly
   how you buy it back. But this optimizes a SYSTEM sensitivity/specificity metric, not Active
   mAP50 — a deliberate change of objective, not a way to beat 0.745. The classifier's ~7,900
   images and its 10× data advantage live here.

**Middle case worth noting:** the **detector→classifier crop-rescorer** is the one two-stage
variant that nudges Active mAP50 (via precision) *without* changing the scoreboard.

**No recommendation is pre-committed** — the scoreboard choice is the user's. Measurement is
ready either way: `metrics.evaluate` already reports both Active mAP50 on the sealed 120
positives (scoreboard 1) and image-level sensitivity + FP-rate on the sealed 360 (scoreboard
2). **The next session opens by reviewing the user's notes in `docs/`.** Parked: ResNet-FPN
shared spine (one CXR-pretrained backbone for both stages; deferred, pretrained > custom at
799 imgs); lung-seg masking as preprocessing (segmenter exists, but exp9 caps upside — ~81% of
box area already in-lung).

---

## CodaLab benchmark — CHANNEL DEAD (blocker recorded 2026-07-26)

The plan was to submit the champion to the official TBX11K challenge (**CodaLab #7916**) for the
first literature-comparable AP50/AP on the withheld 3,302-image test set. **That channel is
closed and has NOT migrated to CodaBench** — the goal is currently unreachable:

- **Global phase-out:** CodaLab retired both servers at end of 2025; new submissions disabled
  **Dec 31, 2025** (torch passed to CodaBench). Chain `competitions.codalab.org #25848` →
  `codalab.lisn.upsaclay.fr #7916` → both now dead.
- **Confirmed for THIS challenge:** the official project page ([mmcheng.net/tb](https://mmcheng.net/tb/))
  carries a **July 2026 note "Submissions have been disabled by admins."** The #7916 page shows
  no submit mechanism; it only links #25848 to *view past results*. No CodaBench mirror exists
  (checked CodaBench + the authors' [GitHub](https://github.com/yun-liu/Tuberculosis)).
- **Consequence:** the withheld GT (`all_test.json` = 0 annotations) can't be scored locally, so
  there is **no path to a real test-set number right now.** Our 0.745 stays non-comparable.

Tooling is ready if a channel reopens (email to authors, or a CodaBench re-host): the champion
weights, all 3,302 test images, and [codalab_submit.py](../source_code/yolo/codalab_submit.py) are
in place. The filename mismatch flagged here is **fixed (2026-07-28)**: the zip entries are now
the `bbox_result.json` + `cls_result.txt` the authors' README expects, while the files on disk
keep the `--out-prefix` so candidate submissions can coexist.

**Honest standing vs the leaderboard (with the mismatch stated, since the submission that would
remove it is blocked):** ours = Active-**only** mAP50 **0.745** (best seed 0.767) on **our own**
split; SymFormer = category-agnostic **AP50 70.4 / AP 30.0** and CXTDNet **AP50 74.2 / AP 45.35**
on the **withheld** test. Not comparable — different data, Active-only vs all-class scope, and
our positives-only detector has no specificity gate (its non-TB false positives don't enter our
score but would enter the category-agnostic test AP). **We cannot claim to beat SymFormer.**
Active track continues on the **SSL arm** (BYOL→VinDr→TBX) — see the SSL-arm memory.

---

## SSL / BYOL arm — the yolov8n attempt (2026-07-27) — ⛔ SUPERSEDED, read as history

⛔ **This whole section is the yolov8n arm.** It was abandoned on 2026-07-28 for
ResNet-50 — see "The ResNet-50 pivot + the 112k BYOL run" below. The post-mortem here is
still the reason that pivot happened, so it is kept in full; the commands are not current.


**BYOL encoder-frozen bug — FOUND + FIXED (a real bug, invalidates prior BYOL numbers).**
`kaggle/byol_pretrain.py` trained the BYOL heads but **never the encoder**: `YOLO("yolov8n.pt")`
returns every param with `requires_grad=False` (Ultralytics inference default), and `BYOLNet`
never re-enabled it, so the optimizer (`[p for p in net.parameters() if p.requires_grad]`) captured
only the fresh proj/pred MLPs. The saved backbone stayed **byte-identical to COCO** (backbone-learnable
L2 vs COCO = 0.0000 for ep15 AND ep30; ep30-vs-ep15 = 0.0000). The loss curve (heads fitting fixed COCO
features) and BN running-stats moving on forward masked it. **Consequence: exp11's earlier 0.724 ≈ COCO
was COCO, not BYOL** — that "BYOL≈COCO" reading is retracted. Fix: `requires_grad_(True)` on the online
encoder before the EMA-target copy, plus a HALT guard (`online-encoder trainable tensors==0 → stop`).
Smoke-verified (backbone L2 vs COCO 9.05; guard prints 81 trainable tensors). The clean 112k run is
**re-running on Kaggle** (fix confirmed live). All results downstream wait for that real init.

**Run 2 (the fixed re-run) — FAILED by representation COLLAPSE → NaN.** The 30-epoch / ~8.8 h
112k run finished and produced a **100%-NaN backbone** (all 1,277,680 floats;
`latest.pt`, `state.pt` and `target_enc` NaN too — nothing recoverable). Weights quarantined at
`weights/BROKEN_byol_2026-07-27_collapsed_NaN/`. What the log says:

| ep | loss | emb_std | reading |
|----|------|---------|---------|
| 1–2 | 0.70 → 0.18 | 0.034, 0.039 | already ~half healthy |
| 3–5 | 0.089 → 0.019 | 0.0045 → 0.0012 | **collapsed**, during LR warmup |
| 6–9 | 0.11 → 0.53 | ~0.003 | thrashing on degenerate embeddings |
| 10–30 | nan | nan | 20 epochs / ~5.3 h wasted |

Healthy per-dim std for L2-normalised 256-d embeddings ≈ 1/√256 = 0.0625, and a locally measured
untrained-encoder reference gives **0.051**. So it was **never healthy** — a slow collapse from
epoch 1, *not* a gradient explosion. NaN is a downstream symptom ~7 epochs later:
`state.pt` shows GradScaler `scale == 0.0`, i.e. it backed off on inf/NaN grads every step until
the scale underflowed, which makes every weight NaN permanently. **Guards would not have prevented
this** — only shortened it from 8.8 h to ~3 min.

**The recipe is off-spec, measured:** yolov8n backbone = **1,272,656 params / 256-d**, BYOL
projector+predictor = **2,105,856 params** — the heads are **1.66× larger than the encoder** — vs
reference BYOL on ResNet-50 (**25.6M / 2048-d**). Every hyperparameter (LR 1e-3, τ 0.996,
2048-hidden proj, 5-ep warmup) was inherited from the ResNet-50 recipe and none of it has ever
been validated on a trainable nano encoder (run 1's encoder was frozen, so it *could not* collapse).

**Literature check.** SSL on YOLO backbones is established and works — *Self-Supervised YOLO*
(arXiv 2508.01966) pretrains YOLOv5/**YOLOv8** backbones with GAP + projection MLP on the deepest
feature map (structurally identical to ours) and beats the supervised counterpart. **But it uses
SimCLR, and no source uses BYOL on a YOLO backbone.** So the backbone is not disqualified — the
*non-contrastive objective at this scale* is the suspect.

**SimCLR is nevertheless OUT for this data (decided 2026-07-27).** Two reasons: (1) contrastive
"negatives" are other images in the batch, not disease-negative patients — and NIH ChestX-ray14 is
**60,361 "No Finding" vs 51,759 with ≥1 finding** (~54% normal), so a batch of 64 holds ~34
anatomically near-identical normal CXRs that SimCLR's loss explicitly pushes apart (the
**false-negative problem**); (2) SimCLR's load-bearing augmentation is colour jitter, meaningless
on grayscale CXR (the MoCo-CXR lesson). That literature is COCO/natural images where both
properties hold; neither transfers.

**Diagnostic built, not yet run:** [byol_probe.py](../source_code/torchvision/byol_probe.py) — 4 arms
(as-shipped / target-BN in train mode / lower LR + grad clip / **VICReg**) against three
hypotheses, with the decision rule fixed in the docstring before the numbers. New instrumentation
in `byol_pretrain.py` logs **`z_enc_std`** (raw encoder output, pre-projector — the old `emb_std`
only saw the end of the tower and could not tell "encoder went constant" from "heads degenerated")
and **`bn_var_min`**, which tests the proposed NaN mechanism directly (encoder variance → 0 ⇒
projector BatchNorm divides by ~0 ⇒ fp16 overflow ⇒ scaler underflow ⇒ NaN). All knobs default to
the shipped behaviour, verified bit-identical.

**PROBE RUN 2026-07-27 — CAUSE FOUND: H2, the target-BN deviation. It was a ~4-line bug.**
4 arms × 2975 steps on `imgs/test`, batch 64 @256, ~10 min each. Judged on `p_std` (the
L2-normalised embedding spread — the same quantity whose collapse killed the 112k run),
relative to the untrained-encoder reference 0.0508:

| arm | config | p_std @2975 | vs ref | z_enc | bn_var_min | loss | verdict |
|-----|--------|------------|--------|-------|-----------|------|---------|
| A0 | as-shipped | 0.00026 | **1%** | 0.804 | 1.6e-04 | 0.0002 | **COLLAPSED** |
| A1 | `TARGET_BN_MODE=train` | 0.05756 | **113%** | 0.137 | 2.9e-03 | 0.0840 | **HELD** |
| A2 | `LR=3e-4 GRAD_CLIP=1.0` | 0.00663 | 13% | 0.018 | 3.2e-06 | 0.4092 | COLLAPSED |
| A3 | `OBJECTIVE=vicreg` | 0.06222 | **122%** | 0.239 | 9.1e-03 | 10.74 | **HELD** |

- **A0 reproduced the failure** (p_std 100%→74%→38%→21%→…→1%, loss →0.0002) — the probe is valid.
- **A1 fixes it.** p_std dips to 44% by step 50, then *recovers* and locks at 113% from step 500
  through 2975; loss settles at a sane 0.08–0.12 instead of being driven to zero. Reference BYOL
  keeps the target in TRAIN mode so its BN uses BATCH statistics; we shipped `.eval()` plus
  online running-stats copied in every step, which removed the implicit contrastive pressure
  batch statistics provide. **That deviation was the whole collapse.**
- **A2 rejects H3.** Lowering LR 1e-3→3e-4 and adding grad clipping did *not* save it (13%) — the
  hyperparameters were an aggravator at most, not the cause.
- **A3 also holds**, and is the smoothest curve of the four: p_std rises monotonically 100%→122%
  with no early dip, loss still descending at 2975. VICReg is a live fallback, not needed.

**Two findings worth keeping.** (1) **The collapse is DIRECTIONAL, not a shrink.** The encoder
learns c(x)·v — a fixed direction with per-image magnitude — so the *raw* encoder spread
`z_enc_std` EXPLODES (A0: 0.069 → 1.98, 1174% of reference) while every L2-normalised embedding
converges to one point. Judging on the raw encoder output reports a collapsing run as "HELD"; we
made exactly that mistake on the first read. `p_std` is the metric. (2) **The NaN mechanism is
only partly confirmed** — A2 drove `bn_var_min` to **9.6e-08** (BatchNorm dividing by ~0, as
hypothesised), but A0 collapsed directionally *without* `bn_var_min`→0 inside 2975 steps. The real
run NaN'd at ~5250 steps, so the probe reproduced the collapse but not the NaN cascade itself.

**Guards added (they triage, they do not fix):** halt on non-finite loss, on sustained collapse
below a step-0-relative floor, and on GradScaler underflow; checkpoints are **finite-checked before
writing** and **epoch-tagged** — run 2 overwrote one rolling `latest.pt` every 5 epochs, so its NaN
saves destroyed the last good (ep5) state. Also fixed a **false green light**: `_verify_init()` only
checked "differs from COCO", and NaN differs from COCO, so it would have printed
`DIFFERENT ✓ custom init is loaded` and green-lit the full BYOL→VinDr job on unusable weights.
Both it and `exp11_byol_init.py` now check finiteness (and COCO-identity) and halt.

**The fix is now the DEFAULT (2026-07-28).** `TARGET_BN_MODE` shipped as `eval` — the exact
setting the probe convicted — right up until this point, so the one-line difference between a
9-hour result and a 9-hour NaN was an env var you had to remember. It now defaults to `train`.
The knobs added for the probe were deliberately default-inert *while the probe was pending*;
that discipline expires once the probe answers, and leaving the convicted value as the default
is not caution, it is a loaded gun. `byol_probe.py` now pins `TARGET_BN_MODE` on **every** arm
rather than letting any of them inherit: A0 must keep reproducing the collapse (inheriting would
have made it a duplicate of A1), and A2/A3 must stay *single-deviation* arms — inheriting would
have quietly turned A2 into "target-BN fix + lower LR", which is not a test of H3 at all and
would have made the recorded "H3 rejected" look wrong on a re-run.

**Other-architecture detectors (RetinaNet, Faster R-CNN) — BUILT, running.** New torchvision harness:
[tv_detect.py](../source_code/torchvision/tv_detect.py) (shared) + thin [retinanet.py](../source_code/torchvision/retinanet.py)
and [faster_rcnn.py](../source_code/torchvision/faster_rcnn.py) (separate files by request). COCO-pretrained
ResNet50-FPN v2, heads rebuilt for our 2 classes, scored on the SAME sealed 360 via `metrics.py` (AP is
a self-contained COCO-style AP@0.5; `rescore_yolo()` re-scores the champion with identical AP code).
Default aug `geo` is **box-aware and matches YOLO's `_GEO`** (RandomAffine degrees=10 / translate=0.1 /
scale=[0.5,1.5] + hflip 0.5) → the fair anchor is **YOLO geo ≈ 0.685**, not the mosaic_mixup champion
0.745 (torchvision has no mosaic/mixup — a separate future arm). Recipe: 120-epoch cap + patience-30
early-stop, best-by-val, effective batch 16 (batch 2 × accum 8; batch 2 is fine — FrozenBN backbone +
GroupNorm/linear heads). **Status: DONE — sealed numbers below.**

---

## Other detectors + the equal-footing rescore (2026-07-27)

Both torchvision runs finished, and reading them against the YOLO numbers exposed a
scoring problem that turned out to matter more than the result itself.

### The runs, as reported by each harness

| run | val best | sealed Active mAP50 | 50-95 | Act P | Act R | epochs |
|-----|----------|---------------------|-------|-------|-------|--------|
| retinanet_s0  | 0.7827 @ ep82 | 0.739 | 0.321 | 0.748 | 0.690 | 112/120 (patience) |
| fasterrcnn_s0 | 0.7352 @ ep52 | 0.726 | 0.310 | 0.722 | 0.676 | 82/120 (patience) |

Faster R-CNN's loss kept falling (0.142 → 0.108) while val decayed after ep52 — 43M params
overfitting 559 images. RetinaNet's val bounced ±0.02 in a 0.74–0.78 band, so its
best-by-val epoch is partly luck; the sealed number is unaffected but carries that variance.

### Those numbers were NOT comparable to ours — two confounds

**(a) Different AP code.** YOLO numbers came from Ultralytics `model.val()`; torchvision from
`tv_detect.ap_from_per_image`. Three differences, all measured:

- **Integrator, and it is BIASED not constant.** Ultralytics builds the precision envelope then
  `np.trapz` over a 101-point *linear interpolation*, with sentinels extending the curve to
  recall 1.0. COCO/pycocotools takes the mean of max-precision-at-recall>=t and scores **zero**
  past the achieved recall. So Ultralytics pays a triangle of ~0.5*p_last*(1-r_max) that COCO
  does not: geo_coco (r_max 0.810, p 0.238) gets **+0.023**, RetinaNet (r_max 0.972, p 0.024)
  gets **+0.0003**. It systematically flattered low-recall models — i.e. the YOLO cells — and
  gave RetinaNet nothing.
- **`val()` runs NMS with `multi_label=True`, `predict()` with `False`** (source-confirmed, then
  toggled on CPU): champion 0.7625 → 0.7559, geo_coco 0.7082 → 0.6929. At conf 0.001 one box can
  enter both class lists, extending the Active PR tail.
- **A val-vs-predict residual of ~±0.016 that flips sign by model** (champion +0.016, geo_coco
  −0.015), not isolated further.
- ~~"the torchvision numbers are inflated"~~ — **backwards. OURS were.** Champion s0 is **0.734**
  under the leaderboard's own convention, not 0.7625.
- Tested and rejected: Ultralytics does *not* gain from IoU-first matching — reimplementing that
  moved every model DOWN 0.10–0.21, so it is not the mechanism.

**(b) Prediction budget — hypothesised, tested, DEAD.** At the 0.001 floor RetinaNet emits
**100 boxes/img** (its `detections_per_img` cap, hit on every image) vs YOLO's 7.7–21.5. Since
101-point AP takes max-precision-to-the-right, extra low-conf TPs can only raise AP50. Capping
every model to the same per-image top-k (by the model's OWN confidence, no GT involved) costs
RetinaNet almost nothing: **0.739 → 0.737 (top-20) → 0.732 (top-10)**. The 80 extra boxes/img
were worth **~0.002**. Spam was not the explanation. At top-5 everything falls (RetinaNet 0.705)
but that is the cap destroying real detections — RetinaNet loses coverage of 15 of 142 Active GT
— not junk being removed; labels run 1–3 boxes/img (mean 1.48), so top-5 pooled over 2 classes
is already a handicap.

### Equal footing — one AP code, matched budget

| model | params | recipe | mAP50 | @top-20 | @top-5 | 50-95 | recall ceiling |
|-------|--------|--------|-------|---------|--------|-------|----------------|
| retinanet      | 36.4M | geo, COCO   | **0.739** | **0.737** | 0.705 | 0.321 | **0.972** |
| yolo_champion  | 3.2M  | mosaic_mixup, VinDr | 0.734 | 0.734 | **0.727** | **0.355** | 0.937 |
| fasterrcnn     | 43.3M | geo, COCO   | 0.726 | 0.726 | 0.705 | 0.310 | 0.915 |
| yolo_geo_coco  | 3.2M  | geo, COCO   | 0.682 | 0.682 | 0.679 | 0.319 | 0.810 |
| yolo_geo_vindr | 3.2M  | geo, VinDr  | 0.620 | 0.618 | 0.599 | 0.313 | 0.873 |

- **RetinaNet ties the champion** (+0.005, noise) while using the weaker geo recipe, no VinDr
  init and no mosaic/mixup. Against its matched cell (geo, COCO-init 0.682) it is **+0.057**,
  >2x the ±0.025 bar. Single seed — significance still needs SEED=1/2.
- The champion keeps mAP50-95 (+0.034) and wins outright under a tight box budget (top-5).

### Localisation — loose boxes are a shared ceiling, not a differentiator

Matched pairs at conf 0.25: IoG 0.87–0.91 but IoP 0.81–0.87 — every model covers ~90% of the
lesion while 15–19% of its box is not lesion. Boxes run 4–7% oversized linearly (geo_vindr is
the exception at +0.5%, and it covers least). AP by IoU strictness:

| model | @0.5 | @0.6 | @0.7 | @0.75 | @0.8 | @0.9 |
|-------|------|------|------|-------|------|------|
| yolo_champion | 0.734 | 0.638 | **0.451** | **0.328** | 0.095 | 0.002 |
| retinanet     | 0.739 | 0.610 | 0.348 | 0.235 | 0.056 | 0.003 |
| fasterrcnn    | 0.726 | 0.580 | 0.355 | 0.184 | 0.074 | 0.006 |
| yolo_geo_coco | 0.682 | 0.597 | 0.380 | 0.227 | 0.088 | 0.011 |

Tied at 0.5, champion +0.10 by 0.7, everything dead by 0.8. Not from better *best* boxes
(matched IoU 0.736 vs 0.721) but from fewer marginal matches sitting just above 0.5. **If
mAP50-95 ever becomes the objective, box refinement is the lever, not more detections.**

### Screening — matched sensitivity (new metric, `metrics.matched_sensitivity`)

Fixed conf thresholds cannot compare architectures: to flag the same 109/121 TB images,
fasterrcnn needs conf **0.7355** where geo_vindr needs **0.2385**. So fix the OUTPUT
(sensitivity), read specificity. WHO TPP triage bar = >=0.90 sens AND >=0.70 spec.

| model | spec @0.80 | spec @0.90 | spec @0.95 | negatives flagged @0.90 | AUROC vs sick |
|-------|-----------|------------|------------|--------------------------|---------------|
| yolo_geo_vindr | **0.958** | **0.892** | 0.817 | 26/240 | **0.9408** |
| yolo_geo_coco  | 0.938 | 0.883 | 0.762 | 28/240 | 0.9236 |
| yolo_champion  | 0.938 | 0.875 | **0.871** | 30/240 | 0.9338 |
| retinanet      | 0.917 | 0.867 | 0.800 | 32/240 | 0.9029 |
| fasterrcnn     | 0.896 | 0.800 | 0.758 | 48/240 | 0.8959 |

⚠ **Corrected 2026-07-28:** `yolo_geo_vindr`'s AUROC-vs-sick was transcribed as **0.9642**,
which is its `vs_all_negatives` value — the wrong column of
`ap_compare_screen/metrics.json`. The true vs-sick figure is **0.9408**. Every other row was
right. This matters: it shrinks geo_vindr's lead over the mosaic_mixup champion on this metric
from an apparent 0.030 to **0.007**, which is nothing at one seed (see the aug-vs-init
decomposition below).

- **All five clear the WHO bar at 0.90** — but the ordering is nearly the INVERSE of Active
  mAP50. `geo_vindr` is the worst detector (0.620) and the best screener (0.892). Expected, and
  it confirms the 2026-07-25 framing correction: mAP50 is scored on the TB positives only, so
  false alarms on the 240 negatives are invisible to it. A conservative model trades recall for
  specificity and mAP charges it for only half of that.
- **The champion is the only model that holds specificity as sensitivity rises** (0.875 → 0.871
  from 0.90 to 0.95, while geo_vindr 0.892 → 0.817, retinanet 0.867 → 0.800, geo_coco 0.883 →
  0.762). At 0.95 it wins by +0.054. Triage errs toward catching cases, so this is the column
  that matters, and it is the champion's strongest result anywhere.
- **RetinaNet is best vs healthy (AUROC 0.9912, top of board) and second-worst vs sick non-TB
  (0.9029)** — 29 of its 32 false alarms at 0.90 sens are sick lungs. Its detection edge does
  not survive hard negatives.
- **Aug vs init on the vs-sick axis — the init dominates, and it is NOT about mixup.** Three
  cells are available: COCO+geo 0.9236, VinDr+geo 0.9408, VinDr+mosaic_mixup 0.9338. Holding
  the init, geo→mosaic_mixup costs **0.007**; holding the aug, COCO→VinDr buys **0.017**. So
  the domain-matched init is worth ~2.4x the augmentation choice here, and the aug effect is
  inside single-seed noise. **Mixup cannot explain RetinaNet's 0.9029 in any case: RetinaNet
  was trained with `geo` and has never seen mosaic or mixup** (torchvision has neither — that
  is the open arm (d)). Both YOLO-geo cells beat it on the same augmentation, so what separates
  RetinaNet here is architecture / capacity / COCO-detection init, not augmentation.
- **Read the spread honestly:** the top four are separated by 2–6 negative images out of 240 at
  the 0.90 row (26/28/30/32) = inside plausible seed noise, all single-seed. Only fasterrcnn's
  48 is clearly outside. The 0.95 column (31 vs 44–58) is the trustworthy signal. All five are
  positives-only detectors that never saw a negative, so every specificity here is a FLOOR.

### ⚠ BatchNorm at batch 2 — a defect in these two runs (found 2026-07-28)

`tv_detect.train`'s docstring justified `--batch 2` with "the pretrained backbone uses
FrozenBatchNorm ... so nothing here depends on batch statistics." **That is true of
`retinanet_resnet50_fpn` (v1: 53 FrozenBatchNorm2d) and FALSE of the v2 models this harness
actually builds — `retinanet_resnet50_fpn_v2` has 53 REAL `BatchNorm2d`** (measured; v1/v2
compared side by side). So `retinanet_s0` and `fasterrcnn_s0` normalised every forward pass on
**2-sample batch statistics** and wrote those into the running estimates. `accum=8` does not
help: accumulation fixes the *gradient* batch, but BN is computed per forward.

- It is a plausible contributor to RetinaNet's val bouncing ±0.02 in a 0.74–0.78 band, already
  flagged above as "its best-by-val epoch is partly luck".
- **It would wreck the BYOL arm**: SSL learns BN statistics at batch 64+, and a batch-2
  fine-tune overwrites them with 2-sample noise — potentially erasing the transfer being
  measured. Any BYOL-initialised run must set `--freeze-bn`.

Fixed behind `--freeze-bn` / `FREEZE_BN=1` (`tv_detect.freeze_backbone_bn`), **defaulting OFF**
so the numbers above stay reproducible. Freezing backbone BN at small batch is the standard
remedy (it is what v1 ships and what Detectron2 does by default). ⚠ `model.train()` re-enables
BN every epoch, so the freeze is re-applied inside the loop — verified.

**The 0.739 and 0.726 above were measured with this defect present**, so they are a floor, not a
clean read of either architecture.

### Verdict

RetinaNet is a real result: it matches the champion on Active mAP50 with a weaker recipe and the
highest recall ceiling on the split (0.972), which is the metric the 799-label wall is about. It
is NOT better — it loses on strict IoU, on tight budgets, and on hard negatives, at 11x the
parameters. **Next: SEED=1/2 for RetinaNet (significance), then the mosaic/mixup arm for
torchvision** (`_build_aug` in tv_detect.py is the seam; needs a box-aware 4-image sampler).

### Tooling

- [ap_compare.py](../source_code/ap_compare.py) — every model through ONE AP code + a matched
  max-det sweep; inference cached to JSON so re-analysis is free CPU (`--from-cache`).
  `--full-blackbox` adds the 240 negatives and the matched-sensitivity + AUROC tables.
  Self-check built in: torchvision rows must reproduce their own recorded AP at delta 0.000.
- `tv_detect.per_image_for / cap_per_image / renms_per_image / recall_ceiling / dump_per_image`
- `metrics.image_scores / auroc / matched_sensitivity` (model-agnostic, next to `screening`)
- Results: `results/ap_compare{,_screen}/`

