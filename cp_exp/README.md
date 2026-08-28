# cp_exp — synthetic copy-paste

**Status: closed, negative.** All three axes tried and lost.

## The idea

The detector's wall is data: 799 labelled TB positives, and the bottleneck is
recall, not the model. So manufacture more positives — segment the lungs, cut
real lesions out of the training split, paste them into healthy lungs, and train
on the result. YOLO's built-in `copy_paste` needs segmentation masks, so it is a
no-op on our box-only labels; this is a custom implementation.

Per synthetic image: build a lesion bank from the 559 train positives (851 crops,
train-only so it stays leakage-safe), pick a healthy canvas, segment its lung
field, place the lesion laterality-aware, and blend by residual/opacity transfer
so donor ribs cancel and only the extra density lands on the target's own ribs.

## What it achieved

Nothing above the 0.745 champion. Measured on the same frozen split and sealed
test set as every other arm, so the numbers are directly comparable:

| axis | change vs champion |
|---|---|
| v1 — faithful paste, broken blend | −0.054 |
| v2 — faithful paste, fixed blend | −0.041 |
| Backlog D — lesion appearance augmentation | −0.102 |

## Why it failed

The two failure modes bracket the idea. A **faithful** paste only relocates a
lesion the model has already seen, so it adds no clinical variance and is
redundant with `mosaic_mixup` on the recall axis. A **novel** paste — perturbing
lesion appearance to add variance — drops realism from 0.579 to 0.455, and the
detector follows it straight down.

Copy-paste cannot be both faithful and novel, so the arm is closed. New lesion
*appearance* moved to the GAN/diffusion line in [`../ideas.md`](../ideas.md).

## Files

    exp1_lungseg_validate.py   validate the pretrained lung segmenter
    exp2_compositor.py         build the lesion bank, place and blend
    exp3_gen_synth.py          generate a synthetic pool
    exp3_copypaste_train.py    train on real + synthetic, aggregate cells
    exp4_blend_v2.py           the fixed-blend recipe search
    probe_champion.py          what the champion does on synthetic canvases
    probe_shortcut.py          check the synthetic images aren't separable

Shared logic lives in `source_code/common/lungseg.py` (masks) and
`source_code/common/copypaste.py` (bank, placement, blend). Run outputs go to
`results/`, which is gitignored.
