"""crops.py — lesion crop extraction for the Active/Obsolete stage.

WHY CROPS AND NOT THE WHOLE IMAGE
    The whole-image classifier scored `active_vs_obsolete` 0.843 against an 0.826
    majority baseline — it had to find a small lesion in a 512² frame. A crop hands
    it the lesion directly. It is also the ONE image-level contrast in TBX11K that
    provenance cannot explain: Active and Obsolete lesions both live inside `tb/`,
    so the folder signature is CONSTANT across the task and carries zero information
    (see conclusion/shortcut_probe.py and RESULTS.md).

WHY THE CROP IS WIDER THAN THE BOX
    Two reasons, both from the user's design intent:
      1. The detector's box may not cover the whole lesion. Padding means most of it
         lands in the crop even when the box under-covers.
      2. The classifier needs adjacent healthy tissue to compare against — a lesion
         filling the entire frame has no reference for "how abnormal is this".

    ⚠ Padding is max(PAD_PX, PAD_FRAC * longest side), NOT a flat pixel count.
    Lesion boxes here span ~20px to 200px+ at 512². A flat 12px pad is +120% context
    on a small box and +12% on a large one, so framing would vary with lesion size —
    and size correlates with class. The mixed rule keeps context roughly proportional
    while still giving tiny boxes a usable margin.

⚠⚠ THE PADDED CROP IS CLASSIFIER INPUT ONLY. The box that gets SCORED is always the
   detector's original, unpadded box. Padding the scored box would inflate IoU
   against ground truth and silently change the detection metric.
"""
from __future__ import annotations

import numpy as np

PAD_PX = 12          # floor, so a 20px box still gets real context
PAD_FRAC = 0.15      # of the longest side, so big boxes scale too


def pad_box(box, w: int, h: int, pad_px: int = PAD_PX,
            pad_frac: float = PAD_FRAC) -> tuple[float, float, float, float]:
    """Widen (x1,y1,x2,y2) for classifier input, clamped to the image.

    Clamping (not reflect-padding) is the fixed rule: it is what a real crop of a
    border lesion looks like, and it must be IDENTICAL at train and eval time or the
    classifier meets a framing distribution it never trained on.
    """
    x1, y1, x2, y2 = box
    pad = max(pad_px, pad_frac * max(x2 - x1, y2 - y1))
    return (max(0.0, x1 - pad), max(0.0, y1 - pad),
            min(float(w), x2 + pad), min(float(h), y2 + pad))


def crop_array(img: np.ndarray, box, pad_px: int = PAD_PX,
               pad_frac: float = PAD_FRAC) -> np.ndarray:
    """Padded crop from an HxW or HxWxC array. Empty boxes return a 1x1 so callers
    fail loudly on a resize rather than silently training on a zero-area tensor."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = pad_box(box, w, h, pad_px, pad_frac)
    xi1, yi1 = int(round(x1)), int(round(y1))
    xi2, yi2 = max(xi1 + 1, int(round(x2))), max(yi1 + 1, int(round(y2)))
    return img[yi1:yi2, xi1:xi2]


def jitter_box(box, w: int, h: int, rng, shift: float = 0.10,
               scale: float = 0.15) -> tuple[float, float, float, float]:
    """Perturb a GT box to imitate a detector box.

    ⚠ At inference the crops come from the DETECTOR — off-centre, slightly wrong
    size. A classifier trained only on perfect GT crops meets a shifted distribution.
    Jitter is the cheap stand-in for running inference over the train split; matched
    real detector boxes are strictly better if a GPU pass is available.

    Note this is applied to the box BEFORE padding, so the padding rule still sees a
    detector-like box — same order as at eval time.
    """
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    cx, cy = x1 + bw / 2, y1 + bh / 2
    cx += rng.uniform(-shift, shift) * bw
    cy += rng.uniform(-shift, shift) * bh
    bw *= 1.0 + rng.uniform(-scale, scale)
    bh *= 1.0 + rng.uniform(-scale, scale)
    return (max(0.0, cx - bw / 2), max(0.0, cy - bh / 2),
            min(float(w), cx + bw / 2), min(float(h), cy + bh / 2))
