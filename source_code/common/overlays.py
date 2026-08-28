"""overlays.py — draw detector output onto an image, for looking at.

Every number this project reports is an aggregate. These are the pictures behind
two of them, and they exist so a claim can be checked by eye rather than taken on
trust:

  1. `sealed()`   — a TBX11K positive with ground-truth boxes and the detector's
     boxes on the same axes. GT is green, predictions are ranked by confidence.
  2. `external()` — a Shenzhen image with NO boxes in the dataset. The radiologist's
     note names a side, that half is shaded, and the detector's TOP-1 box is drawn.
     This is the picture behind the 90-94% laterality figure.

⚠⚠ PATIENT RIGHT == IMAGE LEFT. A chest film is displayed as if facing the patient,
   so a note reading "right upper zone" expects a box on the LEFT of the image. The
   caller passes the already-converted image half (`clinical_text.expected_image_half`);
   this module never parses a note itself, so the convention lives in exactly one
   place and is asserted there.

⚠ Boxes are in PIXELS on the image as stored (512² for everything this repo
  handles). No normalised coordinates, no resizing — a rescale here would silently
  move every box relative to the anatomy.

    from source_code.common import overlays
    overlays.external(path, preds, expected="left", out=..., title=...)
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

# Colour-blind-safe and legible on a greyscale film: green reads as "truth /
# what was asked for", orange-red as "what the model said".
GT_COLOR = "#00c853"
TOP1_COLOR = "#ff3d00"
OTHER_COLOR = "#2979ff"
EXPECT_FILL = "#00c853"


def _canvas(img_path: Path | str, figsize=(6.4, 6.4)):
    im = Image.open(img_path).convert("L")
    fig, ax = plt.subplots(figsize=figsize, dpi=110)
    ax.imshow(im, cmap="gray", vmin=0, vmax=255)
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    return fig, ax, im.size


def _box(ax, xyxy, color, lw=2.0, label=None, alpha=1.0, ls="-"):
    x1, y1, x2, y2 = xyxy
    ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False,
                           edgecolor=color, linewidth=lw, alpha=alpha, linestyle=ls))
    if label:
        ax.text(x1, max(y1 - 4, 10), label, color="white", fontsize=8.5,
                va="bottom", ha="left",
                bbox=dict(facecolor=color, edgecolor="none", pad=1.6, alpha=0.92))


def _save(fig, out: Path | str) -> Path:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", pad_inches=0.06, facecolor="white")
    plt.close(fig)
    return out


def sealed(img_path, gts, preds, out, *, conf=0.25, top_k=5, title=None,
           class_names=("lesion", "obsolete")) -> Path:
    """A TBX11K positive: ground truth (green) against the detector's boxes.

    `gts`   = [(cls, [x1,y1,x2,y2]), ...]      as stored in a pred cache
    `preds` = [(cls, score, [x1,y1,x2,y2]), ...]
    Only boxes at or above `conf` are drawn, capped at `top_k`, because the cache
    is dumped at a recall-ceiling confidence floor and holds ~100 boxes per image.
    """
    fig, ax, _ = _canvas(img_path)
    for c, b in gts:
        _box(ax, b, GT_COLOR, lw=2.4, label=f"GT {class_names[c] if c < len(class_names) else c}")
    keep = sorted([p for p in preds if p[1] >= conf], key=lambda p: -p[1])[:top_k]
    for i, (c, s, b) in enumerate(keep):
        _box(ax, b, TOP1_COLOR if i == 0 else OTHER_COLOR,
             lw=2.0 if i == 0 else 1.2, alpha=1.0 if i == 0 else 0.75,
             label=f"{s:.2f}")
    ax.set_title(title or "", fontsize=10, pad=7)
    return _save(fig, out)


def external(img_path, preds, expected, out, *, top_k=3, title=None,
             got=None) -> Path:
    """A Shenzhen image: the note's expected half shaded, the top-1 box drawn.

    `expected` is "left"/"right" **in image coordinates** (already converted from
    the note's patient-side by `clinical_text.expected_image_half`), or None when
    the note named no unambiguous side. `got` is the half the top-1 box landed in,
    used only for the ✓/✗ in the caption.
    """
    fig, ax, (w, h) = _canvas(img_path)
    if expected in ("left", "right"):
        x0 = 0 if expected == "left" else w / 2
        ax.add_patch(Rectangle((x0, 0), w / 2, h, facecolor=EXPECT_FILL,
                               edgecolor="none", alpha=0.13))
        ax.text(x0 + w / 4, h - 14, f"note → image {expected.upper()}",
                color=EXPECT_FILL, fontsize=9.5, ha="center", va="bottom",
                weight="bold")
    ax.axvline(w / 2, color="white", lw=0.8, alpha=0.45, ls=(0, (4, 4)))
    keep = sorted(preds, key=lambda p: -p[1])[:top_k]
    for i, (_c, s, b) in enumerate(keep):
        _box(ax, b, TOP1_COLOR if i == 0 else OTHER_COLOR,
             lw=2.4 if i == 0 else 1.1, alpha=1.0 if i == 0 else 0.6,
             ls="-" if i == 0 else (0, (3, 2)),
             label=f"top-1  {s:.2f}" if i == 0 else f"{s:.2f}")
    mark = "" if got is None or expected is None else ("  ✓" if got == expected else "  ✗")
    ax.set_title((title or "") + mark, fontsize=10, pad=7)
    return _save(fig, out)


def contact_sheet(paths, out, *, cols=4, scale=2.6, title=None) -> Path:
    """One PNG holding many overlays, for flipping through in a meeting."""
    paths = list(paths)
    rows = max(1, -(-len(paths) // cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * scale, rows * scale), dpi=110)
    axes = [axes] if rows * cols == 1 else list(axes.ravel())
    for ax, p in zip(axes, paths):
        ax.imshow(Image.open(p))
        ax.set_xticks([]), ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    for ax in axes[len(paths):]:
        ax.set_visible(False)
    if title:
        fig.suptitle(title, fontsize=12, y=0.995)
    fig.tight_layout()
    return _save(fig, out)
