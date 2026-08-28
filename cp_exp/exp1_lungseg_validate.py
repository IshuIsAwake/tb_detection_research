"""
exp1_lungseg_validate.py — gate for the synthetic lesion copy-paste arm.

First step of cp_exp: before we trust a pretrained lung segmenter to place
lesions inside lungs, validate it two ways:

  1. Quantitative — IoU/Dice of the predicted lung mask vs the 31 Montgomery GT
     masks, at 512, on TBX11K's OWN preprocessing of those images
     (imgs/extra/mc+shenzhen). Written to montgomery_iou.json.
  2. Eyeball — the predicted mask drawn over 10 random TRAIN-set images per class
     (Active, Obsolete, Sick-non-TB, Healthy). Written to overlays/.

Both a per-class montage and per-image overlays are produced. Inference-only.
The final go/no-go is the USER's eyeball of the overlays; the Montgomery IoU is
the supporting anchor. (First run measured IoU 0.78 — plausible but loose /
over-symmetric; see arm notes.)

Needs torchxrayvision (pip install torchxrayvision). Sampling is fixed-seed and
draws negatives from the NON-reserved pool (the 240 blackbox negatives excluded),
so it never touches the sealed test.

    python cp_exp/exp1_lungseg_validate.py
    N_PER_CLASS=12 SAMPLE_SEED=7 python cp_exp/exp1_lungseg_validate.py
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from source_code.common import settings as S, convert, splits, lungseg

EXTRA = S.IMGS_ROOT / "extra" / "mc+shenzhen"
RESULTS = S.REPO_ROOT / "cp_exp" / "results"
OUT = RESULTS / "exp1_lungseg_validate"
IMG = 512


def find_extra_image(name: str) -> Path | None:
    return next(EXTRA.rglob(f"{name}.png"), None)


# ── 1. Montgomery IoU vs GT ───────────────────────────────────────────────────

def montgomery_validation(device: str | None) -> dict:
    rows = []
    for name in lungseg.montgomery_ids():
        imgp = find_extra_image(name)
        gt = lungseg.gt_montgomery_mask(name)
        if imgp is None or gt is None:
            continue
        pred = lungseg.segment_lungs(imgp, device=device)
        rows.append({
            "id": name,
            "iou": round(lungseg.mask_iou(pred, gt), 4),
            "dice": round(lungseg.mask_dice(pred, gt), 4),
            "pred_area": round(float(pred.mean()), 4),
            "gt_area": round(float(gt.mean()), 4),
        })
    ious = [r["iou"] for r in rows]
    dices = [r["dice"] for r in rows]
    summ = {
        "n": len(rows),
        "iou_mean": round(float(np.mean(ious)), 4) if ious else None,
        "iou_std": round(float(np.std(ious)), 4) if ious else None,
        "iou_min": min(ious) if ious else None,
        "dice_mean": round(float(np.mean(dices)), 4) if dices else None,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "montgomery_iou.json").write_text(
        json.dumps({"summary": summ, "per_image": sorted(rows, key=lambda r: r["iou"])}, indent=2)
    )
    print(f"\n── Montgomery lung-seg vs GT (n={summ['n']}) ──")
    print(f"  IoU  mean={summ['iou_mean']}  std={summ['iou_std']}  min={summ['iou_min']}")
    print(f"  Dice mean={summ['dice_mean']}")
    print(f"  → {OUT/'montgomery_iou.json'}")
    return summ


# ── 2. Class overlays for the eyeball ─────────────────────────────────────────

def _overlay_rgba(mask: np.ndarray, color=(0.0, 1.0, 1.0), alpha=0.30) -> np.ndarray:
    o = np.zeros((*mask.shape, 4), np.float32)
    o[mask] = (*color, alpha)
    return o


def _draw(ax, gray, mask, title):
    ax.imshow(gray, cmap="gray")
    ax.imshow(_overlay_rgba(mask))
    ax.contour(mask, levels=[0.5], colors="red", linewidths=0.7)
    ax.set_title(title, fontsize=7)
    ax.axis("off")


def _sample_groups(n: int, seed: int) -> dict[str, list[tuple[str, Path]]]:
    """10-per-class stems + image paths, fixed-seed, leakage-safe for negatives."""
    split = splits.build_or_load()
    sigs = convert.class_signatures()
    train = set(split["train_ids"])
    reserved = (set(split["blackbox_negative_ids"]["sick"])
                | set(split["blackbox_negative_ids"]["healthy"]))

    active = sorted(s for s in train if sigs.get(s) == "active")
    obsolete = sorted(s for s in train if sigs.get(s) == "obsolete")
    sick = [p.stem for p in S.list_images(S.SICK_IMAGES) if p.stem not in reserved]
    healthy = [p.stem for p in S.list_images(S.HEALTH_IMAGES) if p.stem not in reserved]

    rng = random.Random(seed)

    def pick(pool):
        pool = list(pool)
        rng.shuffle(pool)
        return pool[:n]

    return {
        "active":   [(s, S.TB_IMAGES / f"{s}.png") for s in pick(active)],
        "obsolete": [(s, S.TB_IMAGES / f"{s}.png") for s in pick(obsolete)],
        "sick":     [(s, S.SICK_IMAGES / f"{s}.png") for s in pick(sick)],
        "healthy":  [(s, S.HEALTH_IMAGES / f"{s}.png") for s in pick(healthy)],
    }


def class_overlays(device: str | None, n: int, seed: int) -> dict:
    groups = _sample_groups(n, seed)
    outdir = OUT / "overlays"
    areas = {}
    for cls, items in groups.items():
        (outdir / cls).mkdir(parents=True, exist_ok=True)
        panels = []
        for stem, path in items:
            gray = np.array(Image.open(path).convert("L").resize((IMG, IMG)))
            mask = lungseg.segment_lungs(path, device=device)
            panels.append((stem, gray, mask))
            fig, ax = plt.subplots(figsize=(4, 4))
            _draw(ax, gray, mask, stem)
            fig.tight_layout()
            fig.savefig(outdir / cls / f"{stem}.png", dpi=110)
            plt.close(fig)

        cols = 5
        rows = max(1, (len(panels) + cols - 1) // cols)
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3.2))
        axes = np.array(axes).reshape(-1)
        for ax in axes:
            ax.axis("off")
        for ax, (stem, gray, mask) in zip(axes, panels):
            _draw(ax, gray, mask, stem)
        frac = float(np.mean([m.mean() for _, _, m in panels])) if panels else 0.0
        areas[cls] = round(frac, 4)
        fig.suptitle(f"{cls} — predicted lung mask (cyan/red), n={len(panels)}, "
                     f"mean lung-area frac={frac:.2f}", fontsize=10)
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig(outdir / f"{cls}_montage.png", dpi=110)
        plt.close(fig)
        print(f"  → {outdir/(cls + '_montage.png')}")
    return areas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-class", type=int,
                    default=int(os.environ.get("N_PER_CLASS", "10")))
    ap.add_argument("--seed", type=int,
                    default=int(os.environ.get("SAMPLE_SEED", "1234")))
    ap.add_argument("--device", default=None, help="override (cpu / cuda); default auto")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    mont = montgomery_validation(args.device)
    print("\n── Class overlays (eyeball these) ──")
    areas = class_overlays(args.device, args.n_per_class, args.seed)
    (OUT / "summary.json").write_text(json.dumps(
        {"montgomery": mont, "overlay_lung_area_frac": areas,
         "n_per_class": args.n_per_class, "seed": args.seed}, indent=2))
    print(f"\nDone. Eyeball {OUT/'overlays'}/*_montage.png "
          f"and check {OUT/'montgomery_iou.json'} (IoU).")


if __name__ == "__main__":
    main()
