"""
exp2_compositor.py — v1 lesion copy-paste, eyeball gate (no training yet).

Cuts lesions from the 559 TRAIN positives and pastes one into each of N healthy
lungs, constrained to the entire patient-right lung + the upper patient-left lung.
Two blend modes (pick with --blend):
  mixed    — cv2.MIXED_CLONE (keeps target ribs, but donor ribs bleed on rib-heavy
             patches → wrong rib count/direction).
  residual — subtract the donor's inpainted background so donor RIBS CANCEL, then
             add the leftover lesion density onto the target's own ribs.
  both     — render BOTH on the identical placement, side by side (orig|mixed|
             residual), so you can judge the fix directly.

Writes the actual synthetic training images + YOLO labels (the format exp3 trains
on) plus eyeball artifacts: original|blend pairs and a montage of the primary blend.

The real run uses the pretrained segmenter (needs torchxrayvision). For a
segmenter-free plumbing check pass `--mask-source fake` (CPU, no xrv).

    python cp_exp/exp2_compositor.py --blend both            # compare on real masks
    python cp_exp/exp2_compositor.py --blend both --mask-source fake --out /tmp/cp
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
from matplotlib.patches import Rectangle
from PIL import Image

from source_code.common import settings as S, splits, copypaste

RESULTS = S.REPO_ROOT / "cp_exp" / "results"
IMG = 512


def healthy_canvases(n: int, seed: int) -> list[str]:
    """n healthy stems, fixed-seed, EXCLUDING the 240 reserved blackbox negatives."""
    split = splits.build_or_load()
    reserved = (set(split["blackbox_negative_ids"]["sick"])
                | set(split["blackbox_negative_ids"]["healthy"]))
    pool = [p.stem for p in S.list_images(S.HEALTH_IMAGES) if p.stem not in reserved]
    random.Random(seed).shuffle(pool)
    return pool[:n]


def _get_mask(path: Path, source: str, device):
    if source == "fake":
        return copypaste.fake_lung_mask()
    from source_code.common import lungseg
    return lungseg.segment_lungs(path, device=device)


def _panel(ax, gray, box=None, region=None, title=""):
    ax.imshow(gray, cmap="gray")
    if region is not None:
        ax.contour(region, levels=[0.5], colors="lime", linewidths=0.6)
    if box is not None:
        x1, y1, x2, y2 = box
        ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False,
                               edgecolor="deepskyblue", lw=1.6))
    ax.set_title(title, fontsize=7)
    ax.axis("off")


def _gray(arr):
    return np.array(Image.fromarray(arr).convert("L"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=int(os.environ.get("N_CANVAS", "12")))
    ap.add_argument("--seed", type=int, default=int(os.environ.get("SAMPLE_SEED", "1234")))
    ap.add_argument("--blend", choices=["mixed", "residual", "both"], default="both")
    ap.add_argument("--strength", type=float, default=1.0,
                    help="residual opacity scale (1.0 full, lower = fainter lesion)")
    ap.add_argument("--left-upper-frac", type=float, default=0.5)
    ap.add_argument("--erode-px", type=int, default=6)
    ap.add_argument("--mask-source", choices=["seg", "fake"], default="seg")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=str(RESULTS / "exp2_compositor"))
    args = ap.parse_args()

    blends = ["mixed", "residual"] if args.blend == "both" else [args.blend]
    primary = "residual" if "residual" in blends else blends[0]

    out = Path(args.out)
    for b in blends:
        (out / "images" / b).mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    (out / "pairs").mkdir(parents=True, exist_ok=True)

    print("building lesion bank from train positives ...")
    bank = copypaste.build_lesion_bank()
    n_active = sum(l.cls == 0 for l in bank)
    print(f"  lesion bank: {len(bank)} crops ({n_active} active, {len(bank)-n_active} obsolete)")

    rng = random.Random(args.seed)
    stems = healthy_canvases(args.n, args.seed)
    made, panels, used = [], [], []
    for stem in stems:
        cpath = S.HEALTH_IMAGES / f"{stem}.png"
        canvas = np.array(Image.open(cpath).convert("RGB"))
        mask = _get_mask(cpath, args.mask_source, args.device)
        pl = copypaste.choose_placement(mask, bank, rng, args.left_upper_frac, args.erode_px)
        if pl is None:
            print(f"  {stem}: no lesion fit — skipped")
            continue
        les, center, region = pl
        syn = f"syn_{stem}_{les.donor}"

        comps = {}
        box = None
        for b in blends:
            comp, box = copypaste.paste(canvas, les, center, blend=b, strength=args.strength)
            comps[b] = comp
            Image.fromarray(comp).save(out / "images" / b / f"{syn}.png")
        (out / "labels" / f"{syn}.txt").write_text(
            copypaste.yolo_label_lines([(les.cls, box)]))
        made.append({"synth": syn, "canvas": stem, "donor": les.donor,
                     "cls": les.cls, "box": box})
        used.append(les.cls)

        # comparison pair: original | each blend
        og = np.array(Image.open(cpath).convert("L"))
        cols = 1 + len(blends)
        fig, axs = plt.subplots(1, cols, figsize=(4 * cols, 4.2))
        axs = np.atleast_1d(axs)
        _panel(axs[0], og, region=region, title=f"{stem} (healthy + region)")
        for ax, b in zip(axs[1:], blends):
            _panel(ax, _gray(comps[b]), box=box, region=region,
                   title=f"{b}  (+{les.donor} cls{les.cls})")
        fig.tight_layout()
        fig.savefig(out / "pairs" / f"{syn}.png", dpi=110)
        plt.close(fig)
        panels.append((syn, _gray(comps[primary]), box))

    # montage of the primary (candidate) blend
    if panels:
        cols = 4
        rows = max(1, (len(panels) + cols - 1) // cols)
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3.2))
        axes = np.array(axes).reshape(-1)
        for ax in axes:
            ax.axis("off")
        for ax, (syn, cg, box) in zip(axes, panels):
            _panel(ax, cg, box=box, title=syn)
        fig.suptitle(f"v1 copy-paste — {args.mask_source} mask, {primary} blend, "
                     f"n={len(panels)}", fontsize=10)
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig(out / "montage.png", dpi=110)
        plt.close(fig)

    (out / "summary.json").write_text(json.dumps({
        "n_requested": args.n, "n_made": len(made),
        "blends": blends, "primary": primary,
        "mask_source": args.mask_source, "seed": args.seed,
        "left_upper_frac": args.left_upper_frac, "erode_px": args.erode_px,
        "bank_size": len(bank), "active_used": int(sum(c == 0 for c in used)),
        "obsolete_used": int(sum(c == 1 for c in used)),
        "made": made,
    }, indent=2))
    print(f"\nmade {len(made)}/{args.n} composites → {out}")
    print(f"compare {out/'pairs'}/*.png (orig | {' | '.join(blends)})")


if __name__ == "__main__":
    main()
