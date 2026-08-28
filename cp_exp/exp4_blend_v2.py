"""
exp4_blend_v2.py — GATE 0: does a composite actually CONTAIN the donor's lesion?

The v1 compositor does not (RESULTS.md § root cause). Measured: the TELEA inpaint over
the 0.9x ellipse returns a "background" BRIGHTER than the lesion (131.6 vs 113.9), so
`crop - bg` is mostly negative; the additive-only clip then deletes it, transferring
+5.94 grey on 29% of pixels where a real lesion carries ~20 grey of structured,
mostly-NEGATIVE contrast (80.8% of real TB boxes are darker at the core — cavitation).
The champion consequently reads v1 composites at 0.136 vs 0.7625 on real images.

This script is the free gate that has to pass BEFORE any GPU is spent. For each blend
recipe it renders composites and measures how faithfully the pasted region reproduces
the DONOR's lesion:

  contrast    — core-vs-rim contrast of the pasted region, against the donor's own.
                v1 target to beat: donor ~ -15 grey, v1 delivers ~ +6 (wrong sign).
  |delta|     — mean magnitude of what was actually written into the canvas.
  coverage    — fraction of the label box whose pixels changed at all (v1: ~19%).
  corr        — correlation between the intended lesion signature and what landed.
                The single most direct "did we transfer the lesion" number.

CPU only, no model, no training — iterate the compositor against this for free, then
spend ~1 min on the champion realism score (probe_shortcut.py), and only then the
3-seed run vs 0.745.

    python cp_exp/exp4_blend_v2.py                       # all recipes, real masks
    python cp_exp/exp4_blend_v2.py --mask-source fake    # no torchxrayvision needed
    python cp_exp/exp4_blend_v2.py --n 24 --render       # + side-by-side PNGs
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
from PIL import Image

from source_code.common import copypaste as CP, settings as S, splits

RESULTS = S.REPO_ROOT / "cp_exp" / "results" / "exp4_blend_v2"

# (label, blend, matte_method, additive_only). v1 is first so every table shows the
# baseline it has to beat.
RECIPES = [
    ("v1  residual/ellipse/add-only", "residual", "ellipse", True),
    ("v2a residual/otsu/add-only",    "residual", "otsu",    True),
    ("v2b residual/otsu/SIGNED",      "residual", "otsu",    False),
    ("v2c residual/dog/SIGNED",       "residual", "dog",     False),
    ("v2d poisson-normal/otsu",       "normal",   "otsu",    False),
    ("v2e poisson-mixed/otsu",        "mixed",    "otsu",    False),
]


def core_rim_contrast(gray: np.ndarray, matte: np.ndarray) -> float | None:
    """mean(core) - mean(rim) inside the matte — the structure a real lesion has."""
    m = matte > 0
    if m.sum() < 20:
        return None
    dist = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 3)
    thr = dist.max() * 0.5
    core, rim = m & (dist >= thr), m & (dist < thr)
    if core.sum() < 8 or rim.sum() < 8:
        return None
    return float(gray[core].mean() - gray[rim].mean())


def measure(canvas, comp, crop, matte, box) -> dict:
    """Compare what landed on the canvas against the donor's own lesion."""
    g = lambda a: cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float32)
    x1, y1, x2, y2 = box
    donor_c = core_rim_contrast(g(crop), matte)
    comp_patch = comp[y1:y2, x1:x2]
    # matte can be a hair larger than the clipped box at the image edge
    mh, mw = comp_patch.shape[:2]
    m = matte[:mh, :mw]
    past_c = core_rim_contrast(g(comp_patch), m)
    diff = g(comp).astype(np.float32) - g(canvas).astype(np.float32)
    dbox = diff[y1:y2, x1:x2]
    intended = CP.lesion_delta(crop, matte, additive_only=False)[:mh, :mw]
    intended = cv2.cvtColor(intended.astype(np.float32), cv2.COLOR_RGB2GRAY)
    sel = m > 0
    corr = None
    if sel.sum() > 20 and intended[sel].std() > 1e-6 and dbox[sel].std() > 1e-6:
        corr = float(np.corrcoef(intended[sel], dbox[sel])[0, 1])
    # Blend-agnostic: does the pasted region carry the donor's own local STRUCTURE?
    # `corr` above compares against `crop - inpaint(crop)`, which is the residual
    # family's definition of intent — Poisson solves a Laplace equation instead and
    # would be unfairly penalised. High-pass content is what both should preserve.
    hp = lambda a: a - cv2.GaussianBlur(a, (0, 0), max(1.0, min(a.shape[:2]) * 0.15))
    struct = None
    hc, hp_p = hp(g(crop))[:mh, :mw], hp(g(comp_patch))
    if sel.sum() > 20 and hc[sel].std() > 1e-6 and hp_p[sel].std() > 1e-6:
        struct = float(np.corrcoef(hc[sel], hp_p[sel])[0, 1])
    return {"donor_contrast": donor_c, "pasted_contrast": past_c,
            "abs_delta": float(np.abs(dbox).mean()),
            "coverage": float((np.abs(dbox) > 1).mean()),
            "corr": corr, "struct": struct}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60, help="composites per recipe")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mask-source", choices=["seg", "fake"], default="seg")
    ap.add_argument("--device", default=None)
    ap.add_argument("--render", action="store_true", help="save side-by-side PNGs")
    args = ap.parse_args()

    split = splits.build_or_load()
    bank = CP.build_lesion_bank(split)
    reserved = (set(split["blackbox_negative_ids"]["sick"])
                | set(split["blackbox_negative_ids"]["healthy"]))
    pool = [p for p in S.list_images(S.HEALTH_IMAGES) if p.stem not in reserved]
    random.Random(args.seed).shuffle(pool)
    rng = random.Random(args.seed + 3)

    # One fixed (canvas, lesion, centre) set — every recipe renders the SAME placements,
    # so differences are the blend, not the sampling.
    print(f"building {args.n} placements (bank={len(bank)}, mask={args.mask_source}) ...")
    placements = []
    for cpath in pool:
        if len(placements) >= args.n:
            break
        if args.mask_source == "fake":
            mask = CP.fake_lung_mask()
        else:
            from source_code.common import lungseg
            mask = lungseg.segment_lungs(cpath, device=args.device)
        region = CP.placement_region(mask)
        les = bank[rng.randrange(len(bank))]
        fit = CP.fit_placement(region, les, rng)
        if fit is None:
            continue
        center, (w, h), scale = fit
        placements.append((cpath, les, center, (w, h), scale))
    print(f"  got {len(placements)}\n")

    RESULTS.mkdir(parents=True, exist_ok=True)
    rows, per_recipe = [], {}
    for label, blend, matte_method, additive in RECIPES:
        stats = []
        for i, (cpath, les, center, (w, h), scale) in enumerate(placements):
            canvas = np.array(Image.open(cpath).convert("RGB"))
            resize_to = None if scale >= 0.999 else (w, h)
            comp, box, matte = CP.paste(canvas, les, center, blend=blend,
                                        resize_to=resize_to, matte_method=matte_method,
                                        additive_only=additive, return_matte=True)
            crop = (les.crop if resize_to is None
                    else cv2.resize(les.crop, resize_to, interpolation=cv2.INTER_AREA))
            stats.append(measure(canvas, comp, crop, matte, box))
            if args.render and i < 6:
                pair = np.concatenate([canvas, comp], axis=1)
                x1, y1, x2, y2 = box
                cv2.rectangle(pair, (512 + x1, y1), (512 + x2, y2), (255, 0, 0), 1)
                Image.fromarray(pair).save(
                    RESULTS / f"{label.split()[0]}_{i:02d}_{cpath.stem}.png")

        agg = lambda k: float(np.mean([s[k] for s in stats if s[k] is not None]))
        r = {"recipe": label, "n": len(stats), "donor_contrast": agg("donor_contrast"),
             "pasted_contrast": agg("pasted_contrast"), "abs_delta": agg("abs_delta"),
             "coverage": agg("coverage"), "corr": agg("corr"), "struct": agg("struct")}
        r["contrast_err"] = abs(r["pasted_contrast"] - r["donor_contrast"])
        rows.append(r)
        per_recipe[label] = stats
        print(f"  {label:32} contrast {r['pasted_contrast']:+7.2f} "
              f"(donor {r['donor_contrast']:+7.2f}) |Δ| {r['abs_delta']:5.2f} "
              f"cover {r['coverage']:5.1%} corr {r['corr']:+.3f} struct {r['struct']:+.3f}")

    hdr = (f"  {'recipe':<32}{'pasted':>9}{'donor':>9}{'err':>8}"
           f"{'|delta|':>9}{'cover':>8}{'corr':>8}{'struct':>8}")
    lines = [
        "# exp4 blend v2 — GATE 0: does the composite contain the donor's lesion?",
        f"# {len(placements)} identical placements per recipe, CPU only, no model.",
        "# pasted/donor = core-vs-rim contrast (grey). Real lesions: ~-15, |20|.",
        "# corr   = corr(intended lesion signature, what landed). Defined as the",
        "#          residual family's intent, so it under-rates Poisson by construction.",
        "# struct = corr(donor high-pass, pasted high-pass) — BLEND-AGNOSTIC, the",
        "#          fair cross-family number. Read struct when comparing Poisson.",
        "", hdr, "  " + "-" * (len(hdr) - 2),
    ]
    for r in rows:
        lines.append(f"  {r['recipe']:<32}{r['pasted_contrast']:>+9.2f}"
                     f"{r['donor_contrast']:>+9.2f}{r['contrast_err']:>8.2f}"
                     f"{r['abs_delta']:>9.2f}{r['coverage']:>8.1%}"
                     f"{r['corr']:>+8.3f}{r['struct']:>+8.3f}")
    best = max(rows, key=lambda r: r["struct"])
    lines += ["", f"  best STRUCTURE transfer = {best['recipe']} (struct {best['struct']:+.3f})",
              "", "  GATE: a recipe must reproduce the donor's contrast SIGN and beat v1 on",
              "  struct before it is worth any GPU time (then probe_shortcut.py)."]
    text = "\n".join(lines) + "\n"
    (RESULTS / "summary.txt").write_text(text)
    (RESULTS / "metrics.json").write_text(json.dumps(
        {"n_placements": len(placements), "mask_source": args.mask_source,
         "seed": args.seed, "rows": rows}, indent=2))
    print("\n" + text)
    print(f"→ {RESULTS}/summary.txt")


if __name__ == "__main__":
    main()
