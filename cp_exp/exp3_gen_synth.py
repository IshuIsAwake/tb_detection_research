"""
exp3_gen_synth.py — generate the synthetic copy-paste POSITIVE pool.

Pastes real train-split lesions into non-reserved healthy lungs (residual blend),
producing a DETERMINISTIC, NESTED pool: item i always uses lesion bank[i % 851]
into a distinct healthy canvas, and is identical for any total --n. So the trainer
can take the "first k" as a clean degree subset, and going 851 → 1702 just reuses
each lesion a 2nd time in a new lung. Writes images/, labels/, and manifest.json
(the ordered list the trainer slices).

LEAKAGE-SAFE: lesions from the 559 TRAIN positives only; canvases from the
non-reserved healthy pool (the 240 blackbox negatives excluded).

Runs the lung segmenter (inference) → the USER runs this. `--mask-source fake`
uses a two-ellipse stand-in mask (no torchxrayvision) for plumbing checks.

    python cp_exp/exp3_gen_synth.py --n 851           # every lesion once (~2x lesions)
    python cp_exp/exp3_gen_synth.py --n 1702          # reuse each lesion twice
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image

from source_code.common import settings as S, splits, copypaste

GEN_OUT = S.GEN_ROOT / "synthetic"


def healthy_pool(seed: int) -> list[str]:
    split = splits.build_or_load()
    reserved = (set(split["blackbox_negative_ids"]["sick"])
                | set(split["blackbox_negative_ids"]["healthy"]))
    pool = [p.stem for p in S.list_images(S.HEALTH_IMAGES) if p.stem not in reserved]
    random.Random(seed).shuffle(pool)
    return pool


def get_mask(path: Path, source: str, device):
    if source == "fake":
        return copypaste.fake_lung_mask()
    from source_code.common import lungseg
    return lungseg.segment_lungs(path, device=device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=851, help="pool size (851 = every lesion once)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--mask-source", choices=["seg", "fake"], default="seg")
    ap.add_argument("--left-upper-frac", type=float, default=0.5)
    ap.add_argument("--erode-px", type=int, default=6)
    ap.add_argument("--out", default=str(GEN_OUT))
    # v2 compositor (exp4_blend_v2 gate). Defaults reproduce the v1 pool exactly;
    # the measured winner is --blend normal --matte otsu --no-downscale.
    ap.add_argument("--blend", choices=["residual", "normal", "mixed"], default="residual")
    ap.add_argument("--matte", choices=["ellipse", "otsu", "dog"], default="ellipse")
    ap.add_argument("--signed", action="store_true",
                    help="residual only: keep the negative delta (real lesions are "
                         "darker at the core in 80.8%% of boxes)")
    ap.add_argument("--no-downscale", action="store_true",
                    help="skip lesions that don't fit rather than shrinking them")
    # Backlog D — lesion-level appearance augmentation. Off by default (v1/v2 paste
    # the crop unchanged). --lesion-aug turns on the bundle; the knobs tune each rung.
    ap.add_argument("--lesion-aug", action="store_true",
                    help="appearance-augment each crop (flip/rotate/rescale/contrast/"
                         "gamma) so pastes aren't pixel-identical to the donor")
    ap.add_argument("--rot-deg", type=float, default=20.0, help="rotation half-range (deg)")
    ap.add_argument("--scale-jitter", type=float, default=0.15, help="rescale half-range")
    ap.add_argument("--contrast-jitter", type=float, default=0.20, help="contrast half-range")
    ap.add_argument("--gamma-jitter", type=float, default=0.15, help="gamma half-range")
    ap.add_argument("--no-flip", action="store_true", help="disable the horizontal flip rung")
    ap.add_argument("--elastic", type=float, default=0.0, help="elastic strength (0 = off)")
    args = ap.parse_args()

    lesion_aug = dict(flip=not args.no_flip, rot_deg=args.rot_deg,
                      scale_jitter=args.scale_jitter, contrast_jitter=args.contrast_jitter,
                      gamma_jitter=args.gamma_jitter, elastic=args.elastic) \
        if args.lesion_aug else None

    bank = copypaste.build_lesion_bank()
    random.Random(args.seed + 1).shuffle(bank)      # deterministic lesion order
    L = len(bank)
    canvases = healthy_pool(args.seed + 2)
    place_rng = random.Random(args.seed + 3)

    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    print(f"lesion bank={L}, canvases={len(canvases)}, target n={args.n}, "
          f"mask={args.mask_source}")

    # Canvas-outer, deterministic + nested: canvas j → lesion bank[j % L], one
    # composite each. So 'first k' is a valid degree subset, and n>851 reuses each
    # lesion (into a new lung). A lesion too big for the safe region is downscaled.
    manifest, n_scaled = [], 0
    for j, cstem in enumerate(canvases):
        if len(manifest) >= args.n:
            break
        les = bank[j % L]
        if lesion_aug is not None:
            # keyed on the canvas index j → deterministic and nesting-stable (item i's
            # appearance is fixed regardless of the total --n), independent of skips.
            les = copypaste.augment_lesion(les, random.Random(args.seed * 1_000_000 + j),
                                           **lesion_aug)
        cpath = S.HEALTH_IMAGES / f"{cstem}.png"
        canvas = np.array(Image.open(cpath).convert("RGB"))
        mask = get_mask(cpath, args.mask_source, args.device)
        region = copypaste.placement_region(mask, args.left_upper_frac, args.erode_px)
        fit = copypaste.fit_placement(region, les, place_rng,
                                      allow_downscale=not args.no_downscale)
        if fit is None:
            continue                                  # region too small even downscaled (rare)
        center, (w, h), scale = fit
        resize_to = None if scale >= 0.999 else (w, h)
        comp, box = copypaste.paste(canvas, les, center, blend=args.blend,
                                    resize_to=resize_to, matte_method=args.matte,
                                    additive_only=not args.signed)
        idx = len(manifest)
        stem = f"syn{idx:05d}_{cstem}_{les.donor}"
        imgp = out / "images" / f"{stem}.png"
        lblp = out / "labels" / f"{stem}.txt"
        Image.fromarray(comp).save(imgp)
        lblp.write_text(copypaste.yolo_label_lines([(les.cls, box)]))
        manifest.append({"idx": idx, "image": str(imgp), "label": str(lblp),
                         "canvas": cstem, "donor": les.donor, "cls": les.cls,
                         "box": list(box), "scale": scale})
        n_scaled += scale < 0.999
        if idx % 100 == 0:
            print(f"  {idx}/{args.n} ...")
    print(f"  ({n_scaled} lesions downscaled to fit)")

    (out / "manifest.json").write_text(json.dumps(
        {"n": len(manifest), "seed": args.seed, "mask_source": args.mask_source,
         "bank_size": L, "left_upper_frac": args.left_upper_frac,
         "erode_px": args.erode_px, "blend": args.blend, "matte": args.matte,
         "signed": args.signed, "no_downscale": args.no_downscale,
         "lesion_aug": lesion_aug,
         "items": manifest}, indent=2))
    n_active = sum(m["cls"] == 0 for m in manifest)
    print(f"\ngenerated {len(manifest)} synthetic positives "
          f"({n_active} active, {len(manifest)-n_active} obsolete) → {out}")
    print(f"manifest → {out/'manifest.json'}")


if __name__ == "__main__":
    main()
