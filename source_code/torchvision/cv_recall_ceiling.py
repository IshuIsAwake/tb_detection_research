"""
cv_recall_ceiling.py — does the CXR-pretrained chain FIND more lesions, or is it
just less confident?

The CV closed the init axis on mAP50 (all three inits within the ±0.025 bar). But
mAP50 is a P-R AUC and this detector's objective is RECALL, and on recall the CV
ordering INVERTS and becomes consistent:

    byolvindr - cocoinit   +0.0551 +/- 0.0284   5/5 folds
    cocovindr - cocoinit   +0.0276 +/- 0.0223   5/5 folds

⚠ That recall is read at each run's own **max-F1 operating point**, and byolvindr
also has the lowest precision (0.763 vs cocoinit's 0.843). A less-confident model
gets more recall and less precision at its own best-F1 point **without finding a
single extra lesion** — which would also explain the flat conf-integrated mAP50.
So the max-F1 recall CANNOT separate "finds more" from "is less confident".

`recall_ceiling` can: the fraction of GT boxes covered by ANY prediction at
IoU>=0.5 with **confidence ignored entirely**. Calibration cannot move it. Read
against a per-image box budget it answers the deployable question directly — if a
radiologist will look at 5 boxes per image, how many lesions does each init put in
front of them?

Pooled over the 5 rotating folds this covers **all 799 positives** (~1,260 boxes),
where the sealed split offers 121 images / 179 boxes.

⚠ Scope: fold test sets are positives-only, so there are no false-alarm or
screening rows here by construction — those exist only on the sealed 360. These
numbers are NOT comparable to sealed-360 or to the old 142-box Active board.

Inference runs once per (config, fold) and is cached, so every re-analysis
afterwards is free CPU:

    python source_code/torchvision/cv_recall_ceiling.py                  # 15 passes, GPU
    python source_code/torchvision/cv_recall_ceiling.py --from-cache     # re-analyse, no GPU
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from source_code.common import kfold, settings as S
from source_code.torchvision import tv_detect as T  # noqa: E402

R = S.RESULTS_ROOT
CONFIGS = ("cocoinit", "cocovindr", "byolvindr")
BUDGETS = (1, 2, 3, 5, 10, 20, None)      # None = uncapped


def budget_label(b: int | None) -> str:
    return "all" if b is None else f"top-{b}"


def main() -> None:
    ap = argparse.ArgumentParser(description="Recall ceiling over the rotating CV folds.")
    ap.add_argument("--configs", nargs="*", default=list(CONFIGS))
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--inner-val-frac", type=float, default=0.15,
                    help="must match the training runs (recorded as dataset.kfold.inner_val_frac)")
    ap.add_argument("--imgsz", type=int, default=512)
    ap.add_argument("--device", default=None)
    ap.add_argument("--from-cache", action="store_true",
                    help="skip inference, re-analyse cached preds (no GPU)")
    ap.add_argument("--name", default="cv_recall_ceiling")
    args = ap.parse_args()

    out_dir = R / args.name
    cache_dir = out_dir / "preds"
    out_dir.mkdir(parents=True, exist_ok=True)
    folds_data = kfold.build_or_load_folds(args.k, S.SEED)

    print(f"\n████ {args.name} — recall ceiling, {args.k} rotating folds, "
          f"confidence IGNORED ████\n")

    pooled: dict[str, list] = {}
    for cfg in args.configs:
        per_fold = []
        for f in range(args.k):
            run = R / f"retinanet_cv_{cfg}_fold{f}"
            cache = cache_dir / f"{cfg}_fold{f}.json"
            if args.from_cache or cache.exists():
                if not cache.exists():
                    print(f"  {cfg}_fold{f:<2} SKIP — no cache at {cache}")
                    continue
                pi = T.load_per_image(cache)
                print(f"  {cfg}_fold{f:<2} loaded {len(pi):3d} images from cache")
            else:
                w = run / "best.pt"
                if not w.exists():
                    print(f"  {cfg}_fold{f:<2} SKIP — no weights at {w}")
                    continue
                part = kfold.fold_partition(folds_data, f,
                                            inner_val_frac=args.inner_val_frac,
                                            seed=S.SEED, smoke=S.SMOKE)
                _, items = kfold.fold_eval_inputs(part)
                t0 = time.time()
                pi = T.per_image_for("retinanet", str(w), items, args.imgsz, args.device)
                T.dump_per_image(pi, cache)
                print(f"  {cfg}_fold{f:<2} {len(items):3d} imgs in {time.time()-t0:5.1f}s  "
                      f"→ {T.avg_preds(pi):6.2f} preds/img  (cached)")
            per_fold.append(pi)
        if per_fold:
            # Folds are disjoint, so concatenating them is exactly "every positive
            # scored once by the model that never trained on it".
            pooled[cfg] = [im for pi in per_fold for im in pi]

    if not pooled:
        sys.exit("nothing scored — run without --from-cache first")

    print(f"\n── Recall ceiling: fraction of GT lesion boxes covered by ANY prediction "
          f"at IoU≥0.5 ──\n")
    hdr = f"  {'config':<12}{'images':>8}{'boxes':>8}" + "".join(
        f"{budget_label(b):>9}" for b in BUDGETS)
    print(hdr)
    table = {}
    for cfg, pi in pooled.items():
        n_boxes = sum(len(im["gts"]) for im in pi)
        row = {}
        for b in BUDGETS:
            row[budget_label(b)] = T.recall_ceiling(T.cap_per_image(pi, b), cls=0)
        table[cfg] = {"n_images": len(pi), "n_boxes": n_boxes, "ceiling": row}
        print(f"  {cfg:<12}{len(pi):>8}{n_boxes:>8}"
              + "".join(f"{row[budget_label(b)]:>9.3f}" for b in BUDGETS))

    base = args.configs[0]
    if base in table and len(table) > 1:
        print(f"\n  Δ vs {base} (positive = finds more lesions at the same budget):")
        for cfg in table:
            if cfg == base:
                continue
            d = {k: round(table[cfg]["ceiling"][k] - table[base]["ceiling"][k], 4)
                 for k in table[cfg]["ceiling"]}
            print(f"    {cfg:<12}" + "".join(f"{d[budget_label(b)]:>+9.3f}" for b in BUDGETS))

    (out_dir / "recall_ceiling.json").write_text(json.dumps({
        "k": args.k, "budgets": [budget_label(b) for b in BUDGETS],
        "scope": "rotating CV folds pooled — all 799 positives, positives-only",
        "results": table,
        "caveats": [
            "confidence is ignored, so this is immune to calibration — unlike the "
            "max-F1 recall in each run's metrics.json",
            "positives-only: no false-alarm or screening rows exist here",
            "NOT comparable to sealed-360 numbers or the 142-box Active board",
        ],
    }, indent=2))
    print(f"\n→ {out_dir / 'recall_ceiling.json'}")
    print("\nRead: if the ceilings converge, the recall gap was CALIBRATION (the max-F1\n"
          "point moved, not the detections). If byolvindr stays above at small budgets,\n"
          "the CXR chain genuinely finds lesions the COCO-only init misses.")


if __name__ == "__main__":
    main()
