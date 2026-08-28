"""
probe_champion.py — does the LOCKED champion already fire on our synthetic lesions?

A sanity check BEFORE training on the composites. Runs the best_512 detector
(VinDr + mosaic_mixup + full FT @512 — the 0.745 champion) over each exp2 composite
AND its CLEAN source healthy canvas. The clean-vs-composite pairing is the point:
if the clean healthy lung fires nothing and the composite fires a box ON the pasted
lesion, the synthetic positive carries real TB signal (not a paste artifact). It
also gives a "recall on synthetic" baseline the trained model should beat.

Inference-only — the USER runs it (GPU rule). `--dry-run` skips the model (renders
GT-only overlays) for a plumbing check without inference.

    python cp_exp/probe_champion.py                 # seed-0 champion, residual composites
    python cp_exp/probe_champion.py --seed 1 --blend mixed
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

from source_code.common import settings as S
from source_code.yolo import train_eval

RESULTS = S.REPO_ROOT / "cp_exp" / "results"
CHAMP_TMPL = "results/exp6_vindr_mosaic_mixup_fznone_s{seed}/ultralytics/weights/best.pt"
IMG = 512


def iou(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def predict_boxes(model, path: Path) -> list[list]:
    """[x1,y1,x2,y2,conf,cls] for all boxes (conf>=RECALL_CEILING_CONF), conf-desc."""
    res = model.predict(str(path), imgsz=IMG, device=S.DEVICE,
                        conf=S.RECALL_CEILING_CONF, verbose=False)[0]
    out = []
    if res.boxes is not None and len(res.boxes):
        xyxy = res.boxes.xyxy.cpu().numpy()
        cf = res.boxes.conf.cpu().numpy()
        cl = res.boxes.cls.cpu().numpy().astype(int)
        for (x1, y1, x2, y2), c, k in zip(xyxy, cf, cl):
            out.append([float(x1), float(y1), float(x2), float(y2), float(c), int(k)])
    out.sort(key=lambda b: -b[4])
    return out


def _panel(ax, gray, preds, gt=None, conf_show=0.10, title=""):
    ax.imshow(gray, cmap="gray")
    if gt is not None:
        x1, y1, x2, y2 = gt
        ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False,
                               edgecolor="lime", lw=1.8, linestyle="--"))
    for b in preds:
        if b[4] < conf_show:
            continue
        x1, y1, x2, y2 = b[:4]
        ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False,
                               edgecolor="deepskyblue", lw=1.4))
        ax.text(x1, max(6, y1 - 2), f"{S.CLASS_NAMES[b[5]][:3]} {b[4]:.2f}",
                color="deepskyblue", fontsize=6, va="bottom")
    ax.set_title(title, fontsize=7)
    ax.axis("off")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp2-dir", default=str(RESULTS / "exp2_compositor"))
    ap.add_argument("--blend", default="residual", help="which composite set (residual/mixed)")
    ap.add_argument("--seed", type=int, default=0, help="champion seed (0/1/2)")
    ap.add_argument("--weights", default=None, help="override champion weights path")
    ap.add_argument("--iou-hit", type=float, default=0.2, help="min IoU(pred,GT) to count a lesion hit")
    ap.add_argument("--conf-show", type=float, default=0.10, help="min conf to draw a box")
    ap.add_argument("--dry-run", action="store_true", help="skip inference (plumbing only)")
    args = ap.parse_args()

    exp2 = Path(args.exp2_dir)
    made = json.loads((exp2 / "summary.json").read_text())["made"]
    weights = Path(args.weights) if args.weights else S.REPO_ROOT / CHAMP_TMPL.format(seed=args.seed)
    if not args.dry_run and not weights.exists():
        raise SystemExit(f"[probe] champion weights missing: {weights}")

    out = RESULTS / (f"probe_champion_s{args.seed}" + ("_dry" if args.dry_run else ""))
    (out / "pairs").mkdir(parents=True, exist_ok=True)

    model = None if args.dry_run else train_eval.load_best(weights)
    confs = S.CONF_THRESHOLDS  # e.g. [0.10, 0.25, 0.50]

    rows, panels = [], []
    for m in made:
        syn, canvas, gt = m["synth"], m["canvas"], list(map(float, m["box"]))
        comp_path = exp2 / "images" / args.blend / f"{syn}.png"
        clean_path = S.HEALTH_IMAGES / f"{canvas}.png"
        if not comp_path.exists():
            print(f"  [skip] missing {comp_path}")
            continue

        pc = [] if args.dry_run else predict_boxes(model, comp_path)
        pk = [] if args.dry_run else predict_boxes(model, clean_path)

        # best detector box overlapping the pasted GT lesion
        on_les = [(iou(b, gt), b) for b in pc if iou(b, gt) >= args.iou_hit]
        on_les.sort(key=lambda t: -t[1][4])
        best = on_les[0][1] if on_les else None
        row = {
            "synth": syn, "gt_cls": m["cls"],
            "lesion_max_conf": round(best[4], 4) if best else 0.0,
            "lesion_pred_cls": (int(best[5]) if best else None),
            "lesion_iou": round(on_les[0][0], 3) if on_les else 0.0,
            "hit_at": {f"{c:.2f}": bool(best and best[4] >= c) for c in confs},
            "clean_boxes_at25": sum(1 for b in pk if b[4] >= 0.25),
            "comp_boxes_at25": sum(1 for b in pc if b[4] >= 0.25),
        }
        rows.append(row)

        cg = np.array(Image.open(comp_path).convert("L"))
        kg = np.array(Image.open(clean_path).convert("L"))
        fig, axs = plt.subplots(1, 2, figsize=(8, 4.2))
        _panel(axs[0], kg, pk, conf_show=args.conf_show, title=f"{canvas} CLEAN (pred)")
        _panel(axs[1], cg, pc, gt=gt, conf_show=args.conf_show,
               title=f"{syn} COMPOSITE (green=pasted, blue=pred)")
        fig.tight_layout()
        fig.savefig(out / "pairs" / f"{syn}.png", dpi=110)
        plt.close(fig)
        panels.append((syn, cg, pc, gt))

    # montage of composites with GT + predictions
    if panels:
        cols = 4
        nrow = max(1, (len(panels) + cols - 1) // cols)
        fig, axes = plt.subplots(nrow, cols, figsize=(cols * 3, nrow * 3.2))
        axes = np.array(axes).reshape(-1)
        for ax in axes:
            ax.axis("off")
        for ax, (syn, cg, pc, gt) in zip(axes, panels):
            _panel(ax, cg, pc, gt=gt, conf_show=args.conf_show, title=syn)
        fig.suptitle(f"champion s{args.seed} on {args.blend} composites "
                     f"(green=pasted GT, blue=pred)", fontsize=10)
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig(out / "montage.png", dpi=110)
        plt.close(fig)

    # aggregate
    agg = {}
    if rows and not args.dry_run:
        n = len(rows)
        for c in confs:
            k = f"{c:.2f}"
            agg[k] = {
                "lesion_detect_rate": round(sum(r["hit_at"][k] for r in rows) / n, 3),
                "n_hits": sum(r["hit_at"][k] for r in rows),
            }
        cls_ok = [r for r in rows if r["lesion_pred_cls"] is not None]
        agg["class_agreement_of_hits"] = (
            round(sum(r["lesion_pred_cls"] == r["gt_cls"] for r in cls_ok) / len(cls_ok), 3)
            if cls_ok else None)
        agg["mean_clean_false_boxes@25"] = round(sum(r["clean_boxes_at25"] for r in rows) / n, 2)
    (out / "summary.json").write_text(json.dumps(
        {"weights": str(weights), "seed": args.seed, "blend": args.blend,
         "n": len(rows), "iou_hit": args.iou_hit, "dry_run": args.dry_run,
         "aggregate": agg, "per_image": rows}, indent=2))

    print(f"\nprobed {len(rows)} composites → {out}")
    if agg:
        for c in confs:
            k = f"{c:.2f}"
            print(f"  champion fires on pasted lesion @conf≥{k}: "
                  f"{agg[k]['n_hits']}/{len(rows)}  ({agg[k]['lesion_detect_rate']})")
        print(f"  class agreement of hits: {agg['class_agreement_of_hits']}")
        print(f"  mean false boxes on CLEAN canvas @0.25: {agg['mean_clean_false_boxes@25']}")
    print(f"  eyeball {out/'montage.png'} and {out/'pairs'}/*.png")


if __name__ == "__main__":
    main()
