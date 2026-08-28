"""crop_fuse.py — turn a single-class pred cache into a 2-class one, softly.

WHAT IT DOES
    Reads a `retinanet_sc_*` pred cache (all boxes class 0 = "lesion"), classifies
    each box's padded crop with the stage-3 Active/Obsolete model, and writes a NEW
    cache where every box appears TWICE:

        (Active,   s * P(Active   | crop))
        (Obsolete, s * P(Obsolete | crop))

    where `s` is the detector's own score. The ground truth is restored to its true
    2 classes, so the output scores directly on the Active board (142 boxes) and the
    Obsolete board (37) via ap_from_per_image.

🔑🔑 WHY SOFT AND NOT ARGMAX. AP is an area under a precision-recall curve, i.e. it
    integrates over confidence. A hard label puts every box in exactly one class, so
    Obsolete AP is **0.000** whenever the argmax is never Obsolete — which is exactly
    what all-Active inheritance scores today. Emitting both scores makes Obsolete AP
    non-zero for any classifier better than chance and lets it degrade gracefully.
    It also fixes mixed images, which per-IMAGE label inheritance gets wrong by
    construction (5 sealed images, 11 boxes).

⚠ The detector's box is passed through UNCHANGED. Only the classifier's INPUT is the
  padded crop (source_code/common/crops.py) — padding the scored box would inflate IoU
  against ground truth and silently move the detection metric.

⚠ Positional alignment: pred caches store {group, gts, preds} and no image id, so
  entry i must be items[i] from splits.blackbox(). That is VERIFIED box-for-box by
  oracle_labels.assert_aligned before anything is classified — a silent misalignment
  would classify each box against the wrong image and still produce plausible AP.

This is a GPU pass (12,100 boxes on the sealed 361 at 100 preds/img). Once cached,
every later re-analysis is free CPU, same as ap_compare.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "conclusion"))

from source_code.common import crops, settings as S, splits
from source_code.torchvision import tv_detect as T

import oracle_labels as OL

ACTIVE, OBSOLETE = 0, 1
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_classifier(best_pt: pathlib.Path, device):
    import torch
    import torchvision
    ck = torch.load(best_pt, map_location="cpu", weights_only=False)
    m = torchvision.models.resnet50()
    m.fc = torch.nn.Linear(m.fc.in_features, 2)
    m.load_state_dict(ck["state_dict"])
    m.eval().to(device)
    cfg = {"size": ck.get("size", 224), "pad_px": ck.get("pad_px", crops.PAD_PX),
           "pad_frac": ck.get("pad_frac", crops.PAD_FRAC)}
    print(f"[cls] {best_pt} loaded  (size={cfg['size']}, "
          f"pad=max({cfg['pad_px']}px, {cfg['pad_frac']}*side))")
    return m, cfg


def p_obsolete(model, cfg, img: np.ndarray, boxes, device, batch: int) -> np.ndarray:
    """P(Obsolete) for every box in one image. Crops share the decoded image."""
    import torch
    if not boxes:
        return np.zeros(0, dtype=np.float32)
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    out = []
    with torch.no_grad():
        for i in range(0, len(boxes), batch):
            xs = []
            for b in boxes[i:i + batch]:
                patch = crops.crop_array(img, b, cfg["pad_px"], cfg["pad_frac"])
                t = torch.from_numpy(np.ascontiguousarray(patch))
                t = t.permute(2, 0, 1).float() / 255.0
                t = torch.nn.functional.interpolate(
                    t[None], size=(cfg["size"], cfg["size"]),
                    mode="bilinear", align_corners=False)[0]
                xs.append((t - mean) / std)
            logit = model(torch.stack(xs).to(device))
            out.append(torch.softmax(logit, 1)[:, OBSOLETE].cpu().numpy())
    return np.concatenate(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preds", required=True, help="single-class pred cache json")
    ap.add_argument("--classifier", required=True, help="crop_classifier best.pt")
    ap.add_argument("--out", default=None, help="output cache (default: <preds>_2cls.json)")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--max-det", type=int, default=None,
                    help="classify only the top-k boxes per image (cost control); "
                         "the rest are DROPPED, so state the cap when quoting AP")
    ap.add_argument("--scope", choices=["blackbox", "val"], default="blackbox",
                    help="which split the pred cache covers. 'val' exists so the "
                         "fusion temperature can be selected WITHOUT touching the "
                         "sealed test set — val's job is selection.")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    import torch
    from torchvision.io import ImageReadMode, read_image

    dev = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    per_image = T.load_per_image(args.preds)
    T.assert_gt_merge_consistent(per_image, pathlib.Path(args.preds).stem)

    split = splits.build_or_load()
    if args.scope == "val":
        items = [(splits.tb_image_path(s), splits.label_path(s), "tb")
                 for s in split["val_ids"]]
    else:
        items = splits.blackbox(split)
    true_gt = OL.true_gt_by_position(items)
    OL.assert_aligned(per_image, true_gt, pathlib.Path(args.preds).stem)
    print(f"[align] verified box-for-box against {len(items)} {args.scope} items")

    model, cfg = load_classifier(pathlib.Path(args.classifier), dev)
    out, t0, n_box = [], time.time(), 0
    for im, gt, (img_path, _lp, _g) in zip(per_image, true_gt, items):
        preds = sorted(im["preds"], key=lambda p: -p[1])
        if args.max_det:
            preds = preds[:args.max_det]
        boxes = [b for _c, _s, b in preds]
        if boxes:
            img = read_image(str(img_path), ImageReadMode.RGB).permute(1, 2, 0).numpy()
            po = p_obsolete(model, cfg, img, boxes, dev, args.batch)
        else:
            po = np.zeros(0)
        n_box += len(boxes)
        fused = []
        for (_c, s, b), p in zip(preds, po):
            fused.append((ACTIVE, float(s * (1.0 - p)), b))
            fused.append((OBSOLETE, float(s * p), b))
        out.append({"group": im["group"], "gts": gt,
                    "preds": sorted(fused, key=lambda p: -p[1])})

    dst = pathlib.Path(args.out or str(args.preds).replace(".json", "_2cls.json"))
    T.dump_per_image(out, dst)
    print(f"[fuse] {n_box} boxes classified in {time.time() - t0:.1f}s → {dst}")

    det = T.ap_from_per_image(out)
    print(f"\n── 2-class AP after soft fusion "
          f"(Active {sum(1 for g in true_gt for c, _ in g if c == ACTIVE)} boxes, "
          f"Obsolete {sum(1 for g in true_gt for c, _ in g if c == OBSOLETE)})\n")
    for k in ("active", "obsolete", "overall"):
        d = det[k]
        print(f"  {k:9s} mAP50={d['mAP50']:.3f} mAP50-95={d['mAP50_95']:.3f} "
              f"P={d['precision']:.3f} R={d['recall']:.3f}")
    dst.with_suffix(".metrics.json").write_text(json.dumps(
        {"preds": str(args.preds), "classifier": str(args.classifier),
         "max_det": args.max_det, "n_boxes": n_box, "detection": det}, indent=2))


if __name__ == "__main__":
    main()
