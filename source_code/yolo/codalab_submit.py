"""Format champion predictions on the 3,302 withheld test images for CodaLab.

Our mAP50 is on our OWN sealed split and is not comparable to any published
number. The official leaderboard (CodaLab #7916) is the only route to one, since
the test GT is genuinely withheld (all_test.json carries 0 annotations).

⛔ CHANNEL DEAD (verified 2026-07-26). CodaLab retired both servers end-2025,
   #7916 never migrated to CodaBench, and mmcheng.net/tb shows "Submissions have
   been disabled by admins". Kept ready in case it reopens.

Format, reverse-engineered from yun-liu/Tuberculosis (tools/test.py +
mmdet/datasets/coco.py) — not documented, so confirm on the Participate tab:
    bbox_result.json  COCO detection list; category_id 1=Active 2=Obsolete,
                      bbox xywh in 512-px float coords
    cls_result.txt    one line per image IN all_test.json ORDER, 3 softmax probs,
                      class index 2 = TB
⚠ Those are the names INSIDE THE ZIP; on-disk files keep --out-prefix so several
  candidates can coexist. A zip carrying the on-disk names would be rejected.
⚠ We have no classifier, so cls_result.txt is a detector-derived proxy
  (TB prob = max box score). Not a contribution — it exists to complete the bundle.
⚠ Keep boxes down to conf 0.001 with a high max_det, NOT the 0.25 screening
  threshold. AP integrates over confidence; a high floor discards the low-score
  boxes AP needs and depresses the number.
⚠ Expect BELOW our own 0.745-0.767. Ours is Active-only on 120 sealed positives;
  CodaLab is category-agnostic over 3,302 mostly-non-TB images, and a
  positives-only detector has no specificity gate, so its false positives count.

GPU rule: 3,302 images is a real inference pass — the USER runs it. Smoke with
--limit first.

    python source_code/yolo/codalab_submit.py \
        --weights results/exp6_vindr_mosaic_mixup_fznone_s2/ultralytics/weights/best.pt \
        --imgsz 512 --tta --out-prefix submission/champion_tta
    python source_code/yolo/codalab_submit.py --weights <best.pt> --limit 8 --device cpu
"""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from source_code.common import settings as S

# COCO category ids in all_test.json: 1=Active, 2=Obsolete(Latent). YOLO cls 0/1 → +1.
YOLO_TO_COCO_CAT = {0: 1, 1: 2}
DEFAULT_TEST_JSON = S.DATA_ROOT / "annotations" / "json" / "all_test.json"


def load_test_images(test_json: Path) -> list[dict]:
    d = json.loads(test_json.read_text())
    if d.get("annotations"):
        print(f"  note: {test_json.name} carries {len(d['annotations'])} annotations "
              f"(expected 0 for the withheld test set).")
    imgs = d["images"]
    print(f"  {len(imgs)} test images from {test_json.name}")
    return imgs


def resolve_path(file_name: str, imgs_root: Path) -> Path:
    """all_test.json file_name is like 'test/unknown_N.png' → imgs_root/test/...."""
    p = imgs_root / file_name
    if p.exists():
        return p
    alt = imgs_root / Path(file_name).name           # fall back to basename under test/
    if alt.exists():
        return alt
    raise SystemExit(f"HALT: test image not found: {file_name} (looked at {p})")


def run(args) -> None:
    from ultralytics import YOLO

    if not Path(args.weights).exists():
        raise SystemExit(f"weights not found: {args.weights}")
    imgs = load_test_images(Path(args.test_json))
    if args.limit:
        imgs = imgs[:args.limit]
        print(f"  --limit {args.limit} → smoke on {len(imgs)} images")

    model = YOLO(args.weights)
    det_results: list[dict] = []
    cls_rows: list[tuple[int, float]] = []           # (image_id, tb_score) in json order

    imgs_root = Path(args.imgs_root)
    paths = [resolve_path(im["file_name"], imgs_root) for im in imgs]

    print(f"  inferring (imgsz={args.imgsz}, conf={args.conf}, tta={args.tta}, "
          f"device={args.device or S.DEVICE}) …")
    # Stream in batches so 3,302 images don't blow memory.
    B = args.batch
    for start in range(0, len(paths), B):
        chunk = paths[start:start + B]
        preds = model.predict(source=[str(p) for p in chunk], imgsz=args.imgsz,
                              conf=args.conf, max_det=args.max_det, augment=args.tta,
                              device=args.device, verbose=False)
        for im, res in zip(imgs[start:start + B], preds):
            best_score = 0.0
            if res.boxes is not None and len(res.boxes):
                xyxy = res.boxes.xyxy.cpu().numpy()
                conf = res.boxes.conf.cpu().numpy()
                cls = res.boxes.cls.cpu().numpy().astype(int)
                for (x0, y0, x1, y1), sc, c in zip(xyxy, conf, cls):
                    det_results.append({
                        "image_id": int(im["id"]),
                        "category_id": YOLO_TO_COCO_CAT.get(int(c), 1),
                        "bbox": [round(float(x0), 2), round(float(y0), 2),
                                 round(float(x1 - x0), 2), round(float(y1 - y0), 2)],
                        "score": round(float(sc), 5),
                    })
                    best_score = max(best_score, float(sc))
            cls_rows.append((int(im["id"]), best_score))
        print(f"    {min(start + B, len(paths))}/{len(paths)}", end="\r")
    print()

    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    # on-disk name (prefixed, so candidates coexist) -> name INSIDE THE ZIP (what the
    # authors' README expects). Getting the zip names wrong is a rejected submission.
    bbox_json = out_prefix.with_name(out_prefix.name + ".bbox.json")
    bbox_json.write_text(json.dumps(det_results))
    print(f"  → {bbox_json}  ({len(det_results)} boxes over {len(imgs)} images)")

    files = [(bbox_json, "bbox_result.json")]
    if args.cls_txt:
        # DETECTOR-DERIVED PROXY: 3-col softmax-like row, class 2 = TB = max box score.
        # Split the remaining mass evenly across the two non-TB slots. This is a
        # placeholder so a full bundle exists — NOT a real classifier.
        cls_txt = out_prefix.with_name(out_prefix.name + "_cls.txt")
        with cls_txt.open("w") as f:
            for _id, s in cls_rows:
                nontb = (1.0 - s) / 2.0
                f.write(f"{nontb:.5f} {nontb:.5f} {s:.5f}\n")
        files.append((cls_txt, "cls_result.txt"))
        print(f"  → {cls_txt}  (PROXY classification — verify semantics on Participate tab)")

    zip_path = out_prefix.with_suffix(".zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for fp, arcname in files:
            z.write(fp, arcname=arcname)
    print(f"  → {zip_path}  (bundle to upload; entries: "
          f"{', '.join(a for _, a in files)})")
    print("\n⛔ NOTE: the #7916 submission channel is DEAD as of 2026-07-26 (no CodaBench "
          "mirror) — this bundle currently has nowhere to go. If a channel reopens: "
          "'Participate' tab → confirm expected filenames → upload the zip → record the "
          "returned AP50/AP next to SymFormer (70.4 / 30.0).")


def main() -> None:
    ap = argparse.ArgumentParser(description="Format champion preds on the 3,302 "
                                 "TBX11K test images for CodaLab #7916.")
    ap.add_argument("--weights", required=True, help="champion best.pt")
    ap.add_argument("--test-json", default=str(DEFAULT_TEST_JSON),
                    help="all_test.json (image list; GT withheld)")
    ap.add_argument("--imgs-root", default=str(S.IMGS_ROOT),
                    help="root holding the 'test/' folder (default data/TBX11K/imgs)")
    ap.add_argument("--imgsz", type=int, default=512)
    ap.add_argument("--conf", type=float, default=0.001,
                    help="LOW floor — AP integrates over confidence (do not use 0.25)")
    ap.add_argument("--max-det", type=int, default=100)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--tta", action="store_true", help="test-time augmentation (augment=True)")
    ap.add_argument("--cls-txt", action="store_true",
                    help="also emit the detector-derived classification PROXY txt")
    ap.add_argument("--device", default=None, help="cpu | 0 (default = settings.DEVICE)")
    ap.add_argument("--limit", type=int, default=0, help="smoke on first N images")
    ap.add_argument("--out-prefix", default="submission/champion",
                    help="output path prefix (writes <prefix>.bbox.json, <prefix>_cls.txt, "
                         "<prefix>.zip; the ZIP entries use the official "
                         "bbox_result.json / cls_result.txt names)")
    args = ap.parse_args()
    run(args)


if __name__ == "__main__":
    main()
