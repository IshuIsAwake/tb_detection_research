"""
exp12_pseudolabel.py — Semi-supervised self-training: mine pseudo-positives from
                       the UNLABELLED TBX11K test pool, add to training, vs 0.745.

WHY
    Same thesis as exp11 (exploit real unlabelled in-domain data — the one lever
    that adds real information, which generative synthesis can't; copy-paste closed,
    diffusion ≤ duplicate-real). exp11 uses the unlabelled images for SSL PRETRAIN;
    exp12 uses them directly: run the champion over the 3,302 unlabelled `imgs/test/`
    X-rays (the challenge test set — GT withheld, but ~366 are real TB), keep only
    HIGH-CONFIDENCE boxes as pseudo-labels, and add those images as synthetic
    POSITIVES to training. This is the cheap, no-new-deps first result.

    Source = `test/` by design: those images plausibly contain REAL TB, so a
    confident champion box recovers a real lesion. We do NOT pseudo-label healthy
    images (a box there is a hallucination — injecting label noise), though --source
    can override for ablation.

THE MANDATORY CONTROL (from the notes: never claim a synthetic/extra-data win
    without a count-matched control)
    Adding K pseudo-images also just adds K more gradient steps on positives. The
    honest question is whether the PSEUDO-LABELS carry information beyond that. So
    --control duplicate adds K DUPLICATED real train positives instead (same count,
    zero new information). A pseudo win only counts if it beats BOTH the champion
    (0.745) AND the count-matched duplicate-real arm, by > the ±0.025 exp5 bar.

LEAKAGE-SAFE by construction: `test/` is outside the frozen split entirely; if
    --source adds sick/health, the reserved 240 blackbox negatives are excluded.
    val/test are never touched (synthetic_items → TRAIN only, exp5 seam).

USAGE
    # 1. GEN pool (champion inference over 3,302 test imgs → USER runs on GPU):
    python source_code/yolo/exp12_pseudolabel.py --gen \
        --weights results/exp6_vindr_mosaic_mixup_fznone_s0/ultralytics/weights/best.pt \
        --gate 0.5
    # 2. TRAIN real + first-k pseudo (3 seeds) vs the duplicate-real control:
    for s in 0 1 2; do SEED=$s python source_code/yolo/exp12_pseudolabel.py --k 300; done
    for s in 0 1 2; do SEED=$s python source_code/yolo/exp12_pseudolabel.py --k 300 --control duplicate; done
    python source_code/yolo/exp12_pseudolabel.py --aggregate --k 300
    # plumbing (CPU): TB_SMOKE=1 python source_code/yolo/exp12_pseudolabel.py --gen --weights <best.pt> --limit 8 --device cpu
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from source_code.common import aug as AUG, metrics, settings as S, splits
from source_code.yolo import train_eval
from source_code.common.inventory import inventory_or_halt

POOL_DIR = S.GEN_ROOT / "pseudo"
MANIFEST = POOL_DIR / "manifest.json"
CHAMPION_REF = 0.745                      # VinDr + mosaic_mixup full-FT @512 (exp6)
# The champion recipe's init — pseudo/control train on top of it, holding the
# recipe fixed so the ONLY change is the added images.
VINDR_WEIGHTS = S.REPO_ROOT / "weights" / "pretrain" / "vindr_supervised_best.pt"


def environment() -> dict:
    info = {"timestamp": datetime.now(timezone.utc).isoformat()}
    try:
        import ultralytics, torch
        info["ultralytics"] = ultralytics.__version__
        info["torch"] = torch.__version__
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except Exception:
        pass
    return info


# ── source pools (leakage-safe) ───────────────────────────────────────────────
def source_images(source: str) -> list[Path]:
    if source == "test":
        root = S.IMGS_ROOT / "test"
        return S.list_images(root)
    # sick/health: exclude the 240 reserved blackbox negatives.
    split = splits.build_or_load()
    reserved = set(split["blackbox_negative_ids"]["sick"]) \
        | set(split["blackbox_negative_ids"]["healthy"])
    root = {"sick": S.SICK_IMAGES, "health": S.HEALTH_IMAGES}[source]
    return [p for p in S.list_images(root) if p.stem not in reserved]


# ── GEN: champion inference → high-conf pseudo-labels ─────────────────────────
def gen(args) -> None:
    from ultralytics import YOLO
    if not Path(args.weights).exists():
        raise SystemExit(f"champion weights not found: {args.weights}")

    imgs = source_images(args.source)
    if S.SMOKE or args.limit:
        imgs = imgs[:(args.limit or 8)]
    print(f"══ GEN pseudo-labels: {len(imgs)} '{args.source}' images, "
          f"champion={Path(args.weights).name}, gate={args.gate} ══")

    if POOL_DIR.exists():
        import shutil
        shutil.rmtree(POOL_DIR)
    (POOL_DIR / "images").mkdir(parents=True, exist_ok=True)
    (POOL_DIR / "labels").mkdir(parents=True, exist_ok=True)

    model = YOLO(args.weights)
    manifest, kept, n_box = [], 0, 0
    B = args.batch
    for start in range(0, len(imgs), B):
        chunk = imgs[start:start + B]
        preds = model.predict(source=[str(p) for p in chunk], imgsz=args.imgsz,
                              conf=args.gate, max_det=args.max_det, augment=args.tta,
                              device=args.device, verbose=False)
        for src_path, res in zip(chunk, preds):
            if res.boxes is None or len(res.boxes) == 0:
                continue
            xywhn = res.boxes.xywhn.cpu().numpy()
            cls = res.boxes.cls.cpu().numpy().astype(int)
            conf = res.boxes.conf.cpu().numpy()
            lines = [f"{int(c)} {x:.6f} {y:.6f} {w:.6f} {h:.6f}"
                     for (x, y, w, h), c in zip(xywhn, cls)]
            stem = f"pseudo_{src_path.stem}"
            img_link = POOL_DIR / "images" / f"{stem}.png"
            if img_link.exists() or img_link.is_symlink():
                img_link.unlink()
            img_link.symlink_to(src_path.resolve())
            lbl = POOL_DIR / "labels" / f"{stem}.txt"
            lbl.write_text("\n".join(lines) + "\n")
            manifest.append({"stem": stem, "image": str(img_link), "label": str(lbl),
                             "n_boxes": len(lines), "max_score": round(float(conf.max()), 4),
                             "src": src_path.name})
            kept += 1; n_box += len(lines)
        print(f"    {min(start + B, len(imgs))}/{len(imgs)}  kept={kept}", end="\r")
    print()

    # Rank by confidence so --k takes the most reliable pseudo-positives first.
    manifest.sort(key=lambda m: m["max_score"], reverse=True)
    MANIFEST.write_text(json.dumps(
        {"source": args.source, "gate": args.gate, "weights": args.weights,
         "n_kept": kept, "n_boxes": n_box, "environment": environment(),
         "items": manifest}, indent=2))
    print(f"  kept {kept} pseudo-positives ({n_box} boxes) → {MANIFEST}")
    print(f"  next: SEED=0 python {Path(__file__).name} --k {min(kept, 300)}")


# ── build synthetic_items for train (pseudo OR duplicate-real control) ────────
def pseudo_items(k: int) -> list[tuple[Path, Path]]:
    if not MANIFEST.exists():
        raise SystemExit(f"no pseudo pool — run --gen first ({MANIFEST} missing).")
    items = json.loads(MANIFEST.read_text())["items"][:k]
    return [(Path(it["image"]), Path(it["label"])) for it in items]


def duplicate_items(k: int, seed: int) -> list[tuple[Path, Path]]:
    """Count-matched control: k DUPLICATED real train positives (with replacement).
    Same image count as the pseudo arm, zero new information."""
    split = splits.build_or_load()
    train_ids = list(split["train_ids"])
    rng = random.Random(seed + 777)
    ctrl_dir = S.GEN_ROOT / "pseudo_dupctrl"
    if ctrl_dir.exists():
        import shutil
        shutil.rmtree(ctrl_dir)
    (ctrl_dir / "images").mkdir(parents=True, exist_ok=True)
    (ctrl_dir / "labels").mkdir(parents=True, exist_ok=True)
    out = []
    for i in range(k):
        stem = rng.choice(train_ids)
        dup = f"dup_{i:05d}_{stem}"
        img_link = ctrl_dir / "images" / f"{dup}.png"
        lbl_link = ctrl_dir / "labels" / f"{dup}.txt"
        for link, src in ((img_link, splits.tb_image_path(stem)),
                          (lbl_link, splits.label_path(stem))):
            if link.exists() or link.is_symlink():
                link.unlink()
            link.symlink_to(src.resolve())
        out.append((img_link, lbl_link))
    return out


def run_cell(args) -> None:
    seed = S.SEED
    arm = "dupreal" if args.control == "duplicate" else "pseudo"
    tag = args.name or f"exp12_{arm}_k{args.k}_s{seed}"

    if args.control == "duplicate":
        syn = duplicate_items(args.k, seed)
    else:
        syn = pseudo_items(args.k)
    if S.SMOKE:
        syn = syn[:S.SMOKE_SUBSET]

    print(f"\n████ {tag}  (arm={arm}, k={len(syn)}, aug=mosaic_mixup, imgsz={args.imgsz}, "
          f"batch={args.batch}, epochs={args.epochs}, seed={seed}, smoke={S.SMOKE}) ████")

    inv = inventory_or_halt()
    split = splits.build_or_load()
    data_yaml = splits.materialise(synthetic_items=syn, smoke=S.SMOKE)
    print(f"  train = {split['counts']['train_positives']} real + {len(syn)} {arm} · "
          f"data.yaml → {data_yaml}\n")

    out_dir = S.RESULTS_ROOT / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    init = args.model or str(VINDR_WEIGHTS)          # champion recipe = VinDr init
    if not Path(init).exists():
        raise SystemExit(f"champion init not found: {init} (expected the VinDr pretrain)")
    print(f"  init = {Path(init).name}")
    tr = train_eval.train(data_yaml, args.imgsz, project=out_dir, name="ultralytics",
                          model=init, epochs=args.epochs, batch=args.batch,
                          device=args.device, aug_level="mosaic_mixup",
                          freeze=None, patience=args.patience, workers=args.workers)
    print(f"  best.pt → {tr['best_pt']}  ({tr['train_sec']}s)\n")

    yolo = train_eval.load_best(tr["best_pt"])
    items = splits.blackbox(split)
    t0 = time.time()
    metric_block = metrics.evaluate(yolo, args.imgsz, split, items)
    report = {
        "experiment": tag,
        "config": {**tr["resolved"], "imgsz": args.imgsz, "seed": seed, "arm": arm,
                   "k": len(syn), "aug_kwargs": AUG.AUG_LEVELS["mosaic_mixup"],
                   "conf_thresholds": S.CONF_THRESHOLDS},
        "dataset": {"splits_file": str(S.SPLITS_JSON), "split_seed": split["seed"],
                    "train_positives": split["counts"]["train_positives"],
                    "synthetic_added": len(syn),
                    "blackbox": {"tb": split["counts"]["test_positives"],
                                 "sick_non_tb": split["counts"]["blackbox_sick"],
                                 "healthy": split["counts"]["blackbox_healthy"]},
                    "box_counts": {"active": inv["box_counts"]["ActiveTuberculosis"],
                                   "obsolete": inv["box_counts"]["ObsoletePulmonaryTuberculosis"]}},
        "environment": environment(),
        "metrics": metric_block,
        "timing": {"train_sec": tr["train_sec"], "eval_sec": round(time.time() - t0, 1)},
        "artifacts": {"weights": str(tr["best_pt"])},
    }
    metrics.save_confusion_png(metric_block["confusion_matrix"],
                               out_dir / "confusion_matrix_test.png")
    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2))
    (out_dir / "summary.txt").write_text(metrics.summary_text(report))
    print(f"\n→ {out_dir}/summary.txt\n")
    print((out_dir / "summary.txt").read_text())


def aggregate(args) -> None:
    seeds = [0, 1, 2]
    rows = {}
    for arm in ("pseudo", "dupreal"):
        vals = []
        for s in seeds:
            p = S.RESULTS_ROOT / f"exp12_{arm}_k{args.k}_s{s}" / "metrics.json"
            if p.exists():
                vals.append(json.loads(p.read_text())["metrics"]["detection"]["active"]["mAP50"])
        rows[arm] = vals
    import statistics
    lines = [f"# exp12 — pseudo-label (k={args.k}) vs duplicate-real control vs champion",
             f"# champion (VinDr+mosaic_mixup, no extra) = {CHAMPION_REF:.3f}   "
             f"(±0.025 = tie, exp5 bar)", ""]
    for arm, label in (("pseudo", "pseudo-label (test/)"),
                       ("dupreal", "duplicate-real CONTROL")):
        v = rows[arm]
        if not v:
            lines.append(f"  {label:<26} (no seeds yet)"); continue
        mu = sum(v) / len(v); sd = statistics.pstdev(v) if len(v) > 1 else 0.0
        lines.append(f"  {label:<26}{mu:.3f} ± {sd:.3f}  ({len(v)} seeds: "
                     f"{', '.join(f'{x:.3f}' for x in v)})  vs champ {mu - CHAMPION_REF:+.3f}")
    if rows["pseudo"] and rows["dupreal"]:
        dp = sum(rows["pseudo"]) / len(rows["pseudo"])
        dd = sum(rows["dupreal"]) / len(rows["dupreal"])
        lines += ["", f"  pseudo − duplicate-real = {dp - dd:+.3f}  "
                  f"(a pseudo WIN needs this > +0.025 AND pseudo > champion)"]
    text = "\n".join(lines) + "\n"
    out_dir = S.RESULTS_ROOT / f"exp12_pseudolabel_k{args.k}_summary"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.txt").write_text(text)
    print(text)


def main() -> None:
    ap = argparse.ArgumentParser(description="exp12: semi-supervised pseudo-labeling "
                                 "from the unlabelled test pool, vs a duplicate-real control.")
    ap.add_argument("--gen", action="store_true", help="generate the pseudo pool (champion inference)")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--weights", default=None, help="champion best.pt (for --gen)")
    ap.add_argument("--source", default="test", choices=["test", "sick", "health"])
    ap.add_argument("--gate", type=float, default=0.5, help="min box conf to keep a pseudo-label")
    ap.add_argument("--k", type=int, default=300, help="# pseudo (or duplicate) images to add")
    ap.add_argument("--control", default=None, choices=[None, "duplicate"],
                    help="duplicate = count-matched real-duplicate control arm")
    # NOT env-overridable, deliberately: this arm holds the champion RECIPE fixed and
    # varies only the DATA, so a stray exported MODEL= must not swap the init out from
    # under it. (exp11 is the opposite — varying the init IS its experiment — so it
    # does read $MODEL.) The resolved init is printed at train time either way.
    ap.add_argument("--model", default=None,
                    help="init for training (default = the VinDr champion init; pass a path to override)")
    ap.add_argument("--imgsz", type=int, default=512)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--max-det", type=int, default=10)
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--device", default=None)
    ap.add_argument("--patience", type=int, default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--name", default=None)
    args = ap.parse_args()

    if args.gen:
        if not args.weights:
            ap.error("--gen requires --weights (the champion best.pt)")
        gen(args); return
    if args.aggregate:
        aggregate(args); return
    run_cell(args)


if __name__ == "__main__":
    main()
