"""
exp11_byol_init.py — Does an in-domain SELF-SUPERVISED (BYOL) backbone beat
                     supervised transfer (VinDr) and COCO for TB detection?

QUESTION
    exp6 established the champion INIT: VinDr-CXR supervised pretrain + mosaic_mixup
    + full fine-tune @ 512 → Active mAP50 0.745. That backbone was pretrained on
    18k *labelled* VinDr boxes. exp11 swaps in a backbone pretrained with BYOL —
    label-free self-supervision on ~112k UNLABELLED in-domain chest X-rays (NIH
    ChestX-ray14; see kaggle/byol_pretrain.py). Everything else is held identical
    to the champion recipe, so this isolates ONE variable: the initialisation.

    The novelty: BYOL/SSL for TB in the literature is all *classification*;
    in-domain BYOL for TB *detection* is the gap, and it attacks the real wall
    (recall from 799 labels) with REAL information generative synthesis can't add
    (copy-paste closed; diffusion ≤ duplicate-real).

THE 3-WAY INIT ABLATION (this is the headline table)
    init                         Active mAP50 @512, mosaic_mixup, full-FT, 3 seeds
    ── COCO (yolov8n.pt)         0.726 ± 0.025   (exp3/exp6 reference)
    ── VinDr (supervised xfer)   0.745 ± 0.028   (exp6 champion)
    ── BYOL (in-domain SSL)      ??? ± ???        ← THIS experiment
    Same frozen split, same metrics.py sealed-360 eval → directly comparable.

DISCIPLINE
    ±0.025 Active mAP50 is the significance bar (exp5 CV). Read the 3-seed mean,
    not a single seed. A within-band result is still a real finding: "in-domain
    SSL MATCHES supervised cross-domain transfer with zero labels" is publishable.

USAGE  (one seed per invocation; run 3 seeds then --aggregate)
    for s in 0 1 2; do
      SEED=$s MODEL=weights/pretrain/byol_yolov8n_coco_n112120_ep30.pt \
        python source_code/yolo/exp11_byol_init.py --aug-level mosaic_mixup
    done
    python source_code/yolo/exp11_byol_init.py --aggregate --aug-level mosaic_mixup

    The init is `--model`, else $MODEL, else the newest weights/pretrain/byol_*.pt.
    Run dirs are exp11_<init-tag>_<aug>_s<seed>, and --init-tag also selects what
    --aggregate collects — so a SECOND rung stays separate and is still aggregatable:

      # the BYOL→VinDr→TBX rung
      MODEL=weights/pretrain/vindr_from_byol_best.pt \
        python source_code/yolo/exp11_byol_init.py --aug-level mosaic_mixup \
        --init-tag byolvindr
      python source_code/yolo/exp11_byol_init.py --aggregate --aug-level mosaic_mixup \
        --init-tag byolvindr

    metrics.json records the init PROVENANCE (`init_kind`), derived from the filename
    — override with --init-kind if you name a file something unusual.
    TB_SMOKE=1 python source_code/yolo/exp11_byol_init.py --aug-level mosaic_mixup
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repo root on sys.path
from source_code.common import aug as AUG, metrics, settings as S, splits
from source_code.yolo import train_eval
from source_code.common.inventory import inventory_or_halt

PRETRAIN_DIR = S.REPO_ROOT / "weights" / "pretrain"
# The other two rungs of the init ablation (mean ± std, 3 seeds), printed by
# --aggregate so the BYOL cells are read against the right baselines.
INIT_REFERENCE = {
    "COCO (yolov8n.pt)":       (0.726, 0.025),   # exp3/exp6
    "VinDr (supervised xfer)": (0.745, 0.028),   # exp6 champion
}


def environment() -> dict:
    info = {"timestamp": datetime.now(timezone.utc).isoformat(),
            "git_commit": "n/a (not a git repo)"}
    try:
        import ultralytics
        info["ultralytics"] = ultralytics.__version__
    except Exception:
        info["ultralytics"] = "?"
    try:
        import torch
        info["torch"] = torch.__version__
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except Exception:
        info["torch"], info["gpu"] = "?", "?"
    return info


def find_byol_init(explicit: str | None) -> str:
    """--model, else $MODEL, else the newest weights/pretrain/byol_*.pt.

    $MODEL is read from the environment DIRECTLY, not via settings.MODEL: that one
    defaults to "yolov8n.pt", so it cannot tell "the user set MODEL=" from "nobody
    set anything" — and defaulting a BYOL run to the COCO weights is the one mistake
    this experiment must never make silently. Honouring $MODEL matters because every
    handoff command in RESULTS.md and the SSL memory is written as
    `MODEL=... python source_code/yolo/exp11_byol_init.py`; before 2026-07-28 that
    prefix did nothing and the glob below happened to pick the right file anyway.
    """
    if explicit:
        return explicit
    env = os.environ.get("MODEL", "").strip()
    if env:
        return env
    cands = sorted(PRETRAIN_DIR.glob("byol_*.pt"), key=lambda p: p.stat().st_mtime)
    if not cands:
        raise SystemExit(
            f"no BYOL init found. Expected a byol_*.pt under {PRETRAIN_DIR}.\n"
            f"  Run kaggle/byol_pretrain.py on Kaggle, download the .pt, place it "
            f"there — or pass --model <path> / MODEL=<path>.")
    return str(cands[-1])


def cell_tag(init_tag: str, aug_level: str, seed: int) -> str:
    return f"exp11_{init_tag}_{aug_level}_s{seed}"


def describe_init(model_path: str) -> str:
    """What KIND of init this is, derived from the filename.

    This used to be a hard-coded "in-domain SSL (BYOL...)" string stamped into every
    metrics.json regardless of what was loaded — so a plumbing run on the VinDr
    weights recorded itself as a BYOL result, and the BYOL->VinDr rung (the headline
    of the arm) would have done the same. Provenance has to follow the actual file.

    Naming comes from kaggle/byol_pretrain.py, which writes `byol_yolov8n_<src>_...`
    with src in {coco, vindr}, and from the BYOL->VinDr rung landing as
    `vindr_from_byol_best.pt`. Order matters: the chained names contain BOTH tokens,
    so they must be tested before the single-token cases.
    """
    n = Path(model_path).name.lower()
    byol, vindr = "byol" in n, "vindr" in n
    if byol and vindr:
        # Which came LAST is what the filename leads with.
        return ("BYOL→VinDr chain (in-domain SSL, then supervised VinDr detection)"
                if n.startswith("vindr") else
                "VinDr→BYOL (supervised transfer, then in-domain SSL refinement)")
    if byol:
        return "in-domain SSL (BYOL, unlabelled NIH CXR)"
    if vindr:
        return "supervised cross-domain transfer (VinDr-CXR)"
    if n.startswith("yolov8"):
        return "COCO (control)"
    return f"UNRECOGNISED init name ({Path(model_path).name}) — set --init-kind"


def verify_init(model_path: str) -> None:
    """HALT on an unusable SSL init before spending a training run on it.

    Two ways an SSL init has silently wasted a run here:
      1. 2026-07-26 — the encoder was never trained, so the "BYOL" backbone was
         byte-identical to COCO (exp11 reported 0.724 for what was really COCO).
      2. 2026-07-27 — the run collapsed and saved an ALL-NaN backbone.
    Both are cheap to detect and expensive to miss, so check both here.
    """
    import torch
    from ultralytics import YOLO
    bb = torch.cat([p.detach().flatten().double()
                    for p in YOLO(model_path).model.model[:10].parameters()])
    n_nan, n_inf = int(torch.isnan(bb).sum()), int(torch.isinf(bb).sum())
    if n_nan or n_inf:
        raise SystemExit(
            f"HALT: init {model_path} has {n_nan} NaN + {n_inf} Inf of {bb.numel()} backbone "
            f"params — a COLLAPSED SSL run. Training on it would produce a meaningless number.")
    try:
        coco = torch.cat([p.detach().flatten().double()
                          for p in YOLO("yolov8n.pt").model.model[:10].parameters()])
        # `--model yolov8n.pt` is an explicit COCO control and is allowed; any OTHER file
        # that turns out to be COCO-identical is the encoder-frozen bug.
        if (bb.numel() == coco.numel() and torch.allclose(bb, coco)
                and Path(model_path).name != "yolov8n.pt"):
            raise SystemExit(
                f"HALT: init {model_path} backbone is IDENTICAL to COCO yolov8n — the SSL "
                f"pretrain did not move the encoder (this exact bug produced the retracted "
                f"exp11 0.724). Fix the pretrain, don't report this as an SSL result.")
        print(f"[init] {Path(model_path).name}: finite ✓, differs from COCO ✓")
    except SystemExit:
        raise
    except Exception as e:                      # offline / no COCO cache → not fatal
        print(f"[init] finite ✓ (COCO contrast skipped: {e})")


def run_cell(args) -> None:
    model = find_byol_init(args.model)
    seed = S.SEED
    tag = args.name or cell_tag(args.init_tag, args.aug_level, seed)
    init_kind = args.init_kind or describe_init(model)

    if not Path(model).exists():
        raise SystemExit(f"init weights not found: {model}")
    verify_init(model)
    print(f"[init] kind: {init_kind}")

    print(f"\n████ {tag}  (init={Path(model).name}, imgsz={args.imgsz}, "
          f"batch={args.batch}, epochs={args.epochs}, aug={args.aug_level}, "
          f"freeze=none, seed={seed}, smoke={S.SMOKE}) ████")
    print(f"  aug: {AUG.describe(args.aug_level)}\n")

    inv = inventory_or_halt()
    split = splits.build_or_load()
    print(f"══ Step 1 — split (seed={split['seed']}) + positives-only tree ══")
    print(f"  {json.dumps(split['counts'])}")
    data_yaml = splits.materialise(smoke=S.SMOKE)        # positives only, champion recipe
    print(f"  positives-only · data.yaml → {data_yaml}\n")

    out_dir = S.RESULTS_ROOT / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"══ Step 2 — train {Path(model).name} @ imgsz={args.imgsz}, "
          f"aug={args.aug_level}, full fine-tune ══")
    tr = train_eval.train(data_yaml, args.imgsz, project=out_dir, name="ultralytics",
                          model=model, epochs=args.epochs, batch=args.batch,
                          device=args.device, aug_level=args.aug_level,
                          freeze=None, patience=args.patience,
                          lr0=args.lr0, workers=args.workers)
    print(f"  best.pt → {tr['best_pt']}  ({tr['train_sec']}s)\n")

    print("══ Step 3 — evaluate on the sealed 360 ══")
    t0 = time.time()
    yolo = train_eval.load_best(tr["best_pt"])
    items = splits.blackbox(split)
    metric_block = metrics.evaluate(yolo, args.imgsz, split, items)
    eval_sec = round(time.time() - t0, 1)

    report = {
        "experiment": tag,
        "config": {**tr["resolved"], "imgsz": args.imgsz, "seed": seed,
                   "arm": "byol-init-posonly", "init": Path(model).name,
                   "init_kind": init_kind,
                   "augmentation": tr["resolved"]["aug_level"] != "off", "amp": S.AMP,
                   "aug_kwargs": AUG.AUG_LEVELS[args.aug_level],
                   "negatives_in_training": False,
                   "conf_thresholds": S.CONF_THRESHOLDS},
        "dataset": {"splits_file": str(S.SPLITS_JSON), "split_seed": split["seed"],
                    "train_positives": split["counts"]["train_positives"],
                    "val_positives": split["counts"]["val_positives"],
                    "blackbox": {"tb": split["counts"]["test_positives"],
                                 "sick_non_tb": split["counts"]["blackbox_sick"],
                                 "healthy": split["counts"]["blackbox_healthy"]},
                    "box_counts": {"active": inv["box_counts"]["ActiveTuberculosis"],
                                   "obsolete": inv["box_counts"]["ObsoletePulmonaryTuberculosis"]},
                    "class_map": {"0": "ActiveTuberculosis", "1": "ObsoletePulmonaryTuberculosis"}},
        "environment": environment(),
        "metrics": metric_block,
        "timing": {"train_sec": tr["train_sec"], "eval_sec": eval_sec},
        "artifacts": {"weights": str(tr["best_pt"]),
                      "pr_curve": str(tr["run_dir"] / "PR_curve.png"),
                      "results_csv": str(tr["run_dir"] / "results.csv"),
                      "confusion_matrix_val": str(tr["run_dir"] / "confusion_matrix.png"),
                      "confusion_matrix_test": str(out_dir / "confusion_matrix_test.png")},
    }
    metrics.save_confusion_png(metric_block["confusion_matrix"],
                               out_dir / "confusion_matrix_test.png")
    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2))
    (out_dir / "summary.txt").write_text(metrics.summary_text(report))
    (out_dir / "config_snapshot.json").write_text(json.dumps(report["config"], indent=2))

    print(f"\n→ {out_dir}/metrics.json")
    print(f"→ {out_dir}/summary.txt\n")
    print((out_dir / "summary.txt").read_text())


def aggregate(args) -> None:
    """Multi-seed mean ± std for ONE init rung, vs the COCO and VinDr references.

    `--init-tag` selects the rung (default `byol`), so the BYOL→VinDr→TBX rung —
    which the handoff runs as `--name exp11_byolvindr_tbx_s0` — can actually be
    aggregated. Before this it globbed `exp11_byol_*` only and that rung was
    invisible to it.
    """
    aug = args.aug_level or "mosaic_mixup"
    tag = args.init_tag
    seeds = args.seeds
    vals, cells, missing = [], [], []
    kinds = set()
    for s in seeds:
        p = S.RESULTS_ROOT / cell_tag(tag, aug, s) / "metrics.json"
        if not p.exists():
            missing.append(s)
            continue
        blob = json.loads(p.read_text())
        m = blob["metrics"]
        kinds.add(blob.get("config", {}).get("init_kind", "?"))
        a = m["detection"]["active"]["mAP50"]
        vals.append(a)
        cells.append({"seed": s, "active_mAP50": a,
                      "active_recall": m["detection"]["active"]["recall"],
                      "active_precision": m["detection"]["active"]["precision"],
                      "loc_iou": m["localization"]["active"]["iou"],
                      "medium_recall": m["by_size"]["medium"]["recall"]})
    if not vals:
        raise SystemExit(f"no exp11 cells found under {S.RESULTS_ROOT}/exp11_{tag}_{aug}_s*/ "
                         f"— run the seeds first, or pass --init-tag for a different rung.")
    # Say it out loud rather than quietly averaging 1 of 3: the ±0.025 bar is a
    # 3-seed verdict, and a 1-seed mean that LOOKS like one is how a direction gets
    # mistaken for a result.
    if missing:
        print(f"⚠ aggregating {len(vals)} of {len(seeds)} seeds — MISSING s"
              f"{', s'.join(str(s) for s in missing)}. Not a multi-seed verdict yet.")
    if len(kinds) > 1:
        print(f"⚠ these cells do NOT share an init kind: {sorted(kinds)} — "
              f"they are different rungs and must not be averaged together.")

    import statistics
    mean = sum(vals) / len(vals)
    std = statistics.pstdev(vals) if len(vals) > 1 else 0.0

    kind = kinds.pop() if len(kinds) == 1 else "mixed"
    label = f"{tag} init"
    lines = [
        f"# exp11 — {tag} init ({aug} @512 @batch16, full-FT)",
        f"# kind: {kind}",
        f"# INIT ablation — same frozen split, same sealed-360 eval:",
        "",
        f"  {'init':<28}{'ActmAP50':<12}{'note'}",
    ]
    for name, (mu, sd) in INIT_REFERENCE.items():
        lines.append(f"  {name:<28}{mu:.3f} ± {sd:.3f}   (reference)")
    lines.append(f"  {label:<28}{mean:.3f} ± {std:.3f}   "
                 f"({len(vals)} of {len(seeds)} seed{'s' if len(seeds) != 1 else ''}: "
                 f"{', '.join(f'{v:.3f}' for v in vals)})")
    if missing:
        lines.append(f"  {'':<28}⚠ MISSING seeds: "
                     f"{', '.join(str(s) for s in missing)} — not a multi-seed verdict")
    vindr = INIT_REFERENCE['VinDr (supervised xfer)'][0]
    coco = INIT_REFERENCE['COCO (yolov8n.pt)'][0]
    lines += [
        "",
        f"  vs VinDr (champion): {mean - vindr:+.3f}   "
        f"vs COCO: {mean - coco:+.3f}   (±0.025 = tie, exp5 bar)",
        "",
        f"  {'seed':<6}{'ActmAP50':<11}{'ActP':<8}{'ActR':<8}{'locIoU':<8}{'medRec'}",
    ]
    for c in cells:
        lines.append(f"  {c['seed']:<6}{c['active_mAP50']:<11.3f}"
                     f"{c['active_precision']:<8.3f}{c['active_recall']:<8.3f}"
                     f"{c['loc_iou']:<8.3f}{c['medium_recall']:.3f}")
    text = "\n".join(lines) + "\n"

    out_dir = S.RESULTS_ROOT / f"exp11_{tag}_{aug}_summary"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(
        {"experiment": f"exp11_{tag}_{aug}", "init_tag": tag, "init_kind": kind,
         "init_reference": INIT_REFERENCE,
         "mean": mean, "std": std, "seeds_requested": seeds, "seeds_missing": missing,
         "cells": cells, "environment": environment()}, indent=2))
    (out_dir / "summary.txt").write_text(text)
    print(f"\n→ {out_dir}/summary.json\n→ {out_dir}/summary.txt\n")
    print(text)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="exp11: BYOL in-domain SSL init vs COCO/VinDr for TB detection "
                    "(512@16, champion recipe). One seed per invocation, then "
                    "--aggregate. SEED env selects the seed.")
    ap.add_argument("--aggregate", action="store_true",
                    help="tabulate one rung's seeds vs the COCO/VinDr references")
    ap.add_argument("--aug-level", choices=sorted(AUG.AUG_LEVELS), default=None,
                    help="champion recipe = mosaic_mixup")
    ap.add_argument("--init-tag", default="byol",
                    help="which init rung these cells are (run dirs are "
                         "exp11_<tag>_<aug>_s<seed>). e.g. byolvindr for the "
                         "BYOL→VinDr→TBX rung. default: byol")
    ap.add_argument("--init-kind", default=None,
                    help="override the provenance string written to metrics.json "
                         "(default: derived from the init filename)")
    ap.add_argument("--seeds", type=lambda s: [int(x) for x in s.split(",")],
                    default=[0, 1, 2], help="--aggregate only: seeds to look for (default 0,1,2)")
    ap.add_argument("--imgsz", type=int, default=512)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--model", default=None,
                    help="init weights (default = $MODEL, else newest weights/pretrain/byol_*.pt)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--patience", type=int, default=None)
    ap.add_argument("--lr0", type=float, default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--name", default=None)
    args = ap.parse_args()

    if args.aggregate:
        aggregate(args)
        return
    if not args.aug_level:
        ap.error("--aug-level is required for a training cell (champion = mosaic_mixup)")
    run_cell(args)


if __name__ == "__main__":
    main()
