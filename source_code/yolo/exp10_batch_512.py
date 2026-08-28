"""
exp10_batch_512.py — Does a larger batch help the champion at 512?

QUESTION
    The locked detector is VinDr-init + mosaic_mixup + full FT @ 512 @ batch 16 =
    Active mAP50 0.745 ± 0.028 (exp6, 3 seeds). Every other lever (resolution,
    capacity, TTA) closed. This holds the ENTIRE champion recipe fixed and moves
    ONLY the batch size — 512@16 fits the 6 GB card, and 512@32 should too
    (~= 1024@8 in activation memory, which is known to fit). Multi-seed, so the
    call clears the exp5 ±0.025 bar and not one lucky seed.

HONEST CONFOUND (read before over-reading a win — or a null)
    Ultralytics normalises the *optimiser* batch to nbs=64 via gradient
    accumulation: accumulate = round(64 / batch). So batch 16 → accumulate 4 and
    batch 32 → accumulate 2 both apply an update over 64 images. The gradient step
    is therefore ~the same; what actually changes at batch 32 is
      (1) BatchNorm sees 32 imgs/forward instead of 16 → steadier BN statistics,
      (2) a different augmentation/shuffle trajectory (can land a different minimum),
      (3) fewer accumulation steps → faster wall-clock.
    So this is a real test, but the expected effect is modest and comes through BN
    + trajectory, NOT a bigger effective update. If we ever want batch to change
    the *update* too, that means touching nbs / lr0 (a second knob) — deliberately
    NOT done here so this stays a clean one-knob ablation. `--lr0` is exposed if you
    want to pair a linear-scaling bump as a follow-up.

USAGE (one seed per invocation; SEED env picks the seed, default 0)
    for s in 0 1 2; do
      SEED=$s python source_code/yolo/exp10_batch_512.py --batch 32
    done
    python source_code/yolo/exp10_batch_512.py --aggregate   # batch table vs b16 champion

    Frozen split is loaded, never rebuilt. Positives-only tree (champion recipe).
    Default run name: exp10_b<batch>_s<seed>.
    TB_SMOKE=1 SEED=0 python source_code/yolo/exp10_batch_512.py --batch 32   # plumbing
    (smoke uses a 16-img subset, so it will NOT surface an OOM at batch 32 — to
     check the fit, launch the real run and watch it survive epoch 1.)
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repo root on sys.path
from source_code.common import aug as AUG, metrics, settings as S, splits
from source_code.yolo import train_eval
from source_code.common.inventory import inventory_or_halt

# The champion recipe — everything here is FIXED; only batch moves.
VINDR_WEIGHTS = S.REPO_ROOT / "weights" / "pretrain" / "vindr_supervised_best.pt"
AUG_LEVEL = "mosaic_mixup"
FREEZE = None                     # full fine-tune
IMGSZ = 512
# The batch-16 champion (exp6, VinDr + mosaic_mixup + fznone, 3 seeds) — the
# reference every exp10 batch row is read against. Same code, same config, only
# batch differs, so these numbers are a valid control (no need to re-run b16).
CHAMPION_B16 = {"mean": 0.745, "std": 0.028, "per_seed": [0.762, 0.706, 0.767]}


def environment() -> dict:
    info = {"timestamp": datetime.now(timezone.utc).isoformat()}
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


def cell_tag(batch: int, seed: int) -> str:
    return f"exp10_b{batch}_s{seed}"


def run_cell(args) -> None:
    model = args.model or str(VINDR_WEIGHTS)
    seed = S.SEED
    batch = args.batch
    tag = args.name or cell_tag(batch, seed)
    if not Path(model).exists():
        raise SystemExit(f"init weights not found: {model}\n"
                         f"  expected the VinDr pretrain at {VINDR_WEIGHTS}")

    print(f"\n████ {tag}  (model={Path(model).name}, aug={AUG_LEVEL}, freeze={FREEZE}, "
          f"imgsz={args.imgsz}, batch={batch}, epochs={args.epochs}, seed={seed}, "
          f"smoke={S.SMOKE}) ████")
    print(f"  aug: {AUG.describe(AUG_LEVEL)}\n")

    inv = inventory_or_halt()
    split = splits.build_or_load()
    print(f"══ Step 1 — split (seed={split['seed']}) + positives-only tree ══")
    print(f"  {json.dumps(split['counts'])}")
    data_yaml = splits.materialise(smoke=S.SMOKE)     # positives only (champion recipe)
    print(f"  positives-only · data.yaml → {data_yaml}\n")

    out_dir = S.RESULTS_ROOT / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"══ Step 2 — train {Path(model).name} @ imgsz={args.imgsz}, "
          f"aug={AUG_LEVEL}, batch={batch} ══")
    tr = train_eval.train(data_yaml, args.imgsz, project=out_dir, name="ultralytics",
                          model=model, epochs=args.epochs, batch=batch,
                          device=args.device, aug_level=AUG_LEVEL, freeze=FREEZE,
                          patience=args.patience, lr0=args.lr0, workers=args.workers)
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
                   "arm": "batch-sweep-posonly", "init": Path(model).name,
                   "augmentation": tr["resolved"]["aug_level"] != "off", "amp": S.AMP,
                   "aug_kwargs": AUG.AUG_LEVELS[AUG_LEVEL],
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
                      "confusion_matrix_test": str(out_dir / "confusion_matrix_test.png")},
    }
    metrics.save_confusion_png(metric_block["confusion_matrix"],
                               out_dir / "confusion_matrix_test.png")
    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2))
    (out_dir / "summary.txt").write_text(metrics.summary_text(report))
    print(f"\n→ {out_dir}/metrics.json")
    print((out_dir / "summary.txt").read_text())


def _stat(vals: list[float]) -> tuple[float, float | None]:
    return statistics.fmean(vals), (statistics.stdev(vals) if len(vals) >= 2 else None)


def _ms(mean: float, sd: float | None) -> str:
    return f"{mean:.3f} ± {sd:.3f}" if sd is not None else f"{mean:.3f}  (n=1)"


def aggregate(args) -> None:
    """Discover every exp10_b<batch>_s<seed> cell on disk, group by batch, and
    print multi-seed mean±sd Active mAP50 (+ recall/loc guardrails) against the
    batch-16 champion. Smoke runs (epochs ≤ SMOKE_EPOCHS) are skipped."""
    cells = []
    for p in sorted(S.RESULTS_ROOT.glob("exp10_b*_s*")):
        mj = p / "metrics.json"
        if not mj.exists():
            continue
        rep = json.loads(mj.read_text())
        cfg = rep.get("config", {})
        if cfg.get("epochs", 0) <= S.SMOKE_EPOCHS:
            continue
        det = rep["metrics"]["detection"]
        cells.append({"batch": cfg.get("batch"), "seed": cfg.get("seed"),
                      "active": det["active"]["mAP50"], "overall": det["overall"]["mAP50"],
                      "obsolete": det["obsolete"]["mAP50"],
                      "active_recall": det["active"]["recall"],
                      "loc_iou": rep["metrics"]["localization"]["active"]["iou"]})
    if not cells:
        raise SystemExit(f"no exp10 cells found under {S.RESULTS_ROOT}/exp10_b*_s*/ — run the sweep first.")

    batches = sorted({c["batch"] for c in cells})
    ref = CHAMPION_B16["mean"]
    lines = [
        "# exp10 — batch size at 512 (VinDr-init + mosaic_mixup + full FT, 200ep)",
        f"# ±0.025 (exp5 CV bar) = a tie. Champion b16 reference (exp6, 3 seeds) = "
        f"{CHAMPION_B16['mean']:.3f} ± {CHAMPION_B16['std']:.3f}  "
        f"(per-seed {CHAMPION_B16['per_seed']})",
        "# Confound: Ultralytics accumulates to nbs=64, so b16 & b32 share the effective update.",
        "",
        f"  {'batch':<7}{'seeds':<9}{'Act mAP50':<17}{'vs b16':<9}"
        f"{'Act Recall':<17}{'Ov':<8}{'locIoU'}",
    ]
    agg = {}
    for b in batches:
        grp = sorted((c for c in cells if c["batch"] == b), key=lambda c: c["seed"])
        a_mean, a_sd = _stat([c["active"] for c in grp])
        r_mean, r_sd = _stat([c["active_recall"] for c in grp])
        o_mean, _ = _stat([c["overall"] for c in grp])
        l_mean, _ = _stat([c["loc_iou"] for c in grp])
        agg[b] = {"n": len(grp), "seeds": [c["seed"] for c in grp],
                  "active_mean": a_mean, "active_sd": a_sd,
                  "active_per_seed": [round(c["active"], 4) for c in grp],
                  "active_recall_mean": r_mean, "active_recall_sd": r_sd,
                  "overall_mean": o_mean, "loc_iou_mean": l_mean}
        seeds = ",".join(str(s) for s in agg[b]["seeds"])
        note = "  (== champion recipe)" if b == 16 else ""
        lines.append(
            f"  {b:<7}{seeds:<9}{_ms(a_mean, a_sd):<17}{a_mean-ref:+.3f}   "
            f"{_ms(r_mean, r_sd):<17}{o_mean:<8.3f}{l_mean:.3f}{note}")

    best = max(batches, key=lambda b: agg[b]["active_mean"])
    lines += ["", f"  best Active mAP50 mean = batch {best} ({agg[best]['active_mean']:.3f}, "
                  f"per-seed {agg[best]['active_per_seed']}); "
                  f"{agg[best]['active_mean']-ref:+.3f} vs b16 champion "
                  f"({'clears' if abs(agg[best]['active_mean']-ref) >= 0.025 else 'within'} the ±0.025 bar)"]
    text = "\n".join(lines) + "\n"

    out = S.RESULTS_ROOT / "exp10_batch_512_summary"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.txt").write_text(text)
    (out / "summary.json").write_text(json.dumps(
        {"champion_b16": CHAMPION_B16, "batches": [{"batch": b, **agg[b]} for b in batches],
         "cells": cells, "environment": environment()}, indent=2))
    print(text)
    print(f"→ {out}/summary.txt")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="exp10: batch-size ablation at 512 on the champion recipe "
                    "(VinDr + mosaic_mixup + full FT). One seed per invocation "
                    "(SEED env), then --aggregate.")
    ap.add_argument("--aggregate", action="store_true",
                    help="tabulate all exp10 batch cells (multi-seed mean±sd) vs b16")
    ap.add_argument("--batch", type=int, default=32, help="batch size (default 32)")
    ap.add_argument("--imgsz", type=int, default=IMGSZ)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--model", default=None, help="init weights (default = VinDr pretrain)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--patience", type=int, default=None)
    ap.add_argument("--lr0", type=float, default=None,
                    help="optional lr0 (e.g. to pair a linear-scaling bump with a bigger batch)")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--name", default=None)
    args = ap.parse_args()

    if args.aggregate:
        aggregate(args)
        return
    run_cell(args)


if __name__ == "__main__":
    main()
