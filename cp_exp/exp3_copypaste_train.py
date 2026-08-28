"""
exp3_copypaste_train.py — geo + copy-paste degree run (single-seed).

Isolates the copy-paste lever from mosaic: trains VinDr-init + geo (NO mosaic/mixup)
on the 559 real positives + the first --n-synth items of the exp3_gen_synth pool,
then evals the sealed 360. Compare Active mAP50 across --n-synth ∈ {0, 425, 851}:
  * synth0  = the VinDr+geo control (also a fresh COCO-vs-VinDr point vs
              exp3_geo_512 = COCO+geo = 0.7083).
  * synth425/851 = copy-paste at ½× / 1× (every train lesion once).
Single-seed → read the TREND (climbing / flat / turning over); a within-±0.025
gap is a TIE (exp5 CV bar). Confirm the winning degree multi-seed afterwards.

The USER runs training (GPU). Generate the pool first with exp3_gen_synth.py.

    python cp_exp/exp3_gen_synth.py --n 851
    python cp_exp/exp3_copypaste_train.py --n-synth 0
    python cp_exp/exp3_copypaste_train.py --n-synth 425
    python cp_exp/exp3_copypaste_train.py --n-synth 851
    python cp_exp/exp3_copypaste_train.py --aggregate
    SEED=0 TB_SMOKE=1 python cp_exp/exp3_copypaste_train.py --n-synth 8   # plumbing
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from source_code.common import aug as AUG, metrics, settings as S, splits
from source_code.yolo import train_eval
from source_code.common.inventory import inventory_or_halt

VINDR_WEIGHTS = S.REPO_ROOT / "weights" / "pretrain" / "vindr_supervised_best.pt"
RESULTS = S.REPO_ROOT / "cp_exp" / "results"
MANIFEST = S.GEN_ROOT / "synthetic" / "manifest.json"
# COCO-init + geo @512 reference (exp3_geo_512, seed 0): the other init at this aug.
COCO_GEO_REF = 0.7083
DEGREES = (0, 425, 851)
# No-synth ("0 synthetic") Active mAP50 to read each degree against, used when a
# k=0 control cell isn't on disk. The geo arm has its own k=0 control run; the
# mosaic_mixup arm reuses the exp6 champion (running k=0 there is just re-running
# the champion), so its baseline is that 0.745. (label, mean).
NO_SYNTH_REF = {
    "geo": ("COCO+geo (exp3_geo_512, s0)", COCO_GEO_REF),
    "mosaic_mixup": ("b16 champion (exp6, 3 seeds)", 0.745),
}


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


def tag_for(aug_level: str, k: int, seed: int, suffix: str = "") -> str:
    return f"exp3cp_{aug_level}{suffix}_vindr_synth{k}_s{seed}"


def pool_suffix(synth_root: str | None, override: str | None = None) -> str:
    """Run-tag suffix that keeps each synthetic pool's cells (result dirs AND the
    --aggregate glob) from mixing. v1 (no --synth-root) = ""; a pool dir maps by its
    name: synthetic_v2 → "_v2", synthetic_d → "_d". `--pool-tag` overrides. Keeps the
    existing v2 cells addressable (synthetic_v2 still resolves to "_v2")."""
    if override:
        return "_" + override.strip("_")
    if not synth_root:
        return ""
    p = Path(synth_root)
    name = p.parent.name if p.name == "manifest.json" else p.name
    tag = name.replace("synthetic", "").strip("_")
    return f"_{tag}" if tag else ""


def manifest_for(synth_root: str | None) -> Path:
    """The pool's manifest — the fixed v1 pool by default, or a --synth-root v2 pool."""
    if synth_root is None:
        return MANIFEST
    root = Path(synth_root)
    return root if root.name == "manifest.json" else root / "manifest.json"


def load_synth(k: int, synth_root: str | None = None) -> list[tuple[Path, Path]]:
    if k <= 0:
        return []
    man = manifest_for(synth_root)
    if not man.exists():
        raise SystemExit(f"synthetic manifest missing: {man}\n"
                         f"  run: python cp_exp/exp3_gen_synth.py --n {max(DEGREES)}"
                         + (f" --out {Path(synth_root).parent if Path(synth_root).name=='manifest.json' else synth_root}"
                            if synth_root else ""))
    items = json.loads(man.read_text())["items"]
    if k > len(items):
        raise SystemExit(f"asked for {k} synth but pool has only {len(items)} "
                         f"— regenerate with --n {k}.")
    return [(Path(it["image"]), Path(it["label"])) for it in items[:k]]


def run_cell(args) -> None:
    model = args.model or str(VINDR_WEIGHTS)
    seed = S.SEED
    k = args.n_synth
    # each pool gets its own tag suffix (v2 → _v2, synthetic_d → _d, …) so result
    # dirs and the aggregator's discovery glob never collide across pools.
    suffix = pool_suffix(args.synth_root, args.pool_tag)
    tag = args.name or tag_for(args.aug_level, k, seed, suffix)
    if not Path(model).exists():
        raise SystemExit(f"init weights not found: {model} (expected VinDr at {VINDR_WEIGHTS})")

    synth = load_synth(k, args.synth_root)
    print(f"\n████ {tag}  (model={Path(model).name}, aug={args.aug_level}, "
          f"n_synth={len(synth)}, imgsz={args.imgsz}, batch={args.batch}, "
          f"epochs={args.epochs}, seed={seed}, smoke={S.SMOKE}) ████")

    inv = inventory_or_halt()
    split = splits.build_or_load()
    print(f"══ Step 1 — split (seed={split['seed']}) + 559 real positives + "
          f"{len(synth)} synthetic ══")
    data_yaml = splits.materialise(synthetic_items=synth, smoke=S.SMOKE)
    print(f"  data.yaml → {data_yaml}\n")

    out_dir = RESULTS / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"══ Step 2 — train {Path(model).name} @ {args.imgsz}, aug={args.aug_level} ══")
    tr = train_eval.train(data_yaml, args.imgsz, project=out_dir, name="ultralytics",
                          model=model, epochs=args.epochs, batch=args.batch,
                          device=args.device, aug_level=args.aug_level, freeze=None,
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
                   "arm": "copypaste-geo", "init": Path(model).name,
                   "augmentation": tr["resolved"]["aug_level"] != "off", "amp": S.AMP,
                   "aug_kwargs": AUG.AUG_LEVELS[args.aug_level],
                   "negatives_in_training": False,
                   "synthetic_positives": len(synth),
                   "synth_manifest": str(manifest_for(args.synth_root)),
                   "conf_thresholds": S.CONF_THRESHOLDS},
        "dataset": {"splits_file": str(S.SPLITS_JSON), "split_seed": split["seed"],
                    "train_positives": split["counts"]["train_positives"],
                    "synthetic_positives": len(synth),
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


def discover_cells(aug_level: str, suffix: str = "") -> list[dict]:
    """All real (non-smoke) exp3cp cells on disk, one per (degree, seed).

    Auto-discovers instead of walking a hardcoded DEGREES × single-seed grid, so
    it picks up whatever seeds each degree was actually run at (851×3, 1702×3, the
    single-seed 0/425 control, …). Degree + seed are read from the stored config,
    not parsed from the dir name. Smoke plumbing runs (epochs ≤ SMOKE_EPOCHS) are
    skipped so the `--n-synth 8` check never pollutes the table. `suffix` ("_v2")
    selects the v2-pool arm; the glob keeps v1 and v2 cells from mixing.
    """
    cells = []
    for p in sorted(RESULTS.glob(f"exp3cp_{aug_level}{suffix}_vindr_synth*_s*")):
        mj = p / "metrics.json"
        if not mj.exists():
            continue
        rep = json.loads(mj.read_text())
        cfg = rep.get("config", {})
        if cfg.get("epochs", 0) <= S.SMOKE_EPOCHS:
            continue
        det = rep["metrics"]["detection"]
        cells.append({"k": cfg.get("synthetic_positives", 0), "seed": cfg.get("seed", 0),
                      "active": det["active"]["mAP50"], "overall": det["overall"]["mAP50"],
                      "obsolete": det["obsolete"]["mAP50"],
                      "active_recall": det["active"]["recall"], "dir": p.name})
    return cells


def _stat(vals: list[float]) -> tuple[float, float | None]:
    """mean, sample sd (None when n<2)."""
    return statistics.fmean(vals), (statistics.stdev(vals) if len(vals) >= 2 else None)


def _ms(mean: float, sd: float | None) -> str:
    return f"{mean:.3f} ± {sd:.3f}" if sd is not None else f"{mean:.3f}  (n=1)"


def aggregate(args) -> None:
    suffix = pool_suffix(args.synth_root, args.pool_tag)
    cells = discover_cells(args.aug_level, suffix)
    if not cells:
        raise SystemExit(f"no exp3cp cells under {RESULTS}/exp3cp_{args.aug_level}{suffix}_vindr_synth*_s*/")
    degrees = sorted({c["k"] for c in cells})
    if args.degrees:
        want = set(args.degrees)
        degrees = [k for k in degrees if k in want]

    agg = {}
    for k in degrees:
        grp = sorted((c for c in cells if c["k"] == k), key=lambda c: c["seed"])
        a_mean, a_sd = _stat([c["active"] for c in grp])
        r_mean, r_sd = _stat([c["active_recall"] for c in grp])
        o_mean, _ = _stat([c["overall"] for c in grp])
        ob_mean, _ = _stat([c["obsolete"] for c in grp])
        agg[k] = {"n": len(grp), "seeds": [c["seed"] for c in grp],
                  "active_mean": a_mean, "active_sd": a_sd,
                  "active_per_seed": [round(c["active"], 4) for c in grp],
                  "active_recall_mean": r_mean, "active_recall_sd": r_sd,
                  "overall_mean": o_mean, "obsolete_mean": ob_mean}

    base = agg.get(0, {}).get("active_mean")           # k=0 control mean, if that cell was run
    ref = NO_SYNTH_REF.get(args.aug_level)             # this arm's no-synth reference
    # 'vs base' compares each degree to the no-synth baseline: a real k=0 cell if
    # present (geo arm), else the arm reference (mosaic_mixup reuses the champion).
    cmp_mean = base if base is not None else (ref[1] if ref else None)
    cmp_label = "k=0 control" if base is not None else (ref[0] if ref else "n/a")
    lines = [
        f"# exp3 copy-paste degree — VinDr-init + {args.aug_level} @512@16, multi-seed",
        f"# ±0.025 (exp5 CV bar) = a tie."
        + (f"  arm ref: {ref[0]} = {ref[1]:.3f}" if ref else ""),
        f"# 'vs base' compares Active mAP50 MEANS to: {cmp_label}"
        + (f" = {cmp_mean:.3f}" if cmp_mean is not None else ""),
        "",
        f"  {'n_synth':<9}{'seeds':<9}{'Act mAP50':<17}{'vs base':<9}"
        f"{'Act Recall':<17}{'Ov':<8}{'Obs'}",
    ]
    for k in degrees:
        a = agg[k]
        seeds = ",".join(str(s) for s in a["seeds"])
        is_ctrl = (k == 0)
        vs = f"{a['active_mean']-cmp_mean:+.3f}" if (cmp_mean is not None and not is_ctrl) else "  —"
        note = "  (control)" if is_ctrl else ""
        lines.append(
            f"  {k:<9}{seeds:<9}{_ms(a['active_mean'], a['active_sd']):<17}{vs:<9}"
            f"{_ms(a['active_recall_mean'], a['active_recall_sd']):<17}"
            f"{a['overall_mean']:<8.3f}{a['obsolete_mean']:.3f}{note}")

    # factual footers (no interpretation): best degree; geo-only init effect.
    scored = [k for k in degrees if k != 0]
    if scored:
        best = max(scored, key=lambda k: agg[k]["active_mean"])
        lines += ["", f"  best Active mAP50 mean = k={best} ({agg[best]['active_mean']:.3f}); "
                      f"per-seed {agg[best]['active_per_seed']}"]
    if base is not None and args.aug_level == "geo":
        lines += [f"  control (k=0) = {base:.3f}  vs  COCO+geo = {COCO_GEO_REF:.3f} "
                  f"({base-COCO_GEO_REF:+.3f} init effect under geo)"]
    text = "\n".join(lines) + "\n"

    out = RESULTS / f"exp3cp_{args.aug_level}{suffix}_summary"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.txt").write_text(text)
    (out / "summary.json").write_text(json.dumps(
        {"aug": args.aug_level, "arm_ref": ref,
         "baseline": {"label": cmp_label, "mean": cmp_mean},
         "degrees": [{"k": k, **agg[k]} for k in degrees], "cells": cells}, indent=2))
    print(text)
    print(f"→ {out}/summary.txt")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-synth", type=int, default=0, help="synthetic positives (first k of the pool)")
    ap.add_argument("--synth-root", default=None,
                    help="pool dir or manifest.json (default: the fixed v1 "
                         "yolo_datasets/synthetic pool). Each pool gets its own tag "
                         "suffix (synthetic_v2 → _v2, synthetic_d → _d) so result dirs "
                         "and --aggregate never mix cells across pools.")
    ap.add_argument("--pool-tag", default=None,
                    help="override the run-tag suffix that separates pools (default: "
                         "derived from --synth-root, e.g. synthetic_d → _d)")
    ap.add_argument("--aug-level", default="geo", choices=sorted(AUG.AUG_LEVELS))
    ap.add_argument("--aggregate", action="store_true",
                    help="tabulate all discovered cells (multi-seed mean±sd per degree)")
    ap.add_argument("--degrees", type=int, nargs="*", default=None,
                    help="restrict --aggregate to these n_synth values (default: all on disk)")
    ap.add_argument("--imgsz", type=int, default=512)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--model", default=None, help="init weights (default = VinDr pretrain)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--patience", type=int, default=None)
    ap.add_argument("--lr0", type=float, default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--name", default=None)
    args = ap.parse_args()

    if args.aggregate:
        aggregate(args)
    else:
        run_cell(args)


if __name__ == "__main__":
    main()
