"""crop_sweep.py — overnight, VAL-SELECTED ladder for the stage-3 crop classifier.

⛔⛔ THIS SCRIPT NEVER READS THE SEALED TEST SET, BY CONSTRUCTION.
    Every cell is trained, fused and scored on VAL only. The sealed 360 is the
    judge; choosing a config against it converts the headline into a fitted number.
    When the ladder finishes, take the ONE winning config and read test exactly
    once with `conclusion/fuse_sweep.py --val-fused ...` (see the printed command).
    There is deliberately no `--test` flag here. Adding one would defeat the point.

WHAT IT SWEEPS AND WHY
    The as-run classifier overfits: train loss reaches 0.065 while **Obsolete recall
    DECAYS from 0.800 at ep1 to 0.343 at the selected ep19**, and there are only 167
    unique Obsolete crops. So the ladder is mostly capacity and regularisation —
    freeze depth first (it was not even implementable before today), then schedule
    length, then explicit regularisation, then augmentation, then init.

🔑 THE BASELINE IS REPLICATED AT 3 SEEDS, and that is not padding. This arm has no
   measured noise floor. A single-seed ladder of ~20 cells shows a large spread from
   noise alone — the detector arm measured ~0.046 of range at N=6 — and this project
   has already crowned an argmax off a single-seed ladder once. Read `base`, `base_s1`
   and `base_s2` FIRST, treat their spread as the bar, and ignore any cell that does
   not clear it. Unlike the torchvision detector path, this arm really does seed.

⚠ The two `reg_*` stacks are specified A PRIORI, before any row is read. They are not
  "the best knobs from the table combined" — that would be a second selection pass on
  the same val set and would need its own held-out check.

Usage (the user runs all real GPU work):
    python source_code/torchvision/crop_sweep.py --device cuda:0          # the overnight run
    python source_code/torchvision/crop_sweep.py --list                   # print cells, run nothing
    TB_SMOKE=1 python source_code/torchvision/crop_sweep.py --device cpu  # plumbing check

Resumable: a cell whose `best.pt` and fused val cache already exist is skipped, so
re-running after a crash costs nothing. A cell that fails is recorded and the sweep
CONTINUES — one bad config must not cost the night.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "conclusion"))

from source_code.common import settings as S
from source_code.torchvision import tv_detect as T

import fuse_sweep as FS

W = S.REPO_ROOT / "weights/pretrain"
VAL_PREDS = S.RESULTS_ROOT / "ap_compare_valsel/preds/kornia_val.json"

BASE = dict(epochs=40, lr=1e-4, batch=32, size=224, trainable_layers=5,
            weight_decay=1e-4, dropout=0.0, label_smoothing=0.0, photo=0.0,
            rot90=True, seed=0, init=str(W / "vindr_byolinit_matched_s0.pt"))

LADDER: list[tuple[str, dict]] = [
    ("base", {}),
    # --- noise floor. Read these three before anything else. ---
    ("base_s1", dict(seed=1)),
    ("base_s2", dict(seed=2)),
    # --- freeze depth: 167 unique Obsolete crops against a 23.5M-param trunk ---
    ("tl4", dict(trainable_layers=4)),
    ("tl3", dict(trainable_layers=3)),
    ("tl2", dict(trainable_layers=2)),
    ("tl1", dict(trainable_layers=1)),
    # --- schedule: Obsolete recall was 0.800 at ep1 and 0.343 by ep19 ---
    ("ep15", dict(epochs=15)),
    ("ep25", dict(epochs=25)),
    # --- explicit regularisation ---
    ("wd1e-2", dict(weight_decay=1e-2)),
    ("wd5e-2", dict(weight_decay=5e-2)),
    ("do0.3", dict(dropout=0.3)),
    ("do0.5", dict(dropout=0.5)),
    ("ls0.1", dict(label_smoothing=0.1)),
    # --- augmentation (identical policy on both classes, always) ---
    ("photo0.1", dict(photo=0.1)),
    ("photo0.2", dict(photo=0.2)),
    ("norot90", dict(rot90=False)),
    # --- init chain ---
    ("cocovindr", dict(init=str(W / "vindr_cocoinit_matched_s0.pt"))),
    ("byol", dict(init=str(W / "byol_resnet50_coco_n112120_ep18.pt"))),
    ("random", dict(init="random")),
    # --- a priori stacks (see docstring: NOT read off the rows above) ---
    ("reg_light", dict(trainable_layers=3, dropout=0.3, epochs=25)),
    ("reg_heavy", dict(trainable_layers=2, dropout=0.5, weight_decay=1e-2,
                       photo=0.1, epochs=25)),
]

TEMPS = [1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 12.0]


def cell_args(cfg: dict) -> list[str]:
    """Config dict -> crop_classifier.py CLI flags."""
    a = ["--epochs", str(cfg["epochs"]), "--lr", str(cfg["lr"]),
         "--batch", str(cfg["batch"]), "--size", str(cfg["size"]),
         "--trainable-layers", str(cfg["trainable_layers"]),
         "--weight-decay", str(cfg["weight_decay"]),
         "--dropout", str(cfg["dropout"]),
         "--label-smoothing", str(cfg["label_smoothing"]),
         "--photo", str(cfg["photo"]), "--seed", str(cfg["seed"]),
         "--init-weights", cfg["init"]]
    if not cfg["rot90"]:
        a.append("--no-rot90")
    return a


def val_score(fused_path: pathlib.Path) -> dict:
    """Best (prior, T) on VAL for this classifier. Pure CPU re-score."""
    rec = FS.recover(T.load_per_image(str(fused_path)))
    pi_o = 167 / (684 + 167)
    import math
    shift = math.log(pi_o / (1 - pi_o))
    best = None
    for lbl, sh in (("none (as-run)", 0.0), ("corrected", shift)):
        for t in TEMPS:
            d = T.ap_from_per_image(FS.refuse(rec, t, sh))
            a, o = d["active"]["mAP50"], d["obsolete"]["mAP50"]
            m = (a + o) / 2
            if best is None or m > best["val_mean"]:
                best = {"val_mean": m, "val_active": a, "val_obsolete": o,
                        "prior": lbl, "temp": t}
    return best


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default=None)
    ap.add_argument("--only", default=None,
                    help="comma-separated cell names, for re-running a subset")
    ap.add_argument("--list", action="store_true", help="print the ladder and exit")
    ap.add_argument("--out", default="conclusion/crop_sweep")
    args = ap.parse_args()

    cells = [(n, BASE | o) for n, o in LADDER]
    if args.only:
        want = {s.strip() for s in args.only.split(",")}
        cells = [(n, c) for n, c in cells if n in want]

    if args.list:
        for n, c in cells:
            d = {k: v for k, v in c.items() if v != BASE[k] or k == "seed"}
            print(f"  {n:12} {d if d else '(baseline)'}")
        print(f"\n  {len(cells)} cells")
        return

    # ⚠ Fail FAST on a bad init path. K1's byolvindr arm bailed 40 s in and left an
    #   ImageNet control that looked like a result; that must not happen overnight.
    for n, c in cells:
        if c["init"].lower() != "random" and not pathlib.Path(c["init"]).exists():
            raise SystemExit(f"HALT: cell {n} init not found: {c['init']}")
    if not VAL_PREDS.exists():
        raise SystemExit(f"HALT: val detector preds not found: {VAL_PREDS}")
    print(f"[pre-flight] {len(cells)} cells, all init paths exist, val preds present")

    pred_dir = S.RESULTS_ROOT / "crop_sweep" / "preds"
    pred_dir.mkdir(parents=True, exist_ok=True)
    rows, t_start = [], time.time()

    for i, (name, cfg) in enumerate(cells, 1):
        # ⚠⚠ Smoke runs get their OWN namespace. Without this a TB_SMOKE=1 plumbing
        #    check leaves a 2-epoch best.pt at the real cell's name, and the resume
        #    logic below then SKIPS training and scores the whole ladder off smoke
        #    checkpoints — silently. That is the `retinanet_s0` clobbering landmine
        #    (RESULTS.md:808) in a new place; don't let it happen twice.
        run = f"{'smoke_cs_' if S.SMOKE else 'cs_'}{name}"
        best_pt = S.RESULTS_ROOT / run / "best.pt"
        fused = pred_dir / f"{run}_val_2cls.json"
        print(f"\n{'=' * 72}\n[{i}/{len(cells)}] {name}   ({time.time() - t_start:.0f}s elapsed)\n{'=' * 72}")
        try:
            if not best_pt.exists():
                subprocess.run(
                    [sys.executable, str(S.REPO_ROOT / "source_code/torchvision/crop_classifier.py"),
                     "--name", run, *cell_args(cfg)]
                    + (["--device", args.device] if args.device else []),
                    check=True)
            else:
                print(f"  ✓ skip train — {best_pt} exists")

            if not fused.exists():
                subprocess.run(
                    [sys.executable, str(S.REPO_ROOT / "source_code/torchvision/crop_fuse.py"),
                     "--preds", str(VAL_PREDS), "--classifier", str(best_pt),
                     "--scope", "val", "--out", str(fused)]
                    + (["--device", args.device] if args.device else []),
                    check=True)
            else:
                print(f"  ✓ skip fuse — {fused} exists")

            sc = val_score(fused)
            cls_m = json.loads((S.RESULTS_ROOT / run / "metrics.json").read_text())
            rows.append({"cell": name, "run": run,
                         "val_auroc": cls_m["best_val_auroc"],
                         "best_epoch": cls_m["best_epoch"],
                         **sc,
                         "cfg": {k: v for k, v in cfg.items() if v != BASE[k]}})
            print(f"  → val mean mAP50 {sc['val_mean']:.4f}  "
                  f"(Active {sc['val_active']:.3f} / Obsolete {sc['val_obsolete']:.3f}, "
                  f"{sc['prior']}, T={sc['temp']})")
        except subprocess.CalledProcessError as e:
            print(f"  ⚠ CELL FAILED (rc={e.returncode}) — recorded, sweep continues")
            rows.append({"cell": name, "run": run, "failed": True,
                         "cfg": {k: v for k, v in cfg.items() if v != BASE[k]}})

        _write(args.out, rows, t_start)

    _write(args.out, rows, t_start)
    print(f"\n\n████ done — {len(rows)} cells in {(time.time() - t_start) / 60:.0f} min ████")
    ok = [r for r in rows if not r.get("failed")]
    if ok:
        win = max(ok, key=lambda r: r["val_mean"])
        print(f"\n  VAL winner: {win['cell']}  (val mean {win['val_mean']:.4f})")
        print("\n  Read TEST exactly once, for that cell only:\n")
        print(f"    python source_code/torchvision/crop_fuse.py \\\n"
              f"      --preds results/ap_compare_sc/preds/"
              f"sc_byolvindr_mm_w500_kornia.json \\\n"
              f"      --classifier results/{win['run']}/best.pt \\\n"
              f"      --out results/ap_compare_sc/preds/"
              f"{win['run']}_2cls.json --device cuda:0\n")
        print(f"    python conclusion/fuse_sweep.py \\\n"
              f"      --fused results/ap_compare_sc/preds/"
              f"{win['run']}_2cls.json \\\n"
              f"      --val-fused results/crop_sweep/preds/"
              f"{win['run']}_val_2cls.json \\\n"
              f"      --temps {','.join(str(t) for t in TEMPS)} \\\n"
              f"      --out conclusion/fuse_sweep_swept.json\n")


def _write(stem: str, rows: list[dict], t0: float) -> None:
    pathlib.Path(stem + ".json").write_text(json.dumps(
        {"note": "VAL ONLY — no test numbers are produced by this script.",
         "elapsed_min": (time.time() - t0) / 60, "rows": rows}, indent=2))
    ok = sorted([r for r in rows if not r.get("failed")],
                key=lambda r: -r["val_mean"])
    lines = ["# Crop-classifier sweep — VAL-selected ladder", "",
             "⛔ Every number here is on VAL (181 boxes). No test number appears in "
             "this file by design; read test once for the winner only.", "",
             "🔑 Read `base`, `base_s1`, `base_s2` first — their spread is the noise "
             "bar for this arm. Cells inside that spread are ties, not results.", "",
             "| cell | val mean | val Active | val Obsolete | val AUROC | best ep | prior | T | config |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in ok:
        cfg = ", ".join(f"{k}={v}" for k, v in r["cfg"].items()) or "baseline"
        lines.append(
            f"| {r['cell']} | **{r['val_mean']:.4f}** | {r['val_active']:.3f} | "
            f"{r['val_obsolete']:.3f} | {r['val_auroc']:.3f} | {r['best_epoch']} | "
            f"{r['prior']} | {r['temp']} | {cfg} |")
    bad = [r for r in rows if r.get("failed")]
    if bad:
        lines += ["", "## Failed cells", ""] + [f"- `{r['cell']}`" for r in bad]
    pathlib.Path(stem + ".md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
