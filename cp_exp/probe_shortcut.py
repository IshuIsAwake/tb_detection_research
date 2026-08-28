"""
probe_shortcut.py — did the synth-trained detector learn the COMPOSITE, not the lesion?

cp_exp closed negative: copy-paste HURT the champion (0.745 → 0.691 @851, seed bands
non-overlapping) and the harness was proven clean (the k=0 control reproduces exp6
seed-0 exactly). What we still don't have is WHY. The leading hypothesis is that a
composite is trivially distinguishable from a real lesion, so the detector spends
capacity on "synthetic-ness" instead of lesion morphology. Three candidate tells, all
measured on the live pool:
  A. every paste ADDS brightness (250/250 sampled, mean +3.55 grey) — one-sided by
     construction (the residual delta is clipped additive-only),
  B. donor rib texture carried inside the LOOSE 0.9x elliptical matte (the tight
     lesion matte from the original design was never built),
  C. 672/1702 (39%) of lesions were downscaled to fit → locally smoother than their
     surroundings.

THE PROBE. The synth pool is NESTED: the synth851 runs consumed items[:851], so
items[851:] are HELD-OUT composites (same 851 lesions, canvases never seen). Score
two existing checkpoints on real vs held-out-synthetic and compare the GAPS:

  * mm+851  (trained WITH composites)
  * champion (never saw a composite) ← the control

The synthetic set is intrinsically EASIER (exactly one lesion, always in-lung, never
truncated), so a high synthetic score alone proves nothing — that is precisely what
the champion absorbs. Only an EXCESS gap indicates learned composite-ness.

Judged on conf-integrated Active mAP50, never a fixed-conf detection rate: reading
fixed-conf counts across seeds is what produced the retracted "healthy-prior" claim.

Inference-only, no training, ~2 min on the 3050. GPU work → the USER runs it.

    python cp_exp/probe_shortcut.py                  # the real probe
    TB_SMOKE=1 python cp_exp/probe_shortcut.py       # plumbing only — subsets BOTH
                                                     # legs to 16; numbers are junk
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from source_code.common import metrics, settings as S, splits
from source_code.yolo import train_eval

RESULTS = S.REPO_ROOT / "cp_exp" / "results"
MANIFEST = S.GEN_ROOT / "synthetic" / "manifest.json"
OUT = RESULTS / "probe_shortcut"

# The two checkpoints, and their KNOWN Active mAP50 on the sealed real test (seed 0).
# Re-measured here anyway so the real leg and the synthetic leg come from one run.
MODELS = {
    "champion_no_synth": {
        "weights": (S.REPO_ROOT / "results"
                    / "exp6_vindr_mosaic_mixup_fznone_s0" / "ultralytics" / "weights" / "best.pt"),
        "known_real": 0.7625,
        "note": "exp6 champion, seed 0 — never saw a composite (the CONTROL)",
    },
    "mm_synth851": {
        "weights": (RESULTS / "exp3cp_mosaic_mixup_vindr_synth851_s0"
                    / "ultralytics" / "weights" / "best.pt"),
        "known_real": 0.7031,
        "note": "mosaic_mixup + 851 composites, seed 0 — trained WITH composites",
    },
}

# Pre-registered decision rule (fixed BEFORE looking at the numbers).
EXCESS_CONFIRM = 0.15   # excess gap above this  → shortcut confirmed → compositor v2
EXCESS_REJECT = 0.05    # excess gap below this  → not separable → arm stays closed
SEEN_BY_851 = 851       # items[:851] were TRAINED ON; everything after is held out


def heldout_pairs(limit: int) -> list[tuple[Path, Path]]:
    """(image, label) for composites the synth851 model never saw."""
    if not MANIFEST.exists():
        raise SystemExit(f"synthetic manifest missing: {MANIFEST}\n"
                         f"  regenerate with: python cp_exp/exp3_gen_synth.py --n 1702")
    items = json.loads(MANIFEST.read_text())["items"]
    held = items[SEEN_BY_851:]
    if not held:
        raise SystemExit(
            f"pool has only {len(items)} items — no held-out composites.\n"
            f"  the probe needs the 1702 pool: python cp_exp/exp3_gen_synth.py --n 1702")
    held = held[:limit]
    return [(Path(it["image"]), Path(it["label"])) for it in held]


def real_pairs(split: dict) -> list[tuple[Path, Path]] | None:
    """None = the normal path (detection_ap uses the full sealed test positives).
    Under TB_SMOKE we subset so a plumbing check never runs a real eval."""
    if not S.SMOKE:
        return None
    return [(splits.tb_image_path(s), splits.label_path(s))
            for s in split["test_positive_ids"][:S.SMOKE_SUBSET]]


def score(weights: Path, split: dict, syn_pairs, imgsz: int) -> dict:
    """Active mAP50 for one checkpoint on (real sealed test, held-out synthetic)."""
    if not weights.exists():
        raise SystemExit(f"weights not found: {weights}")
    model = train_eval.load_best(weights)
    real = metrics.detection_ap(model, imgsz, split, pairs=real_pairs(split))
    syn = metrics.detection_ap(model, imgsz, split, pairs=syn_pairs,
                               root=S.GEN_ROOT / "_eval_probe_synth")
    return {"real": real, "synthetic": syn,
            "real_active": real["active"]["mAP50"],
            "synth_active": syn["active"]["mAP50"],
            "gap": round(syn["active"]["mAP50"] - real["active"]["mAP50"], 4)}


def verdict(excess: float) -> tuple[str, str]:
    if excess > EXCESS_CONFIRM:
        return ("SHORTCUT CONFIRMED",
                "The synth-trained model reads composites far better than the control "
                "does. It learned the composite signature, not just the lesion → build "
                "compositor v2 (tight matte + signed delta + no downscale) and retrain.")
    if excess < EXCESS_REJECT:
        return ("NOT SEPARABLE",
                "The synth-trained model enjoys no more synthetic advantage than a model "
                "that never saw a composite. The compositor is NOT the explanation → the "
                "arm stays closed; move to the two-stage classifier-detector line.")
    return ("INCONCLUSIVE",
            f"Excess gap sits between the pre-registered bounds ({EXCESS_REJECT} to "
            f"{EXCESS_CONFIRM}). Add seeds 1-2 of both checkpoints before deciding.")


def realism_score(pool_manifest: Path, imgsz: int, limit: int) -> None:
    """GATE 1 — score ONLY the champion on a CANDIDATE pool (no trained model needed).

    The champion's Active mAP50 on a candidate pool = a training-free realism score.
    v1 scored 0.136 (the lesion is erased); the real-image ceiling is 0.7625. A v2
    recipe has to climb off 0.136 toward that before any 3-seed GPU run is justified.
    Reads ALL items in the given manifest (a fresh v2 pool, not the trained one)."""
    if not pool_manifest.exists():
        raise SystemExit(f"pool manifest not found: {pool_manifest}")
    items = json.loads(pool_manifest.read_text())["items"]
    if S.SMOKE:
        items = items[:S.SMOKE_SUBSET]
    pairs = [(Path(it["image"]), Path(it["label"])) for it in items[:limit]]
    spec = MODELS["champion_no_synth"]
    print(f"\n████ realism_score (GATE 1) — champion on {len(pairs)} candidate composites "
          f"from {pool_manifest.parent.name} ████")
    print(f"  v1 baseline = 0.136 (lesion erased) · real-image ceiling = {spec['known_real']}\n")
    model = train_eval.load_best(spec["weights"])
    syn = metrics.detection_ap(model, imgsz, splits.build_or_load(), pairs=pairs,
                               root=S.GEN_ROOT / "_eval_probe_pool")
    score_ = syn["active"]["mAP50"]
    verdict_ = ("CLEARS the floor — worth a 3-seed run vs 0.745" if score_ > 0.40
                else "still near the v1 floor — iterate the compositor before any GPU"
                if score_ < 0.25 else "ambiguous — render eyeballs / add composites")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "realism_score.json").write_text(json.dumps(
        {"pool": str(pool_manifest), "n": len(pairs), "champion_active_mAP50": score_,
         "v1_baseline": 0.136, "real_ceiling": spec["known_real"], "verdict": verdict_},
        indent=2))
    print(f"  champion Active mAP50 on this pool = {score_:.4f}")
    print(f"  → {verdict_}\n  → {OUT}/realism_score.json")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=400,
                    help="composites to score (default 400; use 8 for plumbing)")
    ap.add_argument("--imgsz", type=int, default=512)
    ap.add_argument("--pool", type=str, default=None,
                    help="GATE 1: score ONLY the champion on this manifest.json "
                         "(a fresh v2 pool) as a training-free realism score")
    args = ap.parse_args()

    if args.pool:
        realism_score(Path(args.pool), args.imgsz, args.limit)
        return

    split = splits.build_or_load()
    syn_pairs = heldout_pairs(min(args.limit, S.SMOKE_SUBSET) if S.SMOKE else args.limit)
    print(f"\n████ probe_shortcut — {len(syn_pairs)} held-out composites "
          f"(pool items[{SEEN_BY_851}:]), imgsz={args.imgsz}"
          f"{', SMOKE (real leg subset too — numbers are NOT results)' if S.SMOKE else ''} ████")
    print("  judged on Active mAP50 (conf-integrated), gaps not absolutes\n")

    results = {}
    for name, spec in MODELS.items():
        print(f"══ {name} — {spec['note']}")
        r = score(spec["weights"], split, syn_pairs, args.imgsz)
        drift = r["real_active"] - spec["known_real"]
        print(f"   real {r['real_active']:.4f} (known {spec['known_real']:.4f}, "
              f"drift {drift:+.4f}) | synthetic {r['synth_active']:.4f} | "
              f"gap {r['gap']:+.4f}\n")
        r["known_real"], r["drift_vs_known"] = spec["known_real"], round(drift, 4)
        results[name] = r

    excess = round(results["mm_synth851"]["gap"] - results["champion_no_synth"]["gap"], 4)
    tag, reading = verdict(excess)

    lines = [
        "# probe_shortcut — did the synth-trained detector learn the COMPOSITE?",
        f"# {len(syn_pairs)} held-out composites (never trained on) vs the sealed real test.",
        "# Metric: Active mAP50. The synthetic set is intrinsically easier, so the",
        "# CHAMPION (never saw a composite) is the control — only EXCESS gap counts.",
        "",
        f"  {'model':<22}{'real':<10}{'synthetic':<12}{'gap':<10}",
    ]
    for name in ("champion_no_synth", "mm_synth851"):
        r = results[name]
        lines.append(f"  {name:<22}{r['real_active']:<10.4f}{r['synth_active']:<12.4f}"
                     f"{r['gap']:<+10.4f}")
    lines += [
        "",
        f"  EXCESS gap (mm_synth851 - champion) = {excess:+.4f}",
        f"  pre-registered rule: > {EXCESS_CONFIRM} confirm | < {EXCESS_REJECT} reject",
        "",
        f"  VERDICT: {tag}",
        f"  {reading}",
    ]
    text = "\n".join(lines) + "\n"

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.txt").write_text(text)
    (OUT / "metrics.json").write_text(json.dumps({
        "experiment": "probe_shortcut",
        "config": {"n_heldout": len(syn_pairs), "imgsz": args.imgsz,
                   "seen_by_851": SEEN_BY_851, "manifest": str(MANIFEST),
                   "rule": {"confirm_above": EXCESS_CONFIRM, "reject_below": EXCESS_REJECT},
                   "models": {k: str(v["weights"]) for k, v in MODELS.items()}},
        "environment": {"timestamp": datetime.now(timezone.utc).isoformat()},
        "results": results,
        "excess_gap": excess,
        "verdict": tag,
        "reading": reading,
    }, indent=2))
    print(text)
    print(f"→ {OUT}/summary.txt")


if __name__ == "__main__":
    main()
