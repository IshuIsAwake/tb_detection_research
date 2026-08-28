"""external_localize.py — does the detector work OUTSIDE TBX11K?

Every AP number in this project is measured on TBX11K positives. This is the first
test of the detector on another source, and it uses two signals that need no boxes:

  1. LOCALISATION (Shenzhen, 102 images).  The radiologist note names a side
     ("PTB in the right upper field"). Does the detector's TOP-1 box land there?
     ⚠⚠ Patient RIGHT == image LEFT — see source_code/common/clinical_text.py. The
     convention is asserted at startup, not trusted.

  2. THE GATE (all 3 sources, 472 images).  Max box confidence per image as an
     image-level TB score, AUROC against the source's own normals. This is a
     PROVENANCE-FREE gate number: TB and normal share an acquisition pipeline
     inside each source, so the folder shortcut that destroyed the image-level
     classifier (1.000 in-domain -> 52.3% external) cannot operate here.
     🔑 The detector also *cannot* have learned that shortcut — it trained on `tb/`
     only, so it never saw a negative with a label. That is a stronger claim than
     the classifier can make, and this measures whether it cashes out.

⚠⚠ THE BASELINE IS NOT 50%. Of the 102 side-labelled Shenzhen cases, 70 expect
   image-left. A detector that always fires left scores 68.6% having learned
   nothing. Both the majority baseline and the detector's own side-bias are
   reported, and the binomial p-value is against the MAJORITY rate, not 0.5.

⚠ Localisation here measures WHERE, not WHETHER: a model spraying boxes everywhere
  would satisfy any side. That is why only the TOP-1 box per image is scored.

The user runs GPU. This caches preds, so re-analysis is free:
    python source_code/torchvision/external_localize.py --models "kornia=retinanet:<best.pt>" --device cuda:0
    python source_code/torchvision/external_localize.py --from-cache          # CPU re-read
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from source_code.common import clinical_text as CT, external_sets as E, settings as S
from source_code.torchvision import tv_detect as T

READINGS = {"shenzhen": pathlib.Path("data_external/shenzhen/ClinicalReadings"),
            "montgomery": pathlib.Path("data_external/montgomery/ClinicalReadings")}


def binom_p(k: int, n: int, p: float) -> float:
    """One-sided P(X >= k) for X~Bin(n,p). Exact; n is ~100 here."""
    if n == 0:
        return float("nan")
    return float(sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i)
                     for i in range(k, n + 1)))


def auroc(y, s) -> float:
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    pos, neg = int((y == 1).sum()), int((y == 0).sum())
    if not pos or not neg:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    r = np.empty(len(s), float)
    r[order] = np.arange(1, len(s) + 1)
    sv, i = np.sort(s), 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        if j > i:
            r[order[i:j + 1]] = (i + 1 + j + 1) / 2
        i = j + 1
    return float((r[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def read_note(source: str, stem: str) -> str | None:
    d = READINGS.get(source)
    f = d / f"{stem}.txt" if d else None
    return f.read_text(errors="ignore") if f and f.exists() else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="*", default=None, help="name=kind:path")
    ap.add_argument("--from-cache", action="store_true")
    ap.add_argument("--name", default="external_localize")
    ap.add_argument("--imgsz", type=int, default=512)
    ap.add_argument("--margin-frac", type=float, default=0.05,
                    help="fraction of width around the midline where a box abstains")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    CT.assert_laterality_convention()
    print("✓ laterality convention asserted (patient RIGHT == image LEFT)")

    E.assert_disjoint_from_split()
    items_ext = E.load()
    out_dir = S.RESULTS_ROOT / args.name
    cache_dir = out_dir / "preds"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # infer_per_image wants (img, label, group); externals have no boxes -> label None.
    # `group` carries source+label so the analysis can split it back out.
    items = [(pathlib.Path(p), None, f"{src}:{lab}") for p, lab, src in items_ext]
    stems = [pathlib.Path(p).stem for p, _l, _s in items_ext]
    widths = {}
    from PIL import Image
    for p, _l, _s in items_ext:                       # header read only, no decode
        widths[pathlib.Path(p).stem] = Image.open(p).size[0]

    models = {}
    if args.models:
        for spec in args.models:
            n, rest = spec.split("=", 1)
            kind, path = rest.split(":", 1)
            models[n] = (kind, path)
    elif args.from_cache:
        models = {p.stem: ("cached", None) for p in sorted(cache_dir.glob("*.json"))}
    if not models:
        sys.exit("no models — pass --models name=kind:path, or --from-cache")

    report = {}
    for name, (kind, path) in models.items():
        cache = cache_dir / f"{name}.json"
        if args.from_cache or kind == "cached":
            if not cache.exists():
                print(f"  {name}: SKIP, no cache"); continue
            per_image = T.load_per_image(cache)
        else:
            per_image = T.per_image_for(kind, path, items, args.imgsz, args.device)
            T.dump_per_image(per_image, cache)
        print(f"\n████ {name} — {len(per_image)} external images ████")

        # ── 1. the gate: max box confidence as an image-level TB score ──────────
        gate = {}
        for src in ("shenzhen", "montgomery", "da_db"):
            ys, ss = [], []
            for im, (_p, lab, s) in zip(per_image, items_ext):
                if s != src:
                    continue
                ys.append(int(lab))
                ss.append(max((c for _cl, c, _b in im["preds"]), default=0.0))
            gate[src] = {"auroc": auroc(ys, ss), "n": len(ys), "tb": int(sum(ys))}
        ys = [int(l) for _p, l, _s in items_ext]
        ss = [max((c for _cl, c, _b in im["preds"]), default=0.0) for im in per_image]
        gate["pooled"] = {"auroc": auroc(ys, ss), "n": len(ys), "tb": int(sum(ys))}

        print("\n── gate: TB vs normal WITHIN each source (provenance-free)")
        for src, g in gate.items():
            print(f"   {src:11s} AUROC {g['auroc']:.4f}   (n={g['n']}, TB={g['tb']})")
        print("   ⚠ TB-vs-NORMAL only — the easy contrast. Says nothing about "
              "TB-vs-other-pathology.")

        # ── 2. localisation against the note's stated side ──────────────────────
        hits = miss = abstain_box = 0
        exp_counts = {"left": 0, "right": 0}
        det_left = det_n = 0
        for im, stem, (_p, lab, src) in zip(per_image, stems, items_ext):
            if lab != 1:
                continue
            top = max(im["preds"], key=lambda p: p[1], default=None)
            if top is not None:
                h = CT.box_image_half(top[2], widths[stem], args.margin_frac)
                det_n += 1
                det_left += (h == "left")
            if src != "shenzhen":
                continue
            note = read_note(src, stem)
            side = CT.laterality(note) if note else None
            want = CT.expected_image_half(side) if side else None
            if want is None or top is None:
                continue
            exp_counts[want] += 1
            got = CT.box_image_half(top[2], widths[stem], args.margin_frac)
            if got is None:
                abstain_box += 1
            elif got == want:
                hits += 1
            else:
                miss += 1

        n = hits + miss
        maj = max(exp_counts.values()) / sum(exp_counts.values()) if sum(exp_counts.values()) else float("nan")
        acc = hits / n if n else float("nan")
        p = binom_p(hits, n, maj) if n else float("nan")
        print(f"\n── localisation: top-1 box vs the note's side (Shenzhen)")
        print(f"   scored {n}  (+{abstain_box} abstained: box on the midline)")
        print(f"   expected image-left {exp_counts['left']} · image-right {exp_counts['right']}")
        print(f"   ACCURACY          {acc:.4f}  ({hits}/{n})")
        print(f"   majority baseline {maj:.4f}   ← beat THIS, not 0.5")
        print(f"   detector side-bias {det_left}/{det_n} top-1 boxes image-left "
              f"({det_left / max(det_n, 1):.3f})")
        print(f"   binomial P(X>={hits} | p={maj:.3f}) = {p:.4g}")

        report[name] = {"gate": gate,
                        "localisation": {"n": n, "hits": hits, "abstained": abstain_box,
                                         "accuracy": acc, "majority_baseline": maj,
                                         "binom_p_vs_majority": p,
                                         "expected": exp_counts,
                                         "detector_left_frac": det_left / max(det_n, 1)}}

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2))
    print(f"\n→ {out_dir}/metrics.json\n→ {cache_dir}/ (re-analyse with --from-cache)")


if __name__ == "__main__":
    main()
