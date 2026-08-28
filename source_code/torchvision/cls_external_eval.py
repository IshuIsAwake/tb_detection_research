"""
cls_external_eval.py — how often is the stage-1 classifier simply RIGHT?

Straight argmax accuracy, in-domain and then on external sources. The classifier
scored AUROC 1.000 tb-vs-sick on the sealed TBX11K test set and rejected 100% of
healthy and 100% of sick at 100% sensitivity. `conclusion/shortcut_probe.py` shows
that in TBX11K the label IS the folder, and the folders are separable from
background corner pixels alone (AUROC 0.82, no anatomy). The probe proves such a
shortcut exists; it cannot prove the network used it. This script is the test that
can — the same checkpoint, re-scored on `imgs/extra/` (Montgomery, Shenzhen,
da+db), where TB and normal share a source so provenance cannot carry the label.

    in-domain accuracy stays ~1.0, external collapses  -> the score was provenance
    external holds high                                -> it learned pathology

What is reported:

  TBX11K sealed test   full 4-way confusion matrix, overall correct/total, recall
                       per class, TB-vs-rest as a binary, and active-vs-obsolete
                       on the TB images only.
  external sources     TB/normal is the ONLY label these carry, so the 4-way head
                       is collapsed: predicted TB = argmax in {active, obsolete}.
                       Reported per source and pooled, with a breakdown of which
                       of the four classes the TB images were actually assigned.

⚠ Caveats to read WITH the numbers, not after them:

- Argmax accuracy is a fixed-threshold metric, and this project has misread
  fixed-threshold numbers four times (see the objective/method notes). It is the
  right metric HERE because argmax is the classifier's actual deployed decision —
  but do not read small differences between runs off it.
- External sets are TB-vs-**normal**: no sick-non-TB group, so this is the EASY
  contrast, easier than the in-domain tb-vs-sick number. A model that drops here
  has no excuse; one that holds here still has not faced TB-vs-other-pathology.
- Montgomery (73) and da+db (72) are small; shenzhen (327) is load-bearing.
- The external images went through TBX11K's own 512² downsampling, so preprocessing
  matches training. That removes a confound rather than adding one.
- "normal" externally means "not TB", so a normal image called `sick_non_tb`
  counts as CORRECT — the label granularity to say otherwise does not exist.

Inference only; ~830 images, a couple of minutes on a 3050 and fine on CPU.

    python source_code/torchvision/cls_external_eval.py \
        --weights results/cls_imagenet_control/best.pt
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from source_code.common import external_sets, settings as S  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[2]


def _load_classifier_module():
    """Import kaggle/tbx_classifier.py by path.

    Reused rather than reimplemented on purpose: the eval transform (resize,
    ToTensor, ImageNet normalisation) must match training EXACTLY or this measures
    preprocessing drift instead of generalisation. `kaggle/` is not a package."""
    path = REPO / "kaggle" / "tbx_classifier.py"
    if not path.exists():
        raise SystemExit(f"classifier not found at {path}")
    spec = importlib.util.spec_from_file_location("tbx_classifier", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@torch.no_grad()
def predict(model, paths, tc, imgsz, device, batch, workers) -> np.ndarray:
    """Softmax probabilities, [N, 4]."""
    from torch.utils.data import DataLoader

    ds = tc.CxrSet([(p, 0) for p in paths], imgsz, train=False)
    out = []
    for x, _ in DataLoader(ds, batch_size=batch, shuffle=False, num_workers=workers):
        out.append(torch.softmax(model(x.to(device)), 1).cpu().numpy())
    return np.concatenate(out)


def confusion(y_true: np.ndarray, y_pred: np.ndarray, k: int) -> list[list[int]]:
    m = np.zeros((k, k), int)
    for t, p in zip(y_true, y_pred):
        m[t, p] += 1
    return m.tolist()


def pct(x: float) -> str:
    return f"{100 * x:5.1f}%"


def main() -> None:
    ap = argparse.ArgumentParser(description="Accuracy of the stage-1 classifier, in-domain vs external.")
    ap.add_argument("--weights", required=True, help="classifier best.pt")
    ap.add_argument("--device", default=None)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--imgsz", type=int, default=512)
    ap.add_argument("--out", default=None, help="results dir (default: results/cls_external)")
    ap.add_argument("--limit", type=int, default=0,
                    help="use only N images per class/source — PLUMBING SMOKE ONLY, "
                         "the numbers it prints are not results")
    args = ap.parse_args()
    if args.limit:
        print(f"⚠ --limit {args.limit}: smoke mode, numbers below are NOT results\n")

    tc = _load_classifier_module()
    external_sets.assert_disjoint_from_split()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    C = tc.CLASSES

    ck = torch.load(args.weights, map_location="cpu", weights_only=False)
    sd = ck.get("state_dict", ck)
    if any(k.startswith(("backbone.", "head.")) for k in sd):
        raise SystemExit(
            f"{args.weights} looks like a DETECTOR checkpoint (backbone./head. keys), "
            f"not the 4-class classifier. The classifier's best.pt is written to "
            f"results/<run>/best.pt by kaggle/tbx_classifier.py.")

    from torchvision import models
    import torch.nn as nn
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(C))
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise SystemExit(f"checkpoint does not fit resnet50+{len(C)}-way head: "
                         f"{len(missing)} missing, {len(unexpected)} unexpected")
    model.to(device).eval()
    print(f"loaded {args.weights}\n  epoch {ck.get('epoch')}  init "
          f"{ck.get('init', {}).get('init')}  device {device}\n")

    # ── 1. in-domain: the sealed TBX11K test set ──────────────────────────────
    sealed = tc.build_sets(False)["test"]
    if args.limit:      # keep every class present or the confusion matrix is degenerate
        sealed = [it for k in range(len(C))
                  for it in [i for i in sealed if i[1] == k][:args.limit]]
    y = np.array([l for _, l in sealed])
    P = predict(model, [p for p, _ in sealed], tc, args.imgsz, device, args.batch, args.workers)
    pred = P.argmax(1)
    cm = confusion(y, pred, len(C))

    print(f"══ TBX11K SEALED TEST  (n={len(y)}) ══\n")
    print("  " + "true \\ pred".ljust(14) + "".join(f"{c:>13}" for c in C) + "     recall")
    for i, c in enumerate(C):
        row = cm[i]
        rec = row[i] / max(1, sum(row))
        print(f"  {c:<14}" + "".join(f"{v:>13}" for v in row) + f"   {pct(rec)}")
    overall = float((pred == y).mean())
    print(f"\n  4-way correct / total      {int((pred == y).sum())}/{len(y)}   {pct(overall)}")

    is_tb, pred_tb = y >= 2, pred >= 2
    tb_acc = float((pred_tb == is_tb).mean())
    sens = float(pred_tb[is_tb].mean())
    spec = float((~pred_tb[~is_tb]).mean())
    print(f"  TB vs not-TB (binary)      {int((pred_tb == is_tb).sum())}/{len(y)}   {pct(tb_acc)}"
          f"   sens {pct(sens)}  spec {pct(spec)}")
    ao = P[is_tb][:, 2:].argmax(1) + 2
    ao_acc = float((ao == y[is_tb]).mean())
    print(f"  active vs obsolete         {int((ao == y[is_tb]).sum())}/{int(is_tb.sum())}"
          f"   {pct(ao_acc)}   <- the only contrast INSIDE one folder")

    in_domain = {
        "n": len(y), "classes": C, "confusion": cm,
        "accuracy_4way": round(overall, 4),
        "recall_per_class": {c: round(cm[i][i] / max(1, sum(cm[i])), 4) for i, c in enumerate(C)},
        "tb_binary": {"accuracy": round(tb_acc, 4), "sensitivity": round(sens, 4),
                      "specificity": round(spec, 4)},
        "active_vs_obsolete_acc": round(ao_acc, 4),
    }

    # ── 2. external sources ───────────────────────────────────────────────────
    items = external_sets.load()
    if args.limit:
        items = [it for src in external_sets.SOURCES for grp in (0, 1)
                 for it in [i for i in items if i[2] == src and i[1] == grp][:args.limit]]
    Pe = predict(model, [p for p, _, _ in items], tc, args.imgsz, device, args.batch, args.workers)
    pe = Pe.argmax(1)
    ye = np.array([l for _, l, _ in items])          # 1 = TB, 0 = normal
    se = np.array([s for _, _, s in items])
    pe_tb = pe >= 2

    print(f"\n══ EXTERNAL SOURCES  (TB vs normal — the 4-way head collapsed) ══\n")
    print(f"  {'source':<12}{'n':>5}{'correct':>10}{'acc':>9}{'sens(TB)':>11}{'spec':>9}")
    rows = []
    for src in list(external_sets.SOURCES) + ["ALL"]:
        sel = np.ones(len(ye), bool) if src == "ALL" else (se == src)
        if not sel.any():
            continue
        t, p = ye[sel].astype(bool), pe_tb[sel]
        acc = float((p == t).mean())
        sn = float(p[t].mean()) if t.any() else float("nan")
        sp = float((~p[~t]).mean()) if (~t).any() else float("nan")
        rows.append({"source": src, "n": int(sel.sum()), "n_tb": int(t.sum()),
                     "correct": int((p == t).sum()), "accuracy": round(acc, 4),
                     "sensitivity_tb": round(sn, 4), "specificity_normal": round(sp, 4),
                     "tb_predicted_as": {C[k]: int((pe[sel][t] == k).sum()) for k in range(len(C))},
                     "normal_predicted_as": {C[k]: int((pe[sel][~t] == k).sum()) for k in range(len(C))}})
        r = rows[-1]
        mark = "  <- pooled" if src == "ALL" else ""
        print(f"  {src:<12}{r['n']:>5}{r['correct']:>10}{pct(acc):>9}{pct(sn):>11}{pct(sp):>9}{mark}")

    print(f"\n  What the external TB images were actually called:")
    for r in rows:
        if r["source"] == "ALL":
            print(f"    {r['tb_predicted_as']}")

    out_dir = pathlib.Path(args.out) if args.out else S.RESULTS_ROOT / "cls_external"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "external_eval.json").write_text(json.dumps({
        "weights": str(args.weights),
        "checkpoint": {k: ck[k] for k in ("epoch", "init") if k in ck},
        "in_domain_sealed": in_domain,
        "external": rows,
        "counts": external_sets.counts(items),
        "caveats": [
            "argmax accuracy is a fixed-threshold metric; valid here because argmax is the "
            "deployed decision, but do not read small run-to-run differences off it",
            "external sets are TB-vs-normal only (no sick-non-TB) — the EASY contrast",
            "montgomery n=73 and da_db n=72 are small; shenzhen n=327 is load-bearing",
            "externally 'normal' means 'not TB', so a normal image called sick_non_tb counts "
            "as correct",
        ],
    }, indent=2))
    print(f"\n→ {out_dir / 'external_eval.json'}")

    pooled = [r for r in rows if r["source"] == "ALL"][0]
    print(f"\n  in-domain TB-vs-not-TB {pct(tb_acc)}  →  external {pct(pooled['accuracy'])}"
          f"   ({pct(pooled['accuracy'] - tb_acc)} change)")
    print("  Both are TB vs non-TB, so this pair is the fair comparison.")
    print("  A large drop means the in-domain score was provenance, not pathology.")


if __name__ == "__main__":
    main()
