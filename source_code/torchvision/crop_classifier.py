"""Active vs Obsolete on lesion CROPS — the labeller the detector lacks.

The single-class detector finds Obsolete lesions fine (coverage 0.973-1.000,
conclusion/oracle_labels.py) but nothing downstream can LABEL them, so Obsolete
scores 0.000 under all-Active inheritance. A perfect classifier would give
Active 0.864 / Obsolete 0.704 — about 9 and 70 points left on the table.

A crop classifier can work where the whole-image one didn't: Active and Obsolete
lesions both live in `tb/`, so the folder an image came from is constant here and
carries no information about the label. It is the one image-level contrast in
TBX11K without that shortcut. A crop also hands the model the lesion instead of
hiding it in a 512² frame (the image classifier managed 0.843 against an 0.826
majority baseline).

🔑🔑 EMIT SOFT SCORES, NOT HARD LABELS. One hard label per box makes Obsolete AP 0
    whenever the argmax is never Obsolete. AP integrates over confidence, so each
    box carries BOTH: (Active, s·P(A)) and (Obsolete, s·P(O)) for detector score s.
    Obsolete AP is then non-zero for any classifier better than chance and degrades
    gracefully. This file only produces P(Obsolete); fusion is in oracle_labels.py.

⛔⛔ AUGMENT BOTH CLASSES IDENTICALLY — never the minority alone. Augmenting only
    Obsolete makes AUGMENTATION ITSELF the class cue: interpolation smoothing,
    rotation border fill and resampling signature all come to mean "Obsolete".
    It breaks either way — matching val augmentation validates beautifully then
    dies on real crops; unmatched, the Obsolete prior collapses at test time.
    Get "more Obsolete" from BALANCED SAMPLING instead: draw it ~4x more often,
    each draw independently augmented, so the minority class gains diversity while
    augmentation stays uncorrelated with the label.

⚠ Select on val AUROC — threshold-free. Fixed-threshold counts on this project are
  noise (four wrong reads so far), and val here is only 181 boxes.

    python source_code/torchvision/crop_classifier.py --epochs 40 --device cuda:0
    TB_SMOKE=1 python source_code/torchvision/crop_classifier.py   # CPU plumbing
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from source_code.common import crops, metrics, settings as S, splits

ACTIVE, OBSOLETE = 0, 1
IMGSZ = 512
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _env(name, default, cast=str):
    return cast(os.environ.get(name, default))


def build_index(stems) -> list[tuple[pathlib.Path, tuple, int]]:
    """(image, box, class) for every GT box in these images. Boxes are in pixels."""
    out = []
    for s in stems:
        img = splits.tb_image_path(s)
        for c, b in metrics._gt_boxes(splits.label_path(s), IMGSZ, IMGSZ):
            out.append((img, b, int(c)))
    return out


class CropDataset:
    """Lesion crops. `train=True` jitters the box (imitating a detector box) and
    applies GEOMETRIC augmentation — identically for both classes, by design."""

    def __init__(self, index, size, train, pad_px, pad_frac, hflip, seed=0,
                 rot90=True, photo=0.0):
        self.index, self.size, self.train = index, size, train
        self.pad_px, self.pad_frac, self.hflip = pad_px, pad_frac, hflip
        self.rot90, self.photo = rot90, photo
        self.rng = np.random.default_rng(seed)
        self._cache = {}

    def __len__(self):
        return len(self.index)

    def _image(self, path):
        if path not in self._cache:
            from torchvision.io import ImageReadMode, read_image
            arr = read_image(str(path), ImageReadMode.RGB).permute(1, 2, 0).numpy()
            if len(self._cache) > 900:          # 799 positives fit; bound it anyway
                self._cache.clear()
            self._cache[path] = arr
        return self._cache[path]

    def __getitem__(self, i):
        import torch
        path, box, cls = self.index[i]
        img = self._image(path)
        h, w = img.shape[:2]
        if self.train:
            box = crops.jitter_box(box, w, h, self.rng)
        patch = crops.crop_array(img, box, self.pad_px, self.pad_frac)

        t = torch.from_numpy(np.ascontiguousarray(patch)).permute(2, 0, 1).float() / 255.0
        t = torch.nn.functional.interpolate(t[None], size=(self.size, self.size),
                                            mode="bilinear", align_corners=False)[0]
        if self.train:
            if self.hflip and self.rng.random() < 0.5:
                t = torch.flip(t, dims=[2])
            if self.rot90:
                k = int(self.rng.integers(0, 4)) if self.rng.random() < 0.5 else 0
                if k:                            # 90-degree turns: no interpolation cost
                    t = torch.rot90(t, k, dims=[1, 2])
            if self.photo > 0.0:
                # Photometric jitter: gamma, contrast about the crop mean, brightness.
                # Drawn from `self.rng`, which never sees `cls` — so the policy is
                # IDENTICAL for both classes, per the docstring's shortcut warning.
                # Clamped before pow: CXR crops contain exact zeros and 0**g is fine
                # but the clamp keeps this safe if the strength is ever learned.
                a = self.photo
                t = t.clamp_min(1e-6).pow(float(np.exp(self.rng.uniform(-a, a))))
                mu = t.mean()
                t = (t - mu) * float(1.0 + self.rng.uniform(-a, a)) + mu
                t = (t + float(self.rng.uniform(-a, a))).clamp(0.0, 1.0)
        mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
        std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
        return (t - mean) / std, cls


# torchvision's resnet_fpn_backbone convention, kept identical so a freeze depth
# means the same thing here as on the detector arm: 5 = everything, 0 = fc only.
FREEZE_ORDER = ["layer4", "layer3", "layer2", "layer1", "conv1"]


def set_trainable(m, trainable_layers: int) -> list[str]:
    """Freeze all but the last `trainable_layers` stages. `fc` always trains."""
    to_train = FREEZE_ORDER[:trainable_layers]
    if "conv1" in to_train:
        to_train = to_train + ["bn1"]            # conv1 and its BN move together
    frozen = []
    for name, p in m.named_parameters():
        stage = name.split(".")[0]
        if stage == "fc" or stage in to_train:
            p.requires_grad_(True)
        else:
            p.requires_grad_(False)
            frozen.append(stage)
    return sorted(set(frozen))


def apply_frozen_bn(m, frozen_stages) -> None:
    """Put BN inside frozen stages back into eval() so running stats stop drifting.

    ⚠ `model.train()` re-enables them every epoch, so this must be re-applied after
      EVERY .train() call, not once at build time. Freezing the weights but letting
      the running stats keep updating is the exact half-measure that has cost this
      project two debugging sessions (RESULTS.md § "BatchNorm, twice").
    """
    import torch
    for name, mod in m.named_modules():
        if name.split(".")[0] in frozen_stages and isinstance(
                mod, torch.nn.modules.batchnorm._BatchNorm):
            mod.eval()


def build_model(init_weights: pathlib.Path | None, device, trainable_layers=5,
                dropout=0.0):
    import torch
    import torchvision
    m = torchvision.models.resnet50()
    if init_weights and str(init_weights).lower() not in ("", "none", "random"):
        # ⚠ A path that was GIVEN but does not exist is a typo, not a control. K1's
        # byolvindr arm silently trained an ImageNet control for exactly this reason
        # (docs/handoff_2026-08-06.md) — so halt instead of falling through.
        if not pathlib.Path(init_weights).exists():
            raise SystemExit(f"HALT: --init-weights {init_weights} does not exist. "
                             f"Pass 'random' if you meant the random-trunk control.")
        ck = torch.load(init_weights, map_location="cpu", weights_only=False)
        sd = ck.get("state_dict", ck)
        body = {k[len("backbone.body."):]: v for k, v in sd.items()
                if k.startswith("backbone.body.")}
        kind = "detector backbone.body.*"
        if not body:
            # A BARE resnet50 trunk (the BYOL artifact ships this way: top-level
            # conv1/bn1/layer1..). Accept it, but only if the keys really are a
            # resnet50 — anything else must still halt rather than load 0 tensors.
            ref = set(torchvision.models.resnet50().state_dict())
            body = {k: v for k, v in sd.items() if k in ref}
            kind = "bare resnet50 trunk"
        if len(body) < 300:
            raise SystemExit(
                f"HALT: {init_weights} yielded only {len(body)} usable trunk tensors "
                f"(expected ~318). This is neither a detector checkpoint nor a "
                f"resnet50 trunk.")
        missing, unexpected = m.load_state_dict(body, strict=False)
        # fc is replaced below, so it is the ONLY thing allowed to be missing.
        assert not unexpected and set(missing) <= {"fc.weight", "fc.bias"}, \
            f"unexpected {unexpected[:5]} / missing {missing[:5]}"
        print(f"[init] {pathlib.Path(init_weights).name} -> {len(body)} tensors "
              f"loaded ({kind})")
    else:
        print("[init] RANDOM trunk — this is a control, not the arm")
    m.fc = torch.nn.Linear(m.fc.in_features, 2)
    if dropout > 0.0:
        # 🔑 Dropout is added as a HOOK plus a parameterless child, never by making
        # `fc` a Sequential. crop_fuse.load_classifier rebuilds `fc` as a bare
        # Linear and calls load_state_dict(strict=True); a Sequential would rename
        # the keys to `fc.1.*` and break every downstream fusion. nn.Dropout has no
        # parameters and no buffers, so the state_dict is byte-identical either way,
        # and registering it as a child is what makes .eval() switch it off.
        m.drop = torch.nn.Dropout(dropout)
        m.fc.register_forward_pre_hook(lambda _mod, inp: (m.drop(inp[0]),))
    frozen = set_trainable(m, trainable_layers)
    n_tr = sum(p.numel() for p in m.parameters() if p.requires_grad)
    print(f"[freeze] trainable_layers={trainable_layers} → frozen {frozen or 'none'}"
          f"  ({n_tr / 1e6:.1f}M / {sum(p.numel() for p in m.parameters()) / 1e6:.1f}M train)")
    return m.to(device), frozen


def auroc(y, p) -> float:
    """Rank-based AUROC, ties averaged. No sklearn dependency."""
    y, p = np.asarray(y), np.asarray(p)
    pos, neg = int((y == 1).sum()), int((y == 0).sum())
    if pos == 0 or neg == 0:
        return float("nan")
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(len(p), float)
    ranks[order] = np.arange(1, len(p) + 1)
    s = np.sort(p)
    i = 0
    while i < len(s):                            # average ranks within tie groups
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + 1 + j + 1) / 2
        i = j + 1
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def evaluate(model, loader, device):
    import torch
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for x, y in loader:
            logit = model(x.to(device))
            ps.append(torch.softmax(logit, 1)[:, OBSOLETE].cpu().numpy())
            ys.append(y.numpy())
    y, p = np.concatenate(ys), np.concatenate(ps)
    pred = (p >= 0.5).astype(int)
    rec_o = float((pred[y == 1] == 1).mean()) if (y == 1).any() else float("nan")
    rec_a = float((pred[y == 0] == 0).mean()) if (y == 0).any() else float("nan")
    return {"auroc": auroc(y, p), "obsolete_recall": rec_o, "active_recall": rec_a,
            "balanced_acc": float(np.nanmean([rec_o, rec_a])), "n": int(len(y))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--epochs", type=int, default=_env("TB_CLS_EPOCHS", 40, int))
    ap.add_argument("--batch", type=int, default=_env("TB_CLS_BATCH", 32, int))
    ap.add_argument("--lr", type=float, default=_env("TB_CLS_LR", 1e-4, float))
    ap.add_argument("--size", type=int, default=_env("TB_CLS_SIZE", 224, int))
    ap.add_argument("--pad-px", type=int, default=_env("TB_CLS_PAD_PX", crops.PAD_PX, int))
    ap.add_argument("--pad-frac", type=float,
                    default=_env("TB_CLS_PAD_FRAC", crops.PAD_FRAC, float))
    ap.add_argument("--hflip", action="store_true", default=True)
    ap.add_argument("--no-hflip", dest="hflip", action="store_false",
                    help="CXRs are anatomically asymmetric — ablate this")
    ap.add_argument("--balanced", action="store_true", default=True)
    ap.add_argument("--no-balanced", dest="balanced", action="store_false")
    ap.add_argument("--rot90", action="store_true", default=True)
    ap.add_argument("--no-rot90", dest="rot90", action="store_false",
                    help="90-degree turns destroy the upright anatomical prior")
    ap.add_argument("--photo", type=float, default=0.0,
                    help="photometric jitter strength (gamma/contrast/brightness), "
                         "0 = off. Applied identically to both classes.")
    ap.add_argument("--trainable-layers", type=int, default=5,
                    choices=[0, 1, 2, 3, 4, 5],
                    help="5 = whole trunk (default, the as-run setting), 0 = fc only")
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--label-smoothing", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0,
                    help="unlike the torchvision DETECTOR path, this arm really does "
                         "seed — replicates here are comparable")
    ap.add_argument("--init-weights",
                    default=str(S.REPO_ROOT / "weights/pretrain/vindr_byolinit_matched_s0.pt"))
    ap.add_argument("--device", default=None)
    ap.add_argument("--name", default="crop_cls_byolvindr_s0")
    args = ap.parse_args()

    import torch
    from torch.utils.data import DataLoader, WeightedRandomSampler

    dev = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    split = splits.build_or_load()
    tr_i, va_i = build_index(split["train_ids"]), build_index(split["val_ids"])
    if S.SMOKE:
        tr_i, va_i, args.epochs = tr_i[:48], va_i[:24], 2

    n_a = sum(1 for *_x, c in tr_i if c == ACTIVE)
    n_o = len(tr_i) - n_a
    print(f"\n████ {args.name}  (size={args.size}, pad=max({args.pad_px}px, "
          f"{args.pad_frac}*side), hflip={args.hflip}, rot90={args.rot90}, "
          f"photo={args.photo}, balanced={args.balanced}, smoke={S.SMOKE}) ████")
    print(f"  reg: trainable_layers={args.trainable_layers} wd={args.weight_decay} "
          f"dropout={args.dropout} label_smoothing={args.label_smoothing} "
          f"epochs={args.epochs} lr={args.lr} seed={args.seed}\n")
    print(f"  train crops {len(tr_i)}  (Active {n_a} / Obsolete {n_o}, "
          f"{n_a / max(n_o, 1):.1f}:1)   val crops {len(va_i)}")

    tr = CropDataset(tr_i, args.size, True, args.pad_px, args.pad_frac, args.hflip,
                     seed=args.seed, rot90=args.rot90, photo=args.photo)
    va = CropDataset(va_i, args.size, False, args.pad_px, args.pad_frac, False,
                     seed=args.seed)

    if args.balanced:
        # Oversample Obsolete to parity. This is what makes Obsolete "appear more
        # times" WITHOUT making augmentation a class cue — each repeat is a fresh
        # random augmentation of the same crop.
        wt = np.array([1.0 / n_a if c == ACTIVE else 1.0 / max(n_o, 1) for *_x, c in tr_i])
        sampler = WeightedRandomSampler(torch.as_tensor(wt, dtype=torch.double),
                                        num_samples=len(tr_i), replacement=True)
        tl = DataLoader(tr, batch_size=args.batch, sampler=sampler, num_workers=0)
    else:
        tl = DataLoader(tr, batch_size=args.batch, shuffle=True, num_workers=0)
    vl = DataLoader(va, batch_size=args.batch, shuffle=False, num_workers=0)

    model, frozen = build_model(args.init_weights, dev, args.trainable_layers,
                                args.dropout)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))
    lossf = torch.nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    out = S.RESULTS_ROOT / args.name
    out.mkdir(parents=True, exist_ok=True)
    best, best_ep, hist = -1.0, -1, []
    for ep in range(1, args.epochs + 1):
        model.train()
        apply_frozen_bn(model, frozen)           # .train() just re-enabled them
        t0, tot, nb = time.time(), 0.0, 0
        for x, y in tl:
            opt.zero_grad(set_to_none=True)
            loss = lossf(model(x.to(dev)), y.to(dev))
            loss.backward()
            opt.step()
            tot += float(loss.detach())
            nb += 1
        sched.step()
        m = evaluate(model, vl, dev)
        hist.append({"epoch": ep, "loss": tot / max(nb, 1), **m})
        star = ""
        if m["auroc"] == m["auroc"] and m["auroc"] > best:
            best, best_ep, star = m["auroc"], ep, "  ← best"
            torch.save({"state_dict": model.state_dict(), "size": args.size,
                        "pad_px": args.pad_px, "pad_frac": args.pad_frac,
                        "arch": "resnet50", "classes": ["active", "obsolete"]},
                       out / "best.pt")
        print(f"[ep {ep:3d}/{args.epochs}] loss={tot / max(nb, 1):.4f} "
              f"val_auroc={m['auroc']:.4f} obs_rec={m['obsolete_recall']:.3f} "
              f"act_rec={m['active_recall']:.3f}  {time.time() - t0:4.0f}s{star}")

    (out / "history.jsonl").write_text("\n".join(json.dumps(h) for h in hist))
    (out / "metrics.json").write_text(json.dumps(
        {"name": args.name, "best_val_auroc": best, "best_epoch": best_ep,
         "config": vars(args) | {"train_active": n_a, "train_obsolete": n_o},
         "history": hist}, indent=2, default=str))
    print(f"\n  best val AUROC {best:.4f} @ ep{best_ep}  →  {out}/best.pt")


if __name__ == "__main__":
    main()
