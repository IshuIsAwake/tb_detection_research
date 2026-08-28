"""
external_sets.py — the external CXR sources TBX11K bundles under `imgs/extra/`.

TBX11K ships slices of three other TB datasets, already downsampled to 512² by
its own pipeline: Montgomery (`MCUCXR_*`), Shenzhen (`CHNCXR_*`) and a third pair
under `da+db/`. They carry **image-level TB/normal labels only, no boxes**, so
they are an image-level test set — never a detection one.

Why they matter more than "extra data": in TBX11K proper the label is perfectly
confounded with the FOLDER (`tb/` vs `sick/` vs `health/`), and those folders are
separable from background pixels alone — see `conclusion/shortcut_probe.py`. Here
TB and normal live in the *same* source and share an acquisition pipeline, so a
model cannot read provenance instead of pathology. That makes them the honest
check on any image-level claim this project makes.

⚠ They are TB-vs-**normal** only — there is no sick-non-TB group — so they test
the EASY contrast. A model that drops here has no excuse; a model that holds here
has still not been tested on TB-vs-other-pathology.

    from source_code.common import external_sets
    items = external_sets.load()                 # [(path, label, source), ...]
    external_sets.assert_disjoint_from_split()   # halts on leakage
"""

from __future__ import annotations

from pathlib import Path

from . import settings as S

EXTRA_ROOT = S.IMGS_ROOT / "extra"

# label 1 = TB, 0 = normal. Montgomery/Shenzhen encode it in the filename suffix
# (`_1` / `_0`); da+db uses a `p`/`n` stem prefix.
SOURCES = ("montgomery", "shenzhen", "da_db")


def _classify(p: Path) -> tuple[str, int] | None:
    """(source, label) for an external image, or None if it is not one."""
    if p.name.startswith("MCUCXR_"):
        return "montgomery", int(p.stem.endswith("_1"))
    if p.name.startswith("CHNCXR_"):
        return "shenzhen", int(p.stem.endswith("_1"))
    if "da+db" in p.parts:
        if p.stem[:1] in ("p", "n"):
            return "da_db", int(p.stem.startswith("p"))
    return None


def load(sources: tuple[str, ...] = SOURCES) -> list[tuple[str, int, str]]:
    """(path, label, source) for every external image. Sorted, so runs align."""
    if not EXTRA_ROOT.exists():
        raise SystemExit(
            f"no external images at {EXTRA_ROOT} — TBX11K ships them under "
            f"imgs/extra/. Check TB_DATA_ROOT.")
    out = []
    for p in sorted(EXTRA_ROOT.rglob("*.png")):
        got = _classify(p)
        if got and got[0] in sources:
            out.append((str(p), got[1], got[0]))
    if not out:
        raise SystemExit(f"found no labelled external images under {EXTRA_ROOT}")
    return out


def counts(items: list[tuple[str, int, str]] | None = None) -> dict[str, dict[str, int]]:
    items = load() if items is None else items
    out: dict[str, dict[str, int]] = {}
    for _, lab, src in items:
        d = out.setdefault(src, {"tb": 0, "normal": 0})
        d["tb" if lab else "normal"] += 1
    return out


def assert_disjoint_from_split() -> None:
    """HALT if any external id is also in the frozen split.

    exp9 verified this once by hand; it is asserted here because the whole value
    of these images is that no model in this project has trained on them. A quiet
    overlap would turn the external check — the one number meant to be immune to
    our own leakage — into another in-domain score."""
    import json

    if not S.SPLITS_JSON.exists():
        return                       # nothing to contradict yet
    sp = json.loads(S.SPLITS_JSON.read_text())
    used = set()
    for k in ("train_ids", "val_ids", "test_positive_ids"):
        used |= set(sp.get(k, []))
    for grp in sp.get("blackbox_negative_ids", {}).values():
        used |= set(grp)
    bad = sorted({Path(p).stem for p, _, _ in load()} & used)
    if bad:
        raise SystemExit(
            f"LEAK: {len(bad)} external ids are also in the frozen split "
            f"({', '.join(bad[:5])}…). These images are only meaningful as data no "
            f"model here has seen. Refusing to report an external number.")
