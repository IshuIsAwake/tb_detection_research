"""Shared code: data prep, the frozen split, augmentation, metrics.

Code only — every generated artifact (converted labels, splits.json, data.yaml,
materialised dataset trees, per-run results) lives outside this package, under
`yolo_datasets/` (rebuildable) or `results/` (per run).

Scripts reach this package through a path shim that puts the repo root on
sys.path:

    import sys, pathlib
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
    from source_code.common import settings, convert, splits, metrics
"""
