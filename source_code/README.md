# source_code

Three packages: shared code, and one per detector family.

    common/       data prep, the frozen split, augmentation, metrics
    yolo/         Ultralytics YOLOv8 — the training harness and exp1-exp12
    torchvision/  RetinaNet / Faster R-CNN, plus the crop classifier
    ap_compare.py scores both families through one AP implementation

Scripts put the repo root on `sys.path` and import absolutely:

```python
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from source_code.common import settings as S, splits, metrics
```

⚠ `torchvision/` is only ever imported as `source_code.torchvision`. A directory
named `torchvision` sitting directly on `sys.path` shadows the real PyTorch
library as an empty namespace package — `import torchvision` then succeeds and
`torchvision.models` does not exist. The nesting is what prevents that.

## Running things

Everything reads paths from `common/settings.py` and is overridable by env var:

    TB_DATA_ROOT     TBX11K root (read-only, never written)
    TB_GEN_ROOT      generated labels + splits.json      default yolo_datasets/
    TB_RESULTS_ROOT  per-run outputs                     default results/

```bash
python source_code/yolo/exp1_yolo_baseline.py --imgsz 512
python source_code/torchvision/retinanet.py --epochs 40
TB_SMOKE=1 python source_code/yolo/exp1_yolo_baseline.py   # plumbing, CPU, minutes
```

`TB_SMOKE=1` runs 1-2 epochs on a tiny subset. It exercises the whole path —
data, split, train, sealed eval, metrics — without being a real run.

## Two things that will cost you a session

**`splits.json` is frozen.** Built once, never regenerated; the on-disk file is
the authority. It is the reference split for every experiment, and rebuilding
does not reproduce it (the shuffle seeds off `hash(sig)`, which Python randomises
per process). 240 ids are reserved in the sealed test set — any experiment adding
negatives to training must exclude them.

**Boxes come from the COCO JSON, not the VOC XML.** The JSON is in 512×512 coords
and matches the images. The XML is at original clinical resolution (~2840 px), so
feeding it to a 512 px image produces silently wrong boxes.
