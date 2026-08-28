# kaggle — remote training

Scripts for the runs the local 6 GB card can't do. Kaggle gives 2×T4 and 12 h a
session; Colab gives one GPU per account, which is how the 3-seed batches ran.

Every script here is **self-contained** — Kaggle has no repo attached, so nothing
imports `source_code`. That duplication is deliberate.

| script | what it does |
|---|---|
| `vindr_pretrain.py` | supervised `yolov8n` pretrain on VinDr-CXR → domain-matched backbone |
| `vindr_retinanet.py` | the same idea for the torchvision arm (RetinaNet on ResNet-50) |
| `byol_pretrain.py` | self-supervised BYOL pretrain on 112k unlabelled NIH chest X-rays |
| `tbx_train.py` | TBX11K detector training, checkpointing to Drive every epoch |
| `tbx_classifier.py` | image-level TB classifier |
| `colab_cell.py` | the one cell to paste into Colab to drive `tbx_train.py` |

## Running one

New notebook → GPU, Internet **on** for the first run so Ultralytics can fetch
`yolov8n.pt`. Attach the dataset, then `%run <script>.py`. Knobs are environment
variables set in a cell beforehand; every script takes `SMOKE=1` for a tiny
plumbing run that proves the wiring without burning a session.

⚠ For `vindr_pretrain.py`, eyeball `/kaggle/working/overlay_check/*.png` after the
smoke run. Boxes must sit on anatomy. If they don't, the CSV↔image coordinate
pairing is wrong — fix the dataset rather than training on garbage.

⚠ `MODEL=yolov8n.pt` is locked. Change the architecture and the backbone weights
will not load downstream.

## Bringing weights back

Checkpoints are gitignored (`*.pt`). Save them under `weights/pretrain/` keeping
the resolution in the name so backbones don't collide, then point a local run at
one — Ultralytics loads the backbone and neck and reinitialises the class head:

```bash
MODEL=weights/pretrain/vindr_supervised_1024_best.pt AUG_LEVEL=mosaic \
  BATCH=16 EPOCHS=200 python source_code/yolo/exp6_init_freeze.py \
  --aug-level mosaic --freeze <depth> --imgsz 1024 --batch 16
```

Score anything trained remotely with the same sealed-test path as every local
run, so the numbers stay comparable:

```bash
python source_code/yolo/eval_weights.py --weights <best.pt> --imgsz 1024 \
  --name <run-name> --meta '{"init":"vindr1024","trained":"colab"}'
```
