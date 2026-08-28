# Tuberculosis detection on chest X-rays

Finding TB lesions in chest X-rays, and testing whether the result survives
contact with data from other hospitals.

The short version: a **lesion detector transfers across datasets where an
image-level classifier collapses to chance**. The classifier appeared to score
1.000 in-domain, but it was reading which folder an image came from rather than
the disease. The detector, trained only on positive images, never had that
shortcut available — and it holds up on three external sources it has never seen.

Numbers and caveats: [`RESULTS.md`](RESULTS.md).
Full write-up: [`Ishan_PS2_thesis_report.docx`](Ishan_PS2_thesis_report.docx).

## Layout

    source_code/   the harness — common/, yolo/, torchvision/
    cp_exp/        synthetic copy-paste (closed, negative)
    kaggle/        remote training scripts for runs a 6 GB card can't do
    docs/          dataset survey, method notes, literature, full results log
    outputs.ipynb  figures and tables

## Data

[TBX11K](https://github.com/yun-liu/Tuberculosis) (CC BY 4.0) — 11,200 chest
X-rays, 799 of them carrying TB lesion boxes. Not in this repo: download it and
put it at `data/TBX11K/`.

That 799 is the whole story. Every modelling lever we tried — resolution,
capacity, architecture family, pretraining chain, synthetic augmentation — is
exhausted, and the binding constraint is recall on a small number of labelled
positives, not the model.

## Running an experiment

```bash
python source_code/yolo/exp1_yolo_baseline.py --imgsz 512
python source_code/torchvision/retinanet.py --epochs 40

TB_SMOKE=1 python source_code/yolo/exp1_yolo_baseline.py   # plumbing check, CPU
```

`TB_SMOKE=1` runs the entire path — data prep, frozen split, training, sealed
evaluation, metrics — on a tiny subset in a couple of minutes. Use it to check
wiring before committing a GPU.

See [`source_code/README.md`](source_code/README.md) for the import convention and
the two invariants worth knowing before changing anything.
