"""A learnable photometric front-end for the torchvision detectors.

Three scalars (gamma, contrast, unsharp strength) applied to the [0,1] image
before the detector's own transform, trained end-to-end on the detector's
TRAINING loss:

    x -> gamma -> contrast (about the per-image mean) -> unsharp mask -> detector

Expect a TIE against the no-kornia control (n=1 per cell, sigma ~ 0.010, bar
±0.025). The deliverable is an honest measurement — a delta of 0.01 is not a win.

🔑 d/dgamma of x**gamma is x**gamma * ln(x) — NaN at x == 0, and chest X-rays are
   full of exact-zero pixels. The loss stays finite while the GRADIENT goes NaN,
   so every parameter turns NaN and the run dies an epoch later looking like
   ordinary divergence. `_EPS` is the whole fix; do not remove it.
🔑 Parameters are raw and unbounded; tanh imposes the range. Raw 0 == identity, so
   a kornia run and its control start from the same image (max |delta| 1e-6).
⚠ Trained on the training loss only — no bilevel search. The 119-image val set has
  exactly one job, selecting best.pt; searching a policy against it spends that
  signal twice. This is what rules out AutoAugment/DADA here, not compute.
⚠ Photometric only. Nothing moves a pixel, so boxes need no warping. A geometric
  version would have to transform the targets by the same sampled parameters.
⚠ Runs in fp32 with autocast disabled — fp16 `pow` is not worth the risk on an arm
  with a documented overflow cliff (see tv_detect.train's amp note).
⚠ Imports torch and kornia at MODULE level. Import this lazily, inside a function,
  so a run without --kornia never needs kornia installed.
⛔ NEVER put this on the BYOL stage. BYOL rewards invariance to the augmentation,
   so minimising its loss w.r.t. the augmentation has a degenerate optimum: the
   identity. It would need an adversarial (maximise) formulation.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

# Sane ranges, fixed a priori. There is no validation budget to tune them (see
# above), so they are chosen to bracket what a radiographer would accept as the same
# image: +-50% on the tone curve, and an unsharp strength of 1.0, already at the
# strong end of clinical sharpening.
GAMMA_LOG_MAX = math.log(1.5)      # gamma    in [1/1.5, 1.5], geometric about 1
CONTRAST_LOG_MAX = math.log(1.5)   # contrast in [1/1.5, 1.5], geometric about 1
SHARPEN_MAX = 1.0                  # strength in [-1, 1]; negative = smoothing

# Unsharp-mask scale. NOT learned — a learnable sigma is differentiable in kornia,
# but it adds a fourth parameter to a method whose whole claim is that it is small
# and honestly measured. sigma=2 px at 512 emphasises structure of roughly 5-15 px,
# i.e. nodule scale on this dataset, rather than the sensor noise sigma=1 would boost.
BLUR_KERNEL = 9
BLUR_SIGMA = 2.0

_EPS = 1e-6                        # see the gamma landmine above


class KorniaFrontEnd(nn.Module):
    """Learnable photometric preprocessing. Input and output are [0,1] images —
    either a [B,C,H,W] tensor or the LIST of [C,H,W] tensors torchvision detectors
    take. Built by `attach()`, never instantiated directly by an experiment."""

    def __init__(self):
        super().__init__()
        # All three start at 0 => exactly the identity (see the docstring).
        self.raw_gamma = nn.Parameter(torch.zeros(()))
        self.raw_contrast = nn.Parameter(torch.zeros(()))
        self.raw_sharpen = nn.Parameter(torch.zeros(()))

    # ── resolved (bounded) values ────────────────────────────────────────────
    @property
    def gamma(self):
        return torch.exp(GAMMA_LOG_MAX * torch.tanh(self.raw_gamma))

    @property
    def contrast(self):
        return torch.exp(CONTRAST_LOG_MAX * torch.tanh(self.raw_contrast))

    @property
    def sharpen(self):
        return SHARPEN_MAX * torch.tanh(self.raw_sharpen)

    def values(self) -> dict:
        """The three resolved values, as floats — for the per-epoch history row.
        Logging the RAW parameters instead would be useless: raw 3.0 and raw 30.0 are
        the same transform, so only the resolved value reveals saturation."""
        with torch.no_grad():
            return {"gamma": round(float(self.gamma), 5),
                    "contrast": round(float(self.contrast), 5),
                    "sharpen": round(float(self.sharpen), 5)}

    def spec(self) -> dict:
        """Everything metrics.json needs to reproduce the learned transform."""
        return {"ops": "gamma -> contrast(about per-image mean) -> unsharp mask",
                "values": self.values(),
                "ranges": {"gamma": [round(1 / 1.5, 4), 1.5],
                           "contrast": [round(1 / 1.5, 4), 1.5],
                           "sharpen": [-SHARPEN_MAX, SHARPEN_MAX]},
                "blur_kernel": BLUR_KERNEL, "blur_sigma": BLUR_SIGMA,
                "trained_on": "training loss only (no val search, no bilevel)"}

    # ── transform ────────────────────────────────────────────────────────────
    # ⛔ DO NOT NAME THIS `_apply`. `nn.Module._apply` is the internal recursion
    # behind .to()/.cuda()/.float(), so shadowing it makes `front.to(device)` call
    # this with a *function* argument and die on `x.device`. Cost: one test run.
    def _transform(self, x):
        import kornia

        with torch.amp.autocast(x.device.type, enabled=False):    # fp32, see docstring
            x = x.float()
            # 🔑 clamp BEFORE the pow: d/dgamma at x == 0 is NaN. See the docstring.
            x = kornia.enhance.adjust_gamma(x.clamp(min=_EPS, max=1.0), self.gamma)
            # Contrast about the PER-IMAGE MEAN, not about 0. kornia's adjust_contrast
            # multiplies about 0, which on a monotone [0,1] image is just another tone
            # gain — nearly redundant with gamma. Stretching about the mean is what a
            # radiographer means by contrast, and it keeps the three ops independent.
            mean = x.mean(dim=(1, 2, 3), keepdim=True)
            x = ((x - mean) * self.contrast + mean).clamp(0.0, 1.0)
            # Unsharp mask, written out rather than kornia.filters.unsharp_mask, which
            # hardcodes strength 1.0 — the strength is the parameter we are learning.
            blur = kornia.filters.gaussian_blur2d(
                x, (BLUR_KERNEL, BLUR_KERNEL), (BLUR_SIGMA, BLUR_SIGMA))
            x = (x + self.sharpen * (x - blur)).clamp(0.0, 1.0)
        return x

    def forward(self, images):
        if not isinstance(images, (list, tuple)):
            return self._transform(images)
        if not len(images):
            return images
        # Every TBX11K image is 512x512, so in practice this is one stacked batch.
        # The per-image fallback exists so a mixed-size dataset degrades in speed
        # rather than crashing.
        if all(im.shape == images[0].shape for im in images):
            return list(self._transform(torch.stack(images)))
        return [self._transform(im[None])[0] for im in images]


def attach(model) -> KorniaFrontEnd:
    """Insert a fresh front-end into EVERY forward of `model`, and return it.

    ⚠⚠ IT WRAPS `model.forward` ON PURPOSE. The alternative — calling the front-end
    explicitly at each call site — has a failure mode this cannot have: miss one
    site and training and evaluation silently disagree about what the model's input
    is, which reads as a mediocre-but-plausible AP. There are five call sites (train
    loop, per-epoch val, sealed eval, ap_compare, any future scorer) and only two of
    them are in tv_detect.py.

    Registering it as the submodule `kornia_front` also buys:
      * its parameters appear in `model.parameters()` — train() splits them into
        their own optimizer group (see `--kornia-lr-scale`);
      * `state_dict()` carries `kornia_front.*`, so best.pt/last.pt hold the learned
        transform and `tv_detect.load_model` re-attaches it automatically. A kornia
        checkpoint scored WITHOUT its front-end would be evaluated on inputs it was
        never trained on.

    ⚠ The model instance is no longer deep-copyable or picklable whole (the wrapper
    is a closure). We only ever save `state_dict()`, so this costs nothing today.

    ⚠ `recalibrate_backbone_bn` BYPASSES forward (it calls model.transform and
    model.backbone directly), so it applies the front-end itself — see it.
    """
    front = KorniaFrontEnd()
    model.kornia_front = front            # nn.Module attr => registered submodule
    inner = model.forward                 # bound method; the instance attr shadows it

    def forward(images, targets=None):
        return inner(front(images), targets)

    model.forward = forward
    print("[kornia] learnable photometric front-end attached: gamma -> contrast -> "
          "unsharp, 3 scalar parameters, initialised to the EXACT identity, "
          "trained on the training loss only")
    return front
