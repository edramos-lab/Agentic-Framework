"""Explain what a segmentation (or any dense/one-logit) network looks at: Grad-CAM and EigenCAM, plus numbers that compare them.

Topic-independent helper (imported by the benchmark scripts).  Every function returns a map of the input's height and width,
scaled to [0, 1], so maps of different architectures can be drawn side by side and scored against the same ground truth.

  grad_cam(forward, layer, x)         Seg-Grad-CAM: the target is the summed logit over the pixels the model itself labels
                                      foreground (the whole image when it labels none); the ground truth is never used.
                                      Needs gradients, so `forward` must not wrap the part before `layer` in no_grad.
  eigen_cam(forward, layer, x)        first principal component of a layer's activations; gradient-free (for networks whose
                                      training wrapper hides the gradients, e.g. detectors).  Reported under its own name.
  score(cams, gts)                    pointing game (does the peak fall inside the lesion?) and the share of CAM energy
                                      that falls inside it, against the share a uniform map would put there.
  figure(images, gts, cams_by_model)  rows = test images, columns = image + ground truth + one overlay per model.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def _norm(cam: np.ndarray) -> np.ndarray:
    cam = np.maximum(cam, 0)
    lo, hi = float(cam.min()), float(cam.max())
    return (cam - lo) / (hi - lo) if hi > lo else np.zeros_like(cam)


def _up(cam, size: tuple[int, int]) -> np.ndarray:
    import torch
    import torch.nn.functional as F

    t = torch.as_tensor(cam, dtype=torch.float32)[None, None]
    return _norm(F.interpolate(t, size=size, mode="bilinear", align_corners=False)[0, 0].numpy())


def _capture(layer):
    """Hook a layer: keeps its output and, once backward runs, the gradient of the target with respect to it."""
    store: dict = {}

    def fwd(_m, _i, out):
        out = out[0] if isinstance(out, (tuple, list)) else out
        store["act"] = out
        if out.requires_grad:
            out.register_hook(lambda g: store.__setitem__("grad", g))

    return layer.register_forward_hook(fwd), store


def grad_cam(forward, layer, x) -> np.ndarray:
    """Grad-CAM of one image (x: 1x3xHxW) for a network whose forward(x) gives 1x1xHxW logits."""
    import torch

    handle, store = _capture(layer)
    try:
        with torch.enable_grad():
            x = x.clone().requires_grad_(True)
            logit = forward(x)
            fg = (logit > 0).float()
            if fg.sum() == 0:
                fg = torch.ones_like(fg)
            (logit * fg).sum().backward()
        act, grad = store["act"].detach(), store.get("grad")
        if grad is None:
            raise RuntimeError("no gradient reached the explained layer")
        weights = grad.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * act).sum(1))[0].cpu().numpy()
    finally:
        handle.remove()
    return _up(cam, tuple(x.shape[-2:]))


def eigen_cam(forward, layer, x) -> np.ndarray:
    """EigenCAM of one image: the projection of the layer's activations on their first principal component."""
    import torch

    handle, store = _capture(layer)
    try:
        with torch.no_grad():
            forward(x)
        act = store["act"].detach()[0].float()  # C x h x w
    finally:
        handle.remove()
    c, h, w = act.shape
    flat = act.reshape(c, h * w).T
    flat = flat - flat.mean(0, keepdim=True)
    _, _, vt = torch.linalg.svd(flat, full_matrices=False)
    cam = (flat @ vt[0]).reshape(h, w)
    if float(cam.mean()) < 0:  # the sign of a principal component is arbitrary: point it at the stronger activations
        cam = -cam
    return _up(cam.cpu().numpy(), tuple(x.shape[-2:]))


def score(cams: list[np.ndarray], gts: list[np.ndarray]) -> dict:
    """Per-image pointing game and energy inside the annotated region, with what a uniform map would give."""
    hit, energy, chance = [], [], []
    for cam, gt in zip(cams, gts):
        g = gt.astype(bool)
        if not g.any() or cam.sum() <= 0:
            continue
        hit.append(float(g[np.unravel_index(int(cam.argmax()), cam.shape)]))
        energy.append(float(cam[g].sum() / cam.sum()))
        chance.append(float(g.mean()))
    return {"n": len(hit), "pointing_game": hit, "energy_in_region": energy, "uniform_energy": float(np.mean(chance)) if chance else 0.0}


def figure(images: np.ndarray, gts: np.ndarray, cams_by_model: dict[str, list[np.ndarray]], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(cams_by_model)
    cols = 2 + len(names)
    fig, axes = plt.subplots(len(images), cols, figsize=(1.8 * cols, 1.8 * len(images)), squeeze=False)
    for r in range(len(images)):
        axes[r][0].imshow(images[r])
        axes[r][1].imshow(images[r])
        axes[r][1].contour(gts[r], levels=[0.5], colors="lime", linewidths=1)
        for c, name in enumerate(names):
            axes[r][2 + c].imshow(images[r])
            axes[r][2 + c].imshow(cams_by_model[name][r], cmap="jet", alpha=0.45, vmin=0, vmax=1)
            axes[r][2 + c].contour(gts[r], levels=[0.5], colors="white", linewidths=0.6)
            if r == 0:
                axes[r][2 + c].set_title(name, fontsize=6)
        if r == 0:
            axes[r][0].set_title("image", fontsize=7)
            axes[r][1].set_title("ground truth", fontsize=7)
        for a in axes[r]:
            a.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
