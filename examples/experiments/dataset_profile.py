"""Describe any image dataset before a model is trained: counts, balance, sizes, annotation statistics, sample images.

Topic-independent helper (imported by the benchmark scripts, runnable on its own for a folder).  The class of an image is the
name of the folder it sits in (benign/, malignant/, defective/, ...), or "all" when the images are not sorted into folders.
Items are dicts: {"path": Path, "label": str, "masks": [Path, ...] | None, "split": "train" | "val" | "test" | None}.

profile(items, out_dir, show_images=True) writes
  dataset_profile.png   class balance, image sizes, brightness and annotation area per class
  dataset_samples.png   a few images per class with the annotation outline (only when show_images is True)
and returns the numbers as a dict (the pipeline stores it as "dataset_profile" in the results).
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np

THUMB = 128  # statistics are taken on a thumbnail, so a large dataset is described in seconds


def _thumb(path: Path):
    from PIL import Image

    with Image.open(path) as im:
        size = im.size
        mode = im.mode
        g = np.asarray(im.convert("L").resize((THUMB, THUMB), Image.BILINEAR), dtype=np.float32) / 255.0
    return size, mode, g


def _mask(paths: list[Path]) -> np.ndarray:
    from PIL import Image

    m = np.zeros((THUMB, THUMB), dtype=bool)
    for p in paths:
        with Image.open(p) as im:
            m |= np.asarray(im.convert("L").resize((THUMB, THUMB), Image.NEAREST)) > 127
    return m


def _components(mask: np.ndarray) -> int:
    try:
        from scipy import ndimage

        return int(ndimage.label(mask)[1])
    except ImportError:
        return int(mask.any())


def _stats(values: list[float]) -> dict:
    if not values:
        return {}
    v = np.asarray(values, dtype=float)
    return {"mean": float(v.mean()), "std": float(v.std()), "min": float(v.min()), "p25": float(np.percentile(v, 25)),
            "median": float(np.median(v)), "p75": float(np.percentile(v, 75)), "max": float(v.max())}


def profile(items: list[dict], out_dir: Path, show_images: bool = True, n_samples: int = 3, seed: int = 0) -> dict:
    out_dir = Path(out_dir)
    classes = sorted({it["label"] for it in items})
    rows = []
    for it in items:
        (w, h), mode, g = _thumb(it["path"])
        row = {"label": it["label"], "split": it.get("split"), "w": w, "h": h, "mode": mode, "mean": float(g.mean()),
               "std": float(g.std()), "kb": it["path"].stat().st_size / 1024}
        if it.get("masks") is not None:
            m = _mask(it["masks"])
            row["area"] = float(m.mean())
            row["parts"] = _components(m)
        rows.append(row)
    has_masks = any("area" in r for r in rows)
    result: dict = {
        "n_images": len(rows), "classes": classes, "has_masks": has_masks,
        "formats": sorted({it["path"].suffix.lower() for it in items}), "modes": sorted({r["mode"] for r in rows}),
        "image_width": _stats([r["w"] for r in rows]), "image_height": _stats([r["h"] for r in rows]),
        "n_distinct_sizes": len({(r["w"], r["h"]) for r in rows}),
        "per_class": {},
    }
    for c in classes:
        sub = [r for r in rows if r["label"] == c]
        entry = {"n": len(sub), "share": len(sub) / len(rows), "brightness": _stats([r["mean"] for r in sub]),
                 "contrast_std": _stats([r["std"] for r in sub]), "width": _stats([r["w"] for r in sub]),
                 "height": _stats([r["h"] for r in sub])}
        if has_masks:
            entry["annotation_area_fraction"] = _stats([r["area"] for r in sub if r["area"] > 0])
            entry["n_empty_annotation"] = sum(r["area"] == 0 for r in sub)
            entry["parts_per_image"] = _stats([r["parts"] for r in sub])
            entry["n_multi_part"] = sum(r["parts"] > 1 for r in sub)
        result["per_class"][c] = entry
    counts = [e["n"] for e in result["per_class"].values()]
    result["imbalance_ratio"] = max(counts) / max(1, min(counts))
    splits = sorted({r["split"] for r in rows if r["split"]})
    if splits:
        result["per_split"] = {s: {c: sum(1 for r in rows if r["split"] == s and r["label"] == c) for c in classes} for s in splits}
    (out_dir / "dataset_profile.json").write_text(json.dumps(result, indent=2))
    _plot_profile(rows, classes, has_masks, out_dir / "dataset_profile.png")
    if show_images:
        _plot_samples(items, classes, out_dir / "dataset_samples.png", n_samples, seed)
    return result


def _plot_profile(rows: list[dict], classes: list[str], has_masks: bool, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = 4 if has_masks else 3
    fig, ax = plt.subplots(1, panels, figsize=(3.0 * panels, 2.8))
    colors = plt.cm.tab10(np.arange(len(classes)))
    counts = [sum(r["label"] == c for r in rows) for c in classes]
    ax[0].bar(range(len(classes)), counts, color=colors)
    ax[0].set_xticks(range(len(classes)))
    ax[0].set_xticklabels(classes, rotation=20, ha="right", fontsize=7)
    for i, n in enumerate(counts):
        ax[0].text(i, n, str(n), ha="center", va="bottom", fontsize=7)
    ax[0].set_title("images per class", fontsize=8)
    for c, col in zip(classes, colors):
        sub = [r for r in rows if r["label"] == c]
        ax[1].scatter([r["w"] for r in sub], [r["h"] for r in sub], s=6, alpha=0.5, color=col, label=c)
    ax[1].set_xlabel("width (px)", fontsize=7)
    ax[1].set_ylabel("height (px)", fontsize=7)
    ax[1].set_title("image sizes", fontsize=8)
    ax[1].legend(fontsize=6)
    ax[2].boxplot([[r["mean"] for r in rows if r["label"] == c] for c in classes], labels=classes, showfliers=False)
    ax[2].tick_params(axis="x", labelrotation=20, labelsize=7)
    ax[2].set_title("mean brightness", fontsize=8)
    if has_masks:
        data = [[r["area"] for r in rows if r["label"] == c and r.get("area", 0) > 0] for c in classes]
        keep = [(c, d) for c, d in zip(classes, data) if d]
        if keep:
            ax[3].boxplot([d for _, d in keep], labels=[c for c, _ in keep], showfliers=False)
        ax[3].set_yscale("log")
        ax[3].tick_params(axis="x", labelrotation=20, labelsize=7)
        ax[3].set_title("annotated area (share of image)", fontsize=8)
    for a in ax:
        a.tick_params(axis="y", labelsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _plot_samples(items: list[dict], classes: list[str], path: Path, n: int, seed: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    rng = random.Random(seed)
    fig, axes = plt.subplots(len(classes), n, figsize=(1.9 * n, 1.9 * len(classes)), squeeze=False)
    for r, c in enumerate(classes):
        pool = [it for it in items if it["label"] == c]
        pick = rng.sample(pool, min(n, len(pool)))
        for k in range(n):
            ax = axes[r][k]
            ax.axis("off")
            if k >= len(pick):
                continue
            it = pick[k]
            with Image.open(it["path"]) as im:
                ax.imshow(im.convert("RGB"))
                size = im.size
            if it.get("masks"):
                m = np.zeros(size[::-1], dtype=bool)
                for p in it["masks"]:
                    with Image.open(p) as mi:
                        m |= np.asarray(mi.convert("L").resize(size, Image.NEAREST)) > 127
                if m.any():
                    ax.contour(m, levels=[0.5], colors="lime", linewidths=1)
            if k == 0:
                ax.set_title(c, fontsize=8, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


if __name__ == "__main__":  # python dataset_profile.py FOLDER [OUT]: class = sub-folder name
    root, out = Path(sys.argv[1]), Path(sys.argv[2] if len(sys.argv) > 2 else ".")
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    found = [{"path": f, "label": f.parent.name if f.parent != root else "all", "masks": None}
             for f in sorted(root.rglob("*")) if f.suffix.lower() in exts]
    print(json.dumps(profile(found, out), indent=2))
