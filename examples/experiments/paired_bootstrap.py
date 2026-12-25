"""Paired comparison of segmentation models from the per-image scores that seg_benchmark.py saves.

Usage:  python3 paired_bootstrap.py seg_results.json [more seg_results.json from other TRAIN_SEED runs] [--out DIR]

Every model is scored on the same test images, so the comparison is made image by image: for each pair of models the
per-image Dice differences are bootstrapped (resampling images, 10000 times) and a paired sign-flip randomisation test (no SciPy needed) is run on them;
p-values are corrected over all pairs with Holm's method.  The oracle SAM 2 row is left out (it sees the ground-truth box).
With several files (one per training seed) the models' Dice is also reported as mean +- sd over the seeds, and the paired
analysis uses each image's Dice averaged over the seeds.

Writes paired_results.json, paired_dice_table.tex (rows: pairs, columns: mean difference, 95% CI, Holm p) and, with several
seeds, seed_table.tex.
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np

N_BOOT = 10000
EXCLUDE = {"sam2"}  # the oracle-box row is a diagnostic, not a competitor


def load(paths: list[str]) -> tuple[dict[str, list[np.ndarray]], dict[str, str], list[str]]:
    per: dict[str, list[np.ndarray]] = {}
    labels: dict[str, str] = {}
    images: list[str] | None = None
    for p in paths:
        data = json.loads(Path(p).read_text())
        names = data["split_info"].get("test_scored_images")
        if images is not None and names is not None and names != images:
            raise SystemExit(f"{p}: the scored test images differ from the first file; the runs are not comparable")
        images = images or names
        for key, entry in data["seg_models"].items():
            if entry.get("status") != "success" or key in EXCLUDE:
                continue
            d = entry.get("per_image", {}).get("dice")
            if not d:
                raise SystemExit(f"{p}: model {key} has no per_image scores (the run predates the patched seg_benchmark.py)")
            per.setdefault(key, []).append(np.asarray(d, dtype=float))
            labels[key] = entry["label"]
    return per, labels, images or []


def holm(p: list[float]) -> list[float]:
    order = np.argsort(p)
    adj = np.empty(len(p))
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(p) - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj.tolist()


def signflip_p(diff: np.ndarray, n_perm: int = 20000, seed: int = 1) -> float:
    """Two-sided paired randomisation test: how often random sign flips of the differences give a mean as far from zero."""
    if not np.any(diff):
        return 1.0
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(diff)))
    perm = np.abs((signs * diff).mean(axis=1))
    return float((1 + (perm >= abs(diff.mean()) - 1e-15).sum()) / (n_perm + 1))


def analyse(per: dict[str, list[np.ndarray]], labels: dict[str, str], out: Path | None = None) -> dict:
    """The paired comparison of every pair of models; written to `out` (JSON and LaTeX tables) when a folder is given."""
    keys = [k for k in ["deeplab", "deeplabv2", "unet", "dino", "yolo", "sam2auto"] if k in per]
    if len(keys) < 2:
        return {"error": "fewer than two models have per-image scores"}
    dice = {k: np.mean(per[k], axis=0) for k in keys}  # an image's Dice averaged over the seeds
    n = len(next(iter(dice.values())))
    rng = np.random.default_rng(0)
    idx = rng.integers(0, n, size=(N_BOOT, n))  # the same resamples for every pair
    rows = []
    for a, b in itertools.combinations(keys, 2):
        diff = dice[a] - dice[b]
        boots = np.sort(diff[idx].mean(axis=1))
        rows.append({"a": labels[a], "b": labels[b], "mean_diff": float(diff.mean()), "ci_low": float(boots[int(0.025 * N_BOOT)]),
                     "ci_high": float(boots[int(0.975 * N_BOOT) - 1]), "signflip_p": signflip_p(diff),
                     "a_better_images": int((diff > 0).sum()), "b_better_images": int((diff < 0).sum()), "n": n})
    for r, q in zip(rows, holm([r["signflip_p"] for r in rows])):
        r["holm_p"] = q
        r["ci_excludes_zero"] = bool(r["ci_low"] > 0 or r["ci_high"] < 0)
    result = {"n_images": n, "n_seeds": len(per[keys[0]]), "n_boot": N_BOOT,
              "method": "paired bootstrap of per-image Dice differences (images resampled), sign-flip randomisation test, Holm correction over all pairs; the oracle SAM 2 row is excluded",
              "pairs": rows}
    if len(per[keys[0]]) > 1:
        result["seeds"] = {labels[k]: {"dice_mean_over_seeds": float(np.mean([x.mean() for x in per[k]])),
                                       "dice_sd_over_seeds": float(np.std([x.mean() for x in per[k]], ddof=1))} for k in keys}
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        (out / "paired_results.json").write_text(json.dumps(result, indent=2))
        tex = ["\\begin{tabular}{llcccc}", "\\hline", "Model A & Model B & Mean $\\Delta$Dice (A$-$B) & 95\\% CI & Holm $p$ & Images A / B better \\\\", "\\hline"]
        for r in rows:
            p = f"{r['holm_p']:.3f}" if r["holm_p"] >= 0.001 else "<0.001"
            tex.append(f"{r['a']} & {r['b']} & {r['mean_diff']:+.3f} & [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}] & {p} & {r['a_better_images']} / {r['b_better_images']} \\\\")
        (out / "paired_dice_table.tex").write_text("\n".join(tex + ["\\hline", "\\end{tabular}"]) + "\n")
        if "seeds" in result:
            t = ["\\begin{tabular}{lc}", "\\hline", "Model & Dice, mean $\\pm$ sd over seeds \\\\", "\\hline"]
            t += [f"{m} & {v['dice_mean_over_seeds']:.3f} $\\pm$ {v['dice_sd_over_seeds']:.3f} \\\\" for m, v in result["seeds"].items()]
            (out / "seed_table.tex").write_text("\n".join(t + ["\\hline", "\\end{tabular}"]) + "\n")
    return result


def from_results(data: dict, out: Path | None = None) -> dict:
    """The same analysis straight from one loaded seg_results.json (used at the end of seg_benchmark.py)."""
    per, labels = {}, {}
    for key, entry in data["seg_models"].items():
        d = entry.get("per_image", {}).get("dice") if entry.get("status") == "success" and key not in EXCLUDE else None
        if d:
            per[key] = [np.asarray(d, dtype=float)]
            labels[key] = entry["label"]
    return analyse(per, labels, out)


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    out = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path(".")
    args = [a for a in args if a != str(out)]
    if not args:
        raise SystemExit(__doc__)
    per, labels, _ = load(args)
    result = analyse(per, labels, out)
    for r in result.get("pairs", []):
        print(f"{r['a']:>34} - {r['b']:<34} {r['mean_diff']:+.3f} [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}] holm p={r['holm_p']:.3f}")


if __name__ == "__main__":
    main()
