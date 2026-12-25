"""Compare segmentation models on any image/mask dataset from Kaggle, in one Colab session.

The data come from the form (env set by the pipeline):
  DATASET_ID      Kaggle slug, e.g. aryashah2k/breast-ultrasound-images-dataset
  DATASET_RAW_DIR a folder that already holds the extracted data (no download; for tests)
  SEG_MODELS      comma-separated model names from the form: deeplab, dino, yolo, sam2 (anything else is reported as
                  unsupported; empty means all four)
  DATASET_SOURCE  kaggle | zenodo | local (local needs DATASET_RAW_DIR)
  GROUP_REGEX     a regular expression whose first match in a file name is the subject/session/scene; images of one group
                  never straddle the split (without it the split is by image and split_info.json says so)
  EDGE_EXPORT=1   also export every exportable model to ONNX and pack the test/calibration images for the Jetson
                  (edge_pack.zip, read by seg_edge_benchmark.py)
  SEG_EPOCHS=25  SEG_BATCH=16  SEG_SIZE=256  SPLIT_SEED=42  TEST_FRACTION=0.15  VAL_FRACTION=0.15  DATA_ROOT=/content/data

Image/mask pairs are found either as "name.png" + "name_mask.png" (also "name_mask_1.png", merged) in the same folder, or
as parallel folders called images/masks (also image/mask, img/label, labels, annotations).  Images with an empty mask are
kept for training but not scored (Dice is undefined on them); the counts are in split_info.json.

Every model sees the same seeded split by image and is scored on the same test images at SEG_SIZE x SEG_SIZE:
  deeplab  torchvision DeepLabV3-ResNet50 (ImageNet/COCO weights), fine-tuned end to end
  deeplabv2  DeepLab v2: dilated ResNet-101 (ImageNet weights, output stride 8) + atrous spatial pyramid pooling (four 3x3 convolutions,
             rates 6/12/18/24, summed); no CRF post-processing; fine-tuned end to end
  unet     U-Net: ResNet-34 encoder (ImageNet weights) + a decoder with skip connections trained from scratch; fine-tuned end to end
  dino     DINOv2-small backbone (frozen) with a small convolutional head trained on its patch tokens
  yolo     Ultralytics YOLOv8n-seg, fine-tuned on the masks as polygons
  sam2     SAM 2 (hiera-small), NOT trained: prompted with the bounding box of the ground-truth mask (an ORACLE prompt, a
           diagnostic: the other models never see the mask)
  sam2auto SAM 2 prompted with the box of another model's predicted mask (YOLO, else DeepLab, else DINO): end to end
Besides the scores it writes what a paper needs around them: dataset_profile.json/.png and dataset_samples.png (counts per
class, sizes, annotation statistics, sample images), xai_maps.png (Grad-CAM / EigenCAM of each architecture on the same test
images, with pointing-game and energy-in-lesion scores) and, with EDGE_EXPORT=1, edge_pack.zip.
Writes seg_results.json, split_info.json, seg_comparison.png and seg_examples.png in the working folder (/content).

Kaggle credentials: /content/kaggle.json (uploaded by the pipeline) or KAGGLE_USERNAME / KAGGLE_KEY; kaggle.json is what the
pipeline looks for in this file to send the token to the session.
"""

from __future__ import annotations

import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

for _dir in (Path(__file__).resolve().parent, Path.cwd(), Path("/content")):  # the helpers travel with this script
    if str(_dir) not in sys.path:
        sys.path.insert(0, str(_dir))

DATASET = os.environ.get("DATASET_ID", "")
SOURCE = os.environ.get("DATASET_SOURCE", "kaggle") or "kaggle"
GROUP_REGEX = os.environ.get("GROUP_REGEX", "")
EDGE = os.environ.get("EDGE_EXPORT", "") == "1"
SEED = int(os.environ.get("SPLIT_SEED", "42"))
TRAIN_SEED = int(os.environ.get("TRAIN_SEED", str(SEED)))  # initialisation, batch order and flips; the split stays on SPLIT_SEED
TEST_FRACTION = float(os.environ.get("TEST_FRACTION", "0.15"))
VAL_FRACTION = float(os.environ.get("VAL_FRACTION", "0.15"))
SIZE = int(os.environ.get("SEG_SIZE", "256"))
EPOCHS = int(os.environ.get("SEG_EPOCHS", "25"))
BATCH = int(os.environ.get("SEG_BATCH", "16"))
ROOT = Path(os.environ.get("DATA_ROOT", "/content/data"))
OUT = Path(os.environ.get("SEG_OUT", "."))
EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
MODEL_KEYS = {"deeplab": "DeepLabV3-ResNet50", "deeplabv2": "DeepLabV2-ResNet101", "unet": "U-Net-ResNet34", "dino": "DINOv2-S + conv head", "yolo": "YOLOv8n-seg",
              "sam2auto": "SAM 2 (box from a predicted mask)", "sam2": "SAM 2 (oracle box, diagnostic)"}
EXT_ID = os.environ.get("EXTERNAL_DATASET_ID", "")  # an optional second dataset, never trained on, scored with the same models
EXT_SOURCE = os.environ.get("EXTERNAL_DATASET_SOURCE", "zenodo") or "zenodo"
EXT_N = int(os.environ.get("EXTERNAL_N", "400"))  # images of it drawn with SPLIT_SEED (0 = all); Grad-CAM maps are made for every one
N_XAI = 4  # test images drawn in the explanation figure; every scored test image enters the scores


# ----- data ---------------------------------------------------------------------------------------------------------

def _credentials() -> None:
    target = Path.home() / ".kaggle" / "kaggle.json"
    uploaded = Path("/content/kaggle.json")
    if uploaded.is_file():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(uploaded, target)
    elif os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps({"username": os.environ["KAGGLE_USERNAME"], "key": os.environ["KAGGLE_KEY"]}))
    if target.exists():
        target.chmod(0o600)


def download() -> Path:
    """The folder holding the dataset, from the source the form named (kaggle | zenodo | local); the cache is keyed by it."""
    override = os.environ.get("DATASET_RAW_DIR")
    if override:
        return Path(override)
    if SOURCE == "local":
        raise SystemExit("DATASET_SOURCE=local needs DATASET_RAW_DIR: a local dataset must be copied to the session first")
    if not DATASET:
        raise SystemExit("DATASET_ID is empty: name the dataset in the form's Datasets box (Kaggle: owner/name or Zenodo: record id)")
    key = f"{SOURCE}:{DATASET}"
    raw = ROOT / "raw"
    if (raw / ".done").exists() and (raw / ".done").read_text() == key:
        return raw
    shutil.rmtree(raw, ignore_errors=True)  # a folder left by another dataset must never be read as this one
    raw.mkdir(parents=True)
    if SOURCE == "zenodo":
        import zenodo_data

        zenodo_data.download(DATASET, raw)
    elif SOURCE == "kaggle":
        _credentials()
        if shutil.which("kaggle") is None:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "kaggle"])
        subprocess.check_call(["kaggle", "datasets", "download", "-d", DATASET, "-p", str(raw), "--unzip"])
    else:
        raise SystemExit(f"unknown DATASET_SOURCE {SOURCE!r} (kaggle | zenodo | local)")
    (raw / ".done").write_text(key)
    return raw


_MASK_RE = re.compile(r"^(?P<stem>.+?)[_\- ]?mask(?:[_\- ]?\d+)?$", re.I)
_MASK_DIRS = {"masks", "mask", "labels", "label", "annotations", "annotation", "gt", "groundtruth", "ground_truth"}
_IMAGE_DIRS = {"images", "image", "img", "imgs", "input", "inputs"}


def find_pairs(raw: Path) -> list[tuple[Path, list[Path]]]:
    """(image, [mask files]) for every image that has a mask, found by name ('x.png' + 'x_mask.png') or by parallel folders."""
    files = [f for f in raw.rglob("*") if f.suffix.lower() in EXT and f.is_file()]
    pairs: dict[Path, list[Path]] = {}
    by_key: dict[tuple[Path, str], Path] = {}
    masks: list[tuple[Path, str]] = []
    for f in files:
        m = _MASK_RE.match(f.stem)
        if m:
            masks.append((f, m.group("stem")))
        else:
            by_key[(f.parent, f.stem.lower())] = f
    for f, stem in masks:  # same folder: 'benign (1).png' + 'benign (1)_mask.png'
        img = by_key.get((f.parent, stem.lower()))
        if img is not None:
            pairs.setdefault(img, []).append(f)
    if pairs:
        return sorted(pairs.items())
    mask_dirs = [d for d in {f.parent for f in files} if d.name.lower() in _MASK_DIRS]  # parallel folders
    for md in mask_dirs:
        for sibling in md.parent.iterdir():
            if sibling.is_dir() and sibling.name.lower() in _IMAGE_DIRS:
                # 'x.png' + 'x_mask.png', or 'bus_0001-l.png' + 'mask_0001-l.png' (a prefix word instead of a suffix)
                norm = lambda stem: re.sub(r"^(?:mask|bus|img|image)[_\- ]?", "", re.sub(r"[_\- ]?mask$", "", stem.lower()))
                stems = {norm(f.stem): f for f in sibling.rglob("*") if f.suffix.lower() in EXT}
                for mf in md.rglob("*"):
                    if mf.suffix.lower() in EXT:
                        key = norm(mf.stem)
                        if key in stems:
                            pairs.setdefault(stems[key], []).append(mf)
    return sorted(pairs.items())


def load_external() -> tuple | None:
    """(images, masks, file names) of the external dataset, or None when none was named.  Only lesions with a mask are kept."""
    if not EXT_ID:
        return None
    import numpy as np

    raw = ROOT / "external"
    key = f"{EXT_SOURCE}:{EXT_ID}"
    if not ((raw / ".done").exists() and (raw / ".done").read_text() == key):
        shutil.rmtree(raw, ignore_errors=True)
        raw.mkdir(parents=True)
        if EXT_SOURCE == "zenodo":
            import zenodo_data

            zenodo_data.download(EXT_ID, raw)
        elif EXT_SOURCE == "kaggle":
            _credentials()
            if shutil.which("kaggle") is None:
                subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "kaggle"])
            subprocess.check_call(["kaggle", "datasets", "download", "-d", EXT_ID, "-p", str(raw), "--unzip"])
        else:
            raise SystemExit(f"unknown EXTERNAL_DATASET_SOURCE {EXT_SOURCE!r} (zenodo | kaggle)")
        (raw / ".done").write_text(key)
    pairs = find_pairs(raw)
    if len(pairs) < 20:
        raise SystemExit(f"found only {len(pairs)} image/mask pairs in the external dataset under {raw}")
    n_all = len(pairs)
    if EXT_N and EXT_N < n_all:
        pairs = sorted(random.Random(SEED).sample(pairs, EXT_N))
    imgs, masks = load_all(pairs)
    keep = [i for i, m in enumerate(masks) if m.sum() > 0]
    return imgs[keep], masks[keep], [pairs[i][0].name for i in keep], n_all


def load_pair(img_path: Path, mask_paths: list[Path]):
    """The image as RGB uint8 and the union of its masks as a {0,1} uint8, both SIZE x SIZE."""
    import numpy as np
    from PIL import Image

    img = Image.open(img_path).convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)
    mask = np.zeros((SIZE, SIZE), dtype=np.uint8)
    for mp in mask_paths:
        m = Image.open(mp).convert("L").resize((SIZE, SIZE), Image.NEAREST)
        mask |= (np.asarray(m) > 127).astype(np.uint8)
    return np.asarray(img), mask


def group_of(path: Path) -> str:
    """The subject/session/scene a file belongs to: the first match of GROUP_REGEX in its name (its own name when none)."""
    m = re.search(GROUP_REGEX, path.name) if GROUP_REGEX else None
    return m.group(0) if m else path.name


def split(pairs: list) -> dict[str, list]:
    """A seeded split into train/val/test; by image, or by group when GROUP_REGEX names one (a group is never divided)."""
    rng = random.Random(SEED)
    keys = sorted({group_of(p[0]) for p in pairs}) if GROUP_REGEX else list(range(len(pairs)))
    rng.shuffle(keys)
    n_test, n_val = int(len(keys) * TEST_FRACTION), int(len(keys) * VAL_FRACTION)
    where = {k: "test" for k in keys[:n_test]} | {k: "val" for k in keys[n_test:n_test + n_val]}
    out: dict[str, list] = {"test": [], "val": [], "train": []}
    for i, pair in enumerate(pairs):
        out[where.get(group_of(pair[0]) if GROUP_REGEX else i, "train")].append(pair)
    return out


def label_of(img_path: Path, raw: Path) -> str:
    """The class of an image: the folder it sits in (benign/, defective/, ...); "all" when images are not sorted into folders."""
    name = img_path.parent.name
    return "all" if img_path.parent == raw or name.lower() in _IMAGE_DIRS else name


def load_all(pairs: list):
    import numpy as np

    imgs, masks = [], []
    for img_path, mask_paths in pairs:
        i, m = load_pair(img_path, mask_paths)
        imgs.append(i)
        masks.append(m)
    return np.stack(imgs), np.stack(masks)


# ----- metrics ------------------------------------------------------------------------------------------------------

def dice_iou(pred, gt) -> tuple[float, float]:
    """Dice and IoU of two {0,1} masks (both empty counts as a perfect match)."""
    p, g = pred.astype(bool), gt.astype(bool)
    inter = float((p & g).sum())
    union = float((p | g).sum())
    total = float(p.sum() + g.sum())
    if union == 0:
        return 1.0, 1.0
    return 2 * inter / total, inter / union


def bootstrap_ci(values: list[float], n: int = 1000, seed: int = 0) -> dict[str, float]:
    """Mean and 95% percentile bootstrap interval over images."""
    import numpy as np

    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = np.sort([rng.choice(v, size=len(v), replace=True).mean() for _ in range(n)])
    return {"mean": float(v.mean()), "ci_low": float(means[int(0.025 * n)]), "ci_high": float(means[int(0.975 * n) - 1])}


def score(preds, gts) -> dict:
    d, i = zip(*(dice_iou(p, g) for p, g in zip(preds, gts)))
    # per_image keeps the scores in the order of split_info["test_scored_images"], so models can be compared pair by pair
    return {"dice": bootstrap_ci(list(d)), "iou": bootstrap_ci(list(i)), "n_test": len(d),
            "per_image": {"dice": [round(float(x), 6) for x in d], "iou": [round(float(x), 6) for x in i]}}


# ----- models: each returns (test predictions as {0,1} arrays, info dict) --------------------------------------------

def _device():
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def _train_torch(model, forward, tr, va, lr: float, params) -> None:
    """Fine-tune with BCE + soft Dice; keep the weights with the best validation Dice."""
    import numpy as np
    import torch
    import torch.nn.functional as F

    dev = _device()
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)

    def batch(imgs, masks, idx):
        x = torch.from_numpy(imgs[idx]).permute(0, 3, 1, 2).float().to(dev) / 255.0
        y = torch.from_numpy(masks[idx]).float().unsqueeze(1).to(dev)
        return (x - mean) / std, y

    best, best_state = -1.0, None
    for epoch in range(EPOCHS):
        model.train()
        order = np.random.default_rng(TRAIN_SEED + epoch).permutation(len(tr[0]))
        for s in range(0, len(order), BATCH):
            if len(order[s:s + BATCH]) < 2:  # BatchNorm cannot train on one image
                continue
            x, y = batch(*tr, order[s:s + BATCH])
            if np.random.rand() < 0.5:  # horizontal flip
                x, y = x.flip(-1), y.flip(-1)
            logit = forward(x)
            p = torch.sigmoid(logit)
            dice = 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)
            loss = F.binary_cross_entropy_with_logits(logit, y) + dice
            opt.zero_grad()
            loss.backward()
            opt.step()
        if len(va[0]):
            model.eval()
            with torch.no_grad():
                pr = predict_torch(forward, va[0], dev, mean, std)
            d = float(np.mean([dice_iou(a, b)[0] for a, b in zip(pr, va[1])]))
            if d > best:
                best, best_state = d, {k: v.detach().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)


def predict_torch(forward, imgs, dev, mean, std):
    import torch

    out = []
    for s in range(0, len(imgs), BATCH):
        x = torch.from_numpy(imgs[s:s + BATCH]).permute(0, 3, 1, 2).float().to(dev) / 255.0
        with torch.no_grad():
            out.extend((torch.sigmoid(forward((x - mean) / std)) > 0.5).squeeze(1).cpu().numpy().astype("uint8"))
    return out


EDGE_DIR = OUT / "edge"
PREDS: dict[str, list] = {}  # key -> test predictions of the models already run (SAM 2 takes its boxes from them)


def _norm_consts(dev):
    import torch

    return (torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1),
            torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1))


def _cams_torch(forward, layer, imgs, method: str):
    """One explanation map per test image (SIZE x SIZE, in [0, 1]) for a network on the normalised input."""
    import torch
    import xai

    dev = _device()
    mean, std = _norm_consts(dev)
    fn = xai.grad_cam if method == "grad" else xai.eigen_cam
    out = []
    for img in imgs:
        x = (torch.from_numpy(img).permute(2, 0, 1).float().div(255).unsqueeze(0).to(dev) - mean) / std
        out.append(fn(forward, layer, x))
    return out


def _explain(info: dict, fn, method: str) -> None:
    """Attach the explanation maps to a model's result; a failure is recorded, never raised (the scores matter more)."""
    try:
        info["_cams"] = fn()
        info["xai_method"] = method
    except Exception as exc:
        info["xai_error"] = f"{type(exc).__name__}: {exc}"[:300]


def _export_torch(key: str, mods: list, forward):
    """ONNX file of a PyTorch model: input 1x3xSIZExSIZE float RGB in [0, 1] (normalisation inside), output the logit map."""
    import torch

    try:
        import onnx  # noqa: F401  (torch.onnx.export needs it)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "onnx"])
    dev = _device()
    mean, std = _norm_consts(dev)

    class Edge(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.mods = torch.nn.ModuleList(mods)
            self.register_buffer("mean", mean)
            self.register_buffer("std", std)

        def forward(self, x):
            return forward((x - self.mean) / self.std)

    EDGE_DIR.mkdir(parents=True, exist_ok=True)
    path = EDGE_DIR / f"{key}.onnx"
    wrap = Edge().to(dev).eval()
    x = torch.zeros(1, 3, SIZE, SIZE, device=dev)
    kw = dict(input_names=["input"], output_names=["logits"], opset_version=17)
    with torch.no_grad():
        try:
            torch.onnx.export(wrap, x, str(path), dynamo=False, **kw)
        except TypeError:  # torch < 2.5 has no dynamo switch
            torch.onnx.export(wrap, x, str(path), **kw)
    return path


def _onnx_check(path: Path, te, torch_preds, kind: str, n: int = 16) -> dict:
    """Run the exported file with onnxruntime on the first n test images: it must agree with the PyTorch model."""
    import numpy as np

    try:
        import onnxruntime as ort
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "onnxruntime"])
        import onnxruntime as ort
    import seg_postproc

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    vs_gt, vs_torch = [], []
    for i in range(min(n, len(te[0]))):
        x = (te[0][i].transpose(2, 0, 1)[None].astype(np.float32)) / 255.0
        out = sess.run(None, {name: x})
        m = seg_postproc.yolo_seg_mask(out[0], out[1], SIZE) if kind == "yolo" else seg_postproc.logits_mask(out[0])
        vs_gt.append(seg_postproc.dice(m, te[1][i]))
        vs_torch.append(seg_postproc.dice(m, torch_preds[i]))
    return {"n_checked": len(vs_gt), "dice_vs_ground_truth": float(np.mean(vs_gt)), "dice_vs_pytorch_prediction": float(np.mean(vs_torch))}


def _export(info: dict, key: str, fn, kind: str, te, preds) -> None:
    if not EDGE:
        return
    try:
        path = fn()
        info["edge"] = {"file": Path(path).name, "kind": kind, "input_name": "input" if kind != "yolo" else "images",
                        "check": _onnx_check(Path(path), te, preds, kind)}
    except Exception as exc:
        info["edge_error"] = f"{type(exc).__name__}: {exc}"[:300]


def run_deeplab(tr, va, te):
    import torch
    from torchvision.models.segmentation import DeepLabV3_ResNet50_Weights, deeplabv3_resnet50

    model = deeplabv3_resnet50(weights=DeepLabV3_ResNet50_Weights.DEFAULT)
    model.classifier[4] = torch.nn.Conv2d(256, 1, 1)
    model.aux_classifier = None
    dev = _device()
    model.to(dev)
    forward = lambda x: model(x)["out"]
    _train_torch(model, forward, tr, va, 1e-4, model.parameters())
    model.eval()
    mean, std = _norm_consts(dev)
    preds = predict_torch(forward, te[0], dev, mean, std)
    info = {"params_m": sum(p.numel() for p in model.parameters()) / 1e6, "fine_tuned": True}
    _explain(info, lambda: _cams_torch(forward, model.backbone.layer4, te[0], "grad"), "Grad-CAM on the last ResNet-50 stage")
    _export(info, "deeplab", lambda: _export_torch("deeplab", [model], forward), "logits", te, preds)
    return preds, info


def run_deeplabv2(tr, va, te):
    """DeepLab v2 (Chen et al. 2017): dilated ResNet-101 and ASPP-sum, as published; the CRF of the paper is not used."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torchvision.models import ResNet101_Weights, resnet101

    class DeepLabV2(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = resnet101(weights=ResNet101_Weights.DEFAULT, replace_stride_with_dilation=[False, True, True])
            self.aspp = nn.ModuleList(nn.Conv2d(2048, 1, 3, padding=r, dilation=r) for r in (6, 12, 18, 24))

        def forward(self, x):
            b = self.backbone
            f = b.layer4(b.layer3(b.layer2(b.layer1(b.maxpool(b.relu(b.bn1(b.conv1(x))))))))
            return F.interpolate(sum(a(f) for a in self.aspp), size=x.shape[-2:], mode="bilinear", align_corners=False)

    model = DeepLabV2()
    dev = _device()
    model.to(dev)
    forward = lambda x: model(x)
    _train_torch(model, forward, tr, va, 1e-4, model.parameters())
    model.eval()
    mean, std = _norm_consts(dev)
    preds = predict_torch(forward, te[0], dev, mean, std)
    info = {"params_m": sum(p.numel() for p in model.parameters()) / 1e6, "fine_tuned": True}
    _explain(info, lambda: _cams_torch(forward, model.backbone.layer4, te[0], "grad"), "Grad-CAM on the last ResNet-101 stage")
    _export(info, "deeplabv2", lambda: _export_torch("deeplabv2", [model], forward), "logits", te, preds)
    return preds, info


def run_unet(tr, va, te):
    """U-Net (Ronneberger et al. 2015) with a ResNet-34 encoder: four skip connections, a decoder trained from scratch."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torchvision.models import ResNet34_Weights, resnet34

    def block(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                             nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

    class UNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = resnet34(weights=ResNet34_Weights.DEFAULT)
            self.d4, self.d3, self.d2, self.d1 = block(512 + 256, 256), block(256 + 128, 128), block(128 + 64, 64), block(64 + 64, 64)
            self.d0 = block(64, 32)
            self.out = nn.Conv2d(32, 1, 1)

        def forward(self, x):
            e = self.enc
            s0 = e.relu(e.bn1(e.conv1(x)))  # 1/2
            s1 = e.layer1(e.maxpool(s0))  # 1/4
            s2 = e.layer2(s1)  # 1/8
            s3 = e.layer3(s2)  # 1/16
            s4 = e.layer4(s3)  # 1/32

            def up(a, skip, blk):
                return blk(torch.cat([F.interpolate(a, size=skip.shape[-2:], mode="bilinear", align_corners=False), skip], 1))

            y = up(up(up(up(s4, s3, self.d4), s2, self.d3), s1, self.d2), s0, self.d1)
            y = self.d0(F.interpolate(y, size=x.shape[-2:], mode="bilinear", align_corners=False))
            return self.out(y)

    model = UNet()
    dev = _device()
    model.to(dev)
    forward = lambda x: model(x)
    _train_torch(model, forward, tr, va, 1e-3, model.parameters())
    model.eval()
    mean, std = _norm_consts(dev)
    preds = predict_torch(forward, te[0], dev, mean, std)
    info = {"params_m": sum(p.numel() for p in model.parameters()) / 1e6, "fine_tuned": True}
    _explain(info, lambda: _cams_torch(forward, model.enc.layer4, te[0], "grad"), "Grad-CAM on the encoder's last stage")
    _export(info, "unet", lambda: _export_torch("unet", [model], forward), "logits", te, preds)
    return preds, info


def run_dino(tr, va, te):
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel

    dev = _device()
    backbone = AutoModel.from_pretrained("facebook/dinov2-small").to(dev).eval()
    for p in backbone.parameters():
        p.requires_grad = False
    head = torch.nn.Sequential(torch.nn.Conv2d(384, 128, 3, padding=1), torch.nn.BatchNorm2d(128), torch.nn.ReLU(),
                               torch.nn.Conv2d(128, 1, 1)).to(dev)
    side = (SIZE // 14) * 14  # DINOv2 patches are 14 pixels

    def forward(x):
        z = F.interpolate(x, size=(side, side), mode="bilinear", align_corners=False)
        with torch.no_grad():
            tokens = backbone(pixel_values=z).last_hidden_state[:, 1:]
        n = side // 14
        feat = tokens.transpose(1, 2).reshape(len(x), 384, n, n)
        return F.interpolate(head(feat), size=x.shape[-2:], mode="bilinear", align_corners=False)

    _train_torch(head, forward, tr, va, 1e-3, head.parameters())
    head.eval()
    mean, std = _norm_consts(dev)
    preds = predict_torch(forward, te[0], dev, mean, std)
    info = {"params_m": sum(p.numel() for p in head.parameters()) / 1e6, "fine_tuned": True,
            "note": "backbone frozen; only the head is trained"}
    # the frozen backbone runs under no_grad, so the map is taken on the head's first activation (the patch-feature grid)
    _explain(info, lambda: _cams_torch(forward, head[2], te[0], "grad"), "Grad-CAM on the head's first activation (patch grid)")
    _export(info, "dino", lambda: _export_torch("dino", [backbone, head], forward), "logits", te, preds)
    return preds, info


def run_yolo(tr, va, te):
    import cv2
    import numpy as np
    from PIL import Image

    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "ultralytics"])
    from ultralytics import YOLO

    base = ROOT / "yolo"
    shutil.rmtree(base, ignore_errors=True)
    for name, (imgs, masks) in (("train", tr), ("val", va if len(va[0]) else tr)):
        (base / "images" / name).mkdir(parents=True)
        (base / "labels" / name).mkdir(parents=True)
        for k, (img, m) in enumerate(zip(imgs, masks)):
            Image.fromarray(img).save(base / "images" / name / f"{k}.png")
            lines = []
            for c in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
                if len(c) >= 3:
                    pts = (c.reshape(-1, 2) / SIZE).clip(0, 1)
                    lines.append("0 " + " ".join(f"{v:.5f}" for v in pts.flatten()))
            (base / "labels" / name / f"{k}.txt").write_text("\n".join(lines))
    (base / "data.yaml").write_text(f"path: {base}\ntrain: images/train\nval: images/val\nnames:\n  0: lesion\n")
    model = YOLO("yolov8n-seg.pt")
    model.train(data=str(base / "data.yaml"), epochs=EPOCHS, imgsz=SIZE, batch=BATCH, seed=TRAIN_SEED, verbose=False,
                project=str(base / "runs"), name="seg", exist_ok=True)
    preds = []
    for img in te[0]:
        r = model.predict(img[:, :, ::-1], imgsz=SIZE, verbose=False, conf=0.25)[0]
        m = np.zeros((SIZE, SIZE), dtype=np.uint8)
        if r.masks is not None:
            for mk in r.masks.data.cpu().numpy():
                m |= (cv2.resize(mk, (SIZE, SIZE), interpolation=cv2.INTER_NEAREST) > 0.5).astype(np.uint8)
        preds.append(m)
    info = {"params_m": sum(p.numel() for p in model.model.parameters()) / 1e6, "fine_tuned": True}

    def cams():
        import torch
        import xai

        dev = _device()
        net = model.model.to(dev).float().eval()
        head = net.model[-1]
        layer = net.model[head.f[0]] if hasattr(head, "f") and isinstance(head.f, (list, tuple)) else net.model[-2]
        out = []
        for img in te[0]:
            x = torch.from_numpy(img).permute(2, 0, 1).float().div(255).unsqueeze(0).to(dev)
            out.append(xai.eigen_cam(lambda t: net(t), layer, x))
        return out

    # a detector's raw head does not give one differentiable logit map, so this is EigenCAM (gradient-free), not Grad-CAM
    _explain(info, cams, "EigenCAM on the neck feature map that feeds the segmentation head")

    def export():
        EDGE_DIR.mkdir(parents=True, exist_ok=True)
        path = Path(model.export(format="onnx", imgsz=SIZE, opset=17, simplify=False, dynamic=False, batch=1))
        target = EDGE_DIR / "yolo.onnx"
        shutil.copy(path, target)
        return target

    _export(info, "yolo", export, "yolo", te, preds)
    return preds, info


def _bbox(mask):
    import numpy as np

    ys, xs = np.nonzero(mask)
    return (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())) if len(xs) else None


def _sam2_transformers(te, boxes, want_cams: bool):
    import numpy as np
    import torch
    from transformers import Sam2Model, Sam2Processor

    dev = _device()
    name = "facebook/sam2.1-hiera-small"
    processor, model = Sam2Processor.from_pretrained(name), Sam2Model.from_pretrained(name).to(dev).eval()
    preds = []
    for img, box in zip(te[0], boxes):
        m = np.zeros((SIZE, SIZE), dtype=np.uint8)
        if box is not None:
            inputs = processor(images=img, input_boxes=[[list(box)]], return_tensors="pt").to(dev)
            with torch.no_grad():
                out = model(**inputs, multimask_output=False)
            masks = processor.post_process_masks(out.pred_masks.cpu(), inputs["original_sizes"])[0]
            m = (masks.reshape(-1, *masks.shape[-2:])[0].numpy() > 0).astype(np.uint8)
        preds.append(m)
    cams, cam_error = None, ""
    if want_cams:
        try:
            import torch.nn.functional as F
            import xai

            cams = []
            for img, box in zip(te[0], boxes):
                if box is None:
                    cams.append(np.zeros((SIZE, SIZE), dtype=np.float32))
                    continue
                inputs = processor(images=img, input_boxes=[[list(box)]], return_tensors="pt").to(dev)
                with torch.enable_grad():
                    # get_image_embeddings is decorated with no_grad, so the same steps are repeated with gradients on
                    maps = model.get_image_features(inputs["pixel_values"], return_dict=True).fpn_hidden_states
                    maps[-1] = maps[-1] + model.no_memory_embedding
                    emb = [f.permute(1, 2, 0).view(1, -1, *size) for f, size in zip(maps, model.backbone_feature_sizes)]
                    feat = emb[-1]
                    feat.retain_grad()
                    out = model(input_boxes=inputs["input_boxes"], image_embeddings=emb, multimask_output=False)
                    logit = out.pred_masks
                    fg = (logit > 0).float()
                    (logit * (fg if fg.sum() > 0 else torch.ones_like(fg))).sum().backward()
                w = feat.grad.mean(dim=(2, 3), keepdim=True)
                cam = torch.relu((w * feat).sum(1))[0].detach().cpu().numpy()
                cams.append(xai._up(cam, (SIZE, SIZE)))
        except Exception as exc:
            cams, cam_error = None, f"{type(exc).__name__}: {exc}"[:300]
    return preds, sum(p.numel() for p in model.parameters()) / 1e6, cams, cam_error


def _sam2_package(te, boxes, want_cams: bool):
    import numpy as np
    import torch

    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "git+https://github.com/facebookresearch/sam2.git"])
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    predictor = SAM2ImagePredictor.from_pretrained("facebook/sam2-hiera-small")
    preds = []
    for img, box in zip(te[0], boxes):
        m = np.zeros((SIZE, SIZE), dtype=np.uint8)
        if box is not None:
            with torch.inference_mode():
                predictor.set_image(img)
                masks, _, _ = predictor.predict(box=np.array(box), multimask_output=False)
            m = (masks[0] > 0).astype(np.uint8)
        preds.append(m)
    return preds, sum(p.numel() for p in predictor.model.parameters()) / 1e6, None, "not available with the reference package"


def _run_sam2(te, boxes, prompt: str, want_cams: bool):
    """SAM 2 is not trained: it is prompted with a box per image. Tries the transformers port, then the reference package."""
    errors = []
    for how, fn in (("transformers", _sam2_transformers), ("sam2 package", _sam2_package)):
        try:
            preds, params, cams, cam_error = fn(te, boxes, want_cams)
            info = {"params_m": params, "fine_tuned": False, "prompt": prompt, "loaded_with": how,
                    "n_without_prompt": sum(b is None for b in boxes)}
            if cams is not None:
                info["_cams"] = cams
                info["xai_method"] = "Grad-CAM on the image-encoder embedding, for the box prompt"
            elif want_cams:
                info["xai_error"] = cam_error
            return preds, info
        except Exception as exc:
            errors.append(f"{how}: {type(exc).__name__}: {exc}"[:300])
    raise RuntimeError(" | ".join(errors))


def run_sam2(tr, va, te):
    """The oracle: the box is taken from the ground-truth mask, which the other models never see (a diagnostic)."""
    return _run_sam2(te, [_bbox(g) for g in te[1]], "bounding box of the ground-truth mask (oracle)", True)


def run_sam2auto(tr, va, te):
    """End to end: the box is taken from the mask another model predicted (YOLO, else DeepLab, else DINO)."""
    src = next((k for k in ("yolo", "deeplab", "deeplabv2", "unet", "dino") if k in PREDS), None)
    if src is None:
        raise RuntimeError("SAM 2 needs the boxes of another model's predictions: run YOLO, DeepLab or DINO with it")
    return _run_sam2(te, [_bbox(m) for m in PREDS[src]], f"bounding box of the mask predicted by {MODEL_KEYS[src]}", False)


RUNNERS = {"deeplab": run_deeplab, "deeplabv2": run_deeplabv2, "unet": run_unet, "dino": run_dino, "yolo": run_yolo, "sam2auto": run_sam2auto, "sam2": run_sam2}


def model_key(name: str) -> str | None:
    n = name.lower()
    if re.search(r"deeplab[\s_\-]*(v|version)?[\s_\-]*2\b", n):
        return "deeplabv2"
    if "deeplab" in n:
        return "deeplab"
    if re.search(r"u[\s_\-]*net", n):
        return "unet"
    if "dino" in n:
        return "dino"
    if "yolo" in n:
        return "yolo"
    if "sam" in n:
        return "sam2auto" if re.search(r"auto|end|detector|predicted", n) else "sam2"
    return None


# ----- figures ------------------------------------------------------------------------------------------------------

def draw(results: dict, examples) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ok = {k: v for k, v in results["seg_models"].items() if v.get("status") == "success"}
    if ok:
        fig, ax = plt.subplots(figsize=(7, 3.5))
        w = 0.38
        for j, (metric, label) in enumerate((("dice", "Dice"), ("iou", "IoU"))):
            vals = [v[metric]["mean"] for v in ok.values()]
            err = [[v[metric]["mean"] - v[metric]["ci_low"] for v in ok.values()],
                   [v[metric]["ci_high"] - v[metric]["mean"] for v in ok.values()]]
            ax.bar([i + (j - 0.5) * w for i in range(len(ok))], vals, w, yerr=err, capsize=3, label=label)
        ax.set_xticks(range(len(ok)))
        ax.set_xticklabels([v["label"] for v in ok.values()], rotation=15, ha="right")
        ax.set_ylim(0, 1)
        ax.set_ylabel("score on the test images")
        ax.legend()
        fig.tight_layout()
        fig.savefig(OUT / "seg_comparison.png", dpi=200)
        plt.close(fig)
    if examples:
        imgs, gts, preds = examples
        cols = 2 + len(preds)
        fig, axes = plt.subplots(len(imgs), cols, figsize=(1.8 * cols, 1.8 * len(imgs)), squeeze=False)
        for r in range(len(imgs)):
            axes[r][0].imshow(imgs[r])
            axes[r][1].imshow(imgs[r])
            axes[r][1].contour(gts[r], levels=[0.5], colors="lime", linewidths=1)
            for c, (name, pr) in enumerate(preds.items()):
                axes[r][2 + c].imshow(imgs[r])
                axes[r][2 + c].contour(pr[r], levels=[0.5], colors="red", linewidths=1)
                if r == 0:
                    axes[r][2 + c].set_title(name, fontsize=7)
            if r == 0:
                axes[r][0].set_title("image", fontsize=7)
                axes[r][1].set_title("ground truth", fontsize=7)
            for a in axes[r]:
                a.axis("off")
        fig.tight_layout()
        fig.savefig(OUT / "seg_examples.png", dpi=200)
        plt.close(fig)


# ----- what the paper needs around the scores ------------------------------------------------------------------------

def method_facts(device: str) -> dict:
    """What was actually done, so the writer states it instead of guessing (and does not claim what was not done)."""
    return {
        "split": ("by group (GROUP_REGEX), a group is never divided" if GROUP_REGEX else
                  "by image, seeded; images of one subject or scan can fall on both sides (no group key was given)"),
        "seed": SEED, "image_size": SIZE, "epochs_trained_models": EPOCHS, "batch_size": BATCH,
        "optimiser": "AdamW, weight decay 1e-4 (DeepLab v3 and v2 learning rate 1e-4, U-Net 1e-3, DINO head 1e-3); YOLO: Ultralytics defaults",
        "loss": "binary cross-entropy + soft Dice (DeepLab, DINO head); the Ultralytics segmentation loss (YOLO)",
        "augmentation": "random horizontal flip (DeepLab v3, DeepLab v2, U-Net, DINO head); the Ultralytics default augmentation (YOLO); nothing else",
        "model_selection": "the weights with the best validation Dice (DeepLab, DINO head); Ultralytics best.pt on validation (YOLO)",
        "initialisation": {"deeplab": "torchvision DeepLabV3-ResNet50 pretrained weights, fine-tuned end to end (not trained from scratch)",
                           "deeplabv2": "DeepLab v2 as published (dilated ResNet-101 + ASPP-sum, no CRF), ImageNet-pretrained backbone, ASPP trained from scratch, fine-tuned end to end",
                           "unet": "U-Net with an ImageNet-pretrained ResNet-34 encoder; the decoder is trained from scratch; everything fine-tuned end to end",
                           "dino": "DINOv2-small backbone, frozen; the convolutional head is trained from scratch",
                           "yolo": "YOLOv8n-seg COCO weights, fine-tuned",
                           "sam2": "SAM 2.1 hiera-small, not trained or fine-tuned in any way"},
        "metrics": "Dice and IoU per test image; mean with a 95% percentile bootstrap interval (1000 resamples) over the scored test images; "
                   "test images with an empty ground-truth mask are not scored",
        "explanations": "Grad-CAM (DeepLab v3, DeepLab v2, U-Net, DINO head, SAM 2), EigenCAM (YOLO); target = the summed logit over the pixels the model "
                        "labels foreground (never the ground truth); scored by the pointing game and the share of map energy in the lesion",
        "not_done": ["no fine-tuning (LoRA or other) of SAM 2", "pixel accuracy is not computed", f"one split (SPLIT_SEED {SEED}); training variance is measured only if the run is repeated with other TRAIN_SEED values (this run: TRAIN_SEED {TRAIN_SEED})",
                     "no test-time augmentation", "no external test set"],
        "device": device,
    }


def _stale() -> None:
    """Outputs of an earlier run in this folder must not be mistaken for this run's."""
    for name in ("seg_results.json", "split_info.json", "seg_comparison.png", "seg_examples.png", "dataset_profile.json",
                 "dataset_profile.png", "dataset_samples.png", "xai_maps.png", "edge_pack.zip"):
        (OUT / name).unlink(missing_ok=True)
    shutil.rmtree(EDGE_DIR, ignore_errors=True)


def _pack_edge(results: dict, te, train, test_pairs: list) -> None:
    """Everything the Jetson needs in one file: the ONNX models, the test folder (the original image and mask files of every scored
    test pair, plus the resized arrays in the same order), training images to calibrate INT8."""
    import zipfile

    import numpy as np

    models = {k: v["edge"] for k, v in results["seg_models"].items() if v.get("edge")}
    if not models:
        return
    n = len(train[0])
    pick = np.linspace(0, n - 1, min(128, n)).astype(int) if n else []
    np.savez_compressed(EDGE_DIR / "test_pack.npz", images=te[0], masks=te[1])
    folder = EDGE_DIR / "test"
    manifest = []
    for ip, mps in test_pairs:
        (folder / "images").mkdir(parents=True, exist_ok=True)
        (folder / "masks").mkdir(parents=True, exist_ok=True)
        shutil.copy(ip, folder / "images" / Path(ip).name)
        for mp in mps if isinstance(mps, (list, tuple)) else [mps]:
            shutil.copy(mp, folder / "masks" / Path(mp).name)
        manifest.append({"image": Path(ip).name, "masks": [Path(m).name for m in (mps if isinstance(mps, (list, tuple)) else [mps])]})
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2))
    np.savez_compressed(EDGE_DIR / "calib_pack.npz", images=train[0][pick])
    (EDGE_DIR / "edge_info.json").write_text(json.dumps({
        "image_size": SIZE, "input": "float32 1x3xSxS RGB in [0, 1]; normalisation is inside the model", "models": models,
        "n_test": int(len(te[0])), "test_folder": "test/ (images, masks, manifest.json; same order as test_pack.npz)", "n_calibration": int(len(pick)),
        "pytorch_dice": {k: results["seg_models"][k]["dice"]["mean"] for k in models}}, indent=2))
    with zipfile.ZipFile(OUT / "edge_pack.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(EDGE_DIR.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(EDGE_DIR).as_posix())


def _device_name() -> str:
    try:
        import torch

        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    except Exception:
        return "unknown"


# ----- main ---------------------------------------------------------------------------------------------------------

def _seed_everything(seed: int) -> None:
    """The initial weights, the batch order and the flips follow TRAIN_SEED, so a run can be repeated with another seed."""
    import random

    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def main() -> None:
    _stale()
    _seed_everything(TRAIN_SEED)
    raw = download()
    pairs = find_pairs(raw)
    if len(pairs) < 20:
        raise SystemExit(f"found only {len(pairs)} image/mask pairs under {raw}; this script needs a dataset with masks")
    parts = split(pairs)
    data = {k: load_all(v) if v else (None, None) for k, v in parts.items()}
    import numpy as np

    for k in ("train", "val", "test"):
        if data[k][0] is None:
            data[k] = (np.zeros((0, SIZE, SIZE, 3), np.uint8), np.zeros((0, SIZE, SIZE), np.uint8))
    te_imgs, te_masks = data["test"]
    keep = [i for i, m in enumerate(te_masks) if m.sum() > 0]  # Dice is undefined on an empty mask
    te = (te_imgs[keep], te_masks[keep])
    ext = load_external()
    n_te = len(te[1])
    te_run = te if ext is None else (np.concatenate([te[0], ext[0]]), np.concatenate([te[1], ext[1]]))  # the external images ride along; scored apart
    groups = {k: {group_of(p[0]) for p in v} for k, v in parts.items()} if GROUP_REGEX else {}
    info = {"dataset": DATASET or str(raw), "source": SOURCE, "seed": SEED, "image_size": SIZE, "epochs": EPOCHS,
            "split": "by group, seeded (GROUP_REGEX)" if GROUP_REGEX else "by image, seeded (no group key: images of one subject may fall on both sides)",
            "n_pairs": len(pairs), "n_train": len(parts["train"]), "n_val": len(parts["val"]), "n_test": len(parts["test"]),
            "n_test_scored": len(keep), "n_test_empty_mask_excluded": len(parts["test"]) - len(keep),
            "scored": "test images whose ground-truth mask is not empty",
            "train_seed": TRAIN_SEED, "test_scored_images": [Path(parts["test"][i][0]).name for i in keep]}
    if ext is not None:
        info["external"] = {"dataset": EXT_ID, "source": EXT_SOURCE, "n_available": ext[3], "n_scored": len(ext[2]), "sampled": bool(EXT_N and EXT_N < ext[3]),
                            "images": ext[2], "note": "never used for training, model selection or INT8 calibration"}
    if groups:
        info["n_groups"] = {k: len(v) for k, v in groups.items()}
        info["groups_shared_train_test"] = len(groups["train"] & groups["test"])
    (OUT / "split_info.json").write_text(json.dumps(info, indent=2))

    results: dict = {"split_info": info, "seg_models": {}, "method_facts": method_facts(_device_name())}
    try:  # the dataset as the reader needs to see it, before any model is trained
        import dataset_profile

        where = {id(p): k for k, v in parts.items() for p in v}
        items = [{"path": ip, "label": label_of(ip, raw), "masks": mp, "split": where[id(p)]} for p in pairs for ip, mp in [p]]
        results["dataset_profile"] = dataset_profile.profile(items, OUT, show_images=os.environ.get("SHOW_IMAGES", "1") != "0")
    except Exception as exc:  # never lose the benchmark to a plot
        results["dataset_profile_error"] = f"{type(exc).__name__}: {exc}"[:300]

    wanted = [w.strip() for w in os.environ.get("SEG_MODELS", "").split(",") if w.strip()]
    keys, unsupported = [], []
    for w in wanted or ["deeplab", "dino", "yolo", "sam2"]:
        k = model_key(w)
        if k is None:
            unsupported.append(w)
        elif k not in keys:
            keys.append(k)
    if "sam2" in keys and "sam2auto" not in keys:  # SAM 2 is reported twice: with an oracle box (diagnostic) and end to end
        keys.append("sam2auto")
    order = ["deeplab", "deeplabv2", "unet", "dino", "yolo", "sam2auto", "sam2"]
    keys.sort(key=order.index)
    results["requested_models"] = wanted
    for w in unsupported:
        results["seg_models"][w] = {"label": w, "status": "unsupported", "error": "no runner for this model name"}
    preds_by_model, cams_by_model = {}, {}
    for k in keys:
        t0 = time.perf_counter()
        print(f"=== {k} ===", flush=True)
        try:
            preds, extra = RUNNERS[k](data["train"], data["val"], te_run)
            cams = extra.pop("_cams", None)
            full_preds = preds  # SAM 2 takes its boxes from these, for the external images too
            if ext is not None:
                ext_score = score(preds[n_te:], ext[1])
                preds, cams = preds[:n_te], (cams[:n_te] if cams is not None else None)
                extra["external"] = ext_score
            entry = {"label": MODEL_KEYS[k], "status": "success", **score(preds, te[1]), **extra,
                     "train_and_predict_seconds": round(time.perf_counter() - t0, 1)}
            if cams is not None:
                import xai

                s = xai.score(cams, list(te[1]))
                entry["xai"] = {"method": extra.get("xai_method", ""), "n": s["n"], "uniform_energy": s["uniform_energy"],
                                "pointing_game": bootstrap_ci(s["pointing_game"]) if s["n"] else {},
                                "energy_in_region": bootstrap_ci(s["energy_in_region"]) if s["n"] else {}}
                cams_by_model[MODEL_KEYS[k]] = cams
            results["seg_models"][k] = entry
            preds_by_model[MODEL_KEYS[k]] = preds
            PREDS[k] = full_preds
        except Exception as exc:  # one model failing must not lose the others
            import traceback

            traceback.print_exc()
            results["seg_models"][k] = {"label": MODEL_KEYS[k], "status": "failed", "error": f"{type(exc).__name__}: {exc}"[:500]}
        (OUT / "seg_results.json").write_text(json.dumps(results, indent=2))
        import gc

        gc.collect()
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:
            pass
    if ext is not None:  # the same paired comparison on the external images
        try:
            import paired_bootstrap

            shadow = {"seg_models": {k: {"label": v["label"], "status": v["status"], "per_image": v["external"]["per_image"]}
                                     for k, v in results["seg_models"].items() if v.get("status") == "success" and "external" in v}}
            (OUT / "external").mkdir(exist_ok=True)
            results["external_paired_comparison"] = paired_bootstrap.from_results(shadow, OUT / "external")
        except Exception as exc:
            results["external_paired_comparison_error"] = f"{type(exc).__name__}: {exc}"[:300]
    n_ex = min(N_XAI, len(keep))
    draw(results, (te[0][:n_ex], te[1][:n_ex], {n: p[:n_ex] for n, p in preds_by_model.items()}) if n_ex else None)
    if cams_by_model and n_ex:
        try:
            import xai

            xai.figure(te[0][:n_ex], te[1][:n_ex], {n: c[:n_ex] for n, c in cams_by_model.items()}, OUT / "xai_maps.png")
        except Exception as exc:
            results["xai_figure_error"] = f"{type(exc).__name__}: {exc}"[:300]
    if EDGE:
        try:
            _pack_edge(results, te, data["train"], [parts["test"][i] for i in keep])
        except Exception as exc:
            results["edge_pack_error"] = f"{type(exc).__name__}: {exc}"[:300]
    done = {k for k, v in results["seg_models"].items() if v.get("status") == "success"}
    asked = {model_key(w) for w in wanted if model_key(w)} | ({"sam2auto"} if "sam2" in keys else set())
    results["models_missing"] = sorted(asked - done) + unsupported
    try:  # paired comparison of the models on the same test images (needs the per-image scores saved above)
        import paired_bootstrap

        results["paired_comparison"] = paired_bootstrap.from_results(results, OUT)
    except Exception as exc:
        results["paired_comparison_error"] = f"{type(exc).__name__}: {exc}"[:300]
    if "pairs" not in results.get("paired_comparison", {}):  # the output files exist either way, so a missing comparison never fails the run
        (OUT / "paired_results.json").write_text(json.dumps({"error": results.get("paired_comparison_error") or results.get("paired_comparison", {}).get("error", "not computed")}))
        (OUT / "paired_dice_table.tex").write_text("% not computed\n")
    (OUT / "seg_results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps({k: (v.get("dice", {}).get("mean"), v["status"]) for k, v in results["seg_models"].items()}, indent=2))
    if not done:
        raise SystemExit("no model produced a result")


if __name__ == "__main__":
    main()
