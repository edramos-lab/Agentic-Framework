"""Turn the raw outputs of an exported segmentation network into a {0,1} mask (numpy + PIL only, so it runs on the Jetson too).

Shared by seg_benchmark.py (which checks every ONNX file against the PyTorch model on Colab) and seg_edge_benchmark.py (which
scores the TensorRT engines on the Jetson), so both measure the same thing.

  logits_mask(out)          one logit map (1x1xHxW) -> mask, threshold 0 (sigmoid 0.5)
  yolo_seg_mask(out0, out1) Ultralytics segmentation export: out0 = 1 x (4 + classes + 32) x anchors (xywh, class scores,
                            mask coefficients), out1 = 1 x 32 x h x w prototypes -> union of the masks of the kept detections
  dice(pred, gt)            Dice of two masks (both empty counts as 1)
"""

from __future__ import annotations

import numpy as np


def logits_mask(out: np.ndarray) -> np.ndarray:
    return (np.asarray(out).reshape(np.asarray(out).shape[-2:]) > 0).astype(np.uint8)


def _nms(boxes: np.ndarray, scores: np.ndarray, iou: float) -> list[int]:
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        rest = order[1:]
        x0, y0 = np.maximum(boxes[i, 0], boxes[rest, 0]), np.maximum(boxes[i, 1], boxes[rest, 1])
        x1, y1 = np.minimum(boxes[i, 2], boxes[rest, 2]), np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
        area = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
        order = rest[inter / (area(boxes[i]) + area(boxes[rest]) - inter + 1e-9) <= iou]
    return keep


def yolo_seg_mask(out0: np.ndarray, out1: np.ndarray, size: int, conf: float = 0.25, iou: float = 0.7) -> np.ndarray:
    from PIL import Image

    pred = np.asarray(out0)[0]  # (4 + nc + nm) x anchors
    protos = np.asarray(out1)[0]  # nm x h x w
    nm = protos.shape[0]
    nc = pred.shape[0] - 4 - nm
    scores = pred[4:4 + nc].max(0)
    keep = scores > conf
    mask = np.zeros((size, size), dtype=np.uint8)
    if not keep.any():
        return mask
    pred, scores = pred[:, keep], scores[keep]
    xywh = pred[:4].T
    boxes = np.stack([xywh[:, 0] - xywh[:, 2] / 2, xywh[:, 1] - xywh[:, 3] / 2,
                      xywh[:, 0] + xywh[:, 2] / 2, xywh[:, 1] + xywh[:, 3] / 2], 1)
    for i in _nms(boxes, scores, iou):
        coef = pred[4 + nc:, i]
        m = 1.0 / (1.0 + np.exp(-(coef @ protos.reshape(nm, -1)).reshape(protos.shape[1:])))
        m = np.asarray(Image.fromarray(m.astype(np.float32), mode="F").resize((size, size), Image.BILINEAR))
        x0, y0, x1, y1 = (int(max(0, v)) for v in boxes[i])
        crop = np.zeros_like(m, dtype=bool)
        crop[y0:int(min(size, boxes[i, 3])) + 1, x0:int(min(size, boxes[i, 2])) + 1] = True
        mask |= ((m > 0.5) & crop).astype(np.uint8)
    return mask


def dice(pred: np.ndarray, gt: np.ndarray) -> float:
    p, g = pred.astype(bool), gt.astype(bool)
    total = float(p.sum() + g.sum())
    return 1.0 if total == 0 else 2 * float((p & g).sum()) / total
