"""Run the segmentation models on the Jetson in TensorRT FP32, FP16 and INT8 and score them against the ground truth.

Runs on the Jetson host (python3 + numpy + PIL + docker; the INT8 calibration also needs the JetPack `tensorrt` module).  It reuses
the Triton container and trtexec plumbing of triton_benchmark.py, so the Jetson's own Triton and models are never touched.

Input: edge_pack.zip, carried over from the Colab step (seg_benchmark.py with EDGE_EXPORT=1): one ONNX file per exportable model,
the scored test images with their masks, training images for the INT8 calibration, and edge_info.json.  Every ONNX file takes a
1x3xSxS float RGB image in [0, 1]; the output is a logit map (DeepLab, DINO head) or the Ultralytics detection + prototype pair (YOLO),
turned into a mask by seg_postproc.py, the same code the Colab step used to check the export.
Models that cannot be exported (SAM 2 is a promptable encoder/decoder pair) are listed under "skipped" with the reason.

Every inference on the Jetson (the scores and the latency) uses the held-out test images only; training images are used
solely to calibrate INT8 (the engine needs them, and they never include a test image).

Settings: BENCH_RUNS=200  BENCH_WARMUP=50  BENCH_PRECISIONS=fp32,fp16,int8  BENCH_MODELS=deeplab,unet (default: every exported model)
Writes seg_edge_results.json: per model and precision the Dice and IoU on the test images (mean, 95% bootstrap interval), the change
in Dice against FP32, latency (mean, p50, p95), frames per second, the server's compute time and the engine size.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import seg_postproc  # noqa: E402
import triton_benchmark as tb  # noqa: E402

WORK = Path.cwd()
PRECISIONS = [p for p in os.environ.get("BENCH_PRECISIONS", "fp32,fp16,int8").split(",") if p]
SKIPPED_REASONS = {"sam2": "a promptable encoder/decoder pair that takes a box per image; not exported to a single TensorRT engine",
                   "sam2auto": "a promptable encoder/decoder pair that takes a box per image; not exported to a single TensorRT engine"}


def iou_dice(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
    p, g = pred.astype(bool), gt.astype(bool)
    inter, union, total = float((p & g).sum()), float((p | g).sum()), float(p.sum() + g.sum())
    return (1.0, 1.0) if union == 0 else (2 * inter / total, inter / union)


def ci(values: list[float], n: int = 1000) -> dict:
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(0)
    m = np.sort([rng.choice(v, size=len(v), replace=True).mean() for _ in range(n)])
    return {"mean": float(v.mean()), "ci_low": float(m[int(0.025 * n)]), "ci_high": float(m[int(0.975 * n) - 1])}


def unpack() -> tuple[dict, dict, dict]:
    pack = WORK / "edge_pack.zip"
    if not pack.exists():
        raise SystemExit("edge_pack.zip is missing: the Colab step (seg_benchmark.py with EDGE_EXPORT=1) did not produce it")
    folder = WORK / "edge"
    shutil.rmtree(folder, ignore_errors=True)
    zipfile.ZipFile(pack).extractall(folder)
    info = json.loads((folder / "edge_info.json").read_text())
    test, calib = np.load(folder / "test_pack.npz"), np.load(folder / "calib_pack.npz")
    if (folder / "test").is_dir():  # the dataset's test folder, kept on the Jetson next to the engines
        shutil.rmtree(WORK / "test", ignore_errors=True)
        shutil.copytree(folder / "test", WORK / "test")
        listed = len(json.loads((WORK / "test" / "manifest.json").read_text()))
        if listed != len(test["images"]):
            raise SystemExit(f"test folder lists {listed} images but test_pack.npz holds {len(test['images'])}")
    return info, {"images": test["images"], "masks": test["masks"]}, {"images": calib["images"]}


def nchw(img: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(img.transpose(2, 0, 1)[None].astype(np.float32) / 255.0)


def build(key: str, precision: str, calib_images: np.ndarray | None, fixed: list[str] | None = None) -> tuple[Path, dict]:
    """A TensorRT plan of edge/<key>.onnx built with trtexec inside the Triton image; INT8 is calibrated on training images."""
    plan = WORK / f"{key}_{precision}.plan"
    plan.unlink(missing_ok=True)
    extra: dict = {}
    cmd = tb.DOCKER_GPU + ["--entrypoint", "/usr/src/tensorrt/bin/trtexec", tb.IMAGE, f"--onnx=edge/{key}.onnx",
                           f"--saveEngine={plan.name}", "--memPoolSize=workspace:1024"]
    if precision == "fp16":
        cmd.append("--fp16")
    elif precision == "int8":
        cache = WORK / "edge" / f"{key}.calib.cache"
        import int8_calibration

        extra = int8_calibration.make_cache(WORK / "edge" / f"{key}.onnx", (nchw(i) for i in calib_images), cache, fp16=True)
        extra["n_images"] = int(len(calib_images))
        extra["source"] = "training images only"
        # INT8 with an FP16 fallback: layers TensorRT leaves unquantised stay in FP16 (the pure INT8 build is unreliable on attention)
        cmd += ["--int8", "--fp16", f"--calib=edge/{key}.calib.cache"]
    pinned: list[str] = list(fixed or [])
    exact = bool(fixed)  # names given as they are in the network; prefixes found from an error get "/*"
    workspace = 1024
    for attempt in range(6):
        specs = [p if exact and p in (fixed or []) else f"{p}/*" for p in pinned]
        run = [c.replace("--memPoolSize=workspace:1024", f"--memPoolSize=workspace:{workspace}") for c in cmd]
        if specs:
            run += ["--precisionConstraints=prefer", "--layerPrecisions=" + ",".join(f"{s}:fp16" for s in specs),
                    "--layerOutputTypes=" + ",".join(f"{s}:fp16" for s in specs)]
        proc = tb.sh(run)
        if proc.returncode == 0 and plan.exists():
            break
        out = proc.stdout + proc.stderr
        if "OutOfMemory" in out and attempt < 3:  # the Jetson shares its memory with other containers: wait and ask for less
            import time

            time.sleep(30)
            workspace = max(256, workspace // 2)
            continue
        # a layer with no INT8 kernel (YOLO's prototype convolution on the Orin Nano) stays in FP16; the build is repeated
        import int8_calibration

        nxt = int8_calibration.widen(pinned, out) if precision == "int8" else None
        if nxt is None:
            raise RuntimeError(f"trtexec {precision} failed: {out[-500:]}")
        pinned.append(nxt)
    else:
        raise RuntimeError(f"trtexec {precision} failed after retries")
    if pinned:
        extra["layers_kept_in_fp16"] = pinned
    return plan, extra


def stage(name: str, plan: Path) -> None:
    d = tb.write_config(name, f'name: "{name}"\nplatform: "tensorrt_plan"\nmax_batch_size: 0\n')
    shutil.copy(plan, d / "1" / "model.plan")


def infer(name: str, x: np.ndarray) -> list[np.ndarray]:
    """All outputs of one image through Triton (KServe v2, binary tensors)."""
    _, _, raw = tb.http_call("GET", f"/v2/models/{name}")
    meta = json.loads(raw)
    payload = x.astype(np.float32).tobytes()
    header = json.dumps({
        "inputs": [{"name": meta["inputs"][0]["name"], "shape": list(x.shape), "datatype": "FP32",
                    "parameters": {"binary_data_size": len(payload)}}],
        "outputs": [{"name": o["name"], "parameters": {"binary_data": True}} for o in meta["outputs"]],
    }).encode()
    status, hdrs, body = tb.http_call("POST", f"/v2/models/{name}/infer", header + payload,
                                      {"Inference-Header-Content-Length": str(len(header))})
    if status != 200:
        raise RuntimeError(f"infer returned HTTP {status}: {body[:200]!r}")
    n = int({k.lower(): v for k, v in hdrs.items()}["inference-header-content-length"])
    head, blob, outs, at = json.loads(body[:n]), body[n:], [], 0
    for o in head["outputs"]:
        size = int(np.prod(o["shape"])) * 4
        outs.append(np.frombuffer(blob[at:at + size], dtype=np.float32).reshape(o["shape"]))
        at += size
    return outs


def bench(name: str, test: dict) -> dict:
    """Latency over the test images themselves (cycled), through Triton; no synthetic input."""
    import time

    xs = [nchw(i) for i in test["images"]]
    for k in range(tb.WARMUP):
        infer(name, xs[k % len(xs)])
    n0, ms0 = tb.server_compute_ms(name)
    times = []
    for k in range(tb.RUNS):
        t0 = time.perf_counter()
        infer(name, xs[k % len(xs)])
        times.append((time.perf_counter() - t0) * 1000)
    n1, ms1 = tb.server_compute_ms(name)
    t = np.asarray(times)
    return {"client_mean_ms": float(t.mean()), "client_std_ms": float(t.std()), "client_p50_ms": float(np.percentile(t, 50)),
            "client_p95_ms": float(np.percentile(t, 95)), "fps": float(1000.0 / t.mean()),
            "server_compute_mean_ms": (ms1 - ms0) / max(n1 - n0, 1), "latency_images": "the test images"}


def mask_of(kind: str, outs: list[np.ndarray], size: int) -> np.ndarray:
    if kind == "yolo":
        by_rank = sorted(outs, key=lambda o: o.ndim == 4)  # the 3-d output holds the detections, the 4-d one the prototypes
        return seg_postproc.yolo_seg_mask(by_rank[0], by_rank[1], size)
    return seg_postproc.logits_mask(outs[0])


def score(name: str, kind: str, test: dict, size: int) -> dict:
    d, j = [], []
    for img, gt in zip(test["images"], test["masks"]):
        a, b = iou_dice(mask_of(kind, infer(name, nchw(img)), size), gt)
        d.append(a)
        j.append(b)
    return {"dice": ci(d), "iou": ci(j), "n_test": len(d)}


def main() -> None:
    info, test, calib = unpack()
    size = int(info["image_size"])
    results: dict = {"device": tb.device_label(), "image_size": size, "batch": 1, "runs": tb.RUNS, "warmup": tb.WARMUP,
                     "triton_image": tb.IMAGE, "n_test": int(len(test["images"])), "test_folder": str(WORK / "test"), "precisions": PRECISIONS,
                     "int8_mode": "INT8 with FP16 fallback, calibrated on training images", "seg_edge": {}, "skipped": {}}
    for key in ("sam2", "sam2auto"):
        results["skipped"][key] = SKIPPED_REASONS[key]
    shutil.rmtree(tb.REPO, ignore_errors=True)
    tb.REPO.mkdir()
    try:
        tb.start_triton()
        for key, meta in info["models"].items():
            if os.environ.get("BENCH_MODELS") and key not in os.environ["BENCH_MODELS"].split(","):
                continue
            entry = {"kind": meta["kind"], "pytorch_dice_on_colab": info["pytorch_dice"].get(key),
                     "onnx_check_on_colab": meta.get("check"), "precisions": {}}
            results["seg_edge"][key] = entry
            def run_one(precision: str, fixed: list[str] | None = None) -> dict:
                name = f"seg_{key}_{precision}"
                try:
                    plan, extra = build(key, precision, calib["images"], fixed)
                    stage(name, plan)
                    status, _, body = tb.http_call("POST", f"/v2/repository/models/{name}/load")
                    if status != 200:
                        raise RuntimeError(body.decode()[:500])
                    res = bench(name, test)
                    res.update(score(name, meta["kind"], test, size))
                    res["status"] = "success"
                    res["engine_mb"] = plan.stat().st_size / 1e6
                    if extra:
                        res["calibration"] = extra
                    return res
                except Exception as exc:  # one failed engine must not sink the rest
                    return {"status": "failed", "error": str(exc)[:600]}
                finally:
                    tb.http_call("POST", f"/v2/repository/models/{name}/unload")

            for precision in PRECISIONS:
                entry["precisions"][precision] = run_one(precision)
                ref, res = entry["precisions"].get("fp32", {}), entry["precisions"][precision]
                # a quantised build whose Dice collapses (the logit threshold is sensitive to the output head) is rebuilt with the head in FP16
                if (precision == "int8" and res.get("status") == "success" and ref.get("status") == "success"
                        and res["dice"]["mean"] < 0.5 * ref["dice"]["mean"]):
                    import int8_calibration

                    head = int8_calibration.head_layers(WORK / "edge" / f"{key}.onnx")
                    retry = run_one("int8", head) if head else None
                    if retry and retry.get("status") == "success":
                        retry["first_int8_build"] = {"dice": res["dice"], "note": "collapsed; rebuilt with the last layers kept in FP16"}
                        entry["precisions"][precision] = retry
            ref = entry["precisions"].get("fp32", {})
            for res in entry["precisions"].values():
                if res.get("status") == "success" and ref.get("status") == "success":
                    res["dice_change_vs_fp32"] = res["dice"]["mean"] - ref["dice"]["mean"]
    finally:
        tb.sh(["docker", "rm", "-f", tb.CONTAINER])
    (WORK / "seg_edge_results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
