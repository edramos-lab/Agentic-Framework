"""Write a TensorRT INT8 calibration cache for an ONNX model, on the Jetson host.

Needs the `tensorrt` Python module (JetPack) and the CUDA runtime library; no pycuda or cuda-python.  Device
memory is handled through ctypes calls to libcudart.  `make_cache` feeds the given float32 NCHW batches to a
calibrator while TensorRT builds (and discards) a calibrated engine; the calibrator leaves its scale table in
`cache_path`, which `trtexec --int8 --calib=<cache_path>` then reads to build the real engine.

The entropy calibrator is the one `trtexec` reads caches with.  (A min-max cache was tried: it gave the right
accuracy only when the engine was built with the host's TensorRT, not through the Triton image's trtexec.)
"""

from __future__ import annotations

import ctypes
import glob
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import tensorrt as trt


def cudart() -> ctypes.CDLL:
    candidates = ["libcudart.so", *sorted(glob.glob("/usr/local/cuda*/lib64/libcudart.so*")),
                  *sorted(glob.glob("/usr/lib/aarch64-linux-gnu/libcudart.so*"))]
    for name in candidates:
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    raise RuntimeError("libcudart not found; is the CUDA toolkit installed on this host?")


def check(code: int, what: str) -> None:
    if code != 0:
        raise RuntimeError(f"{what} failed with CUDA error {code}")


def _calibrator(base):
    class Calibrator(base):
        def __init__(self, batches: Iterable[np.ndarray], cache_path: Path, shape: tuple[int, ...]):
            super().__init__()
            self.cuda = cudart()
            self.batches = iter(batches)
            self.cache_path = cache_path
            self.shape = shape
            self.nbytes = int(np.prod(shape)) * 4
            self.device = ctypes.c_void_p()
            check(self.cuda.cudaMalloc(ctypes.byref(self.device), ctypes.c_size_t(self.nbytes)), "cudaMalloc")
            self.used = 0

        def get_batch_size(self) -> int:
            return self.shape[0]

        def get_batch(self, names):  # noqa: ARG002
            batch = next(self.batches, None)
            if batch is None:
                return None
            batch = np.ascontiguousarray(batch, dtype=np.float32)
            if batch.shape != self.shape:
                raise ValueError(f"calibration batch has shape {batch.shape}, the network input is {self.shape}")
            check(self.cuda.cudaMemcpy(self.device, batch.ctypes.data_as(ctypes.c_void_p),
                                       ctypes.c_size_t(self.nbytes), 1), "cudaMemcpy")  # 1 = host to device
            self.used += 1
            return [int(self.device.value)]

        def read_calibration_cache(self):
            return None  # always calibrate from the supplied images

        def write_calibration_cache(self, cache) -> None:
            self.cache_path.write_bytes(bytes(cache))

        def free(self) -> None:
            self.cuda.cudaFree(self.device)

    return Calibrator


def head_layers(onnx_path: Path, n: int = 8) -> list[str]:
    """Names of the last `n` layers of the network (the output head), to keep out of INT8 when a quantised build collapses."""
    logger = trt.Logger(trt.Logger.ERROR)
    network = trt.Builder(logger).create_network(0)
    if not trt.OnnxParser(network, logger).parse_from_file(str(onnx_path)):
        return []
    return [network.get_layer(i).name for i in range(max(0, network.num_layers - n), network.num_layers)]


def widen(pinned: list[str], message: str) -> str | None:
    """The next layer-name prefix to keep in FP16, read from a TensorRT "no implementation for node X" message (None: nothing new)."""
    hit = re.search(r"implementation for node (\S+)", message)
    if not hit:
        return None
    node = hit.group(1)
    parts = node.split("/")
    prefix = "/".join(parts[:3]) if len(parts) > 4 else node.rsplit("/", 1)[0]  # the block the node belongs to (/model.22/proto)
    while prefix in pinned and prefix.count("/") > 1:  # already pinned and still failing: widen to the parent
        prefix = prefix.rsplit("/", 1)[0]
    return prefix if prefix and prefix not in pinned else None


class _Logger(trt.ILogger):
    """A TensorRT logger that remembers the layers TensorRT says it found no implementation for."""

    def __init__(self):
        super().__init__()
        self.unplaced: list[str] = []

    def log(self, severity, msg):
        if severity <= trt.ILogger.Severity.ERROR:
            hit = re.search(r"implementation for node (\S+)", msg)
            if hit:
                self.unplaced.append(hit.group(1))


def _pin_fp16(network, prefixes: list[str]) -> int:
    """Keep every float layer whose name starts with one of `prefixes` in FP16 (outside INT8); returns how many."""
    n = 0
    for i in range(network.num_layers):
        layer = network.get_layer(i)
        if not any(layer.name.startswith(p) for p in prefixes):
            continue
        if layer.type in (trt.LayerType.CONSTANT, trt.LayerType.SHAPE, trt.LayerType.SHUFFLE, trt.LayerType.GATHER):
            continue
        layer.precision = trt.float16
        for k in range(layer.num_outputs):
            if layer.get_output_type(k) == trt.float32:
                layer.set_output_type(k, trt.float16)
        n += 1
    return n


def _build(onnx_path: Path, batches, cache_path: Path, fp16: bool, workspace_mb: int, pinned: list[str]):
    logger = _Logger()
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_path)):
        raise RuntimeError("ONNX parse failed: " + "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    inp = network.get_input(0)
    shape = tuple(1 if d < 0 else d for d in inp.shape)  # a dynamic batch axis is calibrated at batch 1
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_mb << 20)
    config.set_flag(trt.BuilderFlag.INT8)
    if fp16:
        config.set_flag(trt.BuilderFlag.FP16)
    if pinned:
        config.set_flag(trt.BuilderFlag.PREFER_PRECISION_CONSTRAINTS)
        _pin_fp16(network, pinned)
    if any(d < 0 for d in inp.shape):
        profile = builder.create_optimization_profile()
        profile.set_shape(inp.name, shape, shape, shape)
        config.add_optimization_profile(profile)
    calibrator = _calibrator(trt.IInt8EntropyCalibrator2)(iter(batches), cache_path, shape)
    config.int8_calibrator = calibrator
    try:
        plan = builder.build_serialized_network(network, config)
    finally:
        calibrator.free()
    return plan, calibrator, shape, logger


def build_plan(onnx_path: Path, batches: Iterable[np.ndarray], cache_path: Path, fp16: bool = False,
               workspace_mb: int = 1024, attempts: int = 5):
    """Calibrate and build: returns (serialized plan, summary).  fp16 lets layers that gain nothing stay in FP16.

    When TensorRT finds no INT8 implementation for a node (YOLO's prototype convolution on the Orin Nano), the layers around that
    node are pinned to FP16 and the build is repeated; the pinned name prefixes are reported in the summary."""
    batches = list(batches)  # every attempt calibrates on the same images
    pinned: list[str] = []
    for _ in range(attempts):
        cache_path.unlink(missing_ok=True)
        plan, calibrator, shape, logger = _build(onnx_path, batches, cache_path, fp16, workspace_mb, pinned)
        if cache_path.exists():  # the cache is what trtexec reads; the host's own engine is not needed
            return plan, {"calibration_batches": calibrator.used, "input_shape": list(shape), "algorithm": "entropy",
                          "fp16_fallback": fp16, "tensorrt": trt.__version__, "pinned_to_fp16": pinned}
        if not logger.unplaced:
            break
        prefix = widen(pinned, f"implementation for node {logger.unplaced[0]}")
        if prefix is None:
            break
        pinned.append(prefix)
    raise RuntimeError("TensorRT produced no calibration cache" + (f" (tried pinning {pinned} to FP16)" if pinned else ""))


def make_cache(onnx_path: Path, batches: Iterable[np.ndarray], cache_path: Path, fp16: bool = False,
               workspace_mb: int = 1024) -> dict:
    """Run TensorRT's INT8 calibration of `onnx_path` over `batches`; returns a small summary of what was done."""
    return build_plan(onnx_path, batches, cache_path, fp16, workspace_mb)[1]
