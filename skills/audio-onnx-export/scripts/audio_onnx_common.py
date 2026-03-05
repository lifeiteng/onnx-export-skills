#!/usr/bin/env python3
"""Shared utilities for audio-model ONNX export scripts.

These helpers are extracted from production exporter patterns (for example
`parakeet_onnx.py` / `sortformer_onnx.py`) so model-specific scripts can keep
only model logic and reuse stable export plumbing.
"""

import contextlib
import logging
import os
import sys
import time
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import TypeVar

import colorful as cf
import numpy as np
import onnx
import torch
import torchaudio

T = TypeVar("T")

_log = logging.getLogger(__name__)

SUPPORTED_AUDIO_SUFFIXES: tuple[str, ...] = (
    ".wav",
    ".flac",
    ".ogg",
    ".mp3",
    ".m4a",
)


def apply_export_env_defaults() -> None:
    """Apply stable defaults for ONNX export/runtime processes."""
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("ORT_LOG_SEVERITY_LEVEL", "1")
    os.environ.setdefault("NUMBA_DISABLE_JIT", "1")


def collect_audio_files(
    root: Path,
    limit: int,
    suffixes: Sequence[str] = SUPPORTED_AUDIO_SUFFIXES,
) -> list[Path]:
    """Collect audio files under *root* up to *limit* with BFS order."""
    if limit <= 0:
        return []

    root = root.expanduser().resolve()
    suffix_whitelist = {s.lower() for s in suffixes}

    if root.is_file():
        return [root] if root.suffix.lower() in suffix_whitelist else []

    if not root.exists():
        return []

    files: list[Path] = []
    queue: deque[Path] = deque([root])
    while queue and len(files) < limit:
        current = queue.popleft()
        try:
            entries = sorted(current.iterdir())
        except PermissionError:
            continue

        for entry in entries:
            if entry.is_dir():
                queue.append(entry)
            elif entry.is_file() and entry.suffix.lower() in suffix_whitelist:
                files.append(entry)
                if len(files) >= limit:
                    break

    return files


def load_audio_mono(
    path: Path, sample_rate: int, max_duration_sec: float | None = None
) -> torch.Tensor:
    """Load mono float32 waveform `[samples]` and optionally crop by duration."""
    waveform, src_sample_rate = torchaudio.load(path.expanduser().resolve().as_posix())
    if waveform.dim() == 2 and waveform.size(0) > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if src_sample_rate != sample_rate:
        waveform = torchaudio.functional.resample(waveform, src_sample_rate, sample_rate)

    waveform = waveform.to(torch.float32).squeeze(0)
    if max_duration_sec is not None and max_duration_sec > 0:
        waveform = waveform[: int(sample_rate * max_duration_sec)]
    return waveform


def build_audio_batch(
    audio_files: Sequence[Path],
    sample_rate: int,
    device: torch.device,
    *,
    max_duration_sec: float | None = None,
    fallback_seconds: float = 5.0,
) -> tuple[torch.Tensor, torch.Tensor, str]:
    """Build padded audio batch and lengths.

    Returns `(audio, audio_lengths, source)` where:
    - `audio`: float32 `[B, T]`
    - `audio_lengths`: int64 `[B]`
    - `source`: first audio path label or `synthetic`
    """
    waveforms: list[torch.Tensor] = []
    lengths: list[int] = []

    for path in audio_files:
        wav = load_audio_mono(path, sample_rate=sample_rate, max_duration_sec=max_duration_sec)
        if wav.numel() == 0:
            continue
        waveforms.append(wav)
        lengths.append(int(wav.numel()))

    if waveforms:
        max_len = max(w.size(0) for w in waveforms)
        audio = torch.zeros(len(waveforms), max_len, dtype=torch.float32)
        for i, wav in enumerate(waveforms):
            audio[i, : wav.size(0)] = wav
        return (
            audio.to(device),
            torch.tensor(lengths, dtype=torch.int64, device=device),
            f"audio:{audio_files[0]}",
        )

    sample_count = int(sample_rate * fallback_seconds)
    synthetic = torch.randn(1, sample_count, dtype=torch.float32, device=device)
    return synthetic, torch.tensor([sample_count], dtype=torch.int64, device=device), "synthetic"


def _supports_color() -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("FORCE_COLOR") in {"1", "true", "True"}:
        return True
    if os.environ.get("TERM") == "dumb":
        return False
    return bool(getattr(sys.stderr, "isatty", lambda: False)())


def _paint(text: object, style: str) -> str:
    raw = str(text)
    if not _supports_color():
        return raw
    painter = getattr(cf, style, None)
    if painter is None:
        return raw
    return str(painter(raw))


def k(text: object) -> str:
    return _paint(text, "bold_cyan")


def ok(text: object) -> str:
    return _paint(text, "bold_green")


def warn(text: object) -> str:
    return _paint(text, "bold_yellow")


def err(text: object) -> str:
    return _paint(text, "bold_red")


def num(text: object) -> str:
    return _paint(text, "bold_magenta")


def path_style(text: object) -> str:
    return _paint(text, "bold_blue")


def log_kv_row(
    logger: logging.Logger,
    kind: str,
    key: str,
    value: str,
    suffix: str = "",
    key_width: int = 36,
) -> None:
    """Aligned key-value log row."""
    line = f"{key:<{key_width}} : {value}"
    if suffix:
        line = f"{line}  {suffix}"
    logger.info("%s %s", k(kind), line)


def _diff_color(value: float) -> Callable[[object], str]:
    if value <= 1e-4:
        return ok
    if value <= 1e-2:
        return warn
    return err


def log_diff(logger: logging.Logger, metric: str, value: float, label: str | None = None) -> None:
    key = metric if label is None else f"{metric}[{label}]"
    color = _diff_color(value)
    log_kv_row(logger, "DIFF", key, color(f"{value:.6f}"))


def run_timed(fn: Callable[..., T], *args, **kwargs) -> tuple[T, float]:
    """Run callable and return `(result, elapsed_seconds)` using perf counter."""
    start = time.perf_counter()
    result = fn(*args, **kwargs)
    elapsed = time.perf_counter() - start
    return result, elapsed


def compute_xrt(elapsed: float, audio_lengths: Iterable[int], sample_rate: int) -> float:
    """Compute speed factor (xRT = audio_duration / elapsed; >1 = faster than real-time)."""
    max_samples = max(int(v) for v in audio_lengths)
    audio_sec = max(float(max_samples) / float(sample_rate), 1e-9)
    return float(audio_sec / elapsed)


def log_runtime(logger: logging.Logger, tag: str, elapsed: float, xrt: float) -> None:
    xrt_color = ok if xrt >= 1.0 else err
    log_kv_row(logger, "TIME", tag, num(f"{elapsed:.4f}s"), f"xRT={xrt_color(f'{xrt:.2f}')}")


def ensure_single_file_onnx(onnx_path: Path) -> None:
    """Rewrite ONNX as single-file and remove stale `.onnx.data` sidecar."""
    onnx_path = onnx_path.expanduser().resolve()
    if not onnx_path.exists():
        return

    sidecar = onnx_path.with_suffix(onnx_path.suffix + ".data")
    tmp = onnx_path.with_suffix(onnx_path.suffix + ".singlefile.tmp")

    if tmp.exists():
        tmp.unlink()

    model = onnx.load(onnx_path.as_posix())
    onnx.save_model(model, tmp.as_posix(), save_as_external_data=False)
    tmp.replace(onnx_path)

    if sidecar.exists():
        sidecar.unlink()


def max_abs_diff(lhs: np.ndarray, rhs: np.ndarray) -> float:
    """Return max absolute difference between two arrays."""
    if lhs.shape != rhs.shape:
        raise ValueError(f"Shape mismatch: {lhs.shape} vs {rhs.shape}")
    return float(np.max(np.abs(lhs - rhs)))


@contextlib.contextmanager
def quiet_subprocess():
    """Suppress ALL output (NeMo/Lhotse/tqdm) via fd-level redirect."""
    # Save original file descriptors
    old_stdout_fd = os.dup(1)
    old_stderr_fd = os.dup(2)
    devnull_fd = os.open(os.devnull, os.O_WRONLY)

    # Redirect at fd level — catches C-level writes and StreamHandler
    os.dup2(devnull_fd, 1)
    os.dup2(devnull_fd, 2)
    os.close(devnull_fd)

    # Also swap Python-level objects
    old_stdout, old_stderr = sys.stdout, sys.stderr
    sys.stdout = open(os.devnull, "w")
    sys.stderr = open(os.devnull, "w")
    try:
        yield
    finally:
        # Restore Python-level
        sys.stdout.close()
        sys.stderr.close()
        sys.stdout = old_stdout
        sys.stderr = old_stderr
        # Restore fd-level
        os.dup2(old_stdout_fd, 1)
        os.dup2(old_stderr_fd, 2)
        os.close(old_stdout_fd)
        os.close(old_stderr_fd)


def find_nodes_by_weight_prefix(onnx_path, prefix):
    """Find ONNX node names whose weight inputs start with *prefix*."""
    import onnx as _onnx

    model = _onnx.load(str(onnx_path), load_external_data=False)
    matched = []
    for node in model.graph.node:
        for inp in node.input:
            if inp.startswith(prefix):
                matched.append(node.name)
                break
    return matched


class CalibrationReader:
    """Calibration data reader for static quantization."""

    def __init__(self, data_list):
        self._data = data_list
        self._iter = iter(data_list)

    def get_next(self):
        try:
            return next(self._iter)
        except StopIteration:
            return None

    def rewind(self):
        self._iter = iter(self._data)


def quantize_static_qdq(
    fp32_path,
    int8_path,
    int4_path,
    calib_data,
    *,
    op_types_to_quantize=None,
    nodes_to_exclude=None,
    use_preprocess=False,
    logger=None,
):
    """Quantize using QDQ static quantization."""
    if logger is None:
        logger = _log
    from onnxruntime.quantization import QuantFormat, QuantType, quantize_static

    data_file = fp32_path.with_suffix(fp32_path.suffix + ".data")
    use_ext = data_file.exists()

    preprocessed = fp32_path
    if use_preprocess:
        from onnxruntime.quantization import quant_pre_process

        preprocessed = fp32_path.with_suffix(".prep.onnx")
        try:
            quant_pre_process(str(fp32_path), str(preprocessed), auto_merge=True)
        except Exception:
            preprocessed = fp32_path

    reader = CalibrationReader(calib_data)

    quant_targets = []
    if int8_path is not None:
        quant_targets.append(("int8", int8_path, QuantType.QInt8))
    if int4_path is not None:
        quant_targets.append(("int4", int4_path, QuantType.QUInt4))
    if not quant_targets:
        return

    desc_parts = []
    if op_types_to_quantize:
        desc_parts.append(f"ops={','.join(op_types_to_quantize)}")
    if nodes_to_exclude:
        desc_parts.append(f"excl={len(nodes_to_exclude)} nodes")
    ops_desc = f" ({', '.join(desc_parts)})" if desc_parts else ""

    for label, out_path, wtype in quant_targets:
        logger.info(
            "Quantizing %s -> %s (QDQ static)%s%s",
            path_style(fp32_path.name),
            label,
            " (ext data)" if use_ext else "",
            ops_desc,
        )
        reader.rewind()
        try:
            quantize_static(
                str(preprocessed),
                str(out_path),
                calibration_data_reader=reader,
                quant_format=QuantFormat.QDQ,
                weight_type=wtype,
                activation_type=QuantType.QInt8 if wtype == QuantType.QInt8 else QuantType.QUInt8,
                use_external_data_format=use_ext,
                op_types_to_quantize=op_types_to_quantize,
                nodes_to_exclude=nodes_to_exclude,
            )
        except Exception as e:
            logger.warning("%s", err(f"SKIP {label} quantization failed: {e}"))

    if use_preprocess and preprocessed != fp32_path and preprocessed.exists():
        preprocessed.unlink()
        prep_data = preprocessed.with_suffix(preprocessed.suffix + ".data")
        if prep_data.exists():
            prep_data.unlink()


def quantize_dynamic_safe(fp32_path, int8_path, int4_path, *, nodes_to_exclude=None, logger=None):
    """Quantize using dynamic quantization (for decoder/simple models without Conv)."""
    if logger is None:
        logger = _log
    from onnxruntime.quantization import QuantType, quantize_dynamic

    data_file = fp32_path.with_suffix(fp32_path.suffix + ".data")
    use_ext = data_file.exists()

    quant_targets = []
    if int8_path is not None:
        quant_targets.append(("int8", int8_path, QuantType.QInt8))
    if int4_path is not None:
        quant_targets.append(("int4", int4_path, QuantType.QUInt4))
    if not quant_targets:
        return

    excl_desc = f" (excl={len(nodes_to_exclude)} nodes)" if nodes_to_exclude else ""
    for label, out_path, wtype in quant_targets:
        logger.info("Quantizing %s -> %s (dynamic)%s%s",
                     path_style(fp32_path.name), label,
                     " (ext data)" if use_ext else "",
                     excl_desc)
        try:
            quantize_dynamic(
                str(fp32_path),
                str(out_path),
                weight_type=wtype,
                use_external_data_format=use_ext,
                nodes_to_exclude=nodes_to_exclude,
            )
        except Exception as e:
            logger.warning("%s", err(f"SKIP {label} quantization failed: {e}"))


def make_ort_session(onnx_path):
    """Create ORT InferenceSession, handling external data for large models."""
    import onnxruntime as ort

    opts = ort.SessionOptions()
    # For models with external data, ORT needs the directory context
    return ort.InferenceSession(
        str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
    )


def onnx_file_size(path):
    """Total size of ONNX file + optional external data sidecar, in bytes."""
    p = Path(path)
    if not p.exists():
        return 0
    total = p.stat().st_size
    sidecar = p.with_suffix(p.suffix + ".data")
    if sidecar.exists():
        total += sidecar.stat().st_size
    return total


def fmt_size(nbytes):
    """Format bytes as human-readable MB or GB."""
    if nbytes >= 1024 * 1024 * 1024:
        return f"{nbytes / (1024 ** 3):.2f} GB"
    return f"{nbytes / (1024 ** 2):.1f} MB"


def log_model_sizes(out_dir, logger=None):
    """Log ONNX model sizes for all subnets and variants."""
    if logger is None:
        logger = _log

    logger.info(k("─" * 60))
    logger.info(k("Model sizes"))
    logger.info(k("─" * 60))

    subnets = ["encoder", "decoder", "joint"]
    variants = ["fp32", "int8", "int4"]
    totals = {v: 0 for v in variants}
    counts = {v: 0 for v in variants}  # how many subnets exist per variant

    sw = 8  # fixed width for size values like "2.31 GB", "45.1 MB", "N/A"
    na_pad = "N/A".rjust(sw)

    for subnet in subnets:
        parts = []
        for v in variants:
            p = Path(out_dir) / f"{subnet}_{v}.onnx"
            sz = onnx_file_size(p)
            totals[v] += sz
            if sz > 0:
                counts[v] += 1
                parts.append(f"{v.upper()}={num(fmt_size(sz).rjust(sw))}")
            else:
                parts.append(f"{v.upper()}={warn(na_pad)}")
        log_kv_row(logger, "SIZE", subnet, "  ".join(parts))

    # Total row
    n_subnets = len(subnets)
    parts = []
    for v in variants:
        sz = totals[v]
        if counts[v] == n_subnets:
            parts.append(f"{v.upper()}={num(fmt_size(sz).rjust(sw))}")
        elif counts[v] > 0:
            parts.append(f"{v.upper()}={warn(fmt_size(sz).rjust(sw))} ({counts[v]}/{n_subnets})")
        else:
            parts.append(f"{v.upper()}={warn(na_pad)}")
    log_kv_row(logger, "SIZE", "TOTAL", "  ".join(parts))

    # Compression ratio vs fp32 — only when all subnets exist
    if totals["fp32"] > 0 and counts["fp32"] == n_subnets:
        for v in ["int8", "int4"]:
            if counts[v] == n_subnets:
                ratio = totals[v] / totals["fp32"]
                color = ok if ratio < 0.8 else warn
                log_kv_row(logger, "SIZE", f"{v.upper()} / FP32", color(f"{ratio:.1%}"))
            elif counts[v] > 0:
                log_kv_row(logger, "SIZE", f"{v.upper()} / FP32",
                           warn(f"incomplete ({counts[v]}/{n_subnets} subnets)"))
