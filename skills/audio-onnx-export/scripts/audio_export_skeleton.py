#!/usr/bin/env python3
"""Scaffold for audio-model ONNX export scripts.

Usage:
    python scripts/audio_export_skeleton.py --verify -a /path/to/audio.wav

Replace `export_fp32()` / `run_pytorch()` / `run_onnx_fp32()` with model-specific logic.

Return convention: `run_pytorch` and `run_onnx_fp32` must each return a
`(primary_output, aux_output)` tuple of numpy arrays so the verification
pipeline can compute max-abs-diff for both.
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from audio_onnx_common import (
    apply_export_env_defaults,
    build_audio_batch,
    collect_audio_files,
    compute_xrt,
    log_diff,
    log_kv_row,
    log_runtime,
    ok,
    path_style,
    run_timed,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audio ONNX export scaffold")
    parser.add_argument("--output", "-o", required=True, help="Output ONNX path")
    parser.add_argument("--verify", action="store_true", help="Run verification")
    parser.add_argument("--verify-audio", "-a", help="Verification audio path")
    parser.add_argument("--sample-rate", type=int, default=16000, help="Audio sample rate")
    parser.add_argument("--device", default="cpu", help="Model device")
    return parser.parse_args()


def load_model(device: str):
    """TODO: load and return your model."""
    raise NotImplementedError


def export_fp32(model, output_path: Path) -> None:
    """TODO: export fp32 ONNX with raw-audio input + in-graph preprocessor."""
    raise NotImplementedError


def run_pytorch(model, audio: torch.Tensor, audio_lengths: torch.Tensor):
    """TODO: return model outputs for PyTorch baseline."""
    raise NotImplementedError


def run_onnx_fp32(onnx_path: Path, audio_np: np.ndarray, lengths_np: np.ndarray):
    """TODO: return ONNX outputs."""
    sess = ort.InferenceSession(onnx_path.as_posix(), providers=["CPUExecutionProvider"])
    return sess.run(None, {"audio": audio_np, "audio_lengths": lengths_np})


def main() -> int:
    args = parse_args()
    apply_export_env_defaults()

    output_path = Path(args.output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    model = load_model(args.device)
    export_fp32(model, output_path)
    log.info("%s: %s", ok("Exported ONNX"), path_style(output_path))

    if not args.verify:
        return 0

    sample_rate = args.sample_rate
    verify_files = (
        collect_audio_files(Path(args.verify_audio), limit=1) if args.verify_audio else []
    )
    device = torch.device(args.device)
    audio, audio_lengths, src = build_audio_batch(
        verify_files, sample_rate=sample_rate, device=device
    )
    log_kv_row(log, "INFO", "Verify source", str(src))

    (pt_out, pt_aux), pt_elapsed = run_timed(run_pytorch, model, audio, audio_lengths)
    (onnx_out, onnx_aux), onnx_elapsed = run_timed(
        run_onnx_fp32,
        output_path,
        audio.detach().cpu().numpy(),
        audio_lengths.detach().cpu().numpy(),
    )

    log_diff(log, "Output max abs diff", float(np.max(np.abs(pt_out - onnx_out))))
    log_diff(log, "Aux max abs diff", float(np.max(np.abs(pt_aux - onnx_aux))))

    xrt_pt = compute_xrt(pt_elapsed, audio_lengths.detach().cpu().tolist(), sample_rate)
    xrt_onnx = compute_xrt(onnx_elapsed, audio_lengths.detach().cpu().tolist(), sample_rate)
    log_runtime(log, "Runtime[PyTorch]", pt_elapsed, xrt_pt)
    log_runtime(log, "Runtime[ONNX-FP32]", onnx_elapsed, xrt_onnx)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
