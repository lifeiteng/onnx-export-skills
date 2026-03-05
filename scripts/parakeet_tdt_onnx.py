#!/usr/bin/env python3
"""ONNX export for nvidia/parakeet-tdt-0.6b-v3 (EncDecRNNTBPEModel).

Exports 3 ONNX subnets following RNNT architecture:
  1. encoder  — raw audio [B, T] -> encoder features [B, T', D]
  2. decoder  — prev_token [B, 1] + LSTM states -> decoder hidden [B, 1, D_dec] + new states
  3. joint    — enc_step [B, 1, D] + dec_step [B, 1, D_dec] -> logits [B, 1, 1, V]

Each subnet is exported as fp32. Quantization (int8/int4) is applied post-export.
Verification uses real audio from data/ directory.

Usage:
    python scripts/parakeet_tdt_onnx.py --verify -a data/
    python scripts/parakeet_tdt_onnx.py --skip-export --verify -a data/
"""

import argparse
import logging
import os
import sys
import time

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn

# Add skill scripts to path for shared utilities
sys.path.insert(
    0, os.path.join(os.path.dirname(__file__), "..", "skills", "audio-onnx-export", "scripts")
)
from audio_onnx_common import (
    apply_export_env_defaults,
    build_audio_batch,
    collect_audio_files,
    compute_xrt,
    ensure_single_file_onnx,
    err,
    k,
    load_audio_mono,
    log_diff,
    log_kv_row,
    log_runtime,
    max_abs_diff,
    num,
    ok,
    path_style,
    run_timed,
    warn,
)

apply_export_env_defaults()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(filename)s:%(lineno)d %(message)s",
)
log = logging.getLogger("parakeet_tdt_onnx")

# Suppress noisy NeMo / Lhotse / ORT / tqdm warnings
import contextlib
import warnings

warnings.filterwarnings("ignore", module=r"(nemo|lhotse|pytorch_lightning)")
for _quiet in (
    "nemo_logger", "nemo", "nemo.collections", "NeMo",
    "lhotse", "lhotse.cut", "lhotse.dataset",
    "pytorch_lightning", "lightning_fabric",
    "lhotse.lazy", "lhotse.serialization",
):
    logging.getLogger(_quiet).setLevel(logging.ERROR)


@contextlib.contextmanager
def _quiet_transcribe():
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

MODEL_NAME = "nvidia/parakeet-tdt-0.6b-v3"
SAMPLE_RATE = 16000
OPSET = 20

# Threshold for protobuf 2GB limit — models above this use external data
_LARGE_MODEL_BYTES = 2 * 1024 * 1024 * 1024


def _ensure_external_data(onnx_path):
    """For large ONNX (>2GB), save with external data. For small, save as single file."""
    from pathlib import Path

    p = Path(onnx_path)
    if not p.exists():
        return
    if p.stat().st_size < _LARGE_MODEL_BYTES:
        ensure_single_file_onnx(p)
        return
    # Already in external data format from dynamo export — leave as-is
    log.info("Encoder ONNX >2GB, keeping external data format")


# ---------------------------------------------------------------------------
# Export wrapper modules
# ---------------------------------------------------------------------------


class EncoderWrapper(nn.Module):
    """Wraps preprocessor + conformer encoder.

    Input:  audio [B, T] float32, audio_lengths [B] int64
    Output: encoder_out [B, T', D], encoder_lengths [B]
    """

    def __init__(self, preprocessor, encoder):
        super().__init__()
        self.preprocessor = preprocessor
        self.encoder = encoder

    def forward(self, audio: torch.Tensor, audio_lengths: torch.Tensor):
        processed, processed_lengths = self.preprocessor(input_signal=audio, length=audio_lengths)
        # encoder.forward_for_export returns (out [B, D, T'], lengths [B])
        enc_out, enc_lengths = self.encoder.forward_for_export(
            audio_signal=processed, length=processed_lengths
        )
        # Transpose to [B, T', D] for downstream RNNT convention
        return enc_out.transpose(1, 2), enc_lengths


class DecoderWrapper(nn.Module):
    """Wraps RNNT prediction network (LSTM decoder) for single-step inference.

    Input:  prev_token [B, 1] int64, h [num_layers, B, H], c [num_layers, B, H]
    Output: dec_out [B, 1, H], h_new, c_new
    """

    def __init__(self, decoder):
        super().__init__()
        self.prediction = decoder.prediction
        self.pred_rnn_layers = decoder.pred_rnn_layers
        self.pred_hidden = decoder.pred_hidden
        self.blank_idx = decoder.blank_idx

    def forward(
        self,
        prev_token: torch.Tensor,
        h: torch.Tensor,
        c: torch.Tensor,
    ):
        # Embed token
        embed = self.prediction["embed"](prev_token)  # [B, 1, embed_dim]
        # LSTM step
        rnn_out, (h_new, c_new) = self.prediction["dec_rnn"](embed, (h, c))
        return rnn_out, h_new, c_new


class JointWrapper(nn.Module):
    """Wraps RNNT joint network.

    Input:  enc_step [B, 1, D_enc], dec_step [B, 1, D_dec]
    Output: logits [B, 1, 1, V]
    """

    def __init__(self, joint):
        super().__init__()
        self.enc_proj = joint.enc
        self.pred_proj = joint.pred
        self.joint_net = joint.joint_net

    def forward(self, enc_step: torch.Tensor, dec_step: torch.Tensor):
        # Project both to joint dim
        f = self.enc_proj(enc_step)  # [B, 1, joint_hidden]
        g = self.pred_proj(dec_step)  # [B, 1, joint_hidden]
        # Broadcast add: [B, 1, 1, joint_hidden]
        h = f.unsqueeze(2) + g.unsqueeze(1)
        # Through joint_net (ReLU + Dropout + Linear -> logits)
        return self.joint_net(h)


# ---------------------------------------------------------------------------
# Load model
# ---------------------------------------------------------------------------


def load_nemo_model(device: str = "cpu"):
    log.info("%s %s ...", k("LOAD"), path_style(MODEL_NAME))

    # Suppress NeMo/Lhotse console noise before import
    import nemo.utils

    nemo.utils.logging.setLevel(logging.ERROR)

    import nemo.collections.asr as nemo_asr

    model = nemo_asr.models.ASRModel.from_pretrained(MODEL_NAME, map_location=device)
    model.eval()
    model.joint._fuse_loss_wer = False
    return model


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------


def _export_onnx(wrapper, args, out_path, input_names, output_names, dynamic_axes):
    """Export via dynamo, auto-handling external data for large models."""
    onnx_program = torch.onnx.export(
        wrapper,
        args,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=OPSET,
        dynamo=True,
    )
    onnx_program.save(str(out_path), external_data=True)


def export_encoder(wrapper: EncoderWrapper, out_path, device):
    log.info("%s encoder -> %s", k("EXPORT"), path_style(out_path))
    audio = torch.randn(1, SAMPLE_RATE * 3, device=device)
    audio_len = torch.tensor([SAMPLE_RATE * 3], dtype=torch.int64, device=device)

    _export_onnx(
        wrapper,
        (audio, audio_len),
        out_path,
        input_names=["audio", "audio_lengths"],
        output_names=["encoder_out", "encoder_lengths"],
        dynamic_axes={
            "audio": {0: "batch", 1: "time"},
            "audio_lengths": {0: "batch"},
            "encoder_out": {0: "batch", 1: "time_enc"},
            "encoder_lengths": {0: "batch"},
        },
    )


def export_decoder(wrapper: DecoderWrapper, out_path, device):
    log.info("%s decoder -> %s", k("EXPORT"), path_style(out_path))
    prev_token = torch.zeros(1, 1, dtype=torch.int64, device=device)
    h = torch.zeros(wrapper.pred_rnn_layers, 1, wrapper.pred_hidden, device=device)
    c = torch.zeros(wrapper.pred_rnn_layers, 1, wrapper.pred_hidden, device=device)

    _export_onnx(
        wrapper,
        (prev_token, h, c),
        out_path,
        input_names=["prev_token", "h_in", "c_in"],
        output_names=["dec_out", "h_out", "c_out"],
        dynamic_axes={
            "prev_token": {0: "batch"},
            "h_in": {1: "batch"},
            "c_in": {1: "batch"},
            "dec_out": {0: "batch"},
            "h_out": {1: "batch"},
            "c_out": {1: "batch"},
        },
    )


def export_joint(wrapper: JointWrapper, out_path, device):
    log.info("%s joint -> %s", k("EXPORT"), path_style(out_path))
    enc_step = torch.randn(1, 1, 1024, device=device)  # enc_hidden
    dec_step = torch.randn(1, 1, 640, device=device)  # pred_hidden

    _export_onnx(
        wrapper,
        (enc_step, dec_step),
        out_path,
        input_names=["enc_step", "dec_step"],
        output_names=["logits"],
        dynamic_axes={
            "enc_step": {0: "batch"},
            "dec_step": {0: "batch"},
            "logits": {0: "batch"},
        },
    )


# ---------------------------------------------------------------------------
# Quantization
# ---------------------------------------------------------------------------


class _CalibrationReader:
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


def build_encoder_calibration(audio_files, sample_rate, max_duration_sec=30.0):
    """Build calibration data for encoder from real audio files."""
    data_list = []
    for path in audio_files:
        wav = load_audio_mono(path, sample_rate=sample_rate, max_duration_sec=max_duration_sec)
        if wav.numel() == 0:
            continue
        data_list.append({
            "audio": wav.unsqueeze(0).numpy(),
            "audio_lengths": np.array([wav.numel()], dtype=np.int64),
        })
    return data_list


def build_decoder_calibration(model, n_samples=10):
    """Build calibration data for decoder using random token ids."""
    data_list = []
    pred_rnn_layers = model.decoder.pred_rnn_layers
    pred_hidden = model.decoder.pred_hidden
    vocab_size = model.decoder.vocab_size
    for _ in range(n_samples):
        data_list.append({
            "prev_token": np.array([[np.random.randint(0, vocab_size)]], dtype=np.int64),
            "h_in": np.random.randn(pred_rnn_layers, 1, pred_hidden).astype(np.float32),
            "c_in": np.random.randn(pred_rnn_layers, 1, pred_hidden).astype(np.float32),
        })
    return data_list


def build_joint_calibration(enc_fp32_path, dec_fp32_path, audio_files, model,
                            sample_rate, max_duration_sec=30.0):
    """Build calibration data for joint using encoder+decoder outputs from real audio."""
    data_list = []
    try:
        enc_sess = ort.InferenceSession(str(enc_fp32_path), providers=["CPUExecutionProvider"])
        dec_sess = ort.InferenceSession(str(dec_fp32_path), providers=["CPUExecutionProvider"])
    except Exception:
        return data_list

    pred_rnn_layers = model.decoder.pred_rnn_layers
    pred_hidden = model.decoder.pred_hidden
    blank_idx = model.decoder.blank_idx

    for path in audio_files[:3]:
        wav = load_audio_mono(path, sample_rate=sample_rate, max_duration_sec=max_duration_sec)
        if wav.numel() == 0:
            continue
        enc_out, _ = enc_sess.run(None, {
            "audio": wav.unsqueeze(0).numpy(),
            "audio_lengths": np.array([wav.numel()], dtype=np.int64),
        })
        # Get decoder output for blank token
        h = np.zeros((pred_rnn_layers, 1, pred_hidden), dtype=np.float32)
        c = np.zeros((pred_rnn_layers, 1, pred_hidden), dtype=np.float32)
        prev_token = np.array([[blank_idx]], dtype=np.int64)
        dec_out, _, _ = dec_sess.run(None, {"prev_token": prev_token, "h_in": h, "c_in": c})

        # Sample a few time steps
        T = enc_out.shape[1]
        for t in range(0, min(T, 10)):
            data_list.append({
                "enc_step": enc_out[:, t:t+1, :],
                "dec_step": dec_out,
            })
    return data_list


def quantize_static_qdq(
    fp32_path,
    int8_path,
    int4_path,
    calib_data,
    *,
    op_types_to_quantize=None,
    use_preprocess=False,
):
    """Quantize using QDQ static quantization."""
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

    reader = _CalibrationReader(calib_data)

    quant_targets = [("int8", int8_path, QuantType.QInt8)]
    if int4_path is not None:
        quant_targets.append(("int4", int4_path, QuantType.QUInt4))

    ops_desc = (
        f" ops={','.join(op_types_to_quantize)}"
        if op_types_to_quantize
        else " ops=ALL"
    )

    for label, out_path, wtype in quant_targets:
        log.info(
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
            )
        except Exception as e:
            log.warning("%s", err(f"SKIP {label} quantization failed: {e}"))

    if use_preprocess and preprocessed != fp32_path and preprocessed.exists():
        preprocessed.unlink()
        prep_data = preprocessed.with_suffix(preprocessed.suffix + ".data")
        if prep_data.exists():
            prep_data.unlink()


def quantize_dynamic_safe(fp32_path, int8_path, int4_path):
    """Quantize using dynamic quantization (for decoder/simple models without Conv)."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    data_file = fp32_path.with_suffix(fp32_path.suffix + ".data")
    use_ext = data_file.exists()

    quant_targets = [("int8", int8_path, QuantType.QInt8)]
    if int4_path is not None:
        quant_targets.append(("int4", int4_path, QuantType.QUInt4))

    for label, out_path, wtype in quant_targets:
        log.info("Quantizing %s -> %s (dynamic)%s",
                 path_style(fp32_path.name), label,
                 " (ext data)" if use_ext else "")
        try:
            quantize_dynamic(
                str(fp32_path),
                str(out_path),
                weight_type=wtype,
                use_external_data_format=use_ext,
            )
        except Exception as e:
            log.warning("%s", err(f"SKIP {label} quantization failed: {e}"))


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------


def _make_session(onnx_path):
    """Create ORT InferenceSession, handling external data for large models."""
    opts = ort.SessionOptions()
    # For models with external data, ORT needs the directory context
    return ort.InferenceSession(
        str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
    )


def _verify_encoder_variant(tag, enc_onnx_path, pt_enc_np, pt_len_np, audio, audio_lengths):
    """Verify a single encoder ONNX variant against PyTorch baseline."""
    from pathlib import Path

    if not Path(enc_onnx_path).exists():
        log.warning("%s %s not found, skipping", warn("SKIP"), path_style(enc_onnx_path))
        return
    try:
        sess = _make_session(enc_onnx_path)
    except Exception as e:
        log.warning("%s", err(f"SKIP Encoder[{tag}] session failed: {e}"))
        return

    # Use batch=1 for quantized models (QDQ preprocess may fix batch dim)
    audio_np = audio[0:1].cpu().numpy()
    audio_len_np = audio_lengths[0:1].cpu().numpy()

    def _run():
        return sess.run(None, {"audio": audio_np, "audio_lengths": audio_len_np})

    try:
        (ort_enc, ort_len), ort_time = run_timed(_run)
    except Exception as e:
        log.warning("%s", err(f"SKIP Encoder[{tag}] run failed: {e}"))
        return
    vtag = f"{tag:<7s}"
    # Compare only first sample from PyTorch output
    pt_enc_1 = pt_enc_np[0:1, :ort_enc.shape[1], :]
    log_diff(log, f"encoder_out   [{vtag}]", max_abs_diff(pt_enc_1, ort_enc))
    log_diff(log, f"encoder_len   [{vtag}]", max_abs_diff(pt_len_np[0:1], ort_len))

    lengths_list = audio_lengths.cpu().tolist()
    xrt = compute_xrt(ort_time, lengths_list, SAMPLE_RATE)
    log_runtime(log, f"Encoder [{vtag}]", ort_time, xrt)


def verify_encoder(model, enc_paths, audio, audio_lengths, device):
    """Compare PyTorch vs all ONNX encoder variants (fp32/int8/int4)."""
    enc_wrapper = EncoderWrapper(model.preprocessor, model.encoder).to(device)
    enc_wrapper.eval()

    with torch.no_grad():
        (pt_enc, pt_len), pt_time = run_timed(enc_wrapper, audio, audio_lengths)
    pt_enc_np = pt_enc.cpu().numpy()
    pt_len_np = pt_len.cpu().numpy()

    lengths_list = audio_lengths.cpu().tolist()
    xrt_pt = compute_xrt(pt_time, lengths_list, SAMPLE_RATE)
    log_runtime(log, "Encoder [PyTorch]", pt_time, xrt_pt)

    for tag, path in enc_paths:
        _verify_encoder_variant(tag, path, pt_enc_np, pt_len_np, audio, audio_lengths)


def _verify_decoder_variant(tag, dec_onnx_path, pt_out_np, pt_h_np, pt_c_np, inputs):
    """Verify a single decoder ONNX variant against PyTorch baseline."""
    from pathlib import Path

    if not Path(dec_onnx_path).exists():
        log.warning("%s %s not found, skipping", warn("SKIP"), path_style(dec_onnx_path))
        return
    try:
        sess = _make_session(dec_onnx_path)
    except Exception as e:
        log.warning("%s", err(f"SKIP Decoder[{tag}] session failed: {e}"))
        return
    ort_out, ort_h, ort_c = sess.run(None, inputs)
    vtag = f"{tag:<7s}"
    log_diff(log, f"decoder_out   [{vtag}]", max_abs_diff(pt_out_np, ort_out))
    log_diff(log, f"decoder_h     [{vtag}]", max_abs_diff(pt_h_np, ort_h))
    log_diff(log, f"decoder_c     [{vtag}]", max_abs_diff(pt_c_np, ort_c))


def verify_decoder(model, dec_paths, device):
    """Compare PyTorch vs all ONNX decoder variants."""
    dec_wrapper = DecoderWrapper(model.decoder).to(device)
    dec_wrapper.eval()

    prev_token = torch.zeros(1, 1, dtype=torch.int64, device=device)
    h = torch.zeros(model.decoder.pred_rnn_layers, 1, model.decoder.pred_hidden, device=device)
    c = torch.zeros(model.decoder.pred_rnn_layers, 1, model.decoder.pred_hidden, device=device)

    with torch.no_grad():
        pt_out, pt_h, pt_c = dec_wrapper(prev_token, h, c)

    pt_out_np = pt_out.cpu().numpy()
    pt_h_np = pt_h.cpu().numpy()
    pt_c_np = pt_c.cpu().numpy()
    inputs = {
        "prev_token": prev_token.cpu().numpy(),
        "h_in": h.cpu().numpy(),
        "c_in": c.cpu().numpy(),
    }

    for tag, path in dec_paths:
        _verify_decoder_variant(tag, path, pt_out_np, pt_h_np, pt_c_np, inputs)


def _verify_joint_variant(tag, joint_onnx_path, pt_logits_np, inputs):
    """Verify a single joint ONNX variant against PyTorch baseline."""
    from pathlib import Path

    if not Path(joint_onnx_path).exists():
        log.warning("%s %s not found, skipping", warn("SKIP"), path_style(joint_onnx_path))
        return
    try:
        sess = _make_session(joint_onnx_path)
    except Exception as e:
        log.warning("%s", err(f"SKIP Joint[{tag}] session failed: {e}"))
        return
    (ort_logits,) = sess.run(None, inputs)
    vtag = f"{tag:<7s}"
    log_diff(log, f"joint_logits  [{vtag}]", max_abs_diff(pt_logits_np, ort_logits))


def verify_joint(model, joint_paths, device):
    """Compare PyTorch vs all ONNX joint variants."""
    joint_wrapper = JointWrapper(model.joint).to(device)
    joint_wrapper.eval()

    enc_step = torch.randn(1, 1, 1024, device=device)
    dec_step = torch.randn(1, 1, 640, device=device)

    with torch.no_grad():
        pt_logits = joint_wrapper(enc_step, dec_step)

    pt_logits_np = pt_logits.cpu().numpy()
    inputs = {"enc_step": enc_step.cpu().numpy(), "dec_step": dec_step.cpu().numpy()}

    for tag, path in joint_paths:
        _verify_joint_variant(tag, path, pt_logits_np, inputs)


def _onnx_greedy_decode(enc_sess, dec_sess, joint_sess, audio_np, audio_lengths_np, model):
    """Run one ONNX greedy TDT decode pass. Returns (tokens, elapsed)."""
    blank_idx = model.decoder.blank_idx
    vocab_size = model.decoder.vocab_size
    num_tdt = model.joint.num_extra_outputs
    pred_rnn_layers = model.decoder.pred_rnn_layers
    pred_hidden = model.decoder.pred_hidden

    start = time.perf_counter()

    enc_out, enc_len = enc_sess.run(
        None, {"audio": audio_np, "audio_lengths": audio_lengths_np},
    )
    T = int(enc_len[0])

    h = np.zeros((pred_rnn_layers, 1, pred_hidden), dtype=np.float32)
    c = np.zeros((pred_rnn_layers, 1, pred_hidden), dtype=np.float32)
    prev_token = np.array([[blank_idx]], dtype=np.int64)
    dec_out, h, c = dec_sess.run(None, {"prev_token": prev_token, "h_in": h, "c_in": c})

    tokens = []
    t = 0
    max_steps = T * 10
    step = 0

    while t < T and step < max_steps:
        step += 1
        enc_step = enc_out[:, t : t + 1, :]
        logits = joint_sess.run(None, {"enc_step": enc_step, "dec_step": dec_out})[0]
        logit_vec = logits[0, 0, 0, :]

        token_logits = logit_vec[:vocab_size]
        blank_logit = logit_vec[blank_idx]
        dur_logits = logit_vec[vocab_size + 1 : vocab_size + 1 + num_tdt]
        dur_idx = int(np.argmax(dur_logits))
        best_token = int(np.argmax(token_logits))

        if blank_logit > token_logits[best_token]:
            t += max(1, dur_idx)
        else:
            tokens.append(best_token)
            prev_token = np.array([[best_token]], dtype=np.int64)
            dec_out, h, c = dec_sess.run(
                None, {"prev_token": prev_token, "h_in": h, "c_in": c}
            )
            t += dur_idx

    elapsed = time.perf_counter() - start
    return tokens, elapsed


def verify_e2e_greedy(
    model, enc_path, dec_path, joint_path, audio, audio_lengths, device,
    audio_files=None, variant="FP32", n_runs=10,
):
    """End-to-end greedy TDT decoding: PyTorch transcribe vs ONNX greedy loop."""
    import torchaudio

    # Show ground truth if .txt companion exists
    if audio_files:
        from pathlib import Path

        for af in audio_files:
            txt_path = Path(af).with_suffix(".txt")
            if txt_path.exists():
                gt_text = txt_path.read_text().strip()
                log_kv_row(log, "E2E ", "Ground truth", num(f'"{gt_text}"'), key_width=16)
                break

    # PyTorch transcribe
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        audio_path = f.name
        torchaudio.save(f.name, audio[0:1].cpu(), SAMPLE_RATE)

    pt_times = []
    pt_text = None
    for i in range(n_runs):
        t0 = time.perf_counter()
        with _quiet_transcribe():
            pt_result = model.transcribe([audio_path])
        pt_times.append(time.perf_counter() - t0)
        if pt_text is None:
            if isinstance(pt_result, (list, tuple)):
                item = pt_result[0]
                pt_text = item.text if hasattr(item, "text") else str(item)
            else:
                pt_text = str(pt_result)
    os.unlink(audio_path)

    # ONNX greedy decode
    tag = f"ONNX-{variant}"
    try:
        enc_sess = ort.InferenceSession(str(enc_path), providers=["CPUExecutionProvider"])
        dec_sess = ort.InferenceSession(str(dec_path), providers=["CPUExecutionProvider"])
        joint_sess = ort.InferenceSession(str(joint_path), providers=["CPUExecutionProvider"])
    except Exception as e:
        log.warning("%s", err(f"SKIP E2E[{variant}] session failed: {e}"))
        return

    # Always use batch=1 (first sample) — quantized models may have fixed batch dim
    audio_np = audio[0:1].cpu().numpy()
    audio_lengths_np = audio_lengths[0:1].cpu().numpy()

    ort_times = []
    ort_text = None
    for i in range(n_runs):
        tokens, elapsed = _onnx_greedy_decode(
            enc_sess, dec_sess, joint_sess, audio_np, audio_lengths_np, model
        )
        ort_times.append(elapsed)
        if ort_text is None:
            ort_text = model.tokenizer.ids_to_text(tokens)

    pt_label = "PyTorch"
    ort_label = f"ONNX-{variant}"
    w = max(len(pt_label), len(ort_label))

    kw = w + 6  # key width for E2E section
    log_kv_row(log, "E2E ", f"{pt_label:<{w}s}  text", ok(f'"{pt_text}"'), key_width=kw)
    log_kv_row(log, "E2E ", f"{ort_label:<{w}s}  text", ok(f'"{ort_text}"'), key_width=kw)
    match = pt_text.strip() == ort_text.strip()
    log_kv_row(log, "E2E ", "Text match", ok("EXACT MATCH") if match else err("MISMATCH"), key_width=kw)

    lengths_list = audio_lengths.cpu().tolist()
    pt_arr = np.array(pt_times)
    ort_arr = np.array(ort_times)

    pt_mean, pt_std = float(pt_arr.mean()), float(pt_arr.std())
    ort_mean, ort_std = float(ort_arr.mean()), float(ort_arr.std())

    xrt_pt = compute_xrt(pt_mean, lengths_list, SAMPLE_RATE)
    xrt_ort = compute_xrt(ort_mean, lengths_list, SAMPLE_RATE)

    def _fmt_stats(arr, xrt_val):
        mean_s = float(arr.mean())
        std_s = float(arr.std())
        min_s = float(arr.min())
        max_s = float(arr.max())
        xrt_color = ok if xrt_val >= 1.0 else err
        return (
            f"mean={num(f'{mean_s:.4f}s')} std={num(f'{std_s:.4f}s')} "
            f"min={num(f'{min_s:.4f}s')} max={num(f'{max_s:.4f}s')} "
            f"xRT={xrt_color(f'{xrt_val:.2f}')} ({n_runs} runs)"
        )

    log_kv_row(log, "PERF", f"{pt_label:<{w}s}", _fmt_stats(pt_arr, xrt_pt), key_width=kw)
    log_kv_row(log, "PERF", f"{ort_label:<{w}s}", _fmt_stats(ort_arr, xrt_ort), key_width=kw)

    if xrt_ort > 0 and xrt_pt > 0:
        speedup = xrt_ort / xrt_pt
        color = ok if speedup >= 1.0 else warn
        log_kv_row(log, "E2E ", "Speedup", color(f"{speedup:.2f}x"), key_width=kw)


# ---------------------------------------------------------------------------
# Parameter report
# ---------------------------------------------------------------------------


def _onnx_size(path):
    """Total size of ONNX file + optional external data sidecar, in bytes."""
    from pathlib import Path

    p = Path(path)
    if not p.exists():
        return 0
    total = p.stat().st_size
    sidecar = p.with_suffix(p.suffix + ".data")
    if sidecar.exists():
        total += sidecar.stat().st_size
    return total


def _fmt_size(nbytes):
    """Format bytes as human-readable MB or GB."""
    if nbytes >= 1024 * 1024 * 1024:
        return f"{nbytes / (1024 ** 3):.2f} GB"
    return f"{nbytes / (1024 ** 2):.1f} MB"


def log_model_sizes(out_dir):
    """Log ONNX model sizes for all subnets and variants."""
    from pathlib import Path

    log.info(k("─" * 60))
    log.info(k("Model sizes"))
    log.info(k("─" * 60))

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
            sz = _onnx_size(p)
            totals[v] += sz
            if sz > 0:
                counts[v] += 1
                parts.append(f"{v.upper()}={num(_fmt_size(sz).rjust(sw))}")
            else:
                parts.append(f"{v.upper()}={warn(na_pad)}")
        log_kv_row(log, "SIZE", subnet, "  ".join(parts))

    # Total row
    n_subnets = len(subnets)
    parts = []
    for v in variants:
        sz = totals[v]
        if counts[v] == n_subnets:
            parts.append(f"{v.upper()}={num(_fmt_size(sz).rjust(sw))}")
        elif counts[v] > 0:
            parts.append(f"{v.upper()}={warn(_fmt_size(sz).rjust(sw))} ({counts[v]}/{n_subnets})")
        else:
            parts.append(f"{v.upper()}={warn(na_pad)}")
    log_kv_row(log, "SIZE", "TOTAL", "  ".join(parts))

    # Compression ratio vs fp32 — only when all subnets exist
    if totals["fp32"] > 0 and counts["fp32"] == n_subnets:
        for v in ["int8", "int4"]:
            if counts[v] == n_subnets:
                ratio = totals[v] / totals["fp32"]
                color = ok if ratio < 0.8 else warn
                log_kv_row(log, "SIZE", f"{v.upper()} / FP32", color(f"{ratio:.1%}"))
            elif counts[v] > 0:
                log_kv_row(log, "SIZE", f"{v.upper()} / FP32",
                           warn(f"incomplete ({counts[v]}/{n_subnets} subnets)"))


def write_param_report(model, out_dir):
    report_path = out_dir / "parakeet_tdt_params_report.txt"
    lines = []
    lines.append("=" * 80)
    lines.append("Parameter Report: parakeet-tdt-0.6b-v3")
    lines.append("=" * 80)

    total = 0
    for section_name, module in [
        ("preprocessor", model.preprocessor),
        ("encoder", model.encoder),
        ("decoder", model.decoder),
        ("joint", model.joint),
    ]:
        section_params = sum(p.numel() for p in module.parameters())
        total += section_params
        lines.append(f"\n{'─' * 60}")
        lines.append(
            f"  {section_name}: {section_params:,} params ({section_params * 4 / 1e6:.1f} MB fp32)"
        )
        lines.append(f"{'─' * 60}")

        for name, param in sorted(module.named_parameters()):
            lines.append(
                f"    {name:<60s}  {str(list(param.shape)):<20s}  "
                f"numel={param.numel():>10,}  dtype={param.dtype}"
            )

    lines.append(f"\n{'=' * 80}")
    lines.append(f"  TOTAL: {total:,} params ({total * 4 / 1e6:.1f} MB fp32)")
    lines.append(f"{'=' * 80}")

    report_path.write_text("\n".join(lines) + "\n")
    log.info("Parameter report: %s", path_style(report_path))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def parse_args():
    p = argparse.ArgumentParser(description="Parakeet-TDT-0.6b-v3 ONNX export")
    p.add_argument(
        "-o",
        "--output-dir",
        default="outputs/parakeet-tdt-0.6b-v3",
        help="Output directory for ONNX files",
    )
    p.add_argument(
        "-a", "--verify-audio", default="data/", help="Audio file or directory for verification"
    )
    p.add_argument(
        "-s", "--skip-export", action="store_true", help="Skip export, verify existing files"
    )
    p.add_argument("--device", default="cpu")
    p.add_argument(
        "--int4", action="store_true", help="Enable INT4 quantization (experimental)"
    )
    p.add_argument(
        "--max-duration",
        type=float,
        default=30.0,
        help="Max audio duration in seconds for verification",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()

    from pathlib import Path

    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    enc_fp32 = out_dir / "encoder_fp32.onnx"
    dec_fp32 = out_dir / "decoder_fp32.onnx"
    joint_fp32 = out_dir / "joint_fp32.onnx"

    enc_int8 = out_dir / "encoder_int8.onnx"
    dec_int8 = out_dir / "decoder_int8.onnx"
    joint_int8 = out_dir / "joint_int8.onnx"

    enc_int4 = (out_dir / "encoder_int4.onnx") if args.int4 else None
    dec_int4 = (out_dir / "decoder_int4.onnx") if args.int4 else None
    joint_int4 = (out_dir / "joint_int4.onnx") if args.int4 else None

    device = args.device
    model = load_nemo_model(device)

    if not args.skip_export:
        enc_wrapper = EncoderWrapper(model.preprocessor, model.encoder).to(device).eval()
        dec_wrapper = DecoderWrapper(model.decoder).to(device).eval()
        joint_wrapper = JointWrapper(model.joint).to(device).eval()

        with torch.no_grad():
            export_encoder(enc_wrapper, enc_fp32, device)
            export_decoder(dec_wrapper, dec_fp32, device)
            export_joint(joint_wrapper, joint_fp32, device)

        log.info("%s all fp32 ONNX exported", ok("DONE"))

        # Build calibration data from real audio
        from pathlib import Path

        calib_audio = collect_audio_files(Path(args.verify_audio), limit=10)
        log.info("Building calibration data from %s audio files", num(len(calib_audio)))

        enc_calib = build_encoder_calibration(calib_audio, SAMPLE_RATE, args.max_duration)

        # Encoder: static QDQ, but only quantize Conv.
        # Conformer attention/LN path is highly input-sensitive; quantizing MatMul
        # causes blank-dominant collapse in greedy decode on real audio.
        quantize_static_qdq(
            enc_fp32,
            enc_int8,
            enc_int4,
            enc_calib,
            op_types_to_quantize=["Conv"],
            use_preprocess=False,
        )
        # Decoder & Joint: dynamic quantization
        # - Decoder: LSTM, no Conv ops
        # - Joint: linear projections; static QDQ produces unusable quality (diff~4000+)
        quantize_dynamic_safe(dec_fp32, dec_int8, dec_int4)
        quantize_dynamic_safe(joint_fp32, joint_int8, joint_int4)

        log.info("%s all quantized variants generated", ok("DONE"))
    else:
        log.info("Skipping export, using existing ONNX files in %s", path_style(out_dir))

    log_model_sizes(out_dir)

    log.info(k("─" * 60))
    log.info(k("Verification with real audio"))
    log.info(k("─" * 60))

    audio_files = collect_audio_files(Path(args.verify_audio), limit=3)
    audio, audio_lengths, src = build_audio_batch(
        audio_files,
        sample_rate=SAMPLE_RATE,
        device=torch.device(device),
        max_duration_sec=args.max_duration,
    )
    log_kv_row(log, "INFO", "Verify source", src)
    log_kv_row(log, "INFO", "Audio shape", str(list(audio.shape)))

    # Per-subnet verification across all variants
    enc_variants = [("FP32", enc_fp32), ("INT8", enc_int8)]
    dec_variants = [("FP32", dec_fp32), ("INT8", dec_int8)]
    joint_variants = [("FP32", joint_fp32), ("INT8", joint_int8)]
    if args.int4:
        enc_variants.append(("INT4", enc_int4))
        dec_variants.append(("INT4", dec_int4))
        joint_variants.append(("INT4", joint_int4))

    verify_encoder(model, enc_variants, audio, audio_lengths, device)
    verify_decoder(model, dec_variants, device)
    verify_joint(model, joint_variants, device)

    # End-to-end greedy for each variant set
    # Keep joint FP32 for default INT8 paths: joint INT8 is too lossy for decode quality.
    e2e_sets = [
        ("FP32", enc_fp32, dec_fp32, joint_fp32),
        ("INT8-mixed", enc_int8, dec_fp32, joint_fp32),
        ("INT8", enc_int8, dec_int8, joint_fp32),
    ]
    for variant, ep, dp, jp in e2e_sets:
        if not (Path(ep).exists() and Path(dp).exists() and Path(jp).exists()):
            log.warning("%s", err(f"SKIP E2E[{variant}] — missing ONNX files"))
            continue
        log.info(k("─" * 60))
        log.info(k(f"End-to-end greedy decode: {variant}"))
        log.info(k("─" * 60))
        verify_e2e_greedy(
            model, ep, dp, jp,
            audio, audio_lengths, device,
            audio_files=audio_files,
            variant=variant,
        )

    # Parameter report
    write_param_report(model, out_dir)

    log.info("%s Export complete. Output: %s", ok("ALL DONE"), path_style(out_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
