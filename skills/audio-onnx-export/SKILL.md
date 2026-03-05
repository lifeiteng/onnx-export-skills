---
name: audio-onnx-export
description: Use when exporting audio/speech models to ONNX, converting PyTorch audio models for production inference, validating ONNX exports against PyTorch baselines, or quantizing audio models to int8/int4. Trigger this for any task involving Whisper, NeMo, speaker diarization, ASR, TTS, or audio embedding model export. Enforces raw-audio input graph, in-graph FFT/feature extraction, fp32+int8+int4 artifacts, real-audio verification, aligned runtime/xRT logs, and quantized parameter reporting.
---

# Audio ONNX Export

Use this skill for any audio-model ONNX export or validation task.

## Environment

- `torch>=2.9.1` (nightly or source build; stable 2.7.x lacks full STFT dynamo export support)
- `onnxruntime>=1.23.2` (nightly or source build; stable 1.21.x may work but is not validated)
- Target ONNX opset >= 17 (required for native STFT op)

On this baseline, audio models can export FFT + feature extraction fully inside the ONNX graph. Treat this as a required capability, not an optional path.

## Bundled Scripts

Reusable utilities extracted from production exporter patterns.

- `scripts/audio_onnx_common.py`
  - env defaults (`OMP`, `ORT_LOG_SEVERITY_LEVEL`, etc.)
  - audio file collection (BFS, multi-format) and mono/resample load
  - padded audio batch builder with automatic fallback to synthetic input
  - aligned/colorized logging helpers (`log_diff`, `log_runtime`, `log_kv_row`)
  - timing + xRT (speed factor) helpers
  - single-file ONNX rewrite helper (removes `.onnx.data` sidecar)
  - `max_abs_diff` for numerical verification
- `scripts/audio_export_skeleton.py`
  - minimal scaffold for model-specific exporter scripts
  - keeps common verify/log pipeline; model logic goes in TODO hooks
  - `run_pytorch` / `run_onnx_fp32` must each return `(primary_output, aux_output)` as numpy arrays

When implementing a new model exporter, reuse these scripts first and only keep model-specific export/forward logic in the project script.

## Non-Negotiable Rules

1. Model input must be raw audio waveform (typically `[B, T]`, but `[B, C, T]` or `[T]` are acceptable; numpy/float32 for runtime validation).
2. Feature extraction (including FFT pipeline) must stay inside ONNX graph.
3. Use `torch.onnx.export(dynamo=True)` (dynamo-based export); do not switch to legacy fallback (`dynamo=False` or TorchScript) unless explicitly requested.
4. Export `fp32` by default. Quantized variants are opt-in: `--int8` for INT8, `--int4` for INT4 (experimental).
5. Prefer single-file ONNX artifact; avoid `.onnx.data` sidecar unless explicitly requested.
6. Keep a `--skip-export` mode for verify-only flow using existing artifacts.
7. Verification must use real audio, not only synthetic tensors.
8. Print aligned log rows for numerical diff, runtime, and xRT (speed factor).
9. Do not use blanket `try/except` that hides export/verification failures.
10. Parameter details must go to a report file, not dumped to terminal.

## Logging Contract

For each variant (`PyTorch`, `ONNX-FP32`, `ONNX-INT8`, `ONNX-INT4`), report:

- max abs diff for key outputs (prediction/embedding/length as applicable)
- runtime in seconds
- xRT (speed factor: `audio_duration / elapsed`; >1 means faster than real-time)

All metric lines must be column-aligned for fast visual scan.

## Parameter Report Contract

Always emit a report file like `<model_stem>_params_report.txt`.

Required content:

1. Hierarchical module tree, sorted by module/parameter name.
2. Per-module summary: param count, numel, size.
3. Per-parameter rows under leaf modules.
4. Explicit layer breakdown (keep `layers.0`, `layers.1`, ... visible).
5. Anonymous/unnamed tensors (common in dynamo-traced graphs, e.g. `val_*`) grouped with:
   - dtype distribution
   - sample tensor names
   - estimated effective storage for quantized packing (`Q8`, `Q4`, etc.)

For quantized exports, report both:

- graph-visible dtype
- effective quantized storage estimate

## Runtime Wrapper Guidance

When replacing framework runtime with ONNX runtime wrapper:

1. Keep external API compatibility (`from_pretrained(...).eval().diarize(...)` style, where applicable).
2. Prefer ORT native tensor path (`OrtValue`) to reduce avoidable copies.
3. Avoid introducing framework dependency (`torch`) in ONNX-only wrapper layer.
4. Assume audio input is already normalized runtime tensor/array (typically `[B, T]`).

## Standard Flow

1. Load source model with fixed eval config.
2. Build export wrapper with raw-audio input and in-graph preprocessor.
3. Export fp32 ONNX.
4. Generate int8 and int4 ONNX (quantization method — e.g. `onnxruntime.quantization`, `optimum`, or custom — is determined by the project export script).
5. Verify with real audio.
6. Print aligned diff/runtime/xRT logs.
7. Write parameter report file and print report path.

## Minimal Command Pattern

```bash
python scripts/export/<model>_onnx.py --verify --save-config -a <real_audio>
```

Verify-only path:

```bash
python scripts/export/<model>_onnx.py --skip-export --verify -a <real_audio>
```

## Quantization Strategy for Audio Models

Audio models have **input-sensitive** and **output-sensitive** layers that must NOT be quantized. Quantizing these layers destroys signal fidelity and makes the model unusable even if per-layer numerical diff appears small.

### Layers to EXCLUDE from quantization

1. **Feature extraction and connected layers** (input boundary)
   - FFT / STFT
   - Mel filterbank projection (Conv or MatMul)
   - CMVN (cepstral mean-variance normalization)
   - First layers directly consuming feature output (e.g. subsampling Conv, input projection MatMul) — these are quantization-sensitive because their input distribution inherits the narrow range from feature extraction
   - Reason: mel spectrogram values have narrow dynamic range. Layers connected to these features carry the same sensitivity. INT8 quantization step size is too coarse — relative error can exceed 100%.

2. **Output-sensitive layers** (output boundary)
   - Last encoder layer (directly feeds into decoder/joint — quantization error amplified downstream)
   - MatMul in joint/output network
   - LogSoftmax / Softmax
   - Reason: logit differences of ~0.01 determine token selection in greedy/beam decoding. Quantization noise of ~100+ in logit space makes decoding output garbage (empty or random tokens).

### Recommended quantization approach

| Layer group | Method | Rationale |
|-------------|--------|-----------|
| Feature extraction (FFT, mel, CMVN) + connected layers | Keep FP32 via `nodes_to_exclude` | Input-sensitive, narrow value range propagates |
| Encoder / model body (attention, Conv, FFN) | Static QDQ INT8 with real-audio calibration | Bulk of parameters, tolerant of quantization |
| Decoder body | Dynamic INT8 or FP32 | Architecture-dependent; test both |
| Output projection (logits MatMul, LogSoftmax) | Keep FP32 via `nodes_to_exclude` | Output-sensitive, decoding depends on precise logit ranking |

### How to exclude layers from quantization

`onnxruntime.quantization.quantize_static` accepts `nodes_to_exclude` (list of ONNX node names). Since node names can change between exports, **discover them dynamically** by matching weight name prefixes in the ONNX graph:

```python
import onnx

def find_nodes_by_weight_prefix(onnx_path, prefix):
    """Find ONNX node names whose weight inputs start with *prefix*."""
    model = onnx.load(str(onnx_path), load_external_data=False)
    matched = []
    for node in model.graph.node:
        for inp in node.input:
            if inp.startswith(prefix):
                matched.append(node.name)
                break
    return matched

# Example: exclude pre_encode (ConvSubsampling connected to mel features)
exclude = find_nodes_by_weight_prefix("encoder_fp32.onnx", "encoder.pre_encode.")

quantize_static(
    ...,
    nodes_to_exclude=exclude,
)
```

Common weight prefixes to exclude (model-dependent):
- `encoder.pre_encode.` / `encoder.embed.` / `encoder.conv_subsample.` — feature-connected layers
- `encoder.layers.<last>.` — last encoder layer (output boundary)
- `prediction.embed.` / `decoder.embed.` — decoder input embedding
- `decoder.output_proj.` / `joint.` / `lm_head.` — output projection layers

### Practical notes

- Do NOT hardcode ONNX node names — they change between exports. Always discover dynamically via weight name prefix matching.
- `ConvInteger` is NOT supported by ORT CPU ExecutionProvider — use QDQ format (QuantizeLinear/DequantizeLinear wrapping) instead of operator-fused quantization for Conv ops.
- QDQ static quantization adds Q/DQ nodes that can make the model file **larger** than FP32. This is expected — the runtime benefit comes from kernel fusion, not file size reduction.
- Always validate with E2E greedy/beam decode, not just per-layer numerical diff. A layer diff of 0.15 can mean 110% relative error if the signal magnitude is ~0.013.
- INT4 quantization is experimental and often fails for audio encoders. Keep it behind an opt-in flag (`--int4`).

## Common Export Issues

1. **`torch._dynamo.exc.Unsupported`** — An op is not traceable by dynamo. Check if the op has a decomposition registered; if not, wrap it with `torch.compiler.allow_in_graph` or file an upstream issue. Do not silently fall back to `dynamo=False`.
2. **STFT / FFT export fails** — Likely running on opset < 17 or torch < 2.9.1. Verify environment baseline first.
3. **Shape mismatch in verification** — Usually caused by dynamic axes not declared during export. Ensure all variable-length dims (batch, time) are listed in `dynamic_axes`.
