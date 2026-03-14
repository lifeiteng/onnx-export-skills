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

### Conv weight-only INT8 via DequantizeLinear

`quantize_dynamic` with `op_types_to_quantize=["Conv"]` produces `ConvInteger` nodes that ORT CPU EP does not support. Instead, manually compress Conv weights to INT8 and insert `DequantizeLinear` before the original `Conv` node:

```python
def compress_conv_weights_int8(model: onnx.ModelProto) -> int:
    """Replace FP32 Conv weight initializers with INT8 + DequantizeLinear.
    Only pointwise Conv (kernel=1) and depthwise Conv are compressed.
    Feature extraction 3×3 Conv (pre_encode) stays FP32."""
    init_map = {init.name: init for init in model.graph.initializer}
    converted = 0
    for node in list(model.graph.node):
        if node.op_type != "Conv" or len(node.input) < 2:
            continue
        weight_name = node.input[1]
        init = init_map.get(weight_name)
        if init is None or init.data_type != onnx.TensorProto.FLOAT:
            continue
        dims = list(init.dims)
        # Skip large-kernel feature extraction Conv
        spatial_dims = dims[2:]
        is_large_kernel = spatial_dims and any(d > 1 for d in spatial_dims)
        is_pre_encode = "pre_encode" in weight_name
        if is_large_kernel and is_pre_encode:
            continue
        # Per-channel quantization along axis 0
        weight_fp32 = np.frombuffer(init.raw_data, dtype=np.float32).reshape(dims).copy()
        abs_max = np.abs(weight_fp32).reshape(dims[0], -1).max(axis=1).astype(np.float32)
        abs_max = np.where(abs_max == 0, 1.0, abs_max)
        scale = (abs_max / 127.0).astype(np.float32)
        weight_int8 = np.clip(
            np.round(weight_fp32 / scale.reshape(-1, *([1] * (len(dims) - 1)))),
            -128, 127
        ).astype(np.int8)
        # Create INT8 initializer, scale initializer, DequantizeLinear node
        # ... insert DQ node before Conv, update Conv weight input
        converted += 1
    return converted
```

Key insight: Conv1d with kernel=1 is effectively a linear projection — safe to quantize. Only skip large-kernel Conv in feature extraction (e.g. 3×3 subsampling in `pre_encode`).

### Relative positional encoding truncation

Conformer models with relative positional encoding store a large `pos_enc.pe` tensor (e.g. `[1, 9999, 512]` = ~19 MiB). For streaming/chunk-based inference, most positions are never accessed. Truncate symmetrically around center to save space:

```python
def truncate_pos_enc(onnx_path: Path, max_seq_len: int = 600) -> None:
    """Truncate pos_enc.pe symmetrically around center."""
    model = onnx.load(onnx_path.as_posix())
    for init in model.graph.initializer:
        if not init.name.endswith("pos_enc.pe"):
            continue
        dims = list(init.dims)
        new_pe_len = 2 * max_seq_len
        if len(dims) != 3 or dims[1] <= new_pe_len:
            break
        old_len = dims[1]
        old_center = old_len // 2
        arr = np.frombuffer(init.raw_data, dtype=np.float32).reshape(dims).copy()
        arr = arr[:, old_center - max_seq_len : old_center + max_seq_len, :]
        # Replace initializer with truncated version
        # IMPORTANT: Also find and update the center index constant
        # (scalar INT64 initializer with value old_center + 1 → max_seq_len)
        # Must handle both scalar dims=[] and dims=[1]
```

**Critical**: NeMo Conformer indexes `pos_enc.pe` from center (e.g. index 5000 for length 9999). Naive truncation from start breaks all attention — must truncate symmetrically and update the center constant. After truncation, clear stale `value_info` shape annotations.

### Three-step INT8 quantization for Conformer models

When targeting aggressive file size (e.g. Sortformer 473M FP32 → 120M INT8):

1. **Truncate pos_enc** — symmetric truncation saves ~17 MiB per pos_enc tensor
2. **Dynamic INT8 for MatMul/Gemm** — `quantize_dynamic(op_types_to_quantize=["MatMul", "Gemm"])` saves ~270 MiB
3. **Manual INT8 for Conv weights** — DequantizeLinear wrapper saves ~38 MiB from pointwise Conv1d

Results on Sortformer (4-speaker streaming diarization):

| Metric | FP32 | INT8 |
|--------|------|------|
| File size | 473M | 120M |
| xRT (speed factor) | 16.4x | 31x |
| E2E diarize output | identical | identical |
| Pred max abs diff | - | 0.04–0.07 |

### Practical notes

- Do NOT hardcode ONNX node names — they change between exports. Always discover dynamically via weight name prefix matching.
- `ConvInteger` is NOT supported by ORT CPU ExecutionProvider — do NOT pass `"Conv"` to `quantize_dynamic(op_types_to_quantize=...)`. Use manual DequantizeLinear wrapper instead (see above).
- QDQ static quantization adds Q/DQ nodes that can make the model file **larger** than FP32. This is expected — the runtime benefit comes from kernel fusion, not file size reduction.
- Always validate with E2E greedy/beam decode, not just per-layer numerical diff. A layer diff of 0.15 can mean 110% relative error if the signal magnitude is ~0.013.
- INT4 quantization is experimental and often fails for audio encoders. Keep it behind an opt-in flag (`--int4`).
- When verifying streaming/diarization models with random state (spkcache, fifo), prediction diff can fluctuate 0.04–0.07 across runs. Use tolerant thresholds (pred_tol=0.08, emb_tol=4.0).
- ONNX scalar initializers can have `dims=[]` (empty) or `dims=[1]` — always handle both when searching for constants to update.

## Common Export Issues

1. **`torch._dynamo.exc.Unsupported`** — An op is not traceable by dynamo. Check if the op has a decomposition registered; if not, wrap it with `torch.compiler.allow_in_graph` or file an upstream issue. Do not silently fall back to `dynamo=False`.
2. **STFT / FFT export fails** — Likely running on opset < 17 or torch < 2.9.1. Verify environment baseline first.
3. **Shape mismatch in verification** — Usually caused by dynamic axes not declared during export. Ensure all variable-length dims (batch, time) are listed in `dynamic_axes`.
4. **`ConvInteger(10) NOT_IMPLEMENTED`** — Caused by passing `"Conv"` to `quantize_dynamic`. ORT CPU EP does not implement `ConvInteger`. Use manual weight-only INT8 with DequantizeLinear wrapper instead.
5. **Attention output garbage after pos_enc truncation** — NeMo Conformer relative positional encoding is indexed from center (e.g. index 5000 for pe length 9999). Truncating from start makes all indices out of bounds. Must truncate symmetrically around center and update the center index constant.
