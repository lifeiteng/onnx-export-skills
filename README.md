# audio-onnx-export skills

用于维护和复用 `audio-onnx-export` Claude Code skill，目标是统一音频模型 ONNX 导出规范，减少每个项目重复约定和口头传递成本。

## Plugin

本仓库已包含 Claude Code 插件元数据：

- `.claude-plugin/plugin.json`
- `.claude-plugin/marketplace.json`

插件名：`audio-onnx-export`  
Marketplace 名：`audio-onnx-skills`

## 安装方式

### 1. 本地仓库安装（推荐开发调试）

```bash
/plugin marketplace add <local-path-to-onnx-export-skills>
/plugin install audio-onnx-export@audio-onnx-skills
```

### 2. 远程仓库安装（发布后）

```bash
/plugin marketplace add <owner>/<repo>
/plugin install audio-onnx-export@audio-onnx-skills
```

### 3. Skills CLI 安装（可选）

```bash
npx skills add <repo-url-or-local-path>
```

## 基础代码 Format 流程

仓库已内置基础格式化配置：

- `pyproject.toml`（ruff lint + format 规则）
- `Makefile`（`format` / `format-check`）
- `scripts/format.sh`（一键格式化）

安装依赖：

```bash
pip install ruff
```

执行格式化：

```bash
make format
# 或
./scripts/format.sh
```

执行检查（不改文件）：

```bash
make format-check
```

## 当前技能

- `skills/audio-onnx-export/SKILL.md`

## 公共脚本（已抽象）

参考 `scripts/export/parakeet_onnx.py` 与 `scripts/export/sortformer_onnx.py` 的实现，已在 skill 内提供可复用脚本：

- `skills/audio-onnx-export/scripts/audio_onnx_common.py`
  - 导出环境默认值
  - NeMo 日志抑制
  - 音频收集、加载、重采样、`[B, T]` 批处理
  - 对齐/彩色日志输出
  - 计时与 RTF 计算
  - 单文件 ONNX 修正（去 `.onnx.data`）
- `skills/audio-onnx-export/scripts/audio_export_skeleton.py`
  - 模型导出脚手架
  - 保留通用 verify/log 逻辑
  - 模型相关逻辑通过 TODO 钩子实现

## 推荐环境基线（强烈建议）

- `torch>=2.9.1`
- `onnxruntime>=1.23.2`

在该基线下，音频模型将 FFT 与特征计算完整导出到 ONNX 图已经可行，应作为默认能力而不是例外路径。

在更早版本（特别是 `torch<2.9.1` 或 `onnxruntime<1.23.2`）中，FFT/STFT 相关导出长期存在兼容性和稳定性问题。相关历史 issue 可参考：

- `NVIDIA-NeMo`: [ONNX Export Fails for Streaming Sortformer Model #15077](https://github.com/NVIDIA-NeMo/NeMo/issues/15077)
- `PyTorch`: [Error using torch.onnx.dynamo_export - stft #109903](https://github.com/pytorch/pytorch/issues/109903)
- `PyTorch`: [[ONNX] stft export fails with dynamo_export #113067](https://github.com/pytorch/pytorch/issues/113067)
- `PyTorch`: [[ONNX] STFT ExportProgram error #113504](https://github.com/pytorch/pytorch/issues/113504)
- `PyTorch`: [[ONNX] Converting a model with STFT fails #106850](https://github.com/pytorch/pytorch/issues/106850)
- `torchaudio`: [Exporting the operator stft to ONNX opset version 9 is not supported #982](https://github.com/pytorch/audio/issues/982)

## 目录结构

```text
onnx-export-skills/
  README.md
  pyproject.toml
  Makefile
  scripts/
    format.sh
  .claude-plugin/
    plugin.json
    marketplace.json
  skills/
    audio-onnx-export/
      SKILL.md
      scripts/
        audio_onnx_common.py
        audio_export_skeleton.py
```

## 使用方式

1. 在 Claude Code/Codex 中让任务命中 `audio-onnx-export` skill。
2. 新模型导出优先复用 `skills/audio-onnx-export/scripts/` 内公共脚本。
3. 按 `SKILL.md` 的导出流程执行（导出、量化、验证、参数报告）。
4. 若项目有模型特定差异，在对应仓库脚本中实现，不在 skill 里写死项目私有细节。

## 维护约定

- 保持 skill 通用，不绑定单一项目名。
- 规则有变更时，优先更新 `skills/audio-onnx-export/SKILL.md`。
- 公共能力优先沉淀到 `skills/audio-onnx-export/scripts/`。
- 插件变更时同步更新 `.claude-plugin/plugin.json` 与版本号。
