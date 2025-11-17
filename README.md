# 文心晓光 — 心理咨询师模拟 (Gemini 集成版本)

本仓库为参赛技术方案的代码骨架，已集成 **Gemini (google-generativeai)** API 支持，基于 **大语言模型 + 语义行为树** 实现心理咨询师模拟系统。

目录结构（概要）
- README.md
- LICENSE
- requirements.txt
- config.yaml
- src/
  - llm_interface.py
  - behavior_tree.py
  - dataset.py
  - train.py
  - serve.py
  - safety.py
  - utils.py
- prompts/
- data/
- experiments/
- docker/
- scripts/
- docs/

快速开始：
1. 创建虚拟环境并安装依赖：
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. 配置 Gemini API Key（建议使用环境变量）：
   ```bash
   export GEMINI_API_KEY="YOUR_KEY_HERE"
   ```
3. 启动服务：
   ```bash
   uvicorn src.serve:app --reload --host 0.0.0.0 --port 8000
   ```
4. 测试 Gemini 连接：
   ```bash
   python scripts/test_gemini.py
   ```

注意：fastdeploy/paddlespeech 等库在不同平台安装可能需要额外系统依赖。
\n\n## 新增功能（2025-10-24）\n- 增加真实可运行的 LoRA/PEFT 微调训练脚本 `src/train.py`，适用于本地可微调的 HuggingFace 模型。\n- 增加行为树自动化流水线 `src/bt_pipeline.py`，支持 JSON 行为树 -> LLM 生成 -> 执行历史记录。\n- 增加 BehaviorTree.CPP 集成占位适配 `src/bt_cpp_wrapper.py`（subprocess / http 模式）。\n- 已将你上传的 proposal PDF 拷贝至 `docs/original_submitted_proposal.pdf`，并生成了 `docs/proposal_excerpt.md`。\n

## Demo and BT conversion

- `scripts/run_demo.py`: runs a short two-turn demo through the full pipeline. Uses GEMINI_API_KEY if set, otherwise runs with mocked LLM outputs.
- `src/bt_converter.py`: converts JSON behavior tree (`examples_behavior_tree.json`) to a simple BehaviorTree.CPP XML file.
- `src/bt_cpp_wrapper.py`: placeholder to call compiled BT.CPP binary or HTTP endpoint.


## Accelerate Training Guide

This repository includes an example `accelerate_config.yaml` for launching distributed/multi-GPU training using HuggingFace Accelerate.

### Quick steps

1. Install dependencies and accelerate CLI:

```bash
pip install -r requirements.txt
pip install accelerate
accelerate config  # optional interactive config
```

2. Edit `accelerate_config.yaml` to match your environment (num_processes = number of GPUs).

3. Launch training using the included script:

```bash
bash scripts/launch_accelerate.sh accelerate_config.yaml
```

This will internally run `accelerate launch` which wraps the `src/train.py` script. The output LoRA model will be saved to `artifacts/lora_model` by default.
