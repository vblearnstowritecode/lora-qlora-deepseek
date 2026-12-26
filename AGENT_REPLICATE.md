# Agent Replication Guide: `lora-qlora-deepseek`

Exact instructions to verify LoRA math locally in pure Python and reproduce the QLoRA fine-tuning run on `deepseek-ai/DeepSeek-V2-Lite` using `ARC-Challenge`.

## Prerequisites & Hardware
- **Local unit tests:** Python 3.10+, zero external libraries, zero GPU.
- **GPU experiment:** NVIDIA GPU with ≥40 GB VRAM (originally verified on **NVIDIA A100-40GB**, `29.14 GB` peak VRAM, `259.0s` / `4.3 min` wall time, `5.17 CU` on Colab).

## Environment Setup
```bash
pip install torch transformers datasets peft bitsandbytes accelerate
```

## 1. Local Verification (CPU, Pure Python)
```bash
python lora_from_scratch.py
python test_lora_from_scratch.py
```
Verifies `LoRALayer` zero-init (`A` random, `B = 0`), `(x @ A) @ B` forward equivalence, weight merging (`W + A @ B`), and parameter count savings.

## 2. Live GPU QLoRA Experiment (CUDA)
```bash
python qlora_deepseek_arc.py
```
Loads `deepseek-ai/DeepSeek-V2-Lite` with `BitsAndBytesConfig` (4-bit), attaches rank `r=8` LoRA adapters to MLA layers (`q_proj`, `kv_a_proj_with_mqa`, `kv_b_proj`, `o_proj`), trains for `1` epoch (`75` steps) on `600` `allenai/ai2_arc` (`ARC-Challenge`) train questions, and evaluates before/after on `100` strictly unseen test questions.

## Key File Map
- `lora_from_scratch.py` — Pure-Python `LoRALayer` implementation and parameter counter.
- `test_lora_from_scratch.py` — Local unit tests for LoRA initialization, forward pass, and merging.
- `qlora_deepseek_arc.py` — Full GPU QLoRA training and hold-out evaluation script on `DeepSeek-V2-Lite`.
- `images/deepseek_architecture_history.jpg` & `images/deepseek_cost_savings_qlora.jpg` — Architecture and cost-savings diagrams.
