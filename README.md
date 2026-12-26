# Day 17: LoRA & QLoRA From Scratch on DeepSeek-V2-Lite (15.7B)

## For Humans

From-scratch **LoRA** plus a live **NVIDIA A100-40GB** QLoRA run on `DeepSeek-V2-Lite` (`15.3B` MoE + MLA)—training just **`0.0233%`** of weights (`13.59 MB` adapter) to lift unseen `ARC-Challenge` accuracy from **`68.0% → 73.0%`** in `4.3` minutes.

### Core Intuition
- **Why LoRA works:** Full fine-tuning a `15.3B` model needs `~251 GB` VRAM (weights + gradients + Adam states). LoRA freezes `W` completely and trains two tiny adapters `A` (random) and `B` (`0`), starting identical to the base model and adding zero serving latency after merging (`W + A × B`).
- **Why DeepSeek-V2 is cheap to serve:** **MLA** compresses Key+Value from `4,096` to `512` numbers (`~7–8×` smaller KV cache), and **DeepSeekMoE** activates only `2.4B` of `15.7B` weights per token.

![DeepSeek-V2 Architecture Evolution](images/deepseek_architecture_history.jpg)

![DeepSeek-V2 + QLoRA Cost & Memory Savings](images/deepseek_cost_savings_qlora.jpg)

### Headline A100-40GB Results (`ARC-Challenge`, 100 Unseen Test Qs)

| Metric | Before (Raw Base) | After (QLoRA `r=8`) | Takeaway |
| :--- | :---: | :---: | :--- |
| **Unseen Gen Acc (100 Qs)** | `68.0%` (`68/100`) | **`73.0%`** (`73/100`) | **`+5.0%`** jump in `4.3 min` (`5.17 CU`) |
| **Choice Prob Acc (100 Qs)** | `70.0%` (`70/100`) | **`72.0%`** (`72/100`) | **`+2.0%`** probability lift |
| **Trainable Weights** | `0` | **`3.55M / 15.27B`** | **`0.0233%`** of model |
| **Saved Adapter Size** | `31,400 MB` (full) | **`13.59 MB`** | **`2,310×` smaller** on disk |
| **VRAM (Load → Peak Train)** | `28.71 GB` | **`29.14 GB`** | Only **`+0.43 GB`** training overhead |

- *Live gotcha:* Fused 3D MoE expert tensors stayed in `bfloat16` (`28.71 GB` base load), yet freezing them kept total training overhead to `+0.43 GB`.

---

## For Agents

👉 Read **[AGENT_REPLICATE.md](./AGENT_REPLICATE.md)** for exact hardware prerequisites, install commands, local tests, GPU scripts, and file layout.
