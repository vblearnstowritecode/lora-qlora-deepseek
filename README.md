# Day 17: LoRA & QLoRA From Scratch on DeepSeek-V2-Lite (15.7B MoE + MLA)

Fine-tuning a **15.3-billion-parameter** DeepSeek model by training only **0.0233%** of its weights (`13.59 MB` adapter) on a single **NVIDIA A100-40GB** — lifting unseen **`ARC-Challenge`** science accuracy from **68.0% → 73.0%** in 4.3 minutes.

---

## 1. The Core Idea: Why LoRA Exists

Full Fine-Tuning a `15.3B` model requires **~16 bytes per trainable weight** (weight + gradient + Adam momentum `m` + Adam bounciness `v`) — roughly **251 GB of VRAM**, crashing any single GPU.

**LoRA (Low-Rank Adaptation)** fixes this by keeping the giant pretrained table `W` **100% frozen** (zero gradients, zero Adam states) and attaching two skinny trainable strips beside it:

```
                   ┌──────────────────────────────┐
       input x ───►│   Frozen Base Weights (W)    │───┐
          │        └──────────────────────────────┘   │
          │                                           ├──► (+) ──► output
          │        ┌────────────┐   ┌────────────┐    │
          └───────►│ Funnel (A) │──►│Expander (B)│────┘
                   │ (d_in → r) │   │ (r → d_out)│
                   └────────────┘   └────────────┘
                   (starts random)  (starts at 0)
```

- **Why `A = random`, `B = 0`?** At step 0, `A × B = 0`, so the model starts identical to the pretrained base. Setting both to `0` causes a gradient deadlock; starting `A` random gives `B` a non-zero signal on step 1.
- **Why `(x × A) × B` during training?** Multiplying `x` by `A` first shrinks the vector down to `r` numbers (e.g. `8,000` multiplies instead of `4,000,000` for `1,000 × 4 × 1,000` — **500× less work**).
- **Zero serving latency:** After training stops, you multiply `A × B` **once** and bake it into `W` (`W_new = W + A × B`), or hot-swap tiny `~14 MB` customer adapters per request on `vLLM`.

---

## 2. DeepSeek-V2-Lite Architecture (MLA + DeepSeekMoE)

We ran our experiment on **`deepseek-ai/DeepSeek-V2-Lite`** (`27` layers, `hidden_size = 2,048`, `16` heads), which pairs two major cost-saving breakthroughs:

1. **MLA (Multi-Head Latent Attention):** Standard attention saves `2×` the embedding size (`2,048` Key + `2,048` Value = **4,096 numbers** per token per layer) in the KV Cache. DeepSeek uses a LoRA-style funnel (`kv_lora_rank = 512`) to compress Key and Value into a single **512-number zip file** (**~7–8× smaller KV Cache**).
2. **DeepSeekMoE (`15.7B` total / `2.4B` active):** Each MoE layer holds **2 always-on Shared Experts** + **64 Routed Experts** (Top-6 active per token). At low batch (`batch = 1`), the GPU only pulls **4.8 GB** from HBM per token instead of **32 GB** (**~6.6× faster latency**).

![DeepSeek-V2 Architecture Evolution](images/deepseek_architecture_history.jpg)

![DeepSeek-V2 + QLoRA Cost & Memory Savings](images/deepseek_cost_savings_qlora.jpg)

---

## 3. Live NVIDIA A100-40GB Experiment (`ARC-Challenge`)

- **Benchmark:** [`allenai/ai2_arc`](https://huggingface.co/datasets/allenai/ai2_arc) (**`ARC-Challenge`**) — tough grade-school science multiple-choice questions that require reasoning, not keyword matching.
- **Strict Hold-Out:** Trained on **600** `train` questions (`1` epoch, `75` optimizer steps); evaluated **Before** and **After** on **100 strictly unseen `test` questions**.
- **LoRA Target Modules:** Attached rank `r = 8` adapters directly to DeepSeek's MLA layers (`q_proj`, `kv_a_proj_with_mqa`, `kv_b_proj`, `o_proj`).

### Results

| Metric | Before (Raw Base) | After (QLoRA `r=8`) | Takeaway |
| :--- | :---: | :---: | :--- |
| **Raw Gen Acc (100 unseen test Qs)** | `68.0%` (`68/100`) | **`73.0%`** (`73/100`) | **`+5.0%`** jump on unseen science Qs |
| **Choice Prob Acc (100 unseen test Qs)** | `70.0%` (`70/100`) | **`72.0%`** (`72/100`) | **`+2.0%`** probability lift |
| **Trainable Weights** | `0` | **`3,552,768` / `15.27B`** | **`0.0233%`** of the model |
| **Saved Adapter Size** | `31,400 MB` (full) | **`13.59 MB`** | **`2,310×` smaller** on disk |
| **VRAM (Load → Peak Train)** | `28.71 GB` | **`29.14 GB`** | Only **`+0.43 GB`** training overhead! |
| **Wall Time / Cost (A100-40GB)** | — | **`259.0s` (`4.3 min`)** | **`5.17 CU`** total |

### Sample Hold-Out Flip
> **Q:** *"An astronomer observes that a planet rotates faster after a meteorite impact. Which is the most likely effect of this increase in rotation?"* (Gold: **`C`** — planetary days become shorter)
> - **Before QLoRA:** `B` (wrong)
> - **After QLoRA:** **`C`** (correct!)

### Real-World Engineering Gotcha Caught Live
Why did 4-bit loading take **`28.71 GB`** instead of `~10 GB`? In modern `transformers`, `DeepSeek-V2-Lite`'s 64 MoE experts are stored as fused **3D parameter tensors** rather than standard `nn.Linear` layers, so `bitsandbytes` quantized Attention & Shared layers to 4-bit while keeping the 64 fused experts in `bfloat16`. Even so, freezing all base weights meant LoRA training added only **`+0.43 GB`** (`28.71 → 29.14 GB`) instead of `~220 GB` for Full Fine-Tuning!

---

## Try It

Run the pure-Python LoRA demo and unit tests locally (zero GPU needed):
```bash
python lora_from_scratch.py
python test_lora_from_scratch.py
```

Run the live GPU QLoRA experiment (requires NVIDIA GPU + `bitsandbytes`, `peft`, `transformers`, `datasets`):
```bash
python qlora_deepseek_arc.py
```
