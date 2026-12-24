"""
Day 17: QLoRA Fine-Tuning of DeepSeek-V2-Lite (15.7B MoE + MLA) on ARC-Challenge.

What this script proves on a single 40 GB NVIDIA A100:
1. Full Fine-Tuning of DeepSeek-V2-Lite (15.7B) would need ~251 GB VRAM (impossible).
2. 4-bit QLoRA compresses the frozen base to ~10 GB and trains <0.2% LoRA weights (A & B).
3. We measure Before vs. After accuracy on 100 strictly UNSEEN ARC-Challenge test questions.
"""

import os
import time
import json
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model

MODEL_ID = "deepseek-ai/DeepSeek-V2-Lite"
EVAL_SAMPLES = 100
TRAIN_SAMPLES = 600
LORA_RANK = 8
LORA_ALPHA = 16
LR = 2e-4
GRAD_ACCUM = 8
EPOCHS = 1
SEED = 42

torch.manual_seed(SEED)


def format_prompt(example):
    """Turn an ARC-Challenge row into a clean multiple-choice prompt."""
    q = example["question"].strip()
    labels = example["choices"]["label"]
    texts = example["choices"]["text"]
    # Normalize numeric labels (1,2,3,4) to (A,B,C,D) so grading is uniform
    map_num = {"1": "A", "2": "B", "3": "C", "4": "D", "5": "E"}
    norm_labels = [map_num.get(l, l) for l in labels]
    answer_key = map_num.get(example["answerKey"], example["answerKey"])

    lines = [f"Question: {q}"]
    for lbl, txt in zip(norm_labels, texts):
        lines.append(f"{lbl}) {txt.strip()}")
    lines.append("Answer:")
    prompt = "\n".join(lines)
    return prompt, norm_labels, answer_key


@torch.no_grad()
def evaluate_arc(model, tokenizer, dataset, max_samples=100):
    """Evaluate exact choice accuracy on unseen ARC-Challenge test questions."""
    model.eval()
    correct_prob = 0
    correct_gen = 0
    total = 0
    samples_log = []

    for i in range(min(max_samples, len(dataset))):
        ex = dataset[i]
        prompt, choices, gold = format_prompt(ex)
        if gold not in choices:
            continue

        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        out = model(**inputs, use_cache=False)
        next_logits = out.logits[0, -1, :]

        # Score each valid choice letter (" A", " B", " C", " D")
        best_choice = None
        best_score = -1e9
        for ch in choices:
            tok_ids = tokenizer.encode(" " + ch, add_special_tokens=False)
            score = next_logits[tok_ids[-1]].item()
            if score > best_score:
                best_score = score
                best_choice = ch

        # Also check greedy top-1 token decoded
        top_tok = tokenizer.decode([next_logits.argmax().item()]).strip()
        gen_letter = top_tok[0].upper() if top_tok else ""

        is_prob_ok = (best_choice == gold)
        is_gen_ok = (gen_letter == gold)
        correct_prob += int(is_prob_ok)
        correct_gen += int(is_gen_ok)
        total += 1

        if len(samples_log) < 5:
            samples_log.append({
                "q": ex["question"][:90],
                "gold": gold,
                "pred_choice": best_choice,
                "pred_raw": top_tok,
            })

    return {
        "total": total,
        "choice_acc": 100.0 * correct_prob / max(total, 1),
        "raw_gen_acc": 100.0 * correct_gen / max(total, 1),
        "correct_prob": correct_prob,
        "correct_gen": correct_gen,
        "samples": samples_log,
    }


def dir_size_mb(path):
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            total += os.path.getsize(os.path.join(root, f))
    return total / (1024 * 1024)


def main():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    torch.cuda.reset_peak_memory_stats()

    print("\n[1/5] Loading ARC-Challenge dataset (strict train / test hold-out)...")
    ds = load_dataset("allenai/ai2_arc", "ARC-Challenge")
    train_ds = ds["train"].shuffle(seed=SEED).select(range(min(TRAIN_SAMPLES, len(ds["train"]))))
    test_ds = ds["test"].select(range(min(EVAL_SAMPLES, len(ds["test"]))))
    print(f"Train questions: {len(train_ds)} | Hold-out Test questions: {len(test_ds)}")

    print(f"\n[2/5] Loading {MODEL_ID} in 4-bit NF4 (QLoRA base)...")
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto",
        dtype=torch.bfloat16,
    )
    load_vram = torch.cuda.max_memory_allocated() / (1024 ** 3)
    print(f"Loaded in {time.time() - t0:.1f}s | VRAM after 4-bit load: {load_vram:.2f} GB")

    print("\n[3/5] Evaluating BEFORE QLoRA (raw Base model on 100 unseen test questions)...")
    t_eval0 = time.time()
    before = evaluate_arc(model, tokenizer, test_ds, EVAL_SAMPLES)
    print(f"BEFORE Choice Acc : {before['choice_acc']:.1f}% ({before['correct_prob']}/{before['total']})")
    print(f"BEFORE Raw Gen Acc: {before['raw_gen_acc']:.1f}% ({before['correct_gen']}/{before['total']}) in {time.time() - t_eval0:.1f}s")

    print("\n[4/5] Attaching LoRA adapters (A & B, rank=8) to MLA Attention layers...")
    # Freeze all base weights in bfloat16 (avoids casting fused 3D MoE experts to fp32)
    for param in model.parameters():
        param.requires_grad = False
    # Find actual MLA linear projection names in DeepSeek-V2-Lite
    all_linear_names = set()
    for name, mod in model.named_modules():
        if hasattr(mod, "in_features") and hasattr(mod, "out_features"):
            all_linear_names.add(name.split(".")[-1])
    preferred = ["q_proj", "kv_a_proj_with_mqa", "kv_b_proj", "o_proj"]
    targets = [m for m in preferred if m in all_linear_names]
    if not targets:
        targets = [m for m in ["q_proj", "k_proj", "v_proj", "o_proj"] if m in all_linear_names]
    print(f"Target MLA modules: {targets}")

    lora_cfg = LoraConfig(
        r=LORA_RANK,
        lora_alpha=LORA_ALPHA,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=targets,
    )
    model = get_peft_model(model, lora_cfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Trainable LoRA params: {trainable:,} / {total_params:,} ({100.0 * trainable / total_params:.4f}%)")

    # Clean, beginner-readable training loop: mask prompt tokens, train ONLY on the answer letter
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=LR,
        weight_decay=0.01,
    )
    model.train()
    torch.cuda.reset_peak_memory_stats()
    t_train0 = time.time()
    running_loss = 0.0
    steps = 0
    optimizer.zero_grad()

    for epoch in range(EPOCHS):
        for idx, ex in enumerate(train_ds):
            prompt, choices, gold = format_prompt(ex)
            if gold not in choices:
                continue

            prompt_ids = tokenizer.encode(prompt, add_special_tokens=True)
            answer_ids = tokenizer.encode(" " + gold, add_special_tokens=False)
            input_ids = torch.tensor([prompt_ids + answer_ids], device=model.device)
            labels = torch.tensor([[-100] * len(prompt_ids) + answer_ids], device=model.device)

            out = model(input_ids=input_ids, labels=labels, use_cache=False)
            loss = out.loss / GRAD_ACCUM
            loss.backward()
            running_loss += out.loss.item()

            if (idx + 1) % GRAD_ACCUM == 0 or (idx + 1) == len(train_ds):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()
                steps += 1
                if steps % 15 == 0 or (idx + 1) == len(train_ds):
                    avg_l = running_loss / (idx + 1)
                    print(f"  Step {steps:3d} ({idx+1}/{len(train_ds)} Qs) | avg_loss={avg_l:.4f} | elapsed={time.time()-t_train0:.1f}s")

    train_secs = time.time() - t_train0
    peak_train_vram = torch.cuda.max_memory_allocated() / (1024 ** 3)

    save_dir = "deepseek_v2_lite_arc_lora"
    model.save_pretrained(save_dir)
    adapter_mb = dir_size_mb(save_dir)
    print(f"Training done in {train_secs:.1f}s | Peak Train VRAM: {peak_train_vram:.2f} GB | Adapter size: {adapter_mb:.2f} MB")

    print("\n[5/5] Evaluating AFTER QLoRA (same 100 unseen test questions)...")
    after = evaluate_arc(model, tokenizer, test_ds, EVAL_SAMPLES)
    print(f"AFTER  Choice Acc : {after['choice_acc']:.1f}% ({after['correct_prob']}/{after['total']})")
    print(f"AFTER  Raw Gen Acc: {after['raw_gen_acc']:.1f}% ({after['correct_gen']}/{after['total']})")

    summary = {
        "model": MODEL_ID,
        "gpu": torch.cuda.get_device_name(0),
        "load_vram_gb": round(load_vram, 2),
        "peak_train_vram_gb": round(peak_train_vram, 2),
        "trainable_params": trainable,
        "adapter_size_mb": round(adapter_mb, 2),
        "train_seconds": round(train_secs, 1),
        "train_samples": len(train_ds),
        "eval_samples": before["total"],
        "before_choice_acc": round(before["choice_acc"], 1),
        "after_choice_acc": round(after["choice_acc"], 1),
        "before_raw_gen_acc": round(before["raw_gen_acc"], 1),
        "after_raw_gen_acc": round(after["raw_gen_acc"], 1),
        "before_samples": before["samples"],
        "after_samples": after["samples"],
    }
    print("\n=== FINAL JSON SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
