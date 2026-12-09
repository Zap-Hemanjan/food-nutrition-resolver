"""LoRA fine-tune a small open chat model to decompose dishes into ingredients + grams.

Self-contained (no imports from nutrition_resolver) so it runs unchanged on a GPU box or as a
SageMaker training job. Input is chat-format JSONL from scripts/prepare_sft_data.py.

GPU (recommended: 1x A10G 24 GB, e.g. ml.g5.2xlarge, for 1.5B-3B models):
  pip install -r training/requirements.txt
  python training/finetune_lora.py --base-model Qwen/Qwen2.5-1.5B-Instruct \
      --train data/sft/train.jsonl --val data/sft/val.jsonl --out models/finetuned-decomposer

CPU smoke test with a tiny local model (see training/make_tiny_model.py):
  python training/finetune_lora.py --base-model models/tiny-base --max-steps 30 --batch-size 2

Loss is computed on the assistant answer only; the system prompt and dish text are masked out.
Saves the LoRA adapter, tokenizer and decomposer_meta.json (or a merged full model with --merge).
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import time
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed

IGNORE = -100


def sm_default(env: str, filename: str, fallback: str) -> str:
    """SageMaker passes data/model dirs through SM_* env vars; use them when present."""
    base = os.environ.get(env)
    return str(Path(base) / filename) if base and filename else (base or fallback)


def read_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def encode(tokenizer, messages: list[dict], max_len: int) -> dict | None:
    """Tokenize one conversation; labels cover only the assistant reply (+ EOS)."""
    # Render to text first: apply_chat_template(tokenize=True) returns different types across versions.
    prompt_text = tokenizer.apply_chat_template(messages[:-1], add_generation_prompt=True, tokenize=False)
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(messages[-1]["content"], add_special_tokens=False)["input_ids"]
    answer_ids = answer_ids + [tokenizer.eos_token_id]
    input_ids = list(prompt_ids) + answer_ids
    if len(input_ids) > max_len:
        return None  # never truncate the answer: a cut-off JSON teaches the model to emit broken JSON
    labels = [IGNORE] * len(prompt_ids) + answer_ids
    return {"input_ids": input_ids, "labels": labels}


class ChatDataset(Dataset):
    def __init__(self, rows: list[dict], tokenizer, max_len: int):
        self.items = []
        skipped = 0
        for row in rows:
            enc = encode(tokenizer, row["messages"], max_len)
            if enc is None:
                skipped += 1
            else:
                self.items.append(enc)
        if skipped:
            print(f"skipped {skipped} rows longer than --max-len {max_len}")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


class PadCollator:
    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, batch: list[dict]) -> dict:
        width = max(len(b["input_ids"]) for b in batch)
        ids, labels, mask = [], [], []
        for b in batch:
            pad = width - len(b["input_ids"])
            ids.append(b["input_ids"] + [self.pad_id] * pad)
            labels.append(b["labels"] + [IGNORE] * pad)
            mask.append([1] * len(b["input_ids"]) + [0] * pad)
        return {
            "input_ids": torch.tensor(ids),
            "labels": torch.tensor(labels),
            "attention_mask": torch.tensor(mask),
        }


def training_args(args, has_val: bool) -> TrainingArguments:
    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    kwargs = dict(
        output_dir=str(Path(args.out) / "checkpoints"),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps if args.max_steps > 0 else -1,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        weight_decay=0.0,
        logging_steps=args.logging_steps,
        save_strategy="no",
        report_to="none",
        bf16=bf16,
        fp16=torch.cuda.is_available() and not bf16,
        gradient_checkpointing=args.gradient_checkpointing,
        seed=args.seed,
        remove_unused_columns=False,
    )
    # Argument names differ across transformers versions; pick whichever this version supports.
    params = inspect.signature(TrainingArguments.__init__).parameters
    key = "eval_strategy" if "eval_strategy" in params else "evaluation_strategy"
    kwargs[key] = "epoch" if has_val and args.max_steps <= 0 else "no"
    if "warmup_ratio" in params:  # transformers 4.x
        kwargs["warmup_ratio"] = 0.03
    else:  # transformers 5.x: a float below 1 in warmup_steps is a ratio
        kwargs["warmup_steps"] = 0.03
    return TrainingArguments(**{k: v for k, v in kwargs.items() if k in params})


def load_model(path: str, dtype):
    """transformers 5 renamed torch_dtype to dtype; accept either."""
    try:
        return AutoModelForCausalLM.from_pretrained(path, dtype=dtype)
    except TypeError:
        return AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-model", default=os.environ.get("BASE_MODEL", "Qwen/Qwen2.5-1.5B-Instruct"))
    ap.add_argument("--train", default=sm_default("SM_CHANNEL_TRAIN", "train.jsonl", "data/sft/train.jsonl"))
    ap.add_argument("--val", default=sm_default("SM_CHANNEL_TRAIN", "val.jsonl", "data/sft/val.jsonl"))
    ap.add_argument("--out", default=sm_default("SM_MODEL_DIR", "", "models/finetuned-decomposer"))
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--max-steps", type=int, default=0, help="override epochs (smoke tests)")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--target-modules", default="all-linear", help='"all-linear" or comma-separated names')
    ap.add_argument("--gradient-checkpointing", action="store_true")
    ap.add_argument("--merge", action="store_true", help="also save a merged full model in <out>/merged")
    ap.add_argument("--logging-steps", type=int, default=10)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    set_seed(args.seed)
    started = time.time()

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if not getattr(tokenizer, "chat_template", None):
        raise SystemExit(f"{args.base_model} has no chat template; use an instruct/chat model")

    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float32
    model = load_model(args.base_model, dtype)
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()

    targets = args.target_modules if args.target_modules == "all-linear" else args.target_modules.split(",")
    model = get_peft_model(
        model,
        LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=targets,
            task_type="CAUSAL_LM",
        ),
    )
    model.print_trainable_parameters()

    train_ds = ChatDataset(read_jsonl(args.train), tokenizer, args.max_len)
    val_ds = ChatDataset(read_jsonl(args.val), tokenizer, args.max_len) if Path(args.val).exists() else None
    print(f"train rows: {len(train_ds)}; val rows: {len(val_ds) if val_ds else 0}")

    trainer = Trainer(
        model=model,
        args=training_args(args, has_val=val_ds is not None and len(val_ds) > 0),
        train_dataset=train_ds,
        eval_dataset=val_ds if val_ds and len(val_ds) else None,
        data_collator=PadCollator(tokenizer.pad_token_id),
    )
    result = trainer.train()
    metrics = {"train_loss": round(result.training_loss, 4), "steps": result.global_step}
    if val_ds and len(val_ds):
        ev = trainer.evaluate()
        metrics["eval_loss"] = round(ev["eval_loss"], 4)
        metrics["eval_perplexity"] = round(math.exp(min(ev["eval_loss"], 20)), 2)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)  # LoRA adapter only (a few MB)
    tokenizer.save_pretrained(out)
    meta = {
        "base_model": args.base_model,
        "prompt_version": read_jsonl(args.train)[0].get("prompt_version"),
        "lora": {"r": args.lora_r, "alpha": args.lora_alpha, "target_modules": args.target_modules},
        "metrics": metrics,
        "train_seconds": round(time.time() - started, 1),
    }
    if args.merge:
        base = load_model(args.base_model, dtype)
        merged = PeftModel.from_pretrained(base, out).merge_and_unload()
        merged.save_pretrained(out / "merged")
        tokenizer.save_pretrained(out / "merged")
        meta["merged_dir"] = "merged"
    (out / "decomposer_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
