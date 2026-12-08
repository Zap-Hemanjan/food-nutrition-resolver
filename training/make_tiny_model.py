"""Build a tiny, randomly initialized chat model for CPU smoke tests of the training pipeline.

  python training/make_tiny_model.py --out models/tiny-base --corpus data/sft/train.jsonl

It trains a small byte-level BPE tokenizer on the SFT data and creates a ~1M-parameter Llama-style
model, entirely offline (no downloads). It is useless for real predictions; it only proves that
prepare -> fine-tune -> load -> generate -> parse works end to end before you rent a GPU.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

SPECIAL = ["<pad>", "<s>", "</s>", "<|system|>", "<|user|>", "<|assistant|>", "<|end|>"]
CHAT_TEMPLATE = (
    "{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}<|end|>{% endfor %}"
    "{% if add_generation_prompt %}<|assistant|>{% endif %}"
)


def corpus_lines(path: Path):
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            for m in json.loads(line)["messages"]:
                yield m["content"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("models/tiny-base"))
    ap.add_argument("--corpus", type=Path, default=Path("data/sft/train.jsonl"))
    ap.add_argument("--vocab-size", type=int, default=2000)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    args = ap.parse_args()

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(
        corpus_lines(args.corpus),
        trainers.BpeTrainer(
            vocab_size=args.vocab_size,
            special_tokens=SPECIAL,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        ),
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tok, pad_token="<pad>", bos_token="<s>", eos_token="<|end|>", unk_token=None
    )
    tokenizer.chat_template = CHAT_TEMPLATE

    config = LlamaConfig(
        vocab_size=len(tokenizer),
        hidden_size=args.hidden,
        intermediate_size=args.hidden * 2,
        num_hidden_layers=args.layers,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=2048,
        pad_token_id=tokenizer.pad_token_id,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        tie_word_embeddings=True,
    )
    model = LlamaForCausalLM(config)
    args.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    n = sum(p.numel() for p in model.parameters())
    print(f"tiny model: {n / 1e6:.2f}M params, vocab {len(tokenizer)} -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
