"""Serve the fine-tuned dish model inside the resolver.

Two ways to run it:
- backend "transformers": load the LoRA adapter (or merged model) in-process. Simple; needs torch,
  transformers and peft installed (pip install -r training/requirements.txt). Fine on CPU for small
  models, slow for 1.5B+.
- backend "openai": call any OpenAI-compatible server, e.g. vLLM (`vllm serve <base> --enable-lora
  --lora-modules dish=<adapter dir>`), Ollama, or a SageMaker/Bedrock gateway. Recommended for production.

CascadeDecomposer puts the retrieval model first for dishes it already knows (exact recipes beat
generated ones) and the fine-tuned model second for new dishes.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Protocol

import httpx

from .decomposer import Decomposer, DecomposerError
from .models import Decomposition
from .sft_format import parse_output as _parse_output
from .sft_format import prompt_messages

log = logging.getLogger(__name__)


class GenerationBackend(Protocol):
    def generate(self, messages: list[dict]) -> str: ...


class OpenAICompatibleBackend:
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        max_tokens: int = 700,
        client: httpx.Client | None = None,
    ):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.max_tokens = max_tokens
        self.headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.client = client or httpx.Client(timeout=60.0)

    def generate(self, messages: list[dict]) -> str:
        try:
            resp = self.client.post(
                self.url,
                headers=self.headers,
                json={"model": self.model, "messages": messages, "temperature": 0, "max_tokens": self.max_tokens},
            )
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"]
        except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
            raise DecomposerError(f"fine-tuned model server error: {exc}") from exc


class TransformersBackend:
    """Loads <model_dir> produced by training/finetune_lora.py (adapter + decomposer_meta.json)."""

    def __init__(self, model_dir: str | Path, max_new_tokens: int = 700, device: str | None = None):
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:  # pragma: no cover - depends on optional deps
            raise RuntimeError("backend 'transformers' needs: pip install -r training/requirements.txt") from exc

        model_dir = Path(model_dir)
        meta_path = model_dir / "decomposer_meta.json"
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_new_tokens = max_new_tokens
        self._torch = torch

        if meta.get("merged_dir") and (model_dir / meta["merged_dir"]).exists():
            path = model_dir / meta["merged_dir"]
            self.tokenizer = AutoTokenizer.from_pretrained(path)
            self.model = AutoModelForCausalLM.from_pretrained(path)
        elif (model_dir / "adapter_config.json").exists():
            from peft import PeftModel

            base = meta.get("base_model")
            if not base:
                raise RuntimeError(f"{meta_path} must name base_model to load the LoRA adapter")
            self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
            self.model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(base), model_dir)
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
            self.model = AutoModelForCausalLM.from_pretrained(model_dir)
        self.model.to(self.device).eval()
        log.info("loaded fine-tuned decomposer from %s on %s", model_dir, self.device)

    def generate(self, messages: list[dict]) -> str:
        # Same rendering as training/finetune_lora.py: template to text, then tokenize without extra specials.
        text = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        enc = self.tokenizer(text, add_special_tokens=False, return_tensors="pt")
        enc = {k: v.to(self.device) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
        with self._torch.no_grad():
            out = self.model.generate(
                **enc,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        new_tokens = out[0][enc["input_ids"].shape[1] :]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True)


class FinetunedDecomposer:
    def __init__(self, backend: GenerationBackend, retries: int = 1):
        self.backend = backend
        self.retries = retries

    def decompose(self, query, restaurant=None, image_base64=None, media_type=None) -> Decomposition:
        if image_base64:
            raise DecomposerError("the fine-tuned model reads text only; photos need the Claude decomposer")
        messages = prompt_messages(query, restaurant)
        last_error = None
        for _ in range(self.retries + 1):
            text = self.backend.generate(messages)
            try:
                decomp = _parse_output(text)
            except ValueError as exc:
                last_error = exc
                continue
            decomp.assumptions.append("generated by the fine-tuned dish model")
            return decomp
        raise DecomposerError(f"fine-tuned model returned unusable output: {last_error}")


class CascadeDecomposer:
    """Try decomposers in order; the first one that answers wins. Errors are reported if all fail."""

    def __init__(self, decomposers: list[Decomposer]):
        self.decomposers = decomposers

    def decompose(self, query, restaurant=None, image_base64=None, media_type=None) -> Decomposition:
        errors = []
        for dec in self.decomposers:
            try:
                return dec.decompose(query, restaurant, image_base64, media_type)
            except DecomposerError as exc:
                errors.append(f"{type(dec).__name__}: {exc}")
        raise DecomposerError("; ".join(errors))
