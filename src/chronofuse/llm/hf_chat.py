"""Batched generation with Hugging Face transformers for large open models on A100s.

vLLM releases that support the newest architectures (Qwen4, Gemma 4, Muse Glimmer) need
CUDA 13, which the cluster's driver (CUDA 12.5) cannot run, so these models run in a separate
environment with transformers 5 and torch built for CUDA 12.6. Weights are sharded over all
visible GPUs (``device_map="auto"``), which is how a model larger than one 80 GB A100 is served.
Outputs are cached on disk with the same scheme as :class:`~chronofuse.llm.vllm_client.VLLMChat`.

    CF_BIG=/path/to/Qwen4-35B-A3B python -m chronofuse.bench stage --stage reason_big ...
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
from pathlib import Path

from ..config import PROJECT_ROOT

log = logging.getLogger("chronofuse.hf_chat")


class HFChat:
    def __init__(
        self,
        model: str | None = None,
        batch_size: int | None = None,
        max_input_tokens: int = 3072,
        cache_dir: str | Path = PROJECT_ROOT / ".cache" / "llm",
    ):
        self.model = model or os.environ["CF_BIG"]
        self.name = Path(self.model).name  # cache key: model name, not its local path
        self.bs = batch_size or int(os.getenv("CF_BIG_BS", "32"))
        self.max_in = max_input_tokens
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._m = self._tok = None

    # ------------------------------------------------------------ loading ----
    def _load(self):
        import torch
        import transformers as tf

        self._tok = tf.AutoTokenizer.from_pretrained(self.model)
        self._tok.padding_side = "left"
        if self._tok.pad_token is None:
            self._tok.pad_token = self._tok.eos_token
        kw = dict(
            dtype=torch.bfloat16, device_map="auto", use_kernels=False
        )  # no Hub kernels offline
        n = torch.cuda.device_count()
        if n > 1:  # leave room for activations / KV cache on every GPU
            kw["max_memory"] = {i: os.getenv("CF_BIG_MAXMEM", "70GiB") for i in range(n)}
        t0 = time.time()
        try:  # text-only head when the checkpoint maps onto one
            m = tf.AutoModelForCausalLM.from_pretrained(self.model, **kw)
        except (ValueError, KeyError, OSError) as e:
            log.info("AutoModelForCausalLM failed (%s); loading the multimodal class", e)
            m = tf.AutoModelForImageTextToText.from_pretrained(self.model, **kw)
        m.eval()
        self._m = m
        log.info("loaded %s on %d GPU(s) in %.0fs", self.name, n, time.time() - t0)

    # -------------------------------------------------------------- cache ----
    def _key(self, messages: list[dict], max_tokens: int) -> Path:
        blob = json.dumps({"m": self.name, "msg": messages, "mt": max_tokens}, sort_keys=True)
        return self.cache_dir / (hashlib.sha256(blob.encode()).hexdigest() + ".json")

    def _prompt(self, conv: list[dict]) -> str:
        kw = {"tokenize": False, "add_generation_prompt": True}
        try:  # Qwen: answer directly (no thinking block)
            return self._tok.apply_chat_template(conv, enable_thinking=False, **kw)
        except TypeError:
            return self._tok.apply_chat_template(conv, **kw)

    # --------------------------------------------------------- generation ----
    def chat_many(
        self, convs: list[list[dict]], max_tokens: int = 512, schema=None, cache: bool = True
    ) -> list[str]:
        """Greedy completions. ``schema`` is accepted for interface parity but not enforced:
        callers parse the JSON leniently."""
        out: list[str | None] = [None] * len(convs)
        todo = []
        for i, c in enumerate(convs):
            p = self._key(c, max_tokens)
            if cache and p.exists():
                out[i] = json.loads(p.read_text())["content"]
            else:
                todo.append(i)
        if todo:
            import torch

            if self._m is None:
                self._load()
            prompts = {i: self._prompt(convs[i]) for i in todo}
            todo.sort(key=lambda i: len(prompts[i]))  # similar lengths per batch: less padding
            dev = next(self._m.parameters()).device
            t0, n_tok = time.time(), 0
            b = 0
            while b < len(todo):
                idx = todo[b : b + self.bs]
                enc = self._tok(
                    [prompts[i] for i in idx],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=self.max_in,
                ).to(dev)
                try:
                    with torch.inference_mode():
                        gen = self._m.generate(
                            **enc,
                            max_new_tokens=max_tokens,
                            do_sample=False,
                            repetition_penalty=1.05 if schema is not None else 1.0,
                            pad_token_id=self._tok.pad_token_id,
                        )
                except torch.cuda.OutOfMemoryError:
                    if self.bs == 1:
                        raise
                    del enc
                    torch.cuda.empty_cache()
                    self.bs = max(1, self.bs // 2)  # KV cache did not fit: smaller batches
                    log.warning("%s: out of memory, batch size -> %d", self.name, self.bs)
                    continue
                new = gen[:, enc["input_ids"].shape[1] :]
                for i, row in zip(idx, new):
                    text = self._tok.decode(row, skip_special_tokens=True)
                    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
                    out[i] = text
                    n_tok += int((row != self._tok.pad_token_id).sum())
                    if cache:
                        self._key(convs[i], max_tokens).write_text(json.dumps({"content": text}))
                b += len(idx)
                log.info(
                    "%s: %d/%d done, %.0f tok/s",
                    self.name,
                    b,
                    len(todo),
                    n_tok / max(time.time() - t0, 1e-6),
                )
        return [o or "" for o in out]

    def chat(self, messages: list[dict], max_tokens: int = 512, **_) -> str:
        return self.chat_many([messages], max_tokens)[0]
