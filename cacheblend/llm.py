"""LocalLLM with cross-agent document-cache reuse.

modes
  original : baseline LocalLLM.generate, untouched (reference)
  share    : (1) reuse the donor document cache as is
"""
import logging
import re
import time

import torch

from execution.llm.local_llm import LocalLLM
from execution.llm.profiler import memory_mb

from .pin_memory import pin
from .segments import PREFILL_CHUNK, cache_bytes, chat_text, clone_cache, encode_segments, prefill
from .splice import splice

MODES = ("original", "share")
logger = logging.getLogger("cacheblend")


def text_model(model):
    inner = model.model
    return getattr(inner, "language_model", inner)


class BlendLLM(LocalLLM):
    def __init__(self, model, dtype=None, mode="share", pin_mb=None):
        super().__init__(model, dtype)
        assert mode in MODES, mode
        self.mode = mode
        self.tm = text_model(self.model)
        self.layer_types = self.tm.config.layer_types
        self.gdn_ids = [i for i, t in enumerate(self.layer_types) if t != "full_attention"]
        self.doc = None      # shared task text of the current sample
        self.donor = None    # cache and material saved by the first call of the sample
        self.records = []    # generated token ids per call (written to calls_ids.jsonl)
        if pin_mb:
            logger.info("pin_memory: %s", pin(self.model, pin_mb))

    def start_sample(self, doc):
        self.doc, self.donor, self.records = doc, None, []

    # ---- donor: first call of a sample ------------------------------------------------------------
    def _prefill_donor(self, pre, doc, chunk):
        _, past = prefill(self.model, pre + doc, None, chunk)
        self.donor = {"doc": doc, "pre_len": len(pre), "cache": clone_cache(past)}
        return past, {}

    # ---- reuse: later calls --------------------------------------------------------------------
    def _prefill_reuse(self, pre, doc, chunk):
        d = self.donor
        _, past_pre = prefill(self.model, pre, None, chunk)
        delta = len(pre) - d["pre_len"]
        past = splice(past_pre, d["cache"], d["pre_len"], len(doc), delta, self.layer_types, self.tm.rotary_emb)
        return past, {"rope_delta": delta}

    @torch.inference_mode()
    def generate(self, messages, max_new_tokens, prefill_chunk=PREFILL_CHUNK):
        text = chat_text(self.tokenizer, messages)
        if self.mode == "original" or not self.doc or self.doc not in text:
            if self.doc:
                self.records.append({"blend_kind": "full", "new_ids": None})  # keep calls aligned
            return super().generate(messages, max_new_tokens, prefill_chunk)
        pre, doc, post = encode_segments(self.tokenizer, text, self.doc)
        chunk = prefill_chunk or PREFILL_CHUNK

        t0 = time.perf_counter()
        if self.donor is None or self.donor["doc"] != doc:
            past, extra = self._prefill_donor(pre, doc, chunk)
            kind, reused = "donor", 0
        else:
            past, extra = self._prefill_reuse(pre, doc, chunk)
            kind, reused = "reuse", len(doc)
        logits, past = prefill(self.model, post, past, chunk)
        next_id = logits.argmax(-1).view(1, 1)
        ttft = time.perf_counter() - t0
        cache_prefill = cache_bytes(past)

        t1 = time.perf_counter()
        new_ids = []
        while len(new_ids) < max_new_tokens and next_id.item() not in self.eos_ids:
            new_ids.append(next_id.item())
            out = self.model(input_ids=next_id, past_key_values=past, use_cache=True)
            past = out.past_key_values
            next_id = out.logits[:, -1].argmax(-1, keepdim=True)
        decode_s = time.perf_counter() - t1

        out_text = self.tokenizer.decode(new_ids, skip_special_tokens=True)
        out_text = re.sub(r"<think>.*?</think>", "", out_text, flags=re.S).strip()
        n_prompt = len(pre) + len(doc) + len(post)
        metrics = {
            "prompt_tokens": n_prompt,
            "doc_tokens": len(doc),
            "reused_tokens": reused,
            "completion_tokens": len(new_ids),
            "ttft_s": ttft,
            "total_s": ttft + decode_s,
            "decode_s": decode_s,
            "blend_kind": kind,
            **extra,
            "prefill_tok_per_s": n_prompt / ttft,
            "decode_tok_per_s": len(new_ids) / decode_s if new_ids else None,
            "cache_bytes_prefill": cache_prefill,
            "cache_bytes_final": cache_bytes(past),
            **memory_mb(),
            "hit_max_tokens": len(new_ids) >= max_new_tokens and next_id.item() not in self.eos_ids,
        }
        self.records.append({"blend_kind": kind, "prompt_tokens": n_prompt, "new_ids": new_ids})
        return out_text, metrics
