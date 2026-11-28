"""LocalLLM with cross-agent document-cache reuse.

modes
  original : baseline LocalLLM.generate, untouched (reference)
  share    : (1) reuse the donor document cache as is
  correct  : (2) + GDN end-state correction and recomputation of the top `recompute_ratio` tokens (gdn.py)
  final    : (3) + material kept for the top `pool_ratio` candidate tokens only (store.py),
                 and prefill computes the LM head for the last token only (logits_to_keep=1)
"""
import logging
import re
import time

import torch

from execution.llm.local_llm import LocalLLM
from execution.llm.profiler import memory_mb

from . import gdn, store
from .pin_memory import pin
from .segments import PREFILL_CHUNK, cache_bytes, chat_text, clone_cache, encode_segments, prefill
from .splice import splice

MODES = ("original", "share", "correct", "final")
logger = logging.getLogger("cacheblend")


def text_model(model):
    inner = model.model
    return getattr(inner, "language_model", inner)


class BlendLLM(LocalLLM):
    def __init__(self, model, dtype=None, mode="final", pin_mb=None, recompute_ratio=0.1, pool_ratio=0.3):
        super().__init__(model, dtype)
        assert mode in MODES, mode
        self.mode = mode
        self.recompute_ratio = recompute_ratio
        self.pool_ratio = pool_ratio if mode == "final" else 1.0
        self.keep_last = mode == "final"
        self.tm = text_model(self.model)
        self.layer_types = self.tm.config.layer_types
        self.lay = gdn.install(self.tm) if mode in ("correct", "final") else None
        self.doc = None      # shared task text of the current sample
        self.donor = None    # cache and material saved by the first call of the sample
        self.records = []    # generated token ids per call (written to calls_ids.jsonl)
        if pin_mb:
            logger.info("pin_memory: %s", pin(self.model, pin_mb))

    def start_sample(self, doc):
        self.doc, self.donor, self.records = doc, None, []

    # ---- donor: first call of a sample ------------------------------------------------------------
    def _prefill_donor(self, pre, doc, chunk):
        if self.lay is None:
            _, past = prefill(self.model, pre + doc, None, chunk)
            s0 = mat = None
        else:
            # [pre] and [doc] separately: the role-prompt end state S0 is needed for dS0
            past, s0, mat = gdn.donor_prefill(self.model, self.lay, pre, doc, chunk, self.keep_last)
            store.apply_pool(mat, self.lay, self.pool_ratio)
        self.donor = {"doc": doc, "pre_len": len(pre), "cache": clone_cache(past), "s0": s0, "mat": mat}
        return past, self._store_metrics()

    def _store_metrics(self):
        d = self.donor
        return {"donor_cache_bytes": cache_bytes(d["cache"]),
                "material_bytes": d["mat"].nbytes() if d["mat"] is not None else 0}

    # ---- reuse: later calls --------------------------------------------------------------------
    def _prefill_reuse(self, pre, doc, chunk):
        d = self.donor
        _, past_pre = prefill(self.model, pre, None, chunk, self.keep_last)
        delta = len(pre) - d["pre_len"]
        if self.lay is None:
            past = splice(past_pre, d["cache"], d["pre_len"], len(doc), delta, self.layer_types, self.tm.rotary_emb)
            return past, {"rope_delta": delta, **self._store_metrics()}

        lay, mat = self.lay, d["mat"]
        dS0 = gdn.delta_s0(past_pre, d["s0"], lay)
        states = gdn.corrected_states(d["cache"], mat, dS0, lay)
        past = splice(past_pre, d["cache"], d["pre_len"], len(doc), delta, self.layer_types, self.tm.rotary_emb,
                      gdn_states=states)
        S = gdn.select(gdn.dev_scores(mat, dS0, lay), self.recompute_ratio, mat.pool)
        gdn.recompute(self.tm, lay, past, S, len(pre), mat, dS0)
        return past, {"rope_delta": delta, "recomputed_tokens": len(S), **self._store_metrics()}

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
        logits, past = prefill(self.model, post, past, chunk, self.keep_last)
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
