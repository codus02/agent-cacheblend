"""transformers 모델 로드 + greedy 생성 + 호출별 측정."""
import re
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from execution.llm.profiler import cache_stats, memory_mb

# CLI 별칭 -> (HF id, 기본 dtype). 별칭이 아닌 HF id의 기본 dtype은 float32.
MODELS = {
    "qwen3.5-0.8b": ("Qwen/Qwen3.5-0.8B", "bfloat16"),
    "gemma3-1b": ("google/gemma-3-1b-it", "float32"),
}

# chunk마다 logits(chunk x vocab 약 25만 x 4B = 약 0.5GB)가 생기므로 크게 잡지 않는다
PREFILL_CHUNK = 512


class LocalLLM:
    def __init__(self, model, dtype=None):
        self.model_id, default_dtype = MODELS.get(model, (model, "float32"))
        self.dtype = dtype or default_dtype
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id, dtype=getattr(torch, self.dtype)
        ).eval()
        self.eos_ids = self._collect_eos_ids()

    def _collect_eos_ids(self):
        ids = set()
        for src in (
            self.model.generation_config.eos_token_id,
            getattr(self.model.config, "eos_token_id", None),
            self.tokenizer.eos_token_id,
        ):
            if isinstance(src, int):
                ids.add(src)
            elif src:
                ids.update(src)
        vocab = self.tokenizer.get_vocab()
        for token in ("<|im_end|>", "<end_of_turn>"):
            if token in vocab:
                ids.add(vocab[token])
        return ids

    def _encode(self, messages):
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        return self.tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids

    @torch.inference_mode()
    def generate(self, messages, max_new_tokens, prefill_chunk=PREFILL_CHUNK):
        """(text, metrics) 를 돌려준다. prefill_chunk=None 이면 프롬프트를 한 번에 넣는다."""
        ids = self._encode(messages)  # [1, n_prompt]
        n_prompt = ids.shape[1]
        chunk = prefill_chunk or n_prompt

        t0 = time.perf_counter()
        past = None
        for s in range(0, n_prompt, chunk):  # chunk prefill
            out = self.model(input_ids=ids[:, s:s + chunk], past_key_values=past, use_cache=True)
            past = out.past_key_values  # 첫 호출에서 모델이 자기 구조에 맞는 cache를 만든다
        next_id = out.logits[:, -1].argmax(-1, keepdim=True)
        ttft = time.perf_counter() - t0
        cache_prefill = cache_stats(past)  # 측정 시간은 아래 decode 시간에 넣지 않는다

        t1 = time.perf_counter()
        new_ids = []
        while len(new_ids) < max_new_tokens and next_id.item() not in self.eos_ids:
            new_ids.append(next_id.item())
            out = self.model(input_ids=next_id, past_key_values=past, use_cache=True)
            past = out.past_key_values
            next_id = out.logits[:, -1].argmax(-1, keepdim=True)
        decode_s = time.perf_counter() - t1
        cache_final = cache_stats(past)

        text = self.tokenizer.decode(new_ids, skip_special_tokens=True)
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
        metrics = {
            "prompt_tokens": n_prompt,
            "completion_tokens": len(new_ids),
            "ttft_s": ttft,
            "total_s": ttft + decode_s,
            "prefill_tok_per_s": n_prompt / ttft,
            "decode_tok_per_s": len(new_ids) / decode_s if new_ids else None,
            "cache_bytes_prefill": cache_prefill["bytes"],
            "cache_bytes_final": cache_final["bytes"],
            "cache_layers": cache_final["layers"],
            **memory_mb(),
            "hit_max_tokens": len(new_ids) >= max_new_tokens and next_id.item() not in self.eos_ids,
        }
        return text, metrics
