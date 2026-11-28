"""Prompt splitting and chunked prefill used by every mode."""
import copy

import torch

PREFILL_CHUNK = 512


def chat_text(tokenizer, messages):
    """Same chat template call as the baseline LocalLLM._encode."""
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)


def encode_segments(tokenizer, text, doc):
    """Split `text` at the shared document and tokenize each piece: (pre_ids, doc_ids, post_ids).

    pre  = chat header + role prompt (differs per agent)
    doc  = shared task text (identical for every agent of a sample)
    post = round information after the document (step, previous answer, feedback, ...)
    """
    start = text.index(doc)
    end = start + len(doc)

    def enc(s):
        return tokenizer(s, add_special_tokens=False).input_ids if s else []

    return enc(text[:start]), enc(doc), enc(text[end:])


@torch.inference_mode()
def prefill(model, ids, past=None, chunk=PREFILL_CHUNK, keep_last=False):
    """Feed `ids` (list[int]) chunk by chunk. Returns (last-position logits [vocab] or None, cache).

    keep_last: compute the LM head for the last token of each chunk only (logits_to_keep=1). Prefill only needs
    the next-token logits, so this is lossless and skips a [chunk x vocab] matmul per chunk.
    """
    out = None
    kw = {"logits_to_keep": 1} if keep_last else {}
    for s in range(0, len(ids), chunk):
        x = torch.tensor([ids[s:s + chunk]])
        out = model(input_ids=x, past_key_values=past, use_cache=True, **kw)
        past = out.past_key_values
    return (out.logits[0, -1] if out is not None else None), past


def clone_cache(cache):
    """Deep copy of a hybrid cache (attention K/V + GDN conv/recurrent states)."""
    return copy.deepcopy(cache)


def _nbytes(t):
    return t.numel() * t.element_size() if torch.is_tensor(t) else 0


def cache_bytes(cache):
    total = 0
    for layer in cache.layers:
        total += _nbytes(getattr(layer, "keys", None)) + _nbytes(getattr(layer, "values", None))
        for name in ("conv_states", "recurrent_states"):
            states = getattr(layer, name, None)
            if isinstance(states, dict):
                total += sum(_nbytes(t) for t in states.values())
    return total
