"""Attach the donor's document cache behind a new role prompt."""
import torch
from transformers.models.qwen3_5 import modeling_qwen3_5 as mq

from .segments import clone_cache


@torch.inference_mode()
def rerotate(keys, delta, rotary):
    """Shift RoPE-rotated keys by `delta` positions (RoPE rotations compose additively)."""
    if delta == 0:
        return keys
    x = torch.zeros(1, 1, 1, dtype=torch.float32)
    cos, sin = rotary(x, torch.tensor([[delta]]))
    k = keys.float()
    _, k2 = mq.apply_rotary_pos_emb(k, k, cos, sin)
    return k2.to(keys.dtype)


@torch.inference_mode()
def splice(target_pre, donor, donor_pre_len, n_doc, delta, layer_types, rotary, gdn_states=None):
    """New cache = target role-prompt cache + donor document cache.

    attention layers: donor K/V of the document span, K re-rotated by `delta` (= target pre length - donor pre length).
    GDN layers      : the whole document is summarized in one fixed-size state, so the state at the document end
                      replaces the target's. `gdn_states` overrides the recurrent state per layer (default: donor's).
    """
    c = clone_cache(target_pre)
    for i, layer in enumerate(c.layers):
        src = donor.layers[i]
        if layer_types[i] == "full_attention":
            k = src.keys[..., donor_pre_len:donor_pre_len + n_doc, :]
            v = src.values[..., donor_pre_len:donor_pre_len + n_doc, :]
            layer.keys = torch.cat([layer.keys, rerotate(k, delta, rotary)], dim=-2)
            layer.values = torch.cat([layer.values, v], dim=-2)
        else:
            layer.conv_states[0] = src.conv_states[0].clone()
            rec = src.recurrent_states[0] if gdn_states is None else gdn_states[i]
            layer.recurrent_states[0] = rec.clone()
    return c
