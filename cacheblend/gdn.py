"""(2) GDN-aware correction and selective recomputation for hybrid (Gated DeltaNet + attention) models.

Why reuse alone is not enough
  The donor cache was built behind the Planner's role prompt. In attention layers only the K/V of the document
  change a little, but in GDN layers the whole prefix is folded into one recurrent state, so the Planner prompt
  leaks into every document position and into the final state.

Delta rule is linear in its initial state
  For a fixed document input (q, k, v, g, beta) of one GDN layer, with start state S0:
      state_end(S0) = M  S0 + C                    M = transition over the document
      out_t(S0)     = out_t(0) + u_t S0             u_t = q_t^T P_t,  P_t = transition from doc start to t
  so the target's values follow from the donor's by adding the start-state difference dS0 = S0_target - S0_donor:
      state_end_target = state_end_donor + M  dS0
      out_t_target     = out_t_donor     + u_t dS0
  M and u_t are obtained during the donor prefill by running the same kernel once more with v = 0 and S0 = I.
  This is exact for GDN layer 0; for higher layers it ignores the change of the layer input (first-order).

What is done for a reused call
  1. end-of-document GDN states are corrected with M (all 18 GDN layers)
  2. dev score per document token = |u_t dS0| / |out_t| over the GDN layers before the first attention layer
     (the tokens whose early-layer output moves the most, the same idea as CacheBlend's KV-deviation criterion)
  3. the top 10 % tokens S are recomputed from layer 0 up to the last attention layer:
       GDN layer      : corrected core output out_t + u_t dS0, then gate z / norm / out_proj on the new hidden
       attention layer: new Q/K/V for S, overwrite S's K/V in the cache, attend over [target prompt + document]
"""
import torch
from transformers.models.qwen3_5 import modeling_qwen3_5 as mq

from .segments import prefill

_kernel = mq.torch_chunk_gated_delta_rule
_REC = {"on": False, "layer": None, "core": {}, "u": {}, "P": {}}


def _recording_kernel(query, key, value, g=None, beta=None, **kw):
    out = _kernel(query, key, value, g=g, beta=beta, **kw)
    if _REC["on"]:
        i = _REC["layer"]
        B, T, H, dk = key.shape
        eye = torch.eye(dk, dtype=torch.float32).expand(B, H, dk, dk).contiguous()
        # v = 0, S0 = I  ->  output = u (local to this chunk), final state = transition over this chunk
        u_loc, Pc = _kernel(query, key, torch.zeros(B, T, H, dk, dtype=key.dtype), g=g, beta=beta,
                            initial_state=eye, output_final_state=True,
                            use_qk_l2norm_in_kernel=kw.get("use_qk_l2norm_in_kernel", True))
        P_prev = _REC["P"].get(i)
        u = u_loc.float() if P_prev is None else torch.einsum("bthk,bhkj->bthj", u_loc.float(), P_prev)
        _REC["P"][i] = Pc if P_prev is None else Pc @ P_prev
        _REC["u"].setdefault(i, []).append(u.to(out[0].dtype))
        _REC["core"].setdefault(i, []).append(out[0].detach().clone())
    return out


class Layout:
    def __init__(self, layer_types):
        self.attn = [i for i, t in enumerate(layer_types) if t == "full_attention"]
        self.gdn = [i for i, t in enumerate(layer_types) if t != "full_attention"]
        self.first, self.last = self.attn[0], self.attn[-1]
        self.early = [i for i in self.gdn if i < self.first]  # GDN layers before the first attention layer


def install(tm):
    """Wrap the GDN chunk kernel and tag each GDN layer call with its index. Returns the layer layout."""
    mq.torch_chunk_gated_delta_rule = _recording_kernel
    for i, layer in enumerate(tm.layers):
        if hasattr(layer, "linear_attn"):
            layer.linear_attn.register_forward_pre_hook(lambda m, a, i=i: _REC.__setitem__("layer", i))
    return Layout(tm.config.layer_types)


class Material:
    """What the donor prefill keeps for later corrections: core outputs, u, M per GDN layer, document ids."""

    def __init__(self, lay, doc_ids):
        self.n = len(doc_ids)
        self.doc_ids = torch.tensor(doc_ids)
        # pop: concatenate per layer and drop the chunk list right away so peak memory does not double
        self.core = {i: torch.cat(_REC["core"].pop(i), dim=1) for i in lay.gdn}
        self.u = {i: torch.cat(_REC["u"].pop(i), dim=1) for i in lay.gdn}
        self.M = dict(_REC["P"])
        self.pool = None  # candidate token positions when the material is shrunk (store.apply_pool)
        assert all(v.shape[1] == self.n for v in self.core.values()), "GDN capture length mismatch"

    def nbytes(self):
        b = sum(v.nbytes for d in (self.core, self.u, self.M) for v in d.values())
        return b + (self.pool.nbytes if self.pool is not None else 0)


def doc_chunk(n, chunk):
    """A length-1 chunk goes through the recurrent kernel (not captured), so avoid it."""
    return chunk - 1 if n % chunk == 1 else chunk


@torch.inference_mode()
def donor_prefill(model, lay, pre, doc, chunk, keep_last=False):
    """Prefill [pre] then [doc] while recording the material. Returns (cache, start states S0, Material)."""
    _, past = prefill(model, pre, None, chunk, keep_last)
    s0 = {i: past.layers[i].recurrent_states[0].clone() for i in lay.gdn}
    _REC.update(on=True, core={}, u={}, P={})
    try:
        _, past = prefill(model, doc, past, doc_chunk(len(doc), chunk), keep_last)
    finally:
        _REC["on"] = False
    mat = Material(lay, doc)
    _REC.update(core={}, u={}, P={})
    return past, s0, mat


def delta_s0(target_pre_cache, s0_donor, lay):
    """dS0 per GDN layer = target role-prompt end state - donor role-prompt end state (float32)."""
    return {i: target_pre_cache.layers[i].recurrent_states[0].float() - s0_donor[i].float() for i in lay.gdn}


def corrected_states(donor_cache, mat, dS0, lay):
    """End-of-document GDN states for the target: donor state + M dS0."""
    out = {}
    for i in lay.gdn:
        s = donor_cache.layers[i].recurrent_states[0]
        out[i] = (s.float() + mat.M[i] @ dS0[i]).to(s.dtype)
    return out


def dev_scores(mat, dS0, lay):
    """[n] first-order output change |u_t dS0| / |out_t|, head mean, summed over the early GDN layers."""
    s = 0
    for i in lay.early:
        corr = torch.einsum("bthk,bhkv->bthv", mat.u[i].float(), dS0[i])
        s = s + (corr.norm(dim=-1) / (mat.core[i].float().norm(dim=-1) + 1e-6)).mean(-1)[0]
    return s


def select(scores, ratio, pool=None):
    """Top `ratio` of document tokens by score, in position order. With a candidate pool, only pool tokens."""
    n = scores.shape[0]
    if ratio >= 1:
        return torch.arange(n) if pool is None else pool
    k = max(1, int(round(ratio * n)))
    score = scores.float()
    if pool is not None:
        k = min(k, len(pool))
        masked = torch.full_like(score, float("-inf"))
        masked[pool] = score[pool]
        score = masked
    return torch.topk(score, k).indices.sort().values


class _Insert:
    """Passed as past_key_values to an attention layer: writes S's new K/V into the cache, returns the full K/V."""

    def __init__(self, layer_cache, idx):
        self.lc, self.idx = layer_cache, idx

    def update(self, k, v, layer_idx, *a, **kw):
        self.lc.keys[:, :, self.idx] = k
        self.lc.values[:, :, self.idx] = v
        return self.lc.keys, self.lc.values


@torch.inference_mode()
def recompute(tm, lay, cache, S, tgt_pre_len, mat, dS0, chunk=512):
    """Recompute document tokens S in the target context and update the attention K/V in `cache` (in place)."""
    for s in range(0, len(S), chunk):
        Sc = S[s:s + chunk]
        h = tm.embed_tokens(mat.doc_ids[Sc])[None]
        pos = tgt_pre_len + Sc
        cos, sin = tm.rotary_emb(h, pos[None])
        L = cache.layers[lay.first].keys.shape[2]
        mask = (torch.arange(L)[None, :] <= pos[:, None])[None, None]
        for l in range(0, lay.last + 1):
            layer = tm.layers[l]
            x = layer.input_layernorm(h)
            if l in lay.attn:
                out, _ = layer.self_attn(hidden_states=x, position_embeddings=(cos, sin),
                                         attention_mask=mask, past_key_values=_Insert(cache.layers[l], pos))
            else:
                la = layer.linear_attn
                core = mat.core[l][:, Sc]
                core = (core.float() + torch.einsum("bthk,bhkv->bthv", mat.u[l][:, Sc].float(), dS0[l])).to(core.dtype)
                dv = core.shape[-1]
                z = la.in_proj_z(x).reshape(-1, dv)
                out = la.out_proj(la.norm(core.reshape(-1, dv), z).reshape(1, len(Sc), -1))
            h = h + out
            if l == lay.last:
                break  # no K/V above the last attention layer
            h = h + layer.mlp(layer.post_attention_layernorm(h))
