"""KV cache 크기와 프로세스 메모리 측정."""
import psutil
import torch

_PROCESS = psutil.Process()


def _nbytes(t):
    return t.numel() * t.element_size()


def cache_stats(cache):
    """cache.layers 를 순회하며 layer별 크기를 잰다. 특정 cache 클래스에 의존하지 않는다.

    일반 attention layer는 keys/values 텐서를, linear attention layer(Qwen3.5)는
    conv_states/recurrent_states (dict[int, Tensor])를 가진다.
    """
    layers = []
    for layer in getattr(cache, "layers", []):
        size = 0
        keys = getattr(layer, "keys", None)
        for name in ("keys", "values"):
            t = getattr(layer, name, None)
            if torch.is_tensor(t):
                size += _nbytes(t)
        for name in ("conv_states", "recurrent_states"):
            states = getattr(layer, name, None)
            if isinstance(states, dict):
                size += sum(_nbytes(t) for t in states.values() if torch.is_tensor(t))
        layers.append({
            "type": type(layer).__name__,
            "bytes": size,
            "cached_tokens": keys.shape[-2] if torch.is_tensor(keys) else None,
        })
    return {"bytes": sum(l["bytes"] for l in layers), "layers": layers}


def memory_mb():
    info = _PROCESS.memory_info()
    peak = getattr(info, "peak_wset", info.rss)  # peak_wset 은 Windows 전용
    return {"rss_mb": info.rss / 2**20, "peak_rss_mb": peak / 2**20}
