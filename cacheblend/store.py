"""(3) Keep the recomputation material only for a candidate pool of document tokens.

The dev score |u_t dS0| / |out_t| needs dS0, which depends on the target role and is unknown at donor time.
Since |u_t dS0| <= |u_t| |dS0|, the donor-time proxy |u_t| / |out_t| (early GDN layers, head mean) bounds it.
Only the top `pool_ratio` tokens by this proxy keep out_t and u_t for the GDN layers above the first attention
layer. The early GDN layers stay complete because the dev score itself is computed from them.
Selection is then restricted to the pool (gdn.select).
"""
import torch


class PoolRows:
    """A [1, n, H, d] tensor that keeps only `rows`. x[:, idx] returns the values at original positions idx."""

    def __init__(self, x, rows):
        self.data = x[:, rows].contiguous()
        self.n = x.shape[1]
        self.pos = torch.full((self.n,), -1, dtype=torch.long)
        self.pos[rows] = torch.arange(len(rows))

    def __getitem__(self, key):
        b, t = key
        assert b == slice(None), key
        p = self.pos[t]
        assert bool((p >= 0).all()), "token outside the candidate pool"
        return self.data[:, p]

    @property
    def shape(self):
        return (self.data.shape[0], self.n) + tuple(self.data.shape[2:])

    @property
    def nbytes(self):
        return self.data.nbytes + self.pos.nbytes


def pool_proxy(mat, lay):
    """[n] donor-time upper-bound proxy of the dev score: |u_t| / |out_t|, head mean, summed over early GDN layers."""
    return sum((mat.u[i].float().norm(dim=-1) / (mat.core[i].float().norm(dim=-1) + 1e-6)).mean(-1)[0]
               for i in lay.early)


def apply_pool(mat, lay, ratio):
    """Shrink the material of the GDN layers above the first attention layer to the candidate pool (in place)."""
    mat.pool = None
    if ratio >= 1:
        return mat
    k = max(1, int(round(ratio * mat.n)))
    mat.pool = torch.topk(pool_proxy(mat, lay), k).indices.sort().values
    for i in lay.gdn:
        if i > lay.first:
            mat.core[i] = PoolRows(mat.core[i], mat.pool)
            mat.u[i] = PoolRows(mat.u[i], mat.pool)
    return mat
