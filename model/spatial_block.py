"""Spatial blocks: diffusion over the road topology and the input-dependent dynamic graph, Sections 4.3-4.4.

Taken from our framework repository's backbone at commit 3a1acca307a1c54913212feeb6be75c1758e4f09 and split into this
repository's layout; the classes are unchanged apart from the two fidelity corrections in docs/PROVENANCE.md.
"""
import math

import torch
from torch import nn


class DiffusionGraphConv(nn.Module):
    """Diffusion over the physical topology, Eq. 6.

    The paper writes Z_dif = sum_k (D0^-1 A_hat)^k X without saying where the sum starts or stops. The released
    implementation applies the transition once and returns it, `einsum('ncvl,vw->ncwl', x, L)` with
    L = D0^-1 (A + I), so `orders=1` with no identity term is the default here and matches it exactly. `orders`
    exists so the paper's sum can be tried as an ablation, and `include_identity` so the k = 0 term can be
    included; neither is on by default, because neither is in the release.

    No learnable weights and no bias, as the equation shows. The topology is required: silently falling back
    to the identity would drop the physical graph the block exists for.
    """

    def __init__(self, orders=1, include_identity=False):
        super().__init__()
        self.orders = orders
        self.include_identity = include_identity
        self._cache = {}

    def _transition(self, adjacency, x):
        """A_hat = A + I, then D0^-1 A_hat. A_hat has a self-loop on every node, so every degree is at least one
        and no clamp is needed. Cached per (device, dtype, identity of the adjacency tensor): the topology does
        not change between layers or batches."""
        key = (x.device, x.dtype, adjacency.data_ptr(), adjacency.shape)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        n = adjacency.shape[-1]
        # The topology may arrive on any device and in any float dtype; the transition must live where the input
        # lives. A GPU run died on exactly this, so it is handled here rather than left to the caller.
        a_hat = adjacency.to(device=x.device, dtype=x.dtype).reshape(n, n) + torch.eye(
            n, device=x.device, dtype=x.dtype)
        transition = a_hat / a_hat.sum(dim=-1, keepdim=True)
        self._cache[key] = transition
        return transition

    def forward(self, x, adjacency, trust=None):
        """x: (B, N, T, d); adjacency: (B, N, N) or (1, N, N); trust: (B, N) in (0, 1] or None.

        With `trust` the transition is per sample, A_eff[b] = D^-1 (A (.) t[b] + I), with the trust on the SOURCE axis:
        a sensor whose evidence is another sensor's evidence stops propagating as if it were a second measurement. The
        trust enters before the shared topology is applied, so the per-sample transition is never built: scaling the
        source rows and dividing by a per-sample degree is algebraically identical and costs one matmul for the whole
        batch, not one per sample. `_trusted` states the identity and the test checks it against the dense form.

        Without `trust` nothing changes: the cached transition is used and every earlier arm stays bit-identical.
        """
        if adjacency is None:
            raise ValueError("DiffusionGraphConv needs the road topology; pass adjacency=(N, N)")
        B, N, T, d = x.shape
        if trust is not None:
            return self._trusted(x, adjacency, trust)
        transition = self._transition(adjacency, x)                       # D0^-1 A_hat, built once per topology
        out = x if self.include_identity else None
        power = x
        for _ in range(self.orders):
            power = torch.einsum("bvtd,vw->bwtd", power, transition)      # right multiply: sum_v x[v] P[v, w]
            out = power if out is None else out + power
        return out

    def _trusted(self, x, adjacency, trust):
        """A_eff[b] = D^-1 (A (.) t[b] + I) on the source axis, without building a per-sample matrix.

        The released normalisation is by the SOURCE row sum, so with trust the row sum is t[b, v] * rowsum[v] + 1 and
        the dense transition is A_eff[b, v, w] = (A[v, w] t[b, v] + I[v, w]) / (t[b, v] rowsum[v] + 1). Because the
        denominator depends on the source v, it cannot be pulled out of the sum over v; it can be folded into the
        source scaling instead, which gives

        out[b, w] = sum_v (x[b, v] t[b, v] s[b, v]) A[v, w] + x[b, w] s[b, w],  s[b, v] = 1 / (t[b, v] rowsum[v] + 1),

        one matmul for the whole batch plus an elementwise term. At t = 1 this is the cached product up to the order
        the sum is taken in, so the two paths agree to floating point but not bit for bit; the model-level identity
        test uses trust=None, which is the released path unchanged.
        """
        if self.orders != 1:
            raise NotImplementedError("the trusted transition is implemented for orders=1, the released configuration; "
                                      "a higher order needs the dense per-sample transition")
        B, N, T, d = x.shape
        a = adjacency.to(device=x.device, dtype=torch.float32).reshape(N, N)
        t = trust.to(device=x.device, dtype=torch.float32).reshape(B, N)
        if not torch.isfinite(t).all() or float(t.min()) <= 0.0:
            raise ValueError("trust must be finite and positive; the features floor it at 0.05 for exactly this reason")
        row = a.sum(dim=1)                                                 # (N,) the released source row sums
        s = 1.0 / (t * row[None, :] + 1.0)                                 # (B, N), the A_hat row sums per sample
        # float32 with autocast off: this is the same product the cached path does, and autocast would recast it to
        # float16, which is where an earlier GPU run produced a non-finite graph.
        with torch.autocast(device_type=x.device.type, enabled=False):
            scaled = x.float() * (t * s)[:, :, None, None]                 # trust and normalisation on the source axis
            out = torch.einsum("bvtd,vw->bwtd", scaled, a)
            out = out + x.float() * s[:, :, None, None]                    # the identity term, A_hat = A + I
            if self.include_identity:
                out = out + x.float()
        return out.to(x.dtype)


class DynamicGraphConv(nn.Module):
    """Input-dependent spatial aggregation, Eqs. 7-10 and Algorithm 2.

    U = mean(X W), W in R^{d x de}          (Eq. 7)
    S = sum_t Z_dif[t]^T U[t], S in R^{N x d}   (Eq. 8)
    A_s = softmax(relu(S S^T / sqrt(d)))    (Eq. 9)
    Z_spa = A_s Z_dif                       (Eq. 10)

    The divisor is sqrt(d), the channel width of the node embedding, not sqrt(de): Eq. 8 makes S d wide, so the
    similarity is scaled by sqrt(d). Application follows Eq. 10 as written, aggregating each node's neighbours'
    diffusion features.
    """

    def __init__(self, channels, embed_dim=10, generator_input="diffused"):
        super().__init__()
        if generator_input not in ("diffused", "input"):
            raise ValueError(f"generator_input must be 'diffused' or 'input', got {generator_input!r}")
        self.proj = nn.Linear(channels, embed_dim)
        self.scale = math.sqrt(channels)
        self.generator_input = generator_input

    def forward(self, x, z_dif, trust=None):
        """x: (B, N, T, d); z_dif: (B, N, T, d); trust: (B, N) in (0, 1] or None -> (B, N, T, d).

        Convention, matching the released implementation and Reviewer 1's reading of Eq. 10: the graph acts on
        the right, out[b, w] = sum_v z_dif[b, v] * A[v, w], so the source axis v is contracted and the weights
        are normalised over the target axis w.

        Two notes, both about what the paper does not say.

        Eq. 7 is a mean over the embedding axis, so with a linear projection the result is a linear map of d:
        the embedding width d_e changes conditioning, not the function class. That is a property of Eq. 7 as
        written, recorded here rather than papered over with an invented nonlinearity.

        The paper does not say whether U is normalised before Eq. 8. We normalise it over the time axis, so the
        weights used to pool the diffusion features across time are non-negative and sum to one. This is a
        choice, not a claim about anyone else's implementation.
        """
        return torch.einsum("bvtd,bvw->bwtd", z_dif, self.attention(z_dif, trust=trust, x=x))

    def attention(self, z_dif, trust=None, x=None):
        """(B, N, N): A[v, w], the weight of source v on target w, normalised over the target axis. Exposed so a test
        can read the graph itself rather than infer it from the output."""
        # Two operators, one line apart, and the flag names which one a run used. The released Graph_Generator is
        # built on the diffused tensor, so U and the pooling both read z_dif; the paper's Eq. 7 and Fig. 2 read U
        # from the block input and pool S from the diffusion. `generator_input="diffused"` is the released operator
        # every number before 28 December used, `"input"` is the paper's own formulation.
        gen = z_dif if self.generator_input == "diffused" else x
        if gen is None:
            raise ValueError('generator_input="input" needs the block input passed to attention()')
        u = self.proj(gen).mean(dim=-1)                                   # (B, N, T)
        u = torch.softmax(u, dim=-1)
        s = torch.einsum("bntd,bnt->bnd", z_dif, u)                       # (B, N, d)
        # The similarity product is unbounded: S S^T sums d products of z-scored values over N nodes, and in
        # float16 that sum reaches the type's maximum on the first training epochs, so relu turns the overflow
        # into inf and the softmax over it returns nan. The whole run then reports nan MAE. It is computed in
        # float32 here and cast back, which costs one cast per layer and cannot overflow: the same product in
        # float32 has headroom of about 10^30 over the values this model produces.
        s32 = s.float()
        # The cast alone is not a guard: autocast re-casts float32 matmuls to float16, so the product would overflow
        # inside the very block meant to protect it. Autocast is disabled around the product, and the result is
        # checked, so a non-finite value fails loudly here instead of becoming a nan MAE hours later.
        with torch.autocast(device_type=z_dif.device.type, enabled=False):
            logits = torch.relu(s32 @ s32.transpose(1, 2) / self.scale)
            if trust is not None:
                # The offset goes on the TARGET axis, the axis the softmax normalises over, so a distrusted node is not
                # rebuilt from its neighbours' evidence. On the source axis the same offset would cancel exactly inside
                # the softmax and change nothing.
                t = trust.to(device=logits.device, dtype=torch.float32).reshape(-1, 1, logits.shape[-1])
                if not torch.isfinite(t).all() or float(t.min()) <= 0.0:
                    raise ValueError("trust must be finite and positive; the features floor it at 0.05")
                logits = logits + torch.log(t)
            a_s = torch.softmax(logits, dim=-1)
        if not torch.isfinite(a_s).all():
            raise FloatingPointError("graph attention is not finite after the float32 product")
        return a_s.to(z_dif.dtype)

