"""Shared encoder/router with objectness, conditional classification and localization.

Objectness logits describe whether onset is in the observed past. Classification
logits describe SIR_CIR vs CME_ICME conditional on presence; background is not a
classification target. Public lag predictions are always in minutes.
"""
import torch
from torch import nn
try:
    from .loss_aggregation import LossParts
except ImportError:
    from loss_aggregation import LossParts


class RepresentationTokenizer(nn.Module):
    def __init__(self, c, h, w, d=32, tp=8):
        super().__init__()
        if tp < 1 or w % tp:
            raise ValueError("time_patch must be positive and divide the cache width")
        self.tp = tp
        self.value = nn.Linear(h * tp, d)
        self.channel_emb = nn.Embedding(c, d)
        self.time_emb = nn.Parameter(torch.randn(1, w // tp, d) * .02)
        self.norm = nn.LayerNorm(d)

    def forward(self, x, channel_ids):
        # x contains only selected channels; IDs retain their original identity.
        b, c, h, w = x.shape
        z = x.reshape(b, c, h, w // self.tp, self.tp)
        z = z.permute(0, 1, 3, 2, 4).reshape(b, c, w // self.tp, h * self.tp)
        z = self.value(z) + self.channel_emb(channel_ids)[:, :, None, :]
        return self.norm(z + self.time_emb[:, None, :, :])


class DecompositionRouter(nn.Module):
    def __init__(self, n_reps, rep_ids, d=32, top_k=4, drop=.15):
        super().__init__()
        if not 1 <= top_k <= n_reps or not 0 <= drop <= 1:
            raise ValueError("Invalid top_k or representation dropout")
        self.n_reps = n_reps; self.top_k = top_k; self.drop = drop
        self.register_buffer("rep_ids", rep_ids.clone())
        members = [(rep_ids == r).nonzero(as_tuple=True)[0] for r in range(n_reps)]
        if not members[0].numel() or len({ids.numel() for ids in members}) != 1:
            raise ValueError("Each representation must have the same nonzero channel count")
        self.register_buffer("rep_channels", torch.stack(members))
        # C x R averaging matrix avoids copying each full representation separately.
        pool = nn.functional.one_hot(rep_ids, num_classes=n_reps).float()
        self.register_buffer("rep_pool", pool / pool.sum(0, keepdim=True))
        self.net = nn.Sequential(nn.Linear(n_reps * 2, d), nn.GELU(),
                                 nn.LayerNorm(d), nn.Linear(d, n_reps))

    def forward(self, x):
        mean_abs = x.abs().mean((2, 3)) @ self.rep_pool
        rms = (x.square().mean((2, 3)) @ self.rep_pool).clamp_min(1e-12).sqrt()
        feats = torch.stack((mean_abs, rms), dim=-1).flatten(1)
        logits = self.net(feats)
        if self.training and self.drop > 0:
            keep = torch.rand_like(logits) > self.drop
            keep.scatter_(1, logits.argmax(1, keepdim=True), True)
            logits = logits.masked_fill(~keep, float("-inf"))
        top = logits.topk(self.top_k, dim=-1).indices
        mask = torch.zeros_like(logits, dtype=torch.bool).scatter(1, top, True)
        return torch.softmax(logits.masked_fill(~mask, float("-inf")), dim=-1)

class HierarchicalDecoupledRouter(nn.Module):
    architecture = "hierarchical_router_objectness_v1"
    def __init__(self, c, h, w, d=32, heads=4, enc_layers=1, dec_layers=1,
                 time_patch=8, ff_mult=2, dropout=.1, top_k=4, rep_drop=.15,
                 reps=None, rep_ids=None, fine_schema=None, lag_scale_min=720.):
        super().__init__()
        if reps is None or rep_ids is None or lag_scale_min <= 0:
            raise ValueError("Explicit representations, channel IDs and positive lag scale required")
        self.lag_scale_min = float(lag_scale_min)
        self.tokenizer = RepresentationTokenizer(c, h, w, d, time_patch)
        self.router = DecompositionRouter(len(reps), rep_ids, d, top_k, rep_drop)
        enc = nn.TransformerEncoderLayer(d, heads, ff_mult * d, dropout,
                                         batch_first=True, norm_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(enc, enc_layers, enable_nested_tensor=False)

        def decoder():
            layer = nn.TransformerDecoderLayer(d, heads, ff_mult * d, dropout,
                                                batch_first=True, norm_first=True, activation="gelu")
            return nn.TransformerDecoder(layer, dec_layers)

        self.objectness_q = nn.Parameter(torch.randn(1, 1, d) * .02)
        self.objectness_decoder = decoder()
        self.objectness_score = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
        self.class_q = nn.Parameter(torch.randn(1, 2, d) * .02)
        self.class_decoder = decoder()
        self.loc_q = nn.Parameter(torch.randn(1, 1, d) * .02)
        self.loc_decoder = decoder()
        self.class_score = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
        self.position = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
        self.fine_q = nn.ParameterDict()
        self.fine_dec = nn.ModuleDict()
        self.fine_head = nn.ModuleDict()
        for parent, classes in (fine_schema or {}).items():
            if classes:
                self.fine_q[parent] = nn.Parameter(torch.randn(1, len(classes), d) * .02)
                self.fine_dec[parent] = decoder()
                self.fine_head[parent] = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
        self.tokens_per_window = top_k * self.router.rep_channels.shape[1] * (w // time_patch)

    def forward(self, x):
        rw = self.router(x)
        selected_reps = rw.topk(self.router.top_k, dim=-1).indices
        channel_ids = self.router.rep_channels[selected_reps].flatten(1)
        batch_ids = torch.arange(x.shape[0], device=x.device)[:, None]
        # Physically prune unselected branches BEFORE projection and attention.
        tok = self.tokenizer(x[batch_ids, channel_ids], channel_ids)
        cw = rw.gather(1, self.router.rep_ids[channel_ids])
        tok = tok * cw[:, :, None, None] * self.router.n_reps
        b, c, t, d = tok.shape
        # DropPath can leave fewer than top_k live branches. Ignore padded slots.
        padding = cw.eq(0).unsqueeze(-1).expand(-1, -1, t).reshape(b, c * t)
        mem = self.encoder(tok.reshape(b, c * t, d), src_key_padding_mask=padding)
        oq = self.objectness_decoder(self.objectness_q.expand(b, -1, -1), mem,
                                      memory_key_padding_mask=padding)
        objectness = self.objectness_score(oq[:, 0]).squeeze(-1)
        cq = self.class_decoder(self.class_q.expand(b, -1, -1), mem,
                                 memory_key_padding_mask=padding)
        classification = self.class_score(cq).squeeze(-1)
        lq = self.loc_decoder(self.loc_q.expand(b, -1, -1), mem,
                              memory_key_padding_mask=padding)
        lag_normalized = self.position(lq[:, 0]).squeeze(-1)
        lag = lag_normalized * self.lag_scale_min
        fine = {}
        for parent in self.fine_q:
            fq = self.fine_dec[parent](self.fine_q[parent].expand(b, -1, -1), mem,
                                       memory_key_padding_mask=padding)
            fine[parent] = self.fine_head[parent](fq).squeeze(-1)
        return {"objectness": objectness, "classification": classification,
                "lag": lag, "lag_normalized": lag_normalized, "fine": fine, "router": rw}


def three_head_loss(out, coarse, lag_min, fine_parent, fine_id, eventness,
                    lag_scale_min=720., router_balance=.02, objectness_weights=None):
    """Objectness on ALL windows; class, time and subtypes only after onset.

    coarse IDs: background=0, SIR_CIR=1, CME_ICME=2. Conditional class IDs: 0,1.
    Localization is optimized in scaled units (30-minute SmoothL1 transition).
    """
    if lag_scale_min <= 0:
        raise ValueError("lag_scale_min must be positive")
    if not torch.all((eventness == 0) | (eventness == 1)):
        raise ValueError("eventness must be binary")
    positive = eventness.bool()
    if torch.any(positive & ((coarse < 1) | (coarse > 2))):
        raise ValueError("Positive eventness requires an event class")
    terms = nn.functional.binary_cross_entropy_with_logits(out["objectness"], eventness.float(), reduction='none')
    if objectness_weights is not None:
        weights = torch.as_tensor(objectness_weights, dtype=terms.dtype, device=terms.device)
        if weights.shape not in {(2,), (3,)} or not torch.isfinite(weights).all() or (weights <= 0).any():
            raise ValueError('objectness_weights must contain finite positive weights for 2 targets or 3 strata')
        indices = eventness.long() if len(weights)==2 else torch.where(positive,coarse,0)
        terms = terms * weights[indices]
    lo = terms.mean()
    lc = out["classification"].sum() * 0
    ll = out["lag_normalized"].sum() * 0
    if positive.any():
        lc = nn.functional.cross_entropy(out["classification"][positive], coarse[positive] - 1)
        ll = nn.functional.smooth_l1_loss(
            out["lag_normalized"][positive], lag_min[positive] / lag_scale_min,
            beta=30. / lag_scale_min)
    lf = out["classification"].sum() * 0
    fine_statistics = {}
    for parent, logits in out["fine"].items():
        pid = {"SIR_CIR": 1, "CME_ICME": 2}[parent]
        mask = positive & (fine_parent == pid) & (fine_id >= 0)
        parent_loss = (nn.functional.cross_entropy(logits[mask], fine_id[mask])
                       if mask.any() else logits.sum() * 0)
        lf = lf + parent_loss
        count = int(mask.sum())
        fine_statistics[parent] = (float(parent_loss.detach())*count,count)
    usage = out["router"].mean(0)
    lb = (usage - 1. / usage.numel()).square().mean()
    total = lo + lc + ll + lf + router_balance * lb
    positives = int(positive.sum())
    statistics = dict(objectness_sum=float(lo.detach())*len(coarse),
        classification_sum=float(lc.detach())*positives,lag_sum=float(ll.detach())*positives,
        positives=positives,fine=fine_statistics,
        router_sum=out['router'].detach().sum(0).cpu().tolist(),router_balance=float(router_balance))
    return total, LossParts(tuple(v.detach() for v in (lo,lc,ll,lf,lb)),statistics)
