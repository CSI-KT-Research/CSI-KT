"""CSI-KT. The public model combines SAQR, Wasserstein attention and TPSR."""

import math

import torch
from torch import nn
import torch.nn.functional as F


class SAQR(nn.Module):
    """Shared KC prior and support-weighted private and structural residuals."""

    def __init__(self, n_concepts, n_items, max_concepts, dim):
        super().__init__()
        rank = max(1, math.ceil(math.log2(n_items)))
        self.kc_item_prior = nn.Embedding(n_concepts, rank)
        self.item_private_coeff = nn.Embedding(n_items, rank)
        self.item_modulation_basis = nn.Parameter(torch.empty(rank, dim))
        nn.init.zeros_(self.kc_item_prior.weight)
        nn.init.zeros_(self.item_private_coeff.weight)
        nn.init.normal_(self.item_modulation_basis, std=1 / math.sqrt(rank))
        self.semantic_token_coeff = nn.Embedding(4097, 18, padding_idx=0)
        self.semantic_modulation_basis = nn.Parameter(torch.empty(18, dim))
        nn.init.zeros_(self.semantic_token_coeff.weight)
        nn.init.normal_(self.semantic_modulation_basis, std=1 / math.sqrt(18))

        self.register_buffer("support_count", torch.zeros(n_items, dtype=torch.long))
        self.register_buffer("support_confidence", torch.zeros(n_items))
        for name, width in (("kc", max_concepts), ("semantic_token", 16)):
            shape = (n_items, width)
            self.register_buffer(f"item_{name}_ids", torch.zeros(shape, dtype=torch.long))
            self.register_buffer(f"item_{name}_mask", torch.zeros(shape, dtype=torch.bool))

    @torch.no_grad()
    def configure(self, counts, ids, mask, tokens, token_mask):
        """Install training-fold attempt counts and response-free item metadata."""
        for dest, src in (
            (self.support_count, counts),
            (self.item_kc_ids, ids),
            (self.item_kc_mask, mask),
            (self.item_semantic_token_ids, tokens),
            (self.item_semantic_token_mask, token_mask),
        ):
            if dest.shape != src.shape:
                raise ValueError(f"Expected {dest.shape}, received {src.shape}")
            dest.copy_(src)
        if counts.min() < 0 or ids.min() < 0 or ids.max() >= self.kc_item_prior.num_embeddings:
            raise ValueError("Invalid question counts or concept IDs")
        if tokens.min() < 0 or tokens.max() > 4096 or (tokens[token_mask] == 0).any():
            raise ValueError("Invalid structural token IDs")
        self.support_confidence.copy_(counts.float().log1p() / math.log1p(max(1, counts.max().item())))

    @staticmethod
    def _pool(embedding, ids, mask):
        weights = mask.unsqueeze(-1).float()
        return (embedding(ids) * weights).sum(-2) / weights.sum(-2).clamp_min(1).sqrt()

    def forward(self, question, valid):
        prior = self._pool(self.kc_item_prior, self.item_kc_ids[question],
                           self.item_kc_mask[question])
        private = self.item_private_coeff(question)
        mask = self.item_semantic_token_mask[question]
        structural = self._pool(self.semantic_token_coeff,
                                self.item_semantic_token_ids[question], mask)
        rho = self.support_confidence[question].unsqueeze(-1)
        weight = (1 - rho) * mask.any(-1, keepdim=True)
        shared = prior @ self.item_modulation_basis
        residual = (rho * private) @ self.item_modulation_basis
        semantic = (weight * structural) @ self.semantic_modulation_basis

        aux = shared.new_zeros(())
        if self.training:
            # The teacher is detached. Only supported items with structural
            # metadata and a nonzero interpolation weight contribute.
            w = (rho.square() * weight).squeeze(-1)
            eligible = valid & (w > 0)
            teacher = (private @ self.item_modulation_basis).detach()
            student = structural @ self.semantic_modulation_basis
            error = F.smooth_l1_loss(student, teacher, reduction="none").mean(-1)
            aux = 0.05 * ((error[eligible] * w[eligible]).sum() / w[eligible].sum().clamp_min(1e-8))
        return shared + residual + semantic, aux


class WassersteinAttention(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.heads = heads
        self.v_mean_linear = nn.Linear(dim, dim)
        self.v_cov_linear = nn.Linear(dim, dim)
        self.k_mean_linear = nn.Linear(dim, dim)
        self.k_cov_linear = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)
        self.out_mean_proj = nn.Linear(dim, dim)
        self.out_cov_proj = nn.Linear(dim, dim)
        self.gammas = nn.Parameter(torch.zeros(heads, 1, 1))
        nn.init.xavier_uniform_(self.gammas)
        for layer in (self.k_mean_linear, self.k_cov_linear, self.v_mean_linear, self.v_cov_linear):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
        nn.init.zeros_(self.out_mean_proj.bias)
        nn.init.zeros_(self.out_cov_proj.bias)

    def forward(self, mean, cov, value_mean, value_cov, past, distance):
        batch, length, dim = mean.shape

        def split(x):
            return x.view(batch, length, self.heads, -1).transpose(1, 2)

        def merge(x):
            return x.transpose(1, 2).contiguous().view(batch, length, dim)

        # Query and key share projection parameters.
        km, kc = split(self.k_mean_linear(mean)), split(self.k_cov_linear(cov))
        qm, qc = split(self.k_mean_linear(mean)), split(self.k_cov_linear(cov))
        vm, vc = split(self.v_mean_linear(value_mean)), split(self.v_cov_linear(value_cov))
        dm = -2 * (qm @ km.transpose(-1, -2)) + qm.square().sum(-1, keepdim=True)
        dm = dm + km.square().sum(-1).unsqueeze(-2)
        dc = -2 * (qc.clamp_min(1e-24).sqrt() @ kc.clamp_min(1e-24).sqrt().transpose(-1, -2))
        dc = dc + qc.sum(-1, keepdim=True) + kc.sum(-1).unsqueeze(-2)
        scores = -(dm + dc) / math.sqrt(dim // self.heads)
        with torch.no_grad():
            p = scores.masked_fill(~past, -1e32).softmax(-1) * past
            remaining = p.sum(-1, keepdim=True) - p.cumsum(-1)
            decay_distance = (remaining * distance).clamp_min(0).sqrt()
        decay = (-F.softplus(self.gammas) * decay_distance).exp().clamp(1e-5, 1e5)
        scores = (scores * decay).masked_fill(~past, -1e32).softmax(-1)
        # The first position has no past interactions.
        scores = self.dropout(torch.cat((torch.zeros_like(scores[:, :, :1]), scores[:, :, 1:]), 2))
        return self.out_mean_proj(merge(scores @ vm)), self.out_cov_proj(merge(scores.square() @ vc))


class TransformerLayer(nn.Module):
    def __init__(self, dim, heads, hidden, dropout):
        super().__init__()
        self.masked_attn_head = WassersteinAttention(dim, heads, dropout)
        self.layer_norm1 = nn.LayerNorm(dim)
        self.dropout1 = nn.Dropout(dropout)
        self.mean_linear1 = nn.Linear(dim, hidden)
        self.cov_linear1 = nn.Linear(dim, hidden)
        self.dropout = nn.Dropout(dropout)
        self.mean_linear2 = nn.Linear(hidden, dim)
        self.cov_linear2 = nn.Linear(hidden, dim)
        self.layer_norm2 = nn.LayerNorm(dim)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, mean, cov, *context):
        dm, dc = self.masked_attn_head(mean, cov, *context)
        mean = self.layer_norm1(mean + self.dropout1(dm))
        cov = self.layer_norm1(F.elu(cov + self.dropout1(dc)) + 1)
        dm = self.mean_linear2(self.dropout(F.relu(self.mean_linear1(mean))))
        dc = self.cov_linear2(self.dropout(F.relu(self.cov_linear1(cov))))
        # The original training path normalizes the FFN outputs directly.
        # Preserve its two dropout draws for seeded reproduction.
        if self.training:
            self.dropout2(dm)
            self.dropout2(dc)
        return self.layer_norm2(dm), self.layer_norm2(F.elu(dc) + 1)


def positions(length, dim):
    table = torch.randn(length, dim)
    pos = torch.arange(length).float().unsqueeze(1)
    scale = torch.exp(torch.arange(0, dim, 2).float() * -(math.log(10000) / dim))
    table[:, 0::2] = torch.sin(pos * scale)
    table[:, 1::2] = torch.cos(pos * scale)
    encoding = nn.Module()
    encoding.register_buffer("weight", table.unsqueeze(0))
    return encoding


class WassersteinTransformer(nn.Module):
    def __init__(self, length, dim, dropout):
        super().__init__()
        self.position_mean_embeddings = positions(length, dim)
        self.position_cov_embeddings = positions(length, dim)
        self.layers = nn.ModuleList(TransformerLayer(dim, 4, 64, dropout) for _ in range(4))

    def forward(self, mean, cov, vm, vc):
        n = mean.size(1)
        pm = self.position_mean_embeddings.weight[:, :n]
        pc = self.position_cov_embeddings.weight[:, :n]
        mean, cov = mean + pm, F.elu(cov + pc) + 1
        vm, vc = vm + pm, F.elu(vc + pc) + 1
        pos = torch.arange(n, device=mean.device)
        diff = pos[:, None] - pos[None, :]
        past, distance = diff > 0, diff.abs().float()
        for layer in self.layers:
            mean, cov = layer(mean, cov, vm, vc, past, distance)
        return mean, cov


def time_buckets(concepts, times, valid):
    """Time3 uses earlier tokens only. Subtract millisecond timestamps in int64."""
    index = torch.arange(concepts.size(1), device=concepts.device)
    past = (index[:, None] > index) & valid[:, None, :] & valid[:, :, None]
    same = past & (concepts[:, :, None] == concepts[:, None, :])

    def gap(history):
        previous = torch.where(history, index, -1).amax(-1)
        delta = (times - times.gather(1, previous.clamp_min(0))).clamp_min(0)
        positive = (delta.double() / 1000).clamp_min(1).log2().floor().long() + 2
        # 0 means no history, 1 a zero gap, 2+ a positive interval.
        return torch.where(previous < 0, 0, torch.where(delta > 0, positive, 1)).clamp_max(127)

    count = (same.sum(-1).float() + 1).log2().floor().long().clamp_max(31)
    return gap(same), gap(past), count


def _advance_init(*shapes):
    """Consume reference linear initialization draws without allocating extra modules."""
    for inputs, outputs in shapes:
        torch.empty((inputs + 1) * outputs).uniform_()


def _columns(layer, columns):
    """Retain only active columns, preserving the reference initialization."""
    layer.weight = nn.Parameter(layer.weight[:, columns].clone())
    layer.in_features = len(columns)
    return layer


class Time3(nn.Module):
    def __init__(self, dim, dropout):
        super().__init__()
        self.rgap_emb = nn.Embedding(128, dim)
        self.sgap_emb = nn.Embedding(128, dim)
        self.pcount_emb = nn.Embedding(32, dim)
        torch.empty(3, dim).normal_()
        self.proj = _columns(nn.Linear(4 * dim, dim), range(3 * dim))
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(dim)

    def forward(self, rgap, sgap, count):
        parts = self.rgap_emb(rgap), self.sgap_emb(sgap), self.pcount_emb(count)
        return self.norm(self.dropout(self.proj(torch.cat(parts, -1))))


class Scale(nn.Module):
    def __init__(self):
        super().__init__()
        self.raw = nn.Parameter(torch.tensor(math.atanh(0.04 / 0.3)))

    def forward(self):
        return 0.3 * self.raw.tanh()


class TPSR(nn.Module):
    """Refine the posterior mean with temporal and matched-peer features."""

    def __init__(self, dim, dropout):
        super().__init__()
        self.time_feat = Time3(dim, dropout)
        # Reproduce the reference RNG stream without registering unused layers.
        with torch.random.fork_rng(devices=[]):
            self.peer_encoder = nn.Sequential(
                _columns(nn.Linear(10, 64), range(4)), nn.GELU(), nn.Linear(64, dim)
            )
        for rows in (32, 32, 11, 3, 16, 128, 128):
            torch.empty(rows, dim).normal_()
        _advance_init((7 * dim, dim), (dim, dim))
        self.time_proj = nn.Linear(dim, dim)
        _advance_init((dim, dim))
        self.peer_proj = nn.Linear(dim, dim)
        _advance_init((dim, dim), (dim, dim))
        cols = [i * dim + j for i in (0, 2, 4) for j in range(dim)] + [7 * dim]
        first = _columns(nn.Linear(7 * dim + 1, dim), cols)
        _advance_init((dim, 6))
        with torch.random.fork_rng(devices=[]):
            last = nn.Linear(dim, 2)
        nn.init.zeros_(last.weight)
        nn.init.constant_(last.bias, -2)
        self.gate = nn.Sequential(first, nn.ReLU(), nn.Dropout(dropout), last)
        self.dropout = nn.Dropout(dropout)
        self.post_alpha = Scale()
        self.alpha_source = Scale()
        self.source_logits = nn.Parameter(torch.zeros(2))
        self.branch_norm = nn.LayerNorm(dim)
        _advance_init((1, 1))

    def forward(self, mean, cov, concepts, times, peers, valid):
        temporal = self.time_proj(self.time_feat(*time_buckets(concepts, times, valid)))
        peer = self.peer_proj(self.peer_encoder(peers))
        uncertainty = (F.elu(cov) + 1).mean(-1, keepdim=True)
        gate_input = torch.cat((mean, temporal, peer, uncertainty), -1)
        time_gate, peer_gate = self.gate(gate_input).sigmoid().chunk(2, -1)
        weights = 2 * self.source_logits.softmax(0)
        scale = self.alpha_source()
        branch = scale * weights[0] * time_gate * temporal + scale * weights[1] * peer_gate * peer
        refined = mean + self.post_alpha() * self.dropout(self.branch_norm(branch))
        return refined * valid.unsqueeze(-1)


class CSIKT(nn.Module):
    """Full model. Inputs are [batch, length], except peers [batch, length, 4]."""

    def __init__(self, n_concepts, n_questions, max_concepts, length=200):
        super().__init__()
        dim, dropout = 256, 0.1
        # Preserve the initialization order of the original full model.
        # Bound temporary storage for the original question-table RNG draws.
        for start in range(0, n_questions + 1, 4096):
            torch.empty(min(4096, n_questions + 1 - start), dim).normal_()
        self.q_embed_diff = nn.Embedding(n_concepts + 1, dim)
        torch.empty(2 * n_concepts + 1, dim).normal_()
        self.mean_q_embed = nn.Embedding(n_concepts, dim)
        self.cov_q_embed = nn.Embedding(n_concepts, dim)
        self.mean_qa_embed = nn.Embedding(2, dim)
        self.cov_qa_embed = nn.Embedding(2, dim)
        self.backbone = WassersteinTransformer(length, dim, dropout)
        self.tpsr = TPSR(dim, dropout)
        self.out = nn.Sequential(
            nn.Linear(4 * dim, 512), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(512, 256), nn.ReLU(), nn.Dropout(dropout), nn.Linear(256, 1)
        )
        for p in self.parameters():
            if p.ndim and p.size(0) == n_questions + 1:
                nn.init.zeros_(p)
        with torch.random.fork_rng(devices=[]):
            self.saqr = SAQR(n_concepts, n_questions + 1, max_concepts, dim)

    def forward(self, questions, concepts, responses, timestamps, peers, valid):
        mean, cov = self.mean_q_embed(concepts), self.cov_q_embed(concepts)
        vm = self.mean_qa_embed(responses) + mean
        vc = self.cov_qa_embed(responses) + cov
        modulation, aux = self.saqr(questions, valid)
        diff = self.q_embed_diff(concepts)
        mean, cov = mean + modulation * diff, cov + modulation * diff
        hidden, variance = self.backbone(mean, cov, vm, vc)
        refined = self.tpsr(hidden, variance, concepts, timestamps, peers, valid)
        logits = self.out(torch.cat((refined, variance, mean, cov), -1)).squeeze(-1)
        return logits.sigmoid(), aux
