"""Wake Sleep MDL cross attention brain for Version 2.

This module merges the three historical layers in dependency order: the base
per example spatial recurrence brain, the independent source and static
target stream candidate, and the action dependent library expanded head.
The public Light class is the library expanded model. With the sixteen
macro receipt library it has 441114 parameters.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from time import perf_counter
from typing import TYPE_CHECKING, Any, NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from .dsl import TOKENS

if TYPE_CHECKING:
    from .library import Library, Transition


WIDTH = 128
SPATIAL_RANK = 16
ATOM_COUNT = len(TOKENS)
PAD = ATOM_COUNT
VALUE_ONLY = -100
ADAPT_STEPS = 14
SUPERVISION = (1, 2, 4, 8)
LOSS_WEIGHTS = (0.04, 0.12, 0.28, 0.56)
SHIFT_POINTS = (2, 3, 4, 5, 6)
MAX_DEPTH = 4


def _flatten(grid):
    padded = [8] * 36
    for row, values in enumerate(grid):
        padded[row * 6:row * 6 + len(values)] = values
    return padded


def pack(episodes, device, *, next_grids=None):
    count = max(map(len, episodes))
    if not 1 <= count <= 24 or any(not episode for episode in episodes):
        raise ValueError("expected at least one observed pair")
    pad_pair = [[8] * 36, [8] * 36]
    rows = [[[_flatten(x), _flatten(y)] for x, y in episode] +
            [pad_pair] * (count - len(episode)) for episode in episodes]
    # Compact the training corpus. Encode casts only its current minibatch.
    pairs = torch.tensor(rows, dtype=torch.uint8, device=device)
    if next_grids is None:
        return pairs
    following = [[_flatten(grid) for grid in grids] + [pad_pair[0]] * (count - len(grids))
                 for grids in next_grids]
    return pairs, torch.tensor(following, dtype=torch.uint8, device=device)


def configure_fp32():
    torch.set_default_dtype(torch.float32)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def similarity(left, right):
    count = sum(len(row) for row in right)
    equal = foreground = foreground_equal = 0
    for x, y in zip(left, right):
        for a, b in zip(x, y):
            equal += a == b
            if a or b:
                foreground += 1
                foreground_equal += a == b
    informative = foreground_equal / foreground if foreground else equal / count
    return 0.45 * equal / count + 0.55 * informative


def transitions(law, paths, swaps=0):
    """Nonterminal operation labels, each from an exact AppContainer trajectory."""
    states = tuple(zip(*paths))
    return [(tuple(zip(current, states[-1])), law[:i], op, 1.0 - (len(law) - i) / 4,
             len(law) - i, law[i:], law[i + 1] if swaps & (1 << i) else VALUE_ONLY,
             states[i + 1]) for i, (current, op) in enumerate(zip(states, law))]


def _prefixes(prefixes, device):
    return torch.tensor([(*p, *((PAD,) * (4 - len(p)))) for p in prefixes],
                        dtype=torch.long, device=device)


def masked_mean(states, weights):
    return (states * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1)


class TrainingBatch(NamedTuple):
    observations: torch.Tensor
    next_cells: torch.Tensor
    shape: torch.Tensor
    prefix: torch.Tensor
    token: torch.Tensor
    score: torch.Tensor
    remaining: torch.Tensor
    suffix: torch.Tensor
    alternate: torch.Tensor
    # Per-example eligibility over the stored K=3 examples; None means all active.
    example_mask: torch.Tensor | None = None

    def pairs(self):
        # A padded cell has value 8, so both colors fit into one byte.
        return torch.stack((self.observations & 15, self.observations >> 4), dim=-2)

    def select(self, rows):
        return TrainingBatch(*(value.index_select(0, rows) for value in self))

    def example(self, index):
        return self._replace(observations=self.observations.index_select(1, index),
                             next_cells=self.next_cells.index_select(1, index),
                             shape=self.shape.index_select(1, index))


class Refinement(nn.Module):
    """Size-conditioned global spatial mixing with bounded residual updates."""

    def __init__(self, width):
        super().__init__()
        self.spatial_in = nn.Parameter(torch.empty(3, SPATIAL_RANK, 36))
        self.spatial_out = nn.Parameter(torch.empty(3, 36, SPATIAL_RANK))
        nn.init.normal_(self.spatial_in, std=36**-0.5)
        nn.init.normal_(self.spatial_out, std=SPATIAL_RANK**-0.5)
        self.input_norm = nn.LayerNorm(width)
        self.channel_in = nn.Linear(width, 512)
        self.channel_out = nn.Linear(256, width)
        self.context = nn.Linear(width, width)
        self.hypothesis = nn.Sequential(nn.Linear(4 * width, 192), nn.SiLU(), nn.Linear(192, width))
        self.raw_beta_s = nn.Parameter(torch.zeros(()))
        self.raw_beta_z = nn.Parameter(torch.zeros(()))

    def forward(self, spatial, z, anchor, histogram, down, up, valid, weights, consensus=None):
        source = self.input_norm(spatial + anchor) * valid[..., None]
        bottleneck = F.gelu(torch.bmm(down, source.flatten(0, 1)), approximate="tanh")
        mixed = torch.bmm(up, bottleneck).reshape_as(spatial)
        mixed = mixed + source + self.context(z)[:, :, None]
        left, right = self.channel_in(mixed).chunk(2, dim=-1)
        candidate = self.channel_out(F.silu(left) * right)
        spatial = torch.lerp(spatial, candidate, 0.5 * self.raw_beta_s.sigmoid()) * valid[..., None]
        pool = spatial.sum(2) / valid.sum(2, keepdim=True).clamp_min(1)
        # None keeps the legacy same-tick pooled consensus; every tick otherwise
        # reads the weight-tied block's previous z_bar.
        if consensus is None:
            consensus = masked_mean(z, weights)
        consensus = consensus[:, None].expand_as(z)
        candidate_z = self.hypothesis(torch.cat((z, pool, histogram, consensus), dim=-1))
        z = torch.lerp(z, candidate_z, 0.5 * self.raw_beta_z.sigmoid())
        return spatial, z



@dataclass
class Adaptation:
    loss: float
    drift: float | None = None
    milliseconds: float = 0.0


class BaseLight(nn.Module):
    def __init__(self, width=WIDTH):
        super().__init__()
        if width != WIDTH:
            raise ValueError("expected width 128")
        self.width = width
        # One-hot projections are color embeddings with an implicit zero row
        # for padding. Their dense backward is CUDA Graph safe at batch 128.
        self.colors_cur = nn.Linear(8, width, bias=False)
        self.colors_tgt = nn.Linear(8, width, bias=False)
        self.rows = nn.Embedding(6, width)
        self.columns = nn.Embedding(6, width)
        self.local = nn.Linear(9, width)
        self.histogram = nn.Linear(10, width)
        self.refine = Refinement(width)
        self.prefix = nn.Embedding(PAD + 1, 24, padding_idx=PAD)
        self.prefix_projection = nn.Linear(24 * 4, width, bias=False)
        self.initial = nn.Parameter(torch.zeros(width))
        self.readout = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU())
        self.policy = nn.Linear(width, ATOM_COUNT)
        self.progress = nn.Sequential(nn.Linear(2 * width, 256), nn.GELU(approximate="tanh"),
                                      nn.Linear(256, 1))
        self.halt = nn.Linear(2 * width, 1)
        self.remaining_ops = nn.Linear(width, ATOM_COUNT)
        self.remaining_depth = nn.Linear(width, 4)
        self.pred_S_next = nn.Linear(width, 8)
        self.sensor_trust_head = nn.Sequential(nn.Linear(3 * width + 2, 160), nn.GELU(),
                                               nn.Linear(160, 1))
        self.sensor_none = nn.Linear(width, 1)
        self.regime_shift_head = nn.Sequential(nn.Linear(3 * width + 1, 160), nn.GELU(),
                                                nn.Linear(160, 1))
        self.shift_none = nn.Linear(width, 1)
        nn.init.normal_(self.colors_cur.weight)
        nn.init.normal_(self.colors_tgt.weight)
        self.register_buffer("row_index", torch.arange(6).repeat_interleave(6), persistent=False)
        self.register_buffer("col_index", torch.arange(6).repeat(6), persistent=False)
        self.register_buffer("grid_sizes", torch.arange(4, 7), persistent=False)

    @property
    def device(self):
        return self.policy.weight.device

    def _geometry(self, pairs, shape):
        cur, target = pairs.unbind(-2)
        valid = (cur != 8) & (target != 8)
        if shape is None:
            grid = valid.unflatten(-1, (6, 6))
            shape = torch.stack((grid.any(-1).sum(-1), grid.any(-2).sum(-1)), -1)
        return valid, shape

    def cell_features(self, pairs, *, geometry=None):
        cur, target = pairs.unbind(-2)
        valid, shape = self._geometry(pairs, None) if geometry is None else geometry
        last_r, last_c = (shape.to(torch.int32).unsqueeze(-1) - 1).clamp_min(0).unbind(-2)
        r, c = self.row_index, self.col_index
        border = (r == 0) | (c == 0) | (r == last_r) | (c == last_c)
        r_scale, c_scale = last_r.clamp_min(1), last_c.clamp_min(1)
        coordinates = torch.stack((r / r_scale, c / c_scale, (last_r - r) / r_scale,
                                   (last_c - c) / c_scale, border.float()), -1)
        flags = torch.stack(((cur == target) & valid, (cur != 0) & valid,
                             (target != 0) & valid, valid), dim=-1)
        return torch.cat((coordinates, flags.float()), -1) * valid[..., None]

    def encode(self, pairs, *, geometry=None):
        """Encode 36 independent cells and broadcast each example's histogram."""
        cur, target = pairs.unbind(-2)
        valid, shape = self._geometry(pairs, None) if geometry is None else geometry
        positions = self.rows(self.row_index) + self.columns(self.col_index)
        ch = torch.arange(8, device=self.device)
        src_colors = (cur[..., None] == ch).float()
        tgt_colors = (target[..., None] == ch).float()
        cell = (self.colors_cur(src_colors) + self.colors_tgt(tgt_colors) + positions
                + self.local(self.cell_features(pairs, geometry=(valid, shape))))
        delta = (tgt_colors - src_colors).sum(-2)
        counts = delta / valid.sum(-1, keepdim=True).clamp_min(1)
        histogram = self.histogram(torch.cat((counts, shape.float() / 6), -1))
        return (cell + histogram[:, :, None]) * valid[..., None], valid, histogram

    def _inputs(self, pairs, prefixes, shape=None, example_mask=None):
        valid, shape = self._geometry(pairs, shape)
        anchor, valid, histogram = self.encode(pairs, geometry=(valid, shape))
        height = shape[..., 0]
        selector = (height.clamp(4, 6)[..., None] == self.grid_sizes).float().flatten(0, 1)
        down = (selector @ self.refine.spatial_in.flatten(1)).reshape(-1, SPATIAL_RANK, 36)
        up = (selector @ self.refine.spatial_out.flatten(1)).reshape(-1, 36, SPATIAL_RANK)
        weights = valid.any(-1, keepdim=True).float()
        if example_mask is not None:
            # Dropped examples stop contributing to either pooling or the readout.
            weights = weights * example_mask[..., None].to(weights.dtype)
        prefix = (self.prefix_projection(self.prefix(prefixes).flatten(1)) if prefixes is not None
                  else anchor.new_zeros((anchor.shape[0], self.width)))
        return anchor, histogram, down, up, valid, weights, prefix

    def z_bar_tick(self, z, weights):
        """Pool the current tick's z over the K stored examples."""
        return masked_mean(z, weights)

    def _recurrence(self, pairs, ticks, prefixes=None, *, example_mask=None):
        """Weight-tied recurrence: identical block reads z_bar_{t-1}, writes z_bar_t."""
        if not 1 <= ticks <= 8 or not 1 <= pairs.shape[1] <= 8:
            raise ValueError("expected 1 to 8 recursive ticks and examples")
        anchor, histogram, down, up, valid, weights, prefix = self._inputs(
            pairs, prefixes, example_mask=example_mask)
        spatial = anchor
        z = self.initial.expand(*anchor.shape[:2], -1)
        z_bar = anchor.new_zeros((anchor.shape[0], self.width))
        for tick in range(1, ticks + 1):
            spatial, z = self.refine(spatial, z, anchor, histogram, down, up, valid, weights,
                                     consensus=z_bar)
            z_bar = self.z_bar_tick(z, weights)
            yield tick, spatial, z, z_bar

    def forward(self, pairs, ticks, prefixes=None, *, adaptive=False, supervise=None,
                return_latent=False, example_mask=None):
        prefix = (self.prefix_projection(self.prefix(prefixes).flatten(1)) if prefixes is not None
                  else pairs.new_zeros((pairs.shape[0], self.width), dtype=torch.float32))
        states, gates = [], []
        for tick, _, z, z_bar in self._recurrence(pairs, ticks, prefixes,
                                                  example_mask=example_mask):
            if supervise is None or tick in supervise:
                states.append(self.readout(z_bar + prefix))
                gates.append(self.halt(torch.cat((z_bar, prefix), -1)).squeeze(-1))
        result = torch.stack(states), torch.stack(gates)
        return (*result, z_bar) if return_latent else result

    def scores(self, states, prefix):
        embedded = self.prefix_projection(self.prefix(prefix).flatten(1)).expand_as(states)
        return self.policy(states), self.progress(torch.cat((states, embedded), -1)).squeeze(-1)

    @torch.no_grad()
    def guided_rank(self, contexts, prefixes, ticks, adaptive, *, auxiliary=False):
        prefix = _prefixes(prefixes, self.device)
        states, _ = self(pack(contexts, self.device), ticks, prefix, adaptive=adaptive)
        policy, value = self.scores(states[-1], prefix)
        depth = self.remaining_depth(states[-1]).softmax(-1)
        expectation = (depth * torch.arange(1, 5, device=self.device)).sum(-1)
        result = policy.log_softmax(-1).tolist(), value.sigmoid().tolist(), expectation.tolist(), len(states)
        return (*result, self.remaining_ops(states[-1]).sigmoid().tolist()) if auxiliary else result

    def rank(self, contexts, prefixes, ticks, adaptive):
        scores, _, _, used = self.guided_rank(contexts, prefixes, ticks, adaptive)
        return scores, used



    def pack_streams(self, streams):
        return pack([tuple(pair for frame in stream for pair in frame) for stream in streams],
                    self.device).unflatten(1, (8, 3))

    def diagnostic_scores(self, streams, *, ticks=1):
        batch = streams.shape[0]
        states, _, z = self(streams.reshape(-1, 1, 2, 36), ticks, return_latent=True)
        observed = z.reshape(batch, 8, 3, self.width)
        probabilities = self.policy(states[-1]).softmax(-1).reshape(batch, 8, 3, -1)
        unit = F.normalize(observed, dim=-1)
        cosine = (unit.unsqueeze(3) * unit.unsqueeze(2)).sum(-1)
        p, q = probabilities.unsqueeze(3), probabilities.unsqueeze(2)
        midpoint = (p + q) * 0.5
        js = 0.5 * (p * (p.clamp_min(1e-8).log() - midpoint.clamp_min(1e-8).log())
                    + q * (q.clamp_min(1e-8).log() - midpoint.clamp_min(1e-8).log())).sum(-1)
        agreement = torch.stack(((cosine.sum(3) - 1) / 2, js.sum(3) / 2), -1).mean(1)
        channel = observed.mean(1)
        other = (channel.sum(1, keepdim=True) - channel) / 2
        trust = self.sensor_trust_head(torch.cat((channel, other, (channel - other).abs(), agreement), -1))
        center = channel.mean(1)
        trust = torch.cat((trust.squeeze(-1), self.sensor_none(center)), -1)
        weight = (1 - trust.softmax(-1)[:, :3]).unsqueeze(1).unsqueeze(-1)
        time = (observed * weight).sum(2) / weight.sum(2)
        before = torch.stack([time[:, :i].mean(1) for i in SHIFT_POINTS], dim=1)
        after = torch.stack([time[:, i:].mean(1) for i in SHIFT_POINTS], dim=1)
        change = torch.stack([(time[:, i] - time[:, i - 1]).abs() for i in SHIFT_POINTS], dim=1)
        magnitude = torch.linalg.vector_norm(change, dim=-1, keepdim=True)
        boundaries = self.regime_shift_head(torch.cat((before, after, change, magnitude), -1)).squeeze(-1)
        return trust, torch.cat((self.shift_none(center), boundaries), -1)

    @torch.no_grad()
    def rank_diagnostics(self, raw):
        trust, shift = self.diagnostic_scores(self.pack_streams([raw]))
        joint = trust[0, :, None] + shift[0, None, :]
        boundaries = (None, *SHIFT_POINTS)
        return tuple((None if ci == 3 else ci, boundaries[si])
                     for ci, si in (divmod(i, len(boundaries))
                                    for i in joint.flatten().topk(2).indices.tolist()))

    def training_batch(self, examples):
        context, prefix, token, score, remaining, suffix, alternate, next_grids = zip(*examples)
        labels = [[int(atom in atoms) for atom in range(ATOM_COUNT)] for atoms in suffix]
        pairs, next_cells = pack(context, self.device, next_grids=next_grids)
        _, shape = self._geometry(pairs, None)
        current, target = pairs.unbind(-2)
        return TrainingBatch(current | (target << 4), next_cells, shape.to(torch.uint8),
                             _prefixes(prefix, self.device).to(torch.int16),
                             torch.tensor(token, dtype=torch.int16, device=self.device),
                             torch.tensor(score, device=self.device),
                             torch.tensor(remaining, dtype=torch.uint8, device=self.device),
                             torch.tensor(labels, dtype=torch.uint8, device=self.device),
                             torch.tensor(alternate, dtype=torch.int16, device=self.device),
                             torch.ones((len(token), pairs.shape[1]), dtype=torch.uint8,
                                        device=self.device))

    def _stage_loss(self, batch, tick, spatial, pooled, prefix):
        token, alternate = batch.token.long(), batch.alternate.long()
        remaining = batch.remaining.long()
        states = self.readout(pooled + prefix)
        logits = self.policy(states)
        value = self.progress(torch.cat((states, prefix), -1)).squeeze(-1)
        gate = self.halt(torch.cat((pooled, prefix), -1)).squeeze(-1)
        log_probs = logits.log_softmax(-1)
        original = -log_probs.gather(1, token.clamp_min(0)[:, None]).squeeze(1)
        swapped = -log_probs.gather(1, alternate.clamp_min(0)[:, None]).squeeze(1)
        errors = torch.where(alternate == VALUE_ONLY, original, 0.5 * (original + swapped))
        observed = token != VALUE_ONLY
        count = observed.sum().clamp_min(1)
        action = (errors * observed).sum() / count
        ops = F.binary_cross_entropy_with_logits(self.remaining_ops(states), batch.suffix.float(),
                                                 reduction="none").mean(-1)
        ops = (ops * observed).sum() / count
        regression = (value.sigmoid() - batch.score).square().mean()
        depth_labels = torch.where(observed, remaining - 1, VALUE_ONLY)
        depth = F.cross_entropy(self.remaining_depth(states), depth_labels,
                                ignore_index=VALUE_ONLY, reduction="sum") / count
        stop = tick >= (remaining * 2 - 1).clamp(1, 8)
        act = F.binary_cross_entropy_with_logits(gate, stop.float())
        loss = action + 0.35 * ops + 0.15 * depth + 0.45 * regression + 0.15 * act
        if tick in (4, 8):
            next_logits = self.pred_S_next(spatial).reshape(-1, 8)
            examples = self.examples_mask(batch)
            eligible = ((observed[:, None] & examples)
                        & (remaining >= 2)[:, None] & (alternate == VALUE_ONLY)[:, None])
            next_cells = torch.where(eligible[..., None], batch.next_cells, 8)
            loss = loss + 0.15 * F.cross_entropy(
                next_logits, next_cells.flatten().long(), ignore_index=8, reduction="sum"
            ) / (next_cells != 8).sum().clamp_min(1)
        return loss

    def examples_mask(self, batch):
        """Per-(example, stored example) eligibility; a missing mask keeps all K=3."""
        if batch.example_mask is None:
            return torch.ones(batch.observations.shape[:2], dtype=torch.bool,
                              device=batch.observations.device)
        return batch.example_mask.bool()

    def stage_losses(self, batch, ticks, *, last_only=False):
        weights = {t: w for t, w in zip(SUPERVISION, LOSS_WEIGHTS) if t <= ticks}
        if last_only:
            weights = {ticks: 1.0}
        elif ticks not in weights:
            weights[ticks] = 0.1
        total = sum(weights.values())
        anchor, hist, down, up, valid, mask, prefix = self._inputs(
            batch.pairs(), batch.prefix.int(), batch.shape, batch.example_mask)
        spatial, z = anchor, self.initial.expand(*anchor.shape[:2], -1)
        z_bar = anchor.new_zeros((anchor.shape[0], self.width))
        for tick in range(1, ticks + 1):
            with torch.set_grad_enabled(tick in weights):
                spatial, z = self.refine(spatial, z, anchor, hist, down, up, valid, mask,
                                         consensus=z_bar)
                if tick in weights:
                    loss = self._stage_loss(batch, tick, spatial, masked_mean(z, mask), prefix)
                    spatial, z = spatial.detach(), z.detach()
                    yield loss * (weights[tick] / total)
                z_bar = masked_mean(z, mask)

    def training_loss(self, batch, ticks, *, last_only=False):
        return sum(self.stage_losses(batch, ticks, last_only=last_only))

    @contextmanager
    def adapt(self, examples, *, ticks=8):
        """Temporary last-stage gradients with exact parameter restoration."""
        if not examples:
            raise ValueError("hindsight adaptation requires executed transitions")
        start = perf_counter()
        parameters = tuple(self.parameters())
        with torch.no_grad():
            saved = tuple(p.detach().clone() for p in parameters)
        dataset = self.training_batch(examples)
        batches = tuple(TrainingBatch(*part) for part in zip(*(x.split(8) for x in dataset), strict=True))
        result = Adaptation(float("nan"))
        try:
            for i in range(ADAPT_STEPS):
                loss = self.training_loss(batches[i % len(batches)], ticks, last_only=True)
                gradients = torch.autograd.grad(loss, parameters, allow_unused=True)
                updates = [(p, g) for p, g in zip(parameters, gradients) if g is not None]
                with torch.no_grad():
                    weights, grads = zip(*updates)
                    torch._foreach_add_(weights, grads, alpha=-0.014)
            result.loss = float(loss.detach())
            result.milliseconds = (perf_counter() - start) * 1000
            yield result
        finally:
            with torch.no_grad():
                torch._foreach_copy_(parameters, saved)
                mismatches = torch.stack([(a != b).any() for a, b in zip(parameters, saved)])
                result.drift = float(mismatches.any())
                if result.drift:
                    raise RuntimeError("hindsight update failed to restore parameters")


class EMA:
    def __init__(self, model):
        self.model = deepcopy(model).eval()

    @torch.no_grad()
    def update(self, source):
        torch._foreach_lerp_(tuple(self.model.parameters()), tuple(source.parameters()), 0.005)


ATTENTION_WIDTH = 32
HEADS = 2
HEAD_DIM = ATTENTION_WIDTH // HEADS
FFN_HIDDEN = 160
PARAMETERS = 436_602

SourceStats = tuple[Tensor, Tensor, Tensor, Tensor]
TargetAttention = tuple[Tensor, Tensor, Tensor]


def _sdpa_backend(tensor: Tensor) -> SDPBackend:
    return SDPBackend.EFFICIENT_ATTENTION if tensor.is_cuda else SDPBackend.MATH


class CrossAttention(nn.Module):
    def __init__(self, baseline: Refinement, width: int):
        super().__init__()
        self.spatial_in = baseline.spatial_in
        self.spatial_out = baseline.spatial_out
        self.input_norm = baseline.input_norm
        self.context = baseline.context
        self.hypothesis = baseline.hypothesis
        self.raw_beta_s = baseline.raw_beta_s
        self.raw_beta_z = baseline.raw_beta_z
        self.channel_in = nn.Linear(width, FFN_HIDDEN)
        self.channel_out = nn.Linear(FFN_HIDDEN, width)
        self.query = nn.Linear(width, ATTENTION_WIDTH, bias=False)
        self.target_kv = nn.Linear(width, ATTENTION_WIDTH * 2, bias=False)
        self.cross_out = nn.Linear(ATTENTION_WIDTH, width, bias=False)

    def _heads(self, tokens: Tensor) -> Tensor:
        return tokens.reshape(-1, 36, HEADS, HEAD_DIM).transpose(1, 2)

    def static_target(self, target: Tensor, target_valid: Tensor) -> TargetAttention:
        key, value = self.target_kv(target.flatten(0, 1)).chunk(2, dim=-1)
        valid = target_valid.flatten(0, 1)
        first = torch.arange(36, device=target.device) == 0
        # A fully padded target has one zero key/value slot to keep SDPA finite.
        safe = valid | (~valid.any(-1, keepdim=True) & first)
        # The visible 36 columns retain the efficient kernel's aligned row stride.
        bias = target.new_zeros((safe.shape[0], 1, 1, 40))[..., :36]
        bias.masked_fill_(~safe[:, None, None, :], float("-inf"))
        return self._heads(key), self._heads(value), bias

    def forward(
        self, spatial: Tensor, z: Tensor, anchor: Tensor, histogram: Tensor,
        down: Tensor, up: Tensor, source_stats: SourceStats, target: TargetAttention,
        previous: Tensor,
    ) -> tuple[Tensor, Tensor]:
        valid, source_count, spatial_damping, z_damping = source_stats
        source = self.input_norm(spatial + anchor)
        query = self._heads(self.query(source.flatten(0, 1)))
        key, value, bias = target
        match = F.scaled_dot_product_attention(
            query, key, value, attn_mask=bias, dropout_p=0.0, is_causal=False,
        )
        aligned = match.transpose(1, 2).reshape(-1, ATTENTION_WIDTH)
        source = torch.addmm(source.flatten(0, 2), aligned, self.cross_out.weight.T)
        source = source.reshape_as(spatial) * valid
        bottleneck = F.gelu(torch.bmm(down, source.flatten(0, 1)), approximate="tanh")
        mixed = torch.bmm(up, bottleneck).reshape_as(spatial) + source + self.context(z)[:, :, None]
        candidate = self.channel_out(F.gelu(self.channel_in(mixed), approximate="tanh"))
        spatial = torch.lerp(spatial, candidate, spatial_damping) * valid
        pooled = spatial.sum(2) / source_count
        previous = previous[:, None].expand_as(z)
        candidate_z = self.hypothesis(torch.cat((z, pooled, histogram, previous), dim=-1))
        return spatial, torch.lerp(z, candidate_z, z_damping)


class CandidateLight(BaseLight):
    row_index: Tensor
    col_index: Tensor
    grid_sizes: Tensor
    color_index: Tensor

    def __init__(self, width: int = WIDTH):
        super().__init__(width)
        del self.rows, self.columns, self.local
        self.coordinates = nn.Linear(7, width, bias=False)
        self.refine = CrossAttention(self.refine, width)
        self.register_buffer("color_index", torch.arange(8), persistent=False)

    def _grid_geometry(self, grid: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        valid = grid != 8
        cells = valid.unflatten(-1, (6, 6))
        shape = torch.stack((cells.any(-1).sum(-1), cells.any(-2).sum(-1)), -1)
        max_row, max_col = (shape.unsqueeze(-1) - 1).clamp_min(0).unbind(-2)
        rows, cols = self.row_index, self.col_index
        scale_row, scale_col = max_row.clamp_min(1), max_col.clamp_min(1)
        border = (rows == 0) | (cols == 0) | (rows == max_row) | (cols == max_col)
        coordinates = torch.stack((
            rows / scale_row, cols / scale_col, (max_row - rows) / scale_row,
            (max_col - cols) / scale_col, border.float(), valid.float(),
        ), -1)
        return valid, shape, coordinates

    @staticmethod
    def _source_features(
        current: Tensor, target: Tensor, src_valid: Tensor, tgt_valid: Tensor, src_coords: Tensor,
    ) -> Tensor:
        cell_equal = (current == target) & src_valid & tgt_valid
        return torch.cat((src_coords, cell_equal[..., None].to(src_coords.dtype)), dim=-1)

    def cell_features(self, pairs: Tensor, *, geometry=None) -> Tensor:
        """Return seven source coordinates for each cell, including validity and equality."""
        current, target = pairs.unbind(-2)
        src_valid, _, src_coords = self._grid_geometry(current)
        features = self._source_features(current, target, src_valid, target != 8, src_coords)
        return features * src_valid[..., None]

    def _encode_streams(self, pairs: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        current, target = pairs.unbind(-2)
        src_valid, src_shape, src_coords = self._grid_geometry(current)
        tgt_valid, _, tgt_coords = self._grid_geometry(target)
        src_colors = (current[..., None] == self.color_index).float()
        tgt_colors = (target[..., None] == self.color_index).float()
        src_features = self._source_features(current, target, src_valid, tgt_valid, src_coords)
        source = (self.colors_cur(src_colors) + self.coordinates(src_features)) * src_valid[..., None]
        target = (self.colors_tgt(tgt_colors) + self.coordinates(F.pad(tgt_coords, (0, 1))))
        target = target * tgt_valid[..., None]
        counts = (tgt_colors - src_colors).sum(-2) / src_valid.sum(-1, keepdim=True).clamp_min(1)
        histogram = self.histogram(torch.cat((counts, src_shape.float() / 6), -1))
        return source, target, src_valid, tgt_valid, src_shape, histogram

    def encode(self, pairs: Tensor, *, geometry=None) -> tuple[Tensor, Tensor, Tensor]:
        """Return source tokens, source validity and the separate histogram summary."""
        source, _, src_valid, _, _, histogram = self._encode_streams(pairs)
        return source, src_valid, histogram

    def _inputs(
        self, pairs: Tensor, prefixes: Tensor | None, shape: Tensor | None = None,
        example_mask: Tensor | None = None,
    ):
        source, target, src_valid, tgt_valid, src_shape, histogram = self._encode_streams(pairs)
        selector = (src_shape[..., 0].clamp(4, 6)[..., None] == self.grid_sizes).float().flatten(0, 1)
        down = (selector @ self.refine.spatial_in.flatten(1)).reshape(-1, SPATIAL_RANK, 36)
        up = (selector @ self.refine.spatial_out.flatten(1)).reshape(-1, 36, SPATIAL_RANK)
        weights = (src_valid.any(-1, keepdim=True) & tgt_valid.any(-1, keepdim=True)).float()
        if example_mask is not None:
            weights = weights * example_mask[..., None].to(weights.dtype)
        prefix = (self.prefix_projection(self.prefix(prefixes).flatten(1)) if prefixes is not None
                  else source.new_zeros((source.shape[0], self.width)))
        valid = src_valid[..., None].float()
        stats = (valid, valid.sum(2).clamp_min(1), 0.5 * self.refine.raw_beta_s.sigmoid(),
                 0.5 * self.refine.raw_beta_z.sigmoid())
        return source, histogram, down, up, stats, weights, prefix, self.refine.static_target(target, tgt_valid)

    def _recurrence(
        self, pairs: Tensor, ticks: int, prefixes: Tensor | None = None, *,
        example_mask: Tensor | None = None,
    ) -> Iterator[tuple[int, Tensor, Tensor, Tensor]]:
        if not 1 <= ticks <= 8 or not 1 <= pairs.shape[1] <= 8:
            raise ValueError("expected 1 to 8 recursive ticks and examples")
        anchor, hist, down, up, stats, weights, _, target = self._inputs(
            pairs, prefixes, example_mask=example_mask,
        )
        spatial, z = anchor, self.initial.expand(*anchor.shape[:2], -1)
        z_bar = anchor.new_zeros((anchor.shape[0], self.width))
        weights_count = weights.sum(dim=1).clamp_min(1)
        with sdpa_kernel(_sdpa_backend(anchor)):
            for tick in range(1, ticks + 1):
                spatial, z = self.refine(spatial, z, anchor, hist, down, up, stats, target, z_bar)
                z_bar = (z * weights).sum(dim=1) / weights_count
                yield tick, spatial, z, z_bar

    def stage_losses(self, batch: TrainingBatch, ticks: int, *, last_only: bool = False) -> Iterator[Tensor]:
        weights = {tick: weight for tick, weight in zip(SUPERVISION, LOSS_WEIGHTS) if tick <= ticks}
        if last_only:
            weights = {ticks: 1.0}
        elif ticks not in weights:
            weights[ticks] = 0.1
        total = sum(weights.values())
        anchor, hist, down, up, stats, eligible, prefix, target = self._inputs(
            batch.pairs(), batch.prefix.int(), example_mask=batch.example_mask,
        )
        spatial, z = anchor, self.initial.expand(*anchor.shape[:2], -1)
        z_bar = anchor.new_zeros((anchor.shape[0], self.width))
        weights_count = eligible.sum(dim=1).clamp_min(1)
        with sdpa_kernel(_sdpa_backend(anchor)):
            for tick in range(1, ticks + 1):
                with torch.set_grad_enabled(tick in weights):
                    spatial, z = self.refine(spatial, z, anchor, hist, down, up, stats, target, z_bar)
                    if tick in weights:
                        pooled = (z * eligible).sum(dim=1) / weights_count
                        loss = self._stage_loss(batch, tick, spatial, pooled, prefix)
                        spatial, z = spatial.detach(), z.detach()
                        yield loss * (weights[tick] / total)
                    z_bar = (z * eligible).sum(dim=1) / weights_count


def _expanded_head(head: nn.Linear, size: int) -> nn.Linear:
    expanded = nn.Linear(head.in_features, size)
    with torch.no_grad():
        expanded.weight[:ATOM_COUNT].copy_(head.weight)
        expanded.bias[:ATOM_COUNT].copy_(head.bias)
    return expanded


class Light(CandidateLight):
    def __init__(self, library: Library):
        super().__init__()
        self.library = library
        if library.definitions:
            embedding = nn.Embedding(library.size + 1, self.prefix.embedding_dim, padding_idx=library.size)
            with torch.no_grad():
                embedding.weight[:ATOM_COUNT].copy_(self.prefix.weight[:ATOM_COUNT])
                embedding.weight[library.size].copy_(self.prefix.weight[ATOM_COUNT])
            self.prefix = embedding
            self.policy = _expanded_head(self.policy, library.size)
            self.remaining_ops = _expanded_head(self.remaining_ops, library.size)

    def prefix_tensor(self, prefixes: Iterable[Iterable[int]]) -> Tensor:
        """Pack encoded prefixes and pad with the separate action-vocabulary sentinel."""
        rows = []
        for prefix in prefixes:
            actions = tuple(prefix)
            if len(self.library.expand(actions)) > MAX_DEPTH:
                raise ValueError("encoded prefix exceeds four primitive steps")
            rows.append((*actions, *((self.library.size,) * (MAX_DEPTH - len(actions)))))
        return torch.tensor(rows, dtype=torch.long, device=self.device).reshape(-1, MAX_DEPTH)

    @torch.no_grad()
    def guided_rank(
        self, contexts: Sequence[Any], prefixes: Iterable[Iterable[int]], ticks: int,
        adaptive: bool, *, auxiliary: bool = False,
    ) -> tuple:
        prefix = self.prefix_tensor(prefixes)
        states, _ = self(pack(contexts, self.device), ticks, prefix, adaptive=adaptive)
        policy, value = self.scores(states[-1], prefix)
        depth = self.remaining_depth(states[-1]).softmax(-1)
        expectation = (depth * torch.arange(1, MAX_DEPTH + 1, device=self.device)).sum(-1)
        result = policy.log_softmax(-1).tolist(), value.sigmoid().tolist(), expectation.tolist(), len(states)
        return (*result, self.remaining_ops(states[-1]).sigmoid().tolist()) if auxiliary else result

    def training_batch(self, examples: Iterable[Transition]) -> TrainingBatch:
        context, prefix, token, score, remaining, suffix, alternate, next_grids = zip(*examples, strict=True)
        labels = [[int(action in actions) for action in range(self.library.size)] for actions in suffix]
        pairs, next_cells = pack(context, self.device, next_grids=next_grids)
        _, shape = self._geometry(pairs, None)
        current, target = pairs.unbind(-2)
        return TrainingBatch(
            current | (target << 4), next_cells, shape.to(torch.uint8),
            self.prefix_tensor(prefix).to(torch.int16),
            torch.tensor(token, dtype=torch.int16, device=self.device),
            torch.tensor(score, dtype=torch.float32, device=self.device),
            torch.tensor(remaining, dtype=torch.uint8, device=self.device),
            torch.tensor(labels, dtype=torch.uint8, device=self.device),
            torch.tensor(alternate, dtype=torch.int16, device=self.device),
            torch.ones((len(token), pairs.shape[1]), dtype=torch.uint8, device=self.device),
        )
