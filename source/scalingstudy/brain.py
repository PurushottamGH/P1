"""v3.1 port of the v3.0 [0, pi] 3D-RoPE looped cross-attention brain.

Adds a Bag-of-Remaining-Ops head (58 primitives, BCE weight 0.35) and a
Remaining-Depth/Progress value head (smooth-L1 weight 0.25) reading the same
final looped consensus state as the policy head. version3/brain.py is untouched.
"""

from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
import gc
from hashlib import sha256
import math
import os
from random import Random

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from version3.dsl import Example, MAX_DEPTH, MAX_SIDE, PRIMITIVES, object_count, validate_grid


MAX_VOCAB = len(PRIMITIVES) + 20


@dataclass(frozen=True)
class BrainConfig:
    width: int = 160
    num_heads: int = 4
    head_dim: int = 20
    ffn_dim: int = 320
    batch_size: int = 40
    updates: int = 1700
    ticks: int = 4
    ema_rate: float = 0.005
    lr: float = 2.4e-3
    min_lr: float = 1.0e-4
    weight_decay: float = 1e-4

    def __post_init__(self):
        if self.head_dim < 6 or self.head_dim % 2:
            raise ValueError("head_dim must be even and >= 6 for 3D RoPE")
        if min(self.width, self.num_heads, self.head_dim, self.ffn_dim,
               self.batch_size, self.updates, self.ticks) < 1:
            raise ValueError("model dimensions and counts must be positive")
        if not 0.0 < self.ema_rate <= 1.0 or self.lr <= 0.0 or self.min_lr <= 0.0 or self.weight_decay < 0.0:
            raise ValueError("invalid optimizer hyperparameters")

    @property
    def attn_dim(self) -> int:
        return self.num_heads * self.head_dim


@dataclass(frozen=True)
class PackedPairs:
    source_colors: Tensor
    source_features: Tensor
    source_coords: Tensor
    source_valid: Tensor
    source_shape: Tensor
    target_colors: Tensor
    target_features: Tensor
    target_coords: Tensor
    target_valid: Tensor
    target_shape: Tensor
    example_valid: Tensor
    summary: Tensor


@dataclass(frozen=True)
class RankBatch:
    log_policy: Tensor
    value: Tensor
    expected_remaining: Tensor
    remaining_ops: Tensor
    bag_ops: Tensor
    progress: Tensor


@dataclass(frozen=True)
class Transition:
    examples: tuple[Example, ...]
    action: int
    remaining: int
    quality: float
    suffix: tuple[int, ...]


@dataclass(frozen=True)
class TrainingBatch:
    pairs: PackedPairs
    actions: Tensor
    remaining: Tensor
    quality: Tensor
    suffix: Tensor
    bag_targets: Tensor
    progress_targets: Tensor


@dataclass(frozen=True)
class AdaptationReceipt:
    updates: int
    permanent_drift: float
    base_sha256: str


def configure_numerics():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if os.environ["CUBLAS_WORKSPACE_CONFIG"] != ":4096:8":
        raise RuntimeError("V3 requires CUBLAS_WORKSPACE_CONFIG=:4096:8")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)


@lru_cache(maxsize=900)
def _geometry(height, width):
    y, x = np.indices((height, width), dtype=np.float32).reshape(2, -1)
    features = np.stack((y / height, x / width, (height - 1 - y) / height, (width - 1 - x) / width,
                         np.full_like(y, math.log(height / max(1, width))), np.full_like(x, 1.0 if height == width else 0.0), np.ones_like(y)),
                        axis=-1)
    yn = (y / max(1, height - 1)) * math.pi
    xn = (x / max(1, width - 1)) * math.pi
    return features, np.stack((yn, xn), axis=-1)


@lru_cache(maxsize=65536)
def _grid_data(grid):
    colors = np.asarray(grid, dtype=np.int64).reshape(-1)
    histogram = np.bincount(colors, minlength=10).astype(np.float32) / colors.size
    return colors, histogram, object_count(grid)


def _stream(tasks, b, k, side, device, max_cells=None):
    cells = max(len(pair[side]) * len(pair[side][0]) for task in tasks for pair in task)
    if max_cells is not None:
        if max_cells < cells:
            raise ValueError("pad_to smaller than batch grid cell count")
        cells = max_cells
    colors = np.zeros((b, k, cells), dtype=np.int64)
    features = np.zeros((b, k, cells, 7), dtype=np.float32)
    coords = np.zeros((b, k, cells, 3), dtype=np.float32)
    valid = np.zeros((b, k, cells), dtype=np.bool_)
    sizes = np.zeros((b, k, 2), dtype=np.int64)
    summaries = np.zeros((b, k, 11), dtype=np.float32)
    for i, task in enumerate(tasks):
        for j, pair in enumerate(task):
            grid = pair[side]
            height, width = len(grid), len(grid[0])
            n = height * width
            row, histogram, objects = _grid_data(grid)
            boundary, xy = _geometry(height, width)
            colors[i, j, :n] = row
            features[i, j, :n] = boundary
            coords[i, j, :n, :2] = xy
            coords[i, j, :n, 2] = side * math.pi
            valid[i, j, :n] = True
            sizes[i, j] = height, width
            summaries[i, j, :10] = histogram
            summaries[i, j, 10] = float(objects)
    tensors = tuple(torch.from_numpy(a).to(device) for a in (colors, features, coords, valid, sizes))
    return tensors, sizes, summaries


def pack_pairs(contexts, device, *, pad_to: tuple[int, int] | None = None) -> PackedPairs:
    tasks = tuple(tuple((validate_grid(source), validate_grid(target)) for source, target in context)
                  for context in contexts)
    if not tasks or any(not task for task in tasks):
        raise ValueError("each packed task needs at least one source/target pair")
    b, k = len(tasks), max(map(len, tasks))
    s_cap = None if pad_to is None else pad_to[0]
    t_cap = None if pad_to is None else pad_to[1]
    source, shapes_s, stats_s = _stream(tasks, b, k, 0, device, s_cap)
    target, shapes_t, stats_t = _stream(tasks, b, k, 1, device, t_cap)
    hs = shapes_s[..., 0].astype(np.float64)
    ws = shapes_s[..., 1].astype(np.float64)
    ht = shapes_t[..., 0].astype(np.float64)
    wt = shapes_t[..., 1].astype(np.float64)
    hist_s = stats_s[..., :10].astype(np.float64)
    hist_t = stats_t[..., :10].astype(np.float64)
    obj_s = stats_s[..., 10].astype(np.float64)
    obj_t = stats_t[..., 10].astype(np.float64)
    relative = np.stack(
        (
            np.log(ht / hs),
            np.log(wt / ws),
            np.log(hs / ws),
            np.log(ht / wt),
            np.log((ht * wt) / (hs * ws)),
            ((hs == ht) & (ws == wt)).astype(np.float64),
            np.abs(hist_t - hist_s).sum(axis=-1),
            1.0 - hist_s[..., 0],
            1.0 - hist_t[..., 0],
            (obj_t - obj_s) / np.maximum(1.0, obj_s),
        ),
        axis=-1,
    )
    summary = relative.astype(np.float32)
    examples = np.arange(k)[None, :] < np.asarray([len(task) for task in tasks])[:, None]
    return PackedPairs(*source, *target, torch.from_numpy(examples).to(device), torch.from_numpy(summary).to(device))


def _pool(features, mask, dim):
    weights = mask.unsqueeze(-1).to(torch.float32)
    return (features * weights).sum(dim=dim) / weights.sum(dim=dim).clamp_min(1)


def _rotary_table(coords, pairs):
    inverse = 10.0 ** (-torch.arange(pairs, device=coords.device, dtype=torch.float32) / pairs)
    phase = (coords[..., :3].unsqueeze(-1) * inverse).flatten(-2)
    return phase.cos().unsqueeze(1), phase.sin().unsqueeze(1)


def _rotate(heads, table):
    cos, sin = table
    rotary_dim = cos.shape[-1] * 2
    rotated = heads[..., :rotary_dim]
    x1 = rotated[..., 0::2]
    x2 = rotated[..., 1::2]
    out = torch.stack((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1).flatten(-2)
    if rotary_dim == heads.shape[-1]:
        return out
    return torch.cat((out, heads[..., rotary_dim:]), dim=-1)


def _key_bias(mask):
    # Keep each key-mask row aligned even when a real grid has an odd cell count.
    length = mask.shape[-1]
    aligned = (length + 7) // 8 * 8
    bias = torch.zeros((mask.shape[0], aligned), device=mask.device, dtype=torch.float32)[:, :length]
    bias.masked_fill_(~mask, float("-inf"))
    # Empty examples only exist in padding. Give their attention a dummy key.
    bias[:, 0].masked_fill_(~mask.any(-1), 0)
    return bias[:, None, None, :]


class Light(nn.Module):
    def __init__(self, config: BrainConfig, vocab_size: int = MAX_VOCAB):
        super().__init__()
        if not len(PRIMITIVES) <= vocab_size <= MAX_VOCAB:
            raise ValueError("invalid trained library vocabulary size")
        self.config = config
        self.vocab_size = vocab_size
        width = config.width
        attn_dim = config.attn_dim
        self.color = nn.Embedding(10, width)
        self.cell = nn.Linear(7, width)
        self.cross_q = nn.Linear(width, attn_dim)
        self.cross_k = nn.Linear(width, attn_dim)
        self.cross_v = nn.Linear(width, attn_dim)
        self.cross_out = nn.Linear(attn_dim, width)
        self.self_q = nn.Linear(width, attn_dim)
        self.self_k = nn.Linear(width, attn_dim)
        self.self_v = nn.Linear(width, attn_dim)
        self.self_out = nn.Linear(attn_dim, width)
        self.ffn = nn.Sequential(nn.Linear(width, config.ffn_dim), nn.GELU(), nn.Linear(config.ffn_dim, width))
        self.norm_cross = nn.LayerNorm(width)
        self.norm_self = nn.LayerNorm(width)
        self.norm_ffn = nn.LayerNorm(width)
        self.norm_out = nn.LayerNorm(width)
        self.hypothesis = nn.Linear(width + 10, width)
        self.recur_z = nn.Linear(width, width)
        self.recur_consensus = nn.Linear(width, width)
        self.policy = nn.Linear(width, MAX_VOCAB)
        self.value = nn.Linear(width, 1)
        self.expected = nn.Linear(width, 1)
        self.remaining = nn.Linear(width, MAX_VOCAB)
        self.bag_ops = nn.Linear(width, len(PRIMITIVES))
        self.progress_head = nn.Linear(width, 1)
        self.float()

    @property
    def device(self):
        return self.color.weight.device

    def _heads(self, features):
        n, length, _ = features.shape
        return features.reshape(n, length, self.config.num_heads, self.config.head_dim).transpose(1, 2)

    def _attend(self, q, k, v, bias):
        if os.environ.get("P1_SDPA_MATH"):
            backend = SDPBackend.MATH
        else:
            backend = SDPBackend.EFFICIENT_ATTENTION if q.is_cuda else SDPBackend.MATH
        with sdpa_kernel(backend):
            result = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        return result.transpose(1, 2).reshape(q.shape[0], q.shape[2], self.config.attn_dim)

    def forward(self, pairs: PackedPairs, ticks=None, *, consensus=True) -> RankBatch:
        if self.color.weight.dtype != torch.float32 or torch.is_autocast_enabled(self.device.type):
            raise RuntimeError("V3 attention requires FP32 without autocast")
        ticks = self.config.ticks if ticks is None else ticks
        if not 1 <= ticks <= self.config.ticks:
            raise ValueError("invalid tick count")
        b, k, _ = pairs.source_colors.shape

        def flat(tensor):
            return tensor.flatten(0, 1)

        source_mask = flat(pairs.source_valid)
        target_mask = flat(pairs.target_valid)
        source_gate = source_mask.unsqueeze(-1).to(torch.float32)
        target_gate = target_mask.unsqueeze(-1).to(torch.float32)
        source_denom = source_mask.sum(dim=1, keepdim=True).clamp_min(1).to(torch.float32)
        source = (F.one_hot(flat(pairs.source_colors), 10).to(torch.float32) @ self.color.weight
                  + self.cell(flat(pairs.source_features))) * source_gate
        target = (F.one_hot(flat(pairs.target_colors), 10).to(torch.float32) @ self.color.weight
                  + self.cell(flat(pairs.target_features))) * target_gate
        source_rotary = _rotary_table(flat(pairs.source_coords), 1)
        target_rotary = _rotary_table(flat(pairs.target_coords), 1)
        target_key = _rotate(self._heads(self.cross_k(target)), target_rotary)
        target_value = self._heads(self.cross_v(target))
        source_bias, target_bias = _key_bias(source_mask), _key_bias(target_mask)
        z_bar = torch.zeros((b, k, self.config.width), device=source.device, dtype=torch.float32)
        summary_flat = flat(pairs.summary)
        for tick in range(ticks):
            query = _rotate(self._heads(self.cross_q(source)), source_rotary)
            cross = self._attend(query, target_key, target_value, target_bias)
            source = self.norm_cross(source + self.cross_out(cross))
            # The third source axis is zero for both Q and K, leaving 2D y/x rotations.
            query = _rotate(self._heads(self.self_q(source)), source_rotary)
            key = _rotate(self._heads(self.self_k(source)), source_rotary)
            intra = self._attend(query, key, self._heads(self.self_v(source)), source_bias)
            source = self.norm_self(source + self.self_out(intra))
            source = self.norm_ffn(source + self.ffn(source)) * source_gate
            pooled = source.sum(dim=1) / source_denom
            z = self.hypothesis(torch.cat((pooled, summary_flat), dim=-1)).reshape(b, k, -1)
            broadcast = self.recur_z(z) + self.recur_consensus(z_bar)
            source = (source + flat(broadcast).unsqueeze(1)) * source_gate
            if consensus and tick + 1 < ticks:
                z_bar = _pool(z, pairs.example_valid, 1).unsqueeze(1).expand_as(z)
        pooled = (self.norm_out(source) * source_gate).sum(dim=1) / source_denom
        pooled = pooled.reshape(b, k, -1)
        state = _pool(pooled, pairs.example_valid, 1)
        return RankBatch(self.policy(state)[:, :self.vocab_size].log_softmax(-1),
                         self.value(state).squeeze(-1).sigmoid(),
                         self.expected(state).squeeze(-1).sigmoid() * MAX_DEPTH,
                         self.remaining(state)[:, :self.vocab_size].sigmoid(),
                         self.bag_ops(state),
                         self.progress_head(state).squeeze(-1).sigmoid())

    @torch.no_grad()
    def guided_rank(self, contexts, *, consensus=True):
        return self(pack_pairs(contexts, self.device), consensus=consensus)

    def training_batch(self, transitions, *, pad_to: tuple[int, int] | None = None) -> TrainingBatch:
        rows = tuple(transitions)
        device = self.device
        labels = torch.zeros((len(rows), self.vocab_size), dtype=torch.float32)
        for i, row in enumerate(rows):
            labels[i, list(row.suffix)] = 1.0
        bag, progress = _bag_and_progress(rows)
        return TrainingBatch(pack_pairs((row.examples for row in rows), device, pad_to=pad_to),
                             torch.tensor([row.action for row in rows], device=device),
                             torch.tensor([row.remaining for row in rows], device=device, dtype=torch.float32),
                             torch.tensor([row.quality for row in rows], device=device, dtype=torch.float32),
                             labels.to(device), bag.to(device), progress.to(device))

    def training_loss(self, batch: TrainingBatch, *, consensus=True) -> Tensor:
        result = self(batch.pairs, consensus=consensus)
        policy = -(F.one_hot(batch.actions, self.vocab_size).to(torch.float32) * result.log_policy).sum(-1)
        depth_loss = F.mse_loss(result.expected_remaining / MAX_DEPTH, batch.remaining / MAX_DEPTH)
        return ((0.25 + 0.75 * batch.quality) * policy).mean() + F.mse_loss(result.value, batch.quality) + depth_loss + (
            0.2 * F.binary_cross_entropy(result.remaining_ops, batch.suffix)
        ) + 0.35 * F.binary_cross_entropy_with_logits(result.bag_ops, batch.bag_targets) + (
            0.25 * F.smooth_l1_loss(result.progress, batch.progress_targets)
        )

    def adapt(self, transitions, *, seed, updates=14, consensus=True):
        rows = tuple(transitions)
        if updates not in (0, 14) or updates and not rows:
            raise ValueError("task adaptation requires rollout examples and 14 or zero updates")
        before = weights_sha256(self)
        adapted = deepcopy(self)
        if updates:
            rng = Random(seed)
            adapt_batch = min(self.config.batch_size, 16)
            for name, param in adapted.named_parameters():
                param.requires_grad_(not name.startswith("rel_"))
            optimizer = torch.optim.AdamW(
                [p for p in adapted.parameters() if p.requires_grad], lr=1.2e-3
            )
            adapted.train()
            for _ in range(updates):
                batch = adapted.training_batch(rng.choices(rows, k=adapt_batch))
                optimizer.zero_grad(set_to_none=False)
                loss = adapted.training_loss(batch, consensus=consensus)
                loss.backward()
                nn.utils.clip_grad_norm_(adapted.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
        adapted.eval()
        if weights_sha256(self) != before:
            raise RuntimeError("task-local adaptation changed the frozen base")
        return adapted, AdaptationReceipt(updates, 0.0, before)


def _bucket_cap(cells: int) -> int:
    for cap in (36, 64, 100, 144):
        if cells <= cap:
            return cap
    return ((cells + 63) // 64) * 64


def _bag_and_progress(rows):
    """Bag-of-remaining-primitives multi-hot targets + progress targets.

    Macro tokens in a suffix (>= len(PRIMITIVES)) have no primitive identity
    inside the brain module, so they contribute no bag entries; primitive
    tokens contribute themselves.
    """
    bag = torch.zeros((len(rows), len(PRIMITIVES)), dtype=torch.float32)
    for i, row in enumerate(rows):
        for tok in row.suffix:
            if tok < len(PRIMITIVES):
                bag[i, tok] = 1.0
    progress = torch.tensor(
        [max(0.0, min(1.0, 1.0 - row.remaining / MAX_DEPTH)) for row in rows],
        dtype=torch.float32,
    )
    return bag, progress


def _prepare_bucket(rows: list[Transition], pad_to: tuple[int, int], vocab_size: int):
    unique_ex: dict[tuple[Example, ...], int] = {}
    ex_indices = []
    for row in rows:
        idx = unique_ex.get(row.examples)
        if idx is None:
            idx = len(unique_ex)
            unique_ex[row.examples] = idx
        ex_indices.append(idx)
    packed_ex = pack_pairs(unique_ex.keys(), torch.device("cpu"), pad_to=pad_to)
    labels = torch.zeros((len(rows), vocab_size), dtype=torch.float32)
    for i, row in enumerate(rows):
        labels[i, list(row.suffix)] = 1.0
    bag, progress = _bag_and_progress(rows)
    return (
        packed_ex,
        torch.tensor(ex_indices, dtype=torch.long),
        torch.tensor([row.action for row in rows], dtype=torch.long),
        torch.tensor([row.remaining for row in rows], dtype=torch.float32),
        torch.tensor([row.quality for row in rows], dtype=torch.float32),
        labels,
        bag,
        progress,
    )


def _gather_batch(bucket_data, sample_idx: Tensor, dst: TrainingBatch | None, device: torch.device) -> TrainingBatch:
    packed_ex, ex_indices, actions, remaining, quality, labels, bag, progress = bucket_data
    ex_idx = ex_indices[sample_idx]
    fields = ("source_colors", "source_features", "source_coords", "source_valid", "source_shape",
              "target_colors", "target_features", "target_coords", "target_valid", "target_shape",
              "example_valid", "summary")
    if dst is None:
        pairs = PackedPairs(*(getattr(packed_ex, f)[ex_idx].to(device) for f in fields))
        return TrainingBatch(pairs, actions[sample_idx].to(device), remaining[sample_idx].to(device),
                             quality[sample_idx].to(device), labels[sample_idx].to(device),
                             bag[sample_idx].to(device), progress[sample_idx].to(device))
    for f in fields:
        getattr(dst.pairs, f).copy_(getattr(packed_ex, f)[ex_idx], non_blocking=True)
    dst.actions.copy_(actions[sample_idx], non_blocking=True)
    dst.remaining.copy_(remaining[sample_idx], non_blocking=True)
    dst.quality.copy_(quality[sample_idx], non_blocking=True)
    dst.suffix.copy_(labels[sample_idx], non_blocking=True)
    dst.bag_targets.copy_(bag[sample_idx], non_blocking=True)
    dst.progress_targets.copy_(progress[sample_idx], non_blocking=True)
    return dst


def train_model(
    transitions,
    *,
    config: BrainConfig | None = None,
    seed: int = 21,
    device: str | torch.device = "cuda",
    vocab_size: int = MAX_VOCAB,
    use_cuda_graph: bool = True,
    steps: int | None = None,
) -> tuple[Light, dict]:
    """Train Light with cosine LR, EMA 0.005, size-bucketed dynamic padding, and CUDA Graphs."""
    cfg = config or BrainConfig()
    rows = tuple(transitions)
    if not rows:
        raise ValueError("training requires at least one transition")
    total_steps = cfg.updates if steps is None else steps
    dev = torch.device(device)
    with torch.random.fork_rng(devices=[dev.index or 0] if dev.type == "cuda" else []):
        torch.manual_seed(seed)
        if dev.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        model = Light(cfg, vocab_size=vocab_size).to(dev)
    ema = deepcopy(model).eval()
    ema_params = tuple(p for p in ema.parameters())
    online_params = tuple(p for p in model.parameters())
    lr_tensor = torch.tensor(cfg.lr, device=dev, dtype=torch.float32) if (
        use_cuda_graph and dev.type == "cuda"
    ) else None
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr_tensor if lr_tensor is not None else cfg.lr,
        weight_decay=cfg.weight_decay,
        capturable=(lr_tensor is not None),
    )
    raw_buckets: dict[tuple[int, int, int], list[Transition]] = {}
    for row in rows:
        k_len = len(row.examples)
        s_max = max(len(s) * len(s[0]) for s, _ in row.examples)
        t_max = max(len(t) * len(t[0]) for _, t in row.examples)
        m_cap = _bucket_cap(max(s_max, t_max))
        # Only capture CUDA graphs for compact <=144 buckets; larger expanded targets run eager microbatches.
        key = (k_len, m_cap, m_cap) if m_cap <= 144 else (k_len, -1, -1)
        raw_buckets.setdefault(key, []).append(row)
    keys = list(raw_buckets.keys())
    weights = [len(raw_buckets[k]) for k in keys]
    graph_keys = [k for k in keys if k[1] > 0]
    max_graph_cap = max((k[1] for k in graph_keys), default=0)
    buckets = {
        k: (_prepare_bucket(raw_buckets[k], (k[1], k[2]), vocab_size) if k[1] > 0 else raw_buckets[k])
        for k in keys
    }
    rng = Random(seed)
    graphs: dict[tuple[int, int, int], tuple[torch.cuda.CUDAGraph, TrainingBatch, Tensor]] = {}
    graph_pool = torch.cuda.graph_pool_handle() if (lr_tensor is not None and graph_keys) else None
    capture_stream = torch.cuda.Stream(device=dev) if lr_tensor is not None else None
    model.train()
    last_loss_tensor = None
    graph = static_batch = static_loss = None
    warmup_steps = min(120, total_steps // 10)
    for step in range(total_steps):
        if warmup_steps > 0 and step < warmup_steps:
            lr = cfg.min_lr + (cfg.lr - cfg.min_lr) * ((step + 1) / warmup_steps)
        else:
            progress = (step - warmup_steps) / max(1, total_steps - 1 - warmup_steps)
            lr = cfg.min_lr + 0.5 * (cfg.lr - cfg.min_lr) * (1.0 + math.cos(math.pi * progress))
        key = rng.choices(keys, weights=weights, k=1)[0]
        bdata = buckets[key]
        can_capture = (
            key[1] == max_graph_cap
            or any(gk[1] == max_graph_cap for gk in graphs)
        )
        if lr_tensor is not None and key[1] > 0 and (key in graphs or can_capture):
            n_rows = len(bdata[2])
            sample_idx = torch.tensor(rng.choices(range(n_rows), k=cfg.batch_size), dtype=torch.long)
            lr_tensor.fill_(lr)
            if key in graphs:
                graph, static_batch, static_loss = graphs[key]
                _gather_batch(bdata, sample_idx, static_batch, dev)
                graph.replay()
                last_loss_tensor = static_loss
                continue
            static_batch = _gather_batch(bdata, sample_idx, None, dev)
            capture_stream.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(capture_stream):
                optimizer.zero_grad(set_to_none=False)
                static_loss = model.training_loss(static_batch)
                static_loss.backward()
                nn.utils.clip_grad_norm_(online_params, 1.0, error_if_nonfinite=False)
                optimizer.step()
                with torch.no_grad():
                    torch._foreach_lerp_(ema_params, online_params, cfg.ema_rate)
            torch.cuda.current_stream(dev).wait_stream(capture_stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=graph_pool, stream=capture_stream):
                optimizer.zero_grad(set_to_none=False)
                static_loss = model.training_loss(static_batch)
                static_loss.backward()
                nn.utils.clip_grad_norm_(online_params, 1.0, error_if_nonfinite=False)
                optimizer.step()
                with torch.no_grad():
                    torch._foreach_lerp_(ema_params, online_params, cfg.ema_rate)
            graph.replay()
            graphs[key] = (graph, static_batch, static_loss)
            last_loss_tensor = static_loss
        else:
            if lr_tensor is not None:
                lr_tensor.fill_(lr)
            else:
                for group in optimizer.param_groups:
                    group["lr"] = lr
            if key[1] > 0:
                n_rows = len(bdata[2])
                sample_idx = torch.tensor(rng.choices(range(n_rows), k=cfg.batch_size), dtype=torch.long)
                batches = (_gather_batch(bdata, sample_idx, None, dev),)
            else:
                sample = rng.choices(bdata, k=cfg.batch_size)
                step_mb = 16
                batches = tuple(
                    model.training_batch(sample[i:i + step_mb])
                    for i in range(0, len(sample), step_mb)
                )
            if capture_stream is not None:
                capture_stream.wait_stream(torch.cuda.current_stream(dev))
                with torch.cuda.stream(capture_stream):
                    optimizer.zero_grad(set_to_none=False)
                    total_loss_val = 0.0
                    scale = 1.0 / len(batches)
                    for mb in batches:
                        loss = model.training_loss(mb) * scale
                        loss.backward()
                        total_loss_val += float(loss.item())
                    nn.utils.clip_grad_norm_(online_params, 1.0, error_if_nonfinite=True)
                    optimizer.step()
                    with torch.no_grad():
                        torch._foreach_lerp_(ema_params, online_params, cfg.ema_rate)
                torch.cuda.current_stream(dev).wait_stream(capture_stream)
            else:
                optimizer.zero_grad(set_to_none=False)
                total_loss_val = 0.0
                scale = 1.0 / len(batches)
                for mb in batches:
                    loss = model.training_loss(mb) * scale
                    loss.backward()
                    total_loss_val += float(loss.item())
                nn.utils.clip_grad_norm_(online_params, 1.0, error_if_nonfinite=True)
                optimizer.step()
                with torch.no_grad():
                    torch._foreach_lerp_(ema_params, online_params, cfg.ema_rate)
            last_loss_tensor = torch.tensor(total_loss_val, device=dev)
    last_loss = float(last_loss_tensor.item())
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        graphs.clear()
        del graph, static_batch, static_loss, graph_pool, optimizer, model, lr_tensor, last_loss_tensor
        gc.collect()
        torch.cuda.empty_cache()
    ema.eval()
    return ema, {"steps": total_steps, "last_loss": last_loss, "cuda_graphs": len(graph_keys) if use_cuda_graph and dev.type == "cuda" else 0}


def weights_sha256(model):
    digest = sha256()
    for name, tensor in sorted(model.state_dict().items()):
        tensor = tensor.detach().cpu().contiguous()
        digest.update(f"{name}:{tensor.dtype}:{tuple(tensor.shape)}\0".encode("ascii"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()
