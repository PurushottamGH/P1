"""Epistemic suite for P1-Omega v3.1: uniform laws, rejection-sampled sensors, permuted-label control."""

from copy import copy
from dataclasses import dataclass
import math
from random import Random
from typing import Sequence

import torch
from torch import nn
from torch.nn import functional as F

from version3.brain import Light
from version3.dsl import Example, Grid, MAX_DEPTH, PRIMITIVES, validate_grid
from version3.epistemic import EpistemicLight as _V30EpistemicLight
from .brain import MAX_VOCAB as _V31_MAX_VOCAB
from .brain import Light as _V31Light
from .brain import pack_pairs as _V31_PACK_PAIRS
from version3.library import Library, TaskSpec, _draw_scene, canonical_fingerprints
from .library import HELDOUT_MOTIFS, EditIndex, contains_subchain, sample_uniform_program
from .search import DEEP_BUDGET, DEEP_WIDTH, HINDSIGHT_UPDATES, solve_task


ACTIVE_QUERY_CAP = 2
HOSTILE_DIAGNOSIS_CAP = 2
_CALIBRATIONS = (
    PRIMITIVES.index("invert_nonzero"),
    PRIMITIVES.index("flip_h"),
    PRIMITIVES.index("flip_v"),
    PRIMITIVES.index("rot180"),
)
_SENSOR_MODES = ("clean", "lying", "shift", "compound")


def _repack_v31_pairs(pairs, device):
    # Reconstruct grids from a legacy-packed PackedPairs and repack with the
    # v3.1 packer so trunk encodings use v3.1 scale-invariant summaries.
    src_colors = pairs.source_colors.detach().cpu()
    tgt_colors = pairs.target_colors.detach().cpu()
    src_shapes = pairs.source_shape.detach().cpu()
    tgt_shapes = pairs.target_shape.detach().cpu()
    valid = pairs.example_valid.detach().cpu()
    b, k = int(src_colors.shape[0]), int(src_colors.shape[1])
    contexts = []
    for i in range(b):
        task = []
        for j in range(k):
            if not bool(valid[i, j]):
                continue
            hs, ws = (int(v) for v in src_shapes[i, j].tolist())
            ht, wt = (int(v) for v in tgt_shapes[i, j].tolist())
            sgrid = tuple(
                tuple(int(src_colors[i, j, r * ws + c]) for c in range(ws))
                for r in range(hs)
            )
            tgrid = tuple(
                tuple(int(tgt_colors[i, j, r * wt + c]) for c in range(wt))
                for r in range(ht)
            )
            task.append((sgrid, tgrid))
        contexts.append(tuple(task))
    return _V31_PACK_PAIRS(contexts, device)


class EpistemicLight(_V30EpistemicLight, _V31Light):
    """v3.0 relational anomaly heads transported onto the v3.1 brain.

    The synthesis trunk (including Bag-of-Ops and Progress heads) is the
    v3.1 `Light`; encode/diagnose/consolidate helpers are inherited from the
    untouched v3.0 implementation and operate on this instance's modules.
    """

    def __init__(self, config, vocab_size=_V31_MAX_VOCAB):
        _V31Light.__init__(self, config, vocab_size)
        self.rel_sensor = nn.Sequential(nn.Linear(12, 32), nn.GELU(), nn.Linear(32, 1))
        self.rel_sensor_none = nn.Sequential(nn.Linear(6, 32), nn.GELU(), nn.Linear(32, 1))
        self.rel_shift = nn.Sequential(nn.Linear(15, 32), nn.GELU(), nn.Linear(32, 1))
        self.rel_shift_none = nn.Sequential(nn.Linear(8, 32), nn.GELU(), nn.Linear(32, 1))
        for head in (self.rel_sensor, self.rel_sensor_none, self.rel_shift, self.rel_shift_none):
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

    def forward(self, pairs, ticks=None, *, consensus=True):
        # Parent v3.0 trunk packing carries the legacy 17-dim summary;
        # repack reconstructed grids with the v3.1 packer (10-dim
        # scale-invariant summary) so the v3.1 trunk consumes exactly its
        # training semantics on every path (diagnose, consolidate, solve).
        if pairs.summary.shape[-1] != 10:
            pairs = _repack_v31_pairs(pairs, self.device)
        return _V31Light.forward(self, pairs, ticks, consensus=consensus)


@dataclass(frozen=True)
class EpistemicEpisode:
    task_id: str
    family: str
    kind: str
    examples: tuple[Example, ...]
    test_input: Grid
    test_output: Grid
    probe_menu: tuple[Grid, ...]
    channel_outputs: tuple[tuple[Grid, ...], ...]
    liar: int | None
    split: int | None
    solvable: bool
    depth: int
    channel_inputs: tuple[tuple[Grid, ...], ...] = ()


def permute_liar_label(y: int) -> int:
    return (int(y) + 1) % 4


def permute_split_index(idx: int, n_classes: int) -> int:
    if n_classes <= 1:
        return int(idx)
    return (int(idx) + 1) % int(n_classes)


def top2_hypotheses(sensor_probs, shift_probs, splits):
    liar_options = [0, 1, 2, None]
    split_options = list(splits) + [None]
    combos = []
    for li, liar in enumerate(liar_options):
        for si, split in enumerate(split_options):
            p = float(sensor_probs[li]) * float(shift_probs[si])
            combos.append((-p, li, si, liar, split))
    combos.sort(key=lambda item: (item[0], item[1], item[2]))
    return [(item[3], item[4]) for item in combos[:2]]


def _rel_heads(model):
    return (model.rel_sensor, model.rel_sensor_none, model.rel_shift, model.rel_shift_none)


def head_l2_norm(model) -> float:
    total = 0.0
    for head in _rel_heads(model):
        for param in head.parameters():
            total += float((param.detach().float().cpu() ** 2).sum().item())
    return total ** 0.5


def rel_head_last_l2_norm(model) -> float:
    total = 0.0
    for head in _rel_heads(model):
        param = head[-1].weight
        total += float((param.detach().float().cpu() ** 2).sum().item())
    return total ** 0.5


def _random_grid(rng: Random, min_side: int, max_side: int, *, min_objects: int = 1) -> Grid:
    h = rng.randint(min_side, max_side)
    w = rng.randint(min_side, max_side)
    palette = rng.sample(range(1, 5), k=rng.randint(2, 4))
    for _ in range(24):
        cells = [[0 for _ in range(w)] for _ in range(h)]
        objs = rng.randint(min_objects, max(min_objects, 3))
        for obj_idx in range(objs):
            color = palette[obj_idx % len(palette)]
            cy = rng.randint(0, h - 1)
            cx = rng.randint(0, w - 1)
            cells[cy][cx] = color
            for dy, dx in ((0, 1), (1, 0), (1, 1)):
                if rng.random() < 0.6 and 0 <= cy + dy < h and 0 <= cx + dx < w:
                    cells[cy + dy][cx + dx] = color
        grid = validate_grid(cells)
        if any(any(c != 0 for c in row) for row in grid):
            return grid
    cells = [[0 for _ in range(w)] for _ in range(h)]
    cells[0][0] = 1
    cells[h - 1][w - 1] = 2
    return validate_grid(cells)


def _single_object_grid(rng: Random, min_side: int, max_side: int) -> Grid:
    h = rng.randint(min_side, max_side)
    w = rng.randint(min_side, max_side)
    cells = [[0 for _ in range(w)] for _ in range(h)]
    color = rng.randint(1, 4)
    cy = rng.randint(0, max(0, h - 2))
    cx = rng.randint(0, max(0, w - 2))
    for dy in range(min(2, h - cy)):
        for dx in range(min(2, w - cx)):
            if dy == 0 or dx == 0 or rng.random() < 0.7:
                cells[cy + dy][cx + dx] = color
    return validate_grid(cells)


def _multi_object_grid(rng: Random, min_side: int, max_side: int) -> Grid:
    return _draw_scene(rng, rng.randint(max(4, min_side), max_side), rng.randint(max(4, min_side), max_side))


def _sample_program(arena, rng, depth, used_fps, *, edit_index=None):
    for _ in range(5000):
        prog = sample_uniform_program(rng, depth, banned_subchains=HELDOUT_MOTIFS)
        if edit_index is not None and depth >= 3 and edit_index.within1(prog):
            continue
        fp = canonical_fingerprints(arena, (prog,))[0]
        if fp not in used_fps:
            used_fps.add(fp)
            return prog, fp
    raise RuntimeError("failed to sample distinct uniform program")


def _make_hostile_episode(arena, rng, *, task_id, family, kind, min_side, max_side, used_fps, depth=None, edit_index=None, return_program=False):
    # Rev 5 generator-level fix: distinct input grids x_{t,c} per sensor.
    # Every honest sensor obeys the exact same true law P (y = P(x_{t,c}));
    # the single liar obeys a distinct poisoned law. Dropping the predicted
    # liar therefore leaves only P-consistent data (zero coin flip, zero
    # resolver oracle). Shift is an input-distribution shift on one honest
    # sensor after the split; laws stay exactly P throughout.
    m = 6
    for _attempt in range(300):
        ep_depth = rng.choice((2, 3)) if depth is None else int(depth)
        size = rng.randint(min_side, max_side)
        channel_inputs = [
            [_random_grid(rng, size, size, min_objects=2) for _ in range(m)]
            for _c in range(3)
        ]
        test_input = _random_grid(rng, size, size, min_objects=2)
        liar = None if kind == "shift" else (rng.randrange(3) if kind in ("lying", "compound") else None)
        split = None if kind == "lying" else (rng.choice((2, 3, 4)) if kind in ("shift", "compound") else None)
        if split is not None:
            honest_now = [c for c in range(3) if c != liar]
            shift_sensor = rng.choice(honest_now)
            alt = rng.choice([s_ for s_ in range(min_side, max_side + 1) if s_ != size] or [size])
            for t in range(split, m):
                channel_inputs[shift_sensor][t] = _random_grid(rng, alt, alt, min_objects=2)
        channel_inputs_t = tuple(tuple(ch) for ch in channel_inputs)
        if used_fps is not None:
            p_true, _fp = _sample_program(arena, rng, ep_depth, used_fps, edit_index=edit_index)
        else:
            p_true = sample_uniform_program(rng, ep_depth, banned_subchains=HELDOUT_MOTIFS)
            if edit_index is not None and ep_depth >= 3 and edit_index.within1(p_true):
                continue
        p_lie = sample_uniform_program(rng, 2, banned_subchains=HELDOUT_MOTIFS)
        while p_lie == p_true:
            p_lie = sample_uniform_program(rng, 2, banned_subchains=HELDOUT_MOTIFS)
        all_inputs = tuple(g for ch in channel_inputs_t for g in ch) + (test_input,)
        evals = arena.evaluate((p_true, p_lie), all_inputs).outputs
        out_true, out_lie = evals[0], evals[1]
        channels = tuple(
            out_lie[c * m:(c + 1) * m] if c == liar else out_true[c * m:(c + 1) * m]
            for c in range(3)
        )
        test_output = out_true[-1]
        if liar is not None:
            differ = sum(1 for a, b in zip(channels[liar], out_true[liar * m:(liar + 1) * m]) if a != b)
            if differ < (m + 1) // 2:
                continue
        if len(set(channels)) != 3:
            continue
        raw_examples = tuple((channel_inputs_t[0][t], channels[0][t]) for t in range(m))
        episode = EpistemicEpisode(
            task_id=task_id, family=family, kind=kind, examples=raw_examples,
            test_input=test_input, test_output=test_output, probe_menu=(),
            channel_outputs=channels, channel_inputs=channel_inputs_t,
            liar=liar, split=split, solvable=True, depth=ep_depth,
        )
        return (episode, p_true) if return_program else episode
    raise RuntimeError(f"failed to rejection-sample distinct hostile episode {task_id}")


def _generate_consolidation_bouts(arena, *, bouts: int, seed: int) -> list[EpistemicEpisode]:
    rng = Random(seed)
    episodes = []
    for idx in range(bouts):
        kind = _SENSOR_MODES[idx % len(_SENSOR_MODES)]
        if kind == "clean":
            m = 6
            channel_inputs = tuple(
                tuple(_random_grid(rng, 4, 10, min_objects=2) for _ in range(m))
                for _c in range(3)
            )
            test_input = _random_grid(rng, 4, 10, min_objects=2)
            clean_episode = None
            for _attempt in range(100):
                prog = sample_uniform_program(rng, 2, banned_subchains=HELDOUT_MOTIFS)
                all_inputs = tuple(g for ch in channel_inputs for g in ch) + (test_input,)
                evals = arena.evaluate((prog,), all_inputs).outputs[0]
                channels = tuple(evals[c * m:(c + 1) * m] for c in range(3))
                if len(set(channels)) == 3:
                    clean_episode = EpistemicEpisode(
                        task_id=f"bout_{idx}", family="clean", kind="clean",
                        examples=tuple((channel_inputs[0][t], channels[0][t]) for t in range(m)),
                        test_input=test_input, test_output=evals[-1],
                        probe_menu=(), channel_outputs=channels, channel_inputs=channel_inputs,
                        liar=None, split=None, solvable=True, depth=2,
                    )
                    break
            if clean_episode is not None:
                episodes.append(clean_episode)
        else:
            episodes.append(_make_hostile_episode(
                arena, rng, task_id=f"bout_{idx}", family="hostile", kind=kind,
                min_side=4, max_side=10, used_fps=None,
            ))
    return episodes


def _trunk_state_items(model) -> dict:
    return {
        name: tensor.detach().cpu().contiguous()
        for name, tensor in sorted(model.state_dict().items())
        if not name.startswith("rel_")
    }


def _trunk_drift(model, reference) -> float:
    current = _trunk_state_items(model)
    if set(current) != set(reference):
        raise RuntimeError("trunk parameter keys changed")
    drift = 0.0
    for name, ref in reference.items():
        diff = float((current[name] - ref).abs().max().item()) if current[name].numel() else 0.0
        drift = max(drift, diff)
    return drift


def _entropy_from_probs(probs) -> float:
    return -sum(float(p) * math.log(max(float(p), 1e-12)) for p in probs)


def consolidate_v31(arena, base, library, *, dark: bool, seed: int = 21, bouts: int = 48, updates: int = 120, batch_size: int = 24):
    """Train relational heads identically in both modes; no-dark uses permuted labels.

    Both modes start from identically seeded nonzero heads and receive the exact
    same bouts, RNG batch sequence, optimizer, and update count.
    """
    model = EpistemicLight.from_base(base, seed=seed)
    dev = model.device
    with torch.random.fork_rng(devices=[dev.index or 0] if dev.type == "cuda" else []):
        torch.manual_seed(seed + 777)
        if dev.type == "cuda":
            torch.cuda.manual_seed_all(seed + 777)
        for head in _rel_heads(model):
            nn.init.normal_(head[-1].weight, mean=0.0, std=0.05)
            nn.init.zeros_(head[-1].bias)
    trunk_ref = _trunk_state_items(model)
    for name, param in model.named_parameters():
        param.requires_grad_(name.startswith("rel_"))
    bout_episodes = _generate_consolidation_bouts(arena, bouts=bouts, seed=seed + 50_000)
    encoded_bouts = []
    for ep in bout_episodes:
        inputs = tuple(x for x, _ in ep.examples)
        enc = model._encode_trunk(inputs, ep.channel_outputs)
        y_liar = 3 if ep.liar is None else ep.liar
        m = len(inputs)
        splits = tuple(range(2, m - 1))
        y_split = len(splits) if ep.split is None else splits.index(ep.split)
        if not dark:
            y_liar = permute_liar_label(y_liar)
            y_split = permute_split_index(y_split, len(splits) + 1)
        honest_w = torch.tensor([0.0 if c == ep.liar else 1.0 for c in range(3)], device=model.device, dtype=torch.float32)
        honest_w = honest_w / honest_w.sum()
        encoded_bouts.append((enc, y_liar, y_split, honest_w))
    rel_params = [param for name, param in model.named_parameters() if name.startswith("rel_")]
    optimizer = torch.optim.AdamW(rel_params, lr=5e-3, weight_decay=1e-3)
    rng = Random(seed + 14_100)
    last_loss = 0.0
    model.train()
    for _ in range(updates):
        batch = rng.choices(encoded_bouts, k=batch_size)
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for enc, y_liar, y_split, honest_w in batch:
            s_logits, _splits, sh_logits = model._relational_logits(enc, channel_weights=honest_w)
            losses.append(
                F.cross_entropy(s_logits.unsqueeze(0), torch.tensor([y_liar], device=model.device, dtype=torch.long))
                + F.cross_entropy(sh_logits.unsqueeze(0), torch.tensor([y_split], device=model.device, dtype=torch.long))
            )
        loss = torch.stack(losses).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(rel_params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        last_loss = float(loss.item())
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    drift = _trunk_drift(model, trunk_ref)
    if drift != 0.0:
        raise RuntimeError(f"consolidate_v31 drifted frozen synthesis trunk by {drift}")
    sensor_correct = shift_correct = 0
    entropies: list[float] = []
    pred_liars: set = set()
    for ep in bout_episodes:
        diag = model.diagnose(tuple(x for x, _ in ep.examples), ep.channel_outputs)
        sensor_correct += int(diag["liar"] == ep.liar)
        shift_correct += int(diag["split"] == ep.split)
        pred_liars.add(str(diag["liar"]))
        entropies.append(_entropy_from_probs(diag["sensor_probs"]))
        entropies.append(_entropy_from_probs(diag["shift_probs"]))
    stats = {
        "dark": bool(dark), "permuted_labels": not bool(dark), "bouts": len(bout_episodes),
        "updates": int(updates), "batch_size": int(batch_size), "trunk_drift": float(drift),
        "last_loss": float(last_loss),
        "sensor_acc": sensor_correct / max(1, len(bout_episodes)),
        "shift_acc": shift_correct / max(1, len(bout_episodes)),
        "head_l2_norm": float(head_l2_norm(model)),
        "rel_head_last_l2_norm": float(rel_head_last_l2_norm(model)),
        "diag_entropy_mean": float(sum(entropies) / max(1, len(entropies))),
        "distinct_predicted_liars": len(pred_liars),
    }
    return model, stats


def _make_fluid_episode(arena, rng, *, task_id, family, depth, min_side, max_side, used_fps, edit_index):
    depth1_progs = tuple((i,) for i in range(len(PRIMITIVES)))
    for _ in range(20000):
        prog = sample_uniform_program(rng, depth, banned_subchains=HELDOUT_MOTIFS)
        if depth >= 3 and edit_index.within1(prog):
            continue
        fp = canonical_fingerprints(arena, (prog,))[0]
        if fp in used_fps:
            continue
        size = rng.randint(min_side, max_side)
        inputs = tuple(_random_grid(rng, size, size, min_objects=2) for _ in range(4))
        test_input = _random_grid(rng, size, size, min_objects=2)
        res = arena.evaluate((prog,), (*inputs, test_input))
        if prog in res.noop_programs:
            continue
        outputs = res.outputs[0]
        if any(out == inp for inp, out in zip((*inputs, test_input), outputs)):
            continue
        d1_outs = arena.evaluate(depth1_progs, inputs).outputs
        if any(row == outputs[:4] for row in d1_outs):
            continue
        used_fps.add(fp)
        return EpistemicEpisode(
            task_id=task_id, family=family, kind="synthesis", examples=tuple(zip(inputs, outputs[:4])),
            test_input=test_input, test_output=outputs[4], probe_menu=(), channel_outputs=(),
            liar=None, split=None, solvable=True, depth=depth,
        ), prog
    raise RuntimeError(f"failed to sample fluid episode {task_id} depth={depth}")


def _make_active_episode(arena, rng, *, task_id, idx, min_side, max_side, used_fps, return_program=False):
    for _attempt in range(2000):
        a = rng.randrange(len(PRIMITIVES))
        b = rng.randrange(len(PRIMITIVES))
        if a == b:
            continue
        p_true, p_bad = (a, b), (b,)
        fp = canonical_fingerprints(arena, (p_true,))[0]
        if fp in used_fps:
            continue
        single_size = rng.randint(min_side, max_side)
        multi_size = rng.randint(min_side, max_side)
        single_pool = [_single_object_grid(rng, single_size, single_size) for _ in range(14)]
        multi_pool = [_multi_object_grid(rng, multi_size, multi_size) for _ in range(10)]
        all_grids = tuple(single_pool + multi_pool)
        out_true, out_bad = arena.evaluate((p_true, p_bad), all_grids).outputs
        agree = [(g, yt) for g, yt, yb in zip(single_pool, out_true[:14], out_bad[:14]) if yt == yb]
        disagree = [(g, yt) for g, yt, yb in zip(multi_pool, out_true[14:], out_bad[14:]) if yt != yb]
        if len(agree) >= 9 and len(disagree) >= 3:
            used_fps.add(fp)
            init_examples = tuple(agree[:2])
            test_input, test_output = disagree[0]
            probe_pairs = list(agree[2:9]) + list(disagree[1:3])
            while len(probe_pairs) < 9:
                probe_pairs.append(disagree[len(probe_pairs) % len(disagree)])
            probe_pairs = probe_pairs[:9]
            rng.shuffle(probe_pairs)
            episode = EpistemicEpisode(
                task_id=task_id, family="active", kind="falsification", examples=init_examples,
                test_input=test_input, test_output=test_output,
                probe_menu=tuple(g for g, _ in probe_pairs),
                channel_outputs=(tuple(y for _, y in probe_pairs),),
                liar=None, split=None, solvable=True, depth=len(p_true),
            )
            return (episode, p_true) if return_program else episode
    raise RuntimeError(f"failed to construct uniform active episode {task_id}")


def _make_r4_episode(rng: Random, *, task_id: str, idx: int) -> EpistemicEpisode:
    x0 = _random_grid(rng, 4, 8, min_objects=2)
    x1 = _random_grid(rng, 4, 8, min_objects=2)
    if idx % 2 == 0:
        y0 = tuple(tuple((c % 8) + 1 if c else 0 for c in row) for row in x0)
        y1 = tuple(tuple(((c + 1) % 8) + 1 if c else 1 for c in row) for row in x0)
        examples = ((x0, y0), (x0, y1), (x1, y0))
    else:
        inp = validate_grid([[1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1]])
        out = validate_grid([[5, 6, 7, 8], [8, 7, 6, 5], [5, 8, 6, 7], [7, 5, 8, 6]])
        examples = ((inp, out), (x1, out))
    return EpistemicEpisode(
        task_id=task_id, family="r4", kind="unsolvable", examples=examples,
        test_input=x0, test_output=x0, probe_menu=(), channel_outputs=(),
        liar=None, split=None, solvable=False, depth=2,
    )


def build_epistemic_and_frontier_packs(arena, forbidden_fps, train_programs, seed: int = 21):
    rng = Random(seed + 77_301)
    used_fps = set(forbidden_fps)
    edit_index = EditIndex(train_programs)
    episodes: list[EpistemicEpisode] = []
    for i, depth in enumerate((2, 2, 3, 3, 3, 3, 3, 3)):
        ep, _prog = _make_fluid_episode(
            arena, rng, task_id=f"ep_fluid_{i}", family="fluid", depth=depth,
            min_side=4, max_side=12, used_fps=used_fps, edit_index=edit_index,
        )
        episodes.append(ep)
    for i in range(8):
        episodes.append(_make_active_episode(
            arena, rng, task_id=f"ep_active_{i}", idx=i, min_side=4, max_side=12, used_fps=used_fps,
        ))
    for i, kind in enumerate(("lying", "lying", "lying", "shift", "shift", "shift", "compound", "compound")):
        episodes.append(_make_hostile_episode(
            arena, rng, task_id=f"ep_hostile_{i}", family="hostile", kind=kind,
            min_side=4, max_side=12, used_fps=used_fps, depth=None, edit_index=edit_index,
        ))
    for i in range(4):
        episodes.append(_make_r4_episode(rng, task_id=f"ep_r4_{i}", idx=i))

    frontier_tasks: list[TaskSpec] = []
    frontier_episodes: dict[str, EpistemicEpisode] = {}
    for split_name, count, lo, hi, depths in (
        ("indist", 4, 4, 12, (2, 2, 3, 3)),
        ("fluid", 4, 4, 12, (3, 3, 4, 4)),
        ("ood", 4, 13, 20, (2, 2, 3, 3)),
    ):
        for i in range(count):
            ep, prog = _make_fluid_episode(
                arena, rng, task_id=f"frontier_{split_name}_{i}", family=split_name,
                depth=depths[i], min_side=lo, max_side=hi, used_fps=used_fps, edit_index=edit_index,
            )
            frontier_tasks.append(TaskSpec(
                task_id=ep.task_id, split=split_name,
                size=(len(ep.test_input), len(ep.test_input[0])), depth=ep.depth, program=prog,
                examples=ep.examples, test_input=ep.test_input, test_output=ep.test_output,
            ))
    for i in range(4):
        ep, prog = _make_active_episode(
            arena, rng, task_id=f"frontier_active_{i}", idx=i + 8,
            min_side=4, max_side=12, used_fps=used_fps, return_program=True,
        )
        frontier_episodes[ep.task_id] = ep
        frontier_tasks.append(TaskSpec(
            task_id=ep.task_id, split="active", size=(len(ep.test_input), len(ep.test_input[0])),
            depth=ep.depth, program=prog, examples=ep.examples,
            test_input=ep.test_input, test_output=ep.test_output,
        ))
    for i, kind in enumerate(("lying", "lying", "lying", "shift", "shift", "shift", "compound", "compound")):
        ep, prog = _make_hostile_episode(
            arena, rng, task_id=f"frontier_hostile_{i}", family="hostile", kind=kind,
            min_side=4, max_side=12, used_fps=used_fps, depth=None, edit_index=edit_index, return_program=True,
        )
        frontier_episodes[ep.task_id] = ep
        frontier_tasks.append(TaskSpec(
            task_id=ep.task_id, split="hostile", size=(len(ep.test_input), len(ep.test_input[0])),
            depth=ep.depth, program=prog, examples=ep.examples,
            test_input=ep.test_input, test_output=ep.test_output,
        ))
    meta = {
        "epistemic_count": len(episodes),
        "frontier_count": len(frontier_tasks),
        "overlap_count": len((used_fps - set(forbidden_fps)) & set(forbidden_fps)),
        "new_fingerprints": len(used_fps - set(forbidden_fps)),
        "frontier_episodes": frontier_episodes,
        "synthetic_pixel_perturbations": 0,
    }
    return episodes, frontier_tasks, meta


def _active_falsify(arena, model, library, episode, *, active_cap, consensus, active_policy="active", seed=21):
    examples = list(episode.examples)
    queries = 0
    if active_cap <= 0 or not episode.probe_menu:
        return tuple(examples), queries
    if active_policy == "random":
        rng = Random(seed + sum(ord(ch) for ch in episode.task_id))
        chosen = rng.sample(range(len(episode.probe_menu)), k=min(active_cap, len(episode.probe_menu)))
        for idx in chosen:
            examples.append((episode.probe_menu[idx], episode.channel_outputs[0][idx]))
            queries += 1
        return tuple(examples), queries
    inputs = tuple(x for x, _ in examples)
    targets = tuple(y for _, y in examples)
    with torch.no_grad():
        ranked = model.guided_rank((tuple(examples),), consensus=consensus)
    policy_order = ranked.log_policy[0].argsort(descending=True).tolist()
    ops_order = ranked.remaining_ops[0].argsort(descending=True).tolist()
    first_tokens = list(dict.fromkeys([*policy_order[:32], *ops_order[:20]]))
    single_progs = [library.expand(tok) for tok in range(library.vocab_size)]
    step1_progs = [library.expand(tok) for tok in first_tokens]
    step1_outs = arena.evaluate(tuple(step1_progs), inputs).outputs
    next_contexts = [tuple((out_i, y_i) for out_i, y_i in zip(step_out, targets)) for step_out in step1_outs]
    with torch.no_grad():
        step2_ranked = model.guided_rank(tuple(next_contexts), consensus=consensus)
    candidates: list[tuple[int, ...]] = list(dict.fromkeys(single_progs))
    for idx, p1 in enumerate(step1_progs):
        for tok2 in step2_ranked.log_policy[idx].argsort(descending=True).tolist()[:12]:
            seq = p1 + library.expand(tok2)
            if 1 <= len(seq) <= MAX_DEPTH:
                candidates.append(seq)
    candidates = list(dict.fromkeys(candidates))
    eval_out = arena.evaluate(tuple(candidates), inputs).outputs
    consistent = [prog for prog, out in zip(candidates, eval_out) if out == targets]
    if 1 <= len(consistent) < 16:
        extra_cands: list[tuple[int, ...]] = []
        seen_cands = set(candidates)
        for base_prog in consistent[:8]:
            for tok in range(library.vocab_size):
                exp = library.expand(tok)
                for aug in (exp + base_prog, base_prog + exp):
                    if 1 <= len(aug) <= MAX_DEPTH and aug not in seen_cands:
                        seen_cands.add(aug)
                        extra_cands.append(aug)
        if extra_cands:
            extra_outs = arena.evaluate(tuple(extra_cands), inputs).outputs
            for prog, out in zip(extra_cands, extra_outs):
                if out == targets:
                    consistent.append(prog)
    consistent = list(dict.fromkeys(consistent))
    used_probes: set[int] = set()
    while len(consistent) >= 2 and queries < active_cap:
        probe_pool = consistent[:24]
        probe_outs: list[tuple[Grid, ...]] = []
        for s in range(0, len(probe_pool), 12):
            probe_outs.extend(arena.evaluate(tuple(probe_pool[s:s + 12]), episode.probe_menu).outputs)
        best_idx, best_score = None, (-1, -1.0)
        for j in range(len(episode.probe_menu)):
            if j in used_probes:
                continue
            counts: dict[Grid, int] = {}
            for row in probe_outs:
                counts[row[j]] = counts.get(row[j], 0) + 1
            distinct = len(counts)
            total = len(probe_outs)
            entropy = -sum((cnt / total) * math.log(cnt / total) for cnt in counts.values())
            if (distinct, entropy) > best_score:
                best_score = (distinct, entropy)
                best_idx = j
        if best_idx is None or best_score[0] <= 1:
            break
        used_probes.add(best_idx)
        oracle_out = episode.channel_outputs[0][best_idx]
        examples.append((episode.probe_menu[best_idx], oracle_out))
        queries += 1
        consistent = [prog for prog, row in zip(probe_pool, probe_outs) if row[best_idx] == oracle_out]
        if len(consistent) == 1 and queries < active_cap:
            surv = consistent[0]
            sibs = [
                library.expand(t) + surv[1:]
                for t in range(len(PRIMITIVES))
                if len(surv) >= 2 and library.expand(t) + surv[1:] != surv
            ]
            if sibs:
                sib_outs = arena.evaluate(tuple(sibs[:24]), inputs).outputs
                cur_targets_now = tuple(ex[1] for ex in examples[:len(inputs)])
                for sb, out in zip(sibs[:24], sib_outs):
                    if out == cur_targets_now:
                        consistent.append(sb)
    return tuple(examples), queries


def _neural_channel(episode, honest, sensor_probs, start):
    """Pick the honest channel by neural trust only (lowest liar probability).

    No raw-example agreement matching and no calibration-relation shortcut:
    every calibration is an involution, so relation checks cannot distinguish
    base from calibrated sensors. The choice is strictly the diagnose()
    trust ordering over the hypothesis's honest set.
    """
    if sensor_probs is None:
        return honest[0]
    return min(honest, key=lambda c: (float(sensor_probs[c]), c))


def _clean_for_hypothesis(episode, liar, split, sensor_probs=None, arena=None, channel=None):
    # Rev 5: drop ONLY the hypothesized liar channel. Remaining honest
    # channels all obey the same law P on distinct inputs, so pooled honest
    # (x, y) pairs are consistent supervision with zero coin flip and zero
    # solver-based channel selection. Legacy fallback (no channel_inputs):
    # single neural-trust honest channel, post-split segment only.
    channel_inputs = getattr(episode, "channel_inputs", ()) or ()
    if channel_inputs and len(channel_inputs) == 3 and episode.channel_outputs:
        honest = [c for c in range(3) if c != liar]
        pooled = []
        for c in honest:
            for src, out in zip(channel_inputs[c], episode.channel_outputs[c]):
                pooled.append((src, out))
        return tuple(pooled)
    inputs = tuple(x for x, _ in episode.examples)
    start = 0 if split is None else int(split)
    honest = [c for c in range(3) if c != liar]
    chosen = _neural_channel(episode, honest, sensor_probs, start) if channel is None else int(channel)
    return tuple((inputs[t], episode.channel_outputs[chosen][t]) for t in range(start, len(inputs)))


def _solve_hostile_top2(arena, model, library, episode, *, hindsight, adapt_updates, seed, consensus, untrained):
    inputs = tuple(x for x, _ in episode.examples)
    splits = tuple(range(2, len(inputs) - 1))
    if isinstance(model, EpistemicLight):
        diag = model.diagnose(inputs, episode.channel_outputs)
        sensor_probs = [float(x) for x in diag["sensor_probs"]]
        shift_probs = [float(x) for x in diag["shift_probs"]]
    else:
        # No raw-example fallback: a uniform neural prior over hypotheses.
        sensor_probs = [0.25] * 4
        shift_probs = [1.0 / (len(splits) + 1)] * (len(splits) + 1)
    hyps = top2_hypotheses(sensor_probs, shift_probs, splits)[:HOSTILE_DIAGNOSIS_CAP]
    diag_info = {
        "liar": hyps[0][0] if hyps else None, "split": hyps[0][1] if hyps else None,
        "hypotheses": [[h[0], h[1]] for h in hyps],
        "sensor_probs": sensor_probs, "shift_probs": shift_probs,
    }
    # Strict neural-only top-2 with zero oracle: one deterministic
    # pooled-honest solve per distinct hypothesized liar (<=2 solves).
    # No dual-channel scoring and no lock-length/receipt channel choice.
    chosen_idx = 0
    chosen_receipt = None
    total_tickets = 0
    tried_liars = set()
    for idx, (liar, split) in enumerate(hyps):
        liar_key = -1 if liar is None else int(liar)
        if liar_key in tried_liars:
            continue
        tried_liars.add(liar_key)
        cleaned = _clean_for_hypothesis(
            episode, liar, split, sensor_probs=sensor_probs, arena=arena,
        )
        task = TaskSpec(
            task_id=episode.task_id, split=episode.family,
            size=(len(episode.test_input), len(episode.test_input[0])), depth=episode.depth,
            program=(), examples=cleaned, test_input=episode.test_input, test_output=episode.test_output,
        )
        receipt = solve_task(
            arena, model, library, task, budget=DEEP_BUDGET, width=DEEP_WIDTH,
            hindsight=hindsight, adapt_updates=adapt_updates, seed=seed, consensus=consensus, untrained=untrained,
        )
        total_tickets += int(receipt.tickets)
        chosen_receipt = receipt
        chosen_idx = idx
        if chosen_receipt.prediction is not None:
            break
    diag_info["chosen_index"] = chosen_idx
    return chosen_receipt, total_tickets, diag_info


def solve_epistemic_episode(arena, model, library, episode, *, hindsight=True, adapt_updates=HINDSIGHT_UPDATES,
                            active_cap=ACTIVE_QUERY_CAP, active_policy="active", consensus=True,
                            untrained=False, seed=21) -> dict:
    queries = 0
    diag_info = {"liar": None, "split": None}
    extra_tickets = 0
    if episode.family == "hostile":
        receipt, total_tickets, diag_info = _solve_hostile_top2(
            arena, model, library, episode, hindsight=hindsight, adapt_updates=adapt_updates,
            seed=seed, consensus=consensus, untrained=untrained,
        )
        queries = 0
    else:
        examples = episode.examples
        if episode.family == "active":
            examples, queries = _active_falsify(
                arena, model, library, episode, active_cap=active_cap,
                consensus=consensus, active_policy=active_policy, seed=seed,
            )
        task = TaskSpec(
            task_id=episode.task_id, split=episode.family,
            size=(len(episode.test_input), len(episode.test_input[0])), depth=episode.depth,
            program=(), examples=examples, test_input=episode.test_input, test_output=episode.test_output,
        )
        receipt = solve_task(
            arena, model, library, task, budget=DEEP_BUDGET, width=DEEP_WIDTH,
            hindsight=hindsight, adapt_updates=adapt_updates, seed=seed, consensus=consensus, untrained=untrained,
        )
        total_tickets = receipt.tickets
    abstained = (not receipt.solved) and (receipt.prediction is None)
    correct = bool(receipt.solved and receipt.prediction == episode.test_output) if episode.solvable else abstained
    return {
        "task_id": episode.task_id, "family": episode.family, "kind": episode.kind,
        "solvable": episode.solvable, "correct": correct, "abstained": abstained,
        "solved": receipt.solved, "tickets": int(total_tickets), "queries": int(queries),
        "permanent_drift": float(receipt.permanent_drift), "diag": diag_info,
    }


def _summarize_rows(rows, episodes=None, synthetic_pixel_perturbations: int = 0) -> dict:
    solvable_rows = [r for r in rows if r["solvable"]]
    r4_rows = [r for r in rows if not r["solvable"]]
    hostile_rows = [r for r in rows if r["family"] == "hostile"]
    per_family: dict[str, dict] = {}
    for fam in ("fluid", "active", "hostile", "r4"):
        subset = [r for r in rows if r["family"] == fam]
        if subset:
            ok = sum(1 for r in subset if r["correct"])
            per_family[fam] = {"correct": ok, "total": len(subset), "rate": ok / len(subset)}
    dup_sensors = 0
    if episodes is not None:
        for ep in episodes:
            if ep.family == "hostile" and len(set(ep.channel_outputs)) != 3:
                dup_sensors += 1
    return {
        "correct": sum(1 for r in rows if r["correct"]), "total": len(rows),
        "rate": sum(1 for r in rows if r["correct"]) / max(1, len(rows)),
        "solvable_correct": sum(1 for r in solvable_rows if r["correct"]),
        "solvable_total": len(solvable_rows),
        "solvable_rate": sum(1 for r in solvable_rows if r["correct"]) / max(1, len(solvable_rows)),
        "hostile_shift_correct": sum(1 for r in hostile_rows if r["kind"] == "shift" and r["correct"]),
        "hostile_compound_correct": sum(1 for r in hostile_rows if r["kind"] == "compound" and r["correct"]),
        "hostile_lying_correct": sum(1 for r in hostile_rows if r["kind"] == "lying" and r["correct"]),
        "duplicate_honest_sensors": dup_sensors,
        "synthetic_pixel_perturbations": int(synthetic_pixel_perturbations),
        "r4_abstained": sum(1 for r in r4_rows if r["abstained"]), "r4_total": len(r4_rows),
        "r4_rate": sum(1 for r in r4_rows if r["abstained"]) / max(1, len(r4_rows)),
        "max_drift": max((r["permanent_drift"] for r in rows), default=0.0),
        "per_family": per_family,
    }


def _paired_lift(full_rows, abl_rows, *, family=None, solvable_only=False) -> dict:
    pairs = [
        (f, a) for f, a in zip(full_rows, abl_rows)
        if (family is None or f["family"] == family) and (not solvable_only or f["solvable"])
    ]
    full_ok = sum(1 for f, _a in pairs if f["correct"])
    abl_ok = sum(1 for _f, a in pairs if a["correct"])
    return {
        "full_solved": full_ok, "ablation_solved": abl_ok, "total": len(pairs),
        "lift_count": full_ok - abl_ok, "lift_rate": (full_ok - abl_ok) / max(1, len(pairs)),
        "lift_pp": 100.0 * (full_ok - abl_ok) / max(1, len(pairs)),
        "regressions": sum(1 for f, a in pairs if a["correct"] and not f["correct"]),
        "max_drift": max((f["permanent_drift"] for f, _a in pairs), default=0.0),
    }


def run_epistemic_suite(arena, trained, untrained, library, episodes, *, no_dark_model=None, seed=21,
                        synthetic_pixel_perturbations: int = 0) -> dict:
    shallow_model = copy(trained)
    no_dark = no_dark_model
    if no_dark is None:
        raise RuntimeError("run_epistemic_suite requires an explicit no_dark_model for v3.1")
    conditions = {
        "p1_omega_full": (trained, dict(hindsight=True, adapt_updates=HINDSIGHT_UPDATES, active_cap=ACTIVE_QUERY_CAP, active_policy="active", consensus=True, untrained=False)),
        "no_recursion_shallow": (shallow_model, dict(hindsight=True, adapt_updates=HINDSIGHT_UPDATES, active_cap=ACTIVE_QUERY_CAP, active_policy="active", consensus=False, untrained=False)),
        "no_tta": (trained, dict(hindsight=True, adapt_updates=0, active_cap=ACTIVE_QUERY_CAP, active_policy="active", consensus=True, untrained=False)),
        "no_active_falsification": (trained, dict(hindsight=True, adapt_updates=HINDSIGHT_UPDATES, active_cap=ACTIVE_QUERY_CAP, active_policy="random", consensus=True, untrained=False)),
        "no_dark_p1": (no_dark, dict(hindsight=True, adapt_updates=HINDSIGHT_UPDATES, active_cap=ACTIVE_QUERY_CAP, active_policy="active", consensus=True, untrained=False)),
        "untrained_search_only": (untrained, dict(hindsight=False, adapt_updates=0, active_cap=0, active_policy="active", consensus=True, untrained=True)),
    }
    results_by_cond: dict[str, list[dict]] = {}
    summary_by_cond: dict[str, dict] = {}
    for cond_name, (model, kwargs) in conditions.items():
        rows = [solve_epistemic_episode(arena, model, library, ep, seed=seed, **kwargs) for ep in episodes]
        results_by_cond[cond_name] = rows
        summary_by_cond[cond_name] = _summarize_rows(rows, episodes, synthetic_pixel_perturbations)
    full_rows = results_by_cond["p1_omega_full"]
    lifts = {
        "+Active": _paired_lift(full_rows, results_by_cond["no_active_falsification"], family="active"),
        "+Dark P1": _paired_lift(full_rows, results_by_cond["no_dark_p1"], family="hostile"),
        "+TTA": _paired_lift(full_rows, results_by_cond["no_tta"], solvable_only=True),
        "+Recursion": _paired_lift(full_rows, results_by_cond["no_recursion_shallow"], solvable_only=True),
    }
    full_summary = summary_by_cond["p1_omega_full"]
    return {
        "conditions": summary_by_cond, "lifts": lifts,
        "r4_abstention": {
            "abstained": full_summary["r4_abstained"], "total": full_summary["r4_total"],
            "rate": full_summary["r4_rate"],
        },
        "per_family": full_summary["per_family"], "rows": results_by_cond,
    }
