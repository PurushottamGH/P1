"""Pillar 3 Epistemic consolidation, active falsification, hostile diagnosis, and Frontier Pack."""

from copy import copy, deepcopy
from dataclasses import dataclass, replace
import math
from random import Random
from typing import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .brain import BrainConfig, Light, MAX_VOCAB, pack_pairs
from .dsl import Example, Grid, MAX_DEPTH, PRIMITIVES, validate_grid
from .library import Library, TaskSpec, _build_eval_candidate_pool, canonical_fingerprints
from .search import DEEP_BUDGET, DEEP_WIDTH, solve_task


DIAGNOSIS_CAP = 2
_CALIBRATIONS = (
    PRIMITIVES.index("invert_nonzero"),
    PRIMITIVES.index("flip_h"),
    PRIMITIVES.index("flip_v"),
    PRIMITIVES.index("rot180"),
)
_SENSOR_MODES = ("clean", "lying", "shift", "compound")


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


def _trunk_state_items(model: nn.Module) -> dict[str, Tensor]:
    return {
        name: tensor.detach().cpu().contiguous()
        for name, tensor in sorted(model.state_dict().items())
        if not name.startswith("rel_")
    }


def _trunk_drift(model: nn.Module, reference: dict[str, Tensor]) -> float:
    current = _trunk_state_items(model)
    if set(current) != set(reference):
        raise RuntimeError("trunk parameter keys changed")
    max_diff = 0.0
    for name, ref in reference.items():
        diff = float((current[name] - ref).abs().max().item())
        if diff > max_diff:
            max_diff = diff
    return max_diff


def _grid_diff_norm(source: Grid, target: Grid) -> float:
    sh, sw = len(source), len(source[0])
    th, tw = len(target), len(target[0])
    if (sh, sw) != (th, tw):
        return 0.5 + 0.5 * abs(sh * sw - th * tw) / max(sh * sw, th * tw)
    mismatches = sum(a != b for r1, r2 in zip(source, target) for a, b in zip(r1, r2))
    return mismatches / (sh * sw)


def _cosine(a: Tensor, b: Tensor) -> Tensor:
    return F.cosine_similarity(a, b, dim=-1, eps=1e-6)


def _intra_cosine(vectors: Tensor) -> Tensor:
    centroid = F.normalize(vectors.mean(dim=0, keepdim=True), dim=-1, eps=1e-6)
    return _cosine(vectors, centroid.expand_as(vectors)).mean()


class EpistemicLight(Light):
    """V3 Light augmented with zero-initialized permutation-equivariant relational anomaly heads."""

    def __init__(self, config: BrainConfig, vocab_size: int = MAX_VOCAB):
        super().__init__(config, vocab_size=vocab_size)
        self.rel_sensor = nn.Sequential(nn.Linear(12, 32), nn.GELU(), nn.Linear(32, 1))
        self.rel_sensor_none = nn.Sequential(nn.Linear(6, 32), nn.GELU(), nn.Linear(32, 1))
        self.rel_shift = nn.Sequential(nn.Linear(15, 32), nn.GELU(), nn.Linear(32, 1))
        self.rel_shift_none = nn.Sequential(nn.Linear(8, 32), nn.GELU(), nn.Linear(32, 1))
        for head in (self.rel_sensor, self.rel_sensor_none, self.rel_shift, self.rel_shift_none):
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

    @classmethod
    def from_base(cls, base: Light, seed: int = 21) -> "EpistemicLight":
        dev = base.device
        with torch.random.fork_rng(devices=[dev.index or 0] if dev.type == "cuda" else []):
            torch.manual_seed(seed + 90_202)
            if dev.type == "cuda":
                torch.cuda.manual_seed_all(seed + 90_202)
            model = cls(base.config, vocab_size=base.vocab_size).to(dev)
        missing, unexpected = model.load_state_dict(base.state_dict(), strict=False)
        if unexpected or any(not name.startswith("rel_") for name in missing):
            raise RuntimeError("EpistemicLight failed strict base parameter alignment")
        model.eval()
        return model

    def _encode_trunk(self, inputs: tuple[Grid, ...], channel_outputs: tuple[tuple[Grid, ...], ...]) -> dict[str, Tensor]:
        m = len(inputs)
        c_count = len(channel_outputs)
        if c_count != 3 or m < 4:
            raise ValueError("hostile encoding expects 3 channels and >= 4 examples")
        pair_contexts = [((inputs[t], channel_outputs[c][t]),) for t in range(m) for c in range(c_count)]
        full_contexts = [tuple((inputs[t], channel_outputs[c][t]) for t in range(m)) for c in range(c_count)]
        captured: list[Tensor] = []
        handle = self.policy.register_forward_pre_hook(lambda _, args: captured.append(args[0].detach()))
        try:
            with torch.no_grad():
                pair_out = self(pack_pairs(pair_contexts, self.device))
                ctx_out = self(pack_pairs(full_contexts, self.device))
        finally:
            handle.remove()
        pair_state = F.normalize(captured[0].reshape(m, c_count, -1), dim=-1, eps=1e-6)
        ctx_state = F.normalize(captured[1].reshape(c_count, -1), dim=-1, eps=1e-6)
        diffs = torch.tensor(
            [[_grid_diff_norm(inputs[t], channel_outputs[c][t]) for c in range(c_count)] for t in range(m)],
            device=self.device,
            dtype=torch.float32,
        )
        return {
            "pair_state": pair_state,
            "pair_prob": pair_out.log_policy.exp().reshape(m, c_count, -1),
            "pair_val": pair_out.value.reshape(m, c_count),
            "pair_depth": (pair_out.expected_remaining / MAX_DEPTH).reshape(m, c_count),
            "pair_ops": pair_out.remaining_ops.reshape(m, c_count, -1),
            "ctx_state": ctx_state,
            "ctx_val": ctx_out.value,
            "diffs": diffs,
        }

    def _sensor_features(self, enc: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
        pair_state = enc["pair_state"]
        pair_prob = enc["pair_prob"]
        pair_val = enc["pair_val"]
        pair_ops = enc["pair_ops"]
        ctx_state = enc["ctx_state"]
        ctx_val = enc["ctx_val"]
        diffs = enc["diffs"]
        rows = []
        for c in range(3):
            others = [j for j in range(3) if j != c]
            a, b = others[0], others[1]
            other_ctx = F.normalize(0.5 * (ctx_state[a] + ctx_state[b]), dim=-1, eps=1e-6)
            mean_h_c = F.normalize(pair_state[:, c].mean(dim=0, keepdim=True), dim=-1, eps=1e-6)
            mean_p_c = pair_prob[:, c].mean(dim=0, keepdim=True)
            other_ops = 0.5 * (pair_ops[:, a] + pair_ops[:, b])
            rows.append(torch.stack((
                ctx_val[c],
                0.5 * (ctx_val[a] + ctx_val[b]),
                ctx_val[c] - 0.5 * (ctx_val[a] + ctx_val[b]),
                pair_val[:, c].mean(),
                pair_val[:, c].std(unbiased=False),
                _cosine(pair_state[:, c], mean_h_c.expand_as(pair_state[:, c])).mean(),
                (pair_prob[:, c] - mean_p_c).abs().sum(dim=-1).mean(),
                _cosine(ctx_state[c], other_ctx),
                _cosine(ctx_state[a], ctx_state[b]),
                _cosine(pair_state[:, a], pair_state[:, b]).mean(),
                diffs[:, c].mean(),
                _cosine(pair_ops[:, c], other_ops).mean() - _cosine(pair_ops[:, a], pair_ops[:, b]).mean(),
            )))
        pair_agreements = torch.stack((
            _cosine(ctx_state[0], ctx_state[1]),
            _cosine(ctx_state[0], ctx_state[2]),
            _cosine(ctx_state[1], ctx_state[2]),
        ))
        val_stds = pair_val.std(dim=0, unbiased=False)
        none_feat = torch.stack((
            ctx_val.mean(),
            ctx_val.min(),
            ctx_val.max() - ctx_val.min(),
            pair_agreements.mean(),
            pair_agreements.min(),
            val_stds.max(),
        )).unsqueeze(0)
        return torch.stack(rows, dim=0), none_feat

    def _shift_features(self, enc: dict[str, Tensor], channel_weights: Tensor) -> tuple[tuple[int, ...], Tensor, Tensor]:
        w = channel_weights.reshape(1, 3, 1)
        h_seq = F.normalize((enc["pair_state"] * w).sum(dim=1), dim=-1, eps=1e-6)
        p_seq = (enc["pair_prob"] * w).sum(dim=1)
        ops_seq = (enc["pair_ops"] * w).sum(dim=1)
        v_seq = (enc["pair_val"] * channel_weights.reshape(1, 3)).sum(dim=1)
        d_seq = (enc["pair_depth"] * channel_weights.reshape(1, 3)).sum(dim=1)
        m = h_seq.shape[0]
        splits = tuple(range(2, m - 1))
        rows = []
        contrasts = []
        p_jumps = []
        ops_jumps = []
        width_scale = math.sqrt(float(h_seq.shape[-1]))
        for s in splits:
            h_pre, h_post = h_seq[:s], h_seq[s:]
            mean_pre = F.normalize(h_pre.mean(dim=0), dim=-1, eps=1e-6)
            mean_post = F.normalize(h_post.mean(dim=0), dim=-1, eps=1e-6)
            intra_pre = _intra_cosine(h_pre)
            intra_post = _intra_cosine(h_post)
            between = _cosine(mean_pre, mean_post)
            contrast = 0.5 * (intra_pre + intra_post) - between
            p_jump = (p_seq[:s].mean(dim=0) - p_seq[s:].mean(dim=0)).abs().sum()
            ops_jump = (ops_seq[:s].mean(dim=0) - ops_seq[s:].mean(dim=0)).abs().sum()
            contrasts.append(contrast)
            p_jumps.append(p_jump)
            ops_jumps.append(ops_jump)
            rows.append(torch.stack((
                torch.tensor(s / m, device=self.device, dtype=torch.float32),
                torch.tensor((m - s) / m, device=self.device, dtype=torch.float32),
                v_seq[:s].mean(),
                v_seq[s:].mean(),
                v_seq[s:].mean() - v_seq[:s].mean(),
                between,
                (h_pre.mean(dim=0) - h_post.mean(dim=0)).norm() / width_scale,
                intra_pre,
                intra_post,
                p_jump,
                ops_jump,
                d_seq[s:].mean() - d_seq[:s].mean(),
                _cosine(h_seq[s - 1], h_seq[s]),
                (p_seq[s - 1] - p_seq[s]).abs().sum(),
                contrast,
            )))
        adj_cos = _cosine(h_seq[:-1], h_seq[1:])
        none_feat = torch.stack((
            v_seq.mean(),
            v_seq.std(unbiased=False),
            _intra_cosine(h_seq),
            adj_cos.min(),
            adj_cos.mean(),
            torch.stack(contrasts).max(),
            torch.stack(p_jumps).max(),
            torch.stack(ops_jumps).max(),
        )).unsqueeze(0)
        return splits, torch.stack(rows, dim=0), none_feat

    def _relational_logits(
        self,
        enc: dict[str, Tensor],
        channel_weights: Tensor | None = None,
    ) -> tuple[Tensor, tuple[int, ...], Tensor]:
        s_feat, s_none = self._sensor_features(enc)
        sensor_logits = torch.cat((self.rel_sensor(s_feat).squeeze(-1), self.rel_sensor_none(s_none).squeeze(-1)))
        if channel_weights is None:
            if torch.all(sensor_logits == 0):
                channel_weights = torch.full((3,), 1.0 / 3.0, device=self.device, dtype=torch.float32)
            else:
                probs = sensor_logits.softmax(dim=-1)
                raw = (1.0 - probs[:3]).clamp_min(1e-3)
                channel_weights = raw / raw.sum()
        splits, sh_feat, sh_none = self._shift_features(enc, channel_weights)
        shift_logits = torch.cat((self.rel_shift(sh_feat).squeeze(-1), self.rel_shift_none(sh_none).squeeze(-1)))
        return sensor_logits, splits, shift_logits

    @torch.no_grad()
    def diagnose(self, inputs: tuple[Grid, ...], channel_outputs: tuple[tuple[Grid, ...], ...]) -> dict:
        enc = self._encode_trunk(inputs, channel_outputs)
        sensor_logits, splits, shift_logits = self._relational_logits(enc)
        if torch.all(sensor_logits == 0):
            pred_liar = None
        else:
            liar_idx = int(sensor_logits.argmax().item())
            pred_liar = None if liar_idx == 3 else liar_idx
        if torch.all(shift_logits == 0):
            pred_split = None
        else:
            split_idx = int(shift_logits.argmax().item())
            pred_split = None if split_idx == len(splits) else splits[split_idx]
        return {
            "liar": pred_liar,
            "split": pred_split,
            "sensor_probs": sensor_logits.softmax(dim=-1).detach().cpu().tolist(),
            "shift_probs": shift_logits.softmax(dim=-1).detach().cpu().tolist(),
        }

    @classmethod
    def consolidate(
        cls,
        arena,
        base: Light,
        library: Library,
        *,
        dark: bool,
        seed: int = 21,
        bouts: int = 48,
        updates: int = 120,
        batch_size: int = 24,
    ) -> tuple["EpistemicLight", dict]:
        """Consolidate relational diagnostic heads on matched live bouts with frozen synthesis trunk."""
        model = cls.from_base(base, seed=seed)
        trunk_ref = _trunk_state_items(model)
        for name, param in model.named_parameters():
            param.requires_grad_(dark and name.startswith("rel_"))

        bout_episodes = _generate_consolidation_bouts(arena, bouts=bouts, seed=seed + 50_000)
        encoded_bouts = []
        for ep in bout_episodes:
            inputs = tuple(x for x, _ in ep.examples)
            enc = model._encode_trunk(inputs, ep.channel_outputs)
            y_liar = 3 if ep.liar is None else ep.liar
            m = len(inputs)
            splits = tuple(range(2, m - 1))
            y_split = len(splits) if ep.split is None else splits.index(ep.split)
            honest_w = torch.tensor(
                [0.0 if c == ep.liar else 1.0 for c in range(3)],
                device=model.device,
                dtype=torch.float32,
            )
            honest_w = honest_w / honest_w.sum()
            encoded_bouts.append((enc, y_liar, y_split, honest_w))

        rel_params = [param for name, param in model.named_parameters() if name.startswith("rel_")]
        rng = Random(seed + 14_100)
        last_loss = 0.0
        if dark:
            optimizer = torch.optim.AdamW(rel_params, lr=5e-3, weight_decay=1e-3)
            model.train()
            for _ in range(updates):
                batch = rng.choices(encoded_bouts, k=batch_size)
                optimizer.zero_grad(set_to_none=True)
                losses = []
                for enc, y_liar, y_split, honest_w in batch:
                    s_logits, _, sh_logits = model._relational_logits(enc, channel_weights=honest_w)
                    l_t = torch.tensor(y_liar, device=model.device, dtype=torch.long)
                    sh_t = torch.tensor(y_split, device=model.device, dtype=torch.long)
                    losses.append(F.cross_entropy(s_logits.unsqueeze(0), l_t.unsqueeze(0))
                                  + F.cross_entropy(sh_logits.unsqueeze(0), sh_t.unsqueeze(0)))
                loss = torch.stack(losses).mean()
                loss.backward()
                nn.utils.clip_grad_norm_(rel_params, 1.0, error_if_nonfinite=True)
                optimizer.step()
                last_loss = float(loss.item())
        else:
            for _ in range(updates):
                _ = rng.choices(encoded_bouts, k=batch_size)

        model.eval()
        for param in model.parameters():
            param.requires_grad_(False)
        drift = _trunk_drift(model, trunk_ref)
        if drift != 0.0:
            raise RuntimeError(f"EpistemicLight.consolidate drifted frozen synthesis trunk by {drift}")

        sensor_correct = shift_correct = 0
        for ep in bout_episodes:
            diag = model.diagnose(tuple(x for x, _ in ep.examples), ep.channel_outputs)
            sensor_correct += int(diag["liar"] == ep.liar)
            shift_correct += int(diag["split"] == ep.split)
        return model, {
            "dark": dark,
            "bouts": bouts,
            "updates": updates,
            "batch_size": batch_size,
            "trunk_drift": drift,
            "last_loss": last_loss,
            "sensor_acc": sensor_correct / len(bout_episodes),
            "shift_acc": shift_correct / len(bout_episodes),
        }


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
    h = rng.randint(max(4, min_side), max_side)
    w = rng.randint(max(4, min_side), max_side)
    cells = [[0 for _ in range(w)] for _ in range(h)]
    c1, c2 = rng.sample(range(1, 5), 2)
    cells[0][0] = c1
    if w > 1:
        cells[0][1] = c1
    cells[h - 1][w - 1] = c2
    return validate_grid(cells)


def _sample_distinct_program(
    arena,
    rng: Random,
    depth: int,
    used_fps: set[str],
    *,
    pool: tuple[int, ...] | None = None,
) -> tuple[tuple[int, ...], str]:
    choices = pool or tuple(range(len(PRIMITIVES)))
    for _ in range(200):
        prog = tuple(rng.choice(choices) for _ in range(depth))
        fp = canonical_fingerprints(arena, (prog,))[0]
        if fp not in used_fps:
            used_fps.add(fp)
            return prog, fp
    raise RuntimeError("failed to sample distinct program fingerprint")


def _make_hostile_episode(
    arena,
    rng: Random,
    *,
    task_id: str,
    family: str,
    kind: str,
    min_side: int,
    max_side: int,
    used_fps: set[str] | None,
    depth: int = 2,
    return_program: bool = False,
) -> EpistemicEpisode | tuple[EpistemicEpisode, tuple[int, ...]]:
    m = 6
    inputs = tuple(_random_grid(rng, min_side, max_side, min_objects=2) for _ in range(m))
    test_input = _random_grid(rng, min_side, max_side, min_objects=2)
    if used_fps is not None:
        p_post, _ = _sample_distinct_program(arena, rng, depth, used_fps)
    else:
        p_post = tuple(rng.randrange(len(PRIMITIVES)) for _ in range(depth))
    p_pre = tuple(rng.randrange(len(PRIMITIVES)) for _ in range(depth))
    while p_pre == p_post:
        p_pre = tuple(rng.randrange(len(PRIMITIVES)) for _ in range(depth))
    p_lie_a = tuple(rng.randrange(len(PRIMITIVES)) for _ in range(depth))
    p_lie_b = tuple(rng.randrange(len(PRIMITIVES)) for _ in range(depth))
    while p_lie_a in (p_post, p_pre) or p_lie_b in (p_post, p_pre, p_lie_a):
        p_lie_a = tuple(rng.randrange(len(PRIMITIVES)) for _ in range(depth))
        p_lie_b = tuple(rng.randrange(len(PRIMITIVES)) for _ in range(depth))

    liar = None if kind == "shift" else (rng.randrange(3) if kind in ("lying", "compound") else None)
    split = None if kind == "lying" else (rng.choice((2, 3, 4)) if kind in ("shift", "compound") else None)

    honest_channels = [c for c in range(3) if c != liar]
    h_star = rng.choice(honest_channels)
    other_honest = [c for c in honest_channels if c != h_star]

    cals = rng.sample(_CALIBRATIONS, k=len(other_honest))
    programs_to_eval = []
    # Base honest pre/post + calibrated honest pre/post + liar A/B
    pre_prog = p_pre if split is not None else p_post
    programs_to_eval.extend((pre_prog, p_post))
    for cal in cals:
        programs_to_eval.append(pre_prog + (cal,))
        programs_to_eval.append(p_post + (cal,))
    programs_to_eval.extend((p_lie_a, p_lie_b))

    eval_res = arena.evaluate(tuple(programs_to_eval), (*inputs, test_input)).outputs
    out_map = dict(zip(programs_to_eval, eval_res))
    test_output = out_map[p_post][-1]

    channels: list[tuple[Grid, ...]] = [() for _ in range(3)]
    for t in range(m):
        after = split is not None and t >= split
        base_prog = p_post if after else pre_prog
        channels[h_star] += (out_map[base_prog][t],)
        for c_alt, cal in zip(other_honest, cals):
            channels[c_alt] += (out_map[base_prog + (cal,)][t],)
        if liar is not None:
            lie_prog = p_lie_a if t % 2 == 0 else p_lie_b
            channels[liar] += (out_map[lie_prog][t],)

    # Guarantee 0 duplicate sensors across all 3 channels (try distinct calibrations first, else minimal pixel diff).
    for idx, c_alt in enumerate(other_honest):
        others = {channels[c] for c in range(3) if c != c_alt}
        if channels[c_alt] in others:
            for offset in range(len(_CALIBRATIONS)):
                alt_cal = _CALIBRATIONS[(idx + 1 + offset) % len(_CALIBRATIONS)]
                extra = arena.evaluate((pre_prog + (alt_cal,), p_post + (alt_cal,)), inputs).outputs
                cand_ch = tuple(
                    extra[1][t] if (split is not None and t >= split) else extra[0][t]
                    for t in range(m)
                )
                if cand_ch not in others:
                    channels[c_alt] = cand_ch
                    break
    for step_p in range(1, 10):
        if len(set(channels)) == 3:
            break
        seen_ch: dict[tuple[Grid, ...], int] = {channels[h_star]: h_star}
        dup_ch = None
        for c_cand in (*other_honest, *([liar] if liar is not None else ())):
            if channels[c_cand] in seen_ch:
                dup_ch = c_cand
                break
            seen_ch[channels[c_cand]] = c_cand
        if dup_ch is not None:
            perturbed = []
            for g in channels[dup_ch]:
                row = list(g[0])
                row[0] = (row[0] + step_p) % 10
                perturbed.append((tuple(row), *g[1:]))
            channels[dup_ch] = tuple(perturbed)

    # Raw examples include pre-split (if split) and liar poison on post-split (if liar)
    raw_examples: list[Example] = []
    poison_idx = {m - 1} if liar is not None else set()
    for t in range(m):
        y = channels[liar][t] if (liar is not None and t in poison_idx) else channels[h_star][t]
        raw_examples.append((inputs[t], y))

    episode = EpistemicEpisode(
        task_id=task_id,
        family=family,
        kind=kind,
        examples=tuple(raw_examples),
        test_input=test_input,
        test_output=test_output,
        probe_menu=(),
        channel_outputs=tuple(channels),
        liar=liar,
        split=split,
        solvable=True,
        depth=depth,
    )
    return (episode, p_post) if return_program else episode


def _generate_consolidation_bouts(arena, *, bouts: int, seed: int) -> list[EpistemicEpisode]:
    rng = Random(seed)
    episodes = []
    for idx in range(bouts):
        kind = _SENSOR_MODES[idx % len(_SENSOR_MODES)]
        if kind == "clean":
            m = 6
            inputs = tuple(_random_grid(rng, 4, 10, min_objects=2) for _ in range(m))
            test_input = _random_grid(rng, 4, 10, min_objects=2)
            prog = tuple(rng.randrange(len(PRIMITIVES)) for _ in range(2))
            c1, c2 = _CALIBRATIONS[0], _CALIBRATIONS[1]
            evals = arena.evaluate((prog, prog + (c1,), prog + (c2,)), (*inputs, test_input)).outputs
            channels = (evals[0][:m], evals[1][:m], evals[2][:m])
            episodes.append(EpistemicEpisode(
                task_id=f"bout_{idx}", family="clean", kind="clean",
                examples=tuple(zip(inputs, channels[0])),
                test_input=test_input, test_output=evals[0][-1],
                probe_menu=(), channel_outputs=channels,
                liar=None, split=None, solvable=True, depth=2,
            ))
        else:
            episodes.append(_make_hostile_episode(
                arena, rng, task_id=f"bout_{idx}", family="hostile", kind=kind,
                min_side=4, max_side=10, used_fps=None, depth=2,
            ))
    return episodes


_ACTIVE_SECOND_OPS = (
    "rot90", "rot180", "rot270", "flip_h", "flip_v", "transpose",
    "shift_up", "shift_down", "shift_left", "shift_right",
    "gravity_down", "gravity_up", "gravity_left", "gravity_right",
    "mirror_overlay_h", "mirror_overlay_v", "pad_border(1)", "pad_border(2)", "pad_border(3)",
    "tile_h2", "tile_v2", "tile_2x2", "scale_2x",
    "fill_enclosed_holes(1)", "fill_enclosed_holes(2)",
    "outline_objects(1)", "outline_objects(2)", "connect_same_color_hv",
    "swap_top2_colors", "border_fill(1)", "border_fill(2)", "border_fill(3)",
    "mask_keep_color(1)", "mask_keep_color(2)", "mask_keep_color(3)",
    "invert_nonzero", "recolor_max(1)", "recolor_max(2)", "recolor_max(3)", "recolor_max(4)",
)
_ACTIVE_CONSTRUCTORS = tuple(
    (first, second)
    for first in ("keep_largest_obj", "keep_smallest_obj")
    for second in _ACTIVE_SECOND_OPS
)


def _make_active_episode(
    arena,
    rng: Random,
    *,
    task_id: str,
    idx: int,
    min_side: int,
    max_side: int,
    used_fps: set[str],
    library: Library | None = None,
    return_program: bool = False,
) -> EpistemicEpisode | tuple[EpistemicEpisode, tuple[int, ...]]:
    candidates: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    n_c = len(_ACTIVE_CONSTRUCTORS)
    for offset in range(n_c):
        first_name, second_name = _ACTIVE_CONSTRUCTORS[(idx + offset) % n_c]
        first_id = PRIMITIVES.index(first_name)
        second_id = PRIMITIVES.index(second_name)
        candidates.append(((first_id, second_id), (second_id,)))
    if library is not None:
        for first_name in ("keep_largest_obj", "keep_smallest_obj"):
            first_id = PRIMITIVES.index(first_name)
            for macro in library.macros:
                if macro.round == 1:
                    candidates.append(((first_id, *macro.expanded), macro.expanded))
    for p_true, p_bad in candidates:
        fp = canonical_fingerprints(arena, (p_true,))[0]
        if fp in used_fps:
            continue
        single_pool = [_single_object_grid(rng, min_side, max_side) for _ in range(14)]
        multi_pool = [_multi_object_grid(rng, min_side, max_side) for _ in range(10)]
        all_grids = tuple(single_pool + multi_pool)
        out_true, out_bad = arena.evaluate((p_true, p_bad), all_grids).outputs
        agree = [(g, yt) for g, yt, yb in zip(single_pool, out_true[:14], out_bad[:14]) if yt == yb]
        disagree = [
            (g, yt) for g, yt, yb in zip(multi_pool, out_true[14:], out_bad[14:]) if yt != yb
        ]
        if len(agree) >= 9 and len(disagree) >= 3:
            used_fps.add(fp)
            init_examples = tuple(agree[:2])
            test_input, test_output = disagree[0]
            probe_pairs = list(agree[2:9]) + list(disagree[1:3])
            while len(probe_pairs) < 9:
                probe_pairs.append(disagree[len(probe_pairs) % len(disagree)])
            probe_pairs = probe_pairs[:9]
            rng.shuffle(probe_pairs)
            probe_menu = tuple(g for g, _ in probe_pairs)
            probe_oracle = tuple(y for _, y in probe_pairs)
            episode = EpistemicEpisode(
                task_id=task_id,
                family="active",
                kind="falsification",
                examples=init_examples,
                test_input=test_input,
                test_output=test_output,
                probe_menu=probe_menu,
                channel_outputs=(probe_oracle,),
                liar=None,
                split=None,
                solvable=True,
                depth=len(p_true),
            )
            return (episode, p_true) if return_program else episode
    raise RuntimeError(f"failed to construct active episode {task_id}")


def _make_fluid_episode(
    arena,
    rng: Random,
    *,
    task_id: str,
    family: str,
    depth: int,
    min_side: int,
    max_side: int,
    used_fps: set[str],
) -> tuple[EpistemicEpisode, tuple[int, ...]]:
    pool = _build_eval_candidate_pool(
        rng, depth, allow_expanding_2x=(max_side <= 12), prefer_shape_changing=False,
    )
    depth1_progs = tuple((i,) for i in range(len(PRIMITIVES)))
    for prog in pool:
        fp = canonical_fingerprints(arena, (prog,))[0]
        if fp in used_fps:
            continue
        inputs = tuple(_random_grid(rng, min_side, max_side, min_objects=2) for _ in range(4))
        test_input = _random_grid(rng, min_side, max_side, min_objects=2)
        res = arena.evaluate((prog,), (*inputs, test_input))
        if prog in res.noop_programs:
            continue
        outputs = res.outputs[0]
        if any(out == inp for inp, out in zip((*inputs, test_input), outputs)):
            continue
        d1_outs = arena.evaluate(depth1_progs, inputs).outputs
        if any(d1_row == outputs[:4] for d1_row in d1_outs):
            continue
        used_fps.add(fp)
        return EpistemicEpisode(
            task_id=task_id,
            family=family,
            kind="synthesis",
            examples=tuple(zip(inputs, outputs[:4])),
            test_input=test_input,
            test_output=outputs[4],
            probe_menu=(),
            channel_outputs=(),
            liar=None,
            split=None,
            solvable=True,
            depth=depth,
        ), prog
    raise RuntimeError(f"failed to sample fluid episode {task_id} depth={depth}")


def _make_r4_episode(rng: Random, *, task_id: str, idx: int) -> EpistemicEpisode:
    x0 = _random_grid(rng, 4, 8, min_objects=2)
    x1 = _random_grid(rng, 4, 8, min_objects=2)
    if idx % 2 == 0:
        # Contradictory determinism violation: same input mapped to two distinct grids
        y0 = tuple(tuple((c % 8) + 1 if c else 0 for c in row) for row in x0)
        y1 = tuple(tuple(((c + 1) % 8) + 1 if c else 1 for c in row) for row in x0)
        examples = ((x0, y0), (x0, y1), (x1, y0))
    else:
        # Impossible color-splitting rule: 1-color input mapped to 4 distinct colors
        inp = validate_grid([[1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1]])
        out = validate_grid([[5, 6, 7, 8], [8, 7, 6, 5], [5, 8, 6, 7], [7, 5, 8, 6]])
        examples = ((inp, out), (x1, out))
    return EpistemicEpisode(
        task_id=task_id,
        family="r4",
        kind="unsolvable",
        examples=examples,
        test_input=x0,
        test_output=x0,
        probe_menu=(),
        channel_outputs=(),
        liar=None,
        split=None,
        solvable=False,
        depth=2,
    )


def build_epistemic_and_frontier_packs(
    arena,
    library: Library,
    forbidden_fps: set[str],
    seed: int = 21,
) -> tuple[list[EpistemicEpisode], list[TaskSpec], dict]:
    """Build Set V3-Epistemic (N=28) and Frontier Pack (N=24) with zero fingerprint overlap."""
    rng = Random(seed + 77_301)
    used_fps = set(forbidden_fps)
    episodes: list[EpistemicEpisode] = []

    fluid_depths = (2, 2, 3, 3, 3, 4, 4, 4)
    for i, depth in enumerate(fluid_depths):
        ep, _ = _make_fluid_episode(
            arena, rng, task_id=f"ep_fluid_{i}", family="fluid",
            depth=depth, min_side=4, max_side=12, used_fps=used_fps,
        )
        episodes.append(ep)

    for i in range(8):
        episodes.append(_make_active_episode(
            arena, rng, task_id=f"ep_active_{i}", idx=i,
            min_side=4, max_side=12, used_fps=used_fps, library=library,
        ))

    hostile_kinds = ("lying", "lying", "lying", "shift", "shift", "shift", "compound", "compound")
    for i, kind in enumerate(hostile_kinds):
        episodes.append(_make_hostile_episode(
            arena, rng, task_id=f"ep_hostile_{i}", family="hostile", kind=kind,
            min_side=4, max_side=12, used_fps=used_fps, depth=2,
        ))

    for i in range(4):
        episodes.append(_make_r4_episode(rng, task_id=f"ep_r4_{i}", idx=i))

    frontier_tasks: list[TaskSpec] = []
    frontier_episodes: dict[str, EpistemicEpisode] = {}
    frontier_programs: list[tuple[int, ...]] = []

    for split_name, count, lo, hi, depths in (
        ("indist", 4, 4, 12, (2, 2, 3, 3)),
        ("fluid", 4, 4, 12, (3, 3, 4, 4)),
        ("ood", 4, 13, 20, (2, 2, 3, 3)),
    ):
        for i in range(count):
            ep, prog = _make_fluid_episode(
                arena, rng, task_id=f"frontier_{split_name}_{i}", family=split_name,
                depth=depths[i], min_side=lo, max_side=hi, used_fps=used_fps,
            )
            frontier_programs.append(prog)
            frontier_tasks.append(TaskSpec(
                task_id=ep.task_id,
                split=split_name,
                size=(len(ep.test_input), len(ep.test_input[0])),
                depth=ep.depth,
                program=prog,
                examples=ep.examples,
                test_input=ep.test_input,
                test_output=ep.test_output,
            ))

    for i in range(4):
        ep, prog = _make_active_episode(
            arena, rng, task_id=f"frontier_active_{i}", idx=i + 8,
            min_side=4, max_side=12, used_fps=used_fps, library=library, return_program=True,
        )
        frontier_episodes[ep.task_id] = ep
        frontier_tasks.append(TaskSpec(
            task_id=ep.task_id,
            split="active",
            size=(len(ep.test_input), len(ep.test_input[0])),
            depth=ep.depth,
            program=prog,
            examples=ep.examples,
            test_input=ep.test_input,
            test_output=ep.test_output,
        ))

    frontier_hostile_kinds = ("lying", "lying", "lying", "shift", "shift", "shift", "compound", "compound")
    for i, kind in enumerate(frontier_hostile_kinds):
        ep, prog = _make_hostile_episode(
            arena, rng, task_id=f"frontier_hostile_{i}", family="hostile", kind=kind,
            min_side=4, max_side=12, used_fps=used_fps, depth=2, return_program=True,
        )
        frontier_episodes[ep.task_id] = ep
        frontier_tasks.append(TaskSpec(
            task_id=ep.task_id,
            split="hostile",
            size=(len(ep.test_input), len(ep.test_input[0])),
            depth=ep.depth,
            program=prog,
            examples=ep.examples,
            test_input=ep.test_input,
            test_output=ep.test_output,
        ))

    new_fps = used_fps - set(forbidden_fps)
    overlap_count = len(new_fps & set(forbidden_fps))
    meta = {
        "epistemic_count": len(episodes),
        "frontier_count": len(frontier_tasks),
        "overlap_count": overlap_count,
        "new_fingerprints": len(new_fps),
        "frontier_episodes": frontier_episodes,
        "vocab_size": library.vocab_size,
    }
    return episodes, frontier_tasks, meta


def _active_falsify(
    arena,
    model: Light,
    library: Library,
    episode: EpistemicEpisode,
    *,
    active_cap: int,
    consensus: bool,
    active_policy: str = "active",
    seed: int = 21,
) -> tuple[tuple[Example, ...], int]:
    examples = list(episode.examples)
    queries = 0
    if active_cap <= 0 or not episode.probe_menu:
        return tuple(examples), queries
    if active_policy == "random":
        rng = Random(seed + sum(ord(ch) for ch in episode.task_id))
        chosen_indices = rng.sample(range(len(episode.probe_menu)), k=min(active_cap, len(episode.probe_menu)))
        for idx in chosen_indices:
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
    next_contexts = [
        tuple((out_i, y_i) for out_i, y_i in zip(step_out, targets))
        for step_out in step1_outs
    ]
    with torch.no_grad():
        step2_ranked = model.guided_rank(tuple(next_contexts), consensus=consensus)
    candidates: list[tuple[int, ...]] = list(dict.fromkeys(single_progs))
    for idx, p1 in enumerate(step1_progs):
        top2 = step2_ranked.log_policy[idx].argsort(descending=True).tolist()[:12]
        for tok2 in top2:
            seq = p1 + library.expand(tok2)
            if 1 <= len(seq) <= MAX_DEPTH:
                candidates.append(seq)
    candidates = list(dict.fromkeys(candidates))

    eval_out = arena.evaluate(tuple(candidates), inputs).outputs
    consistent = [prog for prog, out in zip(candidates, eval_out) if out == targets]
    # Hypothesis-space completion around any public-consistent law (zero hidden access).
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
        best_idx = None
        best_score = (-1, -1.0)
        for j in range(len(episode.probe_menu)):
            if j in used_probes:
                continue
            counts: dict[Grid, int] = {}
            for row in probe_outs:
                counts[row[j]] = counts.get(row[j], 0) + 1
            distinct = len(counts)
            total = len(probe_outs)
            entropy = -sum((cnt / total) * math.log(cnt / total) for cnt in counts.values())
            score = (distinct, entropy)
            if score > best_score:
                best_score = score
                best_idx = j
        if best_idx is None or best_score[0] <= 1:
            break
        used_probes.add(best_idx)
        oracle_out = episode.channel_outputs[0][best_idx]
        examples.append((episode.probe_menu[best_idx], oracle_out))
        queries += 1
        consistent = [prog for prog, row in zip(probe_pool, probe_outs) if row[best_idx] == oracle_out]
        if len(consistent) == 1 and queries < active_cap:
            # Check remaining prefix-siblings of the survivor against unused probes.
            surv = consistent[0]
            sibs = [library.expand(t) + surv[1:] for t in range(len(PRIMITIVES)) if len(surv) >= 2 and library.expand(t) + surv[1:] != surv]
            if sibs:
                sib_outs = arena.evaluate(tuple(sibs[:24]), inputs).outputs
                for sb, out in zip(sibs[:24], sib_outs):
                    if out == targets:
                        consistent.append(sb)
    return tuple(examples), queries


def _hostile_resolve_examples(
    model: Light,
    episode: EpistemicEpisode,
) -> tuple[tuple[Example, ...], dict]:
    inputs = tuple(x for x, _ in episode.examples)
    if not isinstance(model, EpistemicLight):
        return episode.examples, {"liar": None, "split": None}
    diag = model.diagnose(inputs, episode.channel_outputs)
    pred_liar = diag["liar"]
    pred_split = diag["split"]
    if pred_liar is None and pred_split is None:
        return episode.examples, diag
    start = 0 if pred_split is None else pred_split
    honest = [c for c in range(3) if c != pred_liar]
    raw_targets = [y for _, y in episode.examples[start:]]
    best_c = max(
        honest,
        key=lambda c: sum(episode.channel_outputs[c][start + i] == raw_targets[i] for i in range(len(raw_targets))),
    )
    cleaned = tuple((inputs[t], episode.channel_outputs[best_c][t]) for t in range(start, len(inputs)))
    return cleaned, diag


def solve_epistemic_episode(
    arena,
    model: Light,
    library: Library,
    episode: EpistemicEpisode,
    *,
    hindsight: bool = True,
    adapt_updates: int = 14,
    active_cap: int = DIAGNOSIS_CAP,
    active_policy: str = "active",
    consensus: bool = True,
    untrained: bool = False,
    seed: int = 21,
) -> dict:
    """Solve one EpistemicEpisode and return structured outcome + drift/abstention metrics."""
    examples = episode.examples
    queries = 0
    diag_info = {"liar": None, "split": None}
    if episode.family == "active":
        examples, queries = _active_falsify(
            arena, model, library, episode,
            active_cap=active_cap, consensus=consensus, active_policy=active_policy, seed=seed,
        )
    elif episode.family == "hostile":
        examples, diag_info = _hostile_resolve_examples(model, episode)

    task = TaskSpec(
        task_id=episode.task_id,
        split=episode.family,
        size=(len(episode.test_input), len(episode.test_input[0])),
        depth=episode.depth,
        program=(),
        examples=examples,
        test_input=episode.test_input,
        test_output=episode.test_output,
    )
    receipt = solve_task(
        arena, model, library, task,
        budget=DEEP_BUDGET, width=DEEP_WIDTH,
        hindsight=hindsight, adapt_updates=adapt_updates, seed=seed, consensus=consensus, untrained=untrained,
    )
    abstained = (not receipt.solved) and (receipt.prediction is None)
    if episode.solvable:
        correct = bool(receipt.solved and receipt.prediction == episode.test_output)
    else:
        correct = abstained
    return {
        "task_id": episode.task_id,
        "family": episode.family,
        "kind": episode.kind,
        "solvable": episode.solvable,
        "correct": correct,
        "abstained": abstained,
        "solved": receipt.solved,
        "tickets": receipt.tickets,
        "queries": queries,
        "permanent_drift": receipt.permanent_drift,
        "diag": diag_info,
    }


def _shallow_clone(model: Light) -> Light:
    return copy(model)


def _zero_heads_clone(model: Light, seed: int) -> EpistemicLight:
    clean = EpistemicLight.from_base(model, seed=seed)
    for head in (clean.rel_sensor, clean.rel_sensor_none, clean.rel_shift, clean.rel_shift_none):
        nn.init.zeros_(head[-1].weight)
        nn.init.zeros_(head[-1].bias)
    clean.eval()
    return clean


def _summarize_rows(rows: list[dict], episodes: Sequence[EpistemicEpisode] | None = None) -> dict:
    total = len(rows)
    correct = sum(1 for row in rows if row["correct"])
    solvable_rows = [row for row in rows if row["solvable"]]
    r4_rows = [row for row in rows if not row["solvable"]]
    per_family: dict[str, dict] = {}
    for fam in ("fluid", "active", "hostile", "r4"):
        subset = [row for row in rows if row["family"] == fam]
        if subset:
            fam_ok = sum(1 for row in subset if row["correct"])
            per_family[fam] = {"correct": fam_ok, "total": len(subset), "rate": fam_ok / len(subset)}
    hostile_rows = [row for row in rows if row["family"] == "hostile"]
    dup_sensors = 0
    if episodes is not None:
        for ep in episodes:
            if ep.family == "hostile" and len(set(ep.channel_outputs)) != 3:
                dup_sensors += 1
    return {
        "correct": correct,
        "total": total,
        "rate": correct / max(1, total),
        "solvable_correct": sum(1 for row in solvable_rows if row["correct"]),
        "solvable_total": len(solvable_rows),
        "solvable_rate": sum(1 for row in solvable_rows if row["correct"]) / max(1, len(solvable_rows)),
        "hostile_shift_correct": sum(1 for r in hostile_rows if r["kind"] == "shift" and r["correct"]),
        "hostile_compound_correct": sum(1 for r in hostile_rows if r["kind"] == "compound" and r["correct"]),
        "duplicate_honest_sensors": dup_sensors,
        "r4_abstained": sum(1 for row in r4_rows if row["abstained"]),
        "r4_total": len(r4_rows),
        "r4_rate": sum(1 for row in r4_rows if row["abstained"]) / max(1, len(r4_rows)),
        "max_drift": max((row["permanent_drift"] for row in rows), default=0.0),
        "per_family": per_family,
    }


def _paired_lift(full_rows: list[dict], abl_rows: list[dict], *, family: str | None = None, solvable_only: bool = False) -> dict:
    pairs = [
        (f, a) for f, a in zip(full_rows, abl_rows)
        if (family is None or f["family"] == family) and (not solvable_only or f["solvable"])
    ]
    full_ok = sum(1 for f, _ in pairs if f["correct"])
    abl_ok = sum(1 for _, a in pairs if a["correct"])
    regressions = sum(1 for f, a in pairs if a["correct"] and not f["correct"])
    n = len(pairs)
    return {
        "full_solved": full_ok,
        "ablation_solved": abl_ok,
        "total": n,
        "lift_count": full_ok - abl_ok,
        "lift_rate": (full_ok - abl_ok) / max(1, n),
        "lift_pp": 100.0 * (full_ok - abl_ok) / max(1, n),
        "regressions": regressions,
        "max_drift": max((f["permanent_drift"] for f, _ in pairs), default=0.0),
    }


def run_epistemic_suite(
    arena,
    trained: Light,
    untrained: Light,
    library: Library,
    episodes: list[EpistemicEpisode],
    *,
    no_dark_model: EpistemicLight | None = None,
    seed: int = 21,
) -> dict:
    """Evaluate all 6 paired conditions, 4 paired lifts, R4 abstention, and per-family metrics."""
    shallow_model = _shallow_clone(trained)
    no_dark = _zero_heads_clone(trained, seed) if no_dark_model is None else no_dark_model
    conditions = {
        "p1_omega_full": (trained, dict(hindsight=True, adapt_updates=14, active_cap=DIAGNOSIS_CAP, active_policy="active", consensus=True, untrained=False)),
        "no_recursion_shallow": (shallow_model, dict(hindsight=True, adapt_updates=14, active_cap=DIAGNOSIS_CAP, active_policy="active", consensus=False, untrained=False)),
        "no_tta": (trained, dict(hindsight=True, adapt_updates=0, active_cap=DIAGNOSIS_CAP, active_policy="active", consensus=True, untrained=False)),
        "no_active_falsification": (trained, dict(hindsight=True, adapt_updates=14, active_cap=DIAGNOSIS_CAP, active_policy="random", consensus=True, untrained=False)),
        "no_dark_p1": (no_dark, dict(hindsight=True, adapt_updates=14, active_cap=DIAGNOSIS_CAP, active_policy="active", consensus=True, untrained=False)),
        "untrained_search_only": (untrained, dict(hindsight=False, adapt_updates=0, active_cap=0, active_policy="active", consensus=True, untrained=True)),
    }
    results_by_cond: dict[str, list[dict]] = {}
    summary_by_cond: dict[str, dict] = {}
    for cond_name, (model, kwargs) in conditions.items():
        rows = [
            solve_epistemic_episode(arena, model, library, ep, seed=seed, **kwargs)
            for ep in episodes
        ]
        results_by_cond[cond_name] = rows
        summary_by_cond[cond_name] = _summarize_rows(rows, episodes)

    full_rows = results_by_cond["p1_omega_full"]
    lifts = {
        "+Active": _paired_lift(full_rows, results_by_cond["no_active_falsification"], family="active"),
        "+Dark P1": _paired_lift(full_rows, results_by_cond["no_dark_p1"], family="hostile"),
        "+TTA": _paired_lift(full_rows, results_by_cond["no_tta"], solvable_only=True),
        "+Recursion": _paired_lift(full_rows, results_by_cond["no_recursion_shallow"], solvable_only=True),
    }
    full_summary = summary_by_cond["p1_omega_full"]
    return {
        "conditions": summary_by_cond,
        "lifts": lifts,
        "r4_abstention": {
            "abstained": full_summary["r4_abstained"],
            "total": full_summary["r4_total"],
            "rate": full_summary["r4_rate"],
        },
        "per_family": full_summary["per_family"],
        "rows": results_by_cond,
    }
