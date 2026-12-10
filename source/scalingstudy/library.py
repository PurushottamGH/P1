"""Uniform-random corpus/splits, edit-distance gating, and organic MDL for P1-Omega v3.1.

No motif catalog is used for training or standard evaluation. The only named
sub-chains in this module are the four held-out diagnostic motifs, which are
banned from the training corpus and from uniform InDist/OOD sampling.
"""

from collections import Counter
from hashlib import sha256
import json
from random import Random
from typing import Iterable, Sequence

from version3.dsl import MAX_DEPTH, MAX_SIDE, PRIMITIVES, validate_program
from version3.library import (
    Library,
    TaskSpec,
    _COMPACT_EXPAND_SIZES,
    _EXPANDING_OPS,
    _SHAPE_CHANGING,
    _TRAIN_SIZES,
    _corpus_token_length,
    _draw_scene,
    _non_overlapping_pair_counts,
    _replace_pair,
    canonical_fingerprints,
    canonical_probe_grids,
)
from version3.worker import V3Arena


NUM_PRIMITIVES = len(PRIMITIVES)
SHAPE_CHANGING_OPS = frozenset(_SHAPE_CHANGING)
EXPANDING_OPS = frozenset(_EXPANDING_OPS)
TRAIN_SIZES = tuple(_TRAIN_SIZES)
COMPACT_EXPAND_SIZES = tuple(_COMPACT_EXPAND_SIZES)
OOD_SIZES = (
    (13, 13), (13, 17), (14, 16), (15, 15),
    (16, 18), (17, 14), (18, 17), (20, 20),
)

_HELDOUT_MOTIF_NAMES = (
    ("crop_to_nonzero_bbox", "pad_border(1)", "rot90"),
    ("gravity_down", "mirror_overlay_h", "swap_top2_colors"),
    ("outline_objects(1)", "fill_enclosed_holes(2)", "crop_to_nonzero_bbox"),
    ("recolor_largest_obj(2)", "recolor_smallest_obj(3)", "tile_h2"),
)
HELDOUT_MOTIF_NAMES = _HELDOUT_MOTIF_NAMES
HELDOUT_MOTIFS = tuple(
    tuple(PRIMITIVES.index(name) for name in motif) for motif in _HELDOUT_MOTIF_NAMES
)


def contains_subchain(seq: Sequence[int], sub: Sequence[int]) -> bool:
    seq_t, sub_t = tuple(seq), tuple(sub)
    if not sub_t or len(sub_t) > len(seq_t):
        return False
    return any(seq_t[i:i + len(sub_t)] == sub_t for i in range(len(seq_t) - len(sub_t) + 1))


def count_subchain(seq: Sequence[int], sub: Sequence[int]) -> int:
    seq_t, sub_t = tuple(seq), tuple(sub)
    if not sub_t or len(sub_t) > len(seq_t):
        return 0
    return sum(1 for i in range(len(seq_t) - len(sub_t) + 1) if seq_t[i:i + len(sub_t)] == sub_t)


def levenshtein(a: Sequence[int], b: Sequence[int]) -> int:
    a_t, b_t = tuple(a), tuple(b)
    if a_t == b_t:
        return 0
    if not a_t:
        return len(b_t)
    if not b_t:
        return len(a_t)
    prev = list(range(len(b_t) + 1))
    for i, ca in enumerate(a_t, 1):
        cur = [i] + [0] * len(b_t)
        for j, cb in enumerate(b_t, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = cur
    return prev[len(b_t)]


def min_edit_distance(seq: Sequence[int], corpus: Iterable[Sequence[int]]) -> int:
    best = 10 ** 9
    seq_t = tuple(seq)
    for cand in corpus:
        cand_t = tuple(cand)
        if abs(len(cand_t) - len(seq_t)) >= best:
            continue
        dist = levenshtein(seq_t, cand_t)
        if dist < best:
            best = dist
            if best == 0:
                break
    return best


class EditIndex:
    """Exact distance-<=1 index over a training corpus via wildcard keys."""

    def __init__(self, corpus: Iterable[Sequence[int]], num_primitives: int = NUM_PRIMITIVES):
        self.num_primitives = num_primitives
        self.corpus = tuple(dict.fromkeys(tuple(p) for p in corpus))
        self._by_len: dict[int, set[tuple[int, ...]]] = {}
        self._wild: dict[tuple[int, int, tuple[int, ...]], bool] = {}
        for prog in self.corpus:
            self._by_len.setdefault(len(prog), set()).add(prog)
            for pos in range(len(prog)):
                key = (len(prog), pos, prog[:pos] + prog[pos + 1:])
                self._wild[key] = True

    def within1(self, seq: Sequence[int]) -> bool:
        seq_t = tuple(seq)
        n = len(seq_t)
        if seq_t in self._by_len.get(n, set()):
            return True
        for pos in range(n):
            if (n, pos, seq_t[:pos] + seq_t[pos + 1:]) in self._wild:
                return True
        shorter = self._by_len.get(n - 1, set())
        for pos in range(n):
            if seq_t[:pos] + seq_t[pos + 1:] in shorter:
                return True
        longer = self._by_len.get(n + 1, set())
        if longer:
            for pos in range(n + 1):
                for val in range(self.num_primitives):
                    if seq_t[:pos] + (val,) + seq_t[pos:] in longer:
                        return True
        return False

    def min_distance(self, seq: Sequence[int]) -> int:
        return min_edit_distance(seq, self.corpus)


def sample_uniform_program(
    rng: Random,
    depth: int,
    *,
    num_primitives: int = NUM_PRIMITIVES,
    banned_subchains: Sequence[Sequence[int]] = (),
) -> tuple[int, ...]:
    banned = tuple(tuple(b) for b in banned_subchains)
    for _ in range(10000):
        prog = tuple(rng.randrange(num_primitives) for _ in range(depth))
        if not any(contains_subchain(prog, b) for b in banned):
            return prog
    raise RuntimeError("uniform sampler could not avoid banned sub-chains")


def estimate_output_dims(prog: Sequence[int], height: int, width: int) -> tuple[int, int]:
    h, w = height, width
    for op in prog:
        name = PRIMITIVES[op]
        if name.startswith("pad_border("):
            k = int(name[name.index("(") + 1:-1])
            h += 2 * k
            w += 2 * k
        elif name == "tile_h2":
            w *= 2
        elif name == "tile_v2":
            h *= 2
        elif name in ("tile_2x2", "scale_2x"):
            h *= 2
            w *= 2
        elif name in ("rot90", "rot270", "transpose"):
            h, w = w, h
    return h, w


def _probe_context(probes) -> bytes:
    return sha256(json.dumps(probes, separators=(",", ":")).encode("ascii")).digest()


def _filter_uniform_by_depth(arena: V3Arena, rng: Random, probes, forbidden_fps, targets) -> dict:
    probe_ctx = _probe_context(probes)
    seen_fps = set(forbidden_fps)
    filtered: dict[int, list[tuple[tuple[int, ...], str]]] = {d: [] for d in targets}
    for depth, target in targets.items():
        while len(filtered[depth]) < target:
            batch_all = [
                sample_uniform_program(rng, depth, banned_subchains=HELDOUT_MOTIFS)
                for _ in range(120)
            ]
            for start in range(0, len(batch_all), 12):
                batch = tuple(batch_all[start:start + 12])
                res = arena.evaluate(batch, probes)
                noop_set = set(res.noop_programs)
                for prog, row in zip(batch, res.outputs):
                    if prog in noop_set:
                        continue
                    if any(out == inp for inp, out in zip(probes, row)):
                        continue
                    fp = sha256(probe_ctx + json.dumps(row, separators=(",", ":")).encode("ascii")).hexdigest()
                    if fp in seen_fps:
                        continue
                    seen_fps.add(fp)
                    filtered[depth].append((prog, fp))
                    if len(filtered[depth]) >= target:
                        break
                if len(filtered[depth]) >= target:
                    break
    return filtered


def _pick_size(rng: Random, prog, sizes, offset: int) -> tuple[int, int] | None:
    for j in range(len(sizes)):
        size = sizes[(offset + j) % len(sizes)]
        h, w = estimate_output_dims(prog, size[0], size[1])
        if h <= MAX_SIDE and w <= MAX_SIDE:
            return size
    return None


def generate_corpus_and_splits(arena: V3Arena, seed: int = 21) -> dict:
    """Generate uniform train laws and uniform/held-out-motif eval splits (all fingerprint-disjoint)."""
    rng = Random(seed)
    probes = canonical_probe_grids()
    probe_ctx = _probe_context(probes)
    identity_fp = sha256(probe_ctx + json.dumps(probes, separators=(",", ":")).encode("ascii")).hexdigest()
    depth1_progs = tuple((i,) for i in range(NUM_PRIMITIVES))
    depth1_fps = canonical_fingerprints(arena, depth1_progs)
    forbidden_fps = {identity_fp} | set(depth1_fps)
    used_fps = set(forbidden_fps)

    # 1. Uniform training laws, balanced depths 2..5 (1600/depth pool, >=6000 retained).
    targets = {2: 1600, 3: 1600, 4: 1600, 5: 1600}
    filtered_by_depth = _filter_uniform_by_depth(arena, rng, probes, forbidden_fps, targets)
    filtered = [item for depth in (2, 3, 4, 5) for item in filtered_by_depth[depth]]
    train_laws: list[TaskSpec] = []
    train_fps: set[str] = set()
    two_exp = [(p, fp) for p, fp in filtered if sum(op in _EXPANDING_OPS for op in p) >= 2]
    one_exp = [(p, fp) for p, fp in filtered if sum(op in _EXPANDING_OPS for op in p) == 1]
    regular = [(p, fp) for p, fp in filtered if not any(op in _EXPANDING_OPS for op in p)]
    grouped: list[tuple[list[tuple[tuple[int, ...], str]], tuple[int, int]]] = []
    for i in range(0, len(two_exp), 12):
        grouped.append((two_exp[i:i + 12], (4, 4)))
    for i in range(0, len(one_exp), 12):
        grouped.append((one_exp[i:i + 12], COMPACT_EXPAND_SIZES[(i // 12) % len(COMPACT_EXPAND_SIZES)]))
    for i in range(0, len(regular), 12):
        grouped.append((regular[i:i + 12], TRAIN_SIZES[(i // 12) % len(TRAIN_SIZES)]))
    rng.shuffle(grouped)
    for chunk, size in grouped:
        shared_inputs = tuple(_draw_scene(rng, size[0], size[1]) for _ in range(4))
        batch_progs = tuple(p for p, _ in chunk)
        eval_res = arena.evaluate(batch_progs, shared_inputs)
        noop_set = set(eval_res.noop_programs)
        for (prog, fp), outs in zip(chunk, eval_res.outputs):
            if prog in noop_set or fp in used_fps:
                continue
            if any(out == inp for inp, out in zip(shared_inputs, outs)):
                continue
            if any(len(out) > MAX_SIDE or len(out[0]) > MAX_SIDE for out in outs):
                continue
            used_fps.add(fp)
            train_fps.add(fp)
            train_laws.append(TaskSpec(
                task_id=f"train_{len(train_laws):05d}", split="train", size=size,
                depth=len(prog), program=prog,
                examples=tuple((shared_inputs[k], outs[k]) for k in range(3)),
                test_input=shared_inputs[3], test_output=outs[3],
            ))
    if len(train_laws) < 6000:
        raise RuntimeError(f"generated only {len(train_laws)} train laws; expected >=6000")
    train_programs = [law.program for law in train_laws]
    for prog in train_programs:
        for motif in HELDOUT_MOTIFS:
            if contains_subchain(prog, motif):
                raise RuntimeError("held-out motif leaked into training corpus")

    edit_index = EditIndex(train_programs)
    min_edits: dict[str, int] = {}

    def accept_task(task_id, split_name, size, prog, task_inputs, outs):
        return TaskSpec(
            task_id=task_id, split=split_name, size=size, depth=len(prog), program=prog,
            examples=tuple((task_inputs[k], outs[k]) for k in range(3)),
            test_input=task_inputs[3], test_output=outs[3],
        )

    def check_candidate(prog, size):
        """Return (fp, inputs, outs) or None if the candidate is degenerate/overlapping."""
        fp = canonical_fingerprints(arena, (prog,))[0]
        if fp in used_fps:
            return None
        task_inputs = tuple(_draw_scene(rng, size[0], size[1]) for _ in range(4))
        res = arena.evaluate((prog,), task_inputs)
        if prog in res.noop_programs:
            return None
        outs = res.outputs[0]
        if any(out == inp for inp, out in zip(task_inputs, outs)):
            return None
        if any(len(out) > MAX_SIDE or len(out[0]) > MAX_SIDE for out in outs):
            return None
        d1_outputs = arena.evaluate(depth1_progs, task_inputs[:3]).outputs
        if any(row == outs[:3] for row in d1_outputs):
            return None
        return fp, task_inputs, outs

    def sample_split(split_name, depth_counts, sizes, *, enforce_dist3_quota=False):
        tasks: list[TaskSpec] = []
        split_fps: set[str] = set()
        dist3_count = 0
        for depth, needed in depth_counts.items():
            found = 0
            attempts = 0
            while found < needed:
                attempts += 1
                if attempts > 300000:
                    raise RuntimeError(f"could not sample {split_name} depth={depth}")
                prog = sample_uniform_program(rng, depth, banned_subchains=HELDOUT_MOTIFS)
                exact_dist = None
                if depth >= 3:
                    if edit_index.within1(prog):
                        continue
                    if enforce_dist3_quota and depth == 5 and dist3_count < 10:
                        exact_dist = edit_index.min_distance(prog)
                        if exact_dist < 3:
                            continue
                size = _pick_size(rng, prog, sizes, len(tasks) + found)
                if size is None:
                    continue
                checked = check_candidate(prog, size)
                if checked is None:
                    continue
                fp, task_inputs, outs = checked
                if exact_dist is None:
                    exact_dist = edit_index.min_distance(prog)
                if exact_dist < 3:
                    pass
                elif depth >= 3:
                    dist3_count += 1
                used_fps.add(fp)
                split_fps.add(fp)
                task_id = f"{split_name}_d{depth}_{found:02d}"
                min_edits[task_id] = int(exact_dist)
                tasks.append(accept_task(task_id, split_name, size, prog, task_inputs, outs))
                found += 1
        return tasks, split_fps

    indist, indist_fps = sample_split(
        "indist", {2: 12, 3: 12, 4: 12, 5: 12}, TRAIN_SIZES, enforce_dist3_quota=True,
    )
    ood, ood_fps = sample_split("ood", {2: 8, 3: 8, 4: 8}, OOD_SIZES)

    # Held-out-motif diagnostic: 4 exact depth-3 motifs + 8 depth-4 motif extensions.
    heldout: list[TaskSpec] = []
    heldout_fps: set[str] = set()
    def try_append_heldout(prog) -> bool:
        size = _pick_size(rng, prog, TRAIN_SIZES, len(heldout))
        if size is None:
            return False
        checked = check_candidate(prog, size)
        if checked is None:
            return False
        fp, task_inputs, outs = checked
        used_fps.add(fp)
        heldout_fps.add(fp)
        task_id = f"heldout_{len(heldout):02d}"
        min_edits[task_id] = int(edit_index.min_distance(prog))
        heldout.append(accept_task(task_id, "heldout_motif", size, prog, task_inputs, outs))
        return True

    # Three tasks per motif: prefer the exact depth-3 motif (redrawn inputs on
    # accidental degeneracies); if its canonical fingerprint collides with a
    # training-equivalent program, fall back to depth-4 motif extensions so the
    # motif itself remains strictly held out with 0 training occurrences.
    for idx, motif in enumerate(HELDOUT_MOTIFS):
        motif_tasks = 0
        for _attempt in range(3):
            if try_append_heldout(tuple(motif)):
                motif_tasks += 1
                break
        variant = 0
        while motif_tasks < 3:
            accepted = False
            for _attempt in range(200):
                extra = rng.randrange(NUM_PRIMITIVES)
                prog = tuple(motif) + (extra,) if (idx + variant) % 2 == 0 else (extra,) + tuple(motif)
                if try_append_heldout(prog):
                    accepted = True
                    break
            if not accepted:
                raise RuntimeError(f"could not sample held-out motif variant for motif {idx}")
            motif_tasks += 1
            variant += 1
    if len(heldout) != 12:
        raise RuntimeError(f"held-out motif split has {len(heldout)} tasks; expected 12")

    overlap_count = (
        len(train_fps & indist_fps) + len(train_fps & ood_fps)
        + len(train_fps & heldout_fps) + len(indist_fps & ood_fps)
        + len(indist_fps & heldout_fps) + len(ood_fps & heldout_fps)
    )
    heldout_occurrences = {
        "|".join(_HELDOUT_MOTIF_NAMES[i]): sum(count_subchain(p, HELDOUT_MOTIFS[i]) for p in train_programs)
        for i in range(len(HELDOUT_MOTIFS))
    }
    return {
        "train_laws": train_laws,
        "indist": indist,
        "ood": ood,
        "heldout_motif": heldout,
        "fingerprints": {
            "train_laws": train_fps, "indist": indist_fps,
            "ood": ood_fps, "heldout_motif": heldout_fps,
        },
        "overlap_count": overlap_count,
        "min_edit_distances": min_edits,
        "heldout_motif_train_occurrences": heldout_occurrences,
    }


def learn_organic_library(
    programs: Sequence[Sequence[int]],
    *,
    max_m1: int = 8,
    max_m2: int = 8,
) -> tuple[Library, dict]:
    """Exact greedy 2-round MDL with no forced macro counts (14-bit definitions, 7-bit tokens)."""
    raw_progs = [validate_program(p) for p in programs]
    if not raw_progs:
        raise ValueError("learn_organic_library requires at least one program")
    weighted_raw = list(Counter(raw_progs).items())
    initial_tokens = sum(len(p) * w for p, w in weighted_raw)
    initial_bits = 3 * len(raw_progs) + 7 * initial_tokens
    defs: list[tuple[int, int]] = []
    macro_stats: list[dict] = []
    working = list(weighted_raw)
    current_lib = Library(defs)
    current_tokens = initial_tokens
    current_bits = initial_bits

    for _ in range(max_m1):
        pair_counts = _non_overlapping_pair_counts(working)
        candidates = sorted(
            ((7 * cnt - 14, cnt, pair) for pair, cnt in pair_counts.items()
             if pair[0] < NUM_PRIMITIVES and pair[1] < NUM_PRIMITIVES and 7 * cnt - 14 > 0),
            key=lambda item: (-item[0], item[2]),
        )
        chosen = None
        for _gain, _cnt, pair in candidates[:6]:
            cand_lib = Library(defs + [pair])
            new_tokens = _corpus_token_length(cand_lib, weighted_raw)
            exact_gain = 7 * (current_tokens - new_tokens) - 14
            if exact_gain > 0:
                chosen = (pair, cand_lib, new_tokens, current_tokens - new_tokens, exact_gain)
                break
        if chosen is None:
            break
        pair, current_lib, new_tokens, tokens_saved, exact_gain = chosen
        new_tok = NUM_PRIMITIVES + len(defs)
        defs.append(pair)
        working = [(_replace_pair(seq, pair, new_tok), w) for seq, w in working]
        current_tokens = new_tokens
        current_bits -= exact_gain
        macro_stats.append({
            "id": new_tok, "tokens": list(pair), "expanded": list(current_lib.expand(new_tok)),
            "round": 1, "tokens_saved": int(tokens_saved), "bits_saved": int(exact_gain),
        })

    m1 = len(defs)
    bits_after_r1 = current_bits
    r1_limit = NUM_PRIMITIVES + m1
    for _ in range(max_m2):
        pair_counts = _non_overlapping_pair_counts(working)
        candidates = sorted(
            ((7 * cnt - 14, cnt, pair) for pair, cnt in pair_counts.items()
             if pair[0] < r1_limit and pair[1] < r1_limit
             and (pair[0] >= NUM_PRIMITIVES or pair[1] >= NUM_PRIMITIVES)
             and 3 <= len(current_lib.expand(pair[0])) + len(current_lib.expand(pair[1])) <= 4
             and 7 * cnt - 14 > 0),
            key=lambda item: (-item[0], item[2]),
        )
        chosen = None
        for _gain, _cnt, pair in candidates[:6]:
            cand_lib = Library(defs + [pair])
            new_tokens = _corpus_token_length(cand_lib, weighted_raw)
            exact_gain = 7 * (current_tokens - new_tokens) - 14
            if exact_gain > 0:
                chosen = (pair, cand_lib, new_tokens, current_tokens - new_tokens, exact_gain)
                break
        if chosen is None:
            break
        pair, current_lib, new_tokens, tokens_saved, exact_gain = chosen
        new_tok = NUM_PRIMITIVES + len(defs)
        defs.append(pair)
        working = [(_replace_pair(seq, pair, new_tok), w) for seq, w in working]
        current_tokens = new_tokens
        current_bits -= exact_gain
        macro_stats.append({
            "id": new_tok, "tokens": list(pair), "expanded": list(current_lib.expand(new_tok)),
            "round": 2, "tokens_saved": int(tokens_saved), "bits_saved": int(exact_gain),
        })

    report = {
        "round1_bits_saved": int(initial_bits - bits_after_r1),
        "round2_bits_saved": int(bits_after_r1 - current_bits),
        "total_bits_saved": int(initial_bits - current_bits),
        "m1": m1,
        "m2": len(defs) - m1,
        "nested_count": sum(1 for m in current_lib.macros if m.round == 2),
        "macros": macro_stats,
        "initial_bits": int(initial_bits),
        "final_bits": int(current_bits),
        "vocab_size": current_lib.vocab_size,
    }
    return current_lib, report


def wilson_interval(correct: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if total <= 0:
        return 0.0, 1.0
    p = correct / total
    denom = 1.0 + z * z / total
    center = (p + z * z / (2 * total)) / denom
    half = (z / denom) * ((p * (1 - p) / total + z * z / (4 * total * total)) ** 0.5)
    return max(0.0, center - half), min(1.0, center + half)
