"""Macro library learning (2-round MDL), corpus generation, and training transitions for P1-Omega V3.0."""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
from random import Random
from typing import Iterable, Mapping, Sequence

from .brain import MAX_VOCAB, Transition
from .dsl import Example, Grid, MAX_DEPTH, MAX_SIDE, PRIMITIVES, Program, validate_grid, validate_program
from .worker import V3Arena


NUM_PRIMITIVES = len(PRIMITIVES)
MAX_MACROS = MAX_VOCAB - NUM_PRIMITIVES
_PRIM_INDEX = {name: idx for idx, name in enumerate(PRIMITIVES)}

_PROBE_SHAPES = ((4, 4), (7, 9), (10, 6), (12, 12))
_TRAIN_SIZES = (
    (4, 4), (4, 7), (5, 5), (5, 8), (6, 6), (6, 10),
    (7, 9), (8, 5), (8, 8), (9, 7), (10, 6), (10, 10),
    (11, 8), (12, 9), (12, 12),
)
_COMPACT_EXPAND_SIZES = ((4, 4), (4, 5), (5, 5), (5, 6), (6, 6))
_EXPANDING_OPS = frozenset(
    idx for idx, name in enumerate(PRIMITIVES)
    if name.startswith(("pad_border", "tile_", "scale_"))
)
_OOD_SIZES = (
    (13, 15), (14, 14), (15, 18), (16, 13),
    (17, 19), (18, 16), (19, 20), (20, 17),
)

_SHAPE_CHANGING = frozenset(
    idx for idx, name in enumerate(PRIMITIVES)
    if name in ("rot90", "rot270", "transpose", "crop_to_nonzero_bbox",
                "tile_h2", "tile_v2", "tile_2x2", "scale_2x",
                "extract_largest_obj_bbox", "extract_smallest_obj_bbox")
    or name.startswith("pad_border(")
)


@dataclass(frozen=True)
class Macro:
    id: int
    tokens: tuple[int, ...]
    expanded: tuple[int, ...]
    round: int


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    split: str
    size: tuple[int, int]
    depth: int
    program: tuple[int, ...]
    examples: tuple[Example, ...]
    test_input: Grid
    test_output: Grid


class Library:
    """Two-round nested binary macro library over the 58 V3 primitives."""

    def __init__(self, definitions: Sequence[tuple[int, int]] = ()):
        raw_defs = tuple((int(a), int(b)) for a, b in definitions)
        if len(raw_defs) > MAX_MACROS:
            raise ValueError(f"at most {MAX_MACROS} macros allowed, got {len(raw_defs)}")
        macros: list[Macro] = []
        expanded_table: list[tuple[int, ...]] = [(i,) for i in range(NUM_PRIMITIVES)]
        rounds_table: list[int] = [0] * NUM_PRIMITIVES

        for idx, (left, right) in enumerate(raw_defs):
            token_id = NUM_PRIMITIVES + idx
            if not (0 <= left < token_id and 0 <= right < token_id):
                raise ValueError(f"invalid macro child token in definition {(left, right)}")
            if rounds_table[left] == 2 or rounds_table[right] == 2:
                raise ValueError("R2-in-R2 nested macros are not allowed")
            expanded = expanded_table[left] + expanded_table[right]
            macro_round = 1 if (left < NUM_PRIMITIVES and right < NUM_PRIMITIVES) else 2
            if macro_round == 1 and len(expanded) != 2:
                raise ValueError("Round 1 macros must expand to 2 primitives")
            if macro_round == 2 and not (3 <= len(expanded) <= 4):
                raise ValueError("Round 2 macros must expand to 3 or 4 primitives")
            if macro_round == 1 and any(m.round == 2 for m in macros):
                raise ValueError("Round 1 macros must precede Round 2 macros")
            macros.append(Macro(id=token_id, tokens=(left, right), expanded=expanded, round=macro_round))
            expanded_table.append(expanded)
            rounds_table.append(macro_round)

        self._definitions = raw_defs
        self._macros = tuple(macros)
        self._expanded = tuple(expanded_table)
        self._rounds = tuple(rounds_table)
        self._vocab_size = NUM_PRIMITIVES + len(self._macros)
        self._round1_count = sum(1 for m in self._macros if m.round == 1)
        self._round2_count = sum(1 for m in self._macros if m.round == 2)
        self._by_expanded: dict[tuple[int, ...], list[int]] = {}
        for tok, exp in enumerate(self._expanded):
            self._by_expanded.setdefault(exp, []).append(tok)

    @property
    def definitions(self) -> tuple[tuple[int, int], ...]:
        return self._definitions

    @property
    def macros(self) -> tuple[Macro, ...]:
        return self._macros

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    @property
    def round1_count(self) -> int:
        return self._round1_count

    @property
    def round2_count(self) -> int:
        return self._round2_count

    def expand(self, tok_or_seq: int | Sequence[int] | Iterable[int]) -> tuple[int, ...]:
        if isinstance(tok_or_seq, int):
            if not 0 <= tok_or_seq < self._vocab_size:
                raise ValueError(f"token ID {tok_or_seq} out of range 0..{self._vocab_size - 1}")
            return self._expanded[tok_or_seq]
        out: list[int] = []
        for tok in tok_or_seq:
            if not isinstance(tok, int) or not 0 <= tok < self._vocab_size:
                raise ValueError(f"token ID {tok!r} out of range 0..{self._vocab_size - 1}")
            out.extend(self._expanded[tok])
        return tuple(out)

    def token_cost(self, tok: int) -> int:
        if not 0 <= tok < self._vocab_size:
            raise ValueError(f"token ID {tok} out of range 0..{self._vocab_size - 1}")
        return len(self._expanded[tok])

    def tokenize(self, prog: Sequence[int]) -> tuple[int, ...]:
        primitives = self.expand(prog)
        n = len(primitives)
        if n == 0:
            return ()
        dp: list[tuple[int, ...]] = [() for _ in range(n + 1)]
        for i in range(n - 1, -1, -1):
            best: tuple[int, ...] | None = None
            max_span = min(4, n - i)
            for span in range(1, max_span + 1):
                sub = primitives[i:i + span]
                for tok in self._by_expanded.get(sub, ()):
                    cand = (tok,) + dp[i + span]
                    if best is None or (len(cand), cand) < (len(best), best):
                        best = cand
            assert best is not None
            dp[i] = best
        return dp[0]

    def to_dict(self) -> dict:
        return {
            "vocab_size": self._vocab_size,
            "round1_count": self._round1_count,
            "round2_count": self._round2_count,
            "definitions": [list(pair) for pair in self._definitions],
            "macros": [
                {
                    "id": m.id,
                    "tokens": list(m.tokens),
                    "expanded": list(m.expanded),
                    "round": m.round,
                }
                for m in self._macros
            ],
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, object]) -> "Library":
        defs = tuple((int(a), int(b)) for a, b in d["definitions"])  # type: ignore[index,attr-defined]
        lib = cls(defs)
        if "vocab_size" in d and int(d["vocab_size"]) != lib.vocab_size:  # type: ignore[arg-type]
            raise ValueError("serialized vocab_size does not match definitions")
        return lib


def _draw_scene(rng: Random, height: int, width: int, *, ensure_hole: bool = False) -> Grid:
    """Create an asymmetric, multi-object grid with distinct object sizes and colors."""
    grid = [[0] * width for _ in range(height)]
    # Primary palette emphasizes 1..4 (primitive parameters) plus 5..9 for color diversity.
    palette = [1, 2, 3, 4, rng.choice((5, 6, 7, 8, 9))]
    rng.shuffle(palette)

    # 1) Place a larger object or hollow ring (3x3 or 4x4) in one quadrant.
    ring_h = 3 if height < 6 else rng.choice((3, 4))
    ring_w = 3 if width < 6 else rng.choice((3, 4))
    ry = rng.randint(0, max(0, height - ring_h))
    rx = rng.randint(0, max(0, width - ring_w))
    c_main = palette[0]
    make_hole = ensure_hole or (rng.random() < 0.55)
    for dy in range(ring_h):
        for dx in range(ring_w):
            is_inner = (0 < dy < ring_h - 1) and (0 < dx < ring_w - 1)
            if make_hole and is_inner:
                continue
            grid[ry + dy][rx + dx] = c_main
    if make_hole and ry + ring_h - 1 < height and rx + ring_w - 1 < width:
        # Break symmetry slightly with a 1-cell protrusion if space allows.
        if rx + ring_w < width and grid[ry][rx + ring_w] == 0:
            grid[ry][rx + ring_w] = c_main

    # 2) Place a medium L-shaped or bar object (3..4 cells) in a free spot.
    c_med = palette[1]
    placed_med = False
    for _ in range(25):
        my = rng.randint(0, max(0, height - 2))
        mx = rng.randint(0, max(0, width - 2))
        shape = ((0, 0), (1, 0), (1, 1)) if rng.random() < 0.6 else ((0, 0), (0, 1), (1, 0))
        cells = [(my + dy, mx + dx) for dy, dx in shape if my + dy < height and mx + dx < width]
        if len(cells) >= 2 and all(grid[y][x] == 0 for y, x in cells):
            for y, x in cells:
                grid[y][x] = c_med
            placed_med = True
            break
    if not placed_med:
        for y in range(height):
            for x in range(width):
                if grid[y][x] == 0:
                    grid[y][x] = c_med
                    break
            else:
                continue
            break

    # 3) Place 1-2 smaller objects / connectors using colors 3, 4, and accent color.
    extra_colors = [palette[2], palette[3], palette[4]]
    for idx_obj, c_small in enumerate(extra_colors):
        if idx_obj == 2 and height * width <= 20:
            break
        for _ in range(20):
            sy = rng.randint(0, height - 1)
            sx = rng.randint(0, width - 1)
            if grid[sy][sx] != 0:
                continue
            # Prefer a 1-cell or 2-cell tiny object; occasionally align same color for connect_same_color_hv.
            grid[sy][sx] = c_small
            if idx_obj == 0 and sx + 2 < width and grid[sy][sx + 1] == 0 and grid[sy][sx + 2] == 0 and rng.random() < 0.7:
                grid[sy][sx + 2] = c_small
            elif idx_obj == 1 and sy + 2 < height and grid[sy + 1][sx] == 0 and grid[sy + 2][sx] == 0 and rng.random() < 0.6:
                grid[sy + 2][sx] = c_small
            break

    # Break any accidental symmetry by adding a unique marker pixel near a corner if needed.
    g = tuple(map(tuple, grid))
    if g == tuple(row[::-1] for row in g) or g == g[::-1]:
        for y in range(height):
            for x in range(width):
                if grid[y][x] == 0:
                    grid[y][x] = palette[-1]
                    return validate_grid(grid)
    return validate_grid(grid)


def canonical_probe_grids(seed: int = 21) -> tuple[Grid, ...]:
    """Return 4 deterministic asymmetric multi-object grids across 4x4, 7x9, 10x6, and 12x12."""
    rng = Random(seed)
    return tuple(
        _draw_scene(rng, h, w, ensure_hole=(idx >= 1))
        for idx, (h, w) in enumerate(_PROBE_SHAPES)
    )


def _compute_fingerprints(grids: tuple[Grid, ...], outputs: Sequence[tuple[Grid, ...]]) -> tuple[str, ...]:
    context = sha256(json.dumps(grids, separators=(",", ":")).encode("ascii")).digest()
    return tuple(
        sha256(context + json.dumps(row, separators=(",", ":")).encode("ascii")).hexdigest()
        for row in outputs
    )


def canonical_fingerprints(arena: V3Arena, programs: Sequence[tuple[int, ...]]) -> tuple[str, ...]:
    """Compute canonical 4-grid behavioral SHA-256 fingerprints via the V3 AppContainer."""
    probes = canonical_probe_grids()
    progs = tuple(validate_program(p) for p in programs)
    if not progs:
        return ()
    fps: list[str] = []
    for start in range(0, len(progs), 12):
        fps.extend(arena.fingerprints(progs[start:start + 12], probes))
    return tuple(fps)


def _build_motif_catalog() -> tuple[tuple[tuple[int, int], ...], tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...]]:
    """Define structured bigram motifs and depth-3/4 nested motif combinations."""
    p = _PRIM_INDEX
    bigrams = (
        (p["crop_to_nonzero_bbox"], p["pad_border(1)"]),
        (p["gravity_down"], p["mirror_overlay_h"]),
        (p["keep_largest_obj"], p["extract_largest_obj_bbox"]),
        (p["outline_objects(1)"], p["fill_enclosed_holes(2)"]),
        (p["connect_same_color_hv"], p["swap_top2_colors"]),
        (p["recolor_largest_obj(2)"], p["recolor_smallest_obj(3)"]),
        (p["shift_right"], p["border_fill(1)"]),
        (p["rot90"], p["flip_v"]),
        (p["extract_smallest_obj_bbox"], p["scale_2x"]),
        (p["invert_nonzero"], p["recolor_max(4)"]),
        (p["move_largest_obj_up"], p["outline_objects(2)"]),
        (p["gravity_left"], p["tile_h2"]),
    )
    nested_d3 = (
        (*bigrams[0], p["rot90"]),
        (*bigrams[1], p["swap_top2_colors"]),
        (*bigrams[3], p["crop_to_nonzero_bbox"]),
        (*bigrams[5], p["mirror_overlay_h"]),
    )
    nested_d4 = (
        (*bigrams[2], *bigrams[0]),
        (*bigrams[5], *bigrams[3]),
        (*bigrams[7], *bigrams[6]),
        (*bigrams[4], *bigrams[9]),
    )
    return bigrams, nested_d3, nested_d4


_INVOLUTION_PAIRS = frozenset({
    ("flip_h", "flip_h"), ("flip_v", "flip_v"), ("transpose", "transpose"),
    ("rot90", "rot270"), ("rot270", "rot90"), ("rot180", "rot180"),
    ("swap_top2_colors", "swap_top2_colors"), ("invert_nonzero", "invert_nonzero"),
    ("shift_up", "shift_down"), ("shift_down", "shift_up"),
    ("shift_left", "shift_right"), ("shift_right", "shift_left"),
    ("move_largest_obj_up", "move_largest_obj_down"),
    ("move_largest_obj_down", "move_largest_obj_up"),
    ("move_largest_obj_left", "move_largest_obj_right"),
    ("move_largest_obj_right", "move_largest_obj_left"),
})
_IDEMPOTENT_NAMES = frozenset({
    "gravity_down", "gravity_up", "gravity_left", "gravity_right",
    "mirror_overlay_h", "mirror_overlay_v", "crop_to_nonzero_bbox",
    "extract_largest_obj_bbox", "extract_smallest_obj_bbox",
    "keep_largest_obj", "keep_smallest_obj", "connect_same_color_hv",
}) | {f"recolor_largest_obj({c})" for c in range(1, 5)} \
  | {f"recolor_smallest_obj({c})" for c in range(1, 5)} \
  | {f"fill_enclosed_holes({c})" for c in range(1, 3)} \
  | {f"border_fill({c})" for c in range(1, 4)} \
  | {f"mask_keep_color({c})" for c in range(1, 4)} \
  | {f"recolor_max({c})" for c in range(1, 5)}


def _has_obvious_cancel(prog: tuple[int, ...]) -> bool:
    for a, b in zip(prog, prog[1:]):
        na, nb = PRIMITIVES[a], PRIMITIVES[b]
        if (na, nb) in _INVOLUTION_PAIRS:
            return True
        if a == b and na in _IDEMPOTENT_NAMES:
            return True
        if na == "remove_largest_obj" and nb in ("keep_largest_obj", "extract_largest_obj_bbox"):
            return True
    return False


def _generate_candidate_programs(seed: int) -> list[tuple[int, ...]]:
    """Generate structured + diverse depth 2..5 programs covering all 58 primitives."""
    rng = Random(seed + 101)
    bigrams, nested_d3, nested_d4 = _build_motif_catalog()
    seen: set[tuple[int, ...]] = set()
    by_depth: dict[int, list[tuple[int, ...]]] = {2: [], 3: [], 4: [], 5: []}

    def add(prog: tuple[int, ...]):
        if prog in seen or _has_obvious_cancel(prog):
            return
        seen.add(prog)
        by_depth[len(prog)].append(prog)

    # Depth 2: motifs + systematic all-primitive coverage + random pairs.
    for bg in bigrams:
        add(bg)
    for p0 in range(NUM_PRIMITIVES):
        others = list(range(NUM_PRIMITIVES))
        rng.shuffle(others)
        for p1 in others[:24]:
            add((p0, p1))
            add((p1, p0))

    # Depth 3: nested d3 motifs + bigram+prim pairs + structured compositions.
    for t3 in nested_d3:
        add(t3)
    for bg in bigrams:
        prims_sample = list(range(NUM_PRIMITIVES))
        rng.shuffle(prims_sample)
        for p in prims_sample[:42]:
            add((*bg, p))
            add((p, *bg))
    all_prims = list(range(NUM_PRIMITIVES))
    for _ in range(8000):
        if len(by_depth[3]) >= 1900:
            break
        p0 = all_prims[len(by_depth[3]) % NUM_PRIMITIVES]
        bg = rng.choice(bigrams)
        add((*bg, p0) if rng.random() < 0.5 else (p0, *bg))
        if len(by_depth[3]) < 1900:
            add((p0, rng.randrange(NUM_PRIMITIVES), rng.randrange(NUM_PRIMITIVES)))

    # Depth 4: nested d4 motifs + bigram pairs / d3 + bridged bigrams + balanced random 4-tuples.
    for t4 in nested_d4:
        add(t4)
    for b1 in bigrams:
        for b2 in bigrams[:8]:
            add((*b1, *b2))
    for t3 in nested_d3:
        prims_sample = list(range(NUM_PRIMITIVES))
        rng.shuffle(prims_sample)
        for p in prims_sample[:34]:
            add((*t3, p))
            add((p, *t3))
    for bg in bigrams:
        for _ in range(150):
            add((rng.randrange(NUM_PRIMITIVES), *bg, rng.randrange(NUM_PRIMITIVES)))
    for _ in range(5000):
        if len(by_depth[4]) >= 1900:
            break
        p0 = all_prims[len(by_depth[4]) % NUM_PRIMITIVES]
        bg = rng.choice(bigrams)
        r = rng.random()
        if r < 0.34:
            add((p0, rng.randrange(NUM_PRIMITIVES), *bg))
        elif r < 0.67:
            add((*bg, p0, rng.randrange(NUM_PRIMITIVES)))
        else:
            add((p0, *bg, rng.randrange(NUM_PRIMITIVES)))
    for _ in range(4000):
        if len(by_depth[4]) >= 2450:
            break
        p0 = all_prims[len(by_depth[4]) % NUM_PRIMITIVES]
        add((p0, rng.randrange(NUM_PRIMITIVES), rng.randrange(NUM_PRIMITIVES), rng.randrange(NUM_PRIMITIVES)))

    # Depth 5: prioritize all 58 primitive extensions around nested_d4 first so tokens 74..77 are well balanced.
    for t4 in nested_d4:
        prims_sample = list(range(NUM_PRIMITIVES))
        rng.shuffle(prims_sample)
        for p in prims_sample:
            add((*t4, p))
            add((p, *t4))
    nested_d4_bucket = list(by_depth[5])
    by_depth[5].clear()
    rng.shuffle(nested_d4_bucket)
    other_d5: list[tuple[int, ...]] = []
    for t3 in nested_d3:
        for _ in range(260):
            for seq in (
                (rng.randrange(NUM_PRIMITIVES), *t3, rng.randrange(NUM_PRIMITIVES)),
                (*t3, rng.randrange(NUM_PRIMITIVES), rng.randrange(NUM_PRIMITIVES)),
                (rng.randrange(NUM_PRIMITIVES), rng.randrange(NUM_PRIMITIVES), *t3),
            ):
                if seq not in seen and not _has_obvious_cancel(seq):
                    seen.add(seq)
                    other_d5.append(seq)
    for bg in bigrams:
        for _ in range(180):
            b2 = rng.choice(bigrams)
            seq = (*bg, rng.randrange(NUM_PRIMITIVES), *b2)
            if seq not in seen and not _has_obvious_cancel(seq):
                seen.add(seq)
                other_d5.append(seq)
    rng.shuffle(other_d5)
    by_depth[5] = (nested_d4_bucket + other_d5)[:2800]

    # Interleave depths so filtering preserves balanced counts (keeping nested_d4 near front of depth 5).
    candidates: list[tuple[int, ...]] = []
    for d in (2, 3, 4):
        rng.shuffle(by_depth[d])
    buckets = [by_depth[d] for d in (2, 3, 4, 5)]
    max_len = max(map(len, buckets))
    for i in range(max_len):
        for bucket in buckets:
            if i < len(bucket):
                candidates.append(bucket[i])
    return candidates


def _filter_unique_programs(
    arena: V3Arena,
    candidates: Sequence[tuple[int, ...]],
    probes: tuple[Grid, ...],
    forbidden_fps: set[str],
    *,
    target_count: int,
    min_per_depth: Mapping[int, int] | None = None,
) -> list[tuple[tuple[int, ...], str]]:
    """Evaluate candidates in 12-program batches on canonical probes and retain unique non-degenerate laws."""
    probe_ctx = sha256(json.dumps(probes, separators=(",", ":")).encode("ascii")).digest()
    selected: list[tuple[tuple[int, ...], str]] = []
    seen_fps = set(forbidden_fps)
    depth_counts: Counter[int] = Counter()

    for start in range(0, len(candidates), 12):
        batch = candidates[start:start + 12]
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
            selected.append((prog, fp))
            depth_counts[len(prog)] += 1
        if len(selected) >= target_count:
            if min_per_depth is None or all(depth_counts[d] >= req for d, req in min_per_depth.items()):
                break
    return selected


def _build_eval_candidate_pool(
    rng: Random,
    depth: int,
    *,
    allow_expanding_2x: bool,
    prefer_shape_changing: bool,
    extra_programs: Sequence[tuple[int, ...]] = (),
) -> list[tuple[int, ...]]:
    """Build candidate held-out programs for InDist or OOD splits."""
    bigrams, nested_d3, nested_d4 = _build_motif_catalog()
    scale_idx = _PRIM_INDEX["scale_2x"]
    tile22_idx = _PRIM_INDEX["tile_2x2"]
    blocked = {scale_idx, tile22_idx} if not allow_expanding_2x else set()
    shape_list = [idx for idx in sorted(_SHAPE_CHANGING) if idx not in blocked]
    valid_prims = [idx for idx in range(NUM_PRIMITIVES) if idx not in blocked]

    out: list[tuple[int, ...]] = []
    seen: set[tuple[int, ...]] = set()

    def push(prog: tuple[int, ...]):
        if len(prog) != depth or prog in seen or any(a in blocked for a in prog) or _has_obvious_cancel(prog):
            return
        if prefer_shape_changing and not any(a in _SHAPE_CHANGING for a in prog):
            return
        seen.add(prog)
        out.append(prog)

    for p in extra_programs:
        push(p)

    # Structured compositional compositions around learned motifs and primitives.
    for idx in range(1500):
        if depth == 2:
            a = rng.choice(shape_list if prefer_shape_changing else valid_prims)
            b = rng.choice(valid_prims)
            if (a, b) not in bigrams:
                push((a, b) if rng.random() < 0.5 else (b, a))
        elif depth == 3:
            bg = rng.choice(bigrams)
            c = rng.choice(shape_list if (prefer_shape_changing and not any(x in _SHAPE_CHANGING for x in bg)) else valid_prims)
            push((*bg, c) if rng.random() < 0.5 else (c, *bg))
        elif depth == 4:
            if idx % 2 == 0:
                t3 = rng.choice(nested_d3)
                c = rng.choice(shape_list if (prefer_shape_changing and not any(x in _SHAPE_CHANGING for x in t3)) else valid_prims)
                push((*t3, c) if rng.random() < 0.5 else (c, *t3))
            else:
                b1, b2 = rng.choice(bigrams), rng.choice(bigrams)
                push((*b1, *b2))
        else:
            if idx % 3 != 2:
                t4 = rng.choice(nested_d4)
                c = rng.choice(shape_list if (prefer_shape_changing and not any(x in _SHAPE_CHANGING for x in t4)) else valid_prims)
                push((*t4, c) if rng.random() < 0.5 else (c, *t4))
            else:
                t3 = rng.choice(nested_d3)
                a = rng.choice(shape_list if (prefer_shape_changing and not any(x in _SHAPE_CHANGING for x in t3)) else valid_prims)
                b = rng.choice(valid_prims)
                push((a, *t3, b))
    return out


def generate_corpus_and_splits(
    arena: V3Arena,
    seed: int = 21,
    *,
    reserved_fps: set[str] | None = None,
) -> dict:
    """Generate >=6000 unique non-degenerate training laws plus disjoint InDist (48) and OOD (24) splits."""
    rng = Random(seed)
    probes = canonical_probe_grids()

    # 1. Compute forbidden fingerprints: identity + all 58 depth-1 primitives + any caller-reserved fps.
    probe_ctx = sha256(json.dumps(probes, separators=(",", ":")).encode("ascii")).digest()
    identity_fp = sha256(probe_ctx + json.dumps(probes, separators=(",", ":")).encode("ascii")).hexdigest()
    depth1_progs = tuple((i,) for i in range(NUM_PRIMITIVES))
    depth1_fps = canonical_fingerprints(arena, depth1_progs)
    forbidden_fps = {identity_fp} | set(depth1_fps) | (set(reserved_fps) if reserved_fps else set())

    # 2. Filter unique non-degenerate programs on canonical probe grids.
    candidates = _generate_candidate_programs(seed)
    filtered = _filter_unique_programs(
        arena,
        candidates,
        probes,
        forbidden_fps,
        target_count=7800,
        min_per_depth={2: 1100, 3: 1850, 4: 1850, 5: 1800},
    )

    # 3. Generate TaskSpecs in batches of 12 programs over shared 4-grid slices (3 examples + 1 test).
    train_laws: list[TaskSpec] = []
    train_fps: set[str] = set()
    used_fps = set(forbidden_fps)

    # Group expanding vs non-expanding programs so all training targets stay <=144 cells.
    two_exp_progs = [(prog, fp) for prog, fp in filtered if sum(op in _EXPANDING_OPS for op in prog) >= 2]
    one_exp_progs = [(prog, fp) for prog, fp in filtered if sum(op in _EXPANDING_OPS for op in prog) == 1]
    regular_progs = [(prog, fp) for prog, fp in filtered if not any(op in _EXPANDING_OPS for op in prog)]
    grouped_filtered: list[tuple[list[tuple[tuple[int, ...], str]], tuple[int, int]]] = []
    for idx_2 in range(0, len(two_exp_progs), 12):
        grouped_filtered.append((two_exp_progs[idx_2:idx_2 + 12], (4, 4)))
    for idx_c in range(0, len(one_exp_progs), 12):
        size = _COMPACT_EXPAND_SIZES[(idx_c // 12) % len(_COMPACT_EXPAND_SIZES)]
        grouped_filtered.append((one_exp_progs[idx_c:idx_c + 12], size))
    for idx_r in range(0, len(regular_progs), 12):
        size = _TRAIN_SIZES[(idx_r // 12) % len(_TRAIN_SIZES)]
        grouped_filtered.append((regular_progs[idx_r:idx_r + 12], size))
    rng.shuffle(grouped_filtered)

    for chunk, size in grouped_filtered:
        shared_inputs = tuple(_draw_scene(rng, size[0], size[1]) for _ in range(4))
        batch_progs = tuple(prog for prog, _ in chunk)
        eval_res = arena.evaluate(batch_progs, shared_inputs)
        noop_set = set(eval_res.noop_programs)
        for (prog, fp), outs in zip(chunk, eval_res.outputs):
            if prog in noop_set:
                continue
            if any(out == inp for inp, out in zip(shared_inputs, outs)):
                continue
            if fp in used_fps:
                continue
            used_fps.add(fp)
            train_fps.add(fp)
            examples = tuple((shared_inputs[k], outs[k]) for k in range(3))
            train_laws.append(TaskSpec(
                task_id=f"train_{len(train_laws):05d}",
                split="train",
                size=size,
                depth=len(prog),
                program=prog,
                examples=examples,
                test_input=shared_inputs[3],
                test_output=outs[3],
            ))
        if len(train_laws) >= 6240:
            break

    if len(train_laws) < 6000:
        raise RuntimeError(f"generated only {len(train_laws)} non-degenerate train_laws; expected >= 6000")

    # 4. Generate held-out InDist (48: depths 2..5 x 12) and OOD (24: depths 2..4 x 8).
    def sample_eval_split(
        split_name: str,
        depth_counts: Mapping[int, int],
        sizes: tuple[tuple[int, int], ...],
        allow_expanding_2x: bool,
    ) -> tuple[list[TaskSpec], set[str]]:
        tasks: list[TaskSpec] = []
        split_fps: set[str] = set()
        for depth, needed in depth_counts.items():
            # Include both shape-changing and general multi-object tasks per depth.
            pool_shape = _build_eval_candidate_pool(
                rng, depth, allow_expanding_2x=allow_expanding_2x, prefer_shape_changing=True,
            )
            pool_general = _build_eval_candidate_pool(
                rng, depth, allow_expanding_2x=allow_expanding_2x, prefer_shape_changing=False,
            )
            combined: list[tuple[int, ...]] = []
            seen_local: set[tuple[int, ...]] = set()
            for idx_p in range(max(len(pool_shape), len(pool_general))):
                for src in (pool_shape, pool_general):
                    if idx_p < len(src) and src[idx_p] not in seen_local:
                        seen_local.add(src[idx_p])
                        combined.append(src[idx_p])

            # Pre-filter on canonical probes to guarantee zero overlap and non-degeneracy.
            valid_cands = _filter_unique_programs(
                arena, combined, probes, used_fps, target_count=needed * 4,
            )
            found_for_depth = 0
            for cand_prog, cand_fp in valid_cands:
                if cand_fp in used_fps:
                    continue
                size = sizes[(len(tasks) + found_for_depth) % len(sizes)]
                task_inputs = tuple(_draw_scene(rng, size[0], size[1]) for _ in range(4))
                res = arena.evaluate((cand_prog,), task_inputs)
                if cand_prog in res.noop_programs:
                    continue
                outs = res.outputs[0]
                if any(out == inp for inp, out in zip(task_inputs, outs)):
                    continue
                # Ensure no depth-1 primitive solves all 3 public examples of this task.
                d1_outputs = arena.evaluate(depth1_progs, task_inputs[:3]).outputs
                target_ex = outs[:3]
                if any(d1_row == target_ex for d1_row in d1_outputs):
                    continue
                used_fps.add(cand_fp)
                split_fps.add(cand_fp)
                tasks.append(TaskSpec(
                    task_id=f"{split_name}_d{depth}_{found_for_depth:02d}",
                    split=split_name,
                    size=size,
                    depth=depth,
                    program=cand_prog,
                    examples=tuple((task_inputs[k], outs[k]) for k in range(3)),
                    test_input=task_inputs[3],
                    test_output=outs[3],
                ))
                found_for_depth += 1
                if found_for_depth == needed:
                    break
            if found_for_depth != needed:
                raise RuntimeError(f"could not generate {needed} tasks for {split_name} depth={depth}")
        return tasks, split_fps

    indist, indist_fps = sample_eval_split("indist", {2: 12, 3: 12, 4: 12, 5: 12}, _TRAIN_SIZES, allow_expanding_2x=True)
    ood, ood_fps = sample_eval_split("ood", {2: 8, 3: 8, 4: 8}, _OOD_SIZES, allow_expanding_2x=False)

    reserved_set = set(reserved_fps) if reserved_fps else set()
    overlap_count = (
        len(train_fps & indist_fps)
        + len(train_fps & ood_fps)
        + len(indist_fps & ood_fps)
        + len((train_fps | indist_fps | ood_fps) & reserved_set)
    )
    return {
        "train_laws": train_laws,
        "indist": indist,
        "ood": ood,
        "fingerprints": {
            "train_laws": train_fps,
            "indist": indist_fps,
            "ood": ood_fps,
        },
        "overlap_count": overlap_count,
    }


def _non_overlapping_pair_counts(sequences: Sequence[tuple[tuple[int, ...], int]]) -> Counter[tuple[int, int]]:
    """Count non-overlapping occurrences of every adjacent pair across weighted token sequences."""
    counts: Counter[tuple[int, int]] = Counter()
    for seq, weight in sequences:
        if len(seq) < 2:
            continue
        i = 0
        # Track last consumed index per pair so repeated pairs like (a,a,a) count once, not twice.
        last_end: dict[tuple[int, int], int] = {}
        while i + 1 < len(seq):
            pair = (seq[i], seq[i + 1])
            if last_end.get(pair, -1) <= i:
                counts[pair] += weight
                last_end[pair] = i + 2
            i += 1
    return counts


def _replace_pair(seq: tuple[int, ...], pair: tuple[int, int], new_tok: int) -> tuple[int, ...]:
    a, b = pair
    out: list[int] = []
    i = 0
    n = len(seq)
    while i < n:
        if i + 1 < n and seq[i] == a and seq[i + 1] == b:
            out.append(new_tok)
            i += 2
        else:
            out.append(seq[i])
            i += 1
    return tuple(out)


def _corpus_token_length(lib: Library, weighted_progs: Sequence[tuple[tuple[int, ...], int]]) -> int:
    return sum(len(lib.tokenize(prog)) * weight for prog, weight in weighted_progs)


def learn_library(programs: Sequence[tuple[int, ...]]) -> tuple[Library, dict]:
    """Learn a 2-round nested binary macro library via exact MDL (`bits = 3*N + 7*L(T) + 14*(M1+M2)`)."""
    raw_progs = [validate_program(p) for p in programs]
    if not raw_progs:
        raise ValueError("learn_library requires at least one program")
    n_progs = len(raw_progs)
    weighted_raw = list(Counter(raw_progs).items())
    initial_tokens = sum(len(p) * w for p, w in weighted_raw)
    initial_bits = 3 * n_progs + 7 * initial_tokens

    defs: list[tuple[int, int]] = []
    macro_stats: list[dict] = []
    working = list(weighted_raw)
    current_lib = Library(defs)
    current_tokens = initial_tokens
    current_bits = initial_bits

    # Round 1: 8 <= M1 <= 12 primitive bigrams with strictly positive MDL gain.
    for _ in range(12):
        pair_counts = _non_overlapping_pair_counts(working)
        candidates = sorted(
            (
                (7 * cnt - 14, cnt, pair)
                for pair, cnt in pair_counts.items()
                if pair[0] < NUM_PRIMITIVES and pair[1] < NUM_PRIMITIVES and 7 * cnt - 14 > 0
            ),
            key=lambda item: (-item[0], item[2]),
        )
        chosen = None
        for _, _, pair in candidates[:6]:
            cand_lib = Library(defs + [pair])
            new_tokens = _corpus_token_length(cand_lib, weighted_raw)
            tokens_saved = current_tokens - new_tokens
            exact_gain = 7 * tokens_saved - 14
            if exact_gain > 0:
                chosen = (pair, cand_lib, new_tokens, tokens_saved, exact_gain)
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
            "id": new_tok,
            "tokens": pair,
            "expanded": current_lib.expand(new_tok),
            "round": 1,
            "tokens_saved": tokens_saved,
            "bits_saved": exact_gain,
        })

    m1 = len(defs)
    bits_after_r1 = current_bits
    round1_bits_saved = initial_bits - bits_after_r1

    # Round 2: 4 <= M2 <= 8 atom/R1 pairs expanding to 3 or 4 primitives (no R2-in-R2).
    r1_limit = NUM_PRIMITIVES + m1
    for _ in range(8):
        pair_counts = _non_overlapping_pair_counts(working)
        candidates = sorted(
            (
                (7 * cnt - 14, cnt, pair)
                for pair, cnt in pair_counts.items()
                if pair[0] < r1_limit and pair[1] < r1_limit
                and (pair[0] >= NUM_PRIMITIVES or pair[1] >= NUM_PRIMITIVES)
                and 3 <= len(current_lib.expand(pair[0])) + len(current_lib.expand(pair[1])) <= 4
                and 7 * cnt - 14 > 0
            ),
            key=lambda item: (-item[0], item[2]),
        )
        chosen = None
        for _, _, pair in candidates[:6]:
            cand_lib = Library(defs + [pair])
            new_tokens = _corpus_token_length(cand_lib, weighted_raw)
            tokens_saved = current_tokens - new_tokens
            exact_gain = 7 * tokens_saved - 14
            if exact_gain > 0:
                chosen = (pair, cand_lib, new_tokens, tokens_saved, exact_gain)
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
            "id": new_tok,
            "tokens": pair,
            "expanded": current_lib.expand(new_tok),
            "round": 2,
            "tokens_saved": tokens_saved,
            "bits_saved": exact_gain,
        })

    m2 = len(defs) - m1
    bits_after_r2 = current_bits
    round2_bits_saved = bits_after_r1 - bits_after_r2
    total_bits_saved = initial_bits - bits_after_r2
    nested_count = sum(1 for m in current_lib.macros if m.round == 2 and len(m.expanded) in (3, 4))

    if not (8 <= m1 <= 12):
        raise ValueError(f"Round 1 discovered {m1} macros; required 8 <= M1 <= 12")
    if not (4 <= m2 <= 8):
        raise ValueError(f"Round 2 discovered {m2} macros; required 4 <= M2 <= 8")
    if nested_count < 1:
        raise ValueError("Round 2 must discover >= 1 depth-3/4 nested macro")
    if round1_bits_saved <= 0 or round2_bits_saved <= 0:
        raise ValueError("Both MDL rounds must achieve strictly positive bit savings")

    report = {
        "round1_bits_saved": round1_bits_saved,
        "round2_bits_saved": round2_bits_saved,
        "total_bits_saved": total_bits_saved,
        "m1": m1,
        "m2": m2,
        "nested_count": nested_count,
        "macros": macro_stats,
        "initial_bits": initial_bits,
        "round1_bits": bits_after_r1,
        "final_bits": bits_after_r2,
        "vocab_size": current_lib.vocab_size,
    }
    return current_lib, report


def build_training_transitions(
    laws: Sequence[TaskSpec],
    library: Library,
    arena: V3Arena,
    seed: int = 21,
) -> tuple[list[Transition], dict]:
    """Generate macro, d_rem==1 closer, and balanced atomic-anchor transitions via arena.trajectories."""
    if not laws:
        return [], {
            "total_transitions": 0,
            "macro_transitions": 0,
            "closer_transitions": 0,
            "atomic_anchor_transitions": 0,
            "primitive_action_counts": {i: 0 for i in range(NUM_PRIMITIVES)},
            "macro_action_counts": {m.id: 0 for m in library.macros},
            "min_primitive_count": 0,
            "max_primitive_count": 0,
        }

    rng = Random(seed)
    # Group laws by shared public input grids so trajectories run in batches of 12.
    grouped: dict[tuple[Grid, ...], list[TaskSpec]] = {}
    for law in laws:
        key = tuple(ex[0] for ex in law.examples)
        grouped.setdefault(key, []).append(law)

    primary: list[Transition] = []
    seen_keys: set[tuple[tuple[Example, ...], int, int]] = set()
    anchor_pool: dict[int, list[Transition]] = {i: [] for i in range(NUM_PRIMITIVES)}
    prim_counts: Counter[int] = Counter()
    macro_counts: Counter[int] = Counter()
    macro_transition_count = 0
    closer_transition_count = 0

    for shared_inputs, group_laws in grouped.items():
        for start in range(0, len(group_laws), 12):
            batch = group_laws[start:start + 12]
            progs = tuple(law.program for law in batch)
            trajs = arena.trajectories(progs, shared_inputs)
            for law, law_trails in zip(batch, trajs):
                d = len(law.program)
                targets = tuple(ex[1] for ex in law.examples)
                # Build grid states before each primitive step pos = 0..d-1.
                step_grids: list[tuple[Grid, ...]] = [shared_inputs]
                for step_idx in range(d):
                    step_grids.append(tuple(trail[step_idx] for trail in law_trails))

                # 1) Macro-tokenized trajectory transitions.
                toks = library.tokenize(law.program)
                pos = 0
                for tok_idx, tok in enumerate(toks):
                    cur_grids = step_grids[pos]
                    ex_pairs = tuple(zip(cur_grids, targets))
                    rem = d - pos
                    suffix = tuple(dict.fromkeys(toks[tok_idx:]))
                    t_key = (ex_pairs, tok, rem)
                    if t_key not in seen_keys:
                        seen_keys.add(t_key)
                        primary.append(Transition(
                            examples=ex_pairs,
                            action=tok,
                            remaining=rem,
                            quality=1.0,
                            suffix=suffix,
                        ))
                        macro_transition_count += 1
                        if tok < NUM_PRIMITIVES:
                            prim_counts[tok] += 1
                        else:
                            macro_counts[tok] += 1
                    pos += library.token_cost(tok)

                # 2) Retain d_rem == 1 primitive closer (expanded[-1]).
                closer_atom = law.program[-1]
                closer_ex = tuple(zip(step_grids[d - 1], targets))
                closer_key = (closer_ex, closer_atom, 1)
                if closer_key not in seen_keys:
                    seen_keys.add(closer_key)
                    primary.append(Transition(
                        examples=closer_ex,
                        action=closer_atom,
                        remaining=1,
                        quality=1.0,
                        suffix=(closer_atom,),
                    ))
                    closer_transition_count += 1
                    prim_counts[closer_atom] += 1

                # 3) Collect unambiguous 1-step atomic-anchor candidates across all 58 primitives.
                for p_idx, atom in enumerate(law.program):
                    ex_pairs = tuple(zip(step_grids[p_idx], step_grids[p_idx + 1]))
                    a_key = (ex_pairs, atom, 1)
                    if a_key not in seen_keys:
                        anchor_pool[atom].append(Transition(
                            examples=ex_pairs,
                            action=atom,
                            remaining=1,
                            quality=1.0,
                            suffix=(atom,),
                        ))

    # Balance atomic-anchor transitions across all 58 primitives.
    available_totals = [prim_counts[i] + len(anchor_pool[i]) for i in range(NUM_PRIMITIVES)]
    nonzero_counts = [c for c in available_totals if c > 0]
    if nonzero_counts:
        sorted_c = sorted(nonzero_counts)
        target_floor = max(96, sorted_c[len(sorted_c) // 2])
    else:
        target_floor = 0

    anchors: list[Transition] = []
    for atom in range(NUM_PRIMITIVES):
        pool = anchor_pool[atom]
        if not pool:
            continue
        rng.shuffle(pool)
        needed = max(0, target_floor - prim_counts[atom])
        take = min(len(pool), max(needed, min(len(pool), 16)))
        for row in pool[:take]:
            a_key = (row.examples, row.action, row.remaining)
            if a_key in seen_keys:
                continue
            seen_keys.add(a_key)
            anchors.append(row)
            prim_counts[atom] += 1

    transitions = primary + anchors
    rng.shuffle(transitions)
    prim_dict = {i: prim_counts[i] for i in range(NUM_PRIMITIVES)}
    macro_dict = {m.id: macro_counts[m.id] for m in library.macros}
    stats = {
        "total_transitions": len(transitions),
        "macro_transitions": macro_transition_count,
        "closer_transitions": closer_transition_count,
        "atomic_anchor_transitions": len(anchors),
        "primitive_action_counts": prim_dict,
        "macro_action_counts": macro_dict,
        "min_primitive_count": min(prim_dict.values()),
        "max_primitive_count": max(prim_dict.values()),
    }
    return transitions, stats
