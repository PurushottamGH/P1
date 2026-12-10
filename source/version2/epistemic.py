"""Execution guided beam falsification and the offline grammar adversary.

This module merges the budgeted beam and scientist solve logic with the
dark adversary used for hostile diagnosis. Beam search over the macro
library lives in search.py and builds on the Beam class defined here.
"""

from __future__ import annotations

from collections import Counter
from heapq import heappop, heappush
from dataclasses import dataclass
from math import log2
from time import perf_counter

import torch
from torch import nn

from .brain import ATOM_COUNT, similarity, transitions
from .dsl import STEP_BATCH, TOKENS, WorldSpec, diagnostic_pool


BUDGET = 72
HINDSIGHT_BUDGET = 128
DIAGNOSIS_CAP = 2
# Only the strongest child operations of the empty root enter the beam queue.
ROOT_WIDTH = 8
# Local hindsight rollout: the root level adds no fresh executions, then two
# levels of 64 each. The rollout stays anchored on the three input grids.
HINDSIGHT_LEVELS = (0, 64, 64)


@dataclass(frozen=True)
class RepairConfig:
    """Residual-seeded round repair that splits, but never adds to, the 72 budget."""

    rounds: int
    per_round: tuple[int, ...]
    max_candidates: int = 4
    # The prereg specificity control uses the same split with no residual injection.
    inject: bool = True

    def __post_init__(self):
        if self.rounds < 1:
            raise ValueError("repair requires at least one round")
        if len(self.per_round) != self.rounds:
            raise ValueError("len(per_round) must equal rounds")
        if sum(self.per_round) != BUDGET:
            raise ValueError("repair rounds must sum to the fixed 72-candidate budget")
        if any(amount < 0 for amount in self.per_round):
            raise ValueError("repair round quotas cannot be negative")
        if self.max_candidates != 4:
            raise ValueError("max_candidates is frozen at the prereg value 4")


def disagreement(matrix):
    entropies = []
    for outputs in zip(*matrix):
        frequencies = Counter(outputs)
        entropies.append(-sum((n / len(outputs)) * log2(n / len(outputs))
                              for n in frequencies.values()))
    if not entropies:
        raise ValueError("disagreement requires candidates and inputs")
    index = max(range(len(entropies)), key=entropies.__getitem__)
    return entropies, index, entropies[index]


@dataclass(frozen=True)
class ProbeRecord:
    grid: tuple
    output: tuple
    entropy: float
    max_entropy: float
    pool_entropies: tuple
    candidates: tuple
    eliminated: tuple


@dataclass(frozen=True)
class Result:
    programs: tuple
    channel: int | None
    shift: int | None
    probes: tuple[ProbeRecord, ...]
    menu: tuple
    ticks: int
    tta: bool
    tta_ms: float
    drift: float
    candidates: int
    candidate_grids: int
    milliseconds: float
    reason: str
    resyntheses: int
    hindsight_steps: int
    anytime_ticks: tuple
    program_found_after_adaptation: bool
    synthesis_calls: tuple
    diagnostic_prior: tuple
    repair_steps: int


class Beam:
    """Cache only live executions from this episode, one ticket per atom expansion."""

    def __init__(self, arena, model, raw, menu, ticks, adaptive):
        self.arena = arena
        self.model = model
        self.raw = raw
        self.index = {x: i for i, x in enumerate(dict.fromkeys(
            (*(x for frame in raw for x, _ in frame), *menu)))}
        self.states = {(): tuple(self.index)}
        self.spent = 0
        self.synthesis_calls = []
        self.local_grids = 0
        self.max_ticks = 0
        self.tick_calls = []
        self.ticks = ticks
        self.adaptive = adaptive
        self.auxiliary_rows = []
        self.repair_steps = 0
        self.traced = set()

    def rank_with_guidance(self, prefixes, frames, omit, *, auxiliary=False):
        contexts, ancestry, addresses = [], [], []
        for path in prefixes:
            visible = tuple((x, y) for frame in frames for j, (x, y) in enumerate(frame) if j != omit)
            indices = tuple(dict.fromkeys((0, len(visible) // 2, len(visible) - 1)))
            context = tuple((self.states[path][self.index[visible[i][0]]], visible[i][1])
                            for i in indices)
            contexts.append(context)
            ancestry.append(path)
            addresses.append(path)
        if hasattr(self.model, "guided_rank"):
            ranked = self.model.guided_rank(contexts, ancestry, self.ticks, self.adaptive,
                                            auxiliary=auxiliary)
            logits, value, remaining, used = ranked[:4]
            if auxiliary:
                self.auxiliary_rows = ranked[4]
        else:
            logits, used = self.model.rank(contexts, ancestry, self.ticks, self.adaptive)
            value, remaining = [0.0] * len(logits), [0.0] * len(logits)
        self.max_ticks = max(self.max_ticks, used)
        self.tick_calls.append(used)
        scores, guidance = {}, {}
        for path, row, v, d in zip(addresses, logits, value, remaining, strict=True):
            scores[path] = [max(a, b) for a, b in zip(scores.get(path, row), row)]
            if path not in guidance or 1.3 * v - 0.95 * d > 1.3 * guidance[path][0] - 0.95 * guidance[path][1]:
                guidance[path] = (v, d)
        return scores, guidance

    def ranked(self, prefixes, frames, omit):
        scores, _ = self.rank_with_guidance(prefixes, frames, omit)
        return scores

    def quality(self, path, frames, omit=None):
        states = self.states[path]
        channels = [0.0] * len(frames[0])
        for frame in frames:
            for i, (x, y) in enumerate(frame):
                channels[i] += similarity(states[self.index[x]], y)
        return (sum(score for i, score in enumerate(channels) if i != omit)
                / (len(frames) * (len(channels) - (omit is not None))))

    def expand(self, paths):
        pending = tuple(path for path in paths if path not in self.states)
        for offset in range(0, len(pending), STEP_BATCH):
            batch = pending[offset:offset + STEP_BATCH]
            outputs = self.arena.steps([(path[-1], self.states[path[:-1]]) for path in batch],
                                       policy=True)
            self.states.update(zip(batch, outputs, strict=True))
        self.spent += len(pending)

    def viable(self, path, frames, omit):
        predicted = self.states[path]
        if predicted == self.states[path[:-1]]:
            return False
        pairs = [(predicted[self.index[x]], y) for frame in frames
                 for j, (x, y) in enumerate(frame) if j != omit]
        return (any(any(map(any, grid)) for grid, _ in pairs)
                or not any(any(map(any, goal)) for _, goal in pairs))

    def search(self, frames, quota, omit=None, repair=None, trace=None):
        """Best-first, or a fixed-budget split into residual-seeded repair rounds."""
        if repair is None:
            measured = self._best_first(frames, quota, omit)
        else:
            if quota != BUDGET or sum(repair.per_round) != BUDGET:
                raise ValueError("repair search requires the fixed 72-candidate budget")
            measured = 0
            if repair.inject:
                for index, amount in enumerate(repair.per_round):
                    if index == 0:
                        measured += self._best_first(frames, amount, omit)
                    else:
                        measured += self._seed_round(frames, amount, omit, repair)
                        self.repair_steps += 1
            else:
                # Prereg §7.1 specificity control: the same R-round split and quota
                # order, but every round is standard best-first with no residual seed.
                for amount in repair.per_round:
                    measured += self._best_first(frames, amount, omit)
        if measured != quota:
            raise RuntimeError("repair split did not spend the matched budget")
        self.synthesis_calls.append(measured)
        if trace is not None:
            self._record_trace(trace, frames, omit)

    def _best_first(self, frames, quota, omit=None):
        """One deterministic best-first pass; it removes nothing and adds no executions."""
        if quota <= 0:
            return 0
        stop_at = self.spent + quota
        initial_tickets = self.arena.policy_programs
        pending = []

        def schedule(paths, cumulative, roots_only=False):
            if not paths:
                return
            scores, guidance = self.rank_with_guidance(paths, frames, omit)
            for path, log_prob in zip(paths, cumulative, strict=True):
                value, remaining = guidance[path]
                tickets = [(-(log_prob + policy + 1.3 * value - 0.95 * remaining),
                            (*path, token), log_prob + policy)
                           for token, policy in enumerate(scores[path])]
                if roots_only:
                    # Deterministic narrowing: (-priority, token) order, ROOT_WIDTH kept.
                    tickets.sort()
                    del tickets[ROOT_WIDTH:]
                for ticket in tickets:
                    heappush(pending, ticket)

        schedule([()], [0.0], roots_only=True)
        while self.spent < stop_at:
            if not pending:
                raise RuntimeError("the best-first queue could not use the matched budget")
            expand, visited = [], []
            while pending and len(visited) < 12 and len(expand) < stop_at - self.spent:
                _, path, log_prob = heappop(pending)
                visited.append((path, log_prob))
                if path not in self.states:
                    expand.append(path)
            self.expand(expand)
            viable = [(path, prob) for path, prob in visited
                      if len(path) < 4 and self.viable(path, frames, omit)]
            schedule([p for p, _ in viable], [score for _, score in viable])
        measured = self.arena.policy_programs - initial_tickets
        if measured != quota:
            raise RuntimeError("worker synthesis ticket count differs from budget")
        return measured

    def _seed_round(self, frames, quota, omit, repair):
        """Spend one round on residual-seeded near-miss expansion."""
        if quota <= 0:
            return 0
        stop_at = self.spent + quota
        initial_tickets = self.arena.policy_programs
        while self.spent < stop_at:
            injected = self._residual_children(frames, omit, repair)
            if not injected:
                injected = self._frontier_children()
            if not injected:
                raise RuntimeError("repair round could not seed a candidate")
            batch = list(dict.fromkeys(injected))[:stop_at - self.spent]
            self.expand(batch)
        measured = self.arena.policy_programs - initial_tickets
        if measured != quota:
            raise RuntimeError("repair round did not spend its quota")
        return measured

    def _residual_children(self, frames, omit, repair):
        # Programs are depth 2..4; seeds and prefixes must stay strictly inside that
        # space so residual injection can never create a length-5 path.
        seeds = sorted((path for path in self.states if 2 <= len(path) < 4),
                       key=lambda path: (-self.quality(path, frames, omit), -len(path), path))
        children = []
        for path in seeds[:repair.max_candidates]:
            prefix = self._max_quality_prefix(path, frames, omit)
            if len(prefix) >= 4:
                continue
            scores = self.rank_with_guidance([prefix], frames, omit)[0][prefix]
            chosen = 0
            for token in sorted(range(ATOM_COUNT), key=lambda token: (-scores[token], token)):
                child = (*prefix, token)
                if child in self.states:
                    continue
                children.append(child)
                chosen += 1
                if chosen == 3:
                    break
        return children

    def _max_quality_prefix(self, path, frames, omit):
        best = path[:1]
        best_key = (self.quality(best, frames, omit), len(best), best)
        for length in range(2, len(path) + 1):
            candidate = path[:length]
            key = (self.quality(candidate, frames, omit), len(candidate), candidate)
            if key > best_key:
                best, best_key = candidate, key
        return best

    def _frontier_children(self):
        children = []
        for path in sorted((path for path in self.states if len(path) < 4),
                           key=lambda path: (len(path), path)):
            for token in range(ATOM_COUNT):
                child = (*path, token)
                if child not in self.states:
                    children.append(child)
        return children

    def mismatches(self, path, frames, omit=None):
        predicted = self.states[path]
        total = 0
        for frame in frames:
            for j, (x, y) in enumerate(frame):
                if j == omit:
                    continue
                output = predicted[self.index[x]]
                total += sum(a != b for row, target in zip(output, y)
                             for a, b in zip(row, target))
        return total

    def _record_trace(self, trace, frames, omit):
        for path in sorted(self.states):
            if not path or path in self.traced:
                continue
            self.traced.add(path)
            trace.append({"round": self.repair_steps, "path": list(path),
                          "quality": self.quality(path, frames, omit),
                          "mismatches": self.mismatches(path, frames, omit)})



    def fits(self, path):
        predicted = self.states[path]
        return tuple(tuple(predicted[self.index[x]] == y for x, y in frame) for frame in self.raw)

    def consistent(self):
        unique = {}
        for path, outputs in self.states.items():
            if len(path) >= 2 and all(all(frame) for frame in self.fits(path)):
                unique.setdefault(outputs, path)
        return tuple(unique.values())[:8]

    def diagnose(self, hypotheses=()):
        laws = [path for path in self.states if len(path) >= 2]
        masks = {path: self.fits(path) for path in laws}
        if len(self.raw[0]) == 1:
            match = next((path for path in laws if all(row[0] for row in masks[path])), None)
            return ((match,), None, None) if match else ((), None, None)

        solutions = []
        for omit, split in hypotheses:
            reduced = {path: tuple(all(ok for j, ok in enumerate(row) if j != omit)
                                   for row in masks[path]) for path in laws}
            if split is None:
                for path in laws:
                    if all(reduced[path]):
                        solutions.append(((path,), omit, None))
            else:
                before = next((path for path in laws if all(reduced[path][:split])), None)
                after = next((path for path in laws if all(reduced[path][split:])), None)
                if before and after and before != after:
                    solutions.append(((before, after), omit, split))
        if not solutions:
            return (), None, None
        minimum = min(len(programs) + (channel is not None) for programs, channel, _ in solutions)
        best = [item for item in solutions if len(item[0]) + (item[1] is not None) == minimum]
        if len({(item[1], item[2]) for item in best}) != 1:
            return (), None, None
        return min(best, key=lambda item: sum(map(len, item[0])))

    def hindsight(self, frames, omit):
        grids = tuple(self.index[x] for frame in frames for j, (x, _) in enumerate(frame) if j != omit)
        indices = tuple(dict.fromkeys((grids[0], grids[len(grids) // 2], grids[-1])))
        inputs = tuple(self.states[()][i] for i in indices)
        examples = []
        ranked = sorted((p for p in self.states if p), reverse=True,
                        key=lambda p: (self.quality(p, frames, omit), len(p)))
        for path in ranked:
            paths = [[self.states[path[:i]][j] for i in range(len(path) + 1)] for j in indices]
            examples.extend(transitions(path, paths))

        # All endpoints in the local corpus were executed on this problem's
        # input grids. Scores determine the atom set, outside the worker.
        self.auxiliary_rows = []
        priors = self.rank_with_guidance([()], frames, omit, auxiliary=True)[0][()]
        top = sorted(range(ATOM_COUNT), key=priors.__getitem__, reverse=True)[:12]
        if self.auxiliary_rows:
            auxiliary = [max(row[op] for row in self.auxiliary_rows) for op in range(ATOM_COUNT)]
            top.extend(op for op in sorted(range(ATOM_COUNT), key=auxiliary.__getitem__, reverse=True)[:6]
                       if op not in top)
        roots = {(): inputs}
        # The root level executes nothing new: the rollout inherits the beam's
        # already executed single-atom programs and extends from there.
        frontier = [path for path in self.states if len(path) == 1] or [()]
        roots.update((path, tuple(self.states[path][i] for i in indices)) for path in frontier)
        spent = 0
        for amount in HINDSIGHT_LEVELS:
            emitted = []
            if amount:
                branches = sorted((sum(priors[op] for op in (*p, a)), (*p, a))
                                  for p in frontier for a in top)
                emitted = [path for _, path in reversed(branches[-amount:])]
                for i in range(0, len(emitted), STEP_BATCH):
                    group = emitted[i:i + STEP_BATCH]
                    results = self.arena.steps([(p[-1], roots[p[:-1]]) for p in group], policy=True)
                    roots.update(zip(group, results, strict=True))
                spent += len(emitted)
                frontier = emitted
        local_examples = []
        goals = {}
        for frame in frames:
            for x, y in frame:
                goals[x] = y
        ordered = sorted((p for p in roots if len(p) >= 2), key=lambda p:
                         sum(similarity(grid, goals[x]) for x, grid in zip(inputs, roots[p])),
                         reverse=True)
        for path in ordered:
            finals = roots[path]
            paths = [[roots[path[:i]][j] for i in range(len(path) + 1)] for j in range(len(finals))]
            local_examples.extend(transitions(path, paths))
        self.local_grids = spent * len(inputs)
        if spent != HINDSIGHT_BUDGET:
            raise RuntimeError("hindsight execution budget diverged")
        # Interleave local and failed-beam data using positions across both lists.
        count = min(len(examples), len(local_examples), 48)
        spread = lambda rows: [rows[i * len(rows) // count] for i in range(count)]
        return [row for pair in zip(spread(examples), spread(local_examples)) for row in pair], spent


def solve(arena, ranker, raw, poke, rng, *, ticks=8, tta=True, active=True,
          adaptive=True, budget=BUDGET, retry=True, repair=None, trace=None):
    if not 4 <= budget <= 96 or not raw:
        raise ValueError("invalid solve inputs")
    start = perf_counter()
    interactive = len(raw) == 2 and len(raw[0]) == 1
    grid = raw[0][0][0]
    menu = diagnostic_pool(rng, (len(grid), len(grid[0]))) if interactive else ()
    if menu:
        arena.prepare(menu)
    beam = Beam(arena, ranker, raw, menu, ticks, adaptive)
    probes, available = [], list(menu)
    multichannel = len(raw[0]) > 1
    resyntheses = 0
    hypotheses = ()
    retry_omit = None
    retry_frames = raw
    if multichannel:
        hypotheses = tuple(ranker.rank_diagnostics(raw))[:DIAGNOSIS_CAP]
        if len(set(hypotheses)) != DIAGNOSIS_CAP:
            raise ValueError("expected two distinct diagnosis hypotheses")
        ranked_spans = []
        for omit, boundary in hypotheses:
            spans = (raw,) if boundary is None else (raw[:boundary], raw[boundary:])
            ranked_spans.extend((span, omit) for span in spans)
        for frames, omit in dict.fromkeys(ranked_spans):
            beam.search(frames, budget, omit, repair=repair, trace=trace)
        programs = [p for p in beam.states if len(p) >= 2]
        first = 1 if hypotheses[0][1] is None else 2
        retry_frames, retry_omit = min(ranked_spans[:first], key=lambda item: max(
            (beam.quality(p, *item) for p in programs), default=0.0))
    else:
        beam.search(raw, budget, repair=repair, trace=trace)
        for _ in range(min(2, len(menu))):
            hypotheses = beam.consistent()
            if len(hypotheses) >= 2:
                matrix = [[beam.states[h][beam.index[x]] for x in available] for h in hypotheses]
                entropies, best, peak = disagreement(matrix)
            else:
                entropies, best, peak = [0.0] * len(available), 0, 0.0
            if not active:
                index = rng.randrange(len(available))
            elif peak:
                index = best
            else:
                index = max(range(len(available)), key=lambda i: (
                    len({v for row in available[i] for v in row}),
                    sum(v != 0 for row in available[i] for v in row)))
            chosen = available.pop(index)
            observed = poke(chosen)
            beam.raw += (observed,)
            eliminated = tuple(p for p in hypotheses if not all(map(all, beam.fits(p))))
            probes.append(ProbeRecord(chosen, observed[0][1], entropies[index], peak,
                                      tuple(entropies), hypotheses, eliminated))
            beam.search(beam.raw, budget, repair=repair, trace=trace)
            resyntheses += 1
        retry_frames = beam.raw

    before = beam.diagnose(hypotheses)
    used_tta, tta_ms, drift, hindsight = False, 0.0, 0.0, 0
    if retry and not before[0] and hasattr(ranker, "adapt"):
        # Match rollout work and retry budgets across all controls. Only
        # zero-shot misses may update the model for the shared retry call.
        examples, hindsight = beam.hindsight(retry_frames, retry_omit)
        if tta:
            with ranker.adapt(examples, ticks=8) as adaptation:
                beam.search(retry_frames, budget, retry_omit, repair=repair, trace=trace)
            used_tta, tta_ms, drift = True, adaptation.milliseconds, adaptation.drift
        else:
            beam.search(retry_frames, budget, retry_omit, repair=repair, trace=trace)

    programs, channel, shift = beam.diagnose(hypotheses)
    reason = ("exact recorded consistency" if programs else
              "no uniquely diagnosed compact witness within the synthesis budget")
    return Result(programs, channel, shift, tuple(probes), menu, beam.max_ticks, used_tta, tta_ms,
                  drift, beam.spent + hindsight, beam.spent * len(beam.index) + beam.local_grids,
                  (perf_counter() - start) * 1000, reason, resyntheses, hindsight,
                  tuple(beam.tick_calls), used_tta and bool(programs), tuple(beam.synthesis_calls),
                  hypotheses, beam.repair_steps)


def is_repairable(trace, law):
    """Prereg §3.2 REPAIRABLE classification for one no-program failure.

    REPAIRABLE iff the true ``(d-1)``-prefix was executed and the best executed
    residual (over executed paths of length at least two) has fewer than four
    mismatched cells.
    """
    if trace is None:
        return False
    prefix = tuple(law[:-1])
    executed = {tuple(entry["path"]) for entry in trace}
    if prefix not in executed:
        return False
    best = min((entry["mismatches"] for entry in trace if len(entry["path"]) >= 2),
               default=None)
    return best is not None and best < 4


def classify_failures(records):
    """Freeze ``N_fail`` and count REPAIRABLE no-program failures from a control trace.

    ``records`` is an iterable of mappings with ``law``, ``trace``, ``programs`` and
    ``solved``. A no-program failure is one that found no program and did not solve.
    """
    n_fail = repairable_failures = 0
    details = []
    for record in records:
        if record["programs"] or record["solved"]:
            continue
        n_fail += 1
        flag = is_repairable(record["trace"], record["law"])
        repairable_failures += int(flag)
        details.append({"task_index": record.get("task_index"), "law": list(record["law"]),
                        "repairable": bool(flag)})
    return {"N_fail": n_fail, "repairable": repairable_failures, "details": details}


def anti_cripple_loss(control, treatment):
    """Tasks the control solves at T=1 but the supplementary R=8 arm does not."""
    return sorted(task for task, solved in control.items()
                  if solved and not treatment.get(task, False))


STRUCTURAL_AXES = {"ast_depth": 3, "ambiguity_trap": 2, "sensor_deception": 2,
                   "rule_shift_trap": 2}
LAYOUT = tuple(TOKENS.index((name, 0)) for name in
               ("rot90", "rot180", "flip_h", "flip_v", "transpose",
                "shift_right", "shift_down", "gravity_down"))
DYNAMICS = tuple(TOKENS.index((name, 0)) for name in
                 ("shift_right", "shift_down", "gravity_down", "invert_nonzero",
                  "mirror_overlay_h", "mirror_overlay_v", "xor_overlay"))


def draw_program(rng, depth, *, broad=False):
    """Sample a compositional curriculum without storing candidate programs."""
    if broad or rng.random() < 0.20:
        return tuple(rng.sample(range(len(TOKENS)), depth))
    choices = (LAYOUT, DYNAMICS, LAYOUT, DYNAMICS)
    return _structured(rng, choices, depth)


def uniform_program(rng):
    """Sample the clean control uniformly over atoms, conditional on a uniform depth."""
    return tuple(rng.choices(range(len(TOKENS)), k=rng.randint(2, 4)))


def _structured(rng, choices, depth):
    result = []
    for group in choices[:depth]:
        result.append(rng.choice(tuple(token for token in group if token not in result)))
    return tuple(result)


def active_group(rng, depth):
    prefix = _structured(rng, (LAYOUT, DYNAMICS, LAYOUT, DYNAMICS), depth - 1)
    suffixes = rng.sample(tuple(token for token, (name, _) in enumerate(TOKENS)
                                if name != "border_fill" and token not in prefix), 4)
    return tuple((*prefix, tail) for tail in suffixes)


class Quota:
    def __init__(self, slots):
        if slots < 1:
            raise ValueError("positive world quota required")
        self.slots = slots
        self.solvable = set()
        self.noise = 0

    def admit(self, arena, spec, rng, *, allow_r4=False, noise_key=None):
        if len(self.solvable) + self.noise >= self.slots:
            return False
        if spec.kind == "r4" and (not allow_r4 or 4 * (self.noise + 1) > len(self.solvable)):
            return False
        if spec in self.solvable:
            return False
        try:
            proof = arena.witness(spec, rng, noise_key=noise_key)
        except ValueError:
            return False
        if spec.kind == "r4" and proof["no_witness"] and not proof["solvable"]:
            self.noise += 1
            return True
        if spec.kind != "r4" and proof["solvable"]:
            self.solvable.add(spec)
            return True
        return False


class Dark(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(12, 640), nn.GELU(), nn.Linear(640, 896), nn.GELU(),
                                  nn.Linear(896, 640), nn.GELU())
        self.axes = nn.Linear(640, sum(STRUCTURAL_AXES.values()))
        nn.init.zeros_(self.axes.weight)
        nn.init.zeros_(self.axes.bias)

    @property
    def device(self):
        return self.axes.weight.device

    def forward(self, context):
        return self.axes(self.body(context)).split(tuple(STRUCTURAL_AXES.values()), dim=-1)

    def sample(self, context, generator):
        values = torch.tensor(context, dtype=torch.float32, device=self.device)
        scores = self(values)
        draw = tuple(int(torch.multinomial(row.detach().softmax(-1), 1, generator=generator))
                     for row in scores)
        log_probs = tuple(row.log_softmax(-1) for row in scores)
        return draw, (sum(row[i] for row, i in zip(log_probs, draw)),
                      -sum((row.exp() * row).sum() for row in log_probs))

    def world(self, axes, rng, *, compound=False):
        depth, ambiguity, sensor, shift = axes
        depth += 2
        if compound:
            sensor, shift = 1, 1
        if sensor or shift:
            pre = draw_program(rng, depth, broad=bool(ambiguity))
            post = draw_program(rng, depth, broad=bool(ambiguity)) if shift else None
            decoy = draw_program(rng, depth, broad=bool(ambiguity)) if sensor else None
            return WorldSpec(pre, post, decoy, rng.randrange(3) if sensor else None,
                             rng.randrange(3, 6) if shift else None, "hostile")
        if ambiguity:
            first, *others = active_group(rng, depth)
            return WorldSpec(first, kind="active", witnesses=tuple(others))
        return WorldSpec(draw_program(rng, depth))

    def archive(self, path, stage, break_share):
        file = Path(path) / f"dark_hof_{stage:02d}.pt"
        torch.save({"weights": self.state_dict(), "stage": stage, "break_share": break_share}, file)
        return file.name


def context_vector(stage, observations):
    """Describe rolling scalar outcomes and training progress only."""
    recent = observations[-10:]
    return (float(stage), len(recent) / 10, *recent, *((0.5,) * (10 - len(recent))))


def break_share_step(optimizer, trace, light_passed, history):
    log_probability, entropy = trace
    break_share = float(not light_passed)
    recent = history[-10:]
    baseline = sum(recent) / len(recent) if recent else 0.5
    optimizer.zero_grad(set_to_none=True)
    ((baseline - break_share) * log_probability - 0.03 * entropy).backward()
    optimizer.step()
    return break_share


def laws(spec):
    return {p for p in (spec.pre, spec.post, spec.decoy, *spec.witnesses) if p is not None}
