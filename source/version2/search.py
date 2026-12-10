"""Expanded-library search on public observations with primitive worker budgets."""

from __future__ import annotations

from copy import copy
from heapq import heappop, heappush
from time import perf_counter
from typing import NamedTuple

import torch

from .brain import ADAPT_STEPS, ATOM_COUNT, similarity, transitions
from .dsl import STEP_BATCH
from .epistemic import BUDGET, HINDSIGHT_BUDGET, HINDSIGHT_LEVELS, ROOT_WIDTH, Beam


DEEP_BUDGET = 384
DEEP_ROOT_WIDTH = 12
TICKS = 8
MAX_DEPTH = 4
SEARCH_WAVE = 12
HINDSIGHT_PRIOR_WIDTH = 12
HINDSIGHT_AUXILIARY_WIDTH = 6


class SearchWork(NamedTuple):
    primitive_tickets: int = 0
    candidate_actions: int = 0
    policy_grid_executions: int = 0


class _EncodedRanker:
    def __init__(self, ranker):
        self.ranker = ranker

    def guided_rank(self, contexts, prefixes, ticks, adaptive, *, auxiliary=False):
        encoded = [self.ranker.library.encode(path) for path in prefixes]
        return self.ranker.guided_rank(contexts, encoded, ticks, adaptive, auxiliary=auxiliary)


class MacroBeam(Beam):
    """Track candidate endpoints separately from the primitive trajectory cache."""

    def __init__(self, arena, ranker, raw):
        super().__init__(arena, _EncodedRanker(ranker), raw, (), TICKS, False)
        self.library = ranker.library
        self.endpoints = {}

    def fork(self):
        """Continue from the same completed beam without modifying the original."""
        branch = copy(self)
        branch.states = self.states.copy()
        branch.endpoints = self.endpoints.copy()
        branch.tick_calls = self.tick_calls.copy()
        branch.auxiliary_rows = self.auxiliary_rows.copy()
        return branch

    def _save_state(self, path, grids):
        if self.states.setdefault(path, grids) != grids:
            raise RuntimeError("isolated primitive replay changed a cached state")

    def _dispatch(self, extensions):
        if not extensions:
            return
        # Execute every action's first atom, then execute the second atom of each
        # macro against its actual worker result, even for a cached midpoint.
        first = self.arena.steps([(path[-cost], self.states[path[:-cost]])
                                  for path, cost in extensions], policy=True)
        second = []
        for (path, cost), grids in zip(extensions, first, strict=True):
            if cost == 2:
                self._save_state(path[:-1], grids)
                second.append((path, grids))
            else:
                self._save_state(path, grids)
        if second:
            finals = self.arena.steps([(path[-1], grids) for path, grids in second], policy=True)
            for (path, _), grids in zip(second, finals, strict=True):
                self._save_state(path, grids)
        self.endpoints.update(dict.fromkeys(path for path, _ in extensions))

    def _viable_action(self, path, cost):
        if cost == 1:
            return self.viable(path, self.raw, None)
        predicted = self.states[path]
        if predicted == self.states[path[:-cost]]:
            return False
        return any(any(map(any, grid)) for grid in predicted) or not any(
            any(map(any, target)) for frame in self.raw for _, target in frame)

    def run(self, quota, root_width):
        if quota < 1 or not 1 <= root_width <= self.library.size:
            raise ValueError("invalid expanded-library search budget or root width")
        initial_tickets = self.arena.policy_programs
        initial_grids = self.arena.policy_executions
        pending = []

        def schedule(parents, *, root=False):
            if not parents:
                return
            scores, guidance = self.rank_with_guidance([p for p, _ in parents], self.raw, None)
            for parent, log_prob in parents:
                value, remaining = guidance[parent]
                choices = []
                for action, policy in enumerate(scores[parent]):
                    atoms = self.library.action_atoms(action)
                    if len(parent) + len(atoms) <= MAX_DEPTH:
                        cumulative = log_prob + policy
                        choices.append((-(cumulative + 1.3 * value - 0.95 * remaining),
                                        (*parent, *atoms), cumulative, len(atoms)))
                if root:
                    choices = sorted(choices)[:root_width]
                for choice in choices:
                    heappush(pending, choice)

        schedule([((), 0.0)], root=True)
        tickets, actions = 0, 0
        seen = set()
        while tickets < quota:
            if not pending:
                raise RuntimeError("expanded-library queue exhausted before the matched budget")
            extensions, visited = [], []
            charged = 0
            while pending and len(visited) < SEARCH_WAVE and charged < quota - tickets:
                _, path, log_prob, cost = heappop(pending)
                if path in seen:
                    continue
                if path not in self.endpoints:
                    if cost > quota - tickets - charged:
                        continue
                    extensions.append((path, cost))
                    charged += cost
                visited.append((path, log_prob, cost))
                seen.add(path)
            self._dispatch(extensions)
            tickets += charged
            actions += len(extensions)
            schedule([(path, score) for path, score, cost in visited
                      if len(path) < MAX_DEPTH and self._viable_action(path, cost)])

        actual_tickets = self.arena.policy_programs - initial_tickets
        actual_grids = self.arena.policy_executions - initial_grids
        if (actual_tickets, actual_grids) != (quota, quota * len(self.index)):
            raise RuntimeError("worker synthesis work differs from the matched primitive budget")
        self.spent += actual_tickets
        return SearchWork(actual_tickets, actions, actual_grids)

    def programs(self):
        """Lock the first public-consistent candidate in endpoint insertion order."""
        for path in self.endpoints:
            if len(path) >= 2 and all(map(all, self.fits(path))):
                return (path,)
        return ()


def _timed_search(beam, quota, width):
    start = perf_counter()
    work = beam.run(quota, width)
    return work, (perf_counter() - start) * 1000


def _receipt(beam, initial, search_ms, *, rollout=SearchWork(), retry=SearchWork(),
             rollout_ms=0.0, fallback_tickets=0, adapt_ms=0.0, eligible=0, updates=0):
    return {
        "programs": beam.programs(),
        "primitive_tickets": initial.primitive_tickets + rollout.primitive_tickets + retry.primitive_tickets,
        "candidate_actions": initial.candidate_actions + rollout.candidate_actions + retry.candidate_actions,
        "policy_grid_executions": (initial.policy_grid_executions + rollout.policy_grid_executions
                                   + retry.policy_grid_executions),
        "permanent_drift": 0.0,
        "initial_primitive_tickets": initial.primitive_tickets,
        "rollout_primitive_tickets": rollout.primitive_tickets,
        "rollout_fallback_primitive_tickets": fallback_tickets,
        "retry_primitive_tickets": retry.primitive_tickets,
        "rollout_policy_grid_executions": rollout.policy_grid_executions,
        "adapt_updates": updates,
        "hindsight_attempted": bool(rollout.primitive_tickets),
        "adaptation_eligible": eligible,
        "search_ms": search_ms,
        "adapt_ms": adapt_ms,
        "rollout_ms": rollout_ms,
    }


def _trajectory_rows(states, paths, indices):
    rows = []
    for path in paths:
        trajectories = [[states[path[:i]][index] for i in range(len(path) + 1)] for index in indices]
        rows.extend(transitions(path, trajectories))
    return rows


def _short_root_hindsight(beam, singletons):
    """Preserve the primitive rollout when macros concentrate its root pool."""
    first_quota, second_quota = HINDSIGHT_LEVELS[1:]
    beam.auxiliary_rows = []
    priors = beam.rank_with_guidance([()], beam.raw, None, auxiliary=True)[0][()]
    top = sorted(range(ATOM_COUNT), key=priors.__getitem__, reverse=True)[:HINDSIGHT_PRIOR_WIDTH]
    if beam.auxiliary_rows:
        auxiliary = [max(row[op] for row in beam.auxiliary_rows) for op in range(ATOM_COUNT)]
        top.extend(op for op in sorted(range(ATOM_COUNT), key=auxiliary.__getitem__, reverse=True)
                   [:HINDSIGHT_AUXILIARY_WIDTH] if op not in top)

    def ordered_children(parents, quota, reserved=()):
        paths = ((*parent, atom) for parent in parents if len(parent) < MAX_DEPTH for atom in top)
        ranked = sorted(((sum(priors[op] for op in path), path) for path in paths if path not in reserved),
                        reverse=True)
        return [path for _, path in ranked[:quota]]

    root_paths = singletons or [()]
    first = ordered_children(root_paths, first_quota)
    deficit = first_quota - len(first)
    second = ordered_children(first, second_quota)
    # Reserve the inherited second wave. An evaluated Deep prefix can seed a
    # distinct first-wave extension even if the normal rollout also uses it.
    fallback_prefixes = (path for path in beam.states if len(path) == 2)
    fallback = ordered_children(fallback_prefixes, deficit, set(second)) if deficit else []
    first.extend(fallback)
    if (len(first), len(second)) != (first_quota, second_quota):
        raise RuntimeError("public Deep states cannot fund both primitive Hindsight waves")

    grids = tuple(beam.index[source] for frame in beam.raw for source, _ in frame)
    indices = tuple(dict.fromkeys((grids[0], grids[len(grids) // 2], grids[-1])))
    seed_paths = dict.fromkeys(((), *root_paths))
    for path in fallback:
        seed_paths.update(dict.fromkeys((path[:1], path[:2])))
    roots = {path: tuple(beam.states[path][i] for i in indices) for path in seed_paths}
    inputs = roots[()]
    for wave in (first, second):
        requests = [(path[-1], roots[path[:-1]]) for path in wave]
        for start in range(0, len(wave), STEP_BATCH):
            group = wave[start:start + STEP_BATCH]
            outputs = beam.arena.steps(requests[start:start + STEP_BATCH], policy=True)
            for path, grids in zip(group, outputs, strict=True):
                if roots.setdefault(path, grids) != grids:
                    raise RuntimeError("isolated Hindsight replay changed a cached public state")

    deep_order = sorted((path for path in beam.states if path), reverse=True,
                        key=lambda path: (beam.quality(path, beam.raw), len(path)))
    goals = {source: target for frame in beam.raw for source, target in frame}
    local_order = sorted((path for path in (*first, *second) if len(path) >= 2), reverse=True,
                         key=lambda path: sum(similarity(grid, goals[source])
                                              for source, grid in zip(inputs, roots[path], strict=True)))
    deep_rows = _trajectory_rows(beam.states, deep_order, indices)
    local_rows = _trajectory_rows(roots, local_order, range(len(inputs)))
    count = min(len(deep_rows), len(local_rows), 48)
    rows = [row for i in range(count) for row in (deep_rows[i * len(deep_rows) // count],
                                                local_rows[i * len(local_rows) // count])]
    beam.local_grids = HINDSIGHT_BUDGET * len(inputs)
    return rows, HINDSIGHT_BUDGET, deficit


def _rollout(beam):
    initial_tickets = beam.arena.policy_programs
    initial_grids = beam.arena.policy_executions
    start = perf_counter()
    singletons = [path for path in beam.states if len(path) == 1]
    if len(singletons) * HINDSIGHT_PRIOR_WIDTH >= HINDSIGHT_LEVELS[1]:
        examples, spent = beam.hindsight(beam.raw, None)
        fallback_tickets = 0
    else:
        examples, spent, fallback_tickets = _short_root_hindsight(beam, singletons)
    encoded = [beam.library.recode_transition(row) for row in examples]
    elapsed = (perf_counter() - start) * 1000
    tickets = beam.arena.policy_programs - initial_tickets
    grids = beam.arena.policy_executions - initial_grids
    if tickets != spent or spent != HINDSIGHT_BUDGET or grids != beam.local_grids:
        raise RuntimeError("worker rollout work differs from the inherited Hindsight budget")
    return encoded, SearchWork(tickets, tickets, grids), elapsed, fallback_tickets


def _bytes(tensor):
    return tensor.detach().contiguous().reshape(-1).view(torch.uint8)


def _adapted_retry(beam, ranker, examples):
    start = perf_counter()
    saved = {name: value.detach().clone() for name, value in ranker.state_dict().items()}
    try:
        with torch.enable_grad(), ranker.adapt(examples, ticks=TICKS) as adaptation:
            work, retry_ms = _timed_search(beam, DEEP_BUDGET, DEEP_ROOT_WIDTH)
        if adaptation.drift != 0.0:
            raise RuntimeError("Hindsight failed its inherited parameter restoration check")
    finally:
        ranker.load_state_dict(saved, strict=True)
        restored = ranker.state_dict()
        if any(not torch.equal(_bytes(value), _bytes(restored[name])) for name, value in saved.items()):
            raise RuntimeError("Hindsight failed to restore persistent model bytes")
    adapt_ms = (perf_counter() - start) * 1000 - retry_ms
    return work, retry_ms, adapt_ms


def evaluate_task(arena, raw, trained, untrained):
    """Lock all v2 Set B decisions using only the three passive public pairs."""
    if len(raw) != 3 or any(len(frame) != 1 for frame in raw):
        raise ValueError("the v2 gate requires three passive single-channel observations")
    fast_beam = MacroBeam(arena, trained, raw)
    fast, fast_ms = _timed_search(fast_beam, BUDGET, ROOT_WIDTH)
    deep_beam = MacroBeam(arena, trained, raw)
    deep, deep_ms = _timed_search(deep_beam, DEEP_BUDGET, DEEP_ROOT_WIDTH)
    deep_row = _receipt(deep_beam, deep, deep_ms)
    hindsight_row, sham_row = deep_row.copy(), deep_row.copy()
    if not deep_row["programs"]:
        examples, rollout, rollout_ms, fallback_tickets = _rollout(deep_beam)
        if examples:
            hindsight_beam, sham_beam = deep_beam.fork(), deep_beam.fork()
            retry, retry_ms, adapt_ms = _adapted_retry(hindsight_beam, trained, examples)
            hindsight_row = _receipt(hindsight_beam, deep, deep_ms + rollout_ms + retry_ms,
                                     rollout=rollout, retry=retry, rollout_ms=rollout_ms,
                                     fallback_tickets=fallback_tickets, adapt_ms=adapt_ms,
                                     eligible=len(examples), updates=ADAPT_STEPS)
            retry, retry_ms = _timed_search(sham_beam, DEEP_BUDGET, DEEP_ROOT_WIDTH)
            sham_row = _receipt(sham_beam, deep, deep_ms + rollout_ms + retry_ms,
                                rollout=rollout, retry=retry, rollout_ms=rollout_ms,
                                fallback_tickets=fallback_tickets, eligible=len(examples))
        else:
            hindsight_row = _receipt(deep_beam, deep, deep_ms + rollout_ms,
                                     rollout=rollout, rollout_ms=rollout_ms, fallback_tickets=fallback_tickets)
            sham_row = hindsight_row.copy()
    control_beam = MacroBeam(arena, untrained, raw)
    control, control_ms = _timed_search(control_beam, DEEP_BUDGET, DEEP_ROOT_WIDTH)
    return {
        "fast": _receipt(fast_beam, fast, fast_ms),
        "deep": deep_row,
        "hindsight": hindsight_row,
        "sham": sham_row,
        "untrained": _receipt(control_beam, control, control_ms),
    }
