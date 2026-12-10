"""Beam search with strict ticket accounting, sham control, and hindsight TTA for v3.1.

Deep, Sham, and Deep+Hindsight all call the single `_beam_search` with the same
budget/width-derived parameters and no cached-output re-entry. Sham is the
identical rollout+retry path with zero adaptation updates.
"""

from copy import deepcopy
import gc
from dataclasses import asdict, dataclass
from hashlib import sha256
from types import SimpleNamespace
import json
import os
from random import Random
import struct
import zlib
from typing import Any, Mapping, Sequence

import torch
from torch import nn

from version3.brain import Light, Transition, weights_sha256
from version3.dsl import Grid, MAX_DEPTH
from version3.library import Library, TaskSpec
from version3.worker import V3Arena
from .library import EXPANDING_OPS, SHAPE_CHANGING_OPS


FAST_BUDGET = 72
FAST_WIDTH = 8
DEEP_BUDGET = 1024
DEEP_WIDTH = 20
HINDSIGHT_ROLLOUT = 128
HINDSIGHT_UPDATES = 18
HINDSIGHT_RETRY = DEEP_BUDGET
HINDSIGHT_MAX = DEEP_BUDGET + HINDSIGHT_ROLLOUT + HINDSIGHT_RETRY
SHAM_ROLLOUT = HINDSIGHT_ROLLOUT
SHAM_RETRY = DEEP_BUDGET
VALUE_WEIGHT = 0.5
BAG_WEIGHT = 0.25


def beam_params(budget: int, width: int) -> dict[str, int]:
    """Single parameter source for every beam-search invocation."""
    deep = budget >= DEEP_BUDGET
    return {
        "budget": int(budget),
        "width": int(width),
        "root_k": 40 if deep else int(width) * 2,
        "step2_limit": max(width * 3 + 11, 80) if deep else width * 3,
        "step3_limit": max(width * 5, 100) if deep else width * 5,
        "branch_top_nodes": 8 if deep else 0,
        "branch_top": width + 18 if deep else width,
        "branch_rest": width + 6 if deep else width,
    }


@dataclass(frozen=True)
class SolveReceipt:
    task_id: str
    solved: bool
    stage: str
    program: tuple[int, ...] | None
    expanded_program: tuple[int, ...] | None
    tickets: int
    rollout_tickets: int
    retry_tickets: int
    permanent_drift: float
    prediction: Grid | None


@dataclass(frozen=True)
class _BeamNode:
    tokens: tuple[int, ...]
    expanded: tuple[int, ...]
    grids: tuple[Grid, ...]
    score: float


def _grid_similarity(actual: tuple[Grid, ...], target: tuple[Grid, ...]) -> float:
    if not actual or len(actual) != len(target):
        return 0.0
    total = 0.0
    for g_a, g_t in zip(actual, target):
        ha, wa = len(g_a), len(g_a[0])
        ht, wt = len(g_t), len(g_t[0])
        h_max, w_max = max(ha, ht), max(wa, wt)
        matches = 0
        for y in range(min(ha, ht)):
            row_a, row_t = g_a[y], g_t[y]
            for x in range(min(wa, wt)):
                if row_a[x] == row_t[x]:
                    matches += 1
        shape_bonus = 0.2 if (ha == ht and wa == wt) else 0.0
        total += shape_bonus + 0.8 * (matches / max(1, h_max * w_max))
    return total / len(target)


def _empty_counters() -> dict[str, int]:
    return {"proposed": 0, "collisions": 0, "evaluated": 0, "no_op": 0}


def _evaluate_chunked(arena, programs, grids):
    # Transport-only RPC chunker (Rev 5 addendum): cap programs per
    # AppContainer RPC by example count so no request approaches the
    # 75 ms worker limit. Bit-identical: exact candidate order, outputs,
    # and primitive ticket counts vs one unchunked evaluate.
    progs = list(programs)
    max_per_rpc = max(1, 16 // max(1, len(grids)))
    if len(progs) <= max_per_rpc:
        return arena.evaluate(progs, grids)
    outputs = []
    tickets = 0
    noop = []
    for start in range(0, len(progs), max_per_rpc):
        res = arena.evaluate(progs[start:start + max_per_rpc], grids)
        outputs.extend(res.outputs)
        tickets += int(res.primitive_tickets)
        noop.extend(getattr(res, "noop_programs", ()) or ())
    return SimpleNamespace(
        outputs=tuple(outputs), primitive_tickets=tickets, noop_programs=tuple(noop)
    )


def _beam_search(
    arena: V3Arena,
    model: Light,
    library: Library,
    task: TaskSpec,
    *,
    budget: int,
    width: int,
    consensus: bool = True,
    already_evaluated: set[tuple[int, ...]] | None = None,
) -> dict[str, Any]:
    example_inputs = tuple(ex[0] for ex in task.examples)
    target_grids = tuple(ex[1] for ex in task.examples)
    params = beam_params(budget, width)
    search_budget = budget - MAX_DEPTH if budget > 2 * MAX_DEPTH else budget
    beam: list[_BeamNode] = [_BeamNode((), (), example_inputs, 0.0)]
    evaluated_set: set[tuple[int, ...]] = set(already_evaluated) if already_evaluated else set()
    seen_grids: set[tuple[Grid, ...]] = {example_inputs}
    overflow: list[tuple[float, tuple[int, ...], tuple[int, ...]]] = []
    eval_history: list[tuple[float, tuple[int, ...], tuple[int, ...], tuple[Grid, ...]]] = []
    counters = _empty_counters()
    used_tickets = 0
    step = 0

    def verify_locked(tokens, expanded):
        pred_res = _evaluate_chunked(arena, (expanded,), (task.test_input,))
        prediction = pred_res.outputs[0][0]
        return {
            "public_locked": True,
            "solved": prediction == task.test_output,
            "program": tokens,
            "expanded_program": expanded,
            "prediction": prediction,
            "tickets": used_tickets + pred_res.primitive_tickets,
            "evaluated_set": evaluated_set,
            "eval_history": eval_history,
            "counters": counters,
        }

    while (beam or overflow) and used_tickets < search_budget:
        if beam:
            step += 1
            contexts = [tuple(zip(node.grids, target_grids)) for node in beam]
            rank = model.guided_rank(contexts, consensus=consensus)
            log_probs = rank.log_policy.detach().cpu().numpy()
            rem_ops = rank.remaining_ops.detach().cpu().numpy()
            bag_logits = rank.bag_ops.detach().cpu().numpy() if getattr(rank, "bag_ops", None) is not None else None
            progress_vals = rank.progress.detach().cpu().numpy() if getattr(rank, "progress", None) is not None else None
            token_prims = [library.expand(t) for t in range(library.vocab_size)]
            cand_map: dict[tuple[int, ...], tuple[float, int, tuple[int, ...], tuple[int, ...]]] = {}
            per_node_lists: list[list[tuple[float, tuple[int, ...], tuple[int, ...]]]] = []
            root_k = min(library.vocab_size, params["root_k"])
            for node_idx, node in enumerate(beam):
                rem_cap = MAX_DEPTH - len(node.expanded)
                if rem_cap <= 0:
                    continue
                valid_toks = [tok for tok in range(library.vocab_size) if library.token_cost(tok) <= rem_cap]
                if bag_logits is not None:
                    bag_bonus = [
                        float(sum(float(bag_logits[node_idx, p]) for p in token_prims[t]) / max(1, len(token_prims[t])))
                        for t in range(library.vocab_size)
                    ]
                else:
                    bag_bonus = [0.0] * library.vocab_size
                prog_term = VALUE_WEIGHT * float(progress_vals[node_idx]) if progress_vals is not None else 0.0
                scores = [
                    float(log_probs[node_idx, t]) + 0.25 * float(rem_ops[node_idx, t]) + BAG_WEIGHT * bag_bonus[t] + prog_term
                    for t in range(library.vocab_size)
                ]
                valid_toks.sort(key=lambda t: scores[t], reverse=True)
                if step == 1:
                    branch_k = root_k
                elif node_idx < params["branch_top_nodes"] and budget >= DEEP_BUDGET:
                    branch_k = min(library.vocab_size, params["branch_top"])
                else:
                    branch_k = min(library.vocab_size, params["branch_rest"])
                node_cands = []
                for tok in valid_toks[:branch_k]:
                    counters["proposed"] += 1
                    new_expanded = node.expanded + library.expand(tok)
                    if new_expanded in evaluated_set:
                        counters["collisions"] += 1
                        continue
                    new_score = node.score + scores[tok]
                    prev = cand_map.get(new_expanded)
                    if prev is None or new_score > prev[0]:
                        cand_map[new_expanded] = (new_score, node_idx, node.tokens + (tok,), new_expanded)
                    node_cands.append((new_score, node.tokens + (tok,), new_expanded))
                per_node_lists.append(node_cands)

            interleaved: list[tuple[float, tuple[int, ...], tuple[int, ...]]] = []
            seen_cand: set[tuple[int, ...]] = set()
            all_best: list[tuple[float, tuple[int, ...], tuple[int, ...]]] = []
            for rank_i in range(3):
                max_nodes = len(per_node_lists) if rank_i < 2 else min(9, len(per_node_lists))
                rank_slice = []
                for idx_n in range(max_nodes):
                    lst = per_node_lists[idx_n]
                    if rank_i < len(lst):
                        item = lst[rank_i]
                        if item[2] not in seen_cand and cand_map.get(item[2], (None, -1))[2] == item[1]:
                            seen_cand.add(item[2])
                            rank_slice.append(item)
                rank_slice.sort(key=lambda item: (-item[0], item[2]))
                interleaved.extend(rank_slice)
            for idx_n, lst in enumerate(per_node_lists):
                start_r = 3 if idx_n < 9 else 2
                for item in lst[start_r:]:
                    if item[2] not in seen_cand and cand_map.get(item[2], (None, -1))[2] == item[1]:
                        seen_cand.add(item[2])
                        all_best.append(item)
            all_best.sort(key=lambda item: (-item[0], item[2]))
            interleaved.extend(all_best)

            if step == 1:
                step_limit = root_k
            elif step == 2:
                step_limit = params["step2_limit"]
            else:
                step_limit = params["step3_limit"]
            remaining = search_budget - used_tickets
            to_eval: list[tuple[float, tuple[int, ...], tuple[int, ...]]] = []
            spent = 0
            paid = 0
            for item in interleaved:
                expanded = item[2]
                if expanded in evaluated_set:
                    counters["collisions"] += 1
                    continue
                cost = len(expanded)
                if paid < step_limit and spent + cost <= remaining:
                    to_eval.append(item)
                    spent += cost
                    paid += 1
                else:
                    overflow.append(item)
        else:
            overflow.sort(key=lambda item: (-item[0], item[2]))
            remaining = search_budget - used_tickets
            to_eval = []
            spent = 0
            paid = 0
            new_overflow = []
            for item in overflow:
                expanded = item[2]
                if expanded in evaluated_set:
                    counters["collisions"] += 1
                    continue
                cost = len(expanded)
                if paid < min(12, width) and spent + cost <= remaining:
                    to_eval.append(item)
                    spent += cost
                    paid += 1
                else:
                    new_overflow.append(item)
            overflow = new_overflow

        if not to_eval:
            if not beam:
                break
            beam = []
            continue

        for _, _, expanded in to_eval:
            evaluated_set.add(expanded)
        next_pool: list[_BeamNode] = []
        for start in range(0, len(to_eval), 12):
            batch = to_eval[start:start + 12]
            eval_res = _evaluate_chunked(arena, [item[2] for item in batch], example_inputs)
            used_tickets += eval_res.primitive_tickets
            for c_score, c_tokens, c_expanded, out_grids in zip(
                [b[0] for b in batch], [b[1] for b in batch], [b[2] for b in batch], eval_res.outputs
            ):
                counters["evaluated"] += 1
                eval_history.append((c_score, c_tokens, c_expanded, out_grids))
                if out_grids == target_grids:
                    return verify_locked(c_tokens, c_expanded)
                if out_grids == example_inputs:
                    counters["no_op"] += 1
                if out_grids not in seen_grids and len(c_expanded) < MAX_DEPTH:
                    seen_grids.add(out_grids)
                    next_pool.append(_BeamNode(c_tokens, c_expanded, out_grids, c_score))
        next_pool.sort(key=lambda node: (-node.score, node.expanded))
        b_extra = 4 if (budget >= DEEP_BUDGET and step in (1, 2)) else 0
        beam_cap = min(len(next_pool), width + b_extra if budget >= DEEP_BUDGET else width)
        beam = next_pool[:beam_cap]

    return {
        "public_locked": False, "solved": False, "program": None, "expanded_program": None,
        "prediction": None, "tickets": used_tickets, "evaluated_set": evaluated_set,
        "eval_history": eval_history, "counters": counters,
    }


def _collect_her_rollouts(
    arena: V3Arena,
    model: Light,
    library: Library,
    task: TaskSpec,
    eval_history: Sequence[tuple[float, tuple[int, ...], tuple[int, ...], tuple[Grid, ...]]],
    evaluated_set: set[tuple[int, ...]],
    *,
    rollout_budget: int,
    seed: int,
    consensus: bool,
) -> tuple[list[Transition], int, set[tuple[int, ...]]]:
    example_inputs = tuple(ex[0] for ex in task.examples)
    target_grids = tuple(ex[1] for ex in task.examples)
    rng = Random(seed)
    near_misses = []
    for _, _, expanded, out_grids in eval_history:
        if len(expanded) < MAX_DEPTH:
            near_misses.append((_grid_similarity(out_grids, target_grids), expanded, out_grids))
    near_misses.sort(key=lambda item: (-item[0], item[1]))
    seed_states = near_misses[:8]

    candidates: list[tuple[int, ...]] = []
    seen_local = set(evaluated_set)
    if seed_states:
        contexts = [tuple(zip(grids, target_grids)) for _, _, grids in seed_states]
        rank = model.guided_rank(contexts, consensus=consensus)
        log_probs = rank.log_policy.detach().cpu().numpy()
        per_seed = []
        for idx, (_, prefix_exp, _) in enumerate(seed_states):
            rem_cap = MAX_DEPTH - len(prefix_exp)
            valid = [tok for tok in range(library.vocab_size) if library.token_cost(tok) <= rem_cap]
            valid.sort(key=lambda t: float(log_probs[idx, t]), reverse=True)
            per_seed.append([prefix_exp + library.expand(tok) for tok in valid[:6]])
        for k_idx in range(6):
            for seq_list in per_seed:
                if k_idx < len(seq_list) and seq_list[k_idx] not in seen_local:
                    seen_local.add(seq_list[k_idx])
                    candidates.append(seq_list[k_idx])

    root_rank = model.guided_rank([tuple(zip(example_inputs, target_grids))], consensus=consensus)
    root_lp = root_rank.log_policy[0].detach().cpu().numpy()
    if getattr(root_rank, "bag_ops", None) is not None:
        root_bag = root_rank.bag_ops[0].detach().cpu().numpy()
        root_scores = [
            float(root_lp[t]) + BAG_WEIGHT * float(
                sum(float(root_bag[p]) for p in library.expand(t)) / max(1, len(library.expand(t)))
            )
            for t in range(library.vocab_size)
        ]
    else:
        root_scores = [float(x) for x in root_lp]
    root_order = sorted(range(library.vocab_size), key=lambda t: root_scores[t], reverse=True)
    for tok in root_order:
        exp = library.expand(tok)
        if exp not in seen_local:
            seen_local.add(exp)
            candidates.append(exp)
    top_roots = root_order[:20]
    rng.shuffle(top_roots)
    for t1 in top_roots:
        for t2 in root_order[:8]:
            exp = library.expand(t1) + library.expand(t2)
            if len(exp) <= MAX_DEPTH and exp not in seen_local:
                seen_local.add(exp)
                candidates.append(exp)

    rollout_progs: list[tuple[int, ...]] = []
    spent = 0
    for prog in candidates:
        if spent + len(prog) <= rollout_budget:
            rollout_progs.append(prog)
            spent += len(prog)
    if not rollout_progs:
        return [], 0, evaluated_set

    transitions: list[Transition] = []
    actual_tickets = 0
    non_winning = set(evaluated_set)
    for start in range(0, len(rollout_progs), 12):
        batch = tuple(rollout_progs[start:start + 12])
        trajs = arena.trajectories(batch, example_inputs)
        actual_tickets += sum(len(p) for p in batch)
        for prog, trails in zip(batch, trajs):
            d = len(prog)
            final_grids = tuple(trail[-1] for trail in trails)
            if final_grids != target_grids:
                non_winning.add(prog)
            if final_grids == example_inputs:
                continue  # degenerate trajectory: no HER supervision
            # HER relabeling: every executed trajectory supervises its own
            # (state -> achieved final) transitions; similarity to the public
            # target only upweights quality, it never gates inclusion.
            sim = _grid_similarity(final_grids, target_grids)
            quality = 1.0 if final_grids == target_grids else 0.5 + 0.5 * sim
            step_grids = [example_inputs] + [tuple(trail[s] for trail in trails) for s in range(d)]
            toks = library.tokenize(prog)
            pos = 0
            for tok_idx, tok in enumerate(toks):
                transitions.append(Transition(
                    examples=tuple(zip(step_grids[pos], final_grids)),
                    action=tok, remaining=d - pos, quality=quality,
                    suffix=tuple(dict.fromkeys(toks[tok_idx:])),
                ))
                pos += library.token_cost(tok)
            if d >= 2:
                transitions.append(Transition(
                    examples=tuple(zip(step_grids[d - 1], final_grids)),
                    action=prog[-1], remaining=1, quality=quality, suffix=(prog[-1],),
                ))
    transitions.sort(key=lambda row: (-row.quality, row.action, row.remaining))
    return transitions[:64], actual_tickets, non_winning


_collect_hindsight_rollouts = _collect_her_rollouts


def _receipt_from_initial(task, initial, *, stage_if_solved, untrained=False):
    solved = bool(initial["solved"]) if initial["public_locked"] else False
    if untrained:
        stage = "untrained" if solved else "unsolved"
    elif solved:
        stage = stage_if_solved
    else:
        stage = "unsolved"
    return SolveReceipt(
        task_id=task.task_id, solved=solved, stage=stage,
        program=initial["program"] if initial["public_locked"] else None,
        expanded_program=initial["expanded_program"] if initial["public_locked"] else None,
        tickets=int(initial["tickets"]), rollout_tickets=0, retry_tickets=0,
        permanent_drift=0.0,
        prediction=initial["prediction"] if initial["public_locked"] else None,
    )


def _adapt_her(model, transitions, *, steps: int, seed: int, consensus: bool = True):
    # Snapshot/restore HER adaptation on a deepcopy (base weights untouched).
    # Rev 5 deterministic backend policy: prefer EFFICIENT_ATTENTION under
    # deterministic algorithms; on a deterministic-availability RuntimeError
    # fall back to micro-batched MATH (<=8 transitions/chunk with gradient
    # accumulation) so HER attention never materializes unchunked tensors.
    rows = tuple(transitions)
    if steps and not rows:
        raise ValueError("HER adaptation requires rollout transitions")
    before = weights_sha256(model)
    adapted = deepcopy(model)
    if steps:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        rng = Random(seed)
        adapt_batch = min(model.config.batch_size, 16)
        for name, param in adapted.named_parameters():
            param.requires_grad_(not name.startswith("rel_"))
        optimizer = torch.optim.AdamW(
            [p for p in adapted.parameters() if p.requires_grad], lr=1.2e-3
        )
        adapted.train()
        math_micro = False
        for _ in range(steps):
            sampled = rng.choices(rows, k=adapt_batch)
            if math_micro:
                _her_step_math_micro(adapted, optimizer, sampled, consensus=consensus)
                continue
            optimizer.zero_grad(set_to_none=False)
            try:
                batch = adapted.training_batch(sampled)
                loss = adapted.training_loss(batch, consensus=consensus)
                loss.backward()
            except RuntimeError as exc:
                if "deterministic" not in str(exc).lower():
                    raise
                math_micro = True
                optimizer.zero_grad(set_to_none=True)
                _her_step_math_micro(adapted, optimizer, sampled, consensus=consensus)
                continue
            nn.utils.clip_grad_norm_(adapted.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
    adapted.eval()
    if weights_sha256(model) != before:
        raise RuntimeError("HER adaptation changed the frozen base")
    return adapted


def _her_step_math_micro(adapted, optimizer, sampled, *, consensus=True):
    # Micro-batched MATH fallback: <=8 transitions per chunk, mean-weighted
    # gradient accumulation, deterministic algorithms remain enforced.
    prior = os.environ.get("P1_SDPA_MATH")
    os.environ["P1_SDPA_MATH"] = "1"
    try:
        optimizer.zero_grad(set_to_none=True)
        total = max(1, len(sampled))
        for start in range(0, len(sampled), 8):
            chunk = tuple(sampled[start:start + 8])
            batch = adapted.training_batch(chunk)
            loss = adapted.training_loss(batch, consensus=consensus) * (len(chunk) / total)
            loss.backward()
        nn.utils.clip_grad_norm_(adapted.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
    finally:
        if prior is None:
            os.environ.pop("P1_SDPA_MATH", None)
        else:
            os.environ["P1_SDPA_MATH"] = prior


def _retry_precollected(
    arena, model, library, task, initial_tickets, *,
    transitions, rollout_tickets, known_failed, adapt_updates, seed, consensus,
):
    if rollout_tickets > HINDSIGHT_ROLLOUT:
        raise RuntimeError(f"hindsight rollout exceeded {HINDSIGHT_ROLLOUT}: {rollout_tickets}")
    before_sha = weights_sha256(model)
    retry_res = {"public_locked": False, "solved": False, "program": None,
                 "expanded_program": None, "prediction": None, "tickets": 0,
                 "counters": _empty_counters()}
    retry_tickets = 0
    if transitions:
        if adapt_updates:
            adapt_seed = seed + zlib.crc32(task.task_id.encode("utf-8"))
            adapted = _adapt_her(model, transitions, steps=int(adapt_updates), seed=adapt_seed, consensus=consensus)
        else:
            adapted = model
        retry_res = _beam_search(
            arena, adapted, library, task, budget=HINDSIGHT_RETRY, width=DEEP_WIDTH,
            consensus=consensus, already_evaluated=known_failed,
        )
        if adapt_updates:
            del adapted
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        retry_tickets = int(retry_res["tickets"])
        if retry_tickets > HINDSIGHT_RETRY:
            raise RuntimeError(f"hindsight retry exceeded {HINDSIGHT_RETRY}: {retry_tickets}")
    total_tickets = int(initial_tickets) + int(rollout_tickets) + int(retry_tickets)
    if total_tickets > HINDSIGHT_MAX:
        raise RuntimeError(f"total hindsight tickets exceeded {HINDSIGHT_MAX}: {total_tickets}")
    if weights_sha256(model) != before_sha:
        raise RuntimeError("base model weights drifted during hindsight/sham")
    solved = bool(retry_res["public_locked"] and retry_res["solved"])
    stage_name = "hindsight" if adapt_updates else "sham"
    receipt = SolveReceipt(
        task_id=task.task_id, solved=solved, stage=stage_name if solved else "unsolved",
        program=retry_res["program"] if retry_res["public_locked"] else None,
        expanded_program=retry_res["expanded_program"] if retry_res["public_locked"] else None,
        tickets=total_tickets, rollout_tickets=int(rollout_tickets), retry_tickets=retry_tickets,
        permanent_drift=0.0,
        prediction=retry_res["prediction"] if retry_res["public_locked"] else None,
    )
    counters = dict(retry_res.get("counters") or _empty_counters())
    counters["evaluated"] = counters.get("evaluated", 0)
    return receipt, counters


def solve_task(
    arena: V3Arena,
    model: Light,
    library: Library,
    task: TaskSpec,
    *,
    budget: int = DEEP_BUDGET,
    width: int = DEEP_WIDTH,
    hindsight: bool = False,
    sham: bool = False,
    adapt_updates: int = HINDSIGHT_UPDATES,
    seed: int = 21,
    consensus: bool = True,
    untrained: bool = False,
) -> SolveReceipt:
    if budget < 1 or width < 1:
        raise ValueError("budget and width must be positive")
    model.eval()
    before_sha = weights_sha256(model)
    initial = _beam_search(arena, model, library, task, budget=budget, width=width, consensus=consensus)
    if int(initial["tickets"]) > budget:
        raise RuntimeError(f"beam search exceeded budget {budget}: {initial['tickets']}")
    if initial["public_locked"]:
        if weights_sha256(model) != before_sha:
            raise RuntimeError("base model weights drifted during search")
        stage_if = "fast" if budget <= FAST_BUDGET else "deep"
        return _receipt_from_initial(task, initial, stage_if_solved=stage_if, untrained=untrained)
    if not hindsight and not sham:
        if weights_sha256(model) != before_sha:
            raise RuntimeError("base model weights drifted during search")
        return SolveReceipt(task.task_id, False, "unsolved", None, None, int(initial["tickets"]), 0, 0, 0.0, None)
    transitions, rollout_tickets, known_failed = _collect_hindsight_rollouts(
        arena, model, library, task, initial["eval_history"], initial["evaluated_set"],
        rollout_budget=HINDSIGHT_ROLLOUT, seed=seed, consensus=consensus,
    )
    updates = 0 if sham else int(adapt_updates)
    receipt, _counters = _retry_precollected(
        arena, model, library, task, int(initial["tickets"]),
        transitions=transitions, rollout_tickets=rollout_tickets, known_failed=known_failed,
        adapt_updates=updates, seed=seed, consensus=consensus,
    )
    if weights_sha256(model) != before_sha:
        raise RuntimeError("base model weights drifted during hindsight/sham")
    return receipt


def _canonicalize_json(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return struct.pack("!d", obj).hex()
    if isinstance(obj, dict):
        return {str(k): _canonicalize_json(v) for k, v in sorted(obj.items(), key=lambda item: str(item[0]))}
    if isinstance(obj, (list, tuple)):
        return [_canonicalize_json(x) for x in obj]
    if hasattr(obj, "item"):
        return _canonicalize_json(obj.item())
    raise TypeError(f"unsupported type in canonical replay payload: {type(obj)!r}")


def compute_replay_sha256(records: Sequence[dict], metadata: dict) -> str:
    payload = _canonicalize_json({"metadata": metadata, "records": list(records)})
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return sha256(encoded).hexdigest()


def _receipt_to_record(receipt: SolveReceipt) -> dict:
    return {
        "task_id": receipt.task_id, "solved": receipt.solved, "stage": receipt.stage,
        "program": list(receipt.program) if receipt.program is not None else None,
        "expanded_program": list(receipt.expanded_program) if receipt.expanded_program is not None else None,
        "tickets": receipt.tickets, "rollout_tickets": receipt.rollout_tickets,
        "retry_tickets": receipt.retry_tickets, "permanent_drift": float(receipt.permanent_drift),
        "prediction": [list(row) for row in receipt.prediction] if receipt.prediction is not None else None,
    }


def _add_counters(dst: dict[str, int], src: Mapping[str, int]) -> None:
    for key in ("proposed", "collisions", "evaluated", "no_op"):
        dst[key] = dst.get(key, 0) + int(src.get(key, 0))


def _run_task_paths(arena, model, library, task, *, seed, consensus=True, run_hindsight=True):
    counters = _empty_counters()
    fast_res = _beam_search(arena, model, library, task, budget=FAST_BUDGET, width=FAST_WIDTH, consensus=consensus)
    _add_counters(counters, fast_res["counters"])
    fast_r = _receipt_from_initial(task, fast_res, stage_if_solved="fast")
    if fast_r.solved:
        return {"fast": fast_r, "deep": fast_r, "sham": fast_r, "hindsight": fast_r, "final": fast_r, "counters": counters}
    deep_res = _beam_search(arena, model, library, task, budget=DEEP_BUDGET, width=DEEP_WIDTH, consensus=consensus)
    _add_counters(counters, deep_res["counters"])
    deep_r = _receipt_from_initial(task, deep_res, stage_if_solved="deep")
    if deep_res["public_locked"] or not run_hindsight:
        return {"fast": fast_r, "deep": deep_r, "sham": deep_r, "hindsight": deep_r, "final": deep_r, "counters": counters}
    transitions, rollout_tickets, known_failed = _collect_hindsight_rollouts(
        arena, model, library, task, deep_res["eval_history"], deep_res["evaluated_set"],
        rollout_budget=HINDSIGHT_ROLLOUT, seed=seed, consensus=consensus,
    )
    sham_r, sham_counters = _retry_precollected(
        arena, model, library, task, int(deep_res["tickets"]),
        transitions=transitions, rollout_tickets=rollout_tickets, known_failed=known_failed,
        adapt_updates=0, seed=seed, consensus=consensus,
    )
    _add_counters(counters, sham_counters)
    hind_r, hind_counters = _retry_precollected(
        arena, model, library, task, int(deep_res["tickets"]),
        transitions=transitions, rollout_tickets=rollout_tickets, known_failed=known_failed,
        adapt_updates=HINDSIGHT_UPDATES, seed=seed, consensus=consensus,
    )
    _add_counters(counters, hind_counters)
    return {"fast": fast_r, "deep": deep_r, "sham": sham_r, "hindsight": hind_r, "final": hind_r, "counters": counters}


def evaluate_suite(
    arena: V3Arena,
    trained: Light,
    untrained: Light,
    library: Library,
    tasks: Sequence[TaskSpec],
    *,
    seed: int = 21,
    run_hindsight: bool = True,
) -> dict:
    """Evaluate Fast -> Deep -> Sham/Hindsight (matched) and Untrained for one split."""
    trained_before = weights_sha256(trained)
    untrained_before = weights_sha256(untrained)
    fast_solved = deep_solved = sham_solved = hindsight_solved = untrained_solved = 0
    per_depth: dict[int, dict[str, int]] = {}
    fast_receipts: list[SolveReceipt] = []
    deep_receipts: list[SolveReceipt] = []
    sham_receipts: list[SolveReceipt] = []
    hindsight_receipts: list[SolveReceipt] = []
    trained_receipts: list[SolveReceipt] = []
    untrained_receipts: list[SolveReceipt] = []
    replay_records: list[dict] = []
    collisions = _empty_counters()
    max_drift = 0.0
    gt_shape_ops = gt_expand_ops = gt_total_ops = 0
    pred_shape_ops = pred_expand_ops = pred_total_ops = 0
    ast_exact_final = 0

    for task in tasks:
        bucket = per_depth.setdefault(task.depth, {
            "total": 0, "fast": 0, "deep": 0, "sham": 0, "hindsight": 0, "untrained": 0,
        })
        bucket["total"] += 1
        gt_shape_ops += sum(op in SHAPE_CHANGING_OPS for op in task.program)
        gt_expand_ops += sum(op in EXPANDING_OPS for op in task.program)
        gt_total_ops += len(task.program)

        paths = _run_task_paths(arena, trained, library, task, seed=seed, run_hindsight=run_hindsight)
        _add_counters(collisions, paths["counters"])
        fast_r, deep_r, sham_r, hind_r, final_r = paths["fast"], paths["deep"], paths["sham"], paths["hindsight"], paths["final"]
        max_drift = max(max_drift, abs(final_r.permanent_drift))
        if fast_r.solved:
            fast_solved += 1
            bucket["fast"] += 1
        if deep_r.solved:
            deep_solved += 1
            bucket["deep"] += 1
        if sham_r.solved:
            sham_solved += 1
            bucket["sham"] += 1
        if hind_r.solved:
            hindsight_solved += 1
            bucket["hindsight"] += 1
        if final_r.solved and final_r.expanded_program is not None:
            pred_shape_ops += sum(op in SHAPE_CHANGING_OPS for op in final_r.expanded_program)
            pred_expand_ops += sum(op in EXPANDING_OPS for op in final_r.expanded_program)
            pred_total_ops += len(final_r.expanded_program)
            if tuple(final_r.expanded_program) == tuple(task.program):
                ast_exact_final += 1

        untrained_r = solve_task(
            arena, untrained, library, task, budget=DEEP_BUDGET, width=DEEP_WIDTH,
            hindsight=False, seed=seed, untrained=True,
        )
        if untrained_r.solved:
            untrained_solved += 1
            bucket["untrained"] += 1

        fast_receipts.append(fast_r)
        deep_receipts.append(deep_r)
        sham_receipts.append(sham_r)
        hindsight_receipts.append(hind_r)
        trained_receipts.append(final_r)
        untrained_receipts.append(untrained_r)
        replay_records.append({
            "task_id": task.task_id, "split": task.split, "depth": task.depth,
            "size": list(task.size), "ground_truth_program": list(task.program),
            "fast": _receipt_to_record(fast_r), "deep": _receipt_to_record(deep_r),
            "sham": _receipt_to_record(sham_r), "hindsight": _receipt_to_record(hind_r),
            "trained": _receipt_to_record(final_r), "untrained": _receipt_to_record(untrained_r),
        })

    if weights_sha256(trained) != trained_before or weights_sha256(untrained) != untrained_before:
        raise RuntimeError("base model weights drifted during suite evaluation")

    lib_dict = library.to_dict()
    metadata = {
        "seed": seed, "run_hindsight": run_hindsight,
        "fast_budget": FAST_BUDGET, "fast_width": FAST_WIDTH,
        "deep_budget": DEEP_BUDGET, "deep_width": DEEP_WIDTH,
        "hindsight_rollout": HINDSIGHT_ROLLOUT, "hindsight_updates": HINDSIGHT_UPDATES,
        "hindsight_retry": HINDSIGHT_RETRY, "hindsight_max": HINDSIGHT_MAX,
        "sham_rollout": SHAM_ROLLOUT, "sham_retry": SHAM_RETRY,
        "beam_params_deep": beam_params(DEEP_BUDGET, DEEP_WIDTH),
        "beam_params_fast": beam_params(FAST_BUDGET, FAST_WIDTH),
        "config": asdict(trained.config),
        "library": lib_dict,
        "library_sha256": sha256(json.dumps(lib_dict, sort_keys=True, separators=(",", ":")).encode("ascii")).hexdigest(),
        "trained_sha256": trained_before, "untrained_sha256": untrained_before,
        "worker_sha256": arena.attestation().worker_sha256,
    }
    replay_sha = compute_replay_sha256(replay_records, metadata)
    evaluated_total = max(1, collisions["evaluated"])
    return {
        "fast_solved": fast_solved, "deep_solved": deep_solved, "sham_solved": sham_solved,
        "hindsight_solved": hindsight_solved, "untrained_solved": untrained_solved,
        "total": len(tasks),
        "per_depth": {d: per_depth[d] for d in sorted(per_depth)},
        "fast_receipts": fast_receipts, "deep_receipts": deep_receipts,
        "sham_receipts": sham_receipts, "hindsight_receipts": hindsight_receipts,
        "trained_receipts": trained_receipts, "untrained_receipts": untrained_receipts,
        "receipts": trained_receipts, "replay_records": replay_records,
        "replay_sha256": replay_sha, "max_drift": max_drift,
        "collisions": {
            **collisions,
            "no_op_rate": collisions["no_op"] / evaluated_total,
            "collision_rate": collisions["collisions"] / max(1, collisions["proposed"]),
        },
        "op_counts": {
            "gt_shape_changing_ops": gt_shape_ops, "gt_expanding_ops": gt_expand_ops,
            "gt_total_ops": gt_total_ops,
            "gt_shape_changing_rate": gt_shape_ops / max(1, gt_total_ops),
            "gt_expanding_rate": gt_expand_ops / max(1, gt_total_ops),
            "pred_shape_changing_ops": pred_shape_ops, "pred_expanding_ops": pred_expand_ops,
            "pred_total_ops": pred_total_ops,
        },
        "ast_match": {
            "final_exact": ast_exact_final, "final_solved": hindsight_solved,
            "final_exact_rate_of_solved": ast_exact_final / max(1, hindsight_solved),
            "final_exact_rate_of_total": ast_exact_final / max(1, len(tasks)),
        },
    }
