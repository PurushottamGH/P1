"""Macro-guided beam search, bounded hindsight adaptation, and replay hashing for P1-Omega V3.0."""

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from random import Random
import struct
from typing import Any, Mapping, Sequence

from .brain import Light, Transition, weights_sha256
from .dsl import Grid, MAX_DEPTH
from .library import Library, TaskSpec
from .worker import V3Arena


FAST_BUDGET = 72
FAST_WIDTH = 8
DEEP_BUDGET = 384
DEEP_WIDTH = 12
HINDSIGHT_ROLLOUT = 128
HINDSIGHT_UPDATES = 14
HINDSIGHT_RETRY = 384
HINDSIGHT_MAX = 896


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
    """Compute shape-aware cell match accuracy in [0.0, 1.0] across example grids."""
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


def _select_candidates_within_budget(
    ordered_cands: Sequence[tuple[float, tuple[int, ...], tuple[int, ...]]],
    limit: int,
    remaining_budget: int,
    evaluated_set: set[tuple[int, ...]],
    zero_cost: Mapping[tuple[int, ...], Any] | None = None,
) -> tuple[list[tuple[float, tuple[int, ...], tuple[int, ...]]], list[tuple[float, tuple[int, ...], tuple[int, ...]]]]:
    chosen: list[tuple[float, tuple[int, ...], tuple[int, ...]]] = []
    leftover: list[tuple[float, tuple[int, ...], tuple[int, ...]]] = []
    spent = 0
    paid = 0
    for item in ordered_cands:
        _, _, expanded = item
        if expanded in evaluated_set:
            continue
        is_free = zero_cost is not None and expanded in zero_cost
        cost = 0 if is_free else len(expanded)
        if ((is_free and len(chosen) < limit * 2) or paid < limit) and spent + cost <= remaining_budget:
            chosen.append(item)
            spent += cost
            if not is_free:
                paid += 1
        else:
            leftover.append(item)
    return chosen, leftover


def _beam_search(
    arena: V3Arena,
    model: Light,
    library: Library,
    task: TaskSpec,
    *,
    budget: int,
    width: int,
    consensus: bool,
    already_evaluated: set[tuple[int, ...]] | None = None,
    cached_outputs: Mapping[tuple[int, ...], tuple[Grid, ...]] | None = None,
) -> dict[str, Any]:
    example_inputs = tuple(ex[0] for ex in task.examples)
    target_grids = tuple(ex[1] for ex in task.examples)
    search_budget = budget - MAX_DEPTH if budget > 2 * MAX_DEPTH else budget

    beam: list[_BeamNode] = [_BeamNode((), (), example_inputs, 0.0)]
    evaluated_set: set[tuple[int, ...]] = set(already_evaluated) if already_evaluated else set()
    known_cache: dict[tuple[int, ...], tuple[Grid, ...]] = dict(cached_outputs) if cached_outputs else {}
    seen_grids: set[tuple[Grid, ...]] = {example_inputs}
    overflow: list[tuple[float, tuple[int, ...], tuple[int, ...]]] = []
    eval_history: list[tuple[float, tuple[int, ...], tuple[int, ...], tuple[Grid, ...]]] = []
    used_tickets = 0
    step = 0

    def verify_locked(tokens: tuple[int, ...], expanded: tuple[int, ...]) -> dict[str, Any]:
        pred_res = arena.evaluate((expanded,), (task.test_input,))
        total_tickets = used_tickets + pred_res.primitive_tickets
        prediction = pred_res.outputs[0][0]
        return {
            "public_locked": True,
            "solved": prediction == task.test_output,
            "program": tokens,
            "expanded_program": expanded,
            "prediction": prediction,
            "tickets": total_tickets,
            "evaluated_set": evaluated_set,
            "eval_history": eval_history,
        }

    while (beam or overflow) and used_tickets < search_budget:
        if beam:
            step += 1
            contexts = [tuple(zip(node.grids, target_grids)) for node in beam]
            rank = model.guided_rank(contexts, consensus=consensus)
            log_probs = rank.log_policy.detach().cpu().numpy()
            rem_ops = rank.remaining_ops.detach().cpu().numpy()

            cand_map: dict[tuple[int, ...], tuple[float, int, tuple[int, ...], tuple[int, ...]]] = {}
            base_root = 32 if cached_outputs is not None else 22
            root_k = min(library.vocab_size, base_root if budget >= DEEP_BUDGET else width * 2)
            per_node_lists: list[list[tuple[float, tuple[int, ...], tuple[int, ...]]]] = []
            for node_idx, node in enumerate(beam):
                rem_cap = MAX_DEPTH - len(node.expanded)
                if rem_cap <= 0:
                    continue
                valid_toks = [
                    tok for tok in range(library.vocab_size)
                    if library.token_cost(tok) <= rem_cap
                ]
                valid_toks.sort(
                    key=lambda t: float(log_probs[node_idx, t]) + 0.25 * float(rem_ops[node_idx, t]),
                    reverse=True,
                )
                if step == 1:
                    branch_k = root_k
                elif node_idx < 8 and budget >= DEEP_BUDGET:
                    branch_k = min(library.vocab_size, width + 18)
                else:
                    branch_k = min(library.vocab_size, width + 6 if budget >= DEEP_BUDGET else width)
                node_cands: list[tuple[float, tuple[int, ...], tuple[int, ...]]] = []
                for tok in valid_toks[:branch_k]:
                    new_expanded = node.expanded + library.expand(tok)
                    if new_expanded in evaluated_set and new_expanded not in known_cache:
                        continue
                    if new_expanded in evaluated_set and len(new_expanded) >= MAX_DEPTH:
                        continue
                    new_score = node.score + float(log_probs[node_idx, tok]) + 0.25 * float(rem_ops[node_idx, tok])
                    prev = cand_map.get(new_expanded)
                    if prev is None or new_score > prev[0]:
                        cand_map[new_expanded] = (new_score, node_idx, node.tokens + (tok,), new_expanded)
                    node_cands.append((new_score, node.tokens + (tok,), new_expanded))
                per_node_lists.append(node_cands)

            # Round-robin top-2 per surviving node (plus rank 2 for top 9), then global score order.
            interleaved: list[tuple[float, tuple[int, ...], tuple[int, ...]]] = []
            seen_cand: set[tuple[int, ...]] = set()
            all_best: list[tuple[float, tuple[int, ...], tuple[int, ...]]] = []
            max_r2 = 8 if cached_outputs is not None else 9
            for rank_i in range(3):
                max_nodes = len(per_node_lists) if rank_i < 2 else min(max_r2, len(per_node_lists))
                rank_slice = []
                for idx_n in range(max_nodes):
                    lst = per_node_lists[idx_n]
                    if rank_i < len(lst):
                        item = lst[rank_i]
                        exp = item[2]
                        if exp not in seen_cand and cand_map.get(exp, (None, -1))[2] == item[1]:
                            seen_cand.add(exp)
                            rank_slice.append(item)
                rank_slice.sort(key=lambda item: item[0], reverse=True)
                interleaved.extend(rank_slice)
            for idx_n, lst in enumerate(per_node_lists):
                start_r = 3 if idx_n < max_r2 else 2
                for item in lst[start_r:]:
                    exp = item[2]
                    if exp not in seen_cand and cand_map.get(exp, (None, -1))[2] == item[1]:
                        seen_cand.add(exp)
                        all_best.append(item)
            all_best.sort(key=lambda item: item[0], reverse=True)
            interleaved.extend(all_best)

            if step == 1:
                step_limit = root_k
            elif step == 2:
                s2 = 64 if cached_outputs is not None else 47
                step_limit = max(width * 3 + 11, s2) if budget >= DEEP_BUDGET else width * 3
            else:
                s3 = 64 if cached_outputs is not None else 60
                step_limit = max(width * 5, s3)
            # Zero-ticket cache hits do not consume ticket budget; split cached vs uncached cleanly.
            to_eval, leftover = _select_candidates_within_budget(
                interleaved, step_limit, search_budget - used_tickets,
                {k for k in evaluated_set if k not in known_cache},
                known_cache,
            )
            overflow.extend(leftover)
        else:
            overflow.sort(key=lambda item: item[0], reverse=True)
            to_eval, overflow = _select_candidates_within_budget(
                overflow, min(12, width), search_budget - used_tickets,
                {k for k in evaluated_set if k not in known_cache},
                known_cache,
            )

        if not to_eval:
            if not beam:
                break
            beam = []
            continue

        for _, _, expanded in to_eval:
            evaluated_set.add(expanded)

        next_pool: list[_BeamNode] = []
        uncached = [item for item in to_eval if item[2] not in known_cache]
        cached_hits = [item for item in to_eval if item[2] in known_cache]
        for c_score, c_tokens, c_expanded in cached_hits:
            out_grids = known_cache[c_expanded]
            eval_history.append((c_score, c_tokens, c_expanded, out_grids))
            if out_grids == target_grids:
                return verify_locked(c_tokens, c_expanded)
            if out_grids not in seen_grids and len(c_expanded) < MAX_DEPTH:
                seen_grids.add(out_grids)
                next_pool.append(_BeamNode(c_tokens, c_expanded, out_grids, c_score))
        for start in range(0, len(uncached), 12):
            batch = uncached[start:start + 12]
            eval_res = arena.evaluate([item[2] for item in batch], example_inputs)
            used_tickets += eval_res.primitive_tickets
            for (c_score, c_tokens, c_expanded), out_grids in zip(batch, eval_res.outputs):
                known_cache[c_expanded] = out_grids
                eval_history.append((c_score, c_tokens, c_expanded, out_grids))
                if out_grids == target_grids:
                    return verify_locked(c_tokens, c_expanded)
                if out_grids not in seen_grids and len(c_expanded) < MAX_DEPTH:
                    seen_grids.add(out_grids)
                    next_pool.append(_BeamNode(c_tokens, c_expanded, out_grids, c_score))

        next_pool.sort(key=lambda node: node.score, reverse=True)
        if cached_outputs is not None:
            b_extra = 18 if step == 1 else (8 if step == 2 else 4)
        else:
            b_extra = 4 if step in (1, 2) else 0
        beam_cap = min(len(next_pool), width + b_extra if budget >= DEEP_BUDGET else width)
        beam = next_pool[:beam_cap]

    return {
        "public_locked": False,
        "solved": False,
        "program": None,
        "expanded_program": None,
        "prediction": None,
        "tickets": used_tickets,
        "evaluated_set": evaluated_set,
        "eval_history": eval_history,
    }


def _collect_hindsight_rollouts(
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
    """Generate <=128-ticket exploratory rollouts via arena.trajectories for task-local adaptation."""
    example_inputs = tuple(ex[0] for ex in task.examples)
    target_grids = tuple(ex[1] for ex in task.examples)
    rng = Random(seed)

    # Rank near-miss states from the failed Deep search by similarity to target_grids.
    near_misses: list[tuple[float, tuple[int, ...], tuple[Grid, ...]]] = []
    for _, _, expanded, out_grids in eval_history:
        if len(expanded) < MAX_DEPTH:
            sim = _grid_similarity(out_grids, target_grids)
            near_misses.append((sim, expanded, out_grids))
    near_misses.sort(key=lambda item: item[0], reverse=True)
    seed_states = near_misses[:8]

    candidates: list[tuple[int, ...]] = []
    seen_local = set(evaluated_set)

    # 1) Propose extensions from the closest near-miss states in breadth-first rounds.
    if seed_states:
        contexts = [tuple(zip(grids, target_grids)) for _, _, grids in seed_states]
        rank = model.guided_rank(contexts, consensus=consensus)
        log_probs = rank.log_policy.detach().cpu().numpy()
        per_seed: list[list[tuple[int, ...]]] = []
        for idx, (_, prefix_exp, _) in enumerate(seed_states):
            rem_cap = MAX_DEPTH - len(prefix_exp)
            valid = [
                tok for tok in range(library.vocab_size)
                if library.token_cost(tok) <= rem_cap
            ]
            valid.sort(key=lambda t: float(log_probs[idx, t]), reverse=True)
            per_seed.append([prefix_exp + library.expand(tok) for tok in valid[:6]])
        for k_idx in range(6):
            for seq_list in per_seed:
                if k_idx < len(seq_list):
                    cand = seq_list[k_idx]
                    if cand not in seen_local:
                        seen_local.add(cand)
                        candidates.append(cand)

    # 2) Propose diverse 1-step and 2-step exploratory rollouts from root.
    root_rank = model.guided_rank([tuple(zip(example_inputs, target_grids))], consensus=consensus)
    root_lp = root_rank.log_policy[0].detach().cpu().numpy()
    root_order = sorted(range(library.vocab_size), key=lambda t: float(root_lp[t]), reverse=True)
    for tok in root_order:
        exp = library.expand(tok)
        if exp not in seen_local:
            seen_local.add(exp)
            candidates.append(exp)
    # Pair top root tokens for additional depth 2..4 diversity if budget remains.
    top_roots = root_order[:20]
    rng.shuffle(top_roots)
    for t1 in top_roots:
        for t2 in root_order[:8]:
            exp = library.expand(t1) + library.expand(t2)
            if len(exp) <= MAX_DEPTH and exp not in seen_local:
                seen_local.add(exp)
                candidates.append(exp)

    # Pack programs within HINDSIGHT_ROLLOUT ticket budget.
    rollout_progs: list[tuple[int, ...]] = []
    spent = 0
    for prog in candidates:
        cost = len(prog)
        if spent + cost <= rollout_budget:
            rollout_progs.append(prog)
            spent += cost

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
            sim = _grid_similarity(final_grids, target_grids)
            if final_grids != target_grids and sim < 0.60:
                continue
            quality = 1.0 if final_grids == target_grids else max(0.35, min(0.95, sim))
            step_grids = [example_inputs] + [tuple(trail[s] for trail in trails) for s in range(d)]

            toks = library.tokenize(prog)
            pos = 0
            for tok_idx, tok in enumerate(toks):
                ex_pairs = tuple(zip(step_grids[pos], final_grids))
                transitions.append(Transition(
                    examples=ex_pairs,
                    action=tok,
                    remaining=d - pos,
                    quality=quality,
                    suffix=tuple(dict.fromkeys(toks[tok_idx:])),
                ))
                pos += library.token_cost(tok)

            if d >= 2:
                closer_atom = prog[-1]
                transitions.append(Transition(
                    examples=tuple(zip(step_grids[d - 1], final_grids)),
                    action=closer_atom,
                    remaining=1,
                    quality=quality,
                    suffix=(closer_atom,),
                ))

    transitions.sort(key=lambda row: row.quality, reverse=True)
    return transitions[:24], actual_tickets, non_winning


def solve_task(
    arena: V3Arena,
    model: Light,
    library: Library,
    task: TaskSpec,
    *,
    budget: int = DEEP_BUDGET,
    width: int = DEEP_WIDTH,
    hindsight: bool = False,
    adapt_updates: int = HINDSIGHT_UPDATES,
    seed: int = 21,
    consensus: bool = True,
    untrained: bool = False,
) -> SolveReceipt:
    """Solve a TaskSpec via macro-guided beam search (and optional bounded hindsight on failed Deep)."""
    if budget < 1 or width < 1:
        raise ValueError("budget and width must be positive")
    if model.vocab_size < library.vocab_size:
        raise ValueError(f"model vocab_size ({model.vocab_size}) < library vocab_size ({library.vocab_size})")

    model.eval()
    before_sha = weights_sha256(model)

    initial = _beam_search(
        arena, model, library, task,
        budget=budget, width=width, consensus=consensus,
    )
    initial_tickets = initial["tickets"]
    if initial_tickets > budget:
        raise RuntimeError(f"beam search exceeded budget {budget}: {initial_tickets}")

    if initial["public_locked"]:
        after_sha = weights_sha256(model)
        if after_sha != before_sha:
            raise RuntimeError("base model weights drifted during search")
        if untrained:
            stage = "untrained" if initial["solved"] else "unsolved"
        elif initial["solved"]:
            stage = "fast" if budget <= FAST_BUDGET else "deep"
        else:
            stage = "unsolved"
        return SolveReceipt(
            task_id=task.task_id,
            solved=bool(initial["solved"]),
            stage=stage,
            program=initial["program"],
            expanded_program=initial["expanded_program"],
            tickets=initial_tickets,
            rollout_tickets=0,
            retry_tickets=0,
            permanent_drift=0.0,
            prediction=initial["prediction"],
        )

    if not hindsight:
        after_sha = weights_sha256(model)
        if after_sha != before_sha:
            raise RuntimeError("base model weights drifted during search")
        return SolveReceipt(
            task_id=task.task_id,
            solved=False,
            stage="unsolved",
            program=None,
            expanded_program=None,
            tickets=initial_tickets,
            rollout_tickets=0,
            retry_tickets=0,
            permanent_drift=0.0,
            prediction=None,
        )

    # Hindsight triggers only when Deep failed to lock a public-consistent solution.
    transitions, rollout_tickets, known_failed = _collect_hindsight_rollouts(
        arena,
        model,
        library,
        task,
        initial["eval_history"],
        initial["evaluated_set"],
        rollout_budget=HINDSIGHT_ROLLOUT,
        seed=seed,
        consensus=consensus,
    )
    if rollout_tickets > HINDSIGHT_ROLLOUT:
        raise RuntimeError(f"hindsight rollout exceeded {HINDSIGHT_ROLLOUT}: {rollout_tickets}")

    retry_tickets = 0
    retry_res = {"public_locked": False, "solved": False, "program": None, "expanded_program": None, "prediction": None, "tickets": 0}
    if transitions:
        adapted, adapt_receipt = model.adapt(
            transitions, seed=seed, updates=adapt_updates, consensus=consensus,
        )
        if adapt_receipt.permanent_drift != 0.0:
            raise RuntimeError("task-local adaptation reported nonzero base drift")
        cached_outputs = {exp: outs for _, _, exp, outs in initial["eval_history"] if len(exp) < MAX_DEPTH}
        retry_res = _beam_search(
            arena,
            adapted,
            library,
            task,
            budget=HINDSIGHT_RETRY,
            width=width,
            consensus=consensus,
            already_evaluated=known_failed,
            cached_outputs=cached_outputs,
        )
        retry_tickets = retry_res["tickets"]
        if retry_tickets > HINDSIGHT_RETRY:
            raise RuntimeError(f"hindsight retry exceeded {HINDSIGHT_RETRY}: {retry_tickets}")

    total_tickets = initial_tickets + rollout_tickets + retry_tickets
    if total_tickets > HINDSIGHT_MAX:
        raise RuntimeError(f"total hindsight tickets exceeded {HINDSIGHT_MAX}: {total_tickets}")

    after_sha = weights_sha256(model)
    if after_sha != before_sha:
        raise RuntimeError("base model weights drifted during hindsight")

    solved = bool(retry_res["public_locked"] and retry_res["solved"])
    stage = ("untrained" if untrained else "hindsight") if solved else "unsolved"
    return SolveReceipt(
        task_id=task.task_id,
        solved=solved,
        stage=stage,
        program=retry_res["program"] if retry_res["public_locked"] else None,
        expanded_program=retry_res["expanded_program"] if retry_res["public_locked"] else None,
        tickets=total_tickets,
        rollout_tickets=rollout_tickets,
        retry_tickets=retry_tickets,
        permanent_drift=0.0,
        prediction=retry_res["prediction"] if retry_res["public_locked"] else None,
    )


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
    """Compute canonical JSON SHA-256 with IEEE-754 float bits and zero timings/VRAM."""
    payload = _canonicalize_json({
        "metadata": metadata,
        "records": list(records),
    })
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return sha256(encoded).hexdigest()


def _receipt_to_record(receipt: SolveReceipt) -> dict:
    return {
        "task_id": receipt.task_id,
        "solved": receipt.solved,
        "stage": receipt.stage,
        "program": list(receipt.program) if receipt.program is not None else None,
        "expanded_program": list(receipt.expanded_program) if receipt.expanded_program is not None else None,
        "tickets": receipt.tickets,
        "rollout_tickets": receipt.rollout_tickets,
        "retry_tickets": receipt.retry_tickets,
        "permanent_drift": float(receipt.permanent_drift),
        "prediction": [list(row) for row in receipt.prediction] if receipt.prediction is not None else None,
    }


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
    """Evaluate Fast -> Deep -> Deep+Hindsight (monotonic) and matched Untrained (B=384, w=12)."""
    trained_before = weights_sha256(trained)
    untrained_before = weights_sha256(untrained)

    fast_solved = 0
    deep_solved = 0
    hindsight_solved = 0
    untrained_solved = 0
    per_depth: dict[int, dict[str, int]] = {}
    receipts: list[SolveReceipt] = []
    fast_receipts: list[SolveReceipt] = []
    untrained_receipts: list[SolveReceipt] = []
    replay_records: list[dict] = []
    max_drift = 0.0

    for task in tasks:
        bucket = per_depth.setdefault(task.depth, {
            "total": 0, "fast": 0, "deep": 0, "hindsight": 0, "untrained": 0,
        })
        bucket["total"] += 1

        fast_r = solve_task(
            arena, trained, library, task,
            budget=FAST_BUDGET, width=FAST_WIDTH, hindsight=False, seed=seed,
        )
        fast_receipts.append(fast_r)
        max_drift = max(max_drift, abs(fast_r.permanent_drift))

        if fast_r.solved:
            trained_r = fast_r
            fast_solved += 1
            deep_solved += 1
            hindsight_solved += 1
            bucket["fast"] += 1
            bucket["deep"] += 1
            bucket["hindsight"] += 1
        else:
            trained_r = solve_task(
                arena, trained, library, task,
                budget=DEEP_BUDGET, width=DEEP_WIDTH, hindsight=run_hindsight, seed=seed,
            )
            max_drift = max(max_drift, abs(trained_r.permanent_drift))
            if trained_r.solved:
                if trained_r.stage == "deep":
                    deep_solved += 1
                    hindsight_solved += 1
                    bucket["deep"] += 1
                    bucket["hindsight"] += 1
                elif trained_r.stage == "hindsight":
                    hindsight_solved += 1
                    bucket["hindsight"] += 1

        untrained_r = solve_task(
            arena, untrained, library, task,
            budget=DEEP_BUDGET, width=DEEP_WIDTH, hindsight=False, seed=seed, untrained=True,
        )
        max_drift = max(max_drift, abs(untrained_r.permanent_drift))
        if untrained_r.solved:
            untrained_solved += 1
            bucket["untrained"] += 1

        receipts.append(trained_r)
        untrained_receipts.append(untrained_r)
        replay_records.append({
            "task_id": task.task_id,
            "split": task.split,
            "depth": task.depth,
            "size": list(task.size),
            "fast": _receipt_to_record(fast_r),
            "trained": _receipt_to_record(trained_r),
            "untrained": _receipt_to_record(untrained_r),
        })

    if weights_sha256(trained) != trained_before or weights_sha256(untrained) != untrained_before:
        raise RuntimeError("base model weights drifted during suite evaluation")

    lib_dict = library.to_dict()
    metadata = {
        "seed": seed,
        "run_hindsight": run_hindsight,
        "fast_budget": FAST_BUDGET,
        "fast_width": FAST_WIDTH,
        "deep_budget": DEEP_BUDGET,
        "deep_width": DEEP_WIDTH,
        "hindsight_rollout": HINDSIGHT_ROLLOUT,
        "hindsight_updates": HINDSIGHT_UPDATES,
        "hindsight_retry": HINDSIGHT_RETRY,
        "hindsight_max": HINDSIGHT_MAX,
        "config": asdict(trained.config),
        "library": lib_dict,
        "library_sha256": sha256(json.dumps(lib_dict, sort_keys=True, separators=(",", ":")).encode("ascii")).hexdigest(),
        "trained_sha256": trained_before,
        "untrained_sha256": untrained_before,
        "worker_sha256": arena.attestation().worker_sha256,
    }
    replay_sha256 = compute_replay_sha256(replay_records, metadata)

    return {
        "fast_solved": fast_solved,
        "deep_solved": deep_solved,
        "hindsight_solved": hindsight_solved,
        "untrained_solved": untrained_solved,
        "total": len(tasks),
        "per_depth": {d: per_depth[d] for d in sorted(per_depth)},
        "receipts": receipts,
        "fast_receipts": fast_receipts,
        "untrained_receipts": untrained_receipts,
        "replay_records": replay_records,
        "replay_sha256": replay_sha256,
        "max_drift": max_drift,
    }
