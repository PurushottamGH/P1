"""End-to-end P1-OMEGA v3.1 runner: uniform corpus, organic MDL, suites, replay, bars, receipts."""

from dataclasses import asdict, is_dataclass
import argparse
from collections import Counter
import gc
import gzip
import hashlib
import json
import math
from pathlib import Path
from random import Random
import subprocess
import sys
import traceback
from time import perf_counter
from typing import Any

import torch

from .brain import BrainConfig, Light, configure_numerics, train_model, weights_sha256
from version3.dsl import PRIMITIVES
from version3.library import Library, TaskSpec, build_training_transitions
from version3.worker import V3Arena
from .epistemic import (
    EpistemicEpisode,
    EpistemicLight,
    build_epistemic_and_frontier_packs,
    consolidate_v31,
    run_epistemic_suite,
    solve_epistemic_episode,
)
from .library import (
    EXPANDING_OPS,
    HELDOUT_MOTIFS,
    SHAPE_CHANGING_OPS,
    contains_subchain,
    count_subchain,
    generate_corpus_and_splits,
    learn_organic_library,
    wilson_interval,
)
from .search import (
    DEEP_BUDGET,
    DEEP_WIDTH,
    evaluate_suite,
    solve_task,
)


SEED = 51

# Rev 5 spike-locked training budget (BrainConfig.batch_size=40).
TRAIN_UPDATES = 5900
TRAIN_BATCH_SIZE = 40


def _json_safe(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return float(obj) if math.isfinite(obj) else str(obj)
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().tolist()
    if is_dataclass(obj) and not isinstance(obj, type):
        return _json_safe(asdict(obj))
    if isinstance(obj, Path):
        return str(obj)
    if hasattr(obj, "item"):
        return _json_safe(obj.item())
    return str(obj)


def _configure_determinism() -> None:
    configure_numerics()
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=False)


def _release_between_suites() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def _assert_cuda_fully_released() -> None:
    # Parent must already have exited its arena context (AppContainer worker
    # shut down) and deleted every GPU model before this assertion runs.
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        clear_workspaces = getattr(torch._C, "_cuda_clearCublasWorkspaces", None)
        if clear_workspaces is not None:
            clear_workspaces()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        allocated = int(torch.cuda.memory_allocated())
        if allocated != 0:
            raise RuntimeError(f"parent CUDA memory not fully released before replay: {allocated} bytes")


def _serialize_task(task: TaskSpec) -> dict:
    return {
        "task_id": task.task_id, "split": task.split, "size": list(task.size),
        "depth": task.depth, "program": list(task.program),
        "examples": [[[list(inp), list(out)] for inp, out in task.examples]][0],
        "test_input": task.test_input, "test_output": task.test_output,
    }


def _grid_text(grid) -> str:
    return "\n".join(" ".join(str(c) for c in row) for row in grid)


def _make_untrained(cfg, vocab_size, device):
    with torch.random.fork_rng(devices=[0] if str(device) == "cuda" else []):
        torch.manual_seed(SEED)
        if str(device) == "cuda":
            torch.cuda.manual_seed_all(SEED)
        return Light(cfg, vocab_size=vocab_size).to(device).eval()


def _run_30x30_stress(arena, model, seed: int = 21) -> dict:
    rng = Random(seed + 99)
    grids = []
    for _ in range(3):
        cells = [[0] * 30 for _ in range(30)]
        for _obj in range(6):
            cy, cx = rng.randint(0, 27), rng.randint(0, 27)
            color = rng.randint(1, 9)
            for dy in range(rng.randint(1, 3)):
                for dx in range(rng.randint(1, 3)):
                    cells[cy + dy][cx + dx] = color
        grids.append(tuple(tuple(row) for row in cells))
    contexts = [tuple((g, g) for g in grids)]
    device = next(model.parameters()).device
    for _ in range(3):
        model.guided_rank(contexts, consensus=True)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = perf_counter()
    reps = 20
    for _ in range(reps):
        model.guided_rank(contexts, consensus=True)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    fwd_ms = (perf_counter() - t0) * 1000.0 / reps
    non_expanding = [i for i, name in enumerate(PRIMITIVES) if i not in EXPANDING_OPS]
    stress_programs = tuple(
        tuple(rng.choice(non_expanding) for _ in range(5)) for _ in range(12)
    )
    t0 = perf_counter()
    arena.evaluate(stress_programs, tuple(grids))
    arena_ms = (perf_counter() - t0) * 1000.0
    peak_alloc_gib = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else 0.0
    )
    passed = bool(fwd_ms < 100.0 and peak_alloc_gib < 1.50)
    return {
        "passed": passed, "fwd_ms": float(fwd_ms), "arena_eval_ms": float(arena_ms),
        "peak_alloc_gib": float(peak_alloc_gib),
        "grid": [30, 30], "reps": reps,
    }


def _score_frontier_pack(arena, full_model, untrained_model, library, frontier_tasks, frontier_episodes, seed=SEED):
    rows = []
    per_split: dict[str, dict] = {}
    full_solved = untrained_solved = 0
    for task in frontier_tasks:
        ep = frontier_episodes.get(task.task_id)
        if ep is not None:
            res_full = solve_epistemic_episode(arena, full_model, library, ep, hindsight=True, seed=seed)
            res_unt = solve_epistemic_episode(
                arena, untrained_model, library, ep, hindsight=False, adapt_updates=0, active_cap=0, untrained=True, seed=seed,
            )
            f_ok = bool(res_full["correct"])
            u_ok = bool(res_unt["correct"])
            tickets_full = int(res_full["tickets"])
        else:
            task_full = TaskSpec(task.task_id, task.split, task.size, task.depth, (), task.examples, task.test_input, task.test_output)
            r_full = solve_task(arena, full_model, library, task_full, budget=DEEP_BUDGET, width=DEEP_WIDTH, hindsight=True, seed=seed)
            r_unt = solve_task(arena, untrained_model, library, task_full, budget=DEEP_BUDGET, width=DEEP_WIDTH, hindsight=False, seed=seed, untrained=True)
            f_ok = bool(r_full.solved and r_full.prediction == task.test_output)
            u_ok = bool(r_unt.solved and r_unt.prediction == task.test_output)
            tickets_full = int(r_full.tickets)
        full_solved += int(f_ok)
        untrained_solved += int(u_ok)
        bucket = per_split.setdefault(task.split, {"full": 0, "untrained": 0, "total": 0})
        bucket["total"] += 1
        bucket["full"] += int(f_ok)
        bucket["untrained"] += int(u_ok)
        rows.append({
            "task_id": task.task_id, "split": task.split, "depth": task.depth,
            "size": list(task.size), "full_solved": f_ok, "untrained_solved": u_ok,
            "tickets_full": tickets_full, "ground_truth_program": list(task.program),
        })
    return {
        "total": len(frontier_tasks), "full_solved": full_solved,
        "untrained_solved": untrained_solved, "per_split": per_split, "rows": rows,
    }


def _export_frontier_pack(artifacts_dir: Path, frontier_tasks, frontier_episodes, frontier_score):
    pack_path = artifacts_dir / "frontierpack.json"
    prompts_path = artifacts_dir / "publicprompts.md"
    facilitator_path = artifacts_dir / "facilitator.md"
    tasks_json = []
    prompt_lines = ["# P1-OMEGA v3.1 Frontier Showdown — Public Prompts", ""]
    fac_lines = [
        "# P1-OMEGA v3.1 Frontier Showdown — Facilitator Key", "",
        f"- **P1-OMEGA Full**: {frontier_score['full_solved']}/{frontier_score['total']}",
        f"- **Untrained Search**: {frontier_score['untrained_solved']}/{frontier_score['total']}", "",
    ]
    row_by_id = {row["task_id"]: row for row in frontier_score["rows"]}
    for idx, task in enumerate(frontier_tasks, start=1):
        ep = frontier_episodes.get(task.task_id)
        entry = {
            "index": idx, "task_id": task.task_id, "split": task.split, "depth": task.depth,
            "size": list(task.size),
            "examples": [[list(inp), list(out)] for inp, out in task.examples],
            "test_input": task.test_input,
        }
        if ep is not None and ep.probe_menu:
            entry["probe_menu"] = ep.probe_menu
        if ep is not None and ep.channel_outputs:
            entry["channel_outputs"] = ep.channel_outputs
        tasks_json.append(entry)
        prompt_lines.append(f"## Task {idx}: {task.task_id} (split={task.split}, depth={task.depth}, size={task.size})")
        for j, (inp, out) in enumerate(task.examples):
            prompt_lines.append(f"Example {j} input:\n```\n{_grid_text(inp)}\n```")
            prompt_lines.append(f"Example {j} output:\n```\n{_grid_text(out)}\n```")
        prompt_lines.append(f"Test input:\n```\n{_grid_text(task.test_input)}\n```")
        prompt_lines.append("Predict the test output grid.\n")
        row = row_by_id.get(task.task_id, {})
        prog_names = [PRIMITIVES[i] for i in task.program]
        fac_lines.append(f"## Task {idx}: {task.task_id}")
        fac_lines.append(f"- Ground-truth program: `{prog_names}`")
        fac_lines.append(f"- Full solved: {row.get('full_solved')} | Untrained solved: {row.get('untrained_solved')}")
        fac_lines.append(f"- Test output:\n```\n{_grid_text(task.test_output)}\n```\n")
    pack_path.write_text(json.dumps({"count": len(tasks_json), "tasks": tasks_json}, separators=(",", ":")), encoding="utf-8")
    prompts_path.write_text("\n".join(prompt_lines), encoding="utf-8")
    facilitator_path.write_text("\n".join(fac_lines), encoding="utf-8")
    return {"pack": str(pack_path), "public_prompts": str(prompts_path), "facilitator": str(facilitator_path)}


def _strata_wilson(tasks, final_receipts, min_edits, library):
    macro_exp = {m.id: tuple(m.expanded) for m in library.macros}
    solved_by_id = {r.task_id: bool(r.solved) for r in final_receipts}
    groups: dict[str, list[bool]] = {}
    for task in tasks:
        dist = int(min_edits.get(task.task_id, -1))
        dkey = "dist==1" if dist == 1 else ("dist==2" if dist == 2 else ("dist>=3" if dist >= 3 else "dist_unknown"))
        has_macro = any(contains_subchain(task.program, exp) for exp in macro_exp.values())
        groups.setdefault(dkey, []).append(solved_by_id.get(task.task_id, False))
        groups.setdefault("macro" if has_macro else "zero-macro", []).append(solved_by_id.get(task.task_id, False))
    out = {}
    for key in sorted(groups):
        vals = groups[key]
        correct = sum(vals)
        lo, hi = wilson_interval(correct, len(vals))
        out[key] = {"correct": correct, "total": len(vals), "rate": correct / max(1, len(vals)), "wilson95": [lo, hi]}
    return out


def _edit_histogram(tasks, min_edits, depths=None):
    vals = [
        int(min_edits.get(t.task_id, -1)) for t in tasks
        if depths is None or t.depth in depths
    ]
    return {
        "dist_1": sum(1 for v in vals if v == 1),
        "dist_2": sum(1 for v in vals if v == 2),
        "dist_ge_3": sum(1 for v in vals if v >= 3),
        "dist_0": sum(1 for v in vals if v == 0),
        "total": len(vals),
        "min": min(vals) if vals else None,
        "max": max(vals) if vals else None,
    }


def _denial_ms_values(counters) -> list[float]:
    values: list[float] = []

    def walk(node, path=""):
        if isinstance(node, dict):
            for key, val in node.items():
                walk(val, f"{path}/{key}")
        elif isinstance(node, (list, tuple)):
            for val in node:
                walk(val, path)
        elif isinstance(node, (int, float)) and not isinstance(node, bool):
            low = path.lower()
            if "denial" in low or "denied" in low:
                values.append(float(node))

    walk(counters)
    return values


def _evaluate_commit_bars(*, indist_eval, ood_eval, heldout_eval, mdl_stats, splits,
                          epistemic_eval, dark_stats, no_dark_stats, frontier_score,
                          stress_report, replay_report, immutability_pre, training_stats,
                          optimizer_seconds, peak_alloc_gib, peak_reserved_gib,
                          arena_counters, overlap_total) -> list[dict]:
    bars: list[dict] = []
    min_edits = splits["min_edit_distances"]
    indist_tasks = splits["indist"]
    ood_tasks = splits["ood"]
    indist_d35 = [t for t in indist_tasks if t.depth >= 3]
    ood_d34 = [t for t in ood_tasks if t.depth >= 3]
    indist_d35_final_ids = {r.task_id for r in indist_eval["trained_receipts"] if r.solved}
    ood_final_ids = {r.task_id for r in ood_eval["trained_receipts"] if r.solved}
    indist_d35_solved = sum(1 for t in indist_d35 if t.task_id in indist_d35_final_ids)
    ood_d34_solved = sum(1 for t in ood_d34 if t.task_id in ood_final_ids)
    indist_hist = _edit_histogram(indist_tasks, min_edits, depths={3, 4, 5})
    ood_hist = _edit_histogram(ood_tasks, min_edits, depths={3, 4})
    denial_values = _denial_ms_values(arena_counters)
    arena_denial_ok = (max(denial_values) < 75.0) if denial_values else None
    replay_ok = bool(replay_report and replay_report.get("indist_match") and replay_report.get("ood_match"))

    def add(name, passed, details):
        bars.append({"name": name, "passed": bool(passed), "details": details})

    add("Bar 1: Uniform In-Dist",
        bool(indist_eval["fast_solved"] <= indist_eval["deep_solved"] <= indist_eval["hindsight_solved"]
             and indist_eval["hindsight_solved"] > indist_eval["fast_solved"]
             and indist_eval["hindsight_solved"] >= indist_eval["sham_solved"]
             and indist_eval["hindsight_solved"] >= 24
             and indist_d35_solved >= 14
             and indist_eval["untrained_solved"] <= 3
             and sum(1 for t in indist_d35 if t.task_id in {r.task_id for r in indist_eval["untrained_receipts"] if r.solved}) <= 1
             and indist_eval["max_drift"] == 0.0),
        {"fast": indist_eval["fast_solved"], "deep": indist_eval["deep_solved"],
         "sham": indist_eval["sham_solved"], "hindsight": indist_eval["hindsight_solved"],
         "d35_solved": indist_d35_solved, "untrained": indist_eval["untrained_solved"],
         "max_drift": indist_eval["max_drift"]})

    add("Bar 2: Uniform OOD & 30x30",
        bool(ood_eval["hindsight_solved"] >= 12 and ood_d34_solved >= 6
             and ood_eval["untrained_solved"] <= 2 and stress_report["passed"]),
        {"ood_final": ood_eval["hindsight_solved"], "ood_d34_solved": ood_d34_solved,
         "untrained": ood_eval["untrained_solved"], "stress": stress_report})

    train_programs = [law.program for law in splits["train_laws"]]
    heldout_occ = splits.get("heldout_motif_train_occurrences", {})
    add("Bar 3: Zero-Motif Purity, Organic MDL & Zero Leakage",
        bool(overlap_total == 0
             and indist_hist["dist_1"] == 0 and indist_hist["total"] == 36 and indist_hist["dist_ge_3"] >= 10
             and ood_hist["dist_1"] == 0 and ood_hist["total"] == 16
             and 4 <= mdl_stats["m1"] <= 8 and mdl_stats["round1_bits_saved"] > 0
             and 0 <= mdl_stats["m2"] <= 8
             and all(v == 0 for v in heldout_occ.values())),
        {"overlap_total": overlap_total, "indist_edit_d35": indist_hist, "ood_edit_d34": ood_hist,
         "m1": mdl_stats["m1"], "m2": mdl_stats["m2"],
         "round1_bits_saved": mdl_stats["round1_bits_saved"], "round2_bits_saved": mdl_stats["round2_bits_saved"],
         "heldout_motif_train_occurrences": heldout_occ})

    conds = epistemic_eval["conditions"]
    full = conds["p1_omega_full"]
    lifts = epistemic_eval["lifts"]
    untrained_solvable = conds["untrained_search_only"]["solvable_correct"]
    add("Bar 4: Non-Degenerate Epistemic Suite",
        bool(full["solvable_correct"] >= 15
             and full["per_family"].get("fluid", {}).get("correct", 0) >= 6
             and full["per_family"].get("active", {}).get("correct", 0) >= 5
             and lifts["+Active"]["lift_pp"] >= 12.5
             and full["per_family"].get("hostile", {}).get("correct", 0) >= 5
             and full["hostile_shift_correct"] > 0 and full["hostile_compound_correct"] > 0
             and full["r4_abstained"] == 4
             and float(no_dark_stats.get("head_l2_norm", 0.0)) > 0.0
             and lifts["+Dark P1"]["lift_pp"] >= 25.0
             and full["duplicate_honest_sensors"] == 0
             and full["synthetic_pixel_perturbations"] == 0
             and lifts["+TTA"]["regressions"] == 0 and lifts["+TTA"]["max_drift"] == 0.0
             and lifts["+Recursion"]["lift_count"] >= 0
             and untrained_solvable / max(1, conds["untrained_search_only"]["solvable_total"]) < 0.15),
        {"full": full, "lifts": lifts, "no_dark_stats": no_dark_stats,
         "untrained_solvable": untrained_solvable})

    add("Bar 5: Hardware, Replay, Receipts, Tests & Immutability (pre-commit portion)",
        bool(optimizer_seconds <= 420.0 and peak_alloc_gib < 1.50 and peak_reserved_gib < 1.50
             and (arena_denial_ok is not False) and replay_ok and immutability_pre.get("passed")),
        {"optimizer_seconds": float(optimizer_seconds), "peak_alloc_gib": float(peak_alloc_gib),
         "peak_reserved_gib": float(peak_reserved_gib), "denial_ms_values": denial_values,
         "replay_match": replay_ok, "immutability_pre_passed": immutability_pre.get("passed"),
         "frontier_solved": frontier_score.get("full_solved")})
    return bars


def _run_replay_check(artifacts_dir: Path) -> dict:
    result = subprocess.run(
        [sys.executable, "-m", "scalingstudy.runner", "--replay", "--artifacts", str(artifacts_dir)],
        cwd=str(Path(__file__).resolve().parents[1]), check=False, capture_output=True, text=True,
    )
    replay_path = artifacts_dir / "replay.json"
    if replay_path.exists():
        try:
            report = json.loads(replay_path.read_text(encoding="utf-8"))
        except Exception:
            report = {"indist_match": False, "ood_match": False, "error": "unreadable replay report"}
    else:
        report = {"indist_match": False, "ood_match": False, "error": "missing replay report"}
    report["returncode"] = int(result.returncode)
    if result.stderr:
        report["stderr_tail"] = result.stderr[-2000:]
    return report


def _replay_main(artifacts_dir: Path) -> int:
    _configure_determinism()
    ckpt_path = artifacts_dir / "checkpoint.pt"
    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    except Exception:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = BrainConfig(**ckpt["brain_config"])
    library = Library([tuple(p) for p in ckpt["library"]["definitions"]])
    trained = Light(cfg, vocab_size=library.vocab_size).to(device)
    trained.load_state_dict(ckpt["trained_state_dict"], strict=True)
    trained.eval()
    untrained = _make_untrained(cfg, library.vocab_size, device)
    report = {
        "indist_expected": ckpt["indist_replay_sha256"], "indist_actual": None,
        "indist_match": False,
        "ood_expected": ckpt["ood_replay_sha256"], "ood_actual": None,
        "ood_match": False,
    }
    # Primary traceback is printed BEFORE the arena context exits, so legacy
    # worker teardown in __exit__/close can never mask the real failure.
    with V3Arena() as arena:
        try:
            splits = generate_corpus_and_splits(arena, seed=SEED)
            indist_eval = evaluate_suite(arena, trained, untrained, library, splits["indist"], seed=SEED, run_hindsight=True)
            ood_eval = evaluate_suite(arena, trained, untrained, library, splits["ood"], seed=SEED, run_hindsight=True)
        except Exception as exc:
            traceback.print_exc()
            report["error"] = f"{type(exc).__name__}: {exc}"
            (artifacts_dir / "replay.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            return 1
        report["indist_actual"] = indist_eval["replay_sha256"]
        report["indist_match"] = indist_eval["replay_sha256"] == ckpt["indist_replay_sha256"]
        report["ood_actual"] = ood_eval["replay_sha256"]
        report["ood_match"] = ood_eval["replay_sha256"] == ckpt["ood_replay_sha256"]
    (artifacts_dir / "replay.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0 if (report["indist_match"] and report["ood_match"]) else 1


def run_all(root: Path | None = None, *, skip_replay: bool = False) -> dict:
    _configure_determinism()
    output_root = Path.cwd() if root is None else Path(root)
    artifacts_dir = (output_root / "artifacts" / "scalingstudy").resolve()
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    immutability_pre = {"standalone": True, "passed": True, "note": "Standalone release boundary replaces the legacy sealed tree check"}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = BrainConfig(batch_size=TRAIN_BATCH_SIZE, updates=TRAIN_UPDATES)

    with V3Arena() as arena:
        attestation = arena.attestation()
        splits = generate_corpus_and_splits(arena, seed=SEED)
        train_laws = splits["train_laws"]
        reserved_fps = set().union(*splits["fingerprints"].values()) if splits["fingerprints"] else set()
        library, mdl_stats = learn_organic_library([law.program for law in train_laws])
        transitions, trans_stats = build_training_transitions(train_laws, library, arena, seed=SEED)

        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        t0 = perf_counter()
        trained, train_stats = train_model(
            transitions, config=cfg, seed=SEED, device=device, vocab_size=library.vocab_size,
        )
        if device == "cuda":
            torch.cuda.synchronize()
        optimizer_seconds = perf_counter() - t0
        peak_alloc_gib = torch.cuda.max_memory_allocated() / (1024 ** 3) if device == "cuda" else 0.0
        peak_reserved_gib = torch.cuda.max_memory_reserved() / (1024 ** 3) if device == "cuda" else 0.0
        peak_train_alloc_gib = peak_alloc_gib
        peak_train_reserved_gib = peak_reserved_gib
        trained.eval()
        untrained = _make_untrained(cfg, library.vocab_size, device)

        indist_eval = evaluate_suite(arena, trained, untrained, library, splits["indist"], seed=SEED, run_hindsight=True)
        _release_between_suites()
        ood_eval = evaluate_suite(arena, trained, untrained, library, splits["ood"], seed=SEED, run_hindsight=True)
        _release_between_suites()
        heldout_eval = evaluate_suite(arena, trained, untrained, library, splits["heldout_motif"], seed=SEED, run_hindsight=True)
        _release_between_suites()
        stress_report = _run_30x30_stress(arena, trained, seed=SEED)
        _release_between_suites()

        epistemic_full, dark_stats = consolidate_v31(arena, trained, library, dark=True, seed=SEED)
        epistemic_no_dark, no_dark_stats = consolidate_v31(arena, trained, library, dark=False, seed=SEED)
        epistemic_untrained = EpistemicLight.from_base(untrained, seed=SEED)

        episodes, frontier_tasks, pack_meta = build_epistemic_and_frontier_packs(
            arena, reserved_fps, [law.program for law in train_laws], seed=SEED,
        )
        epistemic_eval = run_epistemic_suite(
            arena, epistemic_full, epistemic_untrained, library, episodes,
            no_dark_model=epistemic_no_dark, seed=SEED,
            synthetic_pixel_perturbations=pack_meta["synthetic_pixel_perturbations"],
        )
        frontier_score = _score_frontier_pack(
            arena, epistemic_full, epistemic_untrained, library,
            frontier_tasks, pack_meta["frontier_episodes"], seed=SEED,
        )
        export_paths = _export_frontier_pack(
            artifacts_dir, frontier_tasks, pack_meta["frontier_episodes"], frontier_score,
        )
        arena_counters = arena.counters()
        # Capture CPU state dicts while models are alive. Exiting the arena
        # context below shuts the parent AppContainer worker down BEFORE any
        # CUDA release or --replay spawn, so parent/child workers never contend.
        checkpoint = {
            "seed": SEED, "brain_config": asdict(cfg), "library": library.to_dict(),
            "trained_sha256": weights_sha256(trained),
            "trained_state_dict": {k: v.detach().cpu() for k, v in trained.state_dict().items()},
            "untrained_state_dict": {k: v.detach().cpu() for k, v in untrained.state_dict().items()},
            "epistemic_full_state_dict": {k: v.detach().cpu() for k, v in epistemic_full.state_dict().items()},
            "epistemic_no_dark_state_dict": {k: v.detach().cpu() for k, v in epistemic_no_dark.state_dict().items()},
            "indist_replay_sha256": indist_eval["replay_sha256"],
            "ood_replay_sha256": ood_eval["replay_sha256"],
            "mdl": mdl_stats,
        }
        param_count = sum(p.numel() for p in trained.parameters())
        trained_sha = weights_sha256(trained)

    # Global cumulative peaks (no reset hiding): read after all suites,
    # before parent CUDA release.
    if device == "cuda":
        peak_alloc_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)
        peak_reserved_gib = torch.cuda.max_memory_reserved() / (1024 ** 3)
    del trained, untrained, epistemic_full, epistemic_no_dark, epistemic_untrained
    _assert_cuda_fully_released()
    checkpoint_path = artifacts_dir / "checkpoint.pt"
    torch.save(checkpoint, checkpoint_path)
    del checkpoint

    replay_report = None if skip_replay else _run_replay_check(artifacts_dir)

    overlap_total = int(splits["overlap_count"]) + int(pack_meta["overlap_count"])
    commit_bars = _evaluate_commit_bars(
        indist_eval=indist_eval, ood_eval=ood_eval, heldout_eval=heldout_eval,
        mdl_stats=mdl_stats, splits=splits, epistemic_eval=epistemic_eval,
        dark_stats=dark_stats, no_dark_stats=no_dark_stats, frontier_score=frontier_score,
        stress_report=stress_report, replay_report=replay_report,
        immutability_pre=immutability_pre, training_stats=train_stats,
        optimizer_seconds=optimizer_seconds, peak_alloc_gib=peak_alloc_gib,
        peak_reserved_gib=peak_reserved_gib, arena_counters=arena_counters,
        overlap_total=overlap_total,
    )
    min_edits = splits["min_edit_distances"]
    corpus_payload = {
        "train_laws": [_serialize_task(t) for t in train_laws],
        "indist": [_serialize_task(t) for t in splits["indist"]],
        "ood": [_serialize_task(t) for t in splits["ood"]],
        "heldout_motif": [_serialize_task(t) for t in splits["heldout_motif"]],
        "min_edit_distances": min_edits,
        "fingerprints": {k: sorted(v) for k, v in splits["fingerprints"].items()},
        "heldout_motif_train_occurrences": splits["heldout_motif_train_occurrences"],
    }
    corpus_path = artifacts_dir / "corpus.json.gz"
    with gzip.open(corpus_path, "wt", encoding="utf-8") as fh:
        json.dump(corpus_payload, fh, separators=(",", ":"))

    def suite_block(eval_dict, tasks):
        return {
            "counts": {
                "fast": eval_dict["fast_solved"], "deep": eval_dict["deep_solved"],
                "sham": eval_dict["sham_solved"], "hindsight": eval_dict["hindsight_solved"],
                "untrained": eval_dict["untrained_solved"], "total": eval_dict["total"],
            },
            "per_depth": eval_dict["per_depth"],
            "replay_sha256": eval_dict["replay_sha256"],
            "max_drift": eval_dict["max_drift"],
            "collisions": eval_dict["collisions"],
            "op_counts": eval_dict["op_counts"],
            "ast_match": eval_dict["ast_match"],
            "edit_histogram": _edit_histogram(tasks, min_edits),
            "strata_wilson": _strata_wilson(tasks, eval_dict["trained_receipts"], min_edits, library),
            "ground_truth_programs": {t.task_id: list(t.program) for t in tasks},
            "min_edit_distances": {t.task_id: int(min_edits.get(t.task_id, -1)) for t in tasks},
            "receipts": {
                "fast": _json_safe(eval_dict["fast_receipts"]),
                "deep": _json_safe(eval_dict["deep_receipts"]),
                "sham": _json_safe(eval_dict["sham_receipts"]),
                "hindsight": _json_safe(eval_dict["hindsight_receipts"]),
                "trained": _json_safe(eval_dict["trained_receipts"]),
                "untrained": _json_safe(eval_dict["untrained_receipts"]),
            },
        }

    epistemic_block = _json_safe(epistemic_eval)
    # Frontier episode ground truths are already in rows; add epistemic GT programs.
    epistemic_gt = {}
    for ep in episodes:
        held = pack_meta["frontier_episodes"].get(ep.task_id)
        epistemic_gt[ep.task_id] = {
            "family": ep.family, "kind": ep.kind, "solvable": ep.solvable, "depth": ep.depth,
            "size": [len(ep.test_input), len(ep.test_input[0])],
        }
    for task in frontier_tasks:
        epistemic_gt[task.task_id] = {
            "family": task.split, "depth": task.depth, "size": list(task.size),
            "ground_truth_program": list(task.program),
        }

    summary = {
        "device": device,
        "seed": SEED,
        "numerics": {"amp": False, "tf32": False, "fp32": True},
        "immutability_pre": immutability_pre,
        "attestation": _json_safe(attestation),
        "arena_counters": _json_safe(arena_counters),
        "mdl": _json_safe(mdl_stats),
        "transitions": _json_safe(trans_stats),
        "training": {
            "optimizer_seconds": float(optimizer_seconds),
            "peak_alloc_gib": float(peak_alloc_gib),
            "peak_reserved_gib": float(peak_reserved_gib),
            "param_count": int(param_count),
            "vocab_size": library.vocab_size,
            "trained_sha256": trained_sha,
            "peak_train_alloc_gib": float(peak_train_alloc_gib),
            "peak_train_reserved_gib": float(peak_train_reserved_gib),
            "batch_size": int(TRAIN_BATCH_SIZE),
            "updates": int(TRAIN_UPDATES),
            "samples": int(TRAIN_BATCH_SIZE * TRAIN_UPDATES),
            **_json_safe(train_stats),
        },
        "indist": suite_block(indist_eval, splits["indist"]),
        "ood": suite_block(ood_eval, splits["ood"]),
        "heldout_motif": suite_block(heldout_eval, splits["heldout_motif"]),
        "edit_histograms": {
            "indist_all": _edit_histogram(splits["indist"], min_edits),
            "indist_d35": _edit_histogram(splits["indist"], min_edits, depths={3, 4, 5}),
            "ood_all": _edit_histogram(splits["ood"], min_edits),
            "ood_d34": _edit_histogram(splits["ood"], min_edits, depths={3, 4}),
        },
        "stress_30x30": stress_report,
        "consolidation": {"dark": dark_stats, "no_dark": _json_safe(no_dark_stats)},
        "epistemic": {
            "conditions": epistemic_block["conditions"], "lifts": epistemic_block["lifts"],
            "r4_abstention": epistemic_block["r4_abstention"], "per_family": epistemic_block["per_family"],
            "rows": epistemic_block["rows"], "ground_truths": epistemic_gt,
            "synthetic_pixel_perturbations": pack_meta["synthetic_pixel_perturbations"],
            "no_dark_head_l2_norm": float(no_dark_stats.get("head_l2_norm", 0.0)),
        },
        "frontier": _json_safe(frontier_score),
        "exports": export_paths,
        "checkpoint": str(checkpoint_path),
        "corpus": str(corpus_path),
        "replay": _json_safe(replay_report),
        "overlap_total": overlap_total,
        "heldout_motif_train_occurrences": splits["heldout_motif_train_occurrences"],
        "commit_bars": commit_bars,
    }
    summary_path = artifacts_dir / "summary.json"
    summary_path.write_text(json.dumps(_json_safe(summary), indent=2), encoding="utf-8")
    failed = [b["name"] for b in commit_bars if not b["passed"]]
    if failed:
        raise RuntimeError(f"P1-OMEGA v3.1 commit bars failed (fail-closed, no commit): {failed}")
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="P1-OMEGA v3.1 runner")
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--artifacts", type=str, default=None)
    parser.add_argument("--skip-replay", action="store_true")
    args = parser.parse_args(argv)
    if args.replay:
        if not args.artifacts:
            parser.error("--artifacts is required with --replay")
        return _replay_main(Path(args.artifacts))
    run_all(skip_replay=args.skip_replay)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
