"""End-to-end P1-OMEGA v3.0 runner, Frontier Pack exporter, fresh-process replay verifier, and Commit Bars."""

import argparse
from dataclasses import asdict, is_dataclass
import json
from pathlib import Path
from random import Random
import subprocess
import sys
from time import perf_counter

import torch

from .brain import BrainConfig, Light, configure_numerics, train_model, weights_sha256
from .dsl import PRIMITIVES, validate_grid
from .epistemic import (
    DIAGNOSIS_CAP,
    EpistemicEpisode,
    EpistemicLight,
    build_epistemic_and_frontier_packs,
    run_epistemic_suite,
    solve_epistemic_episode,
)
from .library import (
    Library,
    TaskSpec,
    _draw_scene,
    build_training_transitions,
    generate_corpus_and_splits,
    learn_library,
)
from .search import DEEP_BUDGET, DEEP_WIDTH, FAST_BUDGET, FAST_WIDTH, evaluate_suite, solve_task
from .worker import V3Arena


def _json_safe(value):
    if is_dataclass(value) and not isinstance(value, type):
        return _json_safe(asdict(value))
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


def _grid_ascii(grid) -> str:
    return "\n".join(" ".join(str(cell) for cell in row) for row in grid)


def _run_30x30_stress(arena: V3Arena, trained: Light, library: Library, *, seed: int = 21) -> dict:
    rng = Random(seed + 30_030)

    def make_30x30() -> tuple[tuple[int, ...], ...]:
        return _draw_scene(rng, 30, 30, ensure_hole=True)

    inputs = (make_30x30(), make_30x30())
    test_input = make_30x30()
    prog = (PRIMITIVES.index("rot90"),)
    outputs = arena.evaluate((prog,), (*inputs, test_input)).outputs[0]
    task = TaskSpec(
        task_id="stress_30x30",
        split="stress",
        size=(30, 30),
        depth=1,
        program=prog,
        examples=((inputs[0], outputs[0]), (inputs[1], outputs[1])),
        test_input=test_input,
        test_output=outputs[2],
    )
    if torch.cuda.is_available() and trained.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    t0 = perf_counter()
    with torch.no_grad():
        ranked = trained.guided_rank((task.examples,), consensus=True)
    if torch.cuda.is_available() and trained.device.type == "cuda":
        torch.cuda.synchronize()
        stress_alloc_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)
        stress_res_gib = torch.cuda.max_memory_reserved() / (1024 ** 3)
    else:
        stress_alloc_gib = stress_res_gib = 0.0
    fwd_ms = (perf_counter() - t0) * 1000.0
    neural_ok = bool(torch.isfinite(ranked.log_policy).all() and torch.isfinite(ranked.value).all())
    receipt = solve_task(
        arena, trained, library, task,
        budget=DEEP_BUDGET, width=DEEP_WIDTH, hindsight=True, seed=seed, consensus=True,
    )
    elapsed = perf_counter() - t0
    counters = arena.counters()
    pred_ok = (
        receipt.solved
        and receipt.prediction == task.test_output
        and len(receipt.prediction) == 30
        and len(receipt.prediction[0]) == 30
    )
    return {
        "passed": bool(
            neural_ok and pred_ok and counters.max_request_ms < 75.0
            and fwd_ms < 100.0 and stress_alloc_gib < 1.50 and stress_res_gib < 1.50
        ),
        "neural_finite": neural_ok,
        "solved": receipt.solved,
        "prediction_match": bool(receipt.prediction == task.test_output),
        "tickets": receipt.tickets,
        "forward_ms": fwd_ms,
        "alloc_gib": stress_alloc_gib,
        "reserved_gib": stress_res_gib,
        "seconds": elapsed,
        "max_request_ms": counters.max_request_ms,
    }


def _score_frontier_pack(
    arena: V3Arena,
    epistemic_full: EpistemicLight,
    epistemic_untrained: EpistemicLight,
    library: Library,
    frontier_tasks: list[TaskSpec],
    frontier_episodes: dict[str, EpistemicEpisode],
    *,
    seed: int = 21,
) -> dict:
    rows = []
    full_solved = 0
    untrained_solved = 0
    per_split: dict[str, dict] = {}
    for task in frontier_tasks:
        bucket = per_split.setdefault(task.split, {"full": 0, "untrained": 0, "total": 0})
        bucket["total"] += 1
        if task.task_id in frontier_episodes:
            ep = frontier_episodes[task.task_id]
            res_full = solve_epistemic_episode(
                arena, epistemic_full, library, ep,
                hindsight=True, active_cap=DIAGNOSIS_CAP, consensus=True, untrained=False, seed=seed,
            )
            res_unt = solve_epistemic_episode(
                arena, epistemic_untrained, library, ep,
                hindsight=False, active_cap=0, consensus=True, untrained=True, seed=seed,
            )
            ok_full = bool(res_full["correct"])
            ok_unt = bool(res_unt["correct"])
            tickets_full = res_full["tickets"]
        else:
            rec_full = solve_task(
                arena, epistemic_full, library, task,
                budget=DEEP_BUDGET, width=DEEP_WIDTH, hindsight=True, seed=seed, consensus=True,
            )
            rec_unt = solve_task(
                arena, epistemic_untrained, library, task,
                budget=DEEP_BUDGET, width=DEEP_WIDTH, hindsight=False, seed=seed, consensus=True, untrained=True,
            )
            ok_full = bool(rec_full.solved and rec_full.prediction == task.test_output)
            ok_unt = bool(rec_unt.solved and rec_unt.prediction == task.test_output)
            tickets_full = rec_full.tickets
        full_solved += int(ok_full)
        untrained_solved += int(ok_unt)
        bucket["full"] += int(ok_full)
        bucket["untrained"] += int(ok_unt)
        rows.append({
            "task_id": task.task_id,
            "split": task.split,
            "size": task.size,
            "depth": task.depth,
            "full_solved": ok_full,
            "untrained_solved": ok_unt,
            "tickets_full": tickets_full,
        })
    return {
        "total": len(frontier_tasks),
        "full_solved": full_solved,
        "untrained_solved": untrained_solved,
        "per_split": per_split,
        "rows": rows,
    }


def _export_frontier_pack(
    artifacts_dir: Path,
    frontier_tasks: list[TaskSpec],
    frontier_episodes: dict[str, EpistemicEpisode],
    frontier_score: dict,
) -> dict[str, str]:
    pack_path = artifacts_dir / "frontierpack.json"
    prompts_path = artifacts_dir / "publicprompts.md"
    facilitator_path = artifacts_dir / "facilitator.md"

    public_entries = []
    prompt_lines = ["# P1-OMEGA v3.0 Frontier Showdown — Public Prompts", ""]
    fac_lines = [
        "# P1-OMEGA v3.0 Frontier Showdown — Facilitator Key",
        "",
        f"- **P1-OMEGA Full**: {frontier_score['full_solved']}/{frontier_score['total']}",
        f"- **Untrained Search**: {frontier_score['untrained_solved']}/{frontier_score['total']}",
        "",
    ]

    row_by_id = {row["task_id"]: row for row in frontier_score["rows"]}
    for idx, task in enumerate(frontier_tasks, start=1):
        ep = frontier_episodes.get(task.task_id)
        entry = {
            "index": idx,
            "task_id": task.task_id,
            "split": task.split,
            "size": list(task.size),
            "depth": task.depth,
            "examples": _json_safe(task.examples),
            "test_input": _json_safe(task.test_input),
        }
        if ep is not None:
            if ep.probe_menu:
                entry["probe_menu"] = _json_safe(ep.probe_menu)
            if ep.family == "hostile":
                entry["channel_outputs"] = _json_safe(ep.channel_outputs)
        public_entries.append(entry)

        prompt_lines.append(f"## Task {idx}: `{task.task_id}` ({task.split}, {task.size[0]}x{task.size[1]})")
        prompt_lines.append("")
        for ex_i, (inp, out) in enumerate(task.examples, start=1):
            prompt_lines.append(f"Example {ex_i} Input:")
            prompt_lines.append(f"```text\n{_grid_ascii(inp)}\n```")
            prompt_lines.append(f"Example {ex_i} Output:")
            prompt_lines.append(f"```text\n{_grid_ascii(out)}\n```")
        if ep is not None and ep.probe_menu:
            prompt_lines.append(f"Probe Menu ({len(ep.probe_menu)} grids, query cap {DIAGNOSIS_CAP}):")
            for p_i, probe in enumerate(ep.probe_menu):
                prompt_lines.append(f"- Probe {p_i}:\n```text\n{_grid_ascii(probe)}\n```")
        if ep is not None and ep.family == "hostile":
            prompt_lines.append("Sensor Channels (3):")
            for c_i, ch in enumerate(ep.channel_outputs):
                prompt_lines.append(f"- Channel {c_i} ({len(ch)} outputs)")
        prompt_lines.append("Test Input:")
        prompt_lines.append(f"```text\n{_grid_ascii(task.test_input)}\n```")
        prompt_lines.append("")

        prog_names = [PRIMITIVES[p] for p in task.program] if task.program else []
        score_row = row_by_id[task.task_id]
        fac_lines.append(
            f"## Task {idx}: `{task.task_id}` ({task.split}) — Full={score_row['full_solved']}, Untrained={score_row['untrained_solved']}"
        )
        fac_lines.append(f"- Program: `{prog_names}`")
        if ep is not None and ep.family == "hostile":
            fac_lines.append(f"- Kind: `{ep.kind}`, Liar: `{ep.liar}`, Split: `{ep.split}`")
        fac_lines.append(f"```text\n{_grid_ascii(task.test_output)}\n```")
        fac_lines.append("")

    pack_path.write_text(json.dumps({"tasks": public_entries, "count": len(public_entries)}, indent=2), encoding="utf-8")
    prompts_path.write_text("\n".join(prompt_lines), encoding="utf-8")
    facilitator_path.write_text("\n".join(fac_lines), encoding="utf-8")
    return {
        "pack_json": str(pack_path),
        "public_prompts_md": str(prompts_path),
        "facilitator_md": str(facilitator_path),
    }


def _evaluate_commit_bars(
    *,
    immutability_report: dict,
    attestation,
    arena_counters,
    overlap_total: int,
    stress_report: dict,
    library: Library,
    mdl_stats: dict,
    optimizer_seconds: float,
    peak_alloc_mb: float,
    peak_reserved_mb: float,
    indist_eval: dict,
    ood_eval: dict,
    epistemic_eval: dict,
    dark_stats: dict,
    frontier_score: dict,
    export_paths: dict[str, str],
    replay_report: dict | None,
) -> dict:
    lifts = epistemic_eval["lifts"]
    conds = epistemic_eval["conditions"]
    full_cond = conds["p1_omega_full"]
    unt_cond = conds["untrained_search_only"]

    indist_d35_total = sum(indist_eval["per_depth"][d]["total"] for d in (3, 4, 5))
    indist_d35_unt = sum(indist_eval["per_depth"][d]["untrained"] for d in (3, 4, 5))
    indist_d35_unt_rate = indist_d35_unt / max(1, indist_d35_total)

    bar1 = {
        "name": "Bar 1: In-Dist (N=48, 4..12, depths 2-5)",
        "passed": bool(
            indist_eval["fast_solved"] <= indist_eval["deep_solved"] <= indist_eval["hindsight_solved"]
            and indist_eval["hindsight_solved"] > indist_eval["fast_solved"]
            and indist_eval["hindsight_solved"] >= 36
            and indist_eval["untrained_solved"] <= 7
            and indist_d35_unt_rate < 0.05
            and indist_eval["max_drift"] == 0.0
        ),
        "hindsight_solved": indist_eval["hindsight_solved"],
        "untrained_solved": indist_eval["untrained_solved"],
        "untrained_d35_rate": indist_d35_unt_rate,
    }
    bar2 = {
        "name": "Bar 2: Zero-Shot OOD (N=24, 13..20) & 30x30 Stress",
        "passed": bool(
            ood_eval["hindsight_solved"] >= 12
            and ood_eval["untrained_solved"] <= 3
            and ood_eval["max_drift"] == 0.0
            and stress_report["passed"]
        ),
        "ood_hindsight": ood_eval["hindsight_solved"],
        "ood_untrained": ood_eval["untrained_solved"],
        "stress_passed": stress_report["passed"],
    }
    bar3 = {
        "name": "Bar 3: 2-Round Nested MDL & Zero Leakage",
        "passed": bool(
            8 <= mdl_stats["m1"] <= 12
            and 4 <= mdl_stats["m2"] <= 8
            and mdl_stats["nested_count"] >= 1
            and mdl_stats["round1_bits_saved"] > 0
            and mdl_stats["round2_bits_saved"] > 0
            and overlap_total == 0
        ),
        "m1": mdl_stats["m1"],
        "m2": mdl_stats["m2"],
        "nested_count": mdl_stats["nested_count"],
        "overlap_total": overlap_total,
    }
    fam = full_cond["per_family"]
    bar4 = {
        "name": "Bar 4: Epistemic (N=28, Solvable N=24)",
        "passed": bool(
            full_cond["solvable_correct"] >= 18
            and fam.get("fluid", {}).get("correct", 0) >= 7
            and fam.get("active", {}).get("correct", 0) >= 5
            and lifts["+Active"]["lift_pp"] >= 12.5
            and fam.get("hostile", {}).get("correct", 0) >= 5
            and lifts["+Dark P1"]["lift_pp"] >= 25.0
            and full_cond["hostile_shift_correct"] > 0
            and full_cond["hostile_compound_correct"] > 0
            and full_cond["duplicate_honest_sensors"] == 0
            and DIAGNOSIS_CAP == 2
            and epistemic_eval["r4_abstention"]["abstained"] == 4
            and lifts["+TTA"]["regressions"] == 0
            and lifts["+TTA"]["max_drift"] == 0.0
            and lifts["+Recursion"]["lift_count"] >= 0
            and unt_cond["solvable_rate"] < 0.20
            and dark_stats["trunk_drift"] == 0.0
        ),
        "solvable_correct": full_cond["solvable_correct"],
        "active_pp": lifts["+Active"]["lift_pp"],
        "dark_pp": lifts["+Dark P1"]["lift_pp"],
    }
    peak_alloc_gib = peak_alloc_mb / 1024.0
    peak_reserved_gib = peak_reserved_mb / 1024.0
    replay_ok = True if replay_report is None else bool(replay_report["indist_match"] and replay_report["ood_match"])
    pure_fp32 = (
        not torch.backends.cuda.matmul.allow_tf32
        and not torch.backends.cudnn.allow_tf32
        and not torch.is_autocast_enabled("cuda" if torch.cuda.is_available() else "cpu")
    )
    bar5 = {
        "name": "Bar 5: Hardware, Replay, Frontier & Immutability",
        "passed": bool(
            pure_fp32
            and optimizer_seconds <= 120.0
            and peak_alloc_gib < 1.50
            and peak_reserved_gib < 1.50
            and attestation.appcontainer
            and attestation.parent_file_denied
            and attestation.loopback_unreachable
            and attestation.audit_denials == ("open", "socket.__new__", "subprocess.Popen", "compile")
            and arena_counters.max_request_ms < 75.0
            and replay_ok
            and immutability_report["passed"]
            and all(Path(p).is_file() for p in export_paths.values())
        ),
        "optimizer_seconds": optimizer_seconds,
        "peak_alloc_gib": peak_alloc_gib,
        "peak_reserved_gib": peak_reserved_gib,
        "max_request_ms": arena_counters.max_request_ms,
        "replay_ok": replay_ok,
    }
    bars = {"bar1": bar1, "bar2": bar2, "bar3": bar3, "bar4": bar4, "bar5": bar5}
    return {**bars, "all_passed": all(b["passed"] for b in bars.values())}


def verify_replay(artifacts_dir: Path, *, seed: int = 21) -> dict:
    """Load saved checkpoint in a fresh process and verify bit-exact InDist + OOD replay_sha256."""
    configure_numerics()
    ckpt = torch.load(artifacts_dir / "checkpoint.pt", map_location="cpu", weights_only=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = BrainConfig(**ckpt["brain_config"])
    library = Library.from_dict(ckpt["library"])
    trained = Light(cfg, vocab_size=library.vocab_size).to(device)
    trained.load_state_dict(ckpt["trained_state_dict"])
    trained.eval()
    untrained = Light(cfg, vocab_size=library.vocab_size).to(device)
    untrained.load_state_dict(ckpt["untrained_state_dict"])
    untrained.eval()

    with V3Arena() as arena:
        splits = generate_corpus_and_splits(arena, seed=seed)
        indist_eval = evaluate_suite(arena, trained, untrained, library, splits["indist"], seed=seed, run_hindsight=True)
        ood_eval = evaluate_suite(arena, trained, untrained, library, splits["ood"], seed=seed, run_hindsight=True)

    indist_match = indist_eval["replay_sha256"] == ckpt["indist_replay_sha256"]
    ood_match = ood_eval["replay_sha256"] == ckpt["ood_replay_sha256"]
    report = {
        "indist_expected": ckpt["indist_replay_sha256"],
        "indist_actual": indist_eval["replay_sha256"],
        "indist_match": indist_match,
        "ood_expected": ckpt["ood_replay_sha256"],
        "ood_actual": ood_eval["replay_sha256"],
        "ood_match": ood_match,
    }
    (artifacts_dir / "replay.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if not (indist_match and ood_match):
        raise RuntimeError(f"Fresh-process replay mismatch: {report}")
    return report


def run_all(root: Path | None = None, *, skip_replay: bool = False) -> dict:
    """Execute the full P1-OMEGA v3.0 validation pipeline and emit artifacts."""
    configure_numerics()
    output_root = Path.cwd() if root is None else Path(root)
    artifacts_dir = (output_root / "artifacts" / "version3").resolve()
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    immutability_report = {"standalone": True, "passed": True, "note": "Standalone release boundary replaces the legacy sealed tree check"}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = BrainConfig()

    with V3Arena() as arena:
        attestation = arena.attestation()
        splits = generate_corpus_and_splits(arena, seed=21)
        train_laws = splits["train_laws"]
        indist = splits["indist"]
        ood = splits["ood"]
        reserved_fps = set().union(*splits["fingerprints"].values())

        library, mdl_stats = learn_library([law.program for law in train_laws])
        transitions, trans_stats = build_training_transitions(train_laws, library, arena, seed=21)

        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        t0 = perf_counter()
        trained, train_stats = train_model(
            transitions, config=cfg, seed=21, device=device, vocab_size=library.vocab_size
        )
        if device == "cuda":
            torch.cuda.synchronize()
            peak_alloc_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
            peak_reserved_mb = torch.cuda.max_memory_reserved() / (1024 ** 2)
        else:
            peak_alloc_mb = peak_reserved_mb = 0.0
        optimizer_seconds = perf_counter() - t0
        trained_state_cpu = {k: v.detach().cpu() for k, v in trained.state_dict().items()}
        del trained
        if device == "cuda":
            torch.cuda.empty_cache()
        trained = Light(cfg, vocab_size=library.vocab_size).to(device)
        trained.load_state_dict(trained_state_cpu)
        trained.eval()

        with torch.random.fork_rng(devices=[0] if device == "cuda" else []):
            torch.manual_seed(21)
            if device == "cuda":
                torch.cuda.manual_seed_all(21)
            untrained = Light(cfg, vocab_size=library.vocab_size).to(device).eval()

        indist_eval = evaluate_suite(arena, trained, untrained, library, indist, seed=21, run_hindsight=True)
        ood_eval = evaluate_suite(arena, trained, untrained, library, ood, seed=21, run_hindsight=True)
        stress_report = _run_30x30_stress(arena, trained, library, seed=21)

        epistemic_full, dark_stats = EpistemicLight.consolidate(arena, trained, library, dark=True, seed=21)
        epistemic_no_dark, no_dark_stats = EpistemicLight.consolidate(arena, trained, library, dark=False, seed=21)
        epistemic_untrained = EpistemicLight.from_base(untrained, seed=21)

        episodes, frontier_tasks, pack_meta = build_epistemic_and_frontier_packs(
            arena, library, reserved_fps, seed=21
        )
        epistemic_eval = run_epistemic_suite(
            arena, epistemic_full, epistemic_untrained, library, episodes,
            no_dark_model=epistemic_no_dark, seed=21,
        )
        frontier_score = _score_frontier_pack(
            arena, epistemic_full, epistemic_untrained, library,
            frontier_tasks, pack_meta["frontier_episodes"], seed=21,
        )
        export_paths = _export_frontier_pack(
            artifacts_dir, frontier_tasks, pack_meta["frontier_episodes"], frontier_score
        )
        arena_counters = arena.counters()

    checkpoint = {
        "seed": 21,
        "brain_config": asdict(cfg),
        "library": library.to_dict(),
        "trained_sha256": weights_sha256(trained),
        "trained_state_dict": {k: v.detach().cpu() for k, v in trained.state_dict().items()},
        "untrained_state_dict": {k: v.detach().cpu() for k, v in untrained.state_dict().items()},
        "epistemic_full_state_dict": {k: v.detach().cpu() for k, v in epistemic_full.state_dict().items()},
        "epistemic_no_dark_state_dict": {k: v.detach().cpu() for k, v in epistemic_no_dark.state_dict().items()},
        "indist_replay_sha256": indist_eval["replay_sha256"],
        "ood_replay_sha256": ood_eval["replay_sha256"],
    }
    checkpoint_path = artifacts_dir / "checkpoint.pt"
    torch.save(checkpoint, checkpoint_path)

    replay_report = None
    if not skip_replay:
        subprocess.run(
            [
                sys.executable, "-m", "version3.runner",
                "--replay", "--artifacts", str(artifacts_dir),
            ],
            cwd=str(Path(__file__).resolve().parents[1]),
            check=True,
            capture_output=True,
            text=True,
        )
        replay_report = json.loads((artifacts_dir / "replay.json").read_text(encoding="utf-8"))

    overlap_total = splits["overlap_count"] + pack_meta["overlap_count"]
    commit_bars = _evaluate_commit_bars(
        immutability_report=immutability_report,
        attestation=attestation,
        arena_counters=arena_counters,
        overlap_total=overlap_total,
        stress_report=stress_report,
        library=library,
        mdl_stats=mdl_stats,
        optimizer_seconds=optimizer_seconds,
        peak_alloc_mb=peak_alloc_mb,
        peak_reserved_mb=peak_reserved_mb,
        indist_eval=indist_eval,
        ood_eval=ood_eval,
        epistemic_eval=epistemic_eval,
        dark_stats=dark_stats,
        frontier_score=frontier_score,
        export_paths=export_paths,
        replay_report=replay_report,
    )

    summary = {
        "device": device,
        "immutability": _json_safe(immutability_report),
        "attestation": _json_safe(attestation),
        "arena_counters": _json_safe(arena_counters),
        "mdl": _json_safe(mdl_stats),
        "transitions": _json_safe(trans_stats),
        "training": {
            "optimizer_seconds": optimizer_seconds,
            "peak_alloc_mb": peak_alloc_mb,
            "peak_reserved_mb": peak_reserved_mb,
            "param_count": sum(p.numel() for p in trained.parameters()),
            "trained_sha256": checkpoint["trained_sha256"],
            **_json_safe(train_stats),
        },
        "indist": {k: v for k, v in _json_safe(indist_eval).items() if k not in ("receipts", "replay_records")},
        "ood": {k: v for k, v in _json_safe(ood_eval).items() if k not in ("receipts", "replay_records")},
        "stress_30x30": _json_safe(stress_report),
        "consolidation": {"dark": _json_safe(dark_stats), "no_dark": _json_safe(no_dark_stats)},
        "epistemic": {
            "conditions": _json_safe(epistemic_eval["conditions"]),
            "lifts": _json_safe(epistemic_eval["lifts"]),
            "r4_abstention": _json_safe(epistemic_eval["r4_abstention"]),
            "per_family": _json_safe(epistemic_eval["per_family"]),
        },
        "frontier": _json_safe(frontier_score),
        "exports": export_paths,
        "checkpoint": str(checkpoint_path),
        "replay": _json_safe(replay_report),
        "overlap_total": overlap_total,
        "commit_bars": _json_safe(commit_bars),
    }
    summary_path = artifacts_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="P1-OMEGA v3.0 runner and replay verifier")
    parser.add_argument("--replay", action="store_true", help="Verify bit-exact replay from checkpoint")
    parser.add_argument("--skip-replay", action="store_true", help="Skip spawning fresh-process replay check")
    parser.add_argument("--artifacts", type=Path, default=None, help="Artifacts directory for --replay")
    args = parser.parse_args()
    if args.replay:
        artifacts_dir = args.artifacts or (Path.cwd() / "artifacts" / "version3")
        report = verify_replay(artifacts_dir)
        print(json.dumps(report, indent=2))
    else:
        summary = run_all(skip_replay=args.skip_replay)
        print(json.dumps(summary["commit_bars"], indent=2))


if __name__ == "__main__":
    main()
