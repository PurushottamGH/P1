"""Tests for the Version 3 grammar, worker, brain, library, search, and epistemic suite."""

import sys
from dataclasses import replace

import pytest


@pytest.fixture(scope="module")
def arena():
    if sys.platform != "win32":
        pytest.skip("Version 3 arena requires Windows AppContainer")
    from version3.worker import V3Arena

    with V3Arena() as worker:
        yield worker


@pytest.fixture(scope="module")
def torch_cpu():
    import torch

    initial = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield torch
    finally:
        torch.set_num_threads(initial)


def test_dsl_registry_is_total_and_bounded(arena):
    from version3.dsl import PRIMITIVES, validate_grid

    assert len(set(PRIMITIVES)) == len(PRIMITIVES) == 58
    inputs = (((9,),), ((1, 0, 5), (2, 3, 6)), ((1,) * 30,) * 30)
    before = arena.counters()
    programs = tuple((index,) for index in range(len(PRIMITIVES)))
    result = arena.evaluate(programs, inputs)
    assert result.primitive_tickets == 58
    assert result.grid_executions == 174
    assert arena.counters().primitive_tickets - before.primitive_tickets == 58
    for outputs in result.outputs:
        assert len(outputs) == 3
        for output in outputs:
            assert validate_grid(output) == output


def test_dsl_shape_object_ties_and_ticket_deduplication(arena):
    from version3.dsl import PRIMITIVES

    rot = PRIMITIVES.index("rot90")
    pad = PRIMITIVES.index("pad_border(1)")
    keep = PRIMITIVES.index("keep_largest_obj")
    invert = PRIMITIVES.index("invert_nonzero")
    programs = ((rot, pad), (keep,), (rot, pad), (invert,))
    result = arena.evaluate(programs, (((9, 0, 3), (0, 2, 0)),))
    assert result.primitive_tickets == 4
    assert result.grid_executions == 3
    assert result.outputs[0][0] == ((1, 1, 1, 1), (1, 0, 9, 1), (1, 2, 0, 1), (1, 0, 3, 1), (1, 1, 1, 1))
    assert result.outputs[1][0] == ((9, 0, 0), (0, 0, 0))
    assert result.outputs[2] == result.outputs[0]
    assert result.outputs[3][0] == ((1, 0, 7), (0, 8, 0))


def test_dsl_rejects_invalid_grids_and_has_no_parent_execution(arena):
    from version3.dsl import _execute

    with pytest.raises(RuntimeError):
        _execute((0,), ((0,),))
    for invalid in ((), ((True,),), ((10,),), ((1, 2), (3,)), ((1,) * 31,)):
        with pytest.raises(ValueError):
            arena.evaluate(((0,),), (invalid,))
    grid = ((1,) * 30,) * 30
    from version3.dsl import PRIMITIVES

    program = (PRIMITIVES.index("pad_border(1)"),)
    result = arena.evaluate((program,), (grid,))
    assert result.outputs == ((grid,),)
    assert result.noop_programs == (program,)
    assert result.primitive_tickets == 1


def test_dsl_appcontainer_reports_exact_attestation(arena):
    attestation = arena.attestation()
    assert sys.platform == "win32"
    assert attestation.appcontainer and attestation.parent_file_denied and attestation.loopback_unreachable
    assert attestation.audit_denials == ("open", "socket.__new__", "subprocess.Popen", "compile")
    assert len(attestation.worker_sha256) == 64
    assert 0 < arena.counters().max_request_ms < 75


def test_brain_variable_shapes_masking_and_static_target(torch_cpu):
    from version3.brain import BrainConfig, Light, pack_pairs

    torch = torch_cpu
    model = Light(BrainConfig(), vocab_size=70).eval()
    assert sum(p.numel() for p in model.parameters()) == 207518
    first = (((2, 0, 1),), ((2,), (0,), (1,)))
    second = (((1,), (0,)), ((0, 1), (0, 0)))
    packed = pack_pairs(((first, second), (second,)), model.device)
    calls = []
    handles = [layer.register_forward_hook(lambda *args: calls.append(1)) for layer in (model.cross_k, model.cross_v)]
    try:
        with torch.no_grad():
            baseline = model(packed)
    finally:
        for handle in handles:
            handle.remove()
    assert len(calls) == 2
    assert baseline.log_policy.shape == (2, 70)
    assert baseline.log_policy.dtype == torch.float32 and torch.isfinite(baseline.log_policy).all()
    altered = replace(
        packed,
        source_colors=packed.source_colors.masked_fill(~packed.source_valid, 9),
        target_colors=packed.target_colors.masked_fill(~packed.target_valid, 8),
    )
    with torch.no_grad():
        assert torch.equal(model(altered).log_policy, baseline.log_policy)


def test_brain_consensus_and_task_local_adaptation(torch_cpu):
    from version3.brain import BrainConfig, Light, Transition, pack_pairs, weights_sha256

    torch = torch_cpu
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(21)
        model = Light(BrainConfig())
    pairs = ((((2, 0),), ((0, 2),)), (((1, 5),), ((5, 1),)))
    packed = pack_pairs((pairs,), model.device)
    consensus = []
    handle = model.recur_consensus.register_forward_pre_hook(lambda _, args: consensus.append(args[0].detach()))
    with torch.no_grad():
        full = model(packed).log_policy
    handle.remove()
    assert len(consensus) == model.config.ticks and not torch.count_nonzero(consensus[0])
    assert torch.count_nonzero(consensus[1])
    with torch.no_grad():
        assert not torch.equal(model(packed, consensus=False).log_policy, full)
    digest = weights_sha256(model)
    copy, receipt = model.adapt((Transition(pairs, 3, 1, 1.0, (3,)),), seed=21)
    assert receipt.updates == 14 and receipt.permanent_drift == 0.0
    assert weights_sha256(model) == receipt.base_sha256 == digest
    assert weights_sha256(copy) != digest


def test_library_two_round_mdl_tokenization_and_zero_overlap(arena):
    from version3.library import (
        Library,
        canonical_fingerprints,
        canonical_probe_grids,
        generate_corpus_and_splits,
        learn_library,
    )

    splits = generate_corpus_and_splits(arena, seed=21)
    assert splits["overlap_count"] == 0
    assert len(splits["train_laws"]) >= 6000
    assert all(13 <= h <= 20 and 13 <= w <= 20 for task in splits["ood"] for h, w in (task.size,))
    assert all(4 <= h <= 12 and 4 <= w <= 12 for task in splits["indist"] for h, w in (task.size,))

    library, mdl_stats = learn_library([law.program for law in splits["train_laws"]])
    assert 8 <= mdl_stats["m1"] <= 12 and 4 <= mdl_stats["m2"] <= 8
    assert mdl_stats["nested_count"] >= 1
    assert mdl_stats["round1_bits_saved"] > 0 and mdl_stats["round2_bits_saved"] > 0
    restored = Library.from_dict(library.to_dict())
    assert restored.vocab_size == library.vocab_size
    for prog in (splits["train_laws"][0].program, splits["indist"][0].program):
        toks = library.tokenize(prog)
        assert len(toks) <= len(prog)
        assert library.expand(toks) == prog
        assert restored.expand(toks) == prog

    probes = canonical_probe_grids(seed=21)
    assert len(probes) >= 1
    fps = canonical_fingerprints(arena, ((0,), (0, 3)))
    assert len(fps) == 2 and fps[0] != fps[1]


def test_search_expanded_tickets_zero_drift_and_replay_sha256(arena, torch_cpu):
    from version3.brain import BrainConfig, Light, weights_sha256
    from version3.dsl import PRIMITIVES
    from version3.library import Library, TaskSpec
    from version3.search import FAST_BUDGET, FAST_WIDTH, compute_replay_sha256, evaluate_suite, solve_task

    torch = torch_cpu
    library = Library()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(21)
        model = Light(BrainConfig(), vocab_size=library.vocab_size).eval()
        untrained = Light(BrainConfig(), vocab_size=library.vocab_size).eval()

    rot = PRIMITIVES.index("rot90")
    with torch.no_grad():
        model.policy.bias[rot] = 6.0
    x0 = ((1, 2, 0, 0), (0, 0, 3, 0), (0, 0, 0, 0), (0, 4, 0, 0))
    x1 = ((0, 1, 0, 2), (0, 0, 0, 0), (3, 0, 0, 0), (0, 0, 4, 0))
    xt = ((2, 0, 0, 1), (0, 3, 0, 0), (0, 0, 4, 0), (0, 0, 4, 0))
    y0, y1, yt = arena.evaluate(((rot,),), (x0, x1, xt)).outputs[0]
    task = TaskSpec(
        task_id="unit_rot90",
        split="indist",
        size=(4, 4),
        depth=1,
        program=(rot,),
        examples=((x0, y0), (x1, y1)),
        test_input=xt,
        test_output=yt,
    )

    digest_before = weights_sha256(model)
    before_counters = arena.counters()
    receipt = solve_task(
        arena, model, library, task,
        budget=FAST_BUDGET, width=FAST_WIDTH, hindsight=True, seed=21, consensus=True,
    )
    after_counters = arena.counters()
    assert receipt.solved and receipt.prediction == yt
    assert receipt.permanent_drift == 0.0
    assert weights_sha256(model) == digest_before
    assert receipt.tickets >= len(receipt.expanded_program) >= 1
    assert after_counters.primitive_tickets - before_counters.primitive_tickets >= len(receipt.expanded_program)

    eval_a = evaluate_suite(arena, model, untrained, library, (task,), seed=21, run_hindsight=False)
    eval_b = evaluate_suite(arena, model, untrained, library, (task,), seed=21, run_hindsight=False)
    assert eval_a["replay_sha256"] == eval_b["replay_sha256"]
    assert eval_a["max_drift"] == 0.0
    assert compute_replay_sha256(eval_a["replay_records"], {"seed": 21}) == compute_replay_sha256(
        eval_b["replay_records"], {"seed": 21}
    )


def test_epistemic_light_zero_init_frozen_trunk_and_packs(arena, torch_cpu):
    from version3.brain import BrainConfig, Light, pack_pairs
    from version3.dsl import PRIMITIVES
    from version3.epistemic import (
        DIAGNOSIS_CAP,
        EpistemicLight,
        build_epistemic_and_frontier_packs,
        solve_epistemic_episode,
    )
    from version3.library import Library

    torch = torch_cpu
    assert DIAGNOSIS_CAP == 2
    library = Library()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(21)
        base = Light(BrainConfig(), vocab_size=library.vocab_size).eval()

    ep_model = EpistemicLight.from_base(base, seed=21)
    assert ep_model.rel_sensor[0].in_features == 12 and ep_model.rel_sensor[-1].out_features == 1
    assert ep_model.rel_sensor_none[0].in_features == 6 and ep_model.rel_sensor_none[-1].out_features == 1
    assert ep_model.rel_shift[0].in_features == 15 and ep_model.rel_shift[-1].out_features == 1
    assert ep_model.rel_shift_none[0].in_features == 8 and ep_model.rel_shift_none[-1].out_features == 1
    for head in (ep_model.rel_sensor, ep_model.rel_sensor_none, ep_model.rel_shift, ep_model.rel_shift_none):
        assert torch.count_nonzero(head[-1].weight) == 0
        assert torch.count_nonzero(head[-1].bias) == 0

    pair = ((((1, 0), (0, 2)), ((0, 1), (2, 0))),)
    packed = pack_pairs((pair,), base.device)
    with torch.no_grad():
        assert torch.equal(ep_model(packed).log_policy, base(packed).log_policy)

    dark_model, dark_stats = EpistemicLight.consolidate(
        arena, base, library, dark=True, seed=21, bouts=8, updates=10, batch_size=4
    )
    clean_model, clean_stats = EpistemicLight.consolidate(
        arena, base, library, dark=False, seed=21, bouts=8, updates=10, batch_size=4
    )
    assert dark_stats["trunk_drift"] == 0.0 and clean_stats["trunk_drift"] == 0.0
    base_sd = base.state_dict()
    for name, param in dark_model.state_dict().items():
        if not name.startswith("rel_"):
            assert torch.equal(param, base_sd[name])
    assert any(torch.count_nonzero(p) > 0 for p in dark_model.rel_sensor.parameters())
    assert torch.count_nonzero(clean_model.rel_sensor[-1].weight) == 0

    episodes, frontier, meta = build_epistemic_and_frontier_packs(arena, library, set(), seed=21)
    assert len(episodes) == 28
    assert len(frontier) == 24
    assert meta["overlap_count"] == 0
    assert sum(1 for ep in episodes if ep.family == "fluid") == 8
    assert sum(1 for ep in episodes if ep.family == "active") == 8
    assert sum(1 for ep in episodes if ep.family == "hostile") == 8
    assert sum(1 for ep in episodes if ep.family == "r4") == 4
    for ep in episodes:
        if ep.family == "active":
            assert len(ep.probe_menu) == 9
        if ep.family == "hostile":
            assert len(ep.channel_outputs) == 3
            assert len(set(ep.channel_outputs)) == 3
        if ep.family == "r4":
            assert ep.solvable is False
    assert sum(1 for task in frontier if task.split == "ood" and 13 <= task.size[0] <= 20 and 13 <= task.size[1] <= 20) == 4

    active_ep = next(ep for ep in episodes if ep.family == "active")
    active_res = solve_epistemic_episode(
        arena, dark_model, library, active_ep, hindsight=False, active_cap=DIAGNOSIS_CAP, seed=21
    )
    assert active_res["queries"] <= DIAGNOSIS_CAP
    r4_ep = next(ep for ep in episodes if ep.family == "r4")
    r4_res = solve_epistemic_episode(
        arena, dark_model, library, r4_ep, hindsight=False, active_cap=DIAGNOSIS_CAP, seed=21
    )
    assert r4_res["abstained"] and r4_res["correct"]
    assert len(PRIMITIVES) == 58
