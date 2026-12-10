"""Tests for the Scaling Study uniform corpus, edit index, search, and epistemic controls."""

import inspect
import sys
from random import Random

import pytest

from scalingstudy.epistemic import HOSTILE_DIAGNOSIS_CAP, permute_liar_label, permute_split_index, top2_hypotheses
from scalingstudy.library import (
    HELDOUT_MOTIFS,
    EditIndex,
    contains_subchain,
    learn_organic_library,
    levenshtein,
    min_edit_distance,
    sample_uniform_program,
    wilson_interval,
)
from scalingstudy.search import (
    DEEP_BUDGET,
    DEEP_WIDTH,
    HINDSIGHT_MAX,
    HINDSIGHT_RETRY,
    HINDSIGHT_ROLLOUT,
    SHAM_RETRY,
    SHAM_ROLLOUT,
    _beam_search,
    beam_params,
)


def test_heldout_motifs_are_four_fixed_subchains():
    assert len(HELDOUT_MOTIFS) == 4
    prog = (1, 2, 3, 4, 5)
    assert contains_subchain(prog, prog[1:4])
    assert not contains_subchain(prog, (5, 4, 3))
    assert not contains_subchain(prog, (1, 2, 3, 4, 5, 6))


def test_uniform_sampler_never_emits_heldout_motif():
    rng = Random(1234)
    for _ in range(300):
        prog = sample_uniform_program(rng, 4, banned_subchains=HELDOUT_MOTIFS)
        assert len(prog) == 4
        assert all(0 <= op < 58 for op in prog)
        assert all(not contains_subchain(prog, m) for m in HELDOUT_MOTIFS)


def test_levenshtein_known_values():
    assert levenshtein((1, 2, 3), (1, 2, 3)) == 0
    assert levenshtein((1, 2, 3), (1, 9, 3)) == 1
    assert levenshtein((1, 2, 3), (1, 3)) == 1
    assert levenshtein((1, 2), (3, 4)) == 2
    assert levenshtein((), (7, 8)) == 2
    assert min_edit_distance((1, 2, 3), [(9, 9, 9), (1, 2, 9)]) == 1


def test_edit_index_within1_matches_brute_force():
    corpus = [(1, 2), (3, 4, 5), (6, 7, 8, 9), (10, 11, 12, 13, 14), (2, 2, 2)]
    index = EditIndex(corpus)
    rng = Random(7)
    for _ in range(400):
        n = rng.randint(1, 6)
        cand = tuple(rng.randrange(16) for _ in range(n))
        brute = min_edit_distance(cand, corpus) <= 1
        assert index.within1(cand) == brute
        assert index.min_distance(cand) == min_edit_distance(cand, corpus)


def test_organic_mdl_recovers_frequent_pair_and_honest_zero_m2():
    programs = [(5, 9, i) for i in range(58)]
    _lib, report = learn_organic_library(programs)
    assert report["m1"] >= 1
    assert tuple(report["macros"][0]["expanded"]) == (5, 9)
    assert report["round1_bits_saved"] > 0
    assert report["m2"] == 0
    assert report["round2_bits_saved"] == 0


def test_organic_mdl_caps_m1_at_8():
    programs = []
    for k in range(20):
        a, b = 2 * k, 2 * k + 1
        for j in range(30):
            programs.append((a, b, (a * 3 + j) % 58))
    _lib, report = learn_organic_library(programs)
    assert 1 <= report["m1"] <= 8


def test_beam_params_identical_across_deep_sham_hindsight_budgets():
    deep = beam_params(budget=DEEP_BUDGET, width=DEEP_WIDTH)
    sham = beam_params(budget=1024, width=20)
    hind = beam_params(budget=DEEP_BUDGET, width=DEEP_WIDTH)
    assert deep == sham == hind
    assert SHAM_ROLLOUT == HINDSIGHT_ROLLOUT == 128
    assert SHAM_RETRY == HINDSIGHT_RETRY == 1024
    assert DEEP_BUDGET == 1024 and DEEP_WIDTH == 20
    assert HINDSIGHT_MAX == 1024 + 128 + 1024
    assert beam_params(1024, 20)["root_k"] >= 40
    assert "cached_outputs" not in inspect.signature(_beam_search).parameters


def test_permuted_diagnosis_labels_are_derangements():
    assert HOSTILE_DIAGNOSIS_CAP == 2
    assert [permute_liar_label(y) for y in range(4)] == [1, 2, 3, 0]
    assert permute_split_index(0, 5) == 1
    assert permute_split_index(4, 5) == 0
    assert permute_split_index(0, 1) == 0


def test_top2_hypotheses_ranked_by_joint_probability():
    sensor = [0.7, 0.1, 0.1, 0.1]
    shift = [0.1, 0.6, 0.2, 0.1]
    hyps = top2_hypotheses(sensor, shift, splits=(2, 3, 4))
    assert len(hyps) == 2
    assert hyps[0] == (0, 3)
    assert hyps[1] in [(0, 4), (0, 2), (1, 3)]


def test_wilson_interval_bounds():
    lo, hi = wilson_interval(21, 24)
    assert 0.0 < lo < 0.875 < hi <= 1.0
    lo0, hi0 = wilson_interval(0, 10)
    assert lo0 >= 0.0 and hi0 > 0.0


def test_no_motif_catalog_sampler_in_scaling_library():
    import scalingstudy.library as lib

    assert not hasattr(lib, "_build_motif_catalog")
    assert not hasattr(lib, "_generate_candidate_programs")


def test_scaling_seed_is_51():
    from scalingstudy.runner import SEED

    assert SEED == 51


def test_pack_pairs_summary_is_size_invariant_for_constant_grids():
    import torch

    from scalingstudy.brain import pack_pairs

    def constant_grid(n, color=3):
        return tuple(tuple(color for _ in range(n)) for _ in range(n))

    grid12, grid20 = constant_grid(12), constant_grid(20)
    packed12 = pack_pairs([((grid12, grid12),)], torch.device("cpu"))
    packed20 = pack_pairs([((grid20, grid20),)], torch.device("cpu"))
    assert torch.equal(packed12.summary, packed20.summary)


def test_brain_aux_heads_shapes_targets_and_grads():
    import torch

    from scalingstudy.brain import BrainConfig, Light, Transition

    cfg = BrainConfig(width=32, num_heads=2, head_dim=8, ffn_dim=64, batch_size=8, updates=2, ticks=2)
    model = Light(cfg, vocab_size=58)
    grid = ((1, 2, 3, 4), (5, 6, 7, 0), (1, 0, 2, 0), (0, 0, 1, 2))
    grid = tuple(tuple(cell % 10 for cell in row) for row in grid)
    rank = model.guided_rank([((grid, grid),)], consensus=True)
    assert rank.bag_ops.shape == (1, 58)
    assert rank.progress.shape == (1,)
    assert 0.0 <= float(rank.progress[0]) <= 1.0

    rows = (
        Transition(((grid, grid),), 5, 5, 1.0, (5, 9, 12)),
        Transition(((grid, grid),), 7, 1, 0.5, (7,)),
    )
    batch = model.training_batch(rows)
    assert batch.bag_targets.shape == (2, 58)
    assert float(batch.bag_targets[0, 5]) == 1.0 and float(batch.bag_targets[0, 12]) == 1.0
    assert float(batch.progress_targets[0]) == 0.0
    assert abs(float(batch.progress_targets[1]) - (1.0 - 1.0 / 5)) < 1e-6
    loss = model.training_loss(batch)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.bag_ops.weight.grad is not None and torch.count_nonzero(model.bag_ops.weight.grad) > 0
    assert model.progress_head.weight.grad is not None and torch.count_nonzero(model.progress_head.weight.grad) > 0


@pytest.mark.skipif(sys.platform != "win32", reason="Scaling Study hostile episode requires Windows AppContainer")
def test_hostile_episode_distinct_inputs_honest_obey_one_law():
    from scalingstudy.epistemic import _make_hostile_episode
    from version3.worker import V3Arena

    rng = Random(5107)
    used = set()
    with V3Arena() as arena:
        for kind in ("lying", "shift", "compound"):
            ep, prog = _make_hostile_episode(
                arena, rng, task_id=f"t_{kind}", family="hostile", kind=kind,
                min_side=4, max_side=8, used_fps=used, return_program=True,
            )
            assert len(ep.channel_inputs) == 3
            all_inputs = [g for ch in ep.channel_inputs for g in ch]
            assert len(set(all_inputs)) == len(all_inputs)
            assert len(set(ep.channel_outputs)) == 3
            assert ep.depth in (2, 3)
            for c in range(3):
                if c == ep.liar:
                    continue
                outs = arena.evaluate((prog,), ep.channel_inputs[c]).outputs[0]
                assert tuple(outs) == ep.channel_outputs[c]
            if ep.liar is not None:
                lie_check = arena.evaluate((prog,), ep.channel_inputs[ep.liar]).outputs[0]
                assert tuple(lie_check) != ep.channel_outputs[ep.liar]
