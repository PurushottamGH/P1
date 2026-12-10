"""Tests for the Version 2 grammar, library, brain, epistemic beam, and search."""

import sys
from random import Random

import pytest
import torch

from version2.brain import ATOM_COUNT, Light
from version2.dsl import TOKENS
from version2.epistemic import Beam, BUDGET, ROOT_WIDTH, disagreement, draw_program, uniform_program
from version2.library import Library, digest, learn_library
from version2.runner import RECEIPT_LIBRARY, parameter_count
from version2.search import MacroBeam


class DummyArena:
    """In process arena applying rot180 and flip_h for real and identity otherwise."""

    def __init__(self):
        self.policy_programs = 0
        self.policy_executions = 0
        self.evaluated_grids = 0

    @staticmethod
    def apply(atom, grid):
        if atom == 1:
            return tuple(tuple(reversed(row)) for row in reversed(grid))
        if atom == 2:
            return tuple(tuple(reversed(row)) for row in grid)
        return grid

    def steps(self, requests, policy=False):
        outputs = []
        for atom, grids in requests:
            if policy:
                self.policy_programs += 1
                self.policy_executions += len(grids)
            self.evaluated_grids += len(grids)
            outputs.append(tuple(self.apply(atom, grid) for grid in grids))
        return tuple(outputs)


class FakeRanker:
    """Ranker that bonuses the rot180 then flip_h solution path."""

    def __init__(self):
        self.library = Library(())

    def guided_rank(self, contexts, prefixes, ticks, adaptive, auxiliary=False):
        rows = []
        for prefix in prefixes:
            scores = [-4.0 - 0.01 * index for index in range(self.library.size)]
            if tuple(prefix) == ():
                scores[1] = 3.0
            elif tuple(prefix) == (1,):
                scores[2] = 3.0
            rows.append(scores)
        count = len(rows)
        return rows, [0.5] * count, [1.0] * count, ticks


def test_token_registry_has_thirty_five_atoms():
    assert len(TOKENS) == 35
    assert len(set(TOKENS)) == 35
    assert ATOM_COUNT == 35


def test_receipt_library_digest_and_roundtrip():
    library = Library(RECEIPT_LIBRARY)
    assert len(library.definitions) == 16
    assert library.size == 51
    assert digest(library.definitions) == "6e7783de2216a8b803505153681aaa559ca91d401e3cd84efd7aed51d313a743"
    program = (17, 7, 2, 3)
    encoded = library.encode(program)
    assert library.expand(encoded) == program
    assert 35 in encoded


def test_learn_library_recovers_frequent_pair():
    laws = [(1, 2, index % 35) for index in range(35)] + [(1, 2, 5)] * 5
    laws = list(dict.fromkeys(laws))
    library, report = learn_library(laws)
    assert report["definitions"][0] == (1, 2)
    assert report["total_gain_bits"] > 0
    for law in laws:
        assert library.expand(library.encode(law)) == law


def test_brain_parameter_count_matches_receipt():
    assert parameter_count() == 441114
    model = Light(Library(RECEIPT_LIBRARY))
    assert sum(parameter.numel() for parameter in model.parameters()) == 441114


def test_brain_guided_rank_shapes():
    model = Light(Library(RECEIPT_LIBRARY)).eval()
    grid = ((1, 2, 3, 4), (5, 6, 7, 0), (1, 0, 2, 0), (0, 0, 1, 2))
    flipped = tuple(tuple(reversed(row)) for row in grid)
    with torch.no_grad():
        logits, value, remaining, used = model.guided_rank(
            [((grid, flipped),)], [()], 1, False
        )
    assert len(logits) == 1 and len(logits[0]) == 51
    assert len(value) == 1 and len(remaining) == 1
    assert used >= 1


def test_disagreement_selects_maximum_entropy_input():
    matrix = ((("a", "x"), ("a", "y"), ("b", "x")))
    entropies, index, maximum = disagreement(matrix)
    assert index == max(range(len(entropies)), key=entropies.__getitem__)
    assert maximum == entropies[index] >= 0.8


def test_dark_program_draws_are_deterministic_and_bounded():
    first = [draw_program(Random(7), 3) for _ in range(1)]
    rng = Random(11)
    programs = [draw_program(rng, 3) for _ in range(20)]
    assert all(len(program) == 3 for program in programs)
    assert all(0 <= atom < 35 for program in programs for atom in program)
    assert draw_program(Random(7), 3) == first[0]
    assert 2 <= len(uniform_program(Random(3))) <= 4


def test_macro_beam_spends_exact_budget_and_locks_solution():
    arena = DummyArena()

    def transform(grid):
        return DummyArena.apply(2, DummyArena.apply(1, grid))

    inputs = (
        ((1, 2, 3, 4), (5, 6, 7, 0), (1, 0, 2, 0), (0, 0, 1, 2)),
        ((7, 0, 1, 2), (3, 4, 0, 5), (6, 1, 0, 3), (2, 2, 4, 1)),
        ((0, 5, 1, 6), (2, 3, 4, 7), (5, 5, 0, 1), (3, 6, 2, 4)),
    )
    raw = tuple(((grid, transform(grid)),) for grid in inputs)
    beam = MacroBeam(arena, FakeRanker(), raw)
    work = beam.run(BUDGET, ROOT_WIDTH)
    assert work.primitive_tickets == BUDGET == 72
    assert beam.programs() == ((1, 2),)
    assert isinstance(beam, Beam)


@pytest.mark.skipif(sys.platform != "win32", reason="Version 2 arena requires Windows AppContainer")
def test_real_arena_audit_and_evaluate():
    from version2.dsl import Arena

    grid = ((1, 2, 3, 4), (5, 6, 7, 0), (1, 0, 2, 0), (0, 0, 1, 2))
    with Arena() as arena:
        assert arena.audit_check() == ("open", "socket.__new__", "subprocess.Popen", "compile")
        outputs = arena.evaluate(((1, 2), (2, 1)), (grid,))
        assert len(outputs) == 2
        assert outputs[0] == outputs[1]
