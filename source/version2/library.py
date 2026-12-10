"""Train-only, two-primitive action compression and trajectory recoding."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from hashlib import sha256
import json
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from .brain import ATOM_COUNT, VALUE_ONLY

MAX_MACROS = 16
MIN_MACROS = 12
MAX_DEPTH = 4
TOKEN_BITS = 6
DEFINITION_BITS = 12
LIBRARY_HEADER_BITS = 5
LENGTH_HEADER_BITS = 3

def canonical(value):
    """Deterministic JSON encoding used for library digests."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def digest(value):
    return sha256(canonical(value).encode("ascii")).hexdigest()


def law_sha256(laws):
    """SHA256 of the sorted training law list in receipt order."""
    payload = canonical(sorted([list(law) for law in laws]))
    return sha256(payload.encode("ascii")).hexdigest()


Pair = tuple[int, int]
Actions = tuple[int, ...]
Transition = tuple[Any, Actions, int, float, int, Actions, int, Any]


def _primitive_atoms(atoms: Iterable[int]) -> Actions:
    sequence = tuple(atoms)
    if any(type(atom) is not int or not 0 <= atom < ATOM_COUNT for atom in sequence):
        raise ValueError("primitive program contains an invalid atom ID")
    return sequence


def _tokenize(program: Actions, macros: Mapping[Pair, int]) -> Actions:
    """Minimize (token count, token IDs) by dynamic programming over suffixes."""
    suffixes: list[Actions] = [()] * (len(program) + 1)
    for index in range(len(program) - 1, -1, -1):
        atomic = (program[index], *suffixes[index + 1])
        macro = macros.get((program[index], program[index + 1])) if index + 1 < len(program) else None
        if macro is None:
            suffixes[index] = atomic
        else:
            compressed = (macro, *suffixes[index + 2])
            suffixes[index] = min(atomic, compressed, key=lambda tokens: (len(tokens), tokens))
    return suffixes[0]


def _raw_transition(row: Sequence[Any]) -> Transition:
    context, prefix, atom, score, remaining, suffix, alternate, next_grids = row
    prefix, suffix = _primitive_atoms(prefix), _primitive_atoms(suffix)
    if not context or len(prefix) + len(suffix) > MAX_DEPTH:
        raise ValueError("invalid context or primitive depth for a raw transition")
    if atom == VALUE_ONLY:
        if suffix or remaining != 0 or alternate != VALUE_ONLY or next_grids:
            raise ValueError("value-only transition cannot have action or next-grid targets")
    else:
        if (type(atom) is not int or not suffix or atom != suffix[0] or remaining != len(suffix)
                or len(context) != len(next_grids)):
            raise ValueError("raw transition action, depth or endpoint is inconsistent")
        if alternate != VALUE_ONLY and (len(suffix) < 2 or alternate != suffix[1] or alternate == atom):
            raise ValueError("raw commuting label does not identify the adjacent primitive")
    return context, prefix, atom, score, remaining, suffix, alternate, next_grids


def _atomic_alternative(suffix: Actions, alternate: int) -> int:
    if len(suffix) >= 2 and suffix[0] < ATOM_COUNT and suffix[1] < ATOM_COUNT and suffix[1] == alternate:
        return alternate
    return VALUE_ONLY


@dataclass(frozen=True, init=False)
class Library:
    """Immutable mapping from action IDs to atoms or ordered pairs."""

    definitions: tuple[Pair, ...]
    _macro_ids: Mapping[Pair, int] = field(repr=False, compare=False)

    def __init__(self, definitions: Iterable[Iterable[int]]):
        pairs = []
        for definition in definitions:
            left, right = _primitive_atoms(definition)
            pairs.append((left, right))
        if len(pairs) > MAX_MACROS or len(set(pairs)) != len(pairs):
            raise ValueError("a library needs at most sixteen unique ordered primitive pairs")
        object.__setattr__(self, "definitions", tuple(pairs))
        object.__setattr__(self, "_macro_ids", MappingProxyType({
            pair: ATOM_COUNT + index for index, pair in enumerate(pairs)
        }))

    def __deepcopy__(self, memo: dict[int, Any]) -> Library:
        return self

    @property
    def size(self) -> int:
        return ATOM_COUNT + len(self.definitions)

    def action_atoms(self, action: int) -> Actions:
        if type(action) is not int or not 0 <= action < self.size:
            raise ValueError(f"invalid action ID: {action!r}")
        return (action,) if action < ATOM_COUNT else self.definitions[action - ATOM_COUNT]

    def encode(self, raw_atoms: Iterable[int]) -> Actions:
        return _tokenize(_primitive_atoms(raw_atoms), self._macro_ids)

    def expand(self, actions: Iterable[int]) -> Actions:
        return tuple(atom for action in actions for atom in self.action_atoms(action))

    def recode_transition(self, row: Sequence[Any]) -> Transition:
        """Keep a raw single-step endpoint and recode its context labels."""
        context, prefix, atom, score, remaining, suffix, alternate, next_grids = _raw_transition(row)
        actions = (atom, *self.encode(suffix[1:])) if suffix else ()
        return (context, self.encode(prefix), atom, score, remaining, actions,
                _atomic_alternative(actions, alternate), next_grids)

    def recode_law(self, raw_law: Iterable[int], rows: Sequence[Sequence[Any]]) -> list[Transition]:
        """Compile token-boundary examples from a complete executed trajectory."""
        law = _primitive_atoms(raw_law)
        if not 1 <= len(law) <= MAX_DEPTH or len(rows) != len(law):
            raise ValueError("a raw trajectory must have one row per primitive")
        primitive = [_raw_transition(row) for row in rows]
        targets = tuple(pair[1] for pair in primitive[0][0])
        for index, (context, prefix, atom, _, _, suffix, _, next_grids) in enumerate(primitive):
            endpoint = (tuple(pair[0] for pair in primitive[index + 1][0])
                        if index + 1 < len(law) else targets)
            if (prefix != law[:index] or suffix != law[index:] or atom != law[index]
                    or tuple(pair[1] for pair in context) != targets or tuple(next_grids) != endpoint):
                raise ValueError("raw row order, target or next grid differs from the executed primitive path")

        actions = self.encode(law)
        compiled = []
        offset = 0
        for index, action in enumerate(actions):
            context, _, _, score, remaining, _, alternate, _ = primitive[offset]
            end = offset + len(self.action_atoms(action))
            suffix = actions[index:]
            compiled.append((context, actions[:index], action, score, remaining, suffix,
                             _atomic_alternative(suffix, alternate), primitive[end - 1][7]))
            offset = end
        if actions[-1] >= ATOM_COUNT:
            compiled.append(self.recode_transition(primitive[-1]))
        if (sum(row[4] == 1 and row[2] == law[-1] for row in compiled) != 1
                or any(self.expand(row[1] + row[5]) != law for row in compiled)):
            raise RuntimeError("compiled labels changed the primitive path or lost its unique closer")
        return compiled


def learn_library(raw_laws: Iterable[Iterable[int]]) -> tuple[Library, dict]:
    """Greedily minimize the preregistered MDL cost on the admitted laws."""
    laws = [_primitive_atoms(law) for law in raw_laws]
    if not laws or any(not 1 <= len(law) <= MAX_DEPTH for law in laws) or len(set(laws)) != len(laws):
        raise ValueError("MDL requires distinct admitted primitive laws of length one to four")

    occurrences: dict[Pair, dict[int, list[int]]] = {}
    for law_id, law in enumerate(laws):
        for position, pair in enumerate(zip(law, law[1:])):
            occurrences.setdefault(pair, {}).setdefault(law_id, []).append(position)
    candidates = sorted(occurrences)
    definitions: list[Pair] = []
    macros: dict[Pair, int] = {}
    tokenizations = laws.copy()
    initial = LIBRARY_HEADER_BITS + LENGTH_HEADER_BITS * len(laws) + TOKEN_BITS * sum(map(len, laws))
    description = initial
    trace = []
    while len(definitions) < MAX_MACROS:
        action_id = ATOM_COUNT + len(definitions)
        winner = None
        best_gain = 0
        for pair in candidates:
            if pair in macros:
                continue
            macros[pair] = action_id
            tokens_saved = sum(len(tokenizations[i]) - len(_tokenize(laws[i], macros))
                               for i in occurrences[pair])
            del macros[pair]
            gain = TOKEN_BITS * tokens_saved - DEFINITION_BITS
            if gain > best_gain:
                winner, best_gain = pair, gain
        if winner is None:
            break
        macros[winner] = action_id
        definitions.append(winner)
        affected = occurrences[winner]
        for law_id in affected:
            tokenizations[law_id] = _tokenize(laws[law_id], macros)
        trace.append({
            "action_id": action_id, "pair": winner, "marginal_gain_bits": best_gain,
            "description_before_bits": description, "description_after_bits": description - best_gain,
            "occurrences": [{"law_id": law_id, "positions": positions} for law_id, positions in affected.items()],
        })
        description -= best_gain

    library = Library(definitions)
    final = (LIBRARY_HEADER_BITS + LENGTH_HEADER_BITS * len(laws) + DEFINITION_BITS * len(definitions)
             + TOKEN_BITS * sum(map(len, tokenizations)))
    if final != description or any(library.expand(tokens) != law for tokens, law in zip(tokenizations, laws, strict=True)):
        raise RuntimeError("MDL trace cost or selected tokenizations are inconsistent")
    return library, {
        "definitions": library.definitions, "trace": trace, "M": len(definitions), "vocabulary_size": library.size,
        "candidate_pair_count": len(candidates), "training_law_count": len(laws),
        "initial_description_bits": initial, "final_description_bits": final, "total_gain_bits": initial - final,
        "accepted": MIN_MACROS <= len(definitions) <= MAX_MACROS and final < initial,
        "dictionary_sha256": digest(library.definitions), "trace_sha256": digest(trace),
        "tokenizations_sha256": digest(tokenizations),
        "training_law_sha256": law_sha256(laws), "training_law_order_sha256": digest(laws),
    }
