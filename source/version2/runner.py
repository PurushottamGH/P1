"""Version 2 inspection runner.

The sealed Version 2 training run depended on frozen training capsules and
checkpoints that are intentionally not distributed in this release. This
runner therefore reports the verifiable structure of the released code: the
thirty five primitive tokens, the sixteen macro receipt library, and the
441114 parameter count of the library expanded brain. Full historical
metrics are documented in the benchmark documents.
"""

from __future__ import annotations

import argparse
import json

from .brain import Light
from .dsl import TOKENS, program_text
from .library import Library

RECEIPT_LIBRARY = (
    (17, 7),
    (18, 7),
    (9, 11),
    (16, 7),
    (19, 5),
    (19, 7),
    (10, 9),
    (11, 28),
    (12, 7),
    (20, 7),
    (6, 0),
    (8, 9),
    (10, 27),
    (10, 32),
    (11, 9),
    (11, 14),
)


def parameter_count(definitions=RECEIPT_LIBRARY):
    library = Library(definitions)
    model = Light(library)
    return sum(parameter.numel() for parameter in model.parameters())


def main(argv=None):
    parser = argparse.ArgumentParser(description="Version 2 inspection runner")
    parser.add_argument(
        "command",
        nargs="?",
        default="summary",
        choices=("summary", "parameters", "library", "tokens"),
    )
    args = parser.parse_args(argv)
    if args.command == "tokens":
        for index, token in enumerate(TOKENS):
            print(index, program_text((index,)))
        return 0
    if args.command == "library":
        library = Library(RECEIPT_LIBRARY)
        print(json.dumps(
            {
                "macros": len(library.definitions),
                "vocabulary_size": library.size,
                "definitions": [list(pair) for pair in library.definitions],
            },
            indent=2,
        ))
        return 0
    if args.command == "parameters":
        print(parameter_count())
        return 0
    library = Library(RECEIPT_LIBRARY)
    print(json.dumps(
        {
            "atoms": len(TOKENS),
            "macros": len(library.definitions),
            "vocabulary_size": library.size,
            "parameters": parameter_count(library.definitions),
        },
        indent=2,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
