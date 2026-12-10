# P1 Deterministic Neurosymbolic Cognitive Architecture

P1 is a deterministic neurosymbolic cognitive architecture for grid induction. The system learns a compact library of reusable program macros from training observations, searches over program compositions under exact execution budgets, adapts only inside a single task without changing its base weights, and diagnoses unreliable sensors before trusting them. This repository is a clean standalone release of three verified research generations. It contains no trained weights, no local checkpoints, no sealed legacy trees, and no data files beyond the documents and source code listed below.

## Overview

Every generation shares the same core loop. A typed grammar defines primitive grid operations. A neural brain ranks candidate programs from a small set of input and output examples. A minimum description length library learning stage compresses frequent primitive pairs into reusable macros. A beam search executes candidates through a zero capability worker and locks the first candidate that agrees with all public observations. Task local hindsight adaptation may retry a failed search on public examples only, with the base model restored exactly afterward.

Version 2 is the verified flagship generation. It uses 35 primitive tokens and 16 learned macros in a 441114 parameter cross attention brain. Version 3 rebuilds the system around a resolution agnostic three dimensional rotary position embedding brain with 58 primitives, object and shape changing operations, and two round nested macro learning. The Scaling Study then removes every shared motif shortcut from Version 3 and measures what generalization survives under an audit proof uniform corpus.

## Repository Layout

| Path | Contents |
| --- | --- |
| architecture | System design, evolution history, and the security sandbox |
| benchmarks | Verified results, internal comparisons, the Scaling Study audit, and the Frontier Showdown pack |
| preregistrations | Frozen release plans for Version 2, Version 3, and the Scaling Study |
| source/version2 | Version 2 grammar, brain, library, search, epistemic beam, and runner |
| source/version3 | Version 3 grammar, worker, brain, library, search, epistemic suite, and runner |
| source/scalingstudy | Scaling Study brain, library, search, epistemic suite, and runner |
| tests | Focused test suites for all three generations |

The source tree uses Python implicit namespace packages. There are no package initializer files under source or tests.

## Quick Start

Requirements are Python 3.11 or later, NumPy, and PyTorch. The AppContainer workers require Windows. The neural and library tests also run on CPU.

```powershell
pip install -r requirements.txt
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = "1"
python -B -m pytest -c pyproject.toml -q
```

The Version 2 inspection runner reports the receipt library and parameter count without any dataset or checkpoint.

```powershell
python -B -m source.version2.runner
```

When the source directory is on the Python path, the same inspection is available as the version2 runner module. The Version 3 and Scaling Study runners execute full training pipelines and write their outputs to a local artifacts folder that is excluded from version control.

## Version Summary

| Generation | Brain parameters | Grammar | Macros | Headline result |
| --- | --- | --- | --- | --- |
| Version 2 | 441114 | 35 atoms on 4 to 6 grids | 16 flat macros | 38 of 48 Set B tasks solved |
| Version 3 | 207518 | 58 primitives on 1 to 30 grids | 20 macros in two rounds | 21 of 24 out of distribution tasks solved |
| Scaling Study | 324057 at seed 51 | 58 primitives on 1 to 30 grids | 8 organic macros | 11 of 24 out of distribution tasks solved with zero motif overlap |

Version 3 carries an explicit Grade B caveat. A later self audit found that its 47684 saved bits and its 87.5 percent out of distribution score reflected shared catalog motifs at edit distance 1 from training programs. The Scaling Study exists to measure generalization after that shortcut is removed. Readers should treat Version 2 as the Grade A flagship and Version 3 as the resolution agnostic platform whose audit proof measurement is the Scaling Study.

## Verified Results

Version 2 solved 38 of 48 Set B tasks, which is 79.2 percent, against 4 of 48 or 8.3 percent for a matched untrained control with the same library. In the two seed causal sweep it solved 40 of 48 solvable tasks, which is 83.3 percent, with 100 percent on fluid tasks. Paired lifts were 18.75 percentage points for active falsification and 56.25 percentage points for the dark sensor diagnosis on hostile tasks. The Frontier Showdown result was 22 of 24 tasks. Training took 36.9 seconds on a GeForce GTX 1070 in FP32 with 0.273 GiB reserved memory. The recorded suite passed 105 of 105 tests.

Version 3 solved 36 of 48 in distribution tasks and 21 of 24 out of distribution tasks at larger sizes never seen in training. A 30 by 30 forward pass took 20.26 milliseconds and the maximum AppContainer request latency was 8.41 milliseconds. The Scaling Study, under zero motif overlap and edit distance at least 2 for depths 3 to 5, still solved 11 of 24 to 12 of 24 out of distribution tasks against 0 percent untrained. That surviving generalization, and the measured search ceiling behind it, motivates the future Version 4 roadmap in the evolution document.

Full numbers, including every ablation, are in the benchmark documents.

## Security Model

All program execution happens inside a Windows AppContainer worker with zero granted capabilities. The parent process never executes candidate programs. The worker denies file access, sockets, subprocess creation, and compilation through a Python audit hook, and it proves both denials before accepting work. See the security sandbox document in the architecture folder.

## Reproducibility Notes

Training and evaluation are seeded and use FP32 without automatic mixed precision or TF32. Search budgets count expanded primitive executions exactly, and replay hashes cover task order, expanded programs, tickets, verdicts, and configuration while excluding timings. Historical receipts were recorded against the original research repository at commits 454fd84b for Version 2 and fc60c5d3 for Version 3. This standalone release preserves the algorithms and tests those receipts measured, while omitting the checkpoints and sealed artifacts that cannot be redistributed as clean source.

## Roadmap

Version 4 is a future roadmap item, not a released result. The Scaling Study quantifies a forward beam branching ceiling that data scale alone did not remove. The roadmap therefore targets interactive world modeling with learned forward search over tool and environment actions, using the same discipline of exact budgets, task local adaptation, and hostile sensor diagnosis.

## License

MIT. See the LICENSE file.
