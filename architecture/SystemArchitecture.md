# System Architecture

This document describes the released system as built. Each generation keeps the same five roles: grammar, brain, library, search, and epistemic control. A worker owns all candidate execution. A runner owns configuration, budgets, and receipts.

## Shared Design Principles

Determinism comes first. Seeds are explicit, ordering is stable, arithmetic is FP32, and timings never enter replay hashes. Candidate programs are data, never parent process code. Search budgets count expanded primitive executions, so a macro that expands to two primitives costs two tickets. Adaptation is always task local. The base model state digest is verified unchanged after every adapted retry, giving exactly zero permanent drift by construction.

Scientific claims come from matched controls. Every headline score is reported next to an untrained model with the same library and search budget, and next to ablations that remove one mechanism at a time.

## Grammar Layer

Version 2 defines 35 tokens over grids of size 4 to 6 with colors 0 to 7. Twelve operations are parameter free, covering rotation, reflection, transpose, shifts, gravity, inversion, mirror overlays, and xor overlay. Four parameterized families cover recoloring the maximum color, border filling, color masking, and ring cropping, expanded to seven argument values or two ring depths each. Program text renders a token sequence as a readable pipeline.

Version 3 defines 58 primitives over rectangular grids from 1 by 1 to 30 by 30 with colors 0 to 9. The set adds object level operations such as keeping or filling the largest or smallest objects, cropping to bounding boxes, translation of objects, gravity for objects, outline and fill operations, color swapping, padding, tiling, scaling, and gravity in four directions. Shape changing and expanding operations are tracked explicitly because they change grid geometry and therefore stress resolution invariance.

The Scaling Study reuses the Version 3 grammar unchanged. Its contribution is corpus discipline, not new primitives.

## Brain Layer

The Version 2 brain is a cross attention network with width 128 and rank 16 spatial recurrence. Source grids and target grids are encoded by separate color projections with shared coordinate features. A static target key and value stream is computed once per forward pass, and two sixteen channel attention heads attend from source cells to target cells. The rollout is supervised at ticks 1, 2, 4, and 8 with an exponential moving average teacher. The library expanded head expands the policy, remaining operations, and prefix embedding from 35 atoms to 51 actions. With 16 macros the model has 441114 parameters.

The Version 3 brain is resolution agnostic. It embeds each cell with color, a three dimensional rotary position code over row, column, and example index in the half circle range, and relative shape features. A weight tied loop runs four ticks of cross grid attention so examples in a task attend to each other. A consensus state gates later ticks. The policy head emits log probabilities over atoms plus learned macros. With a vocabulary of 70 the model has 207518 parameters.

The Scaling Study brain removes every raw or clamped grid size feature. Its summary uses only relative features such as log size ratios, same shape flags, color histogram differences, nonzero density differences, and relative object count differences. It adds a bag of remaining operations head and a progress head on the same consensus state. At seed 51 the model has 324057 parameters.

## Library Layer

Library learning is exact greedy minimum description length compression over admitted training laws only. Version 2 uses 6 bit tokens, a 5 bit library header, a 3 bit length header per law, and 12 bits per macro definition. It accepts between 12 and 16 flat macros. Tokenization minimizes token count and then token identifiers by dynamic programming, preserving every expansion exactly.

Version 3 uses 7 bit tokens and 14 bit definitions in two rounds. Round one learns up to 12 primitive bigrams. Round two learns up to 8 macros over round one atoms, producing nested macros that expand to three or four primitives. Version 3 saved 47684 bits in total, but its catalog motifs were shared with evaluation tasks at edit distance 1, which is the Grade B caveat documented in the benchmarks.

The Scaling Study learns macros organically from a uniform corpus with no motif catalog. Its final seed 51 library accepted 8 round one macros saving 637 bits and no positive round two macros, an honest zero that the audit document discusses.

## Search Layer

Search is budgeted best first beam search over expanded programs. Version 2 runs Fast at 72 primitive tickets and width 8, Deep at 384 tickets and width 12, and Deep plus Hindsight with a 128 ticket rollout, 14 adaptation updates, and a 384 ticket retry for a maximum of 896 tickets. Duplicate expanded programs are executed once and charged by expanded length.

Version 3 uses the same ladder with widths 8 and 12 and the same hindsight structure. The Scaling Study raises Deep to budget 1024 and width 20, uses a single beam parameter source for Deep, Sham, and Hindsight so no condition receives a different search geometry, and chunks worker calls so large hostile pools stay inside the request deadline.

## Epistemic Layer

The epistemic layer handles tasks that pure synthesis cannot settle. Fluid tasks test synthesis from passive examples. Active tasks allow at most two probe queries chosen where candidate programs disagree most. Hostile tasks provide three sensor channels, one of which may lie or obey a shifted rule after a split point. The dark diagnosis heads predict the lying sensor and the shift split from a frozen trunk with zero initialized output layers, trained on matched consolidation bouts. The resolver trusts the neural diagnosis, pools only honest channel pairs, and never scores channels against each other with an oracle. Unsolvable tasks require abstention, scored separately as the R4 family.

Version 2 measures this layer with a two seed by six condition causal sweep. Conditions remove recursion, hindsight adaptation, active probing, or dark training, or replace the trained model with an untrained control. Version 3 and the Scaling Study keep the same six condition logic on their own brains.

## Worker Layer

The worker is the only place candidate programs execute. Parent code sends validated grids and program identifiers over a bounded wire protocol. Inside the AppContainer, grammar code executes each primitive step and returns outputs with worker counted tickets. The parent validates every returned grid and reconciles ticket counts before trusting a result. The security sandbox document describes the boundary in detail.

## Runner Layer

Version 2 ships an inspection runner because its sealed training depended on frozen capsules and checkpoints that are not part of this clean release. It reports the receipt library, token table, and parameter count. Version 3 and Scaling Study runners execute the full pipeline from corpus generation through training, evaluation, frontier export, and fresh process replay, writing only to a caller chosen artifacts directory.

## Module Map

| Generation | Grammar | Brain | Library | Search | Epistemic | Worker | Runner |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Version 2 | dsl.py | brain.py | library.py | search.py | epistemic.py | inside dsl.py | runner.py |
| Version 3 | dsl.py | brain.py | library.py | search.py | epistemic.py | worker.py | runner.py |
| Scaling Study | version3 dsl.py | brain.py | library.py | search.py | epistemic.py | version3 worker.py | runner.py |

## Data Flow

Training flows from admitted laws to executed trajectories, to library compression, to compiled transitions, to brain training, to a frozen evaluated model. Evaluation flows from public examples to brain ranking, to beam search through the worker, to a locked program, to held out grading outside the search budget. Nothing from held out grading feeds back into ranking, library learning, or adaptation. Hindsight adaptation sees public examples only and is rolled back before the next task.
