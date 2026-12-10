# External Comparison

This document states exactly what comparisons the saved receipts support and what they do not. No external leaderboard result is claimed in this release.

## Supported Comparisons

All supported comparisons are internal and matched. The untrained control shares the library, grammar, search budget, ordering, and grading path with the trained model, so score gaps isolate learning. Ablation conditions share tasks, probe menus, and ticket ceilings, so paired lifts isolate one mechanism at a time: recursion, hindsight adaptation, active falsification, and dark sensor diagnosis.

Version 2 supports the strongest internal claim. At the deep budget the trained model solved 37 of 48 Set B tasks where its untrained twin solved 4. In the causal sweep, removing dark diagnosis collapsed hostile accuracy from 75.0 percent to 18.8 percent while leaving fluid accuracy at 100 percent, which is the signature of a mechanism that matters exactly where it should.

Version 3 supports a size generalization comparison. The same weights solved 21 of 24 tasks at sizes 13 to 20 that never appeared in training, against zero untrained solves. The Grade B caveat applies to this comparison because motif overlap inflates it.

The Scaling Study supports the audit proof comparison. With zero motif overlap, zero semantic overlap, and edit distance at least 2 on the graded depths, trained models still solved 11 to 12 of 24 out of distribution tasks against zero untrained solves.

## Unsupported Comparisons

The receipts do not support a ranking against external program synthesis systems, large language model agents, or ARC leaderboard entries. No external system was run under this protocol, no external training compute was matched, and the Frontier Showdown pack is a local facilitator instrument rather than an external evaluation. Grid sizes, color palettes, budgets, and abstention scoring also differ from public ARC settings, so percentage points are not transferable across benchmarks.

## How To Compare Fairly

A fair external comparison would freeze this grammar, worker, budgets, and splits, then run a competing solver under identical ticket accounting and the same held out grading. The worker protocol and budget ledgers in this release are designed to make that possible. Until such a run exists, the correct citation is the internal control gaps reported in the benchmark results document.
