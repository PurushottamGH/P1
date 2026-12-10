# Benchmark Results

All numbers in this document come from saved receipts in the original research repository. Version 2 receipts bind to commit 454fd84b0f7eb4d235f5b8742e6f8da85cde0690. Version 3 receipts bind to commit fc60c5d322e5d21d05b2434f583d3ed1d14821ee. Scaling Study receipts bind to the frozen preregistration revisions summarized in the audit document. No number below is projected or estimated.

## Version 2 Flagship Results

| Measurement | Result |
| --- | --- |
| Parameters | 441114 |
| Grammar | 35 atoms plus 16 macros, vocabulary 51 |
| Set B hindsight | 38 of 48, 79.2 percent |
| Set B untrained control | 4 of 48, 8.3 percent |
| Set B deep | 37 of 48 |
| Set B fast | 26 of 48 |
| Optimizer time | 36.9 seconds |
| Reserved memory | 0.273 GiB |
| Device | GeForce GTX 1070, FP32, no TF32 |
| Recorded tests | 105 of 105 passed |

The fast, deep, and hindsight ladder shows monotone improvement with budget: 26, then 37, then 38 tasks. The matched untrained control used the same library and the same deep budget and solved only 4 tasks, so the gain is attributable to learned ranking rather than to search alone.

## Version 2 Causal Sweep

The two seed sweep ran seeds 21 and 22 over 28 cases each: 8 fluid, 8 active, 8 hostile, and 4 unsolvable abstention cases. Solvable scoring excludes the abstention family.

| Condition | Overall | Solvable | Fluid | Active | Hostile | Abstention |
| --- | --- | --- | --- | --- | --- | --- |
| Full system | 48 of 56, 85.7 percent | 40 of 48, 83.3 percent | 16 of 16, 100 percent | 12 of 16, 75 percent | 12 of 16, 75 percent | 8 of 8, 100 percent |
| No recursion | 42 of 56, 75.0 percent | 34 of 48, 70.8 percent | 15 of 16 | 10 of 16 | 9 of 16 | 8 of 8 |
| No hindsight adaptation | 47 of 56, 83.9 percent | 39 of 48, 81.2 percent | 15 of 16 | 12 of 16 | 12 of 16 | 8 of 8 |
| No active falsification | 45 of 56, 80.4 percent | 37 of 48, 77.1 percent | 16 of 16 | 9 of 16 | 12 of 16 | 8 of 8 |
| No dark diagnosis | 39 of 56, 69.6 percent | 31 of 48, 64.6 percent | 16 of 16 | 12 of 16 | 3 of 16, 18.8 percent | 8 of 8 |
| Untrained search only | 14 of 56, 25.0 percent | 6 of 48, 12.5 percent | 3 of 16 | 3 of 16 | 0 of 16 | 8 of 8 |

Paired causal lifts for the full system are 10.71 percentage points for recursion overall, 1.79 points for hindsight adaptation overall, 18.75 points for active falsification on active tasks, and 56.25 points for dark diagnosis on hostile tasks. Permanent base drift was exactly zero in every condition.

## Version 2 Frontier Showdown

| Measurement | Result |
| --- | --- |
| Verified score | 22 of 24, 91.7 percent |
| Mean solve latency | 3066.85 milliseconds |
| Peak allocated memory | 0.039 GiB |
| Peak reserved memory | 0.061 GiB |
| Overlap with training, Set B, validation, and probe | 0 |

The public prompts and facilitator guide for this pack are reproduced in the Frontier Showdown folder of this release.

## Version 3 Results

| Measurement | Result |
| --- | --- |
| Parameters | 207518 at vocabulary 70 |
| Grammar | 58 primitives, including object and shape changing operations |
| In distribution hindsight | 36 of 48, 75.0 percent |
| In distribution untrained | 1 of 48 |
| Out of distribution hindsight | 21 of 24, 87.5 percent |
| Out of distribution untrained | 0 of 24 |
| Nested macro bits saved | 47684 total, 36442 round one and 11242 round two |
| Macros | 12 round one and 8 round two, vocabulary 78 |
| 30 by 30 forward time | 20.26 milliseconds |
| Maximum worker request | 8.41 milliseconds |
| Frontier solved | 19 of 24 |

Version 3 epistemic lifts were 25.0 percentage points for active falsification, 75.0 points for dark diagnosis on hostile tasks, 16.67 points for recursion, and zero regressions for hindsight adaptation. Abstention reached 4 of 4.

## Version 3 Grade B Caveat

Version 3 is graded B, not A. A later self audit found that the motif catalog used to build its corpus was shared with evaluation tasks at edit distance 1. Under that overlap, part of the 47684 bit saving and part of the 87.5 percent out of distribution score measure motif reuse. The numbers above are therefore reported as measured, with the caveat attached, and the Scaling Study provides the audit proof remeasurement.

## Scaling Study Headline Results

| Measurement | Result |
| --- | --- |
| Out of distribution range across attempts | 11 of 24 to 12 of 24, 45.8 to 50.0 percent |
| Out of distribution untrained | 0 of 24 in every final attempt |
| Edit distance for depth 3 to 5 in distribution | 100 percent at distance at least 2 |
| Semantic overlap | 0 across all splits |
| Synthetic perturbations | 0 |
| Sensor accuracy in strongest recorded revisions | 89.6 percent |
| Shift accuracy in strongest recorded revisions | 91.7 percent |
| Training samples across revisions | 64000 to 236000 |
| In distribution hindsight range | 21 of 48 to 26 of 48 |

The audit document gives the per revision table, including the final seed 51 receipt where only the purity bar passed. The headline claim is narrow and defensible: with every motif shortcut removed, zero shot size generalization remains clearly above the untrained control, and the residual ceiling is a search branching limit rather than a memorization artifact.
