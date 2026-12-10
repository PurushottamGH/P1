# Version 2 Release Plan

This document summarizes the frozen Version 2 plan and its verified outcome. The full historical preregistration binds to commit 454fd84b0f7eb4d235f5b8742e6f8da85cde0690.

## Hypothesis

A compact learned macro library plus progressively larger inference budgets clears the frozen Set B gate, while a fresh untrained model with the same expanded library at the matched deep budget stays below fixed ceilings. Claims concern this repeatedly used Set B ruler and the fixed configuration.

## Frozen Splits And Boundaries

Set B contains 48 tasks at depths 2, 3, and 4 with 16 tasks each. Validation contributes 24 scored final transitions. A separate 64 task probe set is reserved. Training admission may read frozen fingerprints only for rejection. Sleep and offline fitting receive admitted training laws and trajectories only. Held out tasks, labels, and keys become available only at inference under the hindsight rules, or at assessment for the scored validation rows.

Expanded semantic fingerprints are computed on fully expanded primitive programs. Any collision between training material and held out reservations invalidates the run before scoring.

## Library Objective

The dictionary cost is L equals 5 plus 3N plus 12 times M plus 6 times total tokenized length, where N is the number of training laws and M is the number of macros. Tokens cost 6 bits, each macro definition costs 12 bits for its ordered primitive pair, and tokenization minimizes token count then token identifiers by dynamic programming. Learning starts empty, repeatedly adds the pair with the largest positive gain, breaks ties by ascending atom identifiers, and stops at 16 macros or when no gain is positive. Acceptance requires 12 to 16 macros with positive total gain.

## Training Configuration

The brain is width 128 with rank 16 spatial recurrence, two 16 channel attention heads, and a 160 unit GELU channel mix. Target keys and values are computed once per forward pass. Training uses 8000 laws, 1400 steps, batch 64, learning rate 0.0022, FP32, and an exponential moving average teacher. Expected parameters are 436602 plus 282 per macro, giving 441114 at 16 macros. Per seed limits are 45 seconds optimizer time and under 0.40 GiB training memory.

## Search Ladder

Fast spends exactly 72 primitive tickets at width 8. Deep spends exactly 384 tickets at width 12. Hindsight starts from the deep prefix, spends a 128 ticket rollout on public grids, applies 14 FP32 adaptation updates to eligible executed transitions, and retries with 384 tickets, for a 896 ticket maximum. A sham condition repeats rollout and retry with zero updates. Base weights are snapshotted and restored, with permanent drift required to be exactly zero.

## Gate

The gate requires fast at most deep at most hindsight, hindsight above fast, hindsight at least 36 of 48, untrained below 20 percent overall and below 5 percent on depths 3 and 4, zero semantic overlap, FP32 global memory under 0.60 GiB, and bit exact fresh process replay.

## Causal Sweep

After the gate, seeds 21 and 22 run 28 cases each across six conditions: full, no recursion, no hindsight, no active falsification, no dark diagnosis, and untrained search only. A 24 task Frontier Showdown is then exported from verified full condition rows with proven disjointness.

## Verified Outcome

Hindsight solved 38 of 48 Set B tasks against 4 of 48 untrained. The pooled sweep solved 40 of 48 solvable tasks with 100 percent fluid accuracy and 100 percent abstention. Paired lifts were 10.71 points for recursion, 18.75 points for active falsification, and 56.25 points for dark diagnosis. Frontier score was 22 of 24. Optimizer time was 36.9 seconds with 0.273 GiB reserved memory on a GeForce GTX 1070.
