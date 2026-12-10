# Version 31 Scaling Study Plan

This document summarizes the frozen Scaling Study preregistration and its recorded revisions. Seed 51 is the final revision. All acceptance bars stayed identical across revisions, and every miss was archived rather than tuned away.

## Question

Does the system retain synthesis accuracy when every motif shortcut from Version 3 is removed: uniform random laws, no motif catalog in training or standard evaluation, and evaluation programs at token edit distance at least 2 from all training laws on graded depths?

## Corpus And Splits

Training draws at least 6000 fingerprint unique uniform laws at depths 2 to 5 on sizes 4 to 12, filtered only for non degeneracy and outputs at most 30. Four held out motifs are banned as contiguous subchains and must occur zero times in training. In distribution evaluation holds 48 uniform tasks at depths 2 to 5 with all depth 3 to 5 tasks at edit distance at least 2. Out of distribution evaluation holds 24 uniform tasks at sizes 13 to 20 and depths 2 to 4 with all depth 3 to 4 tasks at edit distance at least 2. A separate 12 task held out motif split is diagnostic only. Expanded semantic overlap across all splits and the frontier pack must be zero.

## Organic Library

Library learning is exact greedy two round minimum description length with 7 bit tokens and 14 bit definitions. Round one accepts 4 to 8 macros only with positive savings. Round two accepts 0 to 8 macros only when positive savings genuinely exist. Honest zeros are reported as zeros. The final seed 51 library accepted 8 round one macros saving 637 bits and no round two macros.

## Brain And Search

The study brain removes raw and clamped grid size features entirely. Its pooled summary uses relative size ratios, same shape indicators, histogram differences, density differences, and relative object counts. It adds a bag of remaining operations head at weight 0.35 and a progress head at weight 0.25. Width is 160 with four heads of dimension 20 in the final revision, for 324057 parameters at seed 51.

Deep, Sham, and Hindsight call one beam search with one parameter source. The final revision uses budget 1024 and width 20 for every condition. Sham repeats rollout and retry with zero adaptation updates. Hindsight spends a 128 ticket rollout, 18 adaptation steps, and a 1024 retry on failed deep tasks. Permanent drift must be exactly zero.

## Epistemic Controls

Hostile sensors receive distinct inputs per channel. Both honest sensors obey one law and the liar obeys a distinct rejected sampled law, with zero duplicate honest sensors and zero synthetic pixel perturbations. The no dark control trains identical nonzero heads on permuted liar and split labels. Resolution trusts the neural diagnosis ranking, attempts at most two hypotheses, and pools honest pairs deterministically with no oracle channel scoring.

## Commit Bars

In distribution requires monotone fast, deep, and hindsight scores with hindsight at least 24 of 48 and at least 14 of 36 on the edit distance stratum, plus tight untrained ceilings. Out of distribution requires at least 12 of 24 overall and at least 6 of 16 on the edit distance stratum, plus a passing 30 by 30 stress gate. Purity requires zero motif occurrences, zero overlap, and positive organic macros. Epistemic requires at least 15 of 24 solvable with fluid, active, hostile, dark lift, and abstention sub gates. Hardware requires FP32, bounded optimizer time and memory, worker denials under deadline, and bit exact replay on both graded splits.

## Revision History

Attempt 1 at seed 21 scored 17 of 48 in distribution and 11 of 24 out of distribution. Revision 2 reached 22 of 48 and 12 of 24. Revision 3 at seed 31 reached 26 of 48 in distribution, the strongest recorded level, with sensor and shift accuracies of 89.6 percent and 91.7 percent. Revision 4 at seed 41 fell back to 17 of 48. Final Revision 5 at seed 51 trained on 236000 samples and scored 21 of 48 in distribution and 11 of 24 out of distribution, passing only the purity bar.

## Recorded Conclusion

Out of distribution generalization under audit proof conditions is real but capped: 11 of 24 to 12 of 24 against zero untrained solves. Training scale from 64000 to 236000 samples did not produce a monotone in distribution gain across revisions, which also changed search and brain wiring. The study therefore quantifies a forward beam branching ceiling and motivates the future Version 4 roadmap instead of claiming a passed gate.
