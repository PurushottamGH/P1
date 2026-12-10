# Scaling Study Audit

The Scaling Study is the audit proof remeasurement of Version 3. It removes the motif catalog shortcut, forbids held out motifs in training, requires edit distance at least 2 on graded depths, and replaces the dark training control with strict permuted labels. This document reports every recorded revision, including failures.

## Audit Design

Training laws are uniform random programs filtered only for non degeneracy and output size at most 30. Four held out motifs are banned as contiguous subchains and occur zero times in training. In distribution evaluation uses 48 tasks at depths 2 to 5. Out of distribution evaluation uses 24 tasks at sizes 13 to 20 and depths 2 to 4. Hostile sensors are rejection sampled from distinct programs. Duplicate honest sensors and synthetic pixel perturbations are both zero by construction.

Deep, Sham, and Hindsight share one beam parameter source at budget 1024 and width 20 in the final revision. Sham is the identical rollout and retry path with zero adaptation updates. Permanent drift is exactly zero because adaptation snapshots and restores base weights.

## Revision Table

| Revision | Seed | Training samples | Parameters | In distribution hindsight | Out of distribution final | Sensor accuracy | Shift accuracy | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Attempt 1 | 21 | 79200 | 207518 | 17 of 48 | 11 of 24 | 89.6 percent | 87.5 percent | Failed score bars |
| Revision 2 | 21 | 79200 | 207518 | 22 of 48 | 12 of 24 | 89.6 percent | 87.5 percent | Failed score bars |
| Revision 3 | 31 | 64000 | 325177 | 26 of 48 | 11 of 24 | 89.6 percent | 91.7 percent | Passed in distribution bar only |
| Revision 4 | 41 | 68000 | 325177 | 17 of 48 | 7 of 24 | 89.6 percent | 91.7 percent | Failed score bars |
| Revision 5 final | 51 | 236000 | 324057 | 21 of 48 | 11 of 24 | 87.5 percent | 52.1 percent | Passed purity bar only |

Samples equal optimizer steps times batch size 40. Sensor and shift accuracies are consolidation bout accuracies for the dark trained heads. The permuted label control remained near chance in every revision, which validates that the diagnosis heads carry real signal rather than head capacity artifacts.

## Purity Findings

The final receipt reports 24 depth 3 to 5 in distribution tasks at edit distance exactly 2 and 12 at distance at least 3. Its depth 3 to 4 out of distribution stratum reports all 16 tasks at distance exactly 2. Across all splits and the frontier pack, expanded semantic overlap is zero. Held out motif occurrences in training are zero for all four banned motifs. Organic library learning accepted 8 macros saving 637 bits in round one and found no positive round two macro, for a nested count of zero.

## Final Receipt Disclosure

The seed 51 final summary is not a passed release gate. Its commit bars read as follows. The in distribution bar failed at 21 of 48 hindsight solves. The out of distribution bar failed because the depth 3 to 4 stratum solved only 4 of 16 and the 30 by 30 stress check failed. The purity and organic macro bar passed. The epistemic bar failed. The hardware and replay bar failed, including an in distribution replay hash mismatch in the fresh process check. These failures are reported here because the study preregistration is fail closed, and a measurement that hides misses would defeat its purpose.

## Interpretation

Two findings survive every revision. First, real zero shot generalization survives audit proofing: 11 of 24 to 12 of 24 out of distribution solves against zero untrained solves, at 45.8 to 50.0 percent. Second, scale alone does not remove the ceiling. Moving from 64000 training samples to 236000 samples left in distribution solves inside the 21 of 48 to 26 of 48 band, while revisions also changed search width, brain scale features, and hostile resolution. Because several variables changed between revisions, the band should not be read as a clean scaling exponent. It is evidence of a forward beam branching ceiling under this search structure, and it is the stated motivation for the future Version 4 roadmap on interactive world modeling.

## What Would Change The Conclusion

A future revision could overturn the ceiling interpretation by holding brain, search, and epistemic wiring fixed while varying only samples, or by demonstrating a deeper or value guided search that breaks the 26 of 48 in distribution level under the same edit distance gates. Until then, claims for this generation should stay at the level this audit supports.
