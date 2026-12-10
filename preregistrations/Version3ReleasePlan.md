# Version 3 Release Plan

This document summarizes the frozen Version 3 plan and its verified outcome with the Grade B caveat attached. The full historical preregistration binds to commit fc60c5d322e5d21d05b2434f583d3ed1d14821ee.

## Frozen Configuration

The brain uses width 128, four heads of dimension 16, a 256 unit feed forward network, batch 40, 1980 updates, and four ticks, for 79200 training samples. At vocabulary 70 the model has 207518 parameters. Arithmetic is pure FP32 with efficient attention on CUDA and no TF32. A zero data timing spike on a GeForce GTX 1070 froze this configuration before any training data was drawn.

## Grammar And Corpus

The grammar contains exactly 58 deterministic primitives over rectangular grids from 1 by 1 to 30 by 30 with integer colors 0 to 9. Operations include layout transforms, shifts, gravity, color operations, object extraction and recoloring, padding, tiling, and scaling. Training admits at least 6000 fingerprint unique laws at depths 2 to 5 on sizes 4 to 12. In distribution evaluation holds 48 tasks at depths 2 to 5. Out of distribution evaluation holds 24 tasks at unseen sizes 13 to 20 and depths 2 to 4. The epistemic suite holds 28 tasks: 8 fluid, 8 active, 8 hostile, and 4 abstention.

## Nested Library

Description length uses 7 bit tokens, a 3 bit length header per law, and 14 bits per two token definition. Round one accepts 8 to 12 primitive bigram macros with positive savings. Round two accepts 4 to 8 macros over round one atoms expanding to three or four primitives, with at least one verified nested macro. Tokenization minimizes token count then identifiers, and only strictly positive gains are accepted.

## Search And Replay

Fast spends 72 tickets at width 8. Deep spends 384 at width 12. Hindsight adds a 128 ticket rollout, 14 updates, and a 384 retry on failed deep tasks only. Programs lock at first public consistency. Replay hashes cover ordered tasks, expanded programs, cells, tickets, verdicts, and configuration and library hashes, excluding timings. The 30 by 30 stress gate requires a forward pass that also executes validly in the worker, under 1.50 GiB and under 100 milliseconds.

## Epistemic Suite

Relational sensor and shift heads are zero initialized GELU networks on a frozen trunk. Dark and clean consolidation each receive 48 live bouts and 120 replay updates with matched seeds and batch size. Active tasks expose a nine grid probe menu with a two query cap. Six paired conditions isolate recursion, hindsight, active probing, dark training, and the untrained control.

## Release Bars

In distribution hindsight must reach at least 36 of 48 with the untrained control at most 7 of 48. Out of distribution must reach at least 12 of 24 with at most 3 untrained solves and a passing stress gate. Nested macro ranges and zero fingerprint overlap must hold. The epistemic bar requires at least 18 of 24 solvable, at least 7 of 8 fluid, positive active and dark lifts, and 4 of 4 abstention. Hardware requires FP32 optimizer time at most 120 seconds, peaks under 1.50 GiB, worker requests under 75 milliseconds, and bit exact replay.

## Verified Outcome

Hindsight solved 36 of 48 in distribution tasks and 21 of 24 out of distribution tasks. Untrained solved 1 in distribution task and zero out of distribution tasks. Round one saved 36442 bits and round two saved 11242 bits for 47684 total. The 30 by 30 forward took 20.26 milliseconds and the maximum worker request was 8.41 milliseconds. Epistemic lifts were 25 points active, 75 points dark, and 16.67 points recursion, with 4 of 4 abstention. Frontier solved 19 of 24.

## Grade B Caveat

A later self audit found shared catalog motifs between training and evaluation at edit distance 1. The measured bits saved and out of distribution score therefore overstate pure generalization. Version 3 is released here as the resolution agnostic platform with this caveat stated wherever its headline numbers appear. The Scaling Study plan governs the audit proof remeasurement.
