# Security Sandbox

This document describes the execution boundary for candidate programs. It is a research isolation mechanism, not a general purpose production sandbox, and it should be read with that scope in mind.

## Threat Model

The untrusted input is a candidate program: a sequence of grammar operations proposed by search during training and evaluation. Programs must never read the filesystem, open sockets, spawn processes, compile code, or mutate parent state. A compromised or buggy candidate must not affect the parent process beyond failing its own request.

## Boundary

Execution runs in a Windows AppContainer process with a zero capability security identifier and no granted capabilities. The parent launches the worker through explicit pipe inheritance and a minimal environment. The worker runtime directory is granted read and execute access only for the container identity. Before accepting work, the worker proves that it cannot read a parent only canary file and cannot connect to a parent loopback listener. Both proofs are required attestation values.

## Audit Hook Denials

Inside the worker, a Python audit hook denies four operations by raising permission errors: open, socket creation through the denied constructor path, subprocess creation, and compile. The parent requests an audit probe at startup and requires the exact denial list before trusting the worker. Version 3 records a maximum request latency of 8.41 milliseconds in its verified run, far below the 75 millisecond protocol deadline.

## Wire Protocol

Parent and worker exchange bounded JSON lines. Requests carry program identifiers and validated grids only. No paths, symbol names, host objects, or source code cross the wire. Replies carry output grids, no operation flags, and worker counted tickets. The parent revalidates every returned grid, reconciles ticket arithmetic, and closes the worker on any protocol fault, timeout, or oversized message. A dead worker is never silently restarted mid task, because that would corrupt budget accounting.

## Parent Side Guarantees

The parent process never calls grammar execution locally. Importing the grammar module is safe because execution functions raise unless they run inside the attested worker. Neural ranking happens in the parent, but ranking only reads public examples and emits scores. Held out grading happens after program lock and outside the search ledger.

## Limitations

The boundary requires Windows and CPython AppContainer APIs. It provides defense in depth for research workloads, not a guarantee against kernel exploits, side channels, or malicious native code. Candidate programs in this system are integer sequences over a fixed grammar, so the attack surface is deliberately small. Do not reuse this transport for arbitrary code execution without a separate security review.

## Release Hygiene

This release ships no weights, datasets, credentials, tokens, or local configuration. Search the tree for absolute user paths before publishing any fork. Runtime artifacts are written only to a caller chosen artifacts directory that version control ignores.
