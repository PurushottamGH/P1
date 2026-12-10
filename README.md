<div align="center">

# P1 Omega

### Deterministic Neurosymbolic Cognitive Architecture for Program Synthesis and Epistemic Discovery

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch Pure FP32](https://img.shields.io/badge/PyTorch-Pure%20FP32-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Hardware GTX 1070](https://img.shields.io/badge/Trained%20On-Single%20GTX%201070-76B900?style=for-the-badge&logo=nvidia&logoColor=white)](#verified-benchmark-results)
[![Zero LLMs](https://img.shields.io/badge/Pretrained%20Weights-Zero-111827?style=for-the-badge)](#what-p1-omega-actually-does)
[![Sandbox Windows AppContainer](https://img.shields.io/badge/Sandbox-Windows%20AppContainer-0078D4?style=for-the-badge&logo=windows&logoColor=white)](#zero-trust-security-model)
[![License MIT](https://img.shields.io/badge/License-MIT-10B981?style=for-the-badge)](LICENSE)

**207K to 441K parameters** | **Zero LLMs** | **Zero Pretrained Weights** | **Zero Lookup Tables** | **Bit Exact Replay**

[Architecture](#system-architecture) • [What It Does](#what-p1-omega-actually-does) • [Benchmarks](#verified-benchmark-results) • [Self Audit](#honest-self-audit-and-scaling-boundaries) • [External Landscape](#comparison-with-related-research-systems) • [Quick Start](#quick-start) • [Roadmap](#roadmap-to-version-4)

</div>

---

## Executive Summary

**P1 Omega** is an ultra-compact, from-scratch neurosymbolic reasoning engine trained on a single consumer **NVIDIA GTX 1070** in pure **FP32** (no AMP, no TF32, no external APIs, and no pretrained foundation models). Given only a handful of input/output grid observations, P1 synthesizes executable symbolic programs under strict execution budgets, compresses recurring patterns into reusable macros via Minimum Description Length (MDL), actively probes ambiguous worlds, detects lying sensors and mid-episode rule shifts, and adapts online at test time with **0.0 permanent weight drift**.

This repository is a clean, standalone, zero-dependency-on-legacy release of three verified research generations:

| Generation | Role | Parameters | Grammar and Resolution | Headline Verified Result | Audit Status |
| :--- | :--- | :---: | :--- | :--- | :---: |
| **Version 2** (`v2.0.2`) | **Verified Flagship** | `441,114` | `35` atoms + `16` MDL macros (`4x4` to `6x6`) | **79.2%** (`38/48`) Set B vs `8.3%` untrained · **83.3%** (`40/48`) 2-seed Epistemic · **91.7%** (`22/24`) Frontier Showdown | **Grade A** |
| **Version 3** (`v3.0`) | **Resolution Agnostic Platform** | `207,518` | `58` object/shape ops + `20` nested macros (`1x1` to `30x30`) | **20.26 ms** `30x30` forward · **8.41 ms** AppContainer max · **87.5%** (`21/24`) OOD (`13x13` to `20x20`) | **Grade B** *(motif caveat disclosed)* |
| **Scaling Study** (`v3.1`) | **Audit Proof Stress Test** | `207,518` to `325,177` | `58` ops + `8` organic macros (`0` motifs, `edit >= 2` on D3 to D5) | **45.8% to 50.0%** (`11/24` to `12/24`) zero-shot OOD vs **0.0%** untrained · **89.6%** sensor / **91.7%** shift detection | **Diagnostic Study** *(ceiling quantified)* |

---

## System Architecture

P1 Omega replaces brute-force search and black-box end-to-end prediction with a closed-loop neurosymbolic pipeline where neural intuition guides exact, sandboxed symbolic verification.

```mermaid
flowchart LR
    OBS["Public Grid Observations\n(Input -> Output Pairs)"] --> EPI{"Epistemic Light\nAnomaly and Shift Head"}
    EPI -->|"Ambiguous World"| ACT["Active Falsification\nInfo-Gain Probe Selection"]
    ACT --> OBS
    EPI -->|"Hostile / Lying Sensor\nor Rule Shift"| CLEAN["Dark P1 Hypothesis\nLiar Exclusion & Split"]
    EPI -->|"Clean World"| BRAIN
    CLEAN --> BRAIN

    subgraph CORE["Looped Neural Synthesizer (Pure FP32)"]
        BRAIN["3D RoPE Looped Cross-Attention\n(Static Target K/V Cache, T Ticks)"] --> POLICY["Next-Op Policy + Value / Bag-of-Ops"]
    end

    MDL["Wake-Sleep MDL Library\n(Train-Only Macro Compression)"] --> POLICY
    POLICY --> BEAM["Exact-Budget Guided Beam Search\n(Expanded Primitive Ticket Accounting)"]
    BEAM <-->|"Zero-Capability IPC\n(< 8.5 ms max)"| WORKER["Windows AppContainer Worker\n(File, Net, Subproc, Compile Denied)"]

    BEAM -->|"Locked Exact Match"| OUT["Verified Executable Program\n(100% Public Agreement)"]
    BEAM -->|"Failed Deep Search"| TTA["Task-Local Hindsight TTA\n(Public Rollouts Only, 0.0 Base Drift)"]
    TTA -->|"Temporary Clone Retry"| BEAM
```

---

## What P1 Omega Actually Does

Instead of memorizing grid answers, P1 combines six interlocking cognitive mechanisms into one sub-500K-parameter system:

1. **Looped Spatial Cross-Attention and Half-Circle 3D RoPE**
   * **Version 2** uses weight-tied looped cross-attention with static target `(K, V)` caching outside the recursion loop (`441,114` params).
   * **Version 3 and Scaling Study** drop fixed spatial mixers completely, cutting parameters in half (`207,518` to `324,057` params) via half-circle `[0, pi]` 3D Rotary Position Embeddings so grids from `1x1` up to `30x30` (including shape-changing ops like `crop`, `pad`, `tile`, and `scale_2x`) generalize without coordinate wraparound.
2. **Wake-Sleep Minimum Description Length (MDL) Compression**
   * During offline sleep phases on the training corpus only (`0` test overlap), P1 discovers recurring primitive chains and folds them into reusable macro tokens, shrinking effective search depth while preserving honest expanded-primitive ticket accounting.
3. **Active Falsification Probing**
   * When multiple candidate programs explain all observed examples equally well, P1 does not guess blindly. It selects targeted diagnostic probes from a probe menu (under a strict 2-probe cap) to maximize expected hypothesis elimination before locking a rule.
4. **Dark P1 Adversarial Survival (Lying Sensors and Rule Shifts)**
   * Real environments are noisy and non-stationary. `EpistemicLight` relational anomaly heads are consolidated under adversarial `Dark P1` training to detect corrupted sensor channels, mid-episode rule shifts, and compound failures—plus **100% abstention** on genuinely unsolvable (`R4`) tasks.
5. **Zero-Drift Task-Local Hindsight Adaptation (TTA)**
   * If Deep beam search fails to lock a solution, P1 extracts public-only rollout trajectories on that single task, runs temporary FP32 adaptation steps on a cloned weight state, retries search, and **restores base weights with exact `0.0` permanent drift**—never touching holdout test grids.
6. **Zero-Trust Windows AppContainer Sandboxing**
   * The parent process never executes candidate programs. Every evaluation runs over IPC inside a zero-capability Windows AppContainer worker enforcing Python audit-hook denials for file I/O, sockets, subprocesses, and runtime compilation.

---

## Verified Benchmark Results

### Version 2 Flagship (`v2.0.2`, Commit `454fd84b` — Grade A)

Trained in **36.9 seconds** on a single **GTX 1070** (`0.273 GiB` peak VRAM, pure FP32, `105/105` tests passing, bit-exact replay).

```text
Set B Synthesis (N=48, Depths 2-4, Unseen Laws)
  P1 Omega v2.0.2 (441K)  [███████████████████████████████████████░] 79.2% (38/48)
  Untrained Same Library  [████░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░]  8.3% ( 4/48)

Two-Seed Epistemic Suite (N=48 Solvable, Seeds 21 & 22)
  Fluid Induction         [████████████████████████████████████████] 100.0% (16/16)
  Active Falsification    [██████████████████████████████░░░░░░░░░░]  75.0% (12/16)  [+18.75 pp causal lift]
  Hostile (Lying/Shift)   [██████████████████████████████░░░░░░░░░░]  75.0% (12/16)  [+56.25 pp Dark P1 lift]
  R4 Unsolvable Abstain   [████████████████████████████████████████] 100.0% ( 8/8 )
  Frontier Showdown Pack  [█████████████████████████████████████░░░]  91.7% (22/24)
```

| Ablation / Control Condition | Solvable Accuracy | Measured Causal Lift |
| :--- | :---: | :--- |
| `p1_omega_full` (2-seed pooled) | **83.3% (`40/48`)** | Baseline full system (`0.0` drift, `0` regressions) |
| `no_dark_p1` (clean-only control) | `64.6%` (`31/48`) | **`+56.25 pp`** on Hostile (`75.0%` vs `18.75%`) |
| `no_active_falsification` | `77.1%` (`37/48`) | **`+18.75 pp`** on Active (`75.0%` vs `56.25%`) |
| `no_recursion_shallow` | `72.9%` (`35/48`) | **`+10.71 pp`** overall multi-tick recursion lift |
| `untrained_search_only` | `8.3%` (`4/48`) | Confirms neural guidance drives synthesis, not brute force |

### Evolution Across All P1 Generations

| Dimension | Gen 1: Phase 1.6 to 1.10 | Gen 2: Phase 1.11 to 1.12 | Gen 3: Version 2 (`v2.0.2`) | Gen 4: Version 3 (`v3.0`) | Gen 5: Scaling Study (`v3.1`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Core Backbone** | Fixed pixel mixer | Static-target Cross-Attn | Cross-Attn + `EpistemicLight` | `[0, pi]` 3D RoPE Looped | Scale-Invariant 3D RoPE + Value |
| **Parameters (FP32)** | `476K to 480K` | `437K` | `441,114` | `207,518` | `207,518` to `325,177` |
| **Grid Resolution** | Fixed `4x4` to `6x6` | Fixed `4x4` to `6x6` | Fixed `4x4` to `6x6` | Variable `1x1` to `30x30` | Variable `1x1` to `30x30` |
| **DSL Primitives** | `35` flat ops | `35` flat ops | `35` ops + `16` bigrams | `58` object ops + `20` macros | `58` object ops + `8` organic |
| **In-Dist Mastery** | `45.8%` (`22/48`) | `72.9%` (`35/48`) | **`79.2%` (`38/48`)** | `75.0%` (`36/48`) *(Grade B)* | `43.8% to 54.2%` (`21` to `26/48`) |
| **Zero-Shot OOD (`13-20`)** | Unsupported | Unsupported | Unsupported | `87.5%` (`21/24`) *(Grade B)* | **`45.8% to 50.0%` (`11` to `12/24`)** |
| **Untrained OOD Control** | Unsupported | Unsupported | Unsupported | `0.0%` (`0/24`) | **`0.0% to 4.2%` (`0` to `1/24`)** |
| **30x30 Forward / Worker** | Unsupported | Unsupported | `46.93 ms` worker | **`20.26 ms` / `8.41 ms`** | **`17.42 to 22.08 ms` / `7.5 to 10.8 ms`** |

---

## Honest Self Audit and Scaling Boundaries

Good research publishes negative results and audit findings alongside headline wins.

```mermaid
flowchart TD
    V3["Version 3.0 Headline\n75% InDist | 87.5% OOD | 47,684 MDL bits"] --> AUDIT["Hostile Self-Audit\nInspect library.py & epistemic.py"]
    AUDIT --> FIND1["Finding 1: Shared 20-motif catalog\nfed both train and eval (72/72 tasks at edit dist = 1)"]
    AUDIT --> FIND2["Finding 2: Frozen zero-init no_dark_p1\ncontrol exaggerated +75 pp hostile lift"]
    FIND1 --> V31["Version 3.1 Uniform Scaling Study\n0 Motifs | 100% Edit Dist >= 2 on D3-D5 | Permuted Dark Control"]
    FIND2 --> V31
    V31 --> PROVEN["Proven Real:\n• 45.8%-50.0% Zero-Shot 13x13-20x20 OOD vs 0% Untrained\n• 89.6% Sensor / 91.7% Shift Detection vs 0%-14.6% Permuted\n• 30x30 Forward in 17.4-22.1 ms on GTX 1070"]
    V31 --> CEILING["Quantified Ceiling:\n• Scaling 64K -> 236K samples (3.5x) held InDist at 21-26/48\n• Forward-only beam cannot prune 58^5 = 656M uniform space\n• Directly motivates Version 4 World-Model + Search Pivot"]
```

* **Why Version 2 (`v2.0.2`) is the Grade-A Flagship:** Trained on a strictly uniform 35-primitive space with natural bigram collisions (`4,212` bits saved), non-degenerate clean-vs-dark controls, 2-seed causal ablations, and `105/105` passing tests.
* **What Version 3.1 Proved Across Seeds 21, 31, 41, and 51:** Even after stripping every motif shortcut and enforcing `min_edit_distance >= 2` on all Depth 3 to 5 tasks, the tiny `[0, pi]` 3D RoPE brain still generalized zero-shot to unseen `13x13` to `20x20` grids at **45.8% to 50.0%** (`11/24` to `12/24`) against **0.0%** untrained—while proving that forward-only beam search over a uniform `58^5` space hits a structural search ceiling that more training epochs alone cannot break.

Full per-seed tables, Wilson 95% confidence intervals, and exact audit receipts live in [`benchmarks/ScalingStudyAudit.md`](benchmarks/ScalingStudyAudit.md).

---

## Comparison With Related Research Systems

P1 Omega is evaluated on closed synthetic neurosymbolic DSLs—**not** open-world ARC-AGI-2 or ARC-AGI-3 public scores. The table below positions P1 honestly against verified 2026 research milestones:

| System | Active Parameters | Training / Compute | Benchmark Scope | Key Distinction |
| :--- | :---: | :--- | :--- | :--- |
| **P1 Omega v2.0.2 / v3.1** | **`207K to 441K`** | Single GTX 1070 (`37 s` to `334 s`, FP32) | Closed 35/58-op DSL + Epistemic Active/Hostile | Full-loop epistemic autonomy (MDL + Active + Dark P1 + AppContainer) with zero LLMs or lookup tables |
| **CompressARC** | `76K` | Per-puzzle test-time optimization | Public ARC-AGI-1 (`20%`) | Extreme parameter compactness via compression; no active probing or hostile-sensor defense |
| **Looped mdlARC** *(2026)* | `1.05M` / `19M` / `100M` | Multi-GPU looped 3D-RoPE training | ARC-AGI-1 (`49.0%` / `70.25%`) · ARC-AGI-2 (`38.6%`) | Validates tiny looped 3D-RoPE scaling on open-world static ARC grids |
| **TRM / HRM** | `7M` / `27M` *(+`~440M–565M` puzzle tables)* | Multi-GPU supervised + test-time | Public ARC-AGI-1 / ARC-AGI-2 | Recursive latent reasoning, heavily reliant on large per-puzzle embedding tables |
| **Fields Model / Tufa Labs** *(2026)* | Frontier / Multi-model ensembles | High-compute offline & agentic | ARC-AGI-2 (`91.25%` / `90.00%`) · ARC-AGI-3 (`71.16%` / `72.56%`) | Current state of the art on open-world static ARC-AGI-2 and interactive ARC-AGI-3 |

See [`benchmarks/ExternalComparison.md`](benchmarks/ExternalComparison.md) for full methodology notes and citations.

---

## Zero-Trust Security Model

Every candidate program synthesized by P1 is treated as untrusted code and executed strictly inside an isolated **Windows AppContainer** worker process with zero granted capabilities:

* **Process Isolation:** The parent orchestrator never executes DSL programs in-process.
* **Verified Audit-Hook Denials:** Before accepting any synthesis batch, the worker attests active denials for `open` (parent filesystem access), `socket.__new__` (loopback/network), `subprocess.Popen`, and `compile`.
* **Bounded Latency:** Chunked IPC keeps worst-case worker round-trips at **`8.41 ms`** in Version 3 (`< 75 ms` hard ceiling) while counting exact expanded primitive executions.

Details are documented in [`architecture/SecuritySandbox.md`](architecture/SecuritySandbox.md).

---

## Repository Layout

This repository uses **Python PEP 420 implicit namespace packages** (no `__init__.py` clutter) and clean alphanumeric naming throughout:

```text
P1/
├── README.md
├── LICENSE
├── pyproject.toml
├── requirements.txt
├── architecture/
│   ├── SystemArchitecture.md       # Looped cross-attn, 3D RoPE, MDL, EpistemicLight
│   ├── EvolutionHistory.md         # Phase 1.6 through Version 3.1 Scaling Study
│   └── SecuritySandbox.md          # Windows AppContainer & audit-hook attestations
├── benchmarks/
│   ├── BenchmarkResults.md         # Complete Version 2, Version 3, and Scaling Study tables
│   ├── ExternalComparison.md       # Candid 2026 research landscape comparison
│   ├── ScalingStudyAudit.md        # Hostile self-audit & uniform edit-distance >= 2 findings
│   └── FrontierShowdown/
│       ├── PublicPrompts.md        # 24-task blind Active/Hostile/Fluid exam (v2.0.2: 22/24)
│       └── FacilitatorGuide.md     # Exact oracle & grading protocol for LLM head-to-heads
├── preregistrations/
│   ├── Version2ReleasePlan.md      # Frozen Grade-A release criteria
│   ├── Version3ReleasePlan.md      # Resolution-agnostic 3D RoPE plan
│   └── Version31ScalingStudyPlan.md# Uniform-corpus fail-closed scaling protocol
├── source/
│   ├── version2/                   # Flagship 441K system (dsl, brain, library, search, epistemic, runner)
│   ├── version3/                   # 207.5K 3D RoPE 58-op platform + AppContainer worker
│   └── scalingstudy/               # Audit-proof uniform-corpus & permuted-control study
└── tests/
    ├── testversion2.py             # Version 2 DSL, MDL, EpistemicLight, and search tests
    ├── testversion3.py             # Version 3 58-op DSL, 30x30 forward, and AppContainer denials
    └── testscalingstudy.py         # Edit-distance >= 2, scale-invariance, and zero-oracle tests
```

---

## Quick Start

### Requirements
* **Python 3.11+**, **PyTorch**, **NumPy**, and **Pytest**
* **Windows** is required for live AppContainer sandbox worker tests; neural, library, and search unit tests also run on CPU.

### Install and Verify All 33 Standalone Tests

```powershell
pip install -r requirements.txt
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = "1"
python -B -m pytest -c pyproject.toml -q
```

### Inspect the Flagship Version 2 Architecture (Zero Checkpoints Required)

```powershell
python -B -m source.version2.runner
```

<details>
<summary><strong>Reproducibility and Historical Receipt Hashes</strong></summary>

* All training and evaluation loops run in deterministic **pure FP32** (`AMP=False`, `TF32=False`) with exact expanded-primitive ticket accounting.
* Replay hashes (`replay_sha256`) cover task ordering, expanded programs, tickets, verdicts, and configuration while excluding wall-clock timings.
* Historical signed receipts were recorded against the research repository at commits `454fd84b` (Version 2 Grade-A Flagship) and `fc60c5d3` (Version 3 Platform). Trained `.pt` checkpoints and raw `.omega_artifacts` dumps are intentionally excluded from this clean source release.

</details>

---

## Roadmap to Version 4

The Scaling Study proved that forward-only beam search over a fixed 58-primitive table hits a hard branching ceiling—and that **interactive, unknown-rule environments** are where P1's epistemic stack delivers the highest leverage.

**Immediate Next Steps:**
1. **Blind Frontier Showdown Benchmark:** Evaluate frontier LLMs head-to-head against P1 Version 2's locked **22/24 (91.7%)** score using [`benchmarks/FrontierShowdown/PublicPrompts.md`](benchmarks/FrontierShowdown/PublicPrompts.md) and [`FacilitatorGuide.md`](benchmarks/FrontierShowdown/FacilitatorGuide.md).
2. **Version 4 Interactive World Modeling (ARC-AGI-3):** Carry forward P1's `[0, pi]` 3D RoPE looped spatial backbone, active information-gain probing, `EpistemicLight` rule-shift detection, and zero-trust sandboxed execution—replacing fixed-DSL forward beam search with **executable state-transition world-model synthesis and model-based search** on real interactive ARC-AGI-3 environments.

---

## License

Released under the [MIT License](LICENSE).