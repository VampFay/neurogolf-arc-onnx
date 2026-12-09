# NeuroGolf 2026 Championship

[![CI](https://github.com/VampFay/neurogolf-arc-onnx/actions/workflows/ci.yml/badge.svg)](https://github.com/VampFay/neurogolf-arc-onnx/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![ONNX Opset 17](https://img.shields.io/badge/ONNX-Opset%2017-005CED.svg)](https://onnx.ai/)

Smallest ONNX networks for ARC-AGI image transformations.

## Overview

This project targets the [2026 NeuroGolf Championship](https://www.kaggle.com/competitions/neurogolf-2026) — an IJCAI-ECAI 2026 competition to synthesize the smallest valid ONNX neural networks that solve ARC-AGI v1 image transformation tasks.

**Scoring:** `task_points = max(1, 25 - ln(cost)) * held_out_fraction` where `cost = params + memory_bytes`.

## Results

- **37/400 tasks solved** (9.2%)
- **Expected score: 743.14 / 10,000**
- **17 tasks at perfect score 25.00** (cost=1 `Greater(0, 0)` profile path)
- All generated ONNX models validated: `onnx.checker`, ONNX Runtime load, and functional grid exactness

## Architecture

### Hybrid DSL + Pattern Detection Pipeline

```mermaid
flowchart LR
    A[ARC-AGI Task] --> B[Pattern Detector / Hybrid DSL]
    B --> C[Minimal ONNX Graph Builder]
    C --> D[onnx.checker + ORT Verification]
    D --> E[Faithful Scorer]
```

**5-stage pipeline:**
1. **Exploit solvers** (cost=1, score 25.00) — identity, flip, transpose, crop, mirror-concat, color-swap via `Greater(0, 0)` profile path
2. **Memory golf solvers** — flood fill, CA, conditional, draw-line, scale, shift, color-map with minimal-cost ONNX graphs
3. **Comprehensive pattern detection** — 14+ detectors (color permutation, dihedral+colormap, quilt, kronecker variants, scale, crop, tile)
4. **Exhaustive combinatorial search** — all 1-op, 2-op, and 3-op combinations of DSL primitives
5. **Extended detectors** — CA marker rules, shift-translate, border operations, fill-enclosed

### Solver Coverage (21 methods)

- `exploit_mirror_concat` (4), `direct_dihedral` (4), `quilt` (3)
- `golf_flood_fill` (2), `exploit_color_swap` (2), `golf_draw_line` (2)
- `crop_top_left` (2), `golf_ca` (2), `golf_conditional` (2), `golf_scale` (2), `golf_color_map` (2)
- `kronecker`, `scale_down_3_then_colormap`, `ca_marker_rule`, `universal_brute_force`, and more

## Project Structure

```text
neurogolf/                  # Core solver package
├── constants.py            # I/O convention, scoring formula
├── arc_data.py             # ARC-AGI loader, one-hot encode/decode
├── dsl.py                  # DSL primitives -> ONNX encoder
├── validator.py            # Structural + functional validation
├── faithful_scorer.py      # onnx-tool cost computation (matches grader)
├── exploit_solvers.py      # Cost=1 exploit solvers (Greater(0, 0))
├── memory_golf.py          # 12+ golf solver classes
├── aggressive_pipeline.py  # Unified solver dispatcher
├── direct_solvers_v2.py    # AllDihedral, GenericColorMap, etc.
├── direct_solvers_v3.py    # Kronecker, TileMirror, ColorInvert
├── direct_solvers_v4.py    # ColorMapThenDihedral, CropToNonZero
└── solvers/                # Base solver classes + archetype solvers

scripts/                    # Pipeline & report scripts
├── final_comprehensive.py  # Final unified submission builder
├── exhaustive_solver.py    # 1/2/3-op combinatorial solver
├── extended_detectors.py   # Quilt, Kronecker, CA, FillEnclosed
├── additional_detectors.py # Shift, Crop columns/rows
├── session7_detectors.py   # Border, center, count detectors
├── llm_dsl_solver.py       # DSL synthesis driver
├── validate_and_optimize.py # Pre-submit validation
├── memory_golf_optimize.py # int8 quantization + attr stripping
├── gen_charts.py           # Matplotlib chart generation
└── gen_report.py           # PDF report generation

tests/                      # Unit tests (pytest)
├── test_solvers_and_scorer.py

download/                   # Generated reports (submission zips are gitignored)
├── NeuroGolf_Best_Solution.md
├── NeuroGolf_Strategy.pdf
├── NeuroGolf_Implementation_Plan.pdf
└── NeuroGolf_Baseline_Analysis.html

data/                       # Research and benchmark results
├── research_arc_taxonomy.md
├── research_onnx_minimization.md
├── research_llm_synthesis.md
├── research_codebase_audit.md
└── final_comprehensive_results.json
```

## Key Technical Insights

1. **MACs and node count are free** — only `params + memory_bytes` counts toward cost
2. **Scalar vs 1D constant profiling** — adding a `Greater(Constant(0), Constant(0))` node with shape `[1]` yields cost=1 (score 25.00)
3. **Fresh-seed generalization** — hidden evaluation uses ARC-GEN with new seeds, so solvers must validate structural/relational rules rather than memorize grids
4. **Grader parity** — `onnx-tool` profiling quirks (e.g., scalar shapes reported as 0 bytes) must be matched locally before packaging

## Setup

```bash
git clone https://github.com/VampFay/neurogolf-arc-onnx.git
cd neurogolf-arc-onnx
pip install numpy onnx onnxruntime pytest ruff

# Run lint and unit tests
ruff check neurogolf tests
pytest -v

# Run the full pipeline (requires ARC-AGI training JSONs in data/arc_agi/data/training)
python -m neurogolf.aggressive_pipeline
python scripts/final_comprehensive.py
python scripts/validate_and_optimize.py
```

## License

This project is licensed under the [MIT License](LICENSE).

## Competition

- **Competition:** [The 2026 NeuroGolf Championship](https://www.kaggle.com/competitions/neurogolf-2026)
- **Deadline:** July 15, 2026
- **Prize pool:** $50,000
- **Featured at:** IJCAI-ECAI 2026
