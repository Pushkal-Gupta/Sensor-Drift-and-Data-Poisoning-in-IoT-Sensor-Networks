# AGENTS.md

## Project

Fog-layer detection that separates benign sensor drift from adversarial data
poisoning and responds differently to each. Generation 2 (PIRCAD, `pircad/`)
compares readings against a physics model, decides the root cause, and keeps
poisoned data out of every adaptive element. That differential response is the
core idea; do not collapse it into "detect and discard".

## Setup

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

## Commands

```bash
python tests/test_pircad.py                       # fog pipeline unit tests
python tests/test_v2.py                           # journal-addition tests
(cd hardware && ./run_checks.sh)                  # needs g++ and python3
python experiments/exp1_root_cause_benchmark.py   # headline comparison (slow)
python experiments/run_all.py                     # full Gen-2 evidence suite (slow)
python experiments/run_all_v2.py                  # journal experiments 6-13 (slow)
python paper/build_manuscript.py                  # rebuild manuscript from artifacts/
```

No lint or formatter config exists in the repo.

## Layout

- `pircad/` – Generation 2 pipeline: twin, triggers, consistency, root cause, governor, fog node.
- `experiments/` – evidence suite; `_common.py` and `v2_common.py` hold seeds and shared setup.
- `tests/` – `test_pircad.py`, `test_v2.py`; one test per claimed property.
- `hardware/` – ESP32 + DHT22 firmware (`sketch.ino`, `pircad_edge.h`), C++ tests, `run_checks.sh`.
- `paper/` – manuscript builders, generated `.docx`/`.pdf`, `REVISION_NOTES.md`.
- `docs/` – architecture, prototype, patent and disclosure documents.
- Repository root – Generation 1 (FHAD) scripts, `rf_model.pkl`, CSVs. Untouched by design.

## Conventions

- Python 3.12/3.13; `from __future__ import annotations`, dataclasses, type hints, module docstrings.
- `requirements.txt` uses floors, not pins. Do not add dependencies without an issue.
- Tests are plain `test_*` functions with `assert`, runnable standalone via `_main()` or under pytest. Test names state the property being checked.
- Experiments use fixed, disjoint train and eval seeds (`TRAIN_SEEDS`, `EVAL_SEEDS`).

## Rules / don't

- Do not modify Generation 1 files at the repository root.
- Do not change anything that alters reported results (seeds, scenarios,
  thresholds, defaults such as latched quarantine) without an agreed issue.
- Do not edit anything in `paper/` without an agreed issue. Never hand-edit the
  generated `.docx` files; they come from `paper/build_manuscript.py`.
- Do not commit `artifacts/`, `figures/`, `data/external/` or hardware build outputs.
- Keep `pircad/fastforest.py` numerically identical to scikit-learn and
  `pircad/scenarios.py` defaults reproducing the original bank; both are asserted in tests.
- The edge test suite asserts a rate-matched injection is inseparable from drift
  (`docs/PROTOTYPE.md` §6). That is intended.

## Before you finish

```bash
python tests/test_pircad.py && python tests/test_v2.py
(cd hardware && ./run_checks.sh)   # if you touched hardware/ or the fog bridge
```

State in the PR whether any experiment output would change.
