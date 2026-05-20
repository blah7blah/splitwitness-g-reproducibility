# SplitWitness-G Anonymous Reproducibility Artifact

This artifact contains the code, processed result tables, plotting inputs,
and paper assets needed to reproduce the reported SplitWitness-G tables and
figures from public OGB/TGB benchmark data.

The artifact is organized to support double-blind review. It intentionally
does not contain author names, affiliations, or named repository metadata.

## Contents

- `scripts/`: experiment, packaging, and plotting scripts.
- `results/main_tables/`: compact tables used in the main manuscript.
- `results/appendix_tables/`: extended audit, repair, model, negative-set,
  ablation, and witness-balanced result tables.
- `results/final_witness_balanced_tables/`: final witness-balanced summary
  tables.
- `results/paper_experiments/`: compact CSV/JSON/Markdown outputs from the
  experiment runs, including ablations and final checks.
- `figures/`: main and appendix figures used by the manuscript.
- `paper/`: anonymous TeX source and bibliography snapshot.
- `data_manifest.md`: dataset and generated-artifact inventory.

Large per-edge matched-negative files are not included in this compact review
artifact because public benchmark data can be regenerated from the scripts and
because the summary tables used in the manuscript are included directly.

## Environment

The scripts use standard Python scientific packages:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Reproducing Tables and Figures

From the repository root:

```bash
python scripts/experiment_figures.py
python scripts/write_methodology_results_md.py
python scripts/write_final_results_complete.py
```

The compact tables and plots used in the manuscript are already included under
`results/` and `figures/`, so reviewers can inspect the exact artifacts without
rerunning the full pipeline.

## Full Experiment Reruns

Full reruns require downloading public OGB/TGB datasets and recomputing witness
certificates, matched negatives, strong-model summaries, and ablation outputs.
The most relevant entry points are:

```bash
python scripts/run_splitwitness.py
python scripts/experiment_witness_balanced_full.py
python scripts/experiment_learned_witness_balanced.py
python scripts/experiment_ablation_suite.py
python scripts/experiment_final_check.py
```

The learned-model runs are three-seed evaluations. Runtime depends on hardware
and whether cached public dataset files are already available.

