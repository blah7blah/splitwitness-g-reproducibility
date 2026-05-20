# Data Manifest

SplitWitness-G uses public graph link-prediction benchmarks:

- `ogbl-collab` from the Open Graph Benchmark.
- `tgbl-wiki-v2` and `tgbl-review-v2` from TGB.
- `tkgl-smallpedia` and `tkgl-polecat` from TGB temporal knowledge graph files.
- `tgbl-uci` for the smaller sixth-dataset final check.

The artifact includes processed result tables and figures, not raw benchmark
redistributions. Raw benchmark files should be obtained from their official
OGB/TGB sources.

Included generated artifacts:

- Leakage audit summaries.
- Split repair and preservation diagnostics.
- Negative-set audit summaries.
- Witness-balanced separability, matching, and model-SRI summaries.
- A1-A8 ablation outputs.
- Final-check cross-vocabulary and sixth-dataset outputs.
- Main and appendix figures.

Excluded generated artifacts:

- Very large per-edge matched-negative files.
- Local cache files and Python bytecode.
- Machine-specific logs and temporary build outputs.

