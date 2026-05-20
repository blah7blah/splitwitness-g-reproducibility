# SplitWitness-G Final_check

This document reports the final portability and sixth-dataset checks. The cross-vocabulary transfer check trains a witness-only logistic classifier on one dataset and applies it directly to the candidate examples from every other dataset without refitting.

## Output Files

- `paper_experiments/final_check/cross_vocabulary_transfer.csv`
- `paper_experiments/final_check/cross_vocabulary_coefficients.csv`
- `paper_experiments/final_check/cross_vocabulary_matrix_official.csv`
- `paper_experiments/final_check/cross_vocabulary_matrix_witness_balanced.csv`
- `paper_experiments/final_check/cross_vocabulary_summary.csv`
- `paper_experiments/final_check/sixth_method1_summary.csv`
- `paper_experiments/final_check/sixth_method2_status.csv`
- `paper_experiments/final_check/sixth_method2_separability.csv`
- `paper_experiments/final_check/sixth_method2_balance.csv`
- `paper_experiments/final_check/sixth_method2_matching.csv`
- `paper_experiments/final_check/sixth_method2_sri.csv`

## Option A: Cross-Vocabulary Transfer

Across the `20` off-diagonal source-target pairs, `8` have official ROC-AUC >= 0.70. The mean off-diagonal official-to-witness-balanced AUC drop is `0.0496`.

### Official Transfer AUC Matrix

| Source dataset | ogbl-collab | tgbl-review-v2 | tgbl-wiki-v2 | tkgl-polecat | tkgl-smallpedia |
| --- | --- | --- | --- | --- | --- |
| ogbl-collab | 0.9271 | 0.1779 | 0.6136 | 0.5508 | 0.4722 |
| tgbl-review-v2 | 0.7761 | 0.9905 | 0.8168 | 0.4957 | 0.4919 |
| tgbl-wiki-v2 | 0.5013 | 0.8211 | 0.9615 | 0.5107 | 0.6068 |
| tkgl-polecat | 0.8065 | 0.9369 | 0.8893 | 0.8733 | 0.5335 |
| tkgl-smallpedia | 0.5419 | 0.2407 | 0.9318 | 0.7486 | 0.5912 |

### Witness-Balanced Transfer AUC Matrix

| Source dataset | ogbl-collab | tgbl-review-v2 | tgbl-wiki-v2 | tkgl-polecat | tkgl-smallpedia |
| --- | --- | --- | --- | --- | --- |
| ogbl-collab | 0.6156 | 0.5218 | 0.7128 | 0.3887 | 0.4499 |
| tgbl-review-v2 | 0.3926 | 0.5047 | 0.3507 | 0.4848 | 0.4787 |
| tgbl-wiki-v2 | 0.6924 | 0.4750 | 0.8705 | 0.7047 | 0.6013 |
| tkgl-polecat | 0.6779 | 0.5252 | 0.7580 | 0.7018 | 0.5379 |
| tkgl-smallpedia | 0.5786 | 0.4898 | 0.8753 | 0.7747 | 0.6053 |

### Transfer Summary

| Dataset role | Dataset | Mean official transfer AUC excl. self | Min official transfer AUC excl. self | Pairs >=0.70 official AUC excl. self | Mean WB transfer AUC excl. self | Mean official-to-WB AUC drop excl. self |
| --- | --- | --- | --- | --- | --- | --- |
| source | ogbl-collab | 0.4536 | 0.1779 | 0 | 0.5183 | -0.0647 |
| source | tgbl-wiki-v2 | 0.6100 | 0.5013 | 1 | 0.6184 | -0.0084 |
| source | tgbl-review-v2 | 0.6451 | 0.4919 | 2 | 0.4267 | 0.2184 |
| source | tkgl-smallpedia | 0.6157 | 0.2407 | 2 | 0.6796 | -0.0639 |
| source | tkgl-polecat | 0.7915 | 0.5335 | 3 | 0.6248 | 0.1668 |
| target | ogbl-collab | 0.6564 | 0.5013 | 2 | 0.5854 | 0.0711 |
| target | tgbl-wiki-v2 | 0.8129 | 0.6136 | 3 | 0.6742 | 0.1386 |
| target | tgbl-review-v2 | 0.5441 | 0.1779 | 2 | 0.5030 | 0.0412 |
| target | tkgl-smallpedia | 0.5261 | 0.4722 | 0 | 0.5170 | 0.0091 |
| target | tkgl-polecat | 0.5764 | 0.4957 | 1 | 0.5883 | -0.0118 |

### Strongest Source Coefficients

| Source dataset | Feature | Coefficient | Abs coefficient | Source scaler mean | Source scaler scale |
| --- | --- | --- | --- | --- | --- |
| ogbl-collab | composition | 2.247333 | 2.247333 | 0.170099 | 0.375719 |
| ogbl-collab | duplicate | 1.729427 | 1.729427 | 0.183103 | 0.386751 |
| ogbl-collab | recurrence | 1.729427 | 1.729427 | 0.183103 | 0.386751 |
| ogbl-collab | src_degree_log | 1.552434 | 1.552434 | 2.041908 | 1.521963 |
| tgbl-review-v2 | temporal_recency | -23.038002 | 23.038002 | 0.015293 | 0.018617 |
| tgbl-review-v2 | src_degree_log | 9.070264 | 9.070264 | 1.669214 | 1.111066 |
| tgbl-review-v2 | duplicate | -3.381255 | 3.381255 | 0.403490 | 0.490597 |
| tgbl-review-v2 | recurrence | -3.381255 | 3.381255 | 0.403490 | 0.490597 |
| tgbl-wiki-v2 | temporal_recency | -7.816146 | 7.816146 | 0.015336 | 0.023101 |
| tgbl-wiki-v2 | duplicate | 2.321524 | 2.321524 | 0.609394 | 0.487886 |
| tgbl-wiki-v2 | recurrence | 2.321524 | 2.321524 | 0.609394 | 0.487886 |
| tgbl-wiki-v2 | dst_degree_log | -0.676681 | 0.676681 | 4.184538 | 1.497032 |
| tkgl-polecat | recurrence | 1.929778 | 1.929778 | 0.204327 | 0.403209 |
| tkgl-polecat | inverse | 1.929778 | 1.929778 | 0.204327 | 0.403209 |
| tkgl-polecat | temporal_recency | -1.281145 | 1.281145 | 0.000051 | 0.001396 |
| tkgl-polecat | dst_degree_log | 0.944772 | 0.944772 | 3.301248 | 3.228001 |
| tkgl-smallpedia | recurrence | 0.920821 | 0.920821 | 0.065036 | 0.246589 |
| tkgl-smallpedia | inverse | 0.920821 | 0.920821 | 0.065036 | 0.246589 |
| tkgl-smallpedia | duplicate | 0.832211 | 0.832211 | 0.063510 | 0.243877 |
| tkgl-smallpedia | temporal_recency | -0.514446 | 0.514446 | 0.000038 | 0.002802 |

Interpretation: the witness vocabulary is partially portable. Cross-dataset AUC remains high for several targets, especially when the target's official labels are separated by degree, popularity, or temporal-recency channels learned elsewhere. Witness-balanced evaluation usually lowers transfer AUC, which indicates that balancing removes part of the portable shortcut signal. Low-transfer pairs remain informative because they show domain-specific witness semantics rather than a universal shortcut classifier.

## Option B: Sixth Dataset Check

The sixth-dataset path records Method 1 and Method 2 results for `tgbl-uci` when the corresponding artifacts are available.

### Method 1 Audit Summary

| Dataset | Status | Test edges | Certified leakage % | Mean leak score | Duplicate % | Inverse % | Composition % | Recurrence % | Popularity % | Repair matched | Repair unmatched |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tgbl-uci | ok | 8976 | 17.9033 | 0.1362 | 10.7620 | 0.0000 | 0.0000 | 0.0000 | 9.5811 | 814 | 152 |

### Method 2 Status

| Dataset | Status | Note |
| --- | --- | --- |
| tgbl-uci | ok | Method 2 completed. |

### Method 2 Separability

| Dataset | Eval set | Feature set | Examples | ROC-AUC | PR-AUC | Balanced accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| tgbl-uci | degree_balanced | all_witness | 17952 | 0.5776 | 0.6067 | 0.5485 |
| tgbl-uci | official | all_witness | 17952 | 0.8980 | 0.9136 | 0.7635 |
| tgbl-uci | popularity_only | all_witness | 17952 | 0.5779 | 0.6068 | 0.5498 |
| tgbl-uci | random | all_witness | 17952 | 0.6013 | 0.6703 | 0.6107 |
| tgbl-uci | recurrence_only | all_witness | 17952 | 0.6004 | 0.6669 | 0.6120 |
| tgbl-uci | witness_balanced | all_witness | 17952 | 0.5768 | 0.6064 | 0.5496 |

### Method 2 Balance Diagnostics

| Dataset | Eval set | Coverage % | Max SMD | Mean SMD | Witness-only AUC | Relation JS | Timestamp KS | Src-degree KS | Dst-degree KS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tgbl-uci | degree_balanced | 100.0000 | 0.4911 | 0.1115 | 0.5776 | 0.0000 | 0.0000 | 0.0000 | 0.0296 |
| tgbl-uci | official | 100.0000 | 1.9259 | 0.6167 | 0.8980 | 0.0000 | 0.0000 | 0.0000 | 0.2377 |
| tgbl-uci | popularity_only | 100.0000 | 0.4911 | 0.1120 | 0.5779 | 0.0000 | 0.0000 | 0.0000 | 0.0299 |
| tgbl-uci | random | 100.0000 | 0.4911 | 0.1767 | 0.6013 | 0.0000 | 0.0000 | 0.0000 | 0.2107 |
| tgbl-uci | recurrence_only | 100.0000 | 0.4911 | 0.1801 | 0.6004 | 0.0000 | 0.0000 | 0.0000 | 0.2143 |
| tgbl-uci | witness_balanced | 100.0000 | 0.4911 | 0.1128 | 0.5768 | 0.0000 | 0.0000 | 0.0000 | 0.0300 |

### Method 2 Pairwise SRI Diagnostics

| Dataset | Model | Eval set | Pairwise accuracy | Pairwise MRR | Eval edges | Official pairwise accuracy | Official pairwise MRR | SRI accuracy | SRI MRR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tgbl-uci | EdgeBank | degree_balanced | 0.5538 | 0.7025 | 8976 | 0.2288 | 0.5765 | -0.3250 | -0.1261 |
| tgbl-uci | DegreePop | degree_balanced | 0.4989 | 0.7006 | 8976 | 0.3691 | 0.6817 | -0.1298 | -0.0189 |
| tgbl-uci | AllWitnessLinear | degree_balanced | 0.5455 | 0.7266 | 8976 | 0.2879 | 0.6415 | -0.2576 | -0.0852 |
| tgbl-uci | EdgeBank | official | 0.2288 | 0.5765 | 8976 | 0.2288 | 0.5765 | 0.0000 | 0.0000 |
| tgbl-uci | DegreePop | official | 0.3691 | 0.6817 | 8976 | 0.3691 | 0.6817 | 0.0000 | 0.0000 |
| tgbl-uci | AllWitnessLinear | official | 0.2879 | 0.6415 | 8976 | 0.2879 | 0.6415 | 0.0000 | 0.0000 |
| tgbl-uci | EdgeBank | popularity_only | 0.5538 | 0.7025 | 8976 | 0.2288 | 0.5765 | -0.3250 | -0.1261 |
| tgbl-uci | DegreePop | popularity_only | 0.4987 | 0.7004 | 8976 | 0.3691 | 0.6817 | -0.1296 | -0.0188 |
| tgbl-uci | AllWitnessLinear | popularity_only | 0.5452 | 0.7265 | 8976 | 0.2879 | 0.6415 | -0.2574 | -0.0850 |
| tgbl-uci | EdgeBank | random | 0.5538 | 0.7025 | 8976 | 0.2288 | 0.5765 | -0.3250 | -0.1261 |
| tgbl-uci | DegreePop | random | 0.5687 | 0.7776 | 8976 | 0.3691 | 0.6817 | -0.1996 | -0.0959 |
| tgbl-uci | AllWitnessLinear | random | 0.5833 | 0.7849 | 8976 | 0.2879 | 0.6415 | -0.2954 | -0.1435 |
| tgbl-uci | EdgeBank | recurrence_only | 0.5538 | 0.7025 | 8976 | 0.2288 | 0.5765 | -0.3250 | -0.1261 |
| tgbl-uci | DegreePop | recurrence_only | 0.5746 | 0.7801 | 8976 | 0.3691 | 0.6817 | -0.2055 | -0.0984 |
| tgbl-uci | AllWitnessLinear | recurrence_only | 0.5883 | 0.7871 | 8976 | 0.2879 | 0.6415 | -0.3005 | -0.1456 |
| tgbl-uci | EdgeBank | witness_balanced | 0.5538 | 0.7025 | 8976 | 0.2288 | 0.5765 | -0.3250 | -0.1261 |
| tgbl-uci | DegreePop | witness_balanced | 0.4991 | 0.7006 | 8976 | 0.3691 | 0.6817 | -0.1300 | -0.0189 |
| tgbl-uci | AllWitnessLinear | witness_balanced | 0.5453 | 0.7265 | 8976 | 0.2879 | 0.6415 | -0.2575 | -0.0850 |

Interpretation: Method 1 and Method 2 are evaluated separately. Method 1 summarizes positive-side certificates and repair feasibility. Method 2 summarizes positive-negative shortcut separability and witness-balanced matching behavior.
