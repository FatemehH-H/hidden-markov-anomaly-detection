# Hidden Markov Anomaly Detection: From OC-SVM to Structured Sequence Models

![Hidden Markov Anomaly Detection](assets/banner.png)

**Introduction to Machine Learning · Sharif University of Technology · Course Project**

## Overview

This project studies whether explicitly modeling temporal and latent-state structure can improve anomaly detection in sequential data.

It begins with a **One-Class Support Vector Machine (OC-SVM)** baseline, which learns a nominal region from mostly normal training examples. It then develops a simplified **Hidden Markov Anomaly Detection (HMAD)** approach that uses hidden-state sequences and Viterbi decoding to construct sequence-aware features.

The supplied notebook includes experiments on ECG5000, controlled synthetic sequences, categorical sequence data, and synthetic multivariate wind-turbine-inspired signals.

## Methods

### OC-SVM baseline

The notebook evaluates several fixed-length representations:

- Flattened sequence values
- Global summary statistics
- Window-based summary statistics

Features are standardized using a scaler fitted on training data only. The baseline uses an RBF-kernel `OneClassSVM`.

### Simplified HMAD

The sequence-aware pipeline uses:

1. A Hidden Markov Model to represent latent states and observations.
2. Viterbi decoding to infer a likely hidden-state path.
3. A joint feature representation that combines state-transition information and state-dependent emission statistics.
4. A one-class detector to score the resulting sequence representation.

The notebook also includes a Viterbi ablation experiment to test the importance of the decoded state path.

## Main experiment — ECG5000

The prepared ECG5000 dataset contains one interpolated heartbeat per sequence.

| Split | Sequences | Details |
|---|---:|---|
| Training | 292 | Normal sequences only |
| Test | 4,500 | 2,627 normal and 1,873 anomalous |
| Sequence length | 140 | One feature per time step |

### Main test results

| Method | ROC-AUC | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| OC-SVM — flattened | **0.9840** | 0.8314 | 0.9979 | 0.9071 |
| OC-SVM — window summary | 0.9823 | 0.8319 | 0.9984 | 0.9075 |
| OC-SVM — global summary | 0.9518 | 0.8124 | 0.9274 | 0.8661 |
| HMAD with Viterbi | 0.9577 | **0.8419** | 0.9466 | 0.8912 |
| HMAD with all-one states | 0.5000 | 0.4162 | 1.0000 | 0.5878 |

On this ECG5000 experiment, the flattened OC-SVM baseline achieved the highest ROC-AUC. The HMAD model remained competitive, but did not outperform the strongest fixed-vector baseline. The all-one-state ablation reached chance-level ROC-AUC, illustrating that the inferred hidden-state structure matters to the HMAD representation.

![ECG5000 sequence examples](assets/ecg5000_sequence_examples.png)

![ECG5000 ROC comparison](assets/ecg5000_roc_comparison.png)

## Controlled synthetic sequence experiment

A separate experiment uses synthetic two-state Gaussian-HMM sequences to test whether temporal structure helps when anomalies are expressed as unusual contiguous blocks.

For the reported controlled comparison:

- 100 normal and 50 anomalous test sequences.
- Sequence length: 100.
- Anomaly block length: 20.
- HMAD with Viterbi: ROC-AUC **0.9646**.
- Same-data flattened OC-SVM: ROC-AUC 0.6286.
- HMAD with all-one states: ROC-AUC 0.5471.

This experiment demonstrates a setting in which the sequence-aware representation is substantially more informative than a flattened baseline.

![Synthetic HMM ROC comparison](assets/synthetic_hmad_roc.png)

The required Section 6 Gaussian mean-shift experiment also evaluates sensitivity to anomaly-block length. In that setup, the HMAD ROC-AUC is 0.7633 for a 5-step block, 0.9956 for a 10-step block, and 1.0000 for 20- and 40-step blocks. The flattened OC-SVM achieved 1.0000 for all four tested block lengths in that specific experiment.

![Synthetic block-length sensitivity](assets/synthetic_block_length_sensitivity.png)

## Additional experiments

### Candidate B — Bioinformatics-inspired categorical sequences

The notebook generates categorical sequences with four latent functional states and compares global composition, bigram, flattened one-hot, and categorical-HMAD representations.

| Method | ROC-AUC |
|---|---:|
| OC-SVM — global composition | 0.5671 |
| OC-SVM — bigram frequencies | 0.7251 |
| OC-SVM — flattened one-hot | 1.0000 |
| Categorical HMAD | 0.9968 |

![Categorical sequence ROC curves](assets/categorical_sequence_roc.png)

### Candidate C — Synthetic wind-turbine-inspired multivariate sequences

This bonus experiment uses three simulated sensor channels: wind speed, gearbox vibration, and gearbox temperature. It tests wind-shift, high-turbulence, and mechanical-fault anomaly patterns.

| Method | ROC-AUC |
|---|---:|
| OC-SVM — flattened | 0.8806 |
| OC-SVM — global summary | **0.9484** |
| OC-SVM — window summary | 0.9150 |
| Multivariate HMAD | 0.8723 |

The results vary by anomaly type and block length; the multivariate HMAD model is not the strongest method for every synthetic scenario.

![Wind-turbine-inspired ROC curves](assets/wind_turbine_roc_comparison.png)

![Wind-turbine-inspired block-length sensitivity](assets/wind_turbine_block_length_sensitivity.png)

## Key interpretation

The experiments support a nuanced conclusion:

- Sequence-aware modeling can be valuable when the anomaly is defined by temporal order or hidden-state transitions.
- A strong fixed-vector baseline can still outperform HMAD when the anomalous observations are already separable through their values or summary statistics.
- The usefulness of HMAD depends on the anomaly structure, the quality of the inferred hidden states, and the feature representation.

The project therefore treats OC-SVM as a meaningful baseline rather than assuming that the more complex sequence model must always win.

## Repository structure

```text
hidden-markov-anomaly-detection/
├── README.md
├── ML_Project.ipynb
├── generate_data.py
├── requirements.txt
├── ECG5000_prepared/
│   ├── ecg5000_train_normal.csv
│   ├── ecg5000_test.csv
│   ├── ecg5000_oneclass.npz
│   ├── metadata.json
│   └── raw/
│       ├── ECG5000_TRAIN.ts
│       └── ECG5000_TEST.ts
├── assets/
│   ├── banner.png
│   ├── ecg5000_sequence_examples.png
│   ├── ecg5000_roc_comparison.png
│   ├── ecg5000_viterbi_examples.png
│   ├── synthetic_hmad_roc.png
│   ├── synthetic_block_length_sensitivity.png
│   ├── categorical_sequence_roc.png
│   ├── wind_turbine_roc_comparison.png
│   └── wind_turbine_block_length_sensitivity.png
└── docs/
    ├── Report_Sections_1_to_5.pdf
    └── Report_Section_6.pdf
```

## How to run

```bash
python -m pip install -r requirements.txt
jupyter lab ML_Project.ipynb
```

The notebook expects the `ECG5000_prepared/` directory to remain beside the notebook. It writes generated charts and experiment outputs to a local `Results/` directory.

## Dataset provenance

The ECG5000 dataset description and source information are recorded in `ECG5000_prepared/metadata.json`. Dataset reference:

- [ECG5000 — Time Series Classification](https://timeseriesclassification.com/description.php?Dataset=ECG5000)

## Tools

- Python
- NumPy and pandas
- Matplotlib
- scikit-learn
- Jupyter Notebook
- OC-SVM, Hidden Markov Models, and Viterbi decoding

---

*The bundled report copy with student identifiers redacted is included under `docs/`. The multivariate wind-turbine and categorical sequence experiments are synthetic/controlled bonus experiments, not claims of deployment on operational industrial data.*
