# Sydney Bus On-Time Performance ML

Machine learning analysis of Sydney Metropolitan Bus Service Contract on-time-running performance using Transport for NSW open data.

## Project Objective

This project investigates whether historical monthly performance and contextual information can be used to classify whether a Sydney Metropolitan bus service contract will achieve at least 95% on-time running.

## Dataset

The processed dataset contains 1,215 contract-month observations covering October 2017 to July 2026, across 22 service contracts and 18 operators.

Target:

- `1` = on-time running >= 95%
- `0` = on-time running < 95%

The current month's on-time-running percentage is not used as an input feature to avoid target leakage.

## Features

Numerical features:

- `lag_1_month`
- `lag_2_month`
- `rolling_3_month_avg`
- `month_number`
- `year`

Categorical features:

- `contract`
- `operator`

## Models

Three supervised classification models are evaluated:

- Logistic Regression
- Decision Tree
- Random Forest

A chronological train-test split is used:

- Training: October 2017 to December 2024
- Testing: January 2025 to July 2026

## Results

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 76.02% | 63.33% | 38.78% | 48.10% | 80.21% |
| Decision Tree | 83.04% | 70.00% | 71.43% | 70.71% | 83.98% |
| Random Forest | 79.53% | 70.59% | 48.98% | 57.83% | 84.89% |

The Decision Tree achieved the highest test accuracy and F1-score, while Random Forest achieved the highest ROC-AUC.

## Project Structure

```text
Sydney-Bus-On-Time-Performance-ML/
├── data/
│   └── sydney_bus_otr_ml_dataset.csv
├── figures/
├── outputs/
├── run_bus_analysis.py
├── requirements.txt
└── README.md
```

## Running the Project

Install the required Python packages:

```bash
python -m pip install -r requirements.txt
```

Run the complete analysis:

```bash
python run_bus_analysis.py
```

Generated figures are saved in `figures/` and model outputs are saved in `outputs/`.

## Data Source

Transport for NSW — Sydney Metropolitan Bus Service Contracts on-time running results.

## Academic Context

PRT565 — Machine Learning, Artificial Intelligence and Algorithms  
Charles Darwin University