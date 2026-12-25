# Paris 2024 Olympics — Analytics, ML & W&B MLOps

End-to-end Paris 2024 Olympic Summer Games analytics, machine learning, and Weights & Biases (W&B) MLOps web application built with Gradio.

## Execution Plan

- [ ] Step 1: Data Cleaning & Enrichment
- [ ] Step 2: Analysis & Reusable Visuals
- [ ] Step 3: ML Modeling, Explainability & W&B MLOps
- [ ] Step 4: Gradio App & Live Monitoring
- [ ] Step 5: Deployment, Docs & Demo Video

## Project Structure

```text
paris-2024-olympics-analytics-ai/
├── app.py                        # Gradio application entry point
├── requirements.txt              # Runtime dependencies
├── README.md                     # Project overview and plan
├── .env.example                  # W&B environment template
├── data/
│   ├── raw/                      # Kaggle raw CSVs (git-ignored)
│   ├── external/                 # Static lookup/enrichment tables
│   └── processed/                # Cleaned tables for analytics & ML
├── notebooks/                    # Exploratory analysis notebooks
├── scripts/
│   ├── download_data.py          # Download raw Kaggle dataset
│   ├── prepare_data.py           # Data preparation pipeline
│   ├── train.py                  # Model training & W&B logging
│   └── sweep.py                  # Hyperparameter sweep & promotion
└── src/
    ├── config.py                 # Paths and environment config
    ├── data/                     # Cleaning, enrichment, result unification
    ├── analytics/                # Global filters and dashboard visuals
    ├── ml/                       # Features, models, explainability, inference
    ├── mlops/                    # W&B registry and live monitoring
    └── ui/                       # Gradio theme and tab builders
```

## Quick Setup

```bash
pip install -r requirements.txt
python scripts/download_data.py
cp .env.example .env
```
