# Drug Response ML Platform

Comprehensive machine learning workspace for drug response analysis using an interactive Streamlit application, with an additional Dash-based dashboard file.

## Table of Contents

1. Project Overview
2. Repository Structure
3. Application Entry Points
4. Streamlit App Workflow
5. Data Requirements and Preprocessing Logic
6. Models and Evaluation
7. Exported Outputs
8. Installation and Run Guide
9. Configuration Notes
10. Dependency Notes
11. Troubleshooting
12. License

## Project Overview

This project focuses on an end-to-end ML workflow for tabular drug-response datasets:

- data loading and cleaning
- optional chemical fingerprint generation from SMILES
- dimensionality reduction and clustering
- supervised model training (classification/regression)
- analytics visualizations and model explainability views
- artifact export (cleaned CSV, prediction CSV, PDF summary)

The primary app is implemented in drug_response_app.py.

## Repository Structure

```text
.
|- .streamlit/
|  |- config.toml
|- .venv/
|- INPUT/
|- app.py
|- drug_response_app.py
|- requirements.txt
|- README.md
```

Notes:

- drug_response_app.py is the main Streamlit app used for the full workflow.
- app.py is a separate Dash-based dashboard and is not launched by the Streamlit command.
- INPUT/ can be used to store raw input CSV files.

## Application Entry Points

### 1. Streamlit (recommended)

Command:

```bash
python -m streamlit run drug_response_app.py
```

Default URL: http://localhost:8501

### 2. Dash (alternate dashboard)

Command:

```bash
python app.py
```

Default URL: http://127.0.0.1:8050

Important: Dash-specific packages are not included in requirements.txt by default. Install them manually if you plan to run app.py.

## Streamlit App Workflow

The Streamlit app contains five pages.

### 1) Data Center

Purpose: upload, inspect, and preprocess data.

Key UI/actions:

- upload CSV dataset
- load demo dataset (300 samples)
- preview first rows and basic dataset stats
- choose target column and task type (Regression or Classification)
- choose optional SMILES column
- preprocessing options:
	- missing value strategy: mean, median, or drop rows
	- categorical feature encoding with LabelEncoder
	- SMILES to Morgan fingerprints (if RDKit is available)
- feature standardization using StandardScaler
- save processed artifacts in session state
- download cleaned_dataset.csv

### 2) Exploratory Lab

Purpose: dimensionality reduction and unsupervised pattern discovery.

Key UI/actions:

- PCA component selection (2 to min(10, number_of_features))
- explained variance and cumulative variance visualization
- PCA 2D and 3D scatter plots
- clustering on PCA components:
	- K-Means with k selection and silhouette score
	- DBSCAN with epsilon and min_samples controls

### 3) Model Arena

Purpose: train, tune, compare, and test predictive models.

Key UI/actions:

- train/test split control (10% to 40% test size)
- model options by task:
	- Regression: Linear Regression
	- Classification: Logistic Regression, SVM, Decision Tree
- hyperparameter controls:
	- Logistic Regression: C, max_iter
	- SVM: C, kernel (rbf/linear/poly)
	- Decision Tree: max_depth, min_samples_split
- model metrics display:
	- Regression: MSE, RMSE, R2
	- Classification: Accuracy, Precision, Recall
- regression plots:
	- predicted vs actual scatter with OLS trendline
	- residual plot
- what-if inference panel for quick manual predictions
- model comparison table across all trained models

### 4) Analytics Suite

Purpose: post-training analytics and explainability.

Key UI/actions:

- EDA tabs:
	- distributions (histogram)
	- correlation heatmap (first 20 numeric features)
	- box plots
- confusion matrix view for classification models
- full classification report display
- feature importance plots:
	- tree feature_importances_
	- absolute coefficient magnitudes for linear models

### 5) Export Center

Purpose: download generated outputs.

Key UI/actions:

- download cleaned dataset CSV
- download per-model predictions CSV (actual + predicted)
- generate and download PDF report (if ReportLab available)

## Data Requirements and Preprocessing Logic

Minimum practical requirements:

- at least one numeric feature column
- one target column selected in the app

Classification behavior:

- if target is object/string type, labels are encoded to numeric values

Feature selection behavior:

- all numeric columns except the selected target are treated as model features

SMILES handling:

- optional
- only active when both a SMILES column is selected and RDKit is installed

## Models and Evaluation

### Regression

- Linear Regression
- metrics: MSE, RMSE, R2
- visuals: predicted vs actual and residual plot

### Classification

- Logistic Regression
- Support Vector Machine (SVM)
- Decision Tree
- metrics: Accuracy, weighted Precision, weighted Recall
- analytics: confusion matrix + classification report

### Reproducibility

- random_state is fixed to 42 where applicable

## Exported Outputs

Generated outputs include:

- cleaned_dataset.csv
- model-specific prediction CSV files
- drugml_report.pdf (when ReportLab is installed)

PDF report includes:

- timestamp
- dataset summary
- target/task summary
- per-model metrics

## Installation and Run Guide

### Prerequisites

- Python 3.10+ (Python 3.11 or 3.12 recommended for best optional package compatibility)
- pip

### Install (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run drug_response_app.py
```

If script execution is blocked in PowerShell:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
```

### Install (macOS/Linux)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run drug_response_app.py
```

## Configuration Notes

The Streamlit config file is located at .streamlit/config.toml.

Current notable settings:

- server port: 8501
- max upload size: 1024 MB
- custom theme colors enabled

You may see these runtime warnings on newer Streamlit versions:

- gatherUsageStats is not a valid config option
- enableCORS=false overridden because XSRF protection is enabled

These warnings do not stop app functionality.

## Dependency Notes

Core dependencies are listed in requirements.txt:

- streamlit>=1.28.0
- scikit-learn>=1.3.0
- pandas>=2.0.0
- numpy>=1.24.0
- plotly>=5.17.0
- matplotlib>=3.7.0
- reportlab>=4.0.0
- statsmodels>=0.14.0

Why statsmodels is needed:

- Plotly OLS trendline in regression scatter uses statsmodels internally.

Optional dependencies:

- rdkit-pypi for SMILES fingerprinting

RDKit compatibility note:

- rdkit-pypi may not be available for all Python versions (for example Python 3.13).
- if unavailable, use Python 3.11 or 3.12 for RDKit features.

Dash dependencies for app.py (if used):

- dash
- dash-bootstrap-components
- plotly
- pandas
- numpy
- scikit-learn

## Troubleshooting

### 1) ModuleNotFoundError: No module named statsmodels

Cause:

- statsmodels missing from environment

Fix:

```bash
python -m pip install -r requirements.txt
```

### 2) RDKit import not found

Cause:

- RDKit not installed or not available for the active Python version

Fix:

- continue without RDKit (SMILES features disabled only), or
- switch to Python 3.11/3.12 and install rdkit-pypi

### 3) Port 8501 is not available

Cause:

- another Streamlit process is running

Fix options:

```bash
python -m streamlit run drug_response_app.py --server.port 8502
```

or stop previous Streamlit process and restart.

### 4) streamlit command not found

Cause:

- virtual environment not active or streamlit not installed in current interpreter

Fix:

```bash
python -m pip install -r requirements.txt
python -m streamlit run drug_response_app.py
```

### 5) CSV preprocessing fails

Checks:

- confirm target column exists
- confirm at least one numeric feature is available
- test with demo dataset first to validate pipeline

## License

MIT License

#   m l - p r o j e c t -  
 