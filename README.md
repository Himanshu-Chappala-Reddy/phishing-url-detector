# Phishing URL Detector

A machine learning cybersecurity project that analyzes URLs and predicts whether they are legitimate or potentially phishing URLs.

The project uses URL-based feature extraction and a Random Forest classifier, with a Streamlit dashboard for interactive predictions.

## Project Overview

Phishing attacks use deceptive URLs to trick users into revealing sensitive information. This project explores how machine learning can identify suspicious URLs using structural and lexical URL characteristics.

**This is an educational research prototype, not a production-grade phishing protection system.**

## Features

- URL feature extraction.
- URL preprocessing and validation.
- Random Forest classification.
- Phishing probability estimation.
- Model evaluation and metrics reporting.
- Interactive Streamlit dashboard.
- Automated tests using pytest.

## Technology Stack

- Python
- Pandas and NumPy
- Scikit-learn
- Joblib
- Streamlit
- Plotly
- Pytest
- tldextract

## Project Structure

```text
phishing-url-detector/
├── app/
│   └── dashboard.py
├── data/
│   ├── raw/
│   └── processed/
├── models/
│   └── phishing_detector.pkl
├── results/
│   └── metrics/
│       └── evaluation.json
├── src/
│   ├── evaluation.py
│   ├── feature_extraction.py
│   ├── predict.py
│   ├── preprocessing.py
│   └── train.py
├── tests/
│   ├── test_feature_extraction.py
│   ├── test_predict.py
│   └── test_processing.py
├── requirements.txt
├── LICENSE
└── README.md
```

## Dataset

This project uses the **PhiUSIIL Phishing URL Dataset** from the UCI Machine Learning Repository.

Dataset: https://archive.ics.uci.edu/dataset/967/phiusil+phishing+url+dataset

The original dataset labels are converted to the following convention:

- `0` — Legitimate
- `1` — Phishing

The raw and processed CSV datasets are excluded from this Git repository to keep it lightweight. Download the dataset from UCI and place the extracted CSV at:

```text
data/raw/PhiUSIIL_Phishing_URL_Dataset.csv
```

## Installation

Clone the repository:

```bash
git clone https://github.com/Himanshu-Chappala-Reddy/phishing-url-detector.git
cd phishing-url-detector
```

Create and activate a virtual environment.

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### 1. Prepare the dataset

```bash
python -m src.preprocessing
```

### 2. Train the model

```bash
python -m src.train
```

### 3. Evaluate the model

```bash
python -m src.evaluation
```

### 4. Run a URL prediction

```bash
python -m src.predict
```

### 5. Launch the dashboard

```bash
streamlit run app/dashboard.py
```

### 6. Run automated tests

```bash
python -m pytest -v
```

## Model and Evaluation

The project uses a Random Forest classifier with 200 estimators and a maximum tree depth of 15.

The current evaluation run reported approximately 100% accuracy on a randomly held-out test split from the same dataset.

**Important limitation:** This unusually high result should not be interpreted as evidence of 100% real-world phishing detection. The evaluation uses a random split of one dataset, and possible dataset-specific patterns or leakage have not yet been ruled out. Independent validation on URLs from different sources is needed to establish generalization.

The model's predicted probabilities are estimates, not guarantees.

## Disclaimer

This project is intended for educational and research purposes. It should not be used as the sole method of determining whether a URL is safe. Always verify suspicious links through trusted security tools and independent sources.

## Author

Himanshu Chappala Reddy

GitHub: https://github.com/Himanshu-Chappala-Reddy

## Dashboard Preview

![Phishing URL Detector Dashboard](screenshots/phishing-url-dashboard.png)