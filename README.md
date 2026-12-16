# Pima Diabetes Prediction with Random Forest and Synthetic Data

An educational AI project comparing Random Forest classifiers trained on the Pima Indians Diabetes dataset in three ways: real records, generated records, and a weighted combination of both.

<p align="center">
  <img src="assets/pipeline.gif" alt="Animated overview of the Pima diabetes ML pipeline" width="900">
</p>

## Project overview

The notebook reads and cleans the dataset, splits it into training and test sets, trains and compares three Random Forest models, and saves the chart, metrics, generated data, and trained estimators.

| Stage | Description |
|---|---|
| Dataset | 768 rows, 8 input features, and binary Outcome |
| Cleaning | Selected zero measurements are treated as missing and imputed with training-set medians |
| Split | Stratified 80% training / 20% real-data test |
| Synthetic data | A class-conditional Gaussian Mixture Model generates 250 rows per class |
| Classifier | Random Forest with 300 trees |
| Evaluation | Accuracy, precision, recall, and F1 on the same held-out real test set |
| Stability check | The comparison is repeated across five splits |

The generated rows are synthetic. They are used only for the experiments described in the notebook and are not real patient measurements.

## Results

The checked-in results are from the project’s saved outputs. The first table reports the single held-out test split.

| Training data | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Real only (baseline) | 74.03% | 65.22% | 55.56% | 0.6000 |
| Synthetic only | 69.48% | 55.74% | 62.96% | 0.5913 |
| Real + synthetic | 75.32% | 65.38% | 62.96% | 0.6415 |

Five-split averages:

| Training data | Mean accuracy | Accuracy std. dev. | Mean recall |
|---|---:|---:|---:|
| Real only (baseline) | 77.40% | 2.51% | 57.78% |
| Synthetic only | 73.51% | 2.64% | 64.81% |
| Real + synthetic | 76.49% | 1.26% | 62.96% |

The combined model has the highest accuracy in the single split, while the real-only model has a slightly higher mean accuracy across five splits. The synthetic-only model has higher recall in these results. The project reports these metrics as observed; it does not guarantee that synthetic data improves every metric.

## Dataset and features

The project uses the Pima Indians Diabetes CSV distributed on Kaggle:

https://www.kaggle.com/datasets/mragpavank/diabetes

Inputs: Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, and Age.

Target: Outcome, where 0 means no diabetes and 1 means diabetes in the dataset.

For selected measurement columns, zero is treated as a missing-value marker and replaced with the median learned from the training data. Pregnancies equal to zero is a valid value. Scaling and imputation are fit using training data to avoid using test-set information.

## Run locally

Use Python 3.10 or newer. From the project folder:

    python -m venv .venv
    .venv\Scripts\python.exe -m pip install -r requirements.txt

Open project.ipynb in VS Code or Jupyter, select the .venv kernel, then run the notebook cells from top to bottom. The notebook writes its generated artifacts into outputs.

To make a prediction after the notebook has saved the combined model:

    .venv\Scripts\python.exe predict.py

Choose the ready-made example or enter the eight feature values in the terminal. The script also accepts a CSV path for batch predictions:

    .venv\Scripts\python.exe predict.py new_cases.csv

The example values are for demonstration. This model is a course project, not a medical diagnostic tool.

## Repository files

- project.ipynb — analysis, cleaning, synthetic-data generation, training, and evaluation.
- predict.py — example, interactive terminal, and CSV prediction modes.
- data/ — the source Pima CSV used by the notebook.
- outputs/ — saved metric tables, chart, generated CSV, and model files.
- examples.txt — five example feature rows in the order expected by the model.
- requirements.txt — Python dependencies.
