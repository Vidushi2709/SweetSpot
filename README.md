# SweetSpot (^///^)

**Predicting Diabetes Risk using Machine Learning**

## Overview

SweetSpot is a machine learning project designed to predict the likelihood of diabetes in individuals based on lifestyle habits, biometric measurements, and medical history. The project implements a full pipeline: from preprocessing and feature engineering to training state-of-the-art models like LightGBM, XGBoost, and CatBoost.

The goal: help identify at-risk individuals early and contribute to better preventive healthcare.

## Dataset

* `train.csv` – Training dataset with features and the target column `diagnosed_diabetes`.
* `test.csv` – Test dataset for generating predictions.

**Features include:**

* **Demographics:** age, gender, employment_status
* **Lifestyle:** alcohol consumption, physical activity, diet score, sleep hours, screen time
* **Biometric:** BMI, waist-to-hip ratio, blood pressure, cholesterol levels
* **Medical history:** family history of diabetes, hypertension, cardiovascular disease

## Installation

Clone the repository and install dependencies:

```bash
git clone <repo_url>
cd <repo_folder>
pip install -r requirements.txt
```

**Requirements (`requirements.txt`):**

```
numpy
pandas
scikit-learn
xgboost
lightgbm
catboost
shap
matplotlib
```

## Usage

1. Load the datasets:

```python
import pandas as pd

train_df = pd.read_csv('train.csv')
test_df = pd.read_csv('test.csv')
```

2. Preprocess and encode features:

   * Categorical encoding (mean/count encoding)
   * Feature creation (`bmi_cat`, `bp_cat`, `non_hdl`)

3. Train a model (example using LightGBM):

```python
import lightgbm as lgb

dtrain = lgb.Dataset(X, label=y)
params = {
    'objective': 'binary',
    'metric': 'auc',
    'learning_rate': 0.05,
    'num_leaves': 31,
    'feature_fraction': 0.8,
    'bagging_fraction': 0.8,
    'bagging_freq': 5,
    'seed': 42
}

model = lgb.train(
    params, 
    dtrain, 
    valid_sets=[dtrain], 
    early_stopping_rounds=250
)
```

4. Predict on the test set:

```python
preds = model.predict(X_test)
```

## Feature Engineering Highlights

* **Mean encoding** for categorical features
* **Count encoding** with log smoothing
* **BMI categories:** underweight, normal, overweight, obese
* **Blood pressure categories:** normal, prehypertension, hypertension
* **Non-HDL cholesterol** calculation for better lipid profile representation

## Modeling Approach

* **Algorithms:** LightGBM, XGBoost, CatBoost
* **Cross-validation:** Stratified K-Fold
* **Evaluation metric:** ROC-AUC

## Evaluation

Example ROC-AUC scores from cross-validation:

```
Fold 1 AUC: 0.73
Fold 2 AUC: 0.74
...
```

## Results

After feature engineering, hyperparameter tuning, and some good old machine learning magic:

**Final ROC-AUC:** 0.7331

Not perfect, but a strong starting point for predicting diabetes risk!

---
