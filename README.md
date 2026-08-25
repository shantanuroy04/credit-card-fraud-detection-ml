# AI-Based Credit Card Fraud Detection Using Machine Learning Models

An AI-based credit card fraud detection project that evaluates multiple machine learning models on a highly imbalanced transaction dataset. The project combines data preprocessing, ADASYN oversampling, hyperparameter tuning, and ensemble learning to improve the detection of fraudulent transactions.

## Table of Contents

* [Overview](#overview)
* [Key Features](#key-features)
* [Dataset](#dataset)
* [Methodology](#methodology)
* [Machine Learning Models](#machine-learning-models)
* [Project Workflow](#project-workflow)
* [Installation](#installation)
* [Usage](#usage)
* [Dependencies](#dependencies)
* [Evaluation Metrics](#evaluation-metrics)
* [Results](#results)
* [Hyperparameter Tuning](#hyperparameter-tuning)
* [Ensemble Learning](#ensemble-learning)
* [Project Structure](#project-structure)
* [Future Scope](#future-scope)
* [Contributors](#contributors)
* [Acknowledgements](#acknowledgements)
* [License](#license)

---

## Overview

Credit card fraud detection is a challenging machine learning problem because fraudulent transactions represent only a very small fraction of all transactions. A model can therefore achieve high accuracy while still failing to identify a significant number of fraudulent cases.

This project addresses that challenge by:

* Removing duplicate records.
* Scaling transaction features using `StandardScaler`.
* Handling class imbalance using **Adaptive Synthetic Sampling (ADASYN)**.
* Training and comparing eight machine learning models.
* Optimizing selected models using `GridSearchCV` and `RandomizedSearchCV`.
* Applying Hard Voting, Soft Voting, and Stacking ensemble methods.
* Evaluating models using Recall, Precision, F1-score, ROC-AUC, and Accuracy.

The primary objective is to maximize **Recall**, reducing the number of fraudulent transactions that remain undetected.

---

## Key Features

* Analysis of a highly imbalanced credit card transaction dataset.
* Duplicate transaction removal.
* Feature scaling for `Time` and `Amount`.
* ADASYN-based minority class oversampling.
* Comparison of 8 machine learning algorithms.
* Hyperparameter optimization.
* Hard Voting ensemble.
* Soft Voting ensemble.
* Stacking ensemble with Logistic Regression as the meta-learner.
* ROC curve analysis.
* Confusion matrix visualization.
* Feature importance analysis.
* Multi-metric model comparison.

---

## Dataset

The project uses the **Credit Card Fraud Detection** dataset containing transactions made by European cardholders over a two-day period.

### Dataset Statistics

| Property                |   Value |
| ----------------------- | ------: |
| Total transactions      | 284,807 |
| Fraudulent transactions |     492 |
| Fraud percentage        |   0.17% |
| Legitimate transactions |  99.83% |
| Numerical features      |      30 |

### Features

The dataset includes:

* `V1`–`V28` — PCA-transformed and anonymized transaction features.
* `Time` — Time elapsed since the first transaction.
* `Amount` — Transaction amount.
* `Class` — Target variable:

  * `0` = Legitimate transaction
  * `1` = Fraudulent transaction

During preprocessing, 1,081 duplicate rows were removed, leaving **283,726 unique transactions**.

> **Note:** The dataset is not included in this repository by default. Download the appropriate dataset file and place it in the project's data directory before running the implementation.

---

## Methodology

The project follows the pipeline below:

```text
Credit Card Transaction Dataset
            │
            ▼
     Data Preprocessing
     ├── Remove Duplicates
     └── Scale Features
            │
            ▼
      Stratified Split
          80 / 20
            │
            ▼
   ADASYN on Training Data
            │
            ▼
     Train ML Models
            │
            ▼
 Hyperparameter Optimization
            │
            ▼
   Ensemble Learning Models
            │
            ▼
    Performance Evaluation
            │
            ▼
 Fraud Detection Results
```

### 1. Data Preprocessing

The preprocessing stage includes:

* Identifying and removing duplicate records.
* Applying `StandardScaler` to normalize `Time` and `Amount`.
* Maintaining feature consistency for distance-based and gradient-based models.

### 2. Train-Test Split

The dataset is divided using an **80:20 stratified split**.

Stratification ensures that the fraud-to-legitimate transaction ratio is preserved across both training and testing datasets.

### 3. Class Imbalance Handling

The project uses **ADASYN (Adaptive Synthetic Sampling)** to address severe class imbalance.

```text
sampling_strategy = 0.8
```

ADASYN is applied **only to the training data** to avoid data leakage into the test set.

The minority class is oversampled until it reaches approximately 80% of the majority class size.

---

## Machine Learning Models

The following eight models are evaluated:

| # | Model                        |
| - | ---------------------------- |
| 1 | Logistic Regression          |
| 2 | Decision Tree                |
| 3 | Random Forest                |
| 4 | K-Nearest Neighbors (KNN)    |
| 5 | Support Vector Machine (SVM) |
| 6 | Gaussian Naive Bayes         |
| 7 | XGBoost                      |
| 8 | LightGBM                     |

### Logistic Regression

Used as an interpretable baseline classifier for binary fraud detection.

### Decision Tree

A tree-based model that classifies transactions by splitting features based on learned decision rules.

### Random Forest

An ensemble of decision trees designed to improve generalization and reduce overfitting.

### K-Nearest Neighbors

A distance-based classifier. The project evaluates different values of `K`, from 1 to 20, using F1-score to guide selection.

### Support Vector Machine

An SVM with an RBF kernel is used with balanced class weighting. Due to computational complexity, the model is trained on a 20,000-sample subset of the ADASYN-resampled training data.

### Gaussian Naive Bayes

A probabilistic baseline based on Bayes' theorem and Gaussian feature distributions.

### XGBoost

A gradient boosting model used to capture complex and nonlinear transaction patterns.

### LightGBM

A gradient boosting framework optimized for efficiency, scalability, and high-dimensional data.

---

## Installation

### 1. Clone the Repository

```bash
git clone <repository-url>
cd <repository-folder>
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

**Windows**

```bash
venv\Scripts\activate
```

**Linux/macOS**

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install pandas numpy scikit-learn imbalanced-learn xgboost lightgbm matplotlib seaborn
```

---

## Usage

Place the credit card fraud dataset in the expected project data directory.

A typical workflow is:

```text
1. Load the dataset
2. Remove duplicate records
3. Scale Time and Amount
4. Split the data using an 80:20 stratified split
5. Apply ADASYN to the training set
6. Train machine learning models
7. Tune selected models
8. Evaluate individual models
9. Train ensemble models
10. Compare Recall, F1-score, ROC-AUC, Precision, and Accuracy
```

The project implementation was developed in **Python using Google Colab**.

---

## Dependencies

The implementation uses the following libraries:

```text
Python
Pandas
NumPy
Scikit-learn
imbalanced-learn
XGBoost
LightGBM
Matplotlib
Seaborn
```

### Library Roles

| Library          | Purpose                                       |
| ---------------- | --------------------------------------------- |
| Pandas           | Data loading and manipulation                 |
| NumPy            | Numerical computation                         |
| Scikit-learn     | ML models, preprocessing, tuning, and metrics |
| imbalanced-learn | ADASYN oversampling                           |
| XGBoost          | Gradient boosting                             |
| LightGBM         | Efficient gradient boosting                   |
| Matplotlib       | Visualization                                 |
| Seaborn          | Statistical visualization                     |

---

## Evaluation Metrics

Because the dataset is highly imbalanced, accuracy alone is not sufficient.

The project evaluates models using:

### Recall

Recall is the primary evaluation metric.

```text
Recall = TP / (TP + FN)
```

High Recall is important because false negatives represent fraudulent transactions that were not detected.

### Precision

```text
Precision = TP / (TP + FP)
```

Precision measures how many transactions predicted as fraudulent were actually fraudulent.

### F1-Score

```text
F1 = 2 × (Precision × Recall) / (Precision + Recall)
```

The F1-score balances Precision and Recall.

### Accuracy

Measures the proportion of correctly classified transactions.

### ROC-AUC

Measures the ability of a classifier to distinguish between legitimate and fraudulent transactions across different thresholds.

### Weighted Model Score

The project also defines a weighted scoring formula:

```text
Score =
    0.35 × Recall
  + 0.30 × F1
  + 0.20 × ROC-AUC
  + 0.15 × Precision
```

This weighting prioritizes fraud detection capability while considering balanced overall performance.

---

## Results

### Individual Model Performance

| Model                |     Recall |   F1-Score |    ROC-AUC |  Precision |   Accuracy |
| --------------------- | ---------: | ---------: | ---------: | ---------: | ---------: |
| Logistic Regression  | **0.9158** |     0.3260 |     0.9597 |     0.1660 |     0.9091 |
| Decision Tree        |     0.8000 | **0.7680** |     0.8598 |     0.4040 |     0.9678 |
| Random Forest        |     0.7895 |     0.5396 | **0.9648** |     0.4098 |     0.9977 |
| KNN                  |     0.7368 |     0.6863 |     0.8996 |     0.6422 | **0.9989** |
| SVM                  |     0.7579 |     0.5090 |     0.9233 |     0.2630 |     0.9527 |
| Gaussian Naive Bayes |     0.8211 |     0.6540 |     0.9538 |     0.3410 |     0.9607 |
| XGBoost              |     0.8211 |     0.4286 |     0.9561 |     0.2900 |     0.9963 |
| LightGBM             |     0.7474 |     0.1614 |     0.8849 | **0.9040** |     0.9870 |

### Key Findings

* **Logistic Regression** achieved the highest Recall: **0.9158**.
* **KNN** achieved the highest Accuracy: **0.9989**.
* **Random Forest** achieved the highest ROC-AUC: **0.9648**.
* **LightGBM** achieved the highest Precision: **0.9040**.
* Recall was prioritized because minimizing undetected fraudulent transactions is critical.

---

## Hyperparameter Tuning

Hyperparameter optimization was applied to selected models.

### Decision Tree

`GridSearchCV` was used to explore combinations of:

```text
max_depth ∈ {5, 10, 15, 20}
criterion ∈ {gini, entropy}
min_samples_split ∈ {2, 5, 10}
```

### Random Forest

`RandomizedSearchCV` was used to explore parameters including:

```text
n_estimators
max_depth
max_features
```

### XGBoost

`RandomizedSearchCV` was used to explore:

```text
n_estimators
learning_rate
max_depth
subsample
colsample_bytree
```

All tuning procedures prioritize **Recall** as the scoring metric.

### Performance Improvement After Tuning

| Model         | Recall Before | Recall After | F1 Before | F1 After | ROC-AUC After |
| ------------- | ------------: | -----------: | --------: | -------: | ------------: |
| Decision Tree |          0.75 |         0.80 |      0.70 |     0.76 |          0.85 |
| Random Forest |          0.72 |         0.79 |      0.50 |     0.54 |          0.96 |
| XGBoost       |          0.78 |         0.82 |      0.40 |     0.43 |          0.95 |

---

## Ensemble Learning

Three ensemble approaches are used.

### Hard Voting

Combines predictions from:

* Logistic Regression
* Tuned Decision Tree
* Tuned Random Forest
* Tuned XGBoost

The final class is selected through majority voting.

### Soft Voting

Combines predicted probabilities from the same models and selects the class with the strongest aggregated probability.

According to the project results:

```text
Recall  = 0.9053
ROC-AUC = 0.9583
```

Soft Voting achieved the best Recall among the ensemble approaches.

### Stacking

The following models are used as base learners:

* Decision Tree
* Random Forest
* XGBoost

Their predictions are passed to a **Logistic Regression meta-classifier** to produce the final prediction.

---

## Visual Analysis

The project includes several visual analyses:

* Class distribution of legitimate and fraudulent transactions.
* Transaction amount distribution.
* Feature correlation with the fraud class.
* ADASYN class balance comparison.
* Grouped bar chart for model metrics.
* Radar chart for multi-metric comparison.
* ROC curves for all models.
* Confusion matrices.
* Feature importance plots for Decision Tree, Random Forest, XGBoost, and LightGBM.
* KNN optimal `K` selection analysis.

The analysis highlights features such as **V17, V14, and V12** as particularly discriminative in the reported feature-importance analysis.

---

## Project Structure

A recommended repository structure is:

```text
credit-card-fraud-detection/
│
├── data/
│   └── creditcard.csv
│
├── notebooks/
│   └── fraud_detection.ipynb
│
├── src/
│   ├── preprocessing.py
│   ├── models.py
│   ├── evaluation.py
│   └── ensemble.py
│
├── results/
│   ├── figures/
│   ├── confusion_matrices/
│   └── model_results/
│
├── README.md
└── requirements.txt
```

> Adjust this structure to match the actual repository files if your implementation uses a different layout.

---

## Future Scope

Potential future improvements include:

* Deep learning-based fraud detection.
* Real-time transaction monitoring.
* Larger and more diverse datasets.
* Online or incremental learning.
* Improved threshold optimization.
* Cost-sensitive learning.
* Deployment as a scalable fraud detection service.
* Investigation of additional imbalance-handling techniques.
* Explainable AI methods for fraud predictions.

---

## Contributors

* **Varun Tyagi**
* **Shantanu Roy**
* **Abhigyan Dutta**
* **Shubham Kumar**
* **Nivedana Kataki**
* **Aastha Sharma**

### Project Guide

**Dr. Amiya Ranjan Panda**

School of Computer Engineering
KIIT Deemed to be University
Bhubaneswar, Odisha, India

---

## Acknowledgements

This project acknowledges the support of:

* KIIT Deemed to be University.
* The School of Computer Engineering.
* Dr. Amiya Ranjan Panda for project guidance and supervision.
* The open-source communities behind Python, Scikit-learn, XGBoost, LightGBM, and imbalanced-learn.
* Kaggle and the providers of the Credit Card Fraud Detection dataset.

---

## License

No software license was specified in the project documents.

If this repository is intended for public distribution, add an appropriate license file, such as MIT, Apache-2.0, or GPL-3.0, based on the intended usage and ownership requirements.

---

## Citation

If you use this project or build upon its methodology, please acknowledge the project:

> **AI-Based Credit Card Fraud Detection Using Machine Learning Models**
> School of Computer Engineering, KIIT Deemed to be University, 2025–2026.

---

⭐ If you find this project useful, consider starring the repository.
