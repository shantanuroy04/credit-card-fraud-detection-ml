# AI-Based Credit Card Fraud Detection Using Machine Learning Models

Fraud detection framework on the [Kaggle Credit Card Fraud Detection dataset](https://www.kaggle.com/mlg-ulb/creditcardfraud) (284,807 transactions, 492 fraudulent, 0.17%). Combines ADASYN oversampling, eight ML models, hyperparameter tuning, and ensemble learning.

Bachelor's project, School of Computer Engineering, KIIT Deemed to be University, under the guidance of Dr. Amiya Ranjan Panda.

**Team:** Varun Tyagi, Shantanu Roy, Abhigyan Dutta, Shubham Kumar, Nivedana Kataki, Aastha Sharma.

## Pipeline

1. **Preprocessing** — drop 1,081 duplicate rows (284,807 → 283,726), `StandardScaler` on `Time`/`Amount`.
2. **Split** — 80:20 stratified train/test.
3. **Imbalance handling** — ADASYN on the training set only (`sampling_strategy=0.8`), avoiding leakage into test data.
4. **Models** — Logistic Regression, Decision Tree, Random Forest, KNN, SVM (RBF, 20k-sample subset), Gaussian Naive Bayes, XGBoost, LightGBM.
5. **Tuning** — `GridSearchCV` (Decision Tree), `RandomizedSearchCV` (Random Forest, XGBoost), scored on Recall, 5-fold CV.
6. **Ensembles** — Hard Voting, Soft Voting, Stacking (LR meta-learner) over LR/DT/RF/XGBoost.
7. **Evaluation** — Recall, F1, ROC-AUC, Precision, Accuracy; weighted score `0.35·Recall + 0.30·F1 + 0.20·ROC-AUC + 0.15·Precision`.

## Results

| Model | Recall | F1 | ROC-AUC | Precision | Accuracy |
|---|---|---|---|---|---|
| **Logistic Regression** | **0.9158** | 0.3260 | 0.9597 | 0.1660 | 0.9091 |
| Decision Tree | 0.8000 | 0.7680 | 0.8598 | 0.4040 | 0.9678 |
| Random Forest | 0.7895 | 0.5396 | **0.9648** | 0.4098 | 0.9977 |
| KNN | 0.7368 | 0.6863 | 0.8996 | 0.6422 | **0.9989** |
| SVM | 0.7579 | 0.5090 | 0.9233 | 0.2630 | 0.9527 |
| Gaussian NB | 0.8211 | 0.6540 | 0.9538 | 0.3410 | 0.9607 |
| XGBoost | 0.8211 | 0.4286 | 0.9561 | 0.2900 | 0.9963 |
| LightGBM | 0.7474 | 0.1614 | 0.8849 | **0.9040** | 0.9870 |

**Ensembles:**

| Method | Recall | F1 | ROC-AUC | Precision | Accuracy |
|---|---|---|---|---|---|
| Hard Voting | 0.8947 | 0.5710 | 0.9471 | 0.3400 | 0.9836 |
| **Soft Voting** | **0.9053** | 0.5480 | 0.9583 | 0.3180 | 0.9765 |
| Stacking (LR meta) | 0.8842 | 0.5420 | 0.9532 | 0.3270 | 0.9814 |

Logistic Regression gives best fraud recall (only 8 missed frauds out of 95); KNN gives best accuracy/precision; Soft Voting is the best-balanced ensemble.

## Repo layout

```
credit_card_fraud_detection.ipynb   # full pipeline: EDA, preprocessing, ADASYN, 8 models, tuning, ensembles
docs/Project_Report.pdf             # full project report (KIIT submission)
docs/IEEE_Paper.pdf                 # IEEE-format conference paper
```

## Stack

Python, Google Colab, Scikit-learn, XGBoost, LightGBM, imbalanced-learn, Pandas, NumPy, Matplotlib, Seaborn.

## Setup

```bash
pip install scikit-learn xgboost lightgbm imbalanced-learn pandas numpy matplotlib seaborn
```

Download `creditcard.csv` from [Kaggle](https://www.kaggle.com/mlg-ulb/creditcardfraud) and place it next to the notebook (not included in this repo due to size).

## Future scope

Deep learning (LSTM, autoencoders), real-time scoring via streaming pipelines (Kafka + FastAPI), federated learning, SHAP/LIME explainability, graph neural networks on transaction networks.
