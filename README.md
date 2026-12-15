# DL-LAB-FINAL
# Customer Churn Prediction for a Telecommunications Company Using Deep Neural Networks

**MGT388 Deep Learning · Track A: Core Neural Network Optimization & Tabular Modeling**

## Team

- Aiman Jamil
- Areeba Khan
- Ayesha Rashid Abbasi
- Eman Atif
- Faris Rehman

## Overview

Customer churn costs telecom companies recurring revenue, and retention offers are only affordable if they reach the right customers. This project builds a fully connected neural network (TensorFlow/Keras) that predicts churn for 7,043 customers and ranks them by risk, so a retention team can focus on the highest-risk group.

## Dataset

[Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (BlastChar, Kaggle; based on an IBM sample dataset).

- 7,043 customers, 21 columns
- Target: `Churn` (Yes/No), about 26.5% churners (imbalanced)
- No names or contact details; `customerID` is an anonymous label

The notebooks load the data automatically (uploaded file, then Kaggle via `kagglehub`, then a GitHub mirror). No manual download is needed.

## What this project covers (Track A)

| Requirement | Implementation |
|---|---|
| Fully connected networks (MLP) | Keras Dense networks, 1 to 4 hidden layers |
| Custom activation functions | Swish and learnable Swish, compared with ReLU, LeakyReLU, ELU, GELU |
| Regularization | Dropout, L2, batch normalization, early stopping |
| Hyperparameter tuning | One-factor experiments plus Keras Tuner random search |
| Benchmark | Logistic regression with balanced class weights |
| Imbalance handling | Stratified splits, class weights, precision / recall / F1 / ROC-AUC |

## Repository structure

| File | Purpose |
|---|---|
| `01_EDA_Churn.ipynb` | Data quality checks and churn analysis |
| `02_Preprocessing_Baseline.ipynb` | Preprocessing, split, logistic regression, baseline MLP |
| `03_Improving_Model.ipynb` | Activations, regularization, tuning, Keras Tuner |
| `04_Final_Evaluation.ipynb` | One-time test evaluation, threshold choice, feature importance |
| `requirements.txt` | Python dependencies |
| `README.md` | Project overview |

## Method summary

1. **Preprocessing:** "No internet service" and "No phone service" merged into "No"; blank `TotalCharges` (tenure 0) set to 0; Yes/No encoded as 1/0; remaining categories one-hot encoded; numeric features standardized (scaler fitted on training data only).
2. **Split:** 60% train / 20% validation / 20% test, stratified, seed 42. All model and threshold choices use validation data; the test set is used once.
3. **Models:** logistic regression (benchmark), baseline MLP (32-16, ReLU, Adam), improved MLP (tuned).
4. **Experiments:** each configuration trained with several seeds and reported as mean ± standard deviation.

## Results (test set)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic regression (t=0.5) | TBD | TBD | TBD | TBD | TBD |
| Baseline MLP (t=0.5) | TBD | TBD | TBD | TBD | TBD |
| Final tuned MLP (t=0.5) | TBD | TBD | TBD | TBD | TBD |
| Final tuned MLP (chosen threshold) | TBD | TBD | TBD | TBD | TBD |

Full results, figures and discussion are in `04_Final_Evaluation.ipynb` and the final report.

## How to run

**Option 1: Google Colab (recommended)**

1. Open each notebook in Colab.
2. Run the notebooks in order (`01` → `02` → `03` → `04`) using *Runtime → Run all*.

**Option 2: Locally**

```bash
git clone https://github.com/Aiman1910/DL-LAB-FINAL.git
cd DL-LAB-FINAL
pip install -r requirements.txt
jupyter notebook
```

> **Note:** Saved model files are not included in this repository. Notebook 4 retrains the final model from the tuned configuration if no saved model is found.

## Ethical considerations

`gender` and `SeniorCitizen` are sensitive attributes. In a real deployment, error rates should be checked across groups and these features reviewed or removed. The model predicts risk, not the cause of churn, and should support human decisions rather than replace them.

## References

- BlastChar. *Telco Customer Churn* (dataset). Kaggle.
- Ramachandran, P., Zoph, B. and Le, Q. V. (2017). *Searching for Activation Functions.* arXiv:1710.05941.
- Srivastava, N. et al. (2014). *Dropout: A Simple Way to Prevent Neural Networks from Overfitting.* JMLR, 15, 1929-1958.
- Kingma, D. P. and Ba, J. (2014). *Adam: A Method for Stochastic Optimization.* arXiv:1412.6980.
- Chollet, F. et al. (2015). *Keras.* https://keras.io
