# Customer Churn Prediction

A Flask web app that scores a telecom customer's churn risk from 19 account attributes, backed by
a Random Forest classifier trained on the IBM Telco Customer Churn dataset.

**Live demo:** [churn-prediction-app.onrender.com](https://churn-prediction-app-a143.onrender.com)

![Python](https://img.shields.io/badge/python-3.10%2B-3776AB)
![Flask](https://img.shields.io/badge/flask-3.x-000000)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6.1-F7931E)

---

## What it does

Fill in a customer profile — contract, tenure, services, monthly charges — and the app returns a
churn / no-churn verdict with the model's probability for that customer.

The interface is based on HTML with military green and royal gold styling throughout the page.

---

## Project structure

```
.
├── app.py                        
├── templates/
│   └── index.html                # the UI 
├── best_model.pkl                # tuned RandomForestClassifier (19 features)
├── encoder.pkl                   # dict of LabelEncoders, one per categorical column
├── scaler.pkl                    # StandardScaler for tenure / MonthlyCharges / TotalCharges
├── churn_model_training.ipynb    # cleaning, encoding, SMOTE, GridSearchCV, model export
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── requirements.txt
└── README.md
```

---

## Run it

```bash
git clone <your-repo-url>
cd <repo>
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Open <http://127.0.0.1:5000> and submit the form.

---

## Read this before you change versions

`scikit-learn` is pinned to **1.6.1** because the three `.pkl` files were pickled with it. A newer
release cannot reconstruct the forest's internal tree objects, and the app dies at import:

```
TypeError: __cinit__() takes exactly 4 positional arguments (3 given)
```

If you want a newer scikit-learn, retrain and re-export the artefacts with the notebook — the
pickles are only valid for the version that wrote them.

The other pinned paths:

- `app.py` opens `scaler.pkl` (not `scalar.pkl`). Keep the filename as is, or update the app.
- `render_template("index.html")` resolves to `templates/index.html`, not the project root.
- The form posts 19 fields in the same order the model was trained on; that order is what keeps
  the features aligned, so do not reorder the fields in the template.

---

## Model

| | |
|---|---|
| Algorithm | Random Forest (200 trees, tuned with `GridSearchCV`) |
| Inputs | 19 attributes (15 label-encoded categoricals, 3 standardised numerics, 1 binary) |
| Training data | 7,043 customers, 26.5% churn |
| Balancing | SMOTE on the training split |
| Output | `predict` → 0 / 1, `predict_proba[:, 1]` → churn probability |

Training steps live in `churn_model_training.ipynb`, including the data cleaning
(`TotalCharges` blank strings → `0.0`), label encoding, scaling and the model export cells.

---

## Dataset

[IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) —
7,043 rows, 21 columns. A copy is included in `data/` so the notebook runs out of the box.

---
