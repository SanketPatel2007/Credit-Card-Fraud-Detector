# Credit Card Fraud Detector

A fraud detection model for highly imbalanced card transactions (0.17% fraud). It picks its alert threshold by **money saved**, not by accuracy, and it runs as a small FastAPI service.

## Dataset

[Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (ULB). 284,807 transactions from two days in 2013, 492 of them fraud. V1–V28 are anonymous PCA features. Download `creditcard.csv` into `data/`.

## What I did

| Day | Work | Notebook / file |
|---|---|---|
| 1 | EDA, class imbalance, found 1,081 duplicate rows (19 of them fraud) and removed them, then split by time (first 80% train, last 20% test) | `eda.ipynb` |
| 2 | Baselines: always "not fraud", and logistic regression with class weights | `Model_Development.ipynb` |
| 3 | Compared class weights, undersampling and SMOTE with LR, Random Forest and XGBoost. Resampling is inside an `imblearn` Pipeline, so it only runs on training folds | `Imbalance_Comparison.ipynb` |
| 4 | Tuned XGBoost on PR-AUC with stratified CV, checked stability over 3 seeds | `Final_Model.ipynb` |
| 5 | Isotonic calibration, threshold chosen by cost on validation data, bootstrap confidence intervals on the test part, SHAP | `Final_Model.ipynb` |
| 6 | Saved the model and built a `/score` API with input checks | `api/app.py` |
| 7 | Tests for the API | `tests/test_api.py` |

### Why not accuracy?
A model that always says "not fraud" is 99.8% accurate and catches zero fraud. I compare models on **PR-AUC** (average precision) and look at precision and recall for the fraud class.

### Why split by time?
Fraud patterns change over time, so the model is trained on earlier transactions and tested on later ones, like it would be used in real life. `Time` is turned into hour of the day (`src/features.py`) so the model doesn't depend on raw seconds.

## Results

Cross-validation on the training part (Day 3):

| Model | PR-AUC (CV) |
|---|---|
| Always "not fraud" | |
| LR + class weights | |
| LR + undersampling | |
| LR + SMOTE | |
| Random Forest + class weights | |
| XGBoost + scale_pos_weight | |
| XGBoost + SMOTE | |

Final model on the test part (Days 4–5):

| Metric | Value |
|---|---|
| Test PR-AUC (95% CI) | |
| Threshold (chosen on validation) | |
| Frauds caught / total | |
| Cost without model → with model | |
| Savings (95% CI) | |

Cost assumptions: a missed fraud costs its Amount, and each alert costs 5 to review.

## Run it

```bash
pip install -r requirements.txt
# run the notebooks in order; Final_Model.ipynb saves models/fraud_model.joblib
uvicorn api.app:app --reload
pytest
```

Example request:

```bash
curl -X POST http://127.0.0.1:8000/score -H "Content-Type: application/json" \
  -d '{"Time": 1000, "Amount": 50.0, "V": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]}'
```

Returns the fraud probability and whether it should raise an alert.

## Limits

- The data covers only two days of European card transactions from 2013.
- V1–V28 are anonymous, so the model can say which columns matter but not explain a decision in plain words.
- Fraud patterns change, so a model like this would need regular retraining.
- The review cost of 5 per alert is my assumption; a different cost gives a different threshold.
- A strong result is a PR-AUC well above the baseline, not a perfect one. A perfect score would point to leakage.

## Next steps

- Use an LLM to write a short plain-language note for each flagged transaction, using the amount, time and top SHAP features (the model still makes the decision).
- Add a simple Streamlit form for trying transactions.
