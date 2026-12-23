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
| Always "not fraud" | 0.0018 |
| LR + class weights | 0.736 ± 0.017 |
| LR + undersampling | 0.572 ± 0.122 |
| LR + SMOTE | 0.737 ± 0.016 |
| Random Forest + class weights | 0.833 ± 0.029 |
| **XGBoost + scale_pos_weight** | **0.858 ± 0.028** |
| XGBoost + SMOTE | 0.840 ± 0.027 |

Final model on the test part (Days 4–5):

| Metric | Value |
|---|---|
| Test PR-AUC (95% CI) | 0.798 (0.713 – 0.879) |
| Threshold (chosen on validation) | 0.65 |
| Frauds in test part | 74 |
| Cost without model → with model | 7,727.67 → 3,960.20 |
| Savings (95% CI) | 3,767.47, about 49% (1,289 – 7,711) |

Cost assumptions: a missed fraud costs its Amount, and each alert costs 5 to review.

**What I learned from the results**
- Tree models beat logistic regression clearly (0.86 vs 0.74 PR-AUC). XGBoost with `scale_pos_weight` did best, and adding SMOTE on top didn't help.
- Random undersampling was the worst and least stable (std 0.12), because it throws away almost all legitimate transactions.
- The score is very stable across seeds (0.783 ± 0.001 on validation), but the bootstrap interval on the test part is wide because it has only 74 frauds.
- Isotonic calibration lowered validation PR-AUC slightly (0.783 → 0.770); I kept it because the API returns a probability, and the threshold is chosen on calibrated scores.
- Logistic regression with the default 0.5 threshold catches 93% of fraud but raises about 2,500 false alerts on the test part. That is why the threshold is chosen by cost.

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
