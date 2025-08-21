# 🚀 MLflow Fraud Detection

This project demonstrates how to use **[MLflow](https://mlflow.org/)** for experiment tracking, model comparison, and model serving on the classic **Credit Card Fraud Detection** dataset.

It covers:
- Training multiple ML models (Logistic Regression, Random Forest, Gradient Boosting).
- Logging **parameters, metrics, and artifacts** (confusion matrix, ROC curve, PR curve).
- Comparing experiments in the MLflow UI.
- Serving the best model as a REST API.

---

## 📂 Project Structure
```

mlflow-fraud-detection/
│── src/
│   └── train.py          # main training & MLflow logging
│── artifacts/            # generated confusion matrix & plots
│── data/                 # place dataset here (ignored by git)
│── .gitignore
│── README.md

````

---

## 📊 Dataset
The project uses the **Credit Card Fraud Detection dataset** (Kaggle, [link](https://www.kaggle.com/mlg-ulb/creditcardfraud)).

⚠️ **Note**: The dataset is **not included in this repo** (file >100MB, ignored by git).  

1. Download from Kaggle.  
2. Place it under `./data/creditcard.csv`.  

Or set an environment variable:

```bash
export DATA_PATH=./data/creditcard.csv
````

---

## ⚙️ Setup

```bash
# clone the repo
git clone https://github.com/ahmedmaaloul/mlflow-fraud-detection.git
cd mlflow-fraud-detection

# create virtual environment
python -m venv .venv && source .venv/bin/activate

# install requirements
pip install -r requirements.txt
```

---

## 🚀 Run Experiments

Train and log multiple models:

```bash
python src/train.py
```

Start MLflow UI:

```bash
mlflow ui --port 5000
```

Then open [http://127.0.0.1:5000](http://127.0.0.1:5000).

---

## 📈 What gets logged

For each run:

* ✅ **Parameters** (e.g., `n_estimators`, `max_depth`)
* ✅ **Metrics**: `accuracy`, `f1_score`, `roc_auc`
* ✅ **Artifacts**:

  * Confusion matrix (`confusion_matrix.png`)
  * ROC curve (`roc_curve.png`)
  * Precision-Recall curve (`pr_curve.png`)
* ✅ **Trained model** (pickle artifact)

---

## 🔄 Model Serving

Pick the **best run** from the MLflow UI, then serve the model:

```bash
mlflow models serve -m "runs:/<RUN_ID>/model" -p 1234 --no-conda
```

Test with curl:

```bash
curl -X POST -H "Content-Type: application/json" \
-d '{"inputs": [[0.1, -0.3, 1.2, ...]]}' \
http://127.0.0.1:1234/invocations
```

---

## 🖼️ Example Artifacts

*(place screenshots from your MLflow UI here for recruiters)*

* Confusion Matrix
* ROC Curve
* PR Curve
* Run comparison table

---

## 💡 Key Learnings

* MLflow makes it easy to **compare models and hyperparameters** in one place.
* Logging **plots as artifacts** is crucial for imbalanced datasets like fraud detection.
* Serving with `mlflow models serve` allows quick prototyping of real-world APIs.

---

## 📌 Next Steps

* Try **hyperparameter sweeps** with more values.
* Add **XGBoost or LightGBM** models.
* Deploy model on **Docker** or **Cloud (AWS Sagemaker / Azure ML / GCP Vertex AI)**.
* Integrate **data drift monitoring** with [EvidentlyAI](https://evidentlyai.com/).

---

🧑🏻‍💻 Author: [Ahmed Maaloul](https://github.com/ahmedmaaloul)
