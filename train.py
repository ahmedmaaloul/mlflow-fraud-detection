import os
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from itertools import product
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix, RocCurveDisplay, PrecisionRecallDisplay
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

df = pd.read_csv("./data/creditcard.csv")
X = df.drop(columns=['Class'])
y = df['Class']
X_train, X_test, y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)

os.makedirs("artifacts",exist_ok=True)

mlflow.set_experiment("fraud_detection")
mlflow.set_tracking_uri(uri="http://127.0.0.1:5000")


def log_plots(y_true, y_prob, run_prefix=""):
    # Confusion matrix at 0.5 threshold
    y_pred = (y_prob >= 0.5).astype(int)
    cm = confusion_matrix(y_true, y_pred)

    fig = plt.figure(figsize=(4,4))
    plt.imshow(cm, cmap="Blues")
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted"); plt.ylabel("True")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, cm[i, j], ha="center", va="center")
    plt.tight_layout()
    cm_path = f"artifacts/{run_prefix}confusion_matrix.png"
    fig.savefig(cm_path, dpi=150)
    plt.close(fig)
    mlflow.log_artifact(cm_path)

    # ROC curve
    fig = plt.figure(figsize=(4,4))
    RocCurveDisplay.from_predictions(y_true, y_prob)
    plt.tight_layout()
    roc_path = f"artifacts/{run_prefix}roc_curve.png"
    fig.savefig(roc_path, dpi=150)
    plt.close(fig)
    mlflow.log_artifact(roc_path)

    # PR curve
    fig = plt.figure(figsize=(4,4))
    PrecisionRecallDisplay.from_predictions(y_true, y_prob)
    plt.tight_layout()
    pr_path = f"artifacts/{run_prefix}pr_curve.png"
    fig.savefig(pr_path, dpi=150)
    plt.close(fig)
    mlflow.log_artifact(pr_path)
    

def run_experiment(model_name,model_cls,param_grid: dict):
    keys, values = zip(*param_grid.items() if param_grid else ([],[]))
    combos = [dict(zip(keys,v)) for v in product(*values)] if keys else [{}]
    
    best = {"auc": -1, "run_id": None}
    for params in combos:
        with mlflow.start_run(run_name=f"{model_name}") as run:
            if model_name == "logreg":
                base = dict(max_iter=1000, class_weight="balanced",n_jobs=-1)
                base.update(params)
                model = LogisticRegression(**base)
            elif model_name == "rf":
                base = dict(
                    n_estimators=200, max_depth=None,
                    random_state=42, class_weight='balanced_subsample', n_jobs=-1
                )
                base.update(**params)
                model = RandomForestClassifier(**base)
            elif model_name == "gb":
                base = dict(n_estimators=300, learning_rate=0.05, max_depth=3,random_state=42)
                base.update(params)
                model = GradientBoostingClassifier(**base)
            else:
                raise ValueError("Unknown model")
            
            model.fit(X_train,y_train)
            if hasattr(model,"predict_proba"):
                y_prob = model.predict_proba(X_test)[:, 1]
            else:
                scores = model.decision_function(X_test)
                y_prob = 1 / (1 + np.exp(-scores))
            y_pred = (y_prob >= 0.5).astype(int)
            acc = accuracy_score(y_test,y_pred)
            f1 = f1_score(y_test,y_pred)
            auc = roc_auc_score(y_test,y_prob)
            
            mlflow.log_params(params)
            mlflow.log_metric("accuracy",acc)
            mlflow.log_metric("f1_score", f1)
            mlflow.log_metric("roc_auc",auc)
            
            prefix = f"{model_name}_" + ("_".join(f"{k}{v}" for k,v in params.items()) + "_" if params else "")
            log_plots(y_test,y_prob,run_prefix=prefix)
            mlflow.sklearn.log_model(model, name="model")
            if auc > best["auc"]:
                best = {"auc": auc, "run_id":run.info.run_id}
            print(f"[{model_name} params={params} | acc={acc:.4f} f1={f1:.4f} auc={auc}]")
    return best
if __name__ == "__main__":
    best_lr = run_experiment(
        "logreg",
        LogisticRegression,
        {"C":[0.5,1.0,2.0]}
    )
    best_rf = run_experiment(
        "rf",
        RandomForestClassifier,
        {"n_estimators":[200,400], "max_depth":[None, 8, 16]}
    )
    best_gb = run_experiment(
        "gb",
        GradientBoostingClassifier,
        {"n_estimators":[200,300],"learning_rate":[0.05,0.1], "max_depth":[2,3]}
    )
    print("\nBest runs by ROC-AUC: ")
    print(" logreg:", best_lr)
    print(" rf    :",best_rf)
    print(" gb    :",best_gb)
    