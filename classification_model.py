import pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score
import joblib
import optuna
import json

def objective(trial):
    # Load training data
    train_data = pd.read_csv("../results/preprocessed_train.csv")
    X_cols = ["trq_measured", "oat", "mgt", "pa", "ias", "np", "ng", "oat_mgt", "np_ng"]
    X_train = train_data[X_cols]
    y_train = train_data["faulty"]

    # Define hyperparameters
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 100, 500),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 10.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.0, 10.0),
        "random_state": 42,
    }

    # Train classification model
    model = XGBClassifier(**params)
    model.fit(X_train, y_train)

    # Evaluate with AUC
    y_pred_proba = model.predict_proba(X_train)[:, 1]
    auc = roc_auc_score(y_train, y_pred_proba)
    return auc

if __name__ == "__main__":
    # Hyperparameter optimization
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=20)

    # Save best parameters
    with open("../results/classification_params.json", "w") as f:
        json.dump(study.best_params, f)
    print("Best classification parameters saved to ../results/classification_params.json")

    # Train final model with best parameters
    best_params = study.best_params
    train_data = pd.read_csv("../results/preprocessed_train.csv")
    X_cols = ["trq_measured", "oat", "mgt", "pa", "ias", "np", "ng", "oat_mgt", "np_ng"]
    X_train = train_data[X_cols]
    y_train = train_data["faulty"]

    classification_model = XGBClassifier(**best_params)
    classification_model.fit(X_train, y_train)

    # Save model
    joblib.dump(classification_model, "../results/classification_model.pkl")
    print("Classification model saved to ../results/classification_model.pkl")
