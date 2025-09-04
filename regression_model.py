import pandas as pd
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error
import joblib
import optuna
import json

def objective(trial, cluster):
    # Load training data
    train_data = pd.read_csv("../results/preprocessed_train.csv")
    X_cols = ["trq_measured", "oat", "mgt", "pa", "ias", "np", "ng", "oat_mgt", "np_ng"]
    cluster_data = train_data[train_data["faulty"] == cluster]
    X_train = cluster_data[X_cols]
    y_train = cluster_data["trq_margin"]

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

    # Train regression model
    model = XGBRegressor(**params)
    model.fit(X_train, y_train)

    # Evaluate with MSE
    y_pred = model.predict(X_train)
    mse = mean_squared_error(y_train, y_pred)
    return mse

if __name__ == "__main__":
    for cluster in [0, 1]:
        # Hyperparameter optimization
        study = optuna.create_study(direction="minimize")
        study.optimize(lambda trial: objective(trial, cluster), n_trials=20)

        # Save best parameters
        params_path = f"../results/regression_params_cluster{cluster}.json"
        with open(params_path, "w") as f:
            json.dump(study.best_params, f)
        print(f"Best regression parameters for cluster {cluster} saved to {params_path}")

        # Train final model with best parameters
        train_data = pd.read_csv("../results/preprocessed_train.csv")
        X_cols = ["trq_measured", "oat", "mgt", "pa", "ias", "np", "ng", "oat_mgt", "np_ng"]
        cluster_data = train_data[train_data["faulty"] == cluster]
        X_train = cluster_data[X_cols]
        y_train = cluster_data["trq_margin"]

        best_params = study.best_params
        regression_model = XGBRegressor(**best_params)
        regression_model.fit(X_train, y_train)

        # Save model
        model_path = f"../results/regression_model_cluster{cluster}.pkl"
        joblib.dump(regression_model, model_path)
        print(f"Regression model saved to {model_path}")
