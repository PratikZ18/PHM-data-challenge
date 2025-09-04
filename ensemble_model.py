import pandas as pd
from sklearn.metrics import roc_auc_score
import joblib

def ensemble_predictions(test_data_path, classification_model_path, regression_model_paths, output_path):
    # Load test data and models
    test_data = pd.read_csv(test_data_path)
    classification_model = joblib.load(classification_model_path)
    regression_models = {
        0: joblib.load(regression_model_paths[0]),
        1: joblib.load(regression_model_paths[1]),
    }

    X_cols = ["trq_measured", "oat", "mgt", "pa", "ias", "np", "ng", "oat_mgt", "np_ng"]
    X_test = test_data[X_cols]

    # Classification predictions
    test_data["Class_Pred"] = classification_model.predict(X_test)
    test_data["Class_Proba"] = classification_model.predict_proba(X_test)[:, 1]

    # Regression predictions
    test_data["Regression_Pred"] = test_data.apply(
        lambda row: regression_models[row["Class_Pred"]].predict(row[X_cols].values.reshape(1, -1))[0],
        axis=1,
    )

    # Ensemble prediction logic
    test_data["Ensemble_Score"] = (
        0.7 * test_data["Class_Proba"] + 0.3 * test_data["Regression_Pred"]
    )

    # Save predictions
    test_data.to_csv(output_path, index=False)
    print(f"Ensemble predictions saved to {output_path}")

if __name__ == "__main__":
    ensemble_predictions(
        test_data_path="../results/preprocessed_test.csv",
        classification_model_path="../results/classification_model.pkl",
        regression_model_paths=[
            "../results/regression_model_cluster0.pkl",
            "../results/regression_model_cluster1.pkl",
        ],
        output_path="../results/test_predictions_ensemble.csv",
    )
