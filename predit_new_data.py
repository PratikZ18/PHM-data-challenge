import pandas as pd
import joblib

def preprocess_new_data(input_path, output_path):
    """
    Preprocess the new dataset by applying the same feature engineering steps as training data.
    """
    # Load the new dataset
    data = pd.read_csv(input_path)

    # Feature engineering
    data["oat_mgt"] = data["oat"] * data["mgt"]
    data["np_ng"] = data["np"] * data["ng"]

    # Save preprocessed data
    data.to_csv(output_path, index=False)
    print(f"Preprocessed new data saved to {output_path}")
    return data


def predict_new_data(input_path, output_path, classification_model_path, regression_model_cluster1_path, regression_model_cluster2_path):
    """
    Predicts on new dataset using the trained classification and regression models.

    Args:
    - input_path: Path to the preprocessed new dataset.
    - output_path: Path to save predictions.
    - classification_model_path: Path to the trained classification model.
    - regression_model_cluster1_path: Path to the trained regression model for Cluster 1.
    - regression_model_cluster2_path: Path to the trained regression model for Cluster 2.

    Returns:
    - None
    """
    # Load the preprocessed data
    data = pd.read_csv(input_path)
    X_cols = ["trq_measured", "oat", "mgt", "pa", "ias", "np", "ng", "oat_mgt", "np_ng"]
    X = data[X_cols]

    # Load trained models
    classification_model = joblib.load(classification_model_path)
    regression_model_cluster1 = joblib.load(regression_model_cluster1_path)
    regression_model_cluster2 = joblib.load(regression_model_cluster2_path)

    # Predict classification (faulty or not)
    data["Class_Pred"] = classification_model.predict(X)
    data["Class_Proba"] = classification_model.predict_proba(X)[:, 1]

    # Separate data for regression predictions based on classification
    cluster1_data = data[data["Class_Pred"] == 0]
    cluster2_data = data[data["Class_Pred"] == 1]

    # Predict regression for each cluster
    cluster1_data["Regression_Pred"] = regression_model_cluster1.predict(cluster1_data[X_cols])
    cluster2_data["Regression_Pred"] = regression_model_cluster2.predict(cluster2_data[X_cols])

    # Combine results
    predictions = pd.concat([cluster1_data, cluster2_data], axis=0)
    predictions.to_csv(output_path, index=False)
    print(f"Predictions saved to {output_path}")


if __name__ == "__main__":
    # Paths
    new_data_path = "../data/new_data.csv"  # Path to new dataset
    preprocessed_data_path = "../results/preprocessed_new_data.csv"  # Preprocessed new data
    predictions_output_path = "../results/new_data_predictions.csv"  # Output predictions

    # Model paths
    classification_model_path = "../results/classification_model.pkl"
    regression_model_cluster1_path = "../results/regression_model_cluster1.pkl"
    regression_model_cluster2_path = "../results/regression_model_cluster2.pkl"

    # Preprocess new data
    preprocess_new_data(new_data_path, preprocessed_data_path)

    # Predict on new data
    predict_new_data(
        input_path=preprocessed_data_path,
        output_path=predictions_output_path,
        classification_model_path=classification_model_path,
        regression_model_cluster1_path=regression_model_cluster1_path,
        regression_model_cluster2_path=regression_model_cluster2_path
    )
