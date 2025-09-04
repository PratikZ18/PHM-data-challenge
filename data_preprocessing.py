import pandas as pd
from sklearn.preprocessing import StandardScaler

def preprocess_data(X_path, y_path, output_path):
    # Load feature data
    X = pd.read_csv(X_path)
    if y_path:
        y = pd.read_csv(y_path)
        X = X.merge(y, on="id", how="left")

    # Feature engineering
    X["oat_mgt"] = X["oat"] * X["mgt"]
    X["np_ng"] = X["np"] * X["ng"]

    # Scaling numerical features
    numerical_cols = ["trq_measured", "oat", "mgt", "pa", "ias", "np", "ng", "oat_mgt", "np_ng"]
    scaler = StandardScaler()
    X[numerical_cols] = scaler.fit_transform(X[numerical_cols])

    X.to_csv(output_path, index=False)
    print(f"Preprocessed data saved to {output_path}")

if __name__ == "__main__":
    preprocess_data("../data/X_train.csv", "../data/y_train.csv", "../results/preprocessed_train.csv")
    preprocess_data("../data/X_validation.csv", "../data/y_train.csv", "../results/preprocessed_validation.csv")
    preprocess_data("../data/X_test.csv", None, "../results/preprocessed_test.csv")
