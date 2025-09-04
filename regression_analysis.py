import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import mean_squared_error

# Use non-interactive backend
plt.switch_backend('Agg')

def analyze_regression(predictions_path, ground_truth_path, output_path):
    """
    Analyze regression predictions and save results as plots.

    Args:
    - predictions_path (str): Path to regression predictions CSV.
    - ground_truth_path (str): Path to ground truth CSV.
    - output_path (str): Path to save the regression plot.

    Returns:
    - None
    """
    # Load predictions and ground truth
    predictions = pd.read_csv(predictions_path)
    ground_truth = pd.read_csv(ground_truth_path)

    # Ensure the required columns exist
    if "trq_margin" not in ground_truth.columns:
        raise KeyError("The 'trq_margin' column is missing in the ground truth file.")

    # Extract ground truth and predictions
    y_true = ground_truth["trq_margin"]
    y_pred = predictions["Regression"]

    # Compute Mean Squared Error
    mse = mean_squared_error(y_true, y_pred)
    print(f"Regression MSE: {mse}")

    # Plot true vs predicted values
    plt.figure(figsize=(8, 6))
    plt.scatter(y_true, y_pred, alpha=0.6, edgecolors="k", label="Predictions")
    plt.plot([min(y_true), max(y_true)], [min(y_true), max(y_true)], color="red", linestyle="--", label="Ideal Fit")
    plt.xlabel("True Values (trq_margin)")
    plt.ylabel("Predicted Values (Regression_Pred)")
    plt.title("True vs Predicted Torque Margins")
    plt.legend()
    plt.grid()

    # Save the plot
    plt.savefig(output_path)
    print(f"Regression analysis plot saved to {output_path}")
    plt.close()

if __name__ == "__main__":
    analyze_regression(
        predictions_path="../results/validation_predictions.csv",
        ground_truth_path="../results/preprocessed_validation.csv",
        output_path="../results/regression_analysis_plot.png"
    )
