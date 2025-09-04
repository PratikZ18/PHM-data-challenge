from sklearn.metrics import roc_auc_score, roc_curve
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

def analyze_ensemble(predictions_path, ground_truth_path, output_path):
    """
    Analyze ensemble predictions and save ROC curve to a file.

    Args:
    - predictions_path (str): Path to validation predictions CSV.
    - ground_truth_path (str): Path to ground truth CSV.
    - output_path (str): Path to save the ROC curve plot.

    Returns:
    - None
    """
    # Load predictions and ground truth
    predictions = pd.read_csv(predictions_path)
    ground_truth = pd.read_csv(ground_truth_path)

    if "faulty" not in ground_truth.columns:
        raise KeyError("The 'faulty' column is missing in the ground truth file.")

    # Extract ground truth labels
    y_true = ground_truth["faulty"]

    # Ensemble predictions
    y_ensemble = predictions["Ensemble"]

    # Metrics
    auc = roc_auc_score(y_true, y_ensemble)
    print(f"Ensemble AUC: {auc}")

    # Plot ROC Curve
    fpr, tpr, _ = roc_curve(y_true, y_ensemble)
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f"AUC = {auc:.4f}")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Guess")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve - Ensemble")
    plt.legend(loc="lower right")
    plt.grid()

    # Save ROC Curve to file
    plt.savefig(output_path)
    print(f"Ensemble ROC curve saved to {output_path}")
    plt.close()

if __name__ == "__main__":
    analyze_ensemble(
        predictions_path="../results/validation_predictions.csv",
        ground_truth_path="../results/preprocessed_validation.csv",
        output_path="../results/ensemble_roc_curve.png"
    )
