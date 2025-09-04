import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve, precision_recall_curve, auc
import matplotlib.pyplot as plt

plt.switch_backend('Agg')  # Avoid interactive mode

def analyze_classification(predictions_path, ground_truth_path, output_roc_path, output_pr_path):
    # Load predictions and ground truth
    predictions = pd.read_csv(predictions_path)
    ground_truth = pd.read_csv(ground_truth_path)

    # Ensure 'faulty' column exists in ground truth
    if "faulty" not in ground_truth.columns:
        raise KeyError("The 'faulty' column is missing in the ground truth file.")

    y_true = ground_truth["faulty"]
    y_pred_proba = predictions["Class_Proba"]

    # Compute ROC AUC
    if len(y_true.unique()) < 2:
        raise ValueError("Only one class present in y_true. ROC AUC score is not defined in that case.")
    auc_roc = roc_auc_score(y_true, y_pred_proba)

    # Compute ROC Curve
    fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
    plt.figure()
    plt.plot(fpr, tpr, label=f"ROC Curve (AUC = {auc_roc:.2f})")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend(loc="lower right")
    plt.grid()
    plt.savefig(output_roc_path)
    print(f"ROC curve saved to {output_roc_path}")
    plt.close()

    # Compute Precision-Recall Curve
    precision, recall, _ = precision_recall_curve(y_true, y_pred_proba)
    auc_pr = auc(recall, precision)
    plt.figure()
    plt.plot(recall, precision, label=f"PR Curve (AUC = {auc_pr:.2f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.legend(loc="lower right")
    plt.grid()
    plt.savefig(output_pr_path)
    print(f"Precision-Recall curve saved to {output_pr_path}")
    plt.close()


if __name__ == "__main__":
    analyze_classification(
        predictions_path="../results/validation_predictions.csv",
        ground_truth_path="../results/preprocessed_validation.csv",
        output_roc_path="../results/classification_roc_curve.png",
        output_pr_path="../results/precision_recall_curve.png"
    )
