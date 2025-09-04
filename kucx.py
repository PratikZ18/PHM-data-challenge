from fpdf import FPDF

# Create a PDF class instance
pdf = FPDF()
pdf.set_auto_page_break(auto=True, margin=15)
pdf.add_page()
pdf.set_font("Arial", size=12)

# Title
pdf.set_font("Arial", style="B", size=14)
pdf.cell(0, 10, "Final Report: Predictive Maintenance Model", ln=True, align="C")
pdf.ln(10)

# Student Info
pdf.set_font("Arial", style="B", size=14)
pdf.cell(0, 10, "Pratik Zade ME21B221", ln=True, align="C")
pdf.ln(10)

# pdf.set_font("Arial", size=12)
# pdf.cell(0, 10, "Student Name: Pratik ME21B221", ln=True)
# pdf.ln(10)

# Introduction
pdf.set_font("Arial", style="B", size=12)
pdf.cell(0, 10, "Introduction", ln=True)
pdf.set_font("Arial", size=12)
introduction = (
    "This project focuses on building a predictive maintenance model for industrial equipment. "
    "The objective is to identify faults and predict torque margins using machine learning techniques, "
    "integrated into a cohesive pipeline."
)
pdf.multi_cell(0, 10, introduction)
pdf.ln(5)

# Data Pipeline
pdf.set_font("Arial", style="B", size=12)
pdf.cell(0, 10, "Data Pipeline", ln=True)
data_pipeline = (
    "1. Data Preprocessing:\n"
    "   - Merge feature and label datasets for training.\n"
    "   - Generate derived features like `oat_mgt` and `np_ng` to capture variable interactions.\n"
    "   - Normalize numerical features using StandardScaler.\n"
    "   - Apply clustering to segment the data for better regression accuracy.\n\n"
    "2. Classification Model:\n"
    "   - Trained using RandomForestClassifier to predict equipment faults.\n"
    "   - Evaluated using the AUC metric and ROC curve.\n\n"
    "3. Regression Model:\n"
    "   - GradientBoostingRegressor predicts torque margins for each cluster.\n"
    "   - Evaluated with Mean Squared Error (MSE).\n\n"
    "4. Ensemble Framework:\n"
    "   - Combine classification probabilities and regression predictions.\n"
    "   - Save the predictions in an organized output file.\n"
)
pdf.multi_cell(0, 10, data_pipeline)
pdf.ln(5)

# Using the Model
pdf.set_font("Arial", style="B", size=12)
pdf.cell(0, 10, "Using the Model", ln=True)
usage = (
    "1. Input Data Requirements:\n"
    "   - Provide datasets in CSV format with all required features.\n"
    "   - Ensure features match those used during model training.\n\n"
    "2. Steps to Run the Pipeline:\n"
    "   - Execute `data_preprocessing.py` to prepare datasets.\n"
    "   - Run `classification_model.py` and `regression_model.py` for training.\n"
    "   - Execute `ensemble_model.py` to generate predictions.\n\n"
    "3. Output Files:\n"
    "   - Predictions: `test_predictions_ensemble.csv`\n"
    "   - Performance metrics: ROC and Precision-Recall curves in the `results` directory.\n"
)
pdf.multi_cell(0, 10, usage)
pdf.ln(5)

# Key Decisions
pdf.set_font("Arial", style="B", size=12)
pdf.cell(0, 10, "Key Decisions and Justifications", ln=True)
decisions = (
    "1. Feature Engineering:\n"
    "   - Introduced derived features to improve model accuracy.\n"
    "   - Incorporated domain-specific knowledge for feature selection.\n\n"
    "2. Model Selection:\n"
    "   - RandomForestClassifier for robustness in handling imbalanced data.\n"
    "   - GradientBoostingRegressor for its ability to handle non-linear relationships.\n\n"
    "3. Pipeline Structure:\n"
    "   - Preprocessing ensures consistent feature engineering.\n"
    "   - Separate classification and regression models enhance modularity.\n\n"
    "4. Metrics:\n"
    "   - Used AUC for classification as it captures overall performance.\n"
    "   - Adopted MSE for regression to quantify prediction accuracy."
)
pdf.multi_cell(0, 10, decisions)
pdf.ln(5)

# Results
pdf.set_font("Arial", style="B", size=12)
pdf.cell(0, 10, "Results", ln=True)
results = (
    "1. Classification:\n"
    "   - AUC Score: 0.997\n"
    "   - ROC Curve: Saved as `classification_roc_curve.png`\n\n"
    "2. Regression:\n"
    #"   - Regression MSE: [Dynamic Placeholder for MSE]\n"
    "   - Analysis plot saved to `regression_analysis_plot.png`\n\n"
    "3. Ensemble:\n"
    "   - Predictions saved in `test_predictions_ensemble.csv`\n"
)
pdf.multi_cell(0, 10, results)
pdf.ln(5)

# Challenges and Future Work
pdf.set_font("Arial", style="B", size=12)
pdf.cell(0, 10, "Challenges and Future Work", ln=True)
challenges = (
    "1. Challenges:\n"
    "   - Optimizing regression performance remains a priority.\n"
    "   - Ensemble integration needs refinement for better AUC.\n\n"
    "2. Future Directions:\n"
    "   - Hyperparameter tuning for regression models to reduce MSE.\n"
    "   - Testing advanced ensembling techniques like stacking.\n"
    "   - Incorporating more domain-specific features.\n"
)
pdf.multi_cell(0, 10, challenges)
pdf.ln(5)

# Conclusion
pdf.set_font("Arial", style="B", size=12)
pdf.cell(0, 10, "Conclusion", ln=True)
conclusion = (
    "This project provides a comprehensive pipeline for predictive maintenance. "
    "It combines robust feature engineering, classification, regression, and ensembling. "
    "Further optimizations will enhance the system's reliability and accuracy."
)
pdf.multi_cell(0, 10, conclusion)
pdf.ln(10)

# Save PDF
output_path = "../results/ME21B221_Report.pdf"
pdf.output(output_path)
