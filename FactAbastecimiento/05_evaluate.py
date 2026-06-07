"""
05_Evaluate Models Script for FactAbastecimiento
"""
import os
import joblib
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score

TARGET = "TiempoEntregaDias"
TASK_TYPE = "regression"

def run():
    print("--- Running Evaluation ---")
    if not os.path.exists("data/X_test.csv"):
        print("Test split not found. Run training first.")
        return
        
    X_test = pd.read_csv("data/X_test.csv")
    y_test = pd.read_csv("data/y_test.csv")[TARGET]
    
    # Load models
    nn_model = None
    if os.path.exists("models/nn_model.keras"):
        try:
            import tensorflow as tf
            nn_model = tf.keras.models.load_model("models/nn_model.keras")
            is_keras = True
        except:
            is_keras = False
    elif os.path.exists("models/nn_model.pkl"):
        nn_model = joblib.load("models/nn_model.pkl")
        is_keras = False
        
    rf_model = joblib.load("models/rf_model.pkl")
    
    os.makedirs("reports", exist_ok=True)
    os.makedirs("images", exist_ok=True)
    
    metrics = {}
    
    # 1. Evaluate NN
    if nn_model is not None:
        if is_keras:
            y_pred_nn = nn_model.predict(X_test).flatten()
            if TASK_TYPE == "classification":
                y_pred_nn_class = (y_pred_nn > 0.5).astype(int)
        else:
            y_pred_nn = nn_model.predict(X_test)
            if TASK_TYPE == "classification":
                y_pred_nn_class = y_pred_nn
                # Get probabilities if possible
                try:
                    y_prob_nn = nn_model.predict_proba(X_test)[:, 1]
                except:
                    y_prob_nn = y_pred_nn
            
        if TASK_TYPE == "regression":
            metrics["nn"] = {
                "mse": float(mean_squared_error(y_test, y_pred_nn)),
                "mae": float(mean_absolute_error(y_test, y_pred_nn)),
                "r2": float(r2_score(y_test, y_pred_nn))
            }
        else:
            metrics["nn"] = {
                "accuracy": float(accuracy_score(y_test, y_pred_nn_class)),
                "precision": float(precision_score(y_test, y_pred_nn_class, zero_division=0)),
                "recall": float(recall_score(y_test, y_pred_nn_class, zero_division=0)),
                "f1": float(f1_score(y_test, y_pred_nn_class, zero_division=0)),
                "roc_auc": float(roc_auc_score(y_test, y_prob_nn if not is_keras else y_pred_nn))
            }
            
    # 2. Evaluate RF
    y_pred_rf = rf_model.predict(X_test)
    if TASK_TYPE == "regression":
        metrics["rf"] = {
            "mse": float(mean_squared_error(y_test, y_pred_rf)),
            "mae": float(mean_absolute_error(y_test, y_pred_rf)),
            "r2": float(r2_score(y_test, y_pred_rf))
        }
    else:
        y_prob_rf = rf_model.predict_proba(X_test)[:, 1]
        metrics["rf"] = {
            "accuracy": float(accuracy_score(y_test, y_pred_rf)),
            "precision": float(precision_score(y_test, y_pred_rf, zero_division=0)),
            "recall": float(recall_score(y_test, y_pred_rf, zero_division=0)),
            "f1": float(f1_score(y_test, y_pred_rf, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_test, y_prob_rf))
        }
        
    # Save metrics JSON
    with open("reports/metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)
    print("Metrics saved to reports/metrics.json")
    
    # Write reports
    report_file = "reports/classification_report.txt" if TASK_TYPE == "classification" else "reports/regression_report.txt"
    with open(report_file, "w") as f:
        f.write("=========================================\n")
        f.write(f"Model Evaluation Report for FactAbastecimiento\n")
        f.write("=========================================\n\n")
        for model_name, model_metrics in metrics.items():
            f.write(f"--- {model_name.upper()} ---\n")
            for metric_name, val in model_metrics.items():
                f.write(f"{metric_name}: {val:.4f}\n")
            f.write("\n")
    print(f"Report saved to {report_file}")
            
    # 3. Save evaluation plots
    plt.figure(figsize=(10, 5))
    if TASK_TYPE == "classification":
        # Draw Confusion Matrix Heatmap for RF
        cm = confusion_matrix(y_test, y_pred_rf)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.title('Random Forest Confusion Matrix')
        plt.tight_layout()
        plt.savefig("images/confusion_matrix.png")
    else:
        # Scatter Plot Actual vs Predicted for RF
        plt.scatter(y_test, y_pred_rf, color='blue', alpha=0.5, label='RF Predictions')
        plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--', lw=2)
        plt.xlabel('Actual')
        plt.ylabel('Predicted')
        plt.title('Actual vs Predicted (Random Forest)')
        plt.legend()
        plt.tight_layout()
        plt.savefig("images/confusion_matrix.png") # Match required filename
    plt.close()
    print("Evaluation plot saved to images/confusion_matrix.png")

if __name__ == "__main__":
    run()
