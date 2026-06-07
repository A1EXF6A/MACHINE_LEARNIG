"""
02_EDA Script for FactAbastecimiento
"""
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

TARGET = "TiempoEntregaDias"

def run():
    print("--- Running EDA ---")
    if not os.path.exists("data/dataset_processed.csv"):
        print("Processed dataset not found. Run preprocessing first.")
        return
        
    df = pd.read_csv("data/dataset_processed.csv")
    
    # Create directories
    os.makedirs("reports", exist_ok=True)
    os.makedirs("images", exist_ok=True)
    
    # 1. Generate text report
    with open("reports/eda_report.txt", "w") as f:
        f.write("=========================================\n")
        f.write(f"EDA Report for FactAbastecimiento\n")
        f.write("=========================================\n\n")
        f.write(f"Dataset Shape: {df.shape}\n\n")
        f.write("Columns in dataset:\n")
        for col in df.columns:
            f.write(f" - {col} ({df[col].dtype})\n")
        f.write("\nMissing Values Summary:\n")
        f.write(df.isnull().sum().to_string())
        f.write("\n\nDescriptive Statistics:\n")
        f.write(df.describe().to_string())
        
        # Pearson correlations with target
        if df[TARGET].dtype in [np.number, bool, np.int64, np.int32, np.float64, np.float32]:
            f.write("\n\nCorrelations with Target:\n")
            corrs = df.corr()[TARGET].sort_values(ascending=False)
            f.write(corrs.to_string())
            
    print("EDA report saved to reports/eda_report.txt")
    
    # 2. Generate correlation matrix plot
    plt.figure(figsize=(12, 10))
    # Select a subset of features if too large
    corr_cols = df.columns.tolist()
    if len(corr_cols) > 20:
        # Top 15 correlated with target + target
        corrs = df.corr()[TARGET].abs().sort_values(ascending=False)
        corr_cols = corrs.index[:20].tolist()
        
    sns.heatmap(df[corr_cols].corr(), annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5)
    plt.title("Correlation Matrix (Top Features)")
    plt.tight_layout()
    plt.savefig("images/correlation_matrix.png")
    plt.close()
    
    # 3. Generate distributions plot
    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    sns.histplot(df[TARGET], kde=True, color="teal")
    plt.title(f"Distribution of Target: {TARGET}")
    
    # Plot top numeric feature
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if TARGET in numeric_cols:
        numeric_cols.remove(TARGET)
    if numeric_cols:
        plt.subplot(1, 2, 2)
        top_feat = df.corr()[TARGET].abs().drop(TARGET, errors="ignore").idxmax()
        if pd.isna(top_feat):
            top_feat = numeric_cols[0]
        sns.histplot(df[top_feat], kde=True, color="coral")
        plt.title(f"Distribution of Top Feature: {top_feat}")
        
    plt.tight_layout()
    plt.savefig("images/distributions.png")
    plt.close()
    print("Plots saved to images/correlation_matrix.png and images/distributions.png")

if __name__ == "__main__":
    run()
