"""
03_PCA and t-SNE Script for FactDistribucion
"""
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import joblib

TARGET = "TiempoEntregaPromedio"

def run():
    print("--- Running PCA and t-SNE ---")
    if not os.path.exists("data/dataset_processed.csv"):
        print("Processed dataset not found. Run preprocessing first.")
        return
        
    df = pd.read_csv("data/dataset_processed.csv")
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    
    # 1. PCA
    # Limit component count to feature count
    n_components = min(X.shape[1], 10)
    pca = PCA(n_components=n_components)
    X_pca = pca.fit_transform(X)
    
    # Save PCA model
    os.makedirs("models", exist_ok=True)
    joblib.dump(pca, "models/pca.pkl")
    
    # Plot explained variance
    os.makedirs("images", exist_ok=True)
    plt.figure(figsize=(8, 5))
    plt.bar(range(1, n_components + 1), pca.explained_variance_ratio_, alpha=0.6, align='center', label='Individual variance')
    plt.step(range(1, n_components + 1), np.cumsum(pca.explained_variance_ratio_), where='mid', label='Cumulative variance')
    plt.ylabel('Explained variance ratio')
    plt.xlabel('Principal component index')
    plt.title('Explained Variance by PCA Components')
    plt.legend(loc='best')
    plt.tight_layout()
    plt.savefig("images/pca.png")
    plt.close()
    print("PCA completed and saved to models/pca.pkl, plot saved to images/pca.png")
    
    # 2. t-SNE
    # Sample data to make it faster
    sample_size = min(len(df), 1000)
    df_sample = df.sample(n=sample_size, random_state=42)
    X_sample = df_sample.drop(columns=[TARGET])
    y_sample = df_sample[TARGET]
    
    print(f"Running t-SNE on sample of size {sample_size}...")
    tsne = TSNE(n_components=2, perplexity=30, random_state=42, max_iter=1000)
    X_tsne = tsne.fit_transform(X_sample)
    
    plt.figure(figsize=(8, 6))
    if df[TARGET].nunique() <= 5:
        # Categorical or small unique values
        scatter = plt.scatter(X_tsne[:, 0], X_tsne[:, 1], c=y_sample, cmap='Set1', alpha=0.8, edgecolors='w')
        plt.legend(*scatter.legend_elements(), title=TARGET)
    else:
        # Continuous target, color map gradient
        scatter = plt.scatter(X_tsne[:, 0], X_tsne[:, 1], c=y_sample, cmap='viridis', alpha=0.8)
        plt.colorbar(scatter, label=TARGET)
        
    plt.title("t-SNE Visualization of Feature Space")
    plt.tight_layout()
    plt.savefig("images/tsne.png")
    plt.close()
    print("t-SNE completed, plot saved to images/tsne.png")

if __name__ == "__main__":
    run()
