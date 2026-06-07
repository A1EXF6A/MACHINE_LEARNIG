"""
04_Train Neural Network (and RF) Script for FactDistribucion
"""
import os
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.neural_network import MLPRegressor, MLPClassifier

# Setup Logger
import logging
os.makedirs("logs", exist_ok=True)
logging.basicConfig(filename="logs/training.log", level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

TARGET = "TiempoEntregaPromedio"
TASK_TYPE = "regression"

def run():
    logging.info("--- Starting Training Pipeline ---")
    print("--- Training Models ---")
    if not os.path.exists("data/dataset_processed.csv"):
        print("Processed dataset not found. Run preprocessing first.")
        return
        
    df = pd.read_csv("data/dataset_processed.csv")
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Save splits for evaluation
    X_test.to_csv("data/X_test.csv", index=False)
    y_test.to_frame().to_csv("data/y_test.csv", index=False)
    
    # 1. Train Neural Network (MLP fallback)
    logging.info(f"Training Neural Network (MLP) for {TASK_TYPE}")
    print("Training Neural Network...")
    
    # Try importing keras/tensorflow dynamically
    try:
        import tensorflow as tf
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
        from tensorflow.keras.callbacks import EarlyStopping
        
        logging.info("TensorFlow/Keras detected. Building deep learning model.")
        
        model = Sequential()
        model.add(Dense(128, input_dim=X_train.shape[1], activation='relu'))
        model.add(BatchNormalization())
        model.add(Dropout(0.2))
        model.add(Dense(64, activation='relu'))
        model.add(BatchNormalization())
        model.add(Dropout(0.2))
        model.add(Dense(32, activation='relu'))
        
        if TASK_TYPE == "regression":
            model.add(Dense(1, activation='linear'))
            model.compile(optimizer='adam', loss='mean_squared_error', metrics=['mae'])
        else:
            model.add(Dense(1, activation='sigmoid'))
            model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
            
        early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
        model.fit(X_train, y_train, validation_split=0.2, epochs=50, batch_size=128, callbacks=[early_stop], verbose=0)
        
        model.save("models/nn_model.keras")
        logging.info("Neural Network trained using Keras and saved to models/nn_model.keras")
        print("Saved Keras model to models/nn_model.keras")
    except Exception as e:
        logging.info(f"TensorFlow not available or error occurred ({e}). Falling back to scikit-learn MLP.")
        print("TensorFlow not available. Using scikit-learn MLP fallback...")
        
        if TASK_TYPE == "regression":
            nn = MLPRegressor(hidden_layer_sizes=(128, 64, 32), max_iter=200, random_state=42, early_stopping=True)
        else:
            nn = MLPClassifier(hidden_layer_sizes=(128, 64, 32), max_iter=200, random_state=42, early_stopping=True)
            
        nn.fit(X_train, y_train)
        joblib.dump(nn, "models/nn_model.pkl")
        logging.info("Neural Network (MLP) trained using sklearn and saved to models/nn_model.pkl")
        print("Saved sklearn MLP model to models/nn_model.pkl")
        
    # 2. Train Random Forest (Baseline)
    logging.info(f"Training Random Forest for {TASK_TYPE}")
    print("Training Random Forest...")
    if TASK_TYPE == "regression":
        rf = RandomForestRegressor(n_estimators=100, max_depth=12, random_state=42)
    else:
        rf = RandomForestClassifier(n_estimators=100, max_depth=12, random_state=42)
        
    rf.fit(X_train, y_train)
    joblib.dump(rf, "models/rf_model.pkl")
    logging.info("Random Forest trained and saved to models/rf_model.pkl")
    print("Saved Random Forest to models/rf_model.pkl")
    logging.info("Training pipeline completed successfully.")

if __name__ == "__main__":
    run()
