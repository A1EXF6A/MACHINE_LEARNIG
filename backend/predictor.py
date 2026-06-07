import os
import joblib
import pandas as pd
import numpy as np
import json

BASE_DIR = r"d:\universidad\septimo\IDN\PRO\PROYECTO"

def load_collection_models(collection_name):
    col_dir = os.path.join(BASE_DIR, collection_name)
    models_dir = os.path.join(col_dir, "models")
    
    scaler = joblib.load(os.path.join(models_dir, "scaler.pkl"))
    encoders = joblib.load(os.path.join(models_dir, "label_encoder.pkl"))
    feature_cols = joblib.load(os.path.join(models_dir, "feature_cols.pkl"))
    
    rf_model = joblib.load(os.path.join(models_dir, "rf_model.pkl"))
    
    nn_model = None
    if os.path.exists(os.path.join(models_dir, "nn_model.pkl")):
        nn_model = joblib.load(os.path.join(models_dir, "nn_model.pkl"))
        
    return scaler, encoders, feature_cols, rf_model, nn_model

def get_explanation(collection_name, task_type, prediction, proba=None, metrics=None):
    # Genera una explicación textual amigable y no técnica del resultado
    if task_type == "classification":
        # FactInventario
        prob_val = proba[1] if proba is not None else 0.5
        prob_pct = int(prob_val * 100)
        
        if prediction == 1:
            return {
                "interpretation": f"El modelo estima una probabilidad de {prob_pct}% de que el inventario requiera reposición inmediata.",
                "confidence_label": "Alta" if prob_val > 0.8 else "Media" if prob_val > 0.5 else "Baja",
                "confidence_value": prob_pct,
                "status": "warning" if prob_val > 0.5 else "info"
            }
        else:
            prob_ok = 100 - prob_pct
            return {
                "interpretation": f"El stock actual es suficiente. El modelo estima un {prob_ok}% de probabilidad de que NO se necesite reposición.",
                "confidence_label": "Alta" if prob_ok > 0.8 else "Media" if prob_ok > 0.5 else "Baja",
                "confidence_value": prob_ok,
                "status": "success"
            }
    else:
        # Regresión
        r2 = metrics.get("r2", 0.8) if metrics else 0.8
        mae = metrics.get("mae", 0.0) if metrics else 0.0
        confidence_pct = int(max(min(r2 * 100, 99.0), 50.0))
        
        pred_formatted = f"${prediction:,.2f}"
        mae_formatted = f"${mae:,.2f}"
        
        if collection_name == "FactAbastecimiento":
            pred_days = f"{prediction:.1f} días"
            mae_days = f"{mae:.1f} días"
            return {
                "interpretation": f"El tiempo estimado de entrega para este abastecimiento es de {pred_days} (margen de error de ±{mae_days}).",
                "confidence_label": "Alta" if r2 > 0.8 else "Media" if r2 > 0.6 else "Baja",
                "confidence_value": confidence_pct,
                "status": "info"
            }
        elif collection_name == "FactDistribucion":
            pred_days = f"{prediction:.1f} días"
            mae_days = f"{mae:.1f} días"
            return {
                "interpretation": f"El promedio estimado del tiempo de entrega de distribución es de {pred_days} (error de ±{mae_days}).",
                "confidence_label": "Alta" if r2 > 0.8 else "Media" if r2 > 0.6 else "Baja",
                "confidence_value": confidence_pct,
                "status": "info"
            }
        elif collection_name == "FactFabricacion":
            return {
                "interpretation": f"El costo estimado de fabricación para este lote es de {pred_formatted} (margen de error de ±{mae_formatted}).",
                "confidence_label": "Alta" if r2 > 0.8 else "Media" if r2 > 0.6 else "Baja",
                "confidence_value": confidence_pct,
                "status": "success" if prediction < 1000 else "warning"
            }
        elif collection_name in ["FactVentas", "FactVentasCombo"]:
            if prediction > 0:
                return {
                    "interpretation": f"Se estima una transacción rentable con un Margen Neto de {pred_formatted} (margen de error de ±{mae_formatted}).",
                    "confidence_label": "Alta" if r2 > 0.8 else "Media" if r2 > 0.6 else "Baja",
                    "confidence_value": confidence_pct,
                    "status": "success"
                }
            else:
                return {
                    "interpretation": f"¡Alerta! Se prevé un margen neto negativo (pérdida) de {pred_formatted} en esta operación.",
                    "confidence_label": "Alta" if r2 > 0.8 else "Media" if r2 > 0.6 else "Baja",
                    "confidence_value": confidence_pct,
                    "status": "warning"
                }
        else:
            return {
                "interpretation": f"La predicción estimada es de {prediction:.2f} con una precisión general de validación (R²) del {confidence_pct}%.",
                "confidence_label": "Media",
                "confidence_value": confidence_pct,
                "status": "info"
            }

def predict_single(collection_name, model_type, raw_inputs):
    # 1. Cargar modelos y transformaciones
    scaler, encoders, feature_cols, rf_model, nn_model = load_collection_models(collection_name)
    model = nn_model if model_type == "nn" and nn_model is not None else rf_model
    
    # 2. Cargar metadata y métricas
    metrics = {}
    metrics_path = os.path.join(BASE_DIR, collection_name, "reports", "metrics.json")
    if os.path.exists(metrics_path):
        with open(metrics_path, "r") as f:
            metrics_all = json.load(f)
            metrics = metrics_all.get(model_type, {})
            
    # Leer tipo de tarea
    task_type = "regression"
    schema_path = os.path.join(BASE_DIR, "backend", "schema_info.json")
    if os.path.exists(schema_path):
        with open(schema_path, "r") as f:
            schema = json.load(f)
            task_type = schema.get(collection_name, {}).get("task_type", "regression")
            # Fallback a clasificacion si es FactInventario
            if collection_name == "FactInventario":
                task_type = "classification"
                
    # 3. Preprocesar los campos de entrada
    # Creamos un registro base con los nombres de características del scaler
    numeric_features = list(scaler.feature_names_in_)
    
    # Preparamos un diccionario final para alimentar la predicción
    processed_row = {}
    
    # A. Manejar variables numéricas (Escalado)
    numeric_values = []
    for f in numeric_features:
        # Obtener valor crudo, sino usar default
        val = raw_inputs.get(f, 0)
        # Si se pasa como string vacío o None
        if val == "" or val is None:
            val = 0
        numeric_values.append(float(val))
        
    # Crear df numérico temporal para escalar
    temp_df_num = pd.DataFrame([numeric_values], columns=numeric_features)
    scaled_values = scaler.transform(temp_df_num)[0]
    
    for idx, f in enumerate(numeric_features):
        processed_row[f] = scaled_values[idx]
        
    # B. Manejar variables categóricas de alta cardinalidad (LabelEncoder)
    for col_name, enc in encoders.items():
        val = str(raw_inputs.get(col_name, "Desconocido"))
        if isinstance(enc, dict):
            # Ordinal
            code = enc.get(val, -1)
        else:
            # LabelEncoder
            try:
                # Comprobar si el valor existe en las clases entrenadas
                if val in enc.classes_:
                    code = int(enc.transform([val])[0])
                else:
                    # Fallback si el valor no está en el LabelEncoder
                    if "Desconocido" in enc.classes_:
                        code = int(enc.transform(["Desconocido"])[0])
                    else:
                        code = 0
            except Exception as e:
                code = 0
        processed_row[col_name] = code
        
    # C. Manejar variables categóricas de baja cardinalidad (One-Hot dummy columns)
    # Buscamos en feature_cols cuáles son dummies
    dummy_cols = [c for c in feature_cols if c not in numeric_features and c not in encoders]
    
    # Para cada dummy column, deducimos su valor.
    # Por ejemplo, si la dummy es "Producto.Categoria_Clothing", la variable original es "Producto.Categoria".
    # Su valor se activa si raw_inputs["Producto.Categoria"] == "Clothing"
    for dummy in dummy_cols:
        activated = 0
        # Intentamos deducir el parent y el target suffix
        for parent_prefix in ["Tiempo.NombreMes", "Producto.Categoria", "Producto.Subcategoria", "Producto.TipoProducto", 
                               "Producto.Temporada", "Proveedor.TipoProveedor", "Proveedor.CategoriaProveedor", 
                               "Tiempo.EsFinDeSemana", "Cliente.SegmentoCliente", "Cliente.Generacion", "Cliente.EstadoCivil",
                               "Canal.TipoCanal", "Canal.Plataforma", "Campania.NombreCampania", "Campania.TipoCampania",
                               "Campania.FechaInicio", "Campania.FechaFin", "MetodoEnvio.NombreMetodoEnvio", "Ubicacion.Pais", "Ubicacion.ZonaComercial"]:
            if dummy.startswith(parent_prefix + "_"):
                suffix_val = dummy[len(parent_prefix)+1:]
                user_val = str(raw_inputs.get(parent_prefix, ""))
                if user_val == suffix_val:
                    activated = 1
                break
        processed_row[dummy] = activated

    # 4. Alinear columnas con el feature_cols original en el orden exacto
    final_features = []
    for col in feature_cols:
        final_features.append(processed_row.get(col, 0))
        
    # Crear matriz final para predecir
    X_pred = np.array([final_features])
    
    # 5. Predecir
    prediction = model.predict(X_pred)[0]
    
    # Obtener probabilidad o confianza
    proba = None
    confidence = 0.8
    if task_type == "classification":
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X_pred)[0].tolist()
            prediction_class = int(prediction)
        else:
            # Fallback para NN si solo tiene predict (ej. regresión o clasificación binaria sin proba)
            # En scikit-learn, MLPClassifier siempre tiene predict_proba, pero por si acaso:
            prediction_class = int(prediction)
            proba = [1.0 - float(prediction), float(prediction)]
        
        # Clase predicha
        pred_val = prediction_class
    else:
        # Regresión
        pred_val = float(prediction)
        
    explanation = get_explanation(collection_name, task_type, pred_val, proba, metrics)
    
    return {
        "collection": collection_name,
        "model_type": model_type,
        "task_type": task_type,
        "prediction": pred_val,
        "probabilities": proba,
        "explanation": explanation
    }
