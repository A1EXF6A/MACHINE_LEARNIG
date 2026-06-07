import os
import json
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Dict, Any

from predictor import predict_single

app = FastAPI(
    title="ML Multimodel Prediction System API",
    description="Backend API for predicting and analyzing ML models across BIKES company datasets.",
    version="1.0.0"
)

# Enable CORS for frontend development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = r"d:\universidad\septimo\IDN\PRO\PROYECTO"
COLLECTIONS_METADATA = {
    "FactAbastecimiento": {
        "displayName": "Abastecimiento de Proveedores",
        "description": "Predicción de tiempos de entrega (días) de compras a proveedores. Permite anticipar retrasos y optimizar la cadena de suministro.",
        "icon": "local_shipping",
        "color": "#1e88e5"
    },
    "FactDistribucion": {
        "displayName": "Distribución a Sucursales",
        "description": "Estimación del tiempo promedio de distribución de pedidos hacia tiendas físicas y almacenes utilizando el método de envío y ubicación.",
        "icon": "alt_route",
        "color": "#00acc1"
    },
    "FactFabricacion": {
        "displayName": "Costos de Fabricación",
        "description": "Predicción del costo total de fabricación de lotes de productos y componentes, ideal para optimizar márgenes operativos de planta.",
        "icon": "precision_manufacturing",
        "color": "#43a047"
    },
    "FactInventario": {
        "displayName": "Control de Inventario",
        "description": "Identificación de productos y sucursales en riesgo de desabastecimiento, alertando de forma proactiva si se requiere reposición urgente.",
        "icon": "inventory",
        "color": "#fb8c00"
    },
    "FactVentas": {
        "displayName": "Rentabilidad de Ventas",
        "description": "Estimación del margen neto obtenido en ventas individuales, evaluando el canal, plataforma, cliente y descuentos aplicados.",
        "icon": "monetization_on",
        "color": "#e53935"
    },
    "FactVentasCombo": {
        "displayName": "Ventas en Combo",
        "description": "Análisis y predicción del margen neto residual al comercializar combinaciones integrales de dos o más productos en el catálogo.",
        "icon": "auto_awesome_motion",
        "color": "#8e24aa"
    }
}

class PredictionRequest(BaseModel):
    collection: str
    model: str
    features: Dict[str, Any]

@app.get("/api/collections")
async def get_collections():
    schema_path = os.path.join(BASE_DIR, "backend", "schema_info.json")
    if not os.path.exists(schema_path):
        raise HTTPException(status_code=500, detail="Schema metadata file not found. Run schema generator first.")
        
    with open(schema_path, "r") as f:
        schema = json.load(f)
        
    result = []
    for col, meta in COLLECTIONS_METADATA.items():
        if col in schema:
            col_schema = schema[col]
            
            # Load actual metrics
            metrics_path = os.path.join(BASE_DIR, col, "reports", "metrics.json")
            metrics = {}
            if os.path.exists(metrics_path):
                with open(metrics_path, "r") as mf:
                    metrics = json.load(mf)
            
            # Count variables
            num_vars = len(col_schema.get("raw_features", {}))
            
            # Get model type
            task_type = col_schema.get("task_type", "regression")
            if col == "FactInventario":
                task_type = "classification"
                
            # Get typical accuracy/F1 score for presentation
            primary_accuracy = "N/A"
            primary_f1 = "N/A"
            
            # If classification, show RF accuracy and F1
            if task_type == "classification" and "rf" in metrics:
                primary_accuracy = f"{metrics['rf'].get('accuracy', 0) * 100:.1f}%"
                primary_f1 = f"{metrics['rf'].get('f1', 0):.2f}"
            elif "rf" in metrics:
                # Regresion, show R2
                primary_accuracy = f"{metrics['rf'].get('r2', 0) * 100:.1f}% (R²)"
                primary_f1 = f"{metrics['rf'].get('mae', 0):.2f} (MAE)"
                
            result.append({
                "id": col,
                "displayName": meta["displayName"],
                "description": meta["description"],
                "icon": meta["icon"],
                "color": meta["color"],
                "numVariables": num_vars,
                "taskType": task_type,
                "accuracy": primary_accuracy,
                "f1Score": primary_f1,
                "metrics": metrics,
                "featuresSchema": col_schema.get("raw_features", {})
            })
            
    return result

@app.post("/api/predict")
async def predict(request: PredictionRequest):
    try:
        res = predict_single(request.collection, request.model, request.features)
        return res
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@app.get("/api/images/{collection}/{filename}")
async def get_collection_image(collection: str, filename: str):
    # Verify name to prevent directory traversal
    if filename not in ["pca.png", "tsne.png", "correlation_matrix.png", "confusion_matrix.png"]:
        raise HTTPException(status_code=400, detail="Invalid image requested")
        
    if collection not in COLLECTIONS_METADATA:
        raise HTTPException(status_code=404, detail="Collection not found")
        
    img_path = os.path.join(BASE_DIR, collection, "images", filename)
    if not os.path.exists(img_path):
        raise HTTPException(status_code=404, detail="Image not found in collection")
        
    return FileResponse(img_path)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
