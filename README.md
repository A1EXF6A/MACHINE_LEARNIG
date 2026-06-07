# Bikes Predictive Studio - Plataforma de Analítica Predictiva

Bikes Predictive Studio es una plataforma empresarial premium diseñada para la analítica predictiva de la cadena de suministro, fabricación, inventario y rendimiento de ventas de **Bikes**, una empresa distribuidora y fabricadora de bicicletas y artículos deportivos.

El sistema utiliza modelos de Machine Learning (Random Forest y Redes Neuronales) entrenados sobre datos almacenados en **MongoDB** estructurados bajo un modelo de Data Warehouse en estrella (Tablas de Hechos). Cuenta con un backend desarrollado en **FastAPI** y una interfaz web moderna en **React + Material-UI**.

---

## 🏗️ Arquitectura General del Sistema

El sistema sigue una arquitectura desacoplada de tres capas (Cliente, Servidor, y Almacenamiento/Modelado), integrada con pipelines estructurados de Ciencia de Datos:

```mermaid
graph TD
    subgraph Cliente [Frontend Web App]
        UI[React & Material-UI Dashboard]
        Sim[Simulador de Predicción Dinámico]
        Vis[Panel de Visualización Dimensional]
    end

    subgraph Servidor [FastAPI Backend]
        API[FastAPI Router]
        Pred[Servicio de Predicción Predictor]
        Schema[schema_info.json]
    end

    subgraph Almacenamiento [Base de Datos y Modelos]
        DB[(MongoDB: BIKES db)]
        Models[Modelos Serializados: .pkl / .keras]
    end

    subgraph ML_Pipeline [ML Pipelines - 6 Colecciones]
        Pre[01_preprocessing.py]
        EDA[02_eda.py]
        Dim[03_pca_tsne.py]
        Train[04_train_nn.py]
        Eval[05_evaluate.py]
    end

    DB -->|Carga de Datos| Pre
    Pre -->|dataset_processed.csv| EDA & Dim & Train
    Train -->|Guardar Modelos| Models
    Eval -->|Métricas e Imágenes| Models & Vis
    
    UI <-->|Fetch de Metadatos y Predicciones| API
    API -->|Carga Esquemas| Schema
    API -->|Inferencia en Tiempo Real| Pred
    Pred -->|Aplica Escaler e Inferencia| Models
    
    classDef client fill:#112240,stroke:#2196f3,stroke-width:2px,color:#e6f1ff;
    classDef backend fill:#112240,stroke:#00acc1,stroke-width:2px,color:#e6f1ff;
    classDef storage fill:#112240,stroke:#fb8c00,stroke-width:2px,color:#e6f1ff;
    classDef pipeline fill:#112240,stroke:#8e24aa,stroke-width:2px,color:#e6f1ff;
    
    class UI,Sim,Vis Client;
    class API,Pred,Schema Service;
    class DB,Models Storage;
    class Pre,EDA,Dim,Train,Eval ML_Pipeline;
```

---

## 📊 Estructura de la Base de Datos (Data Warehouse)

Los datos de negocio de **Bikes** están alojados en la base de datos MongoDB llamada `BIKES`. Las colecciones implementan las siguientes dimensiones e indicadores:

| Colección | Tipo de Tarea | Target Predictivo | Descripción |
| :--- | :--- | :--- | :--- |
| **`FactAbastecimiento`** | Regresión | `TiempoEntregaDias` | Predicción del tiempo de entrega de compras a proveedores para anticipar retrasos y optimizar compras. |
| **`FactDistribucion`** | Regresión | `TiempoEntregaPromedio` | Estimación de los tiempos de entrega promedio de pedidos hacia tiendas físicas y almacenes. |
| **`FactFabricacion`** | Regresión | `CostoFabricacion` | Estimación de los costos de producción y fabricación de lotes de componentes y bicicletas. |
| **`FactInventario`** | Clasificación Binaria | `NecesitaReposicion` | Identificación de riesgo de desabastecimiento, clasificando si se requiere reposición urgente (`Reposiciones > 0`). |
| **`FactVentas`** | Regresión | `MargenNeto` | Inferencia de la rentabilidad y el margen neto obtenido en transacciones de ventas individuales. |
| **`FactVentasCombo`** | Regresión | `MargenNeto` | Análisis del margen neto residual al comercializar combinaciones integrales de múltiples productos (combos). |

---

## ⚙️ Pipeline de Machine Learning

Cada una de las 6 carpetas de hechos contiene un pipeline modular de ML que se ejecuta secuencialmente:

1. **`01_preprocessing.py` (Preprocesamiento)**:
   * Conexión a MongoDB, extracción y aplanamiento de documentos JSON anidados.
   * Eliminación de variables de fuga de datos (Data Leakage) y columnas identificadoras.
   * Imputación de nulos (mediana para numéricos, "Desconocido" para categóricos) y filtrado de outliers mediante Winsorización (límites del 1% al 99%).
   * Codificación de variables categóricas (One-Hot Encoding para cardinalidad < 15, Label Encoding para cardinalidad ≥ 15).
   * Escalado de columnas numéricas usando `StandardScaler`.
   * Exportación de artefactos (`scaler.pkl`, `label_encoder.pkl`, `feature_cols.pkl`).

2. **`02_eda.py` (Análisis Exploratorio)**:
   * Generación de estadísticas descriptivas.
   * Cálculo de la matriz de correlación de variables numéricas y exportación en formato de imagen (`images/correlation_matrix.png`).

3. **`03_pca_tsne.py` (Reducción Dimensional)**:
   * Reducción a 2D para visualización espacial mediante PCA (Análisis de Componentes Principales) y t-SNE (t-Distributed Stochastic Neighbor Embedding).
   * Exportación de los gráficos de distribución en `images/pca.png` y `images/tsne.png`.

4. **`04_train_nn.py` (Entrenamiento de Modelos)**:
   * División del conjunto de datos en entrenamiento (80%) y prueba (20%).
   * Entrenamiento de una **Red Neuronal (MLP)**: Utiliza **TensorFlow/Keras** si está disponible (con regularización, capas densas de 128, 64 y 32 unidades, y Dropout). Como alternativa robusta sin dependencias pesadas, incluye un fallback automático a `MLPRegressor`/`MLPClassifier` de `scikit-learn`.
   * Entrenamiento de un **Random Forest** como modelo de referencia (Baseline) de alta interpretabilidad.

5. **`05_evaluate.py` (Evaluación de Rendimiento)**:
   * Cálculo de métricas sobre el conjunto de test (R² y MAE para regresión; Accuracy, Precision, Recall, F1 y ROC-AUC para clasificación).
   * Generación y exportación de la gráfica de evaluación (`images/confusion_matrix.png`), correspondiente a la matriz de confusión en clasificación, y a un gráfico de dispersión de valores Reales vs Predichos en regresión.
   * Escritura del archivo de rendimiento unificado `reports/metrics.json` utilizado por el backend.

---

## ⚡ API Backend (FastAPI)

El backend expone endpoints REST en el puerto `8000` para orquestar la comunicación entre el cliente web y los modelos entrenados:

```mermaid
sequenceDiagram
    autonumber
    actor User as React Client (UI)
    participant API as FastAPI Backend
    participant Pred as Predictor Module
    participant Model as Saved Models (.pkl)

    User->>API: POST /api/predict (collection, model, features)
    API->>Pred: predict_single(collection, model, features)
    Note over Pred: Cargar scaler.pkl, label_encoders.pkl, feature_cols.pkl
    Pred->>Pred: Escalar variables numéricas
    Pred->>Pred: Codificar variables categóricas
    Pred->>Pred: Alinear columnas de características
    Pred->>Model: predict(X_pred)
    Model-->>Pred: Retorna predicción y probabilidad
    Pred->>Pred: Generar interpretación y nivel de confianza
    Pred-->>API: Retorna objeto estructurado de respuesta
    API-->>User: HTTP 200 JSON Response (Predicción y Explicación)
```

### Endpoints Principales:

* **`GET /api/collections`**: Retorna el catálogo de colecciones configuradas en `schema_info.json` con su metainformación (nombre, descripción, icono, tipo de tarea), esquema de campos de entrada y las métricas de rendimiento actuales cargadas desde `reports/metrics.json`.
* **`POST /api/predict`**: Recibe un payload JSON con la colección seleccionada, el modelo a evaluar (`rf` o `nn`) y el diccionario de campos de entrada (`features`). Ejecuta el preprocesamiento al vuelo y retorna la inferencia junto con un texto explicativo amigable y porcentaje de confianza.
* **`GET /api/images/{collection}/{filename}`**: Expone las imágenes generadas por el pipeline de ML (`pca.png`, `tsne.png`, `correlation_matrix.png`, `confusion_matrix.png`) previniendo accesos no autorizados mediante validaciones de seguridad.

---

## 💻 Frontend Client (React)

La interfaz es una SPA premium desarrollada con **React, Material-UI y Vite**:

* **Dashboard Principal**: Tarjetas animadas con esquemas de colores HSL personalizados e íconos intuitivos para cada módulo. Muestra a primera vista estadísticas de variables e indicadores clave (Accuracy, F1-Score, MAE).
* **Simulador Interactivo**: Renderiza dinámicamente un formulario inteligente basado en el esquema de la colección:
  * Selects para variables categóricas (cargados dinámicamente con las categorías válidas de MongoDB).
  * Switches para variables booleanas.
  * Inputs numéricos.
  * Agrupación por acordeones lógicos (Producto, Geografía, Proveedor, Temporal) para mejorar la usabilidad.
* **Visor Gráfico**: Panel táctil y zoom lightbox para explorar mapas de PCA, t-SNE y Matrices de Correlación.

---

## 🚀 Guía de Instalación y Uso

### Prerrequisitos

* **Python 3.8+**
* **Node.js 16+**
* **MongoDB** (con la base de datos `BIKES` cargada)

### 1. Configuración del Backend y ML Pipelines

Instala las dependencias de Python ubicadas en el archivo raíz:

```bash
pip install -r requirements.txt
```

Si deseas ejecutar los pipelines de Machine Learning de alguna colección (por ejemplo, `FactAbastecimiento`):

```bash
cd FactAbastecimiento
python 01_preprocessing.py
python 02_eda.py
python 03_pca_tsne.py
python 04_train_nn.py
python 05_evaluate.py
```
*(Repetir en los otros directorios si se desea re-entrenar modelos desde la base de datos)*

Para iniciar el servidor FastAPI de producción:

```bash
cd backend
python main.py
```
El backend estará disponible en `http://127.0.0.1:8000`.

### 2. Configuración del Frontend

Navega al directorio del cliente frontend, instala las dependencias e inicia el servidor de desarrollo Vite:

```bash
cd frontend
npm install
npm run dev
```
La aplicación web se abrirá en `http://localhost:5173`.
