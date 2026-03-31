# Proyecto CRITEO: Modelado Predictivo con GPU (Uplift Data)

![Performance Dashboard](results/dashboard_comparacion_estrategias.png)

Este repositorio contiene un proyecto de Ciencia de Datos enfocado en el procesamiento masivo y modelado predictivo utilizando el dataset **CRITEO** (~14 millones de registros). El objetivo es abordar el desbalance extremo de clases utilizando aceleración por hardware (NVIDIA RTX 4070) y estrategias avanzadas de balanceo.

## Estructura del Proyecto

Organizado para seguir las mejores prácticas de Ciencia de Datos:

```text
CRITEO/
│
├── data/
│   ├── raw/             # Dataset original (CRITEO.parquet) - Ignorado en Git
│   └── processed/       # Versiones limpias y balanceadas (.parquet)
│
├── notebooks/
│   ├── 01_limpieza.ipynb      # Auditoría, optimización de tipos y limpieza
│   └── 02_entrenamiento.ipynb # Estrategias de balanceo y modelado (XGBoost GPU)
│
├── results/
│   └── comparacion_estrategias.csv # Métricas finales de rendimiento
│
├── environment.yml      # Configuración del entorno Conda (RAPIDS, XGBoost)
├── .gitignore           # Archivos de datos y logs excluidos
└── README.md            # Documentación del proyecto
```

## Flujo de Trabajo

### 1. Limpieza y Auditoría (`01_limpieza.ipynb`)
- **Optimización de Memoria:** Reducción de tipos de datos (`Float64` a `Float32`, `Int8`) para maximizar el uso de VRAM.
- **Análisis de Cardinalidad:** Identificación de desbalances y valores nulos mediante `Polars` (Lazy API).
- **Salida:** Genera `data/processed/CRITEO_F.parquet`.

### 2. Entrenamiento y Balanceo (`02_entrenamiento.ipynb`)
Explora 4 estrategias principales para corregir el desbalance de clases (~3% vs ~97%):
- **Cost-Sensitive Learning:** Parámetro `scale_pos_weight` en XGBoost sobre el 100% de datos.
- **Undersampling Estratificado:** Reducción de la clase mayoritaria preservando la distribución de variables causales (`treatment`).
- **Hard Negative Mining:** Identificación y entrenamiento sobre casos "difíciles" (Negative Mining).
- **Resampling a Gran Escala:** Oversampling masivo hasta 12 millones de registros con control estricto de memoria GPU.

## Stack Tecnológico
- **Hardware:** NVIDIA RTX 4070 / Super.
- **Procesamiento:** `cuDF` (Rapids AI), `Polars`, `Pyarrow`.
- **Modelado:** `XGBoost` (CUDA backend), `cuML`.
- **Análisis:** `Pandas`, `Matplotlib`, `Seaborn`.

## Instalación y Configuración

Para replicar este entorno de trabajo con Miniconda o Anaconda:

1. Clonar el repositorio:
   ```bash
   git clone <URL_DEL_REPO>
   cd CRITEO
   ```

2. Crear el entorno desde el archivo `.yml`:
   ```bash
   conda env create -f environment.yml
   conda activate rapids-criteo
   ```

3. (Opcional) Descargar el dataset de Criteo y colocarlo en `data/raw/CRITEO.parquet`.

## Resultados

El modelo final (Estrategia 4: Resampling a Gran Escala) logra métricas sobresalientes permitiendo identificar la clase minoritaria con un **Recall de 0.88** y un **AUC-ROC de 0.93**, operando sobre millones de registros en menos de 1 minuto, gracias a la integración nativa de CUDA en todo el pipeline de datos.
