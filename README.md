# Meteorological Data Analysis & Random Forest Imputation Pipeline

Pipeline en Python para la exploración interactiva de series temporales meteorológicas en formato multidimensional NetCDF y la imputación predictiva de datos faltantes mediante aprendizaje automático (*Random Forest Regressor*).

*(Python pipeline for interactive exploration of multidimensional NetCDF meteorological time series and missing-data imputation using Random Forest Regressor).*

---

## Estructura del Proyecto / Project Structure

1. **`01_exploracion_netcdf.py`**:
   * Lectura e inspección de datasets multidimensionales NetCDF (`Xarray`).
   * Filtrado interactivo por estación meteorológica, variable física y rango temporal.
   * Generación automatizada de gráficas de series temporales (`Matplotlib`) y exportación de subconjuntos procesados.

2. **`02_entrenamiento_random_forest.py`**:
   * Partición configurable de conjuntos de entrenamiento y validación (`Scikit-Learn`).
   * Entrenamiento del modelo `RandomForestRegressor` para reconstrucción/imputación de variables climáticas.
   * Evaluación cuantitativa mediante métricas de error estándar: **R²**, **RMSE**, **MAE**, **MSE** y **Mean Pinball Loss**.
   * Gestión organizada y versionada de experimentos, predicciones y métricas en formato `.csv` y `.joblib`.

## Tecnologías / Tech Stack
* **Python 3** | `Pandas` | `NumPy` | `Xarray` | `Scikit-Learn` | `Matplotlib` | `Joblib`

## Resultados Destacados / Key Results
* Coeficiente de determinación alcanzado en validación: **R² = 0.968**.

---
*Nota / Note: Por confidencialidad académica e institucional, los archivos de datos crudos originales no están incluidos en este repositorio.*
