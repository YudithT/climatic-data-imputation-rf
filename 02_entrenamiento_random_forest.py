import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    mean_pinball_loss,
)

# 1. Cargar CSV (ruta relativa genérica para portabilidad y privacidad)
ruta_csv = "data/matriz_datos_ejemplo.csv"
df = pd.read_csv(ruta_csv)

# 2. Separar variables independientes (X) y variable objetivo (y)
X = df.iloc[:, :-1]
y = df.iloc[:, -1]

num_variables = X.shape[1]  # Tamaño del kernel equivalente al número de columnas

print("\nMatriz X (variables independientes):")
print(X.head())
print("\nVector y (variable dependiente):")
print(y.head())

# 3. Selección interactiva de porcentaje de entrenamiento
opciones = [70, 75, 80, 85, 90]
print("\nOpciones de porcentaje de entrenamiento disponibles:")
for idx, val in enumerate(opciones, start=1):
    print(f"Opción {idx}: {val}%")

eleccion = int(input("Elige el número de opción para porcentaje de entrenamiento (1/2/3/4/5): "))
if eleccion < 1 or eleccion > len(opciones):
    raise ValueError("Debes elegir un número entre 1 y 5")

p = opciones[eleccion - 1]
train_size = p / 100

# 4. Dividir en conjuntos de entrenamiento y validación
X_train, X_valid, y_train, y_valid = train_test_split(
    X, y, train_size=train_size, random_state=42
)

# 5. Entrenar modelo Random Forest Regressor
modelo = RandomForestRegressor(n_estimators=100, random_state=42)
modelo.fit(X_train, y_train)

# 6. Generar predicciones
y_pred = modelo.predict(X_valid)

print(f"\nModelo entrenado con {p}% de datos para entrenamiento y {100-p}% para validación.\n")
print("Primeras 10 predicciones vs valores reales:")
for i, (real, pred) in enumerate(zip(y_valid[:10], y_pred[:10]), start=1):
    print(f"{i}: Real = {real:.6f} | Predicción = {pred:.6f}")

# 7. Cálculo de métricas de evaluación
mse = mean_squared_error(y_valid, y_pred)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_valid, y_pred)
r2 = r2_score(y_valid, y_pred)
pinball = mean_pinball_loss(y_valid, y_pred, alpha=0.5)

metrics = {
    "MSE": mse,
    "RMSE": rmse,
    "MAE": mae,
    "R2": r2,
    "Mean Pinball Loss": pinball,
}

print("\nMétricas de evaluación:")
for key, val in metrics.items():
    print(f"{key}: {val:.6f}")

# 8. Crear subcarpeta local para guardar artefactos del modelo
base_modelos = "resultados/modelos"
os.makedirs(base_modelos, exist_ok=True)

subcarpetas_existentes = [
    d for d in os.listdir(base_modelos) if d.startswith(f"modelo_k{num_variables}_N")
]
num_modelo = len(subcarpetas_existentes) + 1

subcarpeta_modelo = os.path.join(base_modelos, f"modelo_k{num_variables}_N{num_modelo}")
os.makedirs(subcarpeta_modelo, exist_ok=True)

print(f"\nLos archivos se guardarán en la subcarpeta: {subcarpeta_modelo}")

# 9. Exportación selectiva de resultados
guardar_modelo = input("\n¿Deseas guardar el modelo? (s/n): ").lower()
if guardar_modelo == "s":
    joblib.dump(modelo, os.path.join(subcarpeta_modelo, "random_forest_regressor.joblib"))
    print("Modelo guardado.")

guardar_predicciones = input("¿Deseas guardar las predicciones junto con valores reales? (s/n): ").lower()
if guardar_predicciones == "s":
    df_predicciones = pd.DataFrame({"y_real": y_valid.values, "prediccion": y_pred})
    df_predicciones.to_csv(os.path.join(subcarpeta_modelo, "predicciones_validacion.csv"), index=False)
    print("Predicciones guardadas.")

guardar_metricas = input("¿Deseas guardar las métricas? (s/n): ").lower()
if guardar_metricas == "s":
    df_metricas = pd.DataFrame([metrics])
    df_metricas.to_csv(os.path.join(subcarpeta_modelo, "metricas_validacion.csv"), index=False)
    print("Métricas guardadas.")

guardar_matrices = input("¿Deseas guardar las matrices de entrenamiento y validación? (s/n): ").lower()
if guardar_matrices == "s":
    X_train.to_csv(os.path.join(subcarpeta_modelo, "X_train.csv"), index=False)
    X_valid.to_csv(os.path.join(subcarpeta_modelo, "X_valid.csv"), index=False)
    y_train.to_csv(os.path.join(subcarpeta_modelo, "y_train.csv"), index=False)
    y_valid.to_csv(os.path.join(subcarpeta_modelo, "y_valid.csv"), index=False)
    print("Matrices de entrenamiento y validación guardadas.")
