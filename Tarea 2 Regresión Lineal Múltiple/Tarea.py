import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error


datos = {
    'Superficie_m2': [50, 70, 65, 90, 45],
    'Num_Habitaciones': [1, 2, 2, 3, 1], 
    'Distancia_Metro_km': [0.5, 1.2, 0.8, 0.2, 2.0], 
    'Precio_UF': [2500, 3800, 3500, 5200, 2100]
}

df = pd.DataFrame(datos)

X = df[['Superficie_m2', 'Num_Habitaciones', 'Distancia_Metro_km']]
y = df['Precio_UF']

# Divido e¿l entrenamiento y prueba (30% test para que hayan 2 casos en test)
X_entrenamiento, X_test, y_entrenamiento, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Entrenamiento y creacion del modelo
regresion = LinearRegression()
regresion.fit(X_entrenamiento, y_entrenamiento)

# Predicciones
predicciones = regresion.predict(X_test)

# Error Cuadrático Medio, promedio de los errores al cuadrado.
mse = mean_squared_error(y_test, predicciones)

# Raíz del MSE, error promedio en la misma escala que el precio (UF).
rmse = np.sqrt(mse)

# Coeficiente de determinación, mide qué tan bien explica el modelo la variabilidad de los datos.
r2 = r2_score(y_test, predicciones)

# Error Absoluto Medio, promedio de la diferencia absoluta entre predicciones y valores reales.
mae = mean_absolute_error(y_test, predicciones)

# Error Porcentual Medio Absoluto, muestra el error en porcentaje respecto a los valores reales.
mape = np.mean(np.abs((y_test - predicciones) / y_test)) * 100

# Imprimo resultados
print("Predicciones:", np.round(predicciones, 1))
print("Error Cuadrático Medio (MSE):", np.round(mse, 1))
print("Raíz del Error Cuadrático Medio (RMSE):", np.round(rmse, 1))
print("Coeficiente de Determinación (R²):", np.round(r2, 1))
print("Error Absoluto Medio (MAE):", np.round(mae, 1))
print("Error Porcentual Medio Absoluto (MAPE):", np.round(mape, 1))