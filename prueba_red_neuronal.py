# BLOQUE 1: IMPORTS Y CARGA DEL CSV
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# Cargar el dataset
datos = pd.read_csv("pollution.csv")

# BLOQUE 2: PREPARAR Y DIVIDIR LOS DATOS
# Objetivo: predecir la contaminación de la siguiente hora (+1h)
datos["objetivo"] = datos["pollution"].shift(-1)
datos = datos.dropna()

X = datos[["pollution"]]
y = datos["objetivo"]

# División cronológica 80% train / 20% test (shuffle=False para series temporales)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

# BLOQUE 3: CREAR Y ENTRENAR LA RED NEURONAL
modelo = Sequential([
    Dense(8, activation="relu", input_shape=(1,)),
    Dense(1)
])
modelo.compile(optimizer="adam", loss="mae")
modelo.fit(X_train, y_train, epochs=10, shuffle=False, verbose=0)
print("Modelo entrenado correctamente.")

# BLOQUE 4: PREDECIR Y EVALUAR
pred = modelo.predict(X_test, verbose=0).ravel()

print(f"R²:  {r2_score(y_test, pred):.4f}")
print(f"MAE: {mean_absolute_error(y_test, pred):.2f}")
print(f"\nEjemplo -> Entrada: {X_test.iloc[0, 0]} | Real: {y_test.iloc[0]} | Predicho: {pred[0]:.2f}")