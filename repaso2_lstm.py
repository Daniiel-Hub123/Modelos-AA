# Pandas lee el CSV y permite trabajar con fechas, filas y columnas.
import pandas as pd
# NumPy permite manejar arreglos numéricos y darles forma para la LSTM.
import numpy as np
# MinMaxScaler normaliza los valores al rango entre 0 y 1.
from sklearn.preprocessing import MinMaxScaler
# Sequential permite armar la red neuronal capa por capa en orden.
from tensorflow.keras.models import Sequential
# LSTM procesa secuencias temporales y Dense devuelve la predicción final.
from tensorflow.keras.layers import LSTM, Dense

# 1. Load and sort
# Lee el archivo pollution.csv desde la carpeta actual.
df = pd.read_csv("pollution.csv")
# Convierte la columna date de texto a tipo fecha y hora real.
df["date"] = pd.to_datetime(df["date"])
# Ordena todas las filas cronológicamente de la fecha más antigua a la más reciente.
df = df.sort_values("date")

# Extrae únicamente la columna pollution como un arreglo numérico 2D.
data = df[["pollution"]].values

# 2. Train / Test split
# Calcula la posición exacta del 80 % de los datos para dividir pasado y futuro.
split = int(len(data) * 0.8)
# Toma el primer 80 % para entrenar y el 20 % final para evaluar.
train, test = data[:split], data[split:]

# 3. Normalize
# Crea el escalador que llevará los datos de contaminación al rango [0, 1].
scaler = MinMaxScaler()
# Aprende el mínimo y máximo de train y lo escala al rango [0, 1].
train = scaler.fit_transform(train)
# Escala test usando el mismo mínimo y máximo aprendidos en train.
test = scaler.transform(test)

# 4. Create sequences
# Define una función que agrupa bloques de 10 horas pasadas para predecir la siguiente.
def sequences(data, window=10):
    # Crea listas vacías para guardar las ventanas (X) y su hora objetivo (y).
    X, y = [], []
    # Recorre la serie desde la posición window hasta el final.
    for i in range(window, len(data)):
        # Toma las 10 mediciones anteriores como entrada.
        X.append(data[i-window:i])
        # Toma la medición actual como valor objetivo a predecir.
        y.append(data[i])
    # Convierte ambas listas en arreglos de NumPy listos para Keras.
    return np.array(X), np.array(y)

# Genera las ventanas de entrenamiento y sus objetivos.
X_train, y_train = sequences(train)
# Genera las ventanas de prueba usando las últimas 10 horas de train como contexto inicial.
X_test, y_test = sequences(np.concatenate([train[-10:], test]))

# 5. LSTM model
# Crea una red secuencial con una capa LSTM de 32 neuronas y una salida Dense(1).
model = Sequential([
    # Capa LSTM que recibe ventanas de 10 pasos con 1 variable cada paso.
    LSTM(32, input_shape=(10, 1)),
    # Capa final de 1 neurona que entrega el valor predicho.
    Dense(1)
])

# Configura el optimizador Adam y el error cuadrático medio (MSE) como función de pérdida.
model.compile(optimizer="adam", loss="mse")
# Entrena la red durante 5 épocas procesando bloques de 32 ventanas a la vez.
model.fit(X_train, y_train, epochs=5, batch_size=32)

# 6. Evaluate
# Evalúa la pérdida (MSE escalado) sobre todo el conjunto de prueba y la imprime.
print("Test loss:", model.evaluate(X_test, y_test))

# 7. Predict next value
# Toma las últimas 10 mediciones de train y les da forma 3D: (1 muestra, 10 pasos, 1 variable).
X_new = train[-10:].reshape(1, 10, 1)
# Predice el siguiente valor y revierte la normalización para volver a unidades reales.
prediction = scaler.inverse_transform(model.predict(X_new))

# Imprime el valor numérico predicho en la consola.
print("Next prediction:", prediction[0][0])
