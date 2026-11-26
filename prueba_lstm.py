# NumPy convierte las listas de ventanas en arreglos y calcula el RMSE.
import numpy as np
# Pandas carga el CSV y prepara las fechas y las columnas.
import pandas as pd
# Importa la función que separa los datos de entrenamiento y prueba.
from sklearn.model_selection import train_test_split
# Importa el escalador que centra cada variable y ajusta su escala.
from sklearn.preprocessing import StandardScaler
# Sequential permite conectar las capas de la red en el orden en que se escriben.
from tensorflow.keras.models import Sequential
# Input define la forma de entrada, LSTM procesa la secuencia y Dense produce la salida.
from tensorflow.keras.layers import Input, LSTM, Dense

# 1. Cargar datos, eliminar celdas vacias y ordenar por fecha
# Lee pollution.csv desde la carpeta de trabajo y convierte date a fechas de pandas.
datos = pd.read_csv("pollution.csv", parse_dates=["date"])
# Elimina toda fila que tenga un dato faltante en cualquiera de sus columnas.
datos = datos.dropna()
# Ordena del registro más antiguo al más reciente y renumera las filas desde cero.
datos = datos.sort_values("date").reset_index(drop=True)

# 2. Convertir fecha a segundos desde el inicio y texto (wnd_dir) a numeros
# Resta la primera fecha a cada fecha y convierte la diferencia a segundos. La primera fila queda en 0.
datos["tiempo"] = (datos["date"] - datos["date"].iloc[0]).dt.total_seconds()
# Reemplaza wnd_dir por indicadores de sus categorías. Se omite una categoría de referencia.
datos = pd.get_dummies(datos, columns=["wnd_dir"], drop_first=True)

# Entradas (X): todas las variables incluyendo pollution y clima; Objetivo (y): pollution
# Quita date de las entradas porque la información temporal ya está en la columna numérica tiempo.
X = datos.drop(columns=["date"])
# Selecciona pollution como objetivo. Los corchetes dobles conservan la forma (filas, 1).
y = datos[["pollution"]]

# 3. Dividir cronologicamente: 80% entrenamiento y 20% prueba
# shuffle=False mantiene el orden. El primer 80 % se usa para aprender y el 20 % final para evaluar.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

# 4. Normalizar (el scaler aprende solo con train)
# Crea un escalador para las variables de entrada. Cada columna tendrá sus propias estadísticas.
scaler_X = StandardScaler()
# Calcula la media y la desviación estándar de cada columna con train y transforma esos datos.
X_train = scaler_X.fit_transform(X_train)
# Aplica a test las estadísticas de train. Así el escalador se ajusta solo con información de entrenamiento.
X_test = scaler_X.transform(X_test)

# Crea un escalador independiente para la contaminación objetivo, que tiene una sola columna.
scaler_y = StandardScaler()
# Aprende la escala de pollution con y_train y devuelve sus valores estandarizados.
y_train = scaler_y.fit_transform(y_train)
# Estandariza y_test con la misma media y desviación que se calcularon para y_train.
y_test = scaler_y.transform(y_test)

# 5. Armar ventanas: 10 horas anteriores -> predecir la siguiente hora
# Fija la cantidad de registros anteriores por ejemplo. Son 10 horas si los registros son consecutivos.
ventana = 10

# Recibe las entradas y sus objetivos alineados por fila, además del tamaño de la ventana.
def crear_ventanas(X_datos, y_datos, ventana):
    # Xs guarda las ventanas de entrada. ys guarda un valor objetivo por cada ventana.
    Xs, ys = [], []
    # i es la posición que queremos predecir. Empieza en 10 porque la primera ventana necesita 10 filas previas.
    for i in range(ventana, len(X_datos)):
        # Toma las filas desdei  - ventana hasta i - 1. Con i = 10 guarda las filas 0 a 9.
        Xs.append(X_datos[i - ventana : i])
        # Guarda la contaminación en la fila i como respuesta. Para las filas 0 a 9, el objetivo es la fila 10.
        ys.append(y_datos[i])
    # Devuelve X con forma (ejemplos, pasos, variables) e y con forma (ejemplos, 1).
    return np.array(Xs), np.array(ys)

# Arma las ventanas del tramo de entrenamiento. Con N filas se obtienen N - 10 ejemplos.
X_train_v, y_train_v = crear_ventanas(X_train, y_train, ventana)
# Arma las ventanas dentro del tramo de prueba. Sus primeras 10 filas sirven de historial del primer caso evaluado.
X_test_v, y_test_v = crear_ventanas(X_test, y_test, ventana)

# 6. Crear y entrenar la red LSTM (usa automaticamente el numero de columnas de X)
# Crea el modelo conectando las capas de esta lista en orden.
modelo = Sequential([
    # Define la forma de una ventana: (10 pasos, variables por paso). shape[2] obtiene el número de variables.
    Input(shape=(ventana, X_train_v.shape[2])),
    # Procesa los diez pasos en orden y devuelve una representación final de 32 componentes.
    LSTM(32),
    # Combina esos 32 componentes para producir una sola estimación de contaminación.
    Dense(1)
])
# Configura Adam para ajustar los pesos y MSE para medir el error cuadrático medio durante el entrenamiento.
modelo.compile(optimizer="adam", loss="mse")
# Entrena cinco épocas, con hasta 32 ventanas por lote. verbose=2 muestra una línea por época.
modelo.fit(X_train_v, y_train_v, epochs=5, batch_size=32, verbose=2)

# 7. Evaluar volviendo a las unidades reales (des-escalar)
# Predice todas las ventanas de prueba y convierte las salidas a la escala original de pollution. verbose=0 silencia el progreso.
pred = scaler_y.inverse_transform(modelo.predict(X_test_v, verbose=0))
# Recupera la escala original de los valores reales para compararlos con las predicciones.
real = scaler_y.inverse_transform(y_test_v)
# Resta, eleva cada diferencia al cuadrado, promedia y saca la raíz para expresar el error en las unidades originales.
rmse = np.sqrt(np.mean((real - pred) ** 2))
# Muestra el RMSE de toda la prueba y el primer par real/predicho. [0, 0] selecciona la primera fila y columna.
print("RMSE:", round(rmse, 2), "| Real:", round(real[0, 0], 2), "| Predicho:", round(pred[0, 0], 2))

# 8. Pronosticar la siguiente hora usando las ultimas 10 mediciones del CSV
# Toma las últimas 10 filas estandarizadas y les añade el eje de muestras: (1 ventana, 10 pasos, variables).
ultimas_10 = X_test[-ventana:].reshape(1, ventana, X_train_v.shape[2])
# Predice el registro siguiente, revierte el escalado del objetivo y extrae el número con [0, 0].
pronostico = scaler_y.inverse_transform(modelo.predict(ultimas_10, verbose=0))[0, 0]
# Imprime el pronóstico redondeado a dos decimales. Su valor real se conocerá cuando se registre esa hora.
print("Pronóstico próxima hora:", round(pronostico, 2))
