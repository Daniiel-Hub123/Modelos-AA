
#-----------------------------------------------------------------------------------------------------------------------------------

# Importa StandardScaler para centrar y escalar cada columna numérica de entrada.
from sklearn.preprocessing import StandardScaler
# Importa pandas como pd para leer el CSV y trabajar con sus filas, columnas y fechas.
import pandas as pd
# Importa SVR, la variante de las máquinas de vectores de soporte para predecir valores numéricos.
from sklearn.svm import SVR
# Importa la función que calcula el error cuadrático medio. Su raíz se usa como RMSE.
from sklearn.metrics import mean_squared_error


#-----------------------------------------------------------------------------------------------------------------------------------

# 1. Load data
# Lee pollution.csv desde la carpeta de trabajo y guarda los registros en una tabla.
df = pd.read_csv("pollution.csv")
# Convierte date a fechas y expresa cada fecha en segundos desde el 1 de enero de 1970.
df["timestamp"] = (pd.to_datetime(df["date"]) - pd.Timestamp("1970-01-01")).dt.total_seconds()

# shift(1) pone la contaminación de la fila anterior en la fila actual. Equivale a una hora antes si el CSV está ordenado y las mediciones son horarias consecutivas.
df["pol_anterior"] = df["pollution"].shift(1) 

# Elimina las filas con algún dato faltante, incluida la primera, que queda sin pol_anterior.
df = df.dropna()


#-----------------------------------------------------------------------------------------------------------------------------------
# 2. Features and target
# Selecciona las entradas: fecha numérica, contaminación anterior y las variables meteorológicas de la fila que se estima.
X = df[["timestamp","pol_anterior","temp","dew","press","wnd_spd","rain"]]
# Selecciona la contaminación de esa misma fila como el valor real que el modelo debe aprender a estimar.
y = df["pollution"]


#-----------------------------------------------------------------------------------------------------------------------------------


# 3. Train / Test split
# Calcula la posición de corte tomando la parte entera del 80 % de las filas disponibles.
split = int(len(df) * 0.8)

# Usa las primeras filas para entrenar y las últimas para probar. La división es cronológica si el CSV ya viene ordenado.
X_train, X_test = X[:split], X[split:]
# Aplica el mismo corte a y para que cada entrada conserve su valor objetivo.
y_train, y_test = y[:split], y[split:]


#ADICIONAL Estandarizar variables numericas

# Crea el escalador que calculará la media y la desviación estándar de cada entrada por separado.
scaler = StandardScaler()

# Aprende las estadísticas con X_train y las aplica a esas mismas filas de entrenamiento.
X_train = scaler.fit_transform(X_train);
# Transforma X_test con las estadísticas de X_train para mantener la misma escala sin usar prueba para ajustar el escalador.
X_test = scaler.transform(X_test)



#-----------------------------------------------------------------------------------------------------------------------------------




# 4. Train model
# Crea una SVR con kernel RBF para aprender patrones no lineales. C=100 controla cuánto se penalizan los errores fuera de la tolerancia epsilon.
model = SVR(kernel="rbf", C = 100)
# Ajusta la SVR con las entradas estandarizadas y la contaminación real de entrenamiento.
model.fit(X_train, y_train)


#-----------------------------------------------------------------------------------------------------------------------------------


# 5. Evaluate
# Genera una estimación por cada fila de prueba. Las salidas ya están en la escala original porque y se conservó en esa escala.
predictions = model.predict(X_test)
# Calcula la raíz del promedio de los errores al cuadrado. El RMSE queda en las mismas unidades que la contaminación.
rmse = mean_squared_error(y_test, predictions) ** 0.5

# Muestra el RMSE de todas las filas de prueba.
print("RMSE:", rmse)
# Muestra la contaminación real de la primera fila de prueba. iloc[0] selecciona por posición.
print("Real: ",y_test.iloc[0])

# Muestra la predicción para esa misma fila y permite compararla con el valor real.
print("Predicho: ", predictions[0])
#-----------------------------------------------------------------------------------------------------------------------------------


# 6. Predict value for a future timestamp
# Fija la fecha futura como timestamp. El valor está escrito de antemano y puede corresponder a una fecha lejana al final del CSV.
future_timestamp = 1767283200

# Copia la última fila de X como una tabla de una fila. Los corchetes dobles conservan las columnas que espera el escalador.
nuevo = X.iloc[[-1]].copy();

# Sustituye la fecha del último registro por la fecha futura. Las variables meteorológicas conservan los valores de la última fila.
nuevo["timestamp"] = future_timestamp;
# Usa la última contaminación observada como pol_anterior. Para una fecha lejana, ese valor se reutiliza como supuesto.
nuevo["pol_anterior"] = y.iloc[-1];

# Estandariza la fila futura con las estadísticas de entrenamiento y la pasa a la SVR para obtener su estimación.
prediction = model.predict(scaler.transform(nuevo))

# Extrae con [0] e imprime la única estimación devuelta para la fila futura.
print("Predicted value:", prediction[0])


#-----------------------------------------------------------------------------------------------------------------------------------