#REPASO PRUEBA
#-----------------------------------------------------------------------------------------------------------------------------------


# Pandas lee el CSV y permite trabajar con sus fechas, filas y columnas.
import pandas as pd
# Importa la función que divide las entradas y sus respuestas en entrenamiento y prueba.
from sklearn.model_selection import train_test_split
# Importa el escalador que estandariza cada variable usando su media y desviación estándar.
from sklearn.preprocessing import StandardScaler
# Importa la métrica que promedia los errores al cuadrado. Se usará para calcular el RMSE.
from sklearn.metrics import mean_squared_error
# Importa SVR, la variante de las máquinas de vectores de soporte para predecir valores numéricos.
from sklearn.svm import SVR

#-----------------------------------------------------------------------------------------------------------------------------------


# 1. Cargar datos, eliminar celdas vacias y ordenar por fecha
# Lee pollution.csv desde la carpeta de trabajo y convierte date a un tipo de fecha.
datos = pd.read_csv("pollution.csv", parse_dates=["date"])
# Elimina toda fila con datos faltantes en cualquiera de sus columnas.

datos["pol_anterior"] = datos["pollution"].shift(-1)

datos = datos.dropna()

# Ordena las mediciones de la más antigua a la más reciente y renumera las filas desde cero.
datos = datos.sort_values("date").reset_index(drop=True)


#-----------------------------------------------------------------------------------------------------------------------------------



# 2. Convertir fecha a segundos desde el inicio (maneja saltos irregulares)
# Resta la primera fecha a cada registro y mide la diferencia en segundos. El primer registro vale 0.
datos["tiempo"] = (datos["date"] - datos["date"].iloc[0]).dt.total_seconds()

# Convertir columna de texto (wnd_dir) en columnas numericas (0 y 1) (One-hot enconding)
# Reemplaza wnd_dir por indicadores de dirección y omite una categoría de referencia.
datos = pd.get_dummies(datos, columns=["wnd_dir"], drop_first=True)

# Usar todas las variables meteorologicas + tiempo como entradas (X)
# Construye X con el tiempo y el clima. Quita date porque ya existe tiempo y pollution porque es el objetivo.
X = datos.drop(columns=["date", "pollution"])
# Selecciona pollution como una serie de valores que la SVR debe estimar para cada fila de X.
y = datos["pollution"]



#-----------------------------------------------------------------------------------------------------------------------------------




# 3. Dividir en orden cronologico: 80% entrenamiento y 20% prueba
# Separa X e y en los mismos puntos. Conserva el orden y reserva el 20 % más reciente para prueba.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)


#-----------------------------------------------------------------------------------------------------------------------------------




# 4. Estandarizar las entradas con las estadísticas del entrenamiento
# Crea un escalador para las entradas. Cada columna obtiene su propia media y desviación estándar.
scaler = StandardScaler()
# Calcula las estadísticas usando X_train y transforma las columnas con esas estadísticas.
X_train = scaler.fit_transform(X_train)
# Estandariza X_test con las estadísticas de entrenamiento, sin volver a ajustar el escalador.
X_test = scaler.transform(X_test)



#-----------------------------------------------------------------------------------------------------------------------------------





# 5. Crear y entrenar la SVR
# Crea una SVR con kernel RBF para aprender relaciones no lineales entre las entradas y la contaminación.
modelo = SVR(kernel="rbf", C = 100)
# Ajusta el modelo con el clima y el tiempo estandarizados de X_train y la contaminación real de y_train.
modelo.fit(X_train, y_train)



#-----------------------------------------------------------------------------------------------------------------------------------






# 6. Evaluar y comparar
# Genera una estimación por fila de X_test. Como y no se escaló, las salidas ya están en unidades originales.
pred = modelo.predict(X_test)
# Promedia las diferencias al cuadrado y saca la raíz para expresar el error en las unidades de pollution.
rmse = mean_squared_error(y_test, pred) ** 0.5
# Muestra el RMSE de toda la prueba y compara la primera predicción con el valor real de esa misma fila.
print("RMSE:", rmse * 100, "Real:", y_test.iloc[0], " Predicho:", pred[0] * 100)



#-----------------------------------------------------------------------------------------------------------------------------------






# 7. Predecir la siguiente hora (+3600 segundos desde el ultimo registro)
# Toma la última fila como una tabla de una fila y la copia para preparar la entrada futura.
ultima_fila = X.iloc[[-1]].copy()
# Suma una hora al tiempo. Los valores de clima y de dirección del viento siguen siendo los del último registro.
ultima_fila["tiempo"] += 3600
ultima_fila["pol_anterior"] = y.iloc[-1]
# Estandariza la fila con el escalador entrenado, predice y extrae la única estimación con [0].
pronostico = modelo.predict(scaler.transform(ultima_fila))[0]
# Imprime a dos decimales la estimación para la próxima hora, suponiendo que se mantienen las condiciones del último registro.
print("Pronóstico próxima hora:", pronostico * 100, )
