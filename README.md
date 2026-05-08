# SENSOR-DE-HUMEDAD
Codigo fuente del algoritmo de prediccion de humedad 
# SENSOR-DE-HUMEDAD
Codigo fuente del algoritmo de prediccion de humedad 


from google.colab import files

uploaded = files.upload()

import pandas as pd

df = pd.read_excel("DATOS_HUMEDAD.xlsx")
df.head()

df.columns = df.columns.str.strip()

df = df.rename(columns={
    'Frecuencia Tx': 'freq_tx',
    'Frecuencia Rx': 'freq_rx',
    'Tx amplitud': 'tx_amp',
    'Rx Amplitud': 'rx_amp',
    'referencia humedad': 'humedad',
    'distancia cm': 'distancia_cm'
})

df.head()

print(df.info())
print(df.describe())

print("\nValores únicos de humedad:")
print(df['humedad'].unique())

print("\nValores únicos de distancia:")
print(df['distancia_cm'].unique())


X = df[['freq_tx', 'freq_rx', 'tx_amp', 'rx_amp', 'distancia_cm']]
y = df['humedad']

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.25,
    random_state=42
)

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


import numpy as np
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

modelos = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression": Ridge(alpha=1.0),
    "SVR RBF": SVR(kernel='rbf', C=100, gamma='scale'),
    "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(random_state=42)
}

resultados = []

for nombre, modelo in modelos.items():
    modelo.fit(X_train_scaled, y_train)
    y_pred = modelo.predict(X_test_scaled)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    resultados.append([nombre, mae, rmse, r2])

resultados_df = pd.DataFrame(
    resultados,
    columns=["Modelo", "MAE", "RMSE", "R2"]
)

resultados_df


import matplotlib.pyplot as plt

plt.figure(figsize=(6,6))
plt.scatter(y_test, y_pred, alpha=0.8)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], '--')
plt.xlabel("Humedad real")
plt.ylabel("Humedad predicha")
plt.title("Humedad real vs humedad predicha")
plt.grid(True)
plt.show()



errores = np.abs(y_test.values - y_pred)

plt.figure(figsize=(8,5))
plt.plot(errores, marker='o')
plt.xlabel("Muestra de prueba")
plt.ylabel("Error absoluto")
plt.title("Error absoluto por muestra")
plt.grid(True)
plt.show()


plt.figure(figsize=(10,5))
plt.plot(y_test.values, marker='o', label='Humedad real')
plt.plot(y_pred, marker='x', label='Humedad predicha')
plt.xlabel("Muestra de prueba")
plt.ylabel("Humedad")
plt.title("Comparación entre humedad real y predicha")
plt.legend()
plt.grid(True)
plt.show()


plt.figure(figsize=(8,5))
plt.scatter(df["rx_amp"], df["humedad"], alpha=0.8)
plt.xlabel("Amplitud recibida Rx")
plt.ylabel("Humedad")
plt.title("Relación entre amplitud recibida y humedad")
plt.grid(True)
plt.show()


plt.figure(figsize=(8,5))
plt.scatter(df["freq_tx"], df["humedad"], alpha=0.8)
plt.xlabel("Frecuencia Tx")
plt.ylabel("Humedad")
plt.title("Relación entre frecuencia transmitida y humedad")
plt.grid(True)
plt.show()


mejor_modelo_nombre = resultados_df.sort_values("MAE").iloc[0]["Modelo"]
mejor_modelo = modelos[mejor_modelo_nombre]

print("Mejor modelo:", mejor_modelo_nombre)


mejor_modelo.fit(X_train_scaled, y_train)
y_pred = mejor_modelo.predict(X_test_scaled)

comparacion = pd.DataFrame({
    "Humedad real": y_test.values,
    "Humedad predicha": y_pred,
    "Error absoluto": np.abs(y_test.values - y_pred)
})

comparacion


def predecir_humedad(freq_tx, freq_rx, tx_amp, rx_amp, distancia_cm):
    nuevo_dato = pd.DataFrame([{
        'freq_tx': freq_tx,
        'freq_rx': freq_rx,
        'tx_amp': tx_amp,
        'rx_amp': rx_amp,
        'distancia_cm': distancia_cm
    }])

    nuevo_dato_scaled = scaler.transform(nuevo_dato)
    humedad_predicha = mejor_modelo.predict(nuevo_dato_scaled)[0]

    return humedad_predicha

    humedad_estim = predecir_humedad(
    freq_tx=100,
    freq_rx=100,
    tx_amp=2,
    rx_amp=300,
    distancia_cm=10
)

print(f"Humedad estimada: {humedad_estim:.2f}%")



sensibilidad = df.groupby('freq_tx')['rx_amp'].std().reset_index()
sensibilidad = sensibilidad.rename(columns={'rx_amp': 'sensibilidad_rx'})

sensibilidad = sensibilidad.sort_values('sensibilidad_rx', ascending=False)

sensibilidad


plt.figure(figsize=(8,5))
plt.plot(sensibilidad['freq_tx'], sensibilidad['sensibilidad_rx'], marker='o')

plt.xlabel("Frecuencia Tx")
plt.ylabel("Variación de amplitud Rx")
plt.title("Sensibilidad de la amplitud recibida según frecuencia")
plt.grid(True)
plt.show()
