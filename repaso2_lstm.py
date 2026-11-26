import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

# 1. Load and sort
df = pd.read_csv("pollution.csv")
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date")

data = df[["pollution"]].values

# 2. Train / Test split
split = int(len(data) * 0.8)
train, test = data[:split], data[split:]

# 3. Normalize
scaler = MinMaxScaler()
train = scaler.fit_transform(train)
test = scaler.transform(test)

# 4. Create sequences
def sequences(data, window=10):
    X, y = [], []
    for i in range(window, len(data)):
        X.append(data[i-window:i])
        y.append(data[i])
    return np.array(X), np.array(y)

X_train, y_train = sequences(train)
X_test, y_test = sequences(np.concatenate([train[-10:], test]))

# 5. LSTM model
model = Sequential([
    LSTM(32, input_shape=(10, 1)),
    Dense(1)
])

model.compile(optimizer="adam", loss="mse")
model.fit(X_train, y_train, epochs=5, batch_size=32)

# 6. Evaluate
print("Test loss:", model.evaluate(X_test, y_test))

# 7. Predict next value
X_new = train[-10:].reshape(1, 10, 1)
prediction = scaler.inverse_transform(model.predict(X_new))

print("Next prediction:", prediction[0][0])