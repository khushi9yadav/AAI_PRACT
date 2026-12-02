#Practical 8 – Time Series Forecasting
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM,Dense

d = np.sin(np.linspace(0,100,1000))
x = np.array([d[i:i+10] for i in range(990)]).reshape(-1,10,1)
y = d[10:]

m = Sequential([LSTM(50),Dense(1)])
m.compile("adam","mse")
m.fit(x[:800],y[:800],epochs=10)

plt.plot(y[800:],label="Actual")
plt.plot(m.predict(x[800:]),label="Predicted")
plt.legend()
plt.show()
