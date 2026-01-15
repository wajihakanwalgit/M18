import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

data = {
    "X": [32.50234527, 53.42680403, 61.53035803, 47.47563963, 59.81320787,
          55.14218841, 52.21179669, 39.29956669, 48.10504169, 52.55001444,
          45.41973014, 54.35163488, 44.1640495, 58.16847072, 56.72720806],
    "Y": [31.70700585, 68.77759598, 62.5623823, 71.54663223, 87.23092513,
          78.21151827, 79.64197305, 59.17148932, 75.3312423, 71.30087989,
          55.16567715, 82.47884676, 62.00892325, 75.39287043, 81.43619216]
}

df = pd.DataFrame(data)

X = df[["X"]]
y = df["Y"]

model = LinearRegression()
model.fit(X, y)

y_pred = model.predict(X)

mse = mean_squared_error(y, y_pred)
r2 = r2_score(y, y_pred)

print("Slope:", model.coef_[0])
print("Intercept:", model.intercept_)
print("Mean Squared Error:", mse)
print("R^2 Score:", r2)

plt.scatter(X, y, color="blue")
plt.plot(X, y_pred, color="red")
plt.xlabel("X values")
plt.ylabel("Y values")
plt.title("Regression Model")
plt.show()
