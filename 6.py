import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

data = {
    "X": [32.50234527,53.42680403,61.53035803,47.47563963,59.81320787,
          55.14218841,52.21179669,39.29956669,48.10504169,52.55001444,
          45.41973014,54.35163488,44.1640495,58.16847072,56.72720806,
          48.95588857,44.68719623,60.29732685,45.61864377,38.81681754,
          66.18981661,65.41605175,47.48120861,41.57564262],
    
    "Y": [31.70700585,68.77759598,62.5623823,71.54663223,87.23092513,
          78.21151827,79.64197305,59.17148932,75.3312423,71.30087989,
          55.16567715,82.47884676,62.00892325,75.39287043,81.43619216,
          60.72360244,82.89250373,97.37989686,48.84715332,56.87721319,
          83.87856466,118.5912173,57.25181946,51.39174408]
}

df = pd.DataFrame(data)

X = df["X"].values
y = df["Y"].values

m = 0
c = 0
learning_rate = 0.0001
epochs = 1000
n = len(X)

for _ in range(epochs):
    y_pred = m * X + c
    dm = (-2/n) * np.sum(X * (y - y_pred))
    dc = (-2/n) * np.sum(y - y_pred)
    m = m - learning_rate * dm
    c = c - learning_rate * dc

print("Slope (m):", m)
print("Intercept (c):", c)

plt.scatter(X, y, color="blue")
plt.plot(X, m * X + c, color="red")
plt.xlabel("X values")
plt.ylabel("Y values")
plt.title("Linear Regression using Gradient Descent")
plt.show()
