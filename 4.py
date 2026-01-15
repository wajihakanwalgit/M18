import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

data = np.array([
    [32.50234527, 31.70700585],
    [53.42680403, 68.77759598],
    [61.53035803, 62.5623823],
    [47.47563963, 71.54663223],
    [59.81320787, 87.23092513],
    [55.14218841, 78.21151827],
    [52.21179669, 79.64197305],
    [39.29956669, 59.17148932],
    [48.10504169, 75.3312423],
    [52.55001444, 71.30087989],
    [45.41973014, 55.16567715],
    [54.35163488, 82.47884676],
    [44.1640495, 62.00892325],
    [58.16847072, 75.39287043],
    [56.72720806, 81.43619216]
])

X = data[:, 0].reshape(-1, 1)
y = data[:, 1]

model = LinearRegression()
model.fit(X, y)

y_pred = model.predict(X)

print("Slope:", model.coef_[0])
print("Intercept:", model.intercept_)

plt.scatter(X, y, color="blue")
plt.plot(X, y_pred, color="red")
plt.xlabel("X values")
plt.ylabel("Y values")
plt.title("Linear Regression Model")
plt.show()
