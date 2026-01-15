import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
dataset= pd.read_csv('50_Startups.csv')
dataset.head()
dataset.describe()
X=dataset[['Petrol_tax','Average_Income','Paved_Highways','Population_Driver_licence(%)']]
y=dataset['Petrol_Consumption']
from sklearn.model_selection import train_test_split
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=0)
from sklearn.linear_model import LinearRegression
regressor=LinearRegression()
regressor.fit(X_train,y_train)
y_pred=regressor.predict(X_test)
regressor.coef_
regressor.intercept_
import statsmodels.api as sm
X=sm.add_constant(X)
X_opt=X.iloc[:,[0,1,2,3,4]]
from sklearn import metrics
print('Mean Absolute Error:', metrics.mean_absolute_error(y_test, y_pred))
print('Mean Squared Error:', metrics.mean_squared_error(y_test, y_pred))
print('Root Mean Squared Error:', np.sqrt(metrics.mean_squared_error(y_test, y_pred)))
