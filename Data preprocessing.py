import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
df = pd.read_csv('data.csv')
df.head()
df.shape()
df.describe()
df.info()
df.isnull().sum()
sns.heatmap(df.isnull(),  cmap='spring')
df.drop("deck",axis=1, inplace=True)
df.dropna(inplace=True)
sns.heatmap(df.isnull(),  cbar=False)
df.isnull.sum()
pd.get_dummies(df['sex'].head())
sex=pd.get_dummies(df['sex'],drop_first=True)
pd.get_dummies(df['embarked'].head(4))
embarked=pd.get_dummies(df['embarked'],drop_first=True)
pclass=pd.get_dummies(df['pclass'],drop_first=True)
df=pd.concat([df,sex,embarked,pclass],axis=1)
print(df.isnull().sum())
df.fillna(df.mean(), inplace=True)
sns.boxplot(x=df['column_name'])
 