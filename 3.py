import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

data = {
    "PassengerId": [1,2,3,4,5,6,7,8,9,10,11,12,13],
    "Survived": [0,1,1,1,0,0,0,0,1,1,1,1,0],
    "Pclass": [3,1,3,1,3,3,1,3,3,2,3,1,3],
    "Sex": ["male","female","female","female","male","male","male","male",
            "female","female","female","female","male"],
    "Age": [22,38,26,35,35,None,54,2,27,14,4,58,20]
}

df = pd.DataFrame(data)

df_cleaned = df.dropna()

print(df_cleaned)

sns.set(style="whitegrid")

plt.figure(figsize=(6,4))
sns.countplot(x="Survived", data=df_cleaned)
plt.xlabel("Survived (0 = No, 1 = Yes)")
plt.ylabel("Count")
plt.show()

plt.figure(figsize=(6,4))
sns.countplot(x="Sex", hue="Survived", data=df_cleaned)
plt.xlabel("Gender")
plt.ylabel("Count")
plt.show()

plt.figure(figsize=(6,4))
sns.countplot(x="Pclass", hue="Survived", data=df_cleaned)
plt.xlabel("Passenger Class")
plt.ylabel("Count")
plt.show()
