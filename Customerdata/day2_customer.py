import pandas as pd 
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler
data=pd.read_csv("customers_data.csv")
print(data)
data.drop_duplicates(inplace=True)
print(data)
print(data.isnull().sum())
data["Age"] = data["Age"].fillna(data["Age"].median())
data["Income"] = data["Income"].fillna(data["Income"].median())
data["Spending_Score"] = data["Spending_Score"].fillna(data["Spending_Score"].median())
data["Gender"]=data["Gender"].fillna(data["Gender"].mode()[0])
data["City"]=data["City"].fillna(data["City"].mode()[0])
data["Purchased"]=data["Purchased"].fillna(data["Purchased"].mode()[0])
data=pd.get_dummies(data,columns=["City"],dtype=int)
le=LabelEncoder()
data["Gender"]=le.fit_transform(data["Gender"])
data["Purchased"]=data["Purchased"].astype("category")
st=StandardScaler()
data[["Age"]]=st.fit_transform(data[["Age"]])
data[["Income"]]=st.fit_transform(data[["Income"]])
print(data.info())
print(data)
# data.to_csv("day2_2.py",index=False)

plt.scatter(data["Income"],data["Purchased"])


plt.show()