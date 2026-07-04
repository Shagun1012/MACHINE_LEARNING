import pandas as pd 
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler

data1= pd.read_csv("messy_data.csv")
print(data1)
# to print 5values from bottom
print(data1.tail())
# gives all info 
print(data1.info())
# describe gives mean median standrd deviation
print(data1.describe())
# gives a sample of which kind of data is descibed
print(data1.sample())
# tells how many rows and columns
print(data1.shape)
# checks the null values

# print(data1.isnull())

# gives null value in number

# print(data1.isnull().sum())
# print(data1.sort_values(by="Income",ascending=True))
# print(data1.duplicated())

# duplicate ko count krke bta diya

# print(data1.duplicated().sum())

# nan values ht gyi
# print(data1.dropna())
# print(data1.dropna(inplace=True))

data1["Age"].fillna(data1["Age"].median(),inplace=True)
print(data1["Age"])
data1["Income"].fillna(data1["Income"].mean(),inplace=True)
print(data1["Income"])

# 0index because mode me 0 1 aayega mtlb male female to 0 index wali value le li chahe to 1 ki bhi value le skte hai

data1["Gender"].fillna(data1["Gender"].mode()[0],inplace=True)
print(data1["Gender"])

data1["City"].fillna(data1["City"].mode()[0],inplace=True)
print(data1["City"])


# remove duplicate value

data1.drop_duplicates(inplace=True)
print(data1)

data1["Date_of_Joining"]=pd.to_datetime(data1["Date_of_Joining"])
print(data1)
data1["Date_of_Joining"].fillna("2020-01-01",inplace=True)
print(data1["Date_of_Joining"])
data1["Gender"]=data1["Gender"].astype("category")
print(data1)
print(type(data1))
# to find quantile

Q1= data1["Income"].quantile(0.25)
Q3 = data1["Income"].quantile(0.75)
IQR=Q3-Q1
print(Q1)
print(Q3)
print(IQR)

data1=data1[(data1["Income"]>=Q1-1.5*IQR) & (data1["Income"]<=Q3+1.5*IQR)]
print(data1)

# ONE HOT ENCODING

data1=pd.get_dummies(data1,columns=["City"],drop_first=True,dtype=int)
print(data1)

# GENDER IN 0 AND 1 
le=LabelEncoder()
data1["Gender"]=le.fit_transform(data1["Gender"])
print(data1)


st=StandardScaler()
data1[["Age"]]=st.fit_transform(data1[["Age"]])
print(data1)
data1[["Income"]]=st.fit_transform(data1[["Income"]])
print(data1)