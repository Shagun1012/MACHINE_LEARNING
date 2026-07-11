import pandas as pd 
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn import metrics
data=pd.read_csv("salary_data.csv")
x=data[["YearsExperience"]]
y=data[["Salary"]]
xtrain,xtest,ytrain,ytest=train_test_split(x,y,test_size=0.3,random_state=42)
print(xtrain,ytrain)
#linear regression
lr=LinearRegression() 
lr.fit(xtrain,ytrain)   #builds model 
pre=lr.predict(xtest)
plt.plot(xtest,pre,color="green")
plt.scatter(xtest,ytest)
plt.show()
Mae=metrics.mean_absolute_error(ytest,pre)
MSE=metrics.mean_squared_error(ytest,pre)
RMSE=np.sqrt(MSE)
print("MAE",Mae,"MSE",MSE,"RMSE",RMSE)

years1=float(input("Enter years of experience:"))
salary1=pd.DataFrame([[years1]])
salary1.columns=["YearsExperience"]
print(salary1)
pre=lr.predict(salary1)
print("Your predicted Marks are:",pre)