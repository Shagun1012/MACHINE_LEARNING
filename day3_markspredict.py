# linear regression
#  It assumes that there is a linear relationship between the input and output
# Uses a best‑fit line to make predictions
# Commonly used in forecasting, trend analysis, and predictive modelling

# Limitation ----

# Assumes Linearity: The method assumes the relationship between the variables is linear. If the relationship is non-linear, linear regression might not work well.
# Sensitivity to Outliers: Outliers can significantly affect the slope and intercept, 
# skewing the best-fit line.

# y=mx+c use least square method to find the best fit curve 
# cost function is (1/N)(summation 1 to n (y(pridict)-y(actual))^2)
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn import metrics

mydata= pd.read_excel("Uni_Data.xlsx")
mydata.head()
x=mydata[["Input"]]
y=mydata[["Output"]]
plt.plot(x,y,'ro')
plt.xlabel("Input")
plt.ylabel("Output")
plt.show()
xtrain,xtest,ytrain,ytest=train_test_split(x,y,test_size=0.3,random_state=42)
print(xtrain,ytrain)
#linear regression
lr=LinearRegression() 
lr.fit(xtrain,ytrain)   #builds model 
yp=lr.predict(xtest)
plt.plot(xtest,yp,color="green")
plt.scatter(xtest,ytest)
plt.show()
Mae=metrics.mean_absolute_error(ytest,yp)
MSE=metrics.mean_squared_error(ytest,yp)
RMSE=np.sqrt(MSE)
print("MAE",Mae,"MSE",MSE,"RMSE",RMSE)

hours1=np.array([0,8,4.5,6.2,3.6])
hourdf=pd.DataFrame(hours1)
yp=lr.predict(hourdf)
comb=np.hstack((hourdf,yp))
print("Number of Hours\t","Marks Obtained")
print(comb)

inhours=float(input("Enter numbers of Hours studied:"))
indf=pd.DataFrame([[inhours]])
indf.columns=["Input"]
print(indf)
yp=lr.predict(indf)
print("Your predicted Marks are:",yp)

# linear regression has overfitting problem  like values might go out of range 