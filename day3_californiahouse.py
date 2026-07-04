import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.linear_model import LinearRegression, Ridge,Lasso
from sklearn.metrics import mean_squared_error,r2_score
data=fetch_california_housing()
print(data.DESCR)  #Gives description of data which we imported
df=pd.DataFrame(data.data,columns=data.feature_names)
df["Medhouseval"]=data.target
df.head()

# preprocessing
X= df.drop('Medhouseval',axis=1)
y=df['Medhouseval']
X_train,X_test,y_train,y_test= train_test_split(X,y,test_size=0.2,random_state=42)
scaler=StandardScaler()
X_train_scaled=scaler.fit_transform(X_train)
X_test_scaled=scaler.transform(X_test)

# linearregression
lr=LinearRegression()
lr.fit(X_train_scaled,y_train)
y_pred_lr=lr.predict(X_test_scaled)
RMSE_L=np.sqrt(mean_squared_error(y_test,y_pred_lr))
R2_L=r2_score(y_test,y_pred_lr)
print("RMSE:",RMSE_L)
print("R^2 Score:",R2_L)

# polynomial regression
poly=PolynomialFeatures(degree=2)  #degree means highest power
X_train_poly=poly.fit_transform(X_train_scaled)
X_test_poly = poly.transform(X_test_scaled)
pr=LinearRegression()
pr.fit(X_train_poly,y_train)
y_pred_pr = pr.predict(X_test_poly)
RMSE_P=np.sqrt(mean_squared_error(y_test,y_pred_pr))
R2_P=r2_score(y_test,y_pred_pr)
print("RMSE:",RMSE_P)
print("R^2 Score:",R2_P)


# Ridge Regression
ridge=Ridge(alpha=1.0)
ridge.fit(X_train_scaled,y_train)
y_pred_ridge=ridge.predict(X_test_scaled)
RMSE_R=np.sqrt(mean_squared_error(y_test,y_pred_ridge))
R2_R=r2_score(y_test,y_pred_ridge)
print("RMSE:",RMSE_R)
print("R^2 Score:",R2_R)

# Lasso Regression
lasso=Lasso(alpha=0.1)
lasso.fit(X_train_scaled,y_train)
y_pred_lasso=lasso.predict(X_test_scaled)
RMSE_LA=np.sqrt(mean_squared_error(y_test,y_pred_lasso))
R2_LA=r2_score(y_test,y_pred_lasso)
print("RMSE:",RMSE_LA)
print("R^2 Score:",R2_LA)

Metrics=pd.DataFrame({
    "Model":["Linear regression","Polynomial regression","Ridge Regression","Lasso Regression"],
    "RMSE":[RMSE_L,RMSE_P,RMSE_R,RMSE_LA],
    "R^2 Score":[R2_L,R2_P,R2_R,R2_LA]
})
print(Metrics)
med_inc=float(input("Enter the median income:"))
house_age=float(input("Enter the house age:"))
ave_rooms=float(input("Enter the average number of rooms per houehold"))
ave_bedrooms=float(input("Enter the average number of bedrooms per houehold"))
pop=float(input("Enter the average population of a household:"))
ave_occup=float(input("Enter the average number of households:"))
lat=float(input("Enter the latitude:"))
long=float(input("Enter the longitude:"))
indf=pd.DataFrame([[med_inc,house_age,ave_rooms,ave_bedrooms,pop,ave_occup,lat,long]])
indf.columns=["MedInc","HouseAge","AveRooms","AveBedrms","Population","AVeOccupation","Latitude","Longitude"]
indf_scaled=scaler.transform(indf)
indf_poly=poly.transform(indf_scaled)
indf_pr=pr.predict(indf_poly)