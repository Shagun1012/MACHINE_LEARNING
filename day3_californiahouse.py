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
df["Medhouseval"]