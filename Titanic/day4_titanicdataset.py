# classification is done by
# logistic regression
# decision tree
# random forest

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
#load dataset
df = pd.read_csv("titanic.csv")
# fill missing value
df.drop(['PassengerId',"Name","Ticket","Cabin"],axis=1,inplace=True)
df["Age"].fillna(df["Age"].median(),inplace=True)
df["Embarked"].fillna(df["Embarked"].mode()[0],inplace=True)
label_inc=LabelEncoder()
df["Sex"]=label_inc.fit_transform(df["Sex"])
df["Embarked"]=label_inc.fit_transform(df["Embarked"])
X=df.drop("Survived",axis=1)
Y=df["Survived"]
X_train,X_test,Y_train,Y_test=train_test_split(X, Y, test_size=0.2, random_state=42)
# scaling 
sc=StandardScaler()
X_train_scaled=sc.fit_transform(X_train)
X_test_scaled=sc.transform(X_test)
# logistic regression
log_model=LogisticRegression(max_iter=1000)
log_model.fit(X_train_scaled,Y_train)
y_pred_log=log_model.predict(X_test_scaled)
print("Logistic Regression Accuracy:",accuracy_score(Y_test,y_pred_log))
print(confusion_matrix(Y_test,y_pred_log))
print(classification_report(Y_test,y_pred_log))

# decision tree
dt_model=DecisionTreeClassifier(random_state=42)
dt_model.fit(X_train,Y_train)
y_pred_dt=dt_model.predict(X_test)
print("Decision Tree Accuracy:",accuracy_score(Y_test,y_pred_dt))
print(confusion_matrix(Y_test,y_pred_dt))
print(classification_report(Y_test,y_pred_dt))

# random forest
rf_model=RandomForestClassifier(n_estimators=100,random_state=42)
rf_model.fit(X_train,Y_train)
y_pred_rf=rf_model.predict(X_test)
print("Random Forest accuracy:",accuracy_score(Y_test,y_pred_rf))
print(confusion_matrix(Y_test,y_pred_rf))
print(classification_report(Y_test,y_pred_rf))

#Support Vector Machine
svm_model = SVC(kernel='rbf',C=1.0,gamma='scale')
svm_model.fit(X_train_scaled, Y_train)
y_pred_svm = svm_model.predict(X_test_scaled)
print("SVM Accuracy:", accuracy_score(Y_test, y_pred_svm))
print(confusion_matrix(Y_test, y_pred_svm))
print(classification_report(Y_test, y_pred_svm))

# for better comparison

metrics = pd.DataFrame({
    "Model": ["Logistic Regression", "Decision Tree", "Random Forest", "SVM"],
    "Accuracy": [
        accuracy_score(Y_test, y_pred_log),
        accuracy_score(Y_test, y_pred_dt),
        accuracy_score(Y_test, y_pred_rf),
        accuracy_score(Y_test, y_pred_svm)
    ]
})

print(metrics)