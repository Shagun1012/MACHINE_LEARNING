
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import pickle

# Load dataset

df = pd.read_csv('test/dataset9000.csv')

# Preprocessing

X = df.drop('Role', axis=1)
y = df['Role']

# Encode target

le = LabelEncoder()
y = le.fit_transform(y)

# Convert categorical features

X = pd.get_dummies(X)

# Save column names

columns = X.columns

# Split

X_train, X_test, y_train, y_test = train_test_split(
X, y, test_size=0.2, random_state=42
)

# Model Training

model = RandomForestClassifier(n_estimators=150, random_state=42)
model.fit(X_train, y_train)

# Predictions

y_pred = model.predict(X_test)

# Evaluation

print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# Manual Input (LIKE YOUR STYLE)

print("Enter your skills (0 = No, 1 = Yes):\n")

input_data = []

for col in columns:
    val = int(input(f"{col}: "))
    input_data.append(val)

# Convert to DataFrame

indf = pd.DataFrame([input_data], columns=columns)

# Prediction

prediction = model.predict(indf)
result = le.inverse_transform(prediction)

print(" Predicted Role:", result[0])

# Save Model

with open("job_model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("label_encoder.pkl", "wb") as f:
    pickle.dump(le, f)

with open("columns.pkl", "wb") as f:
    pickle.dump(columns, f)

print(" Model saved successfully")
