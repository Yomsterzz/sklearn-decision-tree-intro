import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# Reading the dataset
df = pd.read_csv("Intro to ML/data.csv")

# Taking care of missing values
imputer = SimpleImputer(missing_values=np.nan, strategy="mean")
#df[["Age", "Salary"]] = imputer.fit_transform(df[["Age", "Salary"]])
#df.fillna(method="ffill", inplace=True)
df.fillna({"Age": 45, "Salary": 90000}, inplace=True)

# Creating a machine learning algorithm:
# Grouping all the features for making prediction: X is the training data, Y is the thing we're trying to predict
X = df.iloc[0:, :-1].values
Y = df.iloc[0:, -1].values

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.15, random_state=42)

# Scaling the features
scaler = StandardScaler()
X_train[:, 1:] = scaler.fit_transform(X_train[:, 1:])
X_test[:, 1:] = scaler.fit_transform(X_test[:, 1:])



