import pandas as pd

#COMP 309 Analytics Project - Bike Theft Data

# Load CSV file
df = pd.read_csv("Bicycle_Thefts_Open_Data_3945305316907060423.csv")

# Show first 5 rows
print(df.head())

#Dataset Shows 35 columns.

# Show column names
print("\nColumns:")
print(df.columns)

print("\nMissing values per column:")
print(df.isnull().sum())

#Note there are missing values for columns Make, Model, Speed, Color, and Cost

print("\nShape (rows, columns):")
print(df.shape)

#This is the total Rows and Columns for the dataset, 39473 Rows, 35 Columns

print("\nBasic stats:")
print(df.describe())

#This is the basic stats, (count, mean, std, min, max, Quartiles)

#In the status column, there is Stolen, Recovered, and Unknown. We have to have a number represent the Recovered bikes,
#since the goal of this project is to build a model that can predict whether a bike will be RETURNED or not.
#This is label encoding.

# Default everything to 0 (NOT returned)
df["RETURNED"] = 0

# If STATUS is RECOVERED, (meaning Returned)  then make it df = 1
df.loc[df["STATUS"] == "RECOVERED", "RETURNED"] = 1

print(df[["STATUS", "RETURNED"]].head())
print("\nValue counts for STATUS:")
print(df["STATUS"].value_counts())
print("\nValue counts for RETURNED:")
print(df["RETURNED"].value_counts())

#The columns picked to predict the model are feature_columns = ["OCC_YEAR", "OCC_MONTH", "OCC_HOUR", "OCC_DOW", "BIKE_COST"]
#These columns were picked because they are not complicated, can easily be converted to numbers


# This converts months (Since they are names; ie; July, August) into numbers, so 0,1,2, etc.
df["OCC_MONTH"] = df["OCC_MONTH"].astype("category").cat.codes

# Days of the week (Same pattern)
df["OCC_DOW"] = df["OCC_DOW"].astype("category").cat.codes

#The columns that are picked, and we are targeting Returned to be predicted.
feature_columns = ["OCC_YEAR", "OCC_MONTH", "OCC_HOUR", "OCC_DOW", "BIKE_COST"]
target_column = "RETURNED"

df_model = df[feature_columns + [target_column]]

print("\nColumns used for the first model:")
print(df_model.columns)

#Out of the columns that were chosen, only BIKE_COST had missing values, so those values must be filled with the median value
#of the entire BIKE_COST column.
median_cost = df_model["BIKE_COST"].median()
df_model["BIKE_COST"] = df_model["BIKE_COST"].fillna(median_cost)

# Check the other columns don't have missing numbers too. (This fills them in with the median values if they were missing. If
#there arn't missing values they will remain the same.
for col in ["OCC_YEAR", "OCC_MONTH", "OCC_HOUR", "OCC_DOW"]:
    df_model[col] = df_model[col].fillna(df_model[col].median())

print("\nNumber of missing values after filling:")
print(df_model.isnull().sum())

from sklearn.model_selection import train_test_split

#To evaluate the performance of the model, the dataset is split into a training set (80%) and a testing set (20%).
#The training set is used to build the model, while the testing set evaluates new unknown data. (This takes 80% of the
#data, trains the model, then takes the remaining 20% to be evaluated later. If 100% of the model was trained, it would
#already have the answers and there would be no difference) This is done with from sklearn.model_selection import train_test_split .

X = df_model[["OCC_YEAR", "OCC_MONTH", "OCC_HOUR", "OCC_DOW", "BIKE_COST"]]
y = df_model["RETURNED"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining size:", len(X_train))
print("Testing size:", len(X_test))

# -----------------------------
# 6) Train Logistic Regression model
# -----------------------------
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Create the model. Try up to 1000 times to find the correct solution
log_model = LogisticRegression(max_iter=1000)

# Train the model
log_model.fit(X_train, y_train)

# Predict on the test set
y_pred = log_model.predict(X_test)

# Print accuracy
accuracy = accuracy_score(y_test, y_pred)
print("\nLogistic Regression Accuracy:", accuracy)

# Print confusion matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

#              Predicted 0     Predicted 1
#Actual 0          7824              0
#Actual 1            71              0

# This models states in the dataset;
#   There are 7,824 cases where the bike was not returned, and the model correctly predicted not returned.
#   There are 0 cases where the bike was not returned, but the model incorrectly predicted returned.
#   There are 71 cases where the bike was actually returned, but the model incorrectly predicted not returned.
#   There are 0 cases where the bike was returned, and the model correctly predicted returned.

# Therefore, the logistic model predicts 0 (not returned) for every bike. Since almost all bikes in the dataset are
# not returned, the model ends up being correct most of the time. However, it fails to identify returned bikes.
# There were 71 cases where a bike was actually returned, and the model predicted 0 for all of them.