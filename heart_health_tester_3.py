import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import LabelEncoder

# Load the trained model
model = joblib.load("trained_model.pkl")

# Load the test data from a CSV file
df_test = pd.read_csv("test_one.csv")  # Replace with the path to your test CSV file

# Display the first few rows of the test dataset to inspect the data
print("Test Data:")
print(df_test.head())

# Separate numeric and non-numeric columns
numeric_columns = df_test.select_dtypes(include=['float64', 'int64']).columns
non_numeric_columns = df_test.select_dtypes(exclude=['float64', 'int64']).columns

# Fill missing values in numeric columns with the mean
df_test[numeric_columns] = df_test[numeric_columns].fillna(df_test[numeric_columns].mean())

# Only handle non-numeric columns if they exist
if non_numeric_columns.size > 0:
    df_test[non_numeric_columns] = df_test[non_numeric_columns].fillna(df_test[non_numeric_columns].mode().iloc[0])

# Feature selection (drop the irrelevant columns 'no' and 'Time')
df_test = df_test.drop(columns=["no", "Time"])  # Drop the 'no' and 'Time' columns

# Now df_test should have 4 features: 'HR', 'RESP', 'SpO2', 'TEMP'
print("Test Data After Dropping Unused Columns:")
print(df_test.head())

# Load the scaler used during training (it's crucial to scale the features in the same way as during training)
scaler = StandardScaler()
X_test = scaler.fit_transform(df_test)  # Scale the test data

# Predict the output using the trained model
y_pred = model.predict(X_test)

# Decode the predictions (assuming the output variable was encoded during training)
# If the output was encoded as 'Normal' = 0, 'Abnormal' = 1, you can reverse the encoding.
label_encoder = LabelEncoder()
label_encoder.fit(["Normal", "Abnormal"])  # Fit the encoder used during training

# Decode predictions
y_pred_decoded = label_encoder.inverse_transform(y_pred)

# Add the predictions to the test dataframe
df_test["Predicted_OUTPUT"] = y_pred_decoded

# Display the dataframe with predictions
print("Test Data with Predictions:")
print(df_test)

# Optionally, save the predictions to a new CSV file
df_test.to_csv("test_with_predictions.csv", index=False)
