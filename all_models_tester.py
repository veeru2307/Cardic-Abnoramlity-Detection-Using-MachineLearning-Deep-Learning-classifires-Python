import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler, LabelEncoder
from keras.api.models import load_model, Sequential
import numpy as np
from sklearn.metrics import accuracy_score

# Load the test data from a CSV file
df_test = pd.read_csv("new_test_data.csv")  # Replace with the path to your test CSV file

# Display the first few rows of the test dataset to inspect the data
print("Test Data:")
print(df_test.head())

# Separate numeric and non-numeric columns
numeric_columns = df_test.select_dtypes(include=['float64', 'int64']).columns
non_numeric_columns = df_test.select_dtypes(exclude=['float64', 'int64']).columns

# Fill missing values in numeric columns with the mean
df_test[numeric_columns] = df_test[numeric_columns].fillna(df_test[numeric_columns].mean())

# Handle non-numeric columns (if any)
if non_numeric_columns.size > 0:
    df_test[non_numeric_columns] = df_test[non_numeric_columns].fillna(df_test[non_numeric_columns].mode().iloc[0])

# Feature selection (drop the irrelevant columns 'no' and 'Time')
df_test = df_test.drop(columns=["no", "Time"])  # Drop the 'no' and 'Time' columns

# Save the correct output values for accuracy calculation
correct_output = df_test["OUTPUT"]

# Drop the OUTPUT column for predictions
df_test = df_test.drop(columns=["OUTPUT"])

# Load the scaler used during training (it's crucial to scale the features the same way as during training)
scaler = StandardScaler()
X_test = scaler.fit_transform(df_test)  # Scale the test data

# Decode the target labels (Normal = 0, Abnormal = 1)
label_encoder = LabelEncoder()
label_encoder.fit(["Normal", "Abnormal"])  # Fit the encoder used during training


# Function to make predictions with a model and calculate accuracy
def make_predictions(model_name, model, X_test, reshape_for_rnn=False):
    print(f"\n{'-' * 50}")
    print(f"Making Predictions with {model_name}...")

    # Reshape for RNN if required
    if reshape_for_rnn:
        X_test = X_test.reshape(X_test.shape[0], 1, X_test.shape[1])

    # Make predictions
    if isinstance(model, Sequential):  # If it's a Keras model (RNN or CNN)
        y_pred = (model.predict(X_test) > 0.5).astype(int)  # For binary classification
    else:  # For sklearn models (SVM, Random Forest, HistGradientBoosting)
        y_pred = model.predict(X_test)

    # Decode predictions (inverse transform)
    y_pred_decoded = label_encoder.inverse_transform(y_pred)

    # Add the predictions to the test dataframe
    df_test["Predicted_OUTPUT"] = y_pred_decoded

    # Calculate accuracy
    accuracy = accuracy_score(correct_output, y_pred_decoded)
    print(f"Accuracy for {model_name}: {accuracy * 100:.2f}%")

    print(f"Predictions with {model_name}:")
    print(df_test.head())  # Show the predictions

    return y_pred_decoded, accuracy


# Test RNN Model
rnn_model = load_model("models/rnn_model.h5")  # Load the trained RNN model
_, rnn_accuracy = make_predictions("RNN", rnn_model, X_test, reshape_for_rnn=True)

# Test CNN Model
cnn_model = load_model("models/cnn_model.h5")  # Load the trained CNN model
_, cnn_accuracy = make_predictions("CNN", cnn_model, X_test)

# Test SVM Model
svm_model = joblib.load("models/svm_model.pkl")  # Load the trained SVM model
_, svm_accuracy = make_predictions("SVM", svm_model, X_test)

# Test Random Forest Model
rf_model = joblib.load("models/rf_model.pkl")  # Load the trained Random Forest model
_, rf_accuracy = make_predictions("Random Forest", rf_model, X_test)

# Test HistGradientBoostingClassifier Model
hgb_model = joblib.load("models/HGBC_model.pkl")  # Load the trained HistGradientBoostingClassifier model
_, hgb_accuracy = make_predictions("HistGradientBoostingClassifier", hgb_model, X_test)

# Optionally, save the predictions to a new CSV file
df_test.to_csv("test_with_predictions.csv", index=False)
