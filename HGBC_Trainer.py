import pandas as pd
from sklearn.model_selection import train_test_split, RandomizedSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt
import joblib
import numpy as np  # Import numpy
from scipy.stats import randint, uniform

# Load the dataset from a CSV file
df = pd.read_csv("heart_health_train_data.csv")  # Replace with the path to your CSV file

# Display the first few rows to inspect the data
print(df.head())

# Separate numeric and non-numeric columns
numeric_columns = df.select_dtypes(include=['float64', 'int64']).columns
non_numeric_columns = df.select_dtypes(exclude=['float64', 'int64']).columns

# Fill missing values in numeric columns with the mean
df[numeric_columns] = df[numeric_columns].fillna(df[numeric_columns].mean())

# Handle missing values in non-numeric columns (e.g., 'OUTPUT')
df[non_numeric_columns] = df[non_numeric_columns].fillna(df[non_numeric_columns].mode().iloc[0])

# Feature selection (dropping irrelevant columns like 'no' and 'Time')
X = df.drop(columns=["no", "Time", "OUTPUT"])
y = df["OUTPUT"]

# Encode the target variable (e.g., Normal = 0, Abnormal = 1)
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(y)  # Normal = 0, Abnormal = 1

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Standardize the features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Handle class imbalance by using balanced class weights (for HistGradientBoostingClassifier)
class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
class_weight_dict = {0: class_weights[0], 1: class_weights[1]}

# --- Hyperparameter tuning using RandomizedSearchCV for faster performance ---

# Define the parameter grid for HistGradientBoostingClassifier (faster alternative)
param_dist = {
    'max_iter': [100, 200, 300],
    'max_depth': [5, 10, 15, None],
    'learning_rate': uniform(0.01, 0.1),  # Random float between 0.01 and 0.1
    'min_samples_leaf': randint(1, 10),  # Random integer between 1 and 10
    'max_bins': [2, 10, 50, 100, 255],  # Adjusted to valid range [2, 255]
}

# Use HistGradientBoostingClassifier for faster gradient boosting
hgb_model = HistGradientBoostingClassifier(random_state=42, max_iter=100, class_weight='balanced')

# Perform RandomizedSearchCV
random_search = RandomizedSearchCV(hgb_model, param_distributions=param_dist, n_iter=20, cv=3, scoring='accuracy', n_jobs=-1, random_state=42)
random_search.fit(X_train, y_train)

# Best hyperparameters
print("Best Hyperparameters found by RandomizedSearchCV:", random_search.best_params_)

# Use the best model found by RandomizedSearchCV
best_hgb_model = random_search.best_estimator_

# Train the model with the best hyperparameters
best_hgb_model.fit(X_train, y_train)

# Make predictions on the test set
y_pred = best_hgb_model.predict(X_test)

# Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy:.2f}")
print("Classification Report:")
print(classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:")
print(cm)

# Plot confusion matrix
plt.figure(figsize=(6, 4))
plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
plt.title("Confusion Matrix")
plt.colorbar()
plt.xlabel('Predicted label')
plt.ylabel('True label')
plt.xticks([0, 1], ['Normal', 'Abnormal'])
plt.yticks([0, 1], ['Normal', 'Abnormal'])
plt.show()

# Cross-validation for more reliable performance estimation
cv_scores = cross_val_score(best_hgb_model, X_train, y_train, cv=3, scoring='accuracy', n_jobs=-1)
print("Cross-Validation Scores:", cv_scores)
print("Mean Cross-Validation Accuracy:", cv_scores.mean())

# Save the trained model to a file
joblib.dump(best_hgb_model, f"models/HGBC_model.pkl")
