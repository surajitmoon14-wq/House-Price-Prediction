#!/usr/bin/env python3
"""
Script to retrain and save models using joblib for compatibility
This reproduces the essential parts of the notebook to generate new model files
"""

import warnings
warnings.simplefilter('ignore')

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, RandomizedSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
from catboost import CatBoostRegressor
import joblib

# Load Boston dataset from original source (since load_boston was removed)
print("Loading Boston dataset from original source...")
data_url = "http://lib.stat.cmu.edu/datasets/boston"
raw_df = pd.read_csv(data_url, sep="\s+", skiprows=22, header=None)
data = np.hstack([raw_df.values[::2, :], raw_df.values[1::2, :2]])
target = raw_df.values[1::2, 2]

# Convert to DataFrame with proper column names
feature_names = ['CRIM', 'ZN', 'INDUS', 'CHAS', 'NOX', 'RM', 'AGE', 'DIS', 'RAD', 'TAX', 'PTRATIO', 'B', 'LSTAT']
data_df = pd.DataFrame(data, columns=feature_names)
data_df['PRICE'] = target

print(f"Dataset shape: {data_df.shape}")
print("Preparing data...")
X = data_df.drop('PRICE', axis=1)
y = data_df['PRICE']

# Split the data
x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

# Scale the data
ss = StandardScaler()
x_train = ss.fit_transform(x_train)
x_test = ss.transform(x_test)

print("Training CatBoost model...")
lr = CatBoostRegressor()

param_dist = {
    'depth': [4, 6, 8],
    'learning_rate': [0.1, 0.01, 0.001],
    'l2_leaf_reg': [1, 3, 5, 7],
    'bagging_temperature': [0.5, 1, 1.5],
    'border_count': [32, 64, 128],
    'iterations': [100, 200, 300]
}

# Use fewer iterations for faster training
random_search = RandomizedSearchCV(lr, param_dist, n_iter=10, cv=3, random_state=0, n_jobs=-1)
random_search.fit(x_train, y_train)

print("Model training completed!")
print(f"Best parameters: {random_search.best_params_}")
print(f"Best score: {random_search.best_score_:.4f}")

# Test the model
y_pred = random_search.predict(x_test)
r2 = r2_score(y_test, y_pred)
print(f"R2 Score on test set: {r2:.4f}")

# Save models with joblib
print("Saving models with joblib...")
joblib.dump(random_search, 'housepred.pkl')
joblib.dump(ss, 'scaler.pkl')

print("Models saved successfully!")

# Test loading
print("Testing model loading...")
loaded_model = joblib.load('housepred.pkl')
loaded_scaler = joblib.load('scaler.pkl')

# Test prediction
test_data = x_test[:1]
test_scaled = loaded_scaler.transform(test_data)
prediction = loaded_model.predict(test_scaled)
print(f"Test prediction: {prediction[0]:.2f}")
print("Model loading test passed!")