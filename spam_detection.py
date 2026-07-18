# ============================================
# SPAM DETECTION PROJECT
# Author: Kamalini P
# ============================================

# Import Libraries
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

import matplotlib.pyplot as plt
import seaborn as sns

# ============================================
# LOAD DATASET
# ============================================

print("Loading Dataset...\n")

df = pd.read_csv("spam_detection_dataset.csv")

print("Dataset Loaded Successfully!\n")

# ============================================
# DISPLAY FIRST 5 ROWS
# ============================================

print("First 5 Rows of Dataset:\n")
print(df.head())

# ============================================
# DATASET INFORMATION
# ============================================

print("\n----------------------------------------")
print("Dataset Information")
print("----------------------------------------")
print(df.info())

# ============================================
# MISSING VALUES
# ============================================

print("\n----------------------------------------")
print("Missing Values")
print("----------------------------------------")
print(df.isnull().sum())

# ============================================
# STATISTICAL SUMMARY
# ============================================

print("\n----------------------------------------")
print("Statistical Summary")
print("----------------------------------------")
print(df.describe())

# ============================================
# FEATURES AND TARGET
# ============================================

X = df.drop("is_spam", axis=1)

y = df["is_spam"]

# ============================================
# SPLIT DATASET
# ============================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining Data Shape :", X_train.shape)
print("Testing Data Shape  :", X_test.shape)

# ============================================
# TRAIN MODEL
# ============================================

print("\nTraining Model...")

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

print("Model Trained Successfully!")

# ============================================
# MAKE PREDICTIONS
# ============================================

predictions = model.predict(X_test)

# ============================================
# ACCURACY
# ============================================

accuracy = accuracy_score(y_test, predictions)

print("\n----------------------------------------")
print("MODEL ACCURACY")
print("----------------------------------------")

print(f"Accuracy : {accuracy*100:.2f}%")

# ============================================
# CLASSIFICATION REPORT
# ============================================

print("\n----------------------------------------")
print("CLASSIFICATION REPORT")
print("----------------------------------------")

print(classification_report(y_test, predictions))

# ============================================
# CONFUSION MATRIX
# ============================================

cm = confusion_matrix(y_test, predictions)

print("\n----------------------------------------")
print("CONFUSION MATRIX")
print("----------------------------------------")

print(cm)

# ============================================
# PLOT CONFUSION MATRIX
# ============================================

plt.figure(figsize=(6,5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.title("Spam Detection Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

plt.show()

# ============================================
# FEATURE IMPORTANCE
# ============================================

importance = model.feature_importances_

feature_names = X.columns

feature_importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\n----------------------------------------")
print("FEATURE IMPORTANCE")
print("----------------------------------------")

print(feature_importance)

plt.figure(figsize=(8,5))

plt.bar(
    feature_importance["Feature"],
    feature_importance["Importance"]
)

plt.title("Feature Importance")
plt.xlabel("Features")
plt.ylabel("Importance")

plt.xticks(rotation=45)

plt.tight_layout()

plt.show()

# ============================================
# TEST WITH NEW SAMPLE
# ============================================

print("\n----------------------------------------")
print("TESTING NEW EMAIL")
print("----------------------------------------")

sample_email = pd.DataFrame({
    "num_links":[3],
    "num_words":[120],
    "has_offer":[1],
    "sender_score":[0.40],
    "all_caps":[1]
})

prediction = model.predict(sample_email)

if prediction[0] == 1:
    print("Prediction : SPAM EMAIL")
else:
    print("Prediction : NOT SPAM")

print("\nProject Completed Successfully!")