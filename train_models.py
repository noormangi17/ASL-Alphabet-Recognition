# ==========================================
# 2_train_models.py
# Train multiple classical ML models + Evaluation
# ==========================================

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import (accuracy_score, classification_report, 
                             confusion_matrix, precision_recall_fscore_support)
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
import joblib
import os
import warnings
warnings.filterwarnings("ignore")

# ---------------- Load Data ----------------
print("Loading dataset...")
df = pd.read_csv("landmarks_data/asl_landmarks.csv")
print(f"Dataset shape: {df.shape}")

X = df.drop("label", axis=1)
y = df["label"]

# Encode labels
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# ---------------- Train-Test Split ----------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, 
    test_size=0.2, 
    random_state=42, 
    stratify=y_encoded
)

print(f"Training samples : {X_train.shape[0]}")
print(f"Testing samples  : {X_test.shape[0]}")

# ---------------- Models ----------------
models = {
    "Baseline (Most Frequent)": DummyClassifier(strategy="most_frequent"),
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    "SVM (RBF)": SVC(kernel="rbf", random_state=42)
}

# ---------------- Training & Evaluation ----------------
results = []
os.makedirs("models", exist_ok=True)

print("\n" + "="*60)
print("Training Models...")
print("="*60)

for name, model in models.items():
    print(f"\nTraining: {name}")
    
    # Pipeline: Scaling + Model
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", model)
    ])
    
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="weighted", zero_division=0
    )
    
    results.append({
        "Model": name,
        "Accuracy": round(acc, 4),
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "F1-Score": round(f1, 4)
    })
    
    print(f"  Accuracy : {acc:.4f}")
    print(f"  F1-Score : {f1:.4f}")
    
    # Save model
    model_filename = f"models/{name.replace(' ', '_').replace('(', '').replace(')', '')}.pkl"
    joblib.dump(pipeline, model_filename)
    
    # Save detailed report for best models
    if name in ["Random Forest", "SVM (RBF)", "K-Nearest Neighbors"]:
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=le.classes_))

# ---------------- Results Table ----------------
results_df = pd.DataFrame(results)
results_df = results_df.sort_values(by="Accuracy", ascending=False)

print("\n" + "="*60)
print("FINAL COMPARISON TABLE")
print("="*60)
print(results_df.to_string(index=False))

# Save results
results_df.to_csv("models/model_comparison.csv", index=False)
joblib.dump(le, "models/label_encoder.pkl")

print("\nAll models and label encoder saved in 'models/' folder.")
print("Best model will most likely be Random Forest.")