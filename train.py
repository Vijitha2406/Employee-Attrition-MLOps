
import pandas as pd
import numpy as np
import os
import joblib
import json
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)

# Create folders
os.makedirs("models", exist_ok=True)
os.makedirs("artifacts", exist_ok=True)

# 1. Load dataset
df = pd.read_csv("set2_employee_attrition.csv")

print("DATASET LOADED SUCCESSFULLY")
print("Shape:", df.shape)

# 2. Separate features and target
X = df.drop("attrition", axis=1)
y = df["attrition"]

# 3. Identify numerical and categorical columns
num_cols = X.select_dtypes(include=["int64", "float64"]).columns
cat_cols = X.select_dtypes(include=["object"]).columns

# 4. Preprocessing
num_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

cat_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", num_transformer, num_cols),
    ("cat", cat_transformer, cat_cols)
])

# 5. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTRAINING SAMPLES:", len(X_train))
print("TESTING SAMPLES:", len(X_test))

# 6. Define two classification models
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    )
}

results = {}

# 7. Train and evaluate models
for name, classifier in models.items():

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(
        y_test, y_pred, pos_label="yes", zero_division=0
    )
    recall = recall_score(
        y_test, y_pred, pos_label="yes", zero_division=0
    )
    f1 = f1_score(
        y_test, y_pred, pos_label="yes", zero_division=0
    )

    results[name] = {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1
    }

    # Save trained model
    filename = name.lower().replace(" ", "_") + ".joblib"
    joblib.dump(pipeline, "models/" + filename)

    # Display results
    print("\nMODEL:", name)
    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))

    print("\nCLASSIFICATION REPORT:")
    print(classification_report(y_test, y_pred, zero_division=0))

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred, labels=["no", "yes"])

    print("CONFUSION MATRIX:")
    print(cm)

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["No", "Yes"]
    )

    disp.plot(cmap="Blues")
    plt.title(name + " Confusion Matrix")
    plt.savefig(
        "artifacts/" + name.lower().replace(" ", "_") + "_cm.png"
    )
    plt.close()

# 8. Save evaluation results
with open("artifacts/results.json", "w") as f:
    json.dump(results, f, indent=4)

print("\nMODEL TRAINING AND EVALUATION COMPLETED!")
