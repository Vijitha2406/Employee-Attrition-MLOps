
import pandas as pd
import mlflow
import mlflow.sklearn
import os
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
    ConfusionMatrixDisplay
)

# 1. Load dataset
df = pd.read_csv("set2_employee_attrition.csv")

X = df.drop("attrition", axis=1)
y = df["attrition"]

# 2. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. MLflow experiment
mlflow.set_experiment("Employee_Attrition_Prediction")

# 4. Define models
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000, class_weight="balanced"
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    )
}

os.makedirs("artifacts", exist_ok=True)

# 5. Run experiments
for name, classifier in models.items():

    num_cols = X.select_dtypes(
        include=["int64", "float64"]
    ).columns

    cat_cols = X.select_dtypes(
        include=["object"]
    ).columns

    preprocessor = ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), num_cols),

        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]), cat_cols)
    ])

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    with mlflow.start_run(run_name=name):

        # Train model
        model.fit(X_train, y_train)

        # Predictions
        y_pred = model.predict(X_test)

        # Evaluation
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

        # Log parameters
        mlflow.log_param("model_name", name)
        mlflow.log_param("test_size", 0.2)
        mlflow.log_param("random_state", 42)
        mlflow.log_param("class_weight", "balanced")

        if name == "Random Forest":
            mlflow.log_param("n_estimators", 200)
        else:
            mlflow.log_param("max_iter", 1000)

        # Log metrics
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall", recall)
        mlflow.log_metric("f1_score", f1)

        # Create confusion matrix
        cm = confusion_matrix(
            y_test, y_pred, labels=["no", "yes"]
        )

        disp = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=["No", "Yes"]
        )

        disp.plot(cmap="Blues")

        filename = name.lower().replace(" ", "_") + "_mlflow.png"
        plt.savefig("artifacts/" + filename)
        plt.close()

        # Log confusion matrix artifact
        mlflow.log_artifact("artifacts/" + filename)

        # Log trained model
        mlflow.sklearn.log_model(
    model,
    artifact_path="model",
    serialization_format="cloudpickle"
)

        print("\nMLFLOW EXPERIMENT:", name)
        print("Accuracy:", round(accuracy, 4))
        print("Precision:", round(precision, 4))
        print("Recall:", round(recall, 4))
        print("F1 Score:", round(f1, 4))
        print("Run ID:", mlflow.active_run().info.run_id)

print("\nALL EXPERIMENTS LOGGED SUCCESSFULLY!")
